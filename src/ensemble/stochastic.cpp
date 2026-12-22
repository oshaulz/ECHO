#include "ensemble/stochastic.hpp"
#include "dynamics/boundary.hpp"
#include <algorithm>
#include <cmath>

namespace echo::ensemble {

namespace {

// Coarse-grid stride for target mesoscale e-folding correlation length L_e = 2.31 * S * d_m
// (2 passes of coarse 2D binomial smoothing + C^2 cubic B-spline upsampling).
inline int compute_coarse_stride(int n, double d_m, double target_corr_m) {
    if (n <= 4) return 1;
    const double d_safe = std::max(1.0, d_m);
    const int s_req = std::max(1, static_cast<int>(std::lround(target_corr_m / (2.31 * d_safe))));
    const int s_max = std::max(1, n / 4);
    return std::min(s_req, s_max);
}

inline int compute_coarse_dim(int n, int stride, bool periodic) {
    if (n <= 1) return 1;
    if (periodic) {
        return (n < 4) ? n : std::max(4, (n + stride - 1) / stride);
    }
    return std::max(2, (n + stride - 1) / stride + 1);
}

ECHO_INLINE int map_coarse_idx(int idx, int n_c, bool periodic) {
    if (n_c <= 1) return 0;
    if (periodic) {
        int r = idx % n_c;
        return (r < 0) ? (r + n_c) : r;
    }
    return (idx < 0) ? 0 : ((idx >= n_c) ? (n_c - 1) : idx);
}

ECHO_INLINE void bspline3_weights(Real t, Real w[4]) {
    const Real omt = Real(1.0) - t;
    const Real t2  = t * t;
    const Real t3  = t2 * t;
    const Real inv6 = Real(1.0 / 6.0);
    w[0] = (omt * omt * omt) * inv6;
    w[1] = (Real(3.0) * t3 - Real(6.0) * t2 + Real(4.0)) * inv6;
    w[2] = (Real(-3.0) * t3 + Real(3.0) * t2 + Real(3.0) * t + Real(1.0)) * inv6;
    w[3] = t3 * inv6;
}

// Smooth cosine vertical ramp: 0 for z <= 500 m, smooth rise 500..1500 m, 1 for z >= 1500 m,
// tapering to 0 near model lid (z_frac > 0.85).
ECHO_INLINE Real mesoscale_vertical_taper(Real z_m, int k, int nz) {
    Real bot = Real(1.0);
    if (z_m <= Real(500.0)) {
        bot = Real(0.0);
    } else if (z_m < Real(1500.0)) {
        const Real pi_r = Real(phys::pi_num);
        bot = Real(0.5) * (Real(1.0) - Kokkos::cos(pi_r * (z_m - Real(500.0)) * Real(1.0 / 1000.0)));
    }
    const Real z_frac = static_cast<Real>(k) / static_cast<Real>((nz > 1) ? (nz - 1) : 1);
    const Real top = (z_frac > Real(0.85))
                         ? Kokkos::max(Real(0.0), (Real(1.0) - z_frac) * Real(1.0 / 0.15))
                         : Real(1.0);
    return bot * top;
}

// Saturation water-vapor mixing ratio [kg kg^-1] (Tetens formula, NVCC-safe local constants)
ECHO_INLINE Real stoch_qsat_liquid(Real T_k, Real p_pa) {
    const Real Tc = Kokkos::max(Real(-80.0), Kokkos::min(Real(60.0), T_k - Real(273.15)));
    const Real es = Real(611.2) * Kokkos::exp(Real(17.67) * Tc / (Tc + Real(243.5)));
    const Real denom = Kokkos::max(Real(100.0), p_pa - es);
    return Real(phys::eps_v) * es / denom;
}

// Multi-pass 2D binomial smoother on coarse (n_ens, ny_c, nx_c) grid with exact periodic/clamped BCs
// (never wraps across non-periodic Davies/Open boundaries!).
void smooth_coarse_2d(View3D<Real>& f, View3D<Real>& work,
                      int ne, int ny_c, int nx_c,
                      bool per_x, bool per_y, int passes) {
    const bool has_y = (ny_c > 1);
    for (int p = 0; p < passes; ++p) {
        auto src = f;
        auto dst = work;
        Kokkos::parallel_for(
            "stoch.smooth_coarse",
            make_policy_3d({0, 0, 0}, {ne, ny_c, nx_c}),
            KOKKOS_LAMBDA(int e, int j, int i) {
                const int im = map_coarse_idx(i - 1, nx_c, per_x);
                const int ip = map_coarse_idx(i + 1, nx_c, per_x);
                if (has_y) {
                    const int jm = map_coarse_idx(j - 1, ny_c, per_y);
                    const int jp = map_coarse_idx(j + 1, ny_c, per_y);
                    dst(e, j, i) = Real(0.25) * src(e, j, i) +
                                   Real(0.125) * (src(e, j, im) + src(e, j, ip) + src(e, jm, i) + src(e, jp, i)) +
                                   Real(0.0625) * (src(e, jm, im) + src(e, jm, ip) + src(e, jp, im) + src(e, jp, ip));
                } else {
                    dst(e, j, i) = Real(0.5) * src(e, j, i) + Real(0.25) * (src(e, j, im) + src(e, j, ip));
                }
            });
        std::swap(f, work);
    }
}

// C^2-continuous cubic B-spline upsampling from coarse (ne, ny_c, nx_c) to fine grid.
//   - Cell-centered: out_ny = ny, out_nx = nx, j_off = ng, i_off = ng
//   - Corner grid:   out_ny = ny + 1, out_nx = nx + 1, j_off = 0, i_off = 0
//   - clamp_abs > 0: fuses symmetric [-clamp_abs, +clamp_abs] clamping inline (0 extra pass)
//   - enforce_per_seam: maps periodic corner seam i==nx -> 0 and j==ny -> 0 directly during
//     evaluation so psi(e, j, nx) == psi(e, j, 0), psi(e, ny, i) == psi(e, 0, i), and
//     psi(e, ny, nx) == psi(e, 0, 0) bit-identically with 0 extra kernel & 0 write races!
void upsample_bspline_2d(const View3D<Real>& coarse, const View3D<Real>& fine,
                         int ne, int ny, int nx,
                         int ny_c, int nx_c, int sy, int sx,
                         int out_ny, int out_nx, int j_off, int i_off,
                         bool per_x, bool per_y,
                         Real clamp_abs = Real(0.0),
                         bool enforce_per_seam = false) {
    const bool has_y = (ny_c > 1 && ny > 1);
    const Real inv_sx = Real(1.0) / static_cast<Real>(std::max(1, sx));
    const Real inv_sy = Real(1.0) / static_cast<Real>(std::max(1, sy));
    const Real scale_px = static_cast<Real>(nx_c) / static_cast<Real>(std::max(1, nx));
    const Real scale_py = static_cast<Real>(ny_c) / static_cast<Real>(std::max(1, ny));
    const bool do_clamp = (clamp_abs > Real(0.0));

    Kokkos::parallel_for(
        "stoch.upsample_bspline",
        make_policy_3d({0, 0, 0}, {ne, out_ny, out_nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const int i_eff = (enforce_per_seam && per_x && i == nx) ? 0 : i;
            const int j_eff = (enforce_per_seam && per_y && j == ny) ? 0 : j;
            const Real u = per_x ? (static_cast<Real>(i_eff) * scale_px) : (static_cast<Real>(i_eff) * inv_sx);
            const int ix0 = static_cast<int>(Kokkos::floor(u));
            const Real tx = u - static_cast<Real>(ix0);
            Real wx[4];
            bspline3_weights(tx, wx);
            int ix[4];
            for (int a = 0; a < 4; ++a) ix[a] = map_coarse_idx(ix0 - 1 + a, nx_c, per_x);

            Real sum = Real(0.0);
            if (has_y) {
                const Real v = per_y ? (static_cast<Real>(j_eff) * scale_py) : (static_cast<Real>(j_eff) * inv_sy);
                const int iy0 = static_cast<int>(Kokkos::floor(v));
                const Real ty = v - static_cast<Real>(iy0);
                Real wy[4];
                bspline3_weights(ty, wy);
                int iy[4];
                for (int b = 0; b < 4; ++b) iy[b] = map_coarse_idx(iy0 - 1 + b, ny_c, per_y);

                for (int b = 0; b < 4; ++b) {
                    Real row = Real(0.0);
                    for (int a = 0; a < 4; ++a) {
                        row += wx[a] * coarse(e, iy[b], ix[a]);
                    }
                    sum += wy[b] * row;
                }
            } else {
                for (int a = 0; a < 4; ++a) {
                    sum += wx[a] * coarse(e, 0, ix[a]);
                }
            }
            if (do_clamp) {
                sum = Kokkos::max(-clamp_abs, Kokkos::min(clamp_abs, sum));
            }
            fine(e, j_off + j, i_off + i) = sum;
        });
}

// C^2-continuous cubic B-spline upsampling with fused bounded log-normal transform for SPP:
//   fine(e, j_off + j, i_off + i) = exp(clamp(sigma * xi, -log_cap, +log_cap))
// Preserves exact unit median (since xi is zero-mean symmetric) and strict [exp(-cap), exp(+cap)] bounds.
void upsample_bspline_lognormal_2d(const View3D<Real>& coarse, const View3D<Real>& fine,
                                   int ne, int ny, int nx,
                                   int ny_c, int nx_c, int sy, int sx,
                                   int j_off, int i_off,
                                   bool per_x, bool per_y,
                                   Real sigma, Real log_cap) {
    const bool has_y = (ny_c > 1 && ny > 1);
    const Real inv_sx = Real(1.0) / static_cast<Real>(std::max(1, sx));
    const Real inv_sy = Real(1.0) / static_cast<Real>(std::max(1, sy));
    const Real scale_px = static_cast<Real>(nx_c) / static_cast<Real>(std::max(1, nx));
    const Real scale_py = static_cast<Real>(ny_c) / static_cast<Real>(std::max(1, ny));
    const Real cap_pos = Kokkos::max(Real(0.0), log_cap);
    const Real sig_eff = Kokkos::max(Real(0.0), sigma);

    Kokkos::parallel_for(
        "stoch.upsample_spp_lognormal",
        make_policy_3d({0, 0, 0}, {ne, ny, nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const Real u = per_x ? (static_cast<Real>(i) * scale_px) : (static_cast<Real>(i) * inv_sx);
            const int ix0 = static_cast<int>(Kokkos::floor(u));
            const Real tx = u - static_cast<Real>(ix0);
            Real wx[4];
            bspline3_weights(tx, wx);
            int ix[4];
            for (int a = 0; a < 4; ++a) ix[a] = map_coarse_idx(ix0 - 1 + a, nx_c, per_x);

            Real xi = Real(0.0);
            if (has_y) {
                const Real v = per_y ? (static_cast<Real>(j) * scale_py) : (static_cast<Real>(j) * inv_sy);
                const int iy0 = static_cast<int>(Kokkos::floor(v));
                const Real ty = v - static_cast<Real>(iy0);
                Real wy[4];
                bspline3_weights(ty, wy);
                int iy[4];
                for (int b = 0; b < 4; ++b) iy[b] = map_coarse_idx(iy0 - 1 + b, ny_c, per_y);

                for (int b = 0; b < 4; ++b) {
                    Real row = Real(0.0);
                    for (int a = 0; a < 4; ++a) {
                        row += wx[a] * coarse(e, iy[b], ix[a]);
                    }
                    xi += wy[b] * row;
                }
            } else {
                for (int a = 0; a < 4; ++a) {
                    xi += wx[a] * coarse(e, 0, ix[a]);
                }
            }
            const Real log_m = Kokkos::max(-cap_pos, Kokkos::min(cap_pos, sig_eff * xi));
            fine(e, j_off + j, i_off + i) = Kokkos::exp(log_m);
        });
}

using Policy2DRight = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;

void center_and_scale_3d(View3D<Real>& f, int ne, int ny, int nx, int j_off, int i_off) {
    if (ne < 2) return;
    Kokkos::parallel_for(
        "stoch.ic_center",
        Policy2DRight({j_off, i_off}, {j_off + ny, i_off + nx}),
        KOKKOS_LAMBDA(int j, int i) {
            Real mean = Real(0.0);
            for (int e = 0; e < ne; ++e) mean += f(e, j, i);
            mean /= static_cast<Real>(ne);
            Real var = Real(0.0);
            for (int e = 0; e < ne; ++e) {
                f(e, j, i) -= mean;
                var += f(e, j, i) * f(e, j, i);
            }
            const Real std_val = Kokkos::sqrt(var / static_cast<Real>(ne - 1));
            if (std_val > Real(1.0e-6)) {
                for (int e = 0; e < ne; ++e) f(e, j, i) /= std_val;
            }
        });
}

void zero_ensemble_mean_3d(View3D<Real>& f, int ne, int ny, int nx, int j_off, int i_off) {
    if (ne < 2) return;
    Kokkos::parallel_for(
        "stoch.zero_mean",
        Policy2DRight({j_off, i_off}, {j_off + ny, i_off + nx}),
        KOKKOS_LAMBDA(int j, int i) {
            Real mean = Real(0.0);
            for (int e = 0; e < ne; ++e) mean += f(e, j, i);
            mean /= static_cast<Real>(ne);
            for (int e = 0; e < ne; ++e) f(e, j, i) -= mean;
        });
}

// NVCC-safe free helper (avoids KOKKOS_LAMBDA inside a host lambda)
void update_coarse_ar1_field(View3D<Real>& field_c, View3D<Real>& tmp_c, View3D<Real>& work_c,
                             int ne, int ny_c, int nx_c, bool per_x, bool per_y,
                             uint64_t s0, uint64_t sc, uint64_t stream_tag,
                             Real phi, Real innov_scale) {
    auto tc_raw = tmp_c;
    Kokkos::parallel_for(
        "stoch.coarse_white_noise",
        make_policy_3d({0, 0, 0}, {ne, ny_c, nx_c}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            tc_raw(e, j, i) = hash_gaussian(s0 ^ (stream_tag * 0x9e3779b97f4a7c15ULL), sc,
                                            static_cast<uint64_t>(e),
                                            static_cast<uint64_t>(j), static_cast<uint64_t>(i));
        });

    smooth_coarse_2d(tmp_c, work_c, ne, ny_c, nx_c, per_x, per_y, 2);
    if (ne >= 2) {
        zero_ensemble_mean_3d(tmp_c, ne, ny_c, nx_c, 0, 0);
    }

    auto fc = field_c;
    auto tc = tmp_c;
    Kokkos::parallel_for(
        "stoch.coarse_ar1_update",
        make_policy_3d({0, 0, 0}, {ne, ny_c, nx_c}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const Real val = phi * fc(e, j, i) + innov_scale * tc(e, j, i);
            fc(e, j, i) = Kokkos::max(Real(-12.0), Kokkos::min(Real(12.0), val));
        });
}

// NVCC-safe free helper for mesoscale IC coarse generation + C^2 B-spline upsampling
void gen_coarse_and_upsample_field(View3D<Real>& c_field, View3D<Real>& c_work, View3D<Real>& out,
                                   int ne, int ny, int nx, int ny_c, int nx_c, int sy, int sx,
                                   int c_passes, bool per_x, bool per_y,
                                   uint64_t seed, uint64_t tag,
                                   int out_ny, int out_nx, int j_off, int i_off,
                                   bool enforce_per_seam = false) {
    auto cf = c_field;
    Kokkos::parallel_for(
        "stoch.ic_coarse_raw",
        make_policy_3d({0, 0, 0}, {ne, ny_c, nx_c}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            cf(e, j, i) = hash_gaussian(seed, tag, static_cast<uint64_t>(e),
                                        static_cast<uint64_t>(j), static_cast<uint64_t>(i));
        });
    if (c_passes > 0) {
        smooth_coarse_2d(c_field, c_work, ne, ny_c, nx_c, per_x, per_y, c_passes);
    }
    upsample_bspline_2d(c_field, out, ne, ny, nx, ny_c, nx_c, sy, sx,
                        out_ny, out_nx, j_off, i_off, per_x, per_y,
                        Real(0.0), enforce_per_seam);
}

}  // namespace

StochasticEngine::StochasticEngine(const GridConfig& cfg, uint64_t seed)
    : seed_(seed) {
    const bool per_x = (cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (cfg.bc_y == BoundaryType::Periodic);

    // Mesoscale ~70 km e-folding correlation length for SPPT & SKEB patterns
    stride_x_ = compute_coarse_stride(cfg.nx, cfg.dx, 70000.0);
    stride_y_ = compute_coarse_stride(cfg.ny, cfg.dy, 70000.0);
    nx_c_     = compute_coarse_dim(cfg.nx, stride_x_, per_x);
    ny_c_     = compute_coarse_dim(cfg.ny, stride_y_, per_y);

    pat_    = View3D<Real>("stoch.pat", cfg.n_ens, cfg.ny_tot(), cfg.nx_tot());
    psi_    = View3D<Real>("stoch.psi", cfg.n_ens, cfg.ny + 1, cfg.nx + 1);
    pat_c_  = View3D<Real>("stoch.pat_c", cfg.n_ens, ny_c_, nx_c_);
    psi_c_  = View3D<Real>("stoch.psi_c", cfg.n_ens, ny_c_, nx_c_);
    tmp_c_  = View3D<Real>("stoch.tmp_c", cfg.n_ens, ny_c_, nx_c_);
    work_c_ = View3D<Real>("stoch.work_c", cfg.n_ens, ny_c_, nx_c_);

    Kokkos::deep_copy(pat_, Real(0.0));
    Kokkos::deep_copy(psi_, Real(0.0));
    Kokkos::deep_copy(pat_c_, Real(0.0));
    Kokkos::deep_copy(psi_c_, Real(0.0));
    Kokkos::deep_copy(tmp_c_, Real(0.0));
    Kokkos::deep_copy(work_c_, Real(0.0));
}

StochasticEngine::StochasticEngine(const GridConfig& cfg, uint64_t seed, const SPPConfig& spp_cfg)
    : StochasticEngine(cfg, seed) {
    configure_spp(cfg, spp_cfg);
}

void StochasticEngine::configure_spp(const GridConfig& cfg, const SPPConfig& spp_cfg) {
    spp_cfg_ = spp_cfg;
    spp_step_counter_ = 0;
    if (!spp_cfg_.enable_spp) {
        spp_ = SPPFields{};
        for (int p = 0; p < kNumSPPFields; ++p) {
            spp_c_[p] = View3D<Real>();
        }
        return;
    }

    const int ne = cfg.n_ens;
    const int ny_t = cfg.ny_tot();
    const int nx_t = cfg.nx_tot();

    if (!spp_.allocated() ||
        static_cast<int>(spp_.spp_r_skin.extent(0)) != ne ||
        static_cast<int>(spp_.spp_r_skin.extent(1)) != ny_t ||
        static_cast<int>(spp_.spp_r_skin.extent(2)) != nx_t) {
        spp_.spp_r_skin   = View3D<Real>("stoch.spp_r_skin", ne, ny_t, nx_t);
        spp_.spp_z0       = View3D<Real>("stoch.spp_z0", ne, ny_t, nx_t);
        spp_.spp_edmf_ent = View3D<Real>("stoch.spp_edmf_ent", ne, ny_t, nx_t);
        spp_.spp_p3_rime  = View3D<Real>("stoch.spp_p3_rime", ne, ny_t, nx_t);
        spp_.spp_p3_auto  = View3D<Real>("stoch.spp_p3_auto", ne, ny_t, nx_t);
        static const char* kCoarseLabels[kNumSPPFields] = {
            "stoch.spp_c_r_skin", "stoch.spp_c_z0", "stoch.spp_c_edmf_ent",
            "stoch.spp_c_p3_rime", "stoch.spp_c_p3_auto"
        };
        for (int p = 0; p < kNumSPPFields; ++p) {
            spp_c_[p] = View3D<Real>(kCoarseLabels[p], ne, ny_c_, nx_c_);
        }
    }

    // Neutral unit multiplier everywhere (including halo cells) until first advance_spp()
    Kokkos::deep_copy(spp_.spp_r_skin, Real(1.0));
    Kokkos::deep_copy(spp_.spp_z0, Real(1.0));
    Kokkos::deep_copy(spp_.spp_edmf_ent, Real(1.0));
    Kokkos::deep_copy(spp_.spp_p3_rime, Real(1.0));
    Kokkos::deep_copy(spp_.spp_p3_auto, Real(1.0));
    for (int p = 0; p < kNumSPPFields; ++p) {
        Kokkos::deep_copy(spp_c_[p], Real(0.0));
    }
}

size_t StochasticEngine::spp_device_bytes() const {
    if (!spp_.allocated()) return 0;
    size_t total = spp_.device_bytes();
    for (int p = 0; p < kNumSPPFields; ++p) {
        total += spp_c_[p].size() * sizeof(Real);
    }
    return total;
}

void StochasticEngine::advance_spp(const GridConfig& cfg, double dt) {
    if (!spp_cfg_.enable_spp || !spp_.allocated()) return;

    const int ne = cfg.n_ens;
    const int ny = cfg.ny;
    const int nx = cfg.nx;
    const int ng = cfg.ng;
    const int ny_c = ny_c_;
    const int nx_c = nx_c_;
    const bool per_x = (cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (cfg.bc_y == BoundaryType::Periodic);
    const bool has_y = (ny_c > 1 && ny > 1);

    const bool first_draw = (spp_step_counter_ == 0);
    ++spp_step_counter_;

    // Stationary unit-variance initialization on step 1 (phi=0), exact AR(1) exp(-dt/tau) thereafter
    const double phi_d = first_draw ? 0.0 : std::exp(-std::max(0.0, dt) / std::max(1.0, spp_cfg_.tau_s));
    const Real phi = static_cast<Real>(phi_d);
    const Real ens_corr = (ne >= 2)
                              ? static_cast<Real>(std::sqrt(static_cast<double>(ne) / static_cast<double>(ne - 1)))
                              : Real(1.0);
    const Real bsp_norm = has_y ? Real(4.172) : Real(2.042);
    const Real innov_scale = static_cast<Real>(std::sqrt(std::max(0.0, 1.0 - phi_d * phi_d))) *
                             bsp_norm * ens_corr;

    const uint64_t s0 = seed_;
    const uint64_t sc = spp_step_counter_;
    const Real log_cap = static_cast<Real>(std::max(0.0, spp_cfg_.log_cap));

    const Real sigmas[kNumSPPFields] = {
        static_cast<Real>(spp_cfg_.sigma_r_skin),
        static_cast<Real>(spp_cfg_.sigma_z0),
        static_cast<Real>(spp_cfg_.sigma_edmf_ent),
        static_cast<Real>(spp_cfg_.sigma_p3_rime),
        static_cast<Real>(spp_cfg_.sigma_p3_auto),
    };
    View3D<Real> fine_targets[kNumSPPFields] = {
        spp_.spp_r_skin,
        spp_.spp_z0,
        spp_.spp_edmf_ent,
        spp_.spp_p3_rime,
        spp_.spp_p3_auto,
    };

    for (int p = 0; p < kNumSPPFields; ++p) {
        const uint64_t stream_tag = 101ULL + static_cast<uint64_t>(p);
        update_coarse_ar1_field(spp_c_[p], tmp_c_, work_c_, ne, ny_c, nx_c, per_x, per_y,
                                s0, sc, stream_tag, phi, innov_scale);
        upsample_bspline_lognormal_2d(spp_c_[p], fine_targets[p], ne, ny, nx, ny_c, nx_c,
                                      stride_y_, stride_x_, ng, ng, per_x, per_y,
                                      sigmas[p], log_cap);
    }
}

void StochasticEngine::advance_patterns(const GridConfig& cfg, double dt, double tau_s) {
    // Update slow mesoscale AR(1) stochastic patterns every ~60 s
    constexpr double update_cadence_s = 60.0;
    time_since_update_ += dt;
    if (time_since_update_ < update_cadence_s) return;
    const double dt_eff = (step_counter_ == 0) ? dt : time_since_update_;
    time_since_update_ = 0.0;

    ++step_counter_;
    const int ne = cfg.n_ens;
    const int ny = cfg.ny;
    const int nx = cfg.nx;
    const int ng = cfg.ng;
    const int ny_c = ny_c_;
    const int nx_c = nx_c_;
    const bool per_x = (cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (cfg.bc_y == BoundaryType::Periodic);
    const bool has_y = (ny_c > 1 && ny > 1);

    const Real phi = static_cast<Real>(std::exp(-dt_eff / std::max(1.0, tau_s)));
    // Exact analytical variance restoration for 2-pass coarse binomial + cubic B-spline upsampling
    // (1D L2 norm = 0.4896 -> 2.042x; 2D L2 norm = 0.2397 -> 4.172x => fine-grid std == 1.0!).
    const Real ens_corr = (ne >= 2)
                              ? static_cast<Real>(std::sqrt(static_cast<double>(ne) / static_cast<double>(ne - 1)))
                              : Real(1.0);
    const Real bsp_norm = has_y ? Real(4.172) : Real(2.042);
    const Real innov_scale = static_cast<Real>(std::sqrt(std::max(0.0, 1.0 - static_cast<double>(phi) * static_cast<double>(phi)))) *
                             bsp_norm * ens_corr;

    const uint64_t s0 = seed_;
    const uint64_t sc = step_counter_;

    // 1. Update independent coarse AR(1) SPPT pattern -> upsample C^2 + fused [-3, 3] clamp
    update_coarse_ar1_field(pat_c_, tmp_c_, work_c_, ne, ny_c, nx_c, per_x, per_y,
                            s0, sc, 1ULL, phi, innov_scale);
    upsample_bspline_2d(pat_c_, pat_, ne, ny, nx, ny_c, nx_c, stride_y_, stride_x_,
                        ny, nx, ng, ng, per_x, per_y, Real(3.0), false);

    // 2. Update independent coarse AR(1) SKEB streamfunction -> upsample C^2 + fused periodic seam
    update_coarse_ar1_field(psi_c_, tmp_c_, work_c_, ne, ny_c, nx_c, per_x, per_y,
                            s0, sc, 2ULL, phi, innov_scale);
    upsample_bspline_2d(psi_c_, psi_, ne, ny, nx, ny_c, nx_c, stride_y_, stride_x_,
                        ny + 1, nx + 1, 0, 0, per_x, per_y, Real(0.0), true);

    // 3. Advance SPP multipliers at the same mesoscale cadence when enabled (0 overhead when off)
    if (spp_cfg_.enable_spp && spp_.allocated()) {
        advance_spp(cfg, dt_eff);
    }
}

void StochasticEngine::apply_sppt(const Grid& grid, const ModelConfig& mcfg, State& state,
                                  const View4D<Real>& th_before, const View4D<Real>& qv_before) {
    if (!mcfg.enable_sppt || grid.cfg.n_ens <= 1) return;

    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const Real stddev = static_cast<Real>(mcfg.sppt_stddev);
    const bool has_moist = mcfg.enable_microphysics;
    const bool has_2cat  = state.has_p3_2cat();

    auto thp = state.theta_p;
    auto qv  = state.qv;
    auto qc  = state.qc;
    auto qr  = state.qr;
    auto qi  = state.qi;
    auto qi2 = state.qi2;
    auto pat = pat_;
    auto z_s = grid.z_s;
    auto z_w = grid.z_w;

    // Water-conserving, PBL-safe SPPT:
    //  - Smooth cosine taper to 0 below z_agl <= 500 m (ramp 500 -> 1500 m) and near lid
    //  - Excludes active saturation-adjustment condensation (dqv < 0, dth > 0, qcond > 1e-6)
    //    so negative pert never creates supersaturated water or recursive double-condensation
    //  - Conserves total water (qv + qr) & enthalpy in sub-cloud rain evaporation
    Kokkos::parallel_for(
        "stoch.apply_sppt",
        make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            const Real z_agl = z_s(k, j, i) - z_w(0, j, i);
            const Real taper = mesoscale_vertical_taper(z_agl, k, nz);
            if (taper <= Real(0.0)) return;

            const Real pert = Kokkos::max(Real(-0.5), Kokkos::min(Real(0.5), stddev * pat(e, j, i) * taper));
            const Real th_old = th_before(e, k, j, i);
            const Real dth = thp(e, k, j, i) - th_old;

            if (!has_moist) {
                thp(e, k, j, i) = th_old + (Real(1.0) + pert) * dth;
                return;
            }

            const Real qv_old = qv_before(e, k, j, i);
            const Real qv_cur = qv(e, k, j, i);
            const Real dqv    = qv_cur - qv_old;
            const Real qr_cur = static_cast<Real>(qr(e, k, j, i));
            const Real qi2_k  = has_2cat ? static_cast<Real>(qi2(e, k, j, i)) : Real(0.0);
            const Real qcond  = static_cast<Real>(qc(e, k, j, i)) + qr_cur +
                                static_cast<Real>(qi(e, k, j, i)) + qi2_k;

            // Exclude active condensation (saturation adjustment) to preserve exact water conservation
            // and prevent asymmetric positive heating bias / recursive double-condensation.
            if (dqv < Real(0.0) && dth > Real(0.0) && qcond > Real(1.0e-6)) {
                return;
            }

            // Conservative rain-evaporation perturbation: transfer strictly between qr and qv
            // and scale dth consistently with the achieved vapor increment.
            if (dqv > Real(0.0) && dth < Real(0.0) && qr_cur > Real(1.0e-6)) {
                Real delta_qv = pert * dqv;
                delta_qv = Kokkos::min(delta_qv, Real(0.5) * qr_cur);
                delta_qv = Kokkos::max(delta_qv, -dqv);
                delta_qv = Kokkos::max(delta_qv, -qv_cur);
                const Real frac = (dqv > Real(1.0e-12)) ? (delta_qv / dqv) : Real(0.0);
                qv(e, k, j, i)  = Kokkos::max(Real(0.0), qv_cur + delta_qv);
                qr(e, k, j, i)  = StorageReal(Kokkos::max(Real(0.0), qr_cur - delta_qv));
                thp(e, k, j, i) = th_old + (Real(1.0) + frac) * dth;
                return;
            }

            // Exclude cloud-droplet evaporation & ice sublimation (qc/qi -> qv without qr):
            // perturbing qv & thp without adjusting qc/qi would violate water conservation and force RH > 100%.
            if (dqv > Real(0.0) && dth < Real(0.0) && qcond > Real(1.0e-6)) {
                return;
            }

            // Clear-air radiation / PBL entrainment above 500 m AGL
            thp(e, k, j, i) = th_old + (Real(1.0) + pert) * dth;
            Real qv_new = Kokkos::max(Real(0.0), qv_old + (Real(1.0) + pert) * dqv);
            if (dqv < Real(0.0)) {
                qv_new = Kokkos::min(qv_new, qv_old);
            }
            qv(e, k, j, i) = qv_new;
        });
}

void StochasticEngine::apply_skeb(const Grid& grid, const ModelConfig& mcfg, State& state, double dt) {
    if (!mcfg.enable_skeb || grid.cfg.n_ens <= 1 || grid.cfg.ny <= 1) return;

    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    // Exact C-grid corner streamfunction curl:
    //   du(j, i) = -amp_phi * taper(k) * (psi(j+1, i) - psi(j, i)) / dy   for j in [0, ny), i in [0, nx]
    //   dv(j, i) = +amp_phi * taper(k) * (psi(j, i+1) - psi(j, i)) / dx   for j in [0, ny], i in [0, nx)
    // Pure k-dependent taper(zeta_s(k)) guarantees EXACT discrete zero horizontal divergence
    // (du(j,i+1)-du(j,i))/dx + (dv(j+1,i)-dv(j,i))/dy === 0 on every interior cell & level,
    // and cosine ramp 500 -> 1500 m eliminates artificial k=0/1 surface-layer wind shear!
    const double l_psi = 0.15 * std::sqrt(static_cast<double>(stride_x_) * grid.cfg.dx *
                                          static_cast<double>(stride_y_) * grid.cfg.dy);
    const Real amp_u = static_cast<Real>((mcfg.skeb_amp * dt * l_psi) / std::max(1.0, grid.cfg.dy));
    const Real amp_v = static_cast<Real>((mcfg.skeb_amp * dt * l_psi) / std::max(1.0, grid.cfg.dx));

    auto u      = state.u;
    auto v      = state.v;
    auto psi    = psi_;
    auto zeta_s = grid.zeta_s;

    // Fused u/v solenoidal curl kernel: shares taper + psi(e, j, i) loads and warp-exits all k with z <= 500 m
    Kokkos::parallel_for(
        "stoch.apply_skeb_uv",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, ny + 1, nx + 1}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            const Real taper = mesoscale_vertical_taper(zeta_s(k), k, nz);
            if (taper <= Real(0.0)) return;
            const Real psi_c = psi(e, j, i);
            if (j < ny) {
                u(e, k, ng + j, ng + i) -= (amp_u * taper) * (psi(e, j + 1, i) - psi_c);
            }
            if (i < nx) {
                v(e, k, ng + j, ng + i) += (amp_v * taper) * (psi(e, j, i + 1) - psi_c);
            }
        });
}

void StochasticEngine::add_ic_perturbations(const Grid& grid, State& state,
                                            Real amp_theta, Real amp_wind, Real amp_qv,
                                            uint64_t seed, int smooth_passes,
                                            const ReferenceState* ref) {
    const int ne = grid.cfg.n_ens;
    if (ne <= 1) return;

    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ny_t = grid.cfg.ny_tot();
    const int nx_t = grid.cfg.nx_tot();
    const bool per_x = (grid.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid.cfg.bc_y == BoundaryType::Periodic);
    const bool has_y = (ny > 1);

    // Mesoscale ~55 km correlation length (coarse stride ~12 cells at 2 km + 2 coarse binomial passes
    // + C^2 cubic B-spline upsampling; clamped non-periodic edges prevent Davies-rim wraparound).
    const int sx = (smooth_passes > 0) ? compute_coarse_stride(nx, grid.cfg.dx, 56000.0) : 1;
    const int sy = (smooth_passes > 0) ? compute_coarse_stride(ny, grid.cfg.dy, 56000.0) : 1;
    const int nx_c = compute_coarse_dim(nx, sx, per_x);
    const int ny_c = compute_coarse_dim(ny, sy, per_y);
    const int c_passes = (smooth_passes > 0) ? 2 : 0;

    View3D<Real> c_field("ic.c_field", ne, ny_c, nx_c);
    View3D<Real> c_work("ic.c_work", ne, ny_c, nx_c);

    View3D<Real> p_th("ic.p_th", ne, ny_t, nx_t);
    View3D<Real> p_qv("ic.p_qv", ne, ny_t, nx_t);
    View3D<Real> psi("ic.psi", ne, ny + 1, nx + 1);

    // 1. Mesoscale theta' perturbation (independent stream 1ULL, zero-mean unit-RMS across members)
    gen_coarse_and_upsample_field(c_field, c_work, p_th, ne, ny, nx, ny_c, nx_c, sy, sx,
                                  c_passes, per_x, per_y, seed, 1ULL, ny, nx, ng, ng);
    center_and_scale_3d(p_th, ne, ny, nx, ng, ng);

    // 2. Independent decorrelated qv' perturbation (stream 4ULL, corr(theta', qv') ~ 0!)
    if (amp_qv > Real(0.0)) {
        gen_coarse_and_upsample_field(c_field, c_work, p_qv, ne, ny, nx, ny_c, nx_c, sy, sx,
                                      c_passes, per_x, per_y, seed, 4ULL, ny, nx, ng, ng);
        center_and_scale_3d(p_qv, ne, ny, nx, ng, ng);
    }

    // 3. Mesoscale C-grid corner streamfunction psi (stream 2ULL) for EXACT zero-divergence winds!
    Real wind_scale = Real(0.0);
    if (amp_wind > Real(0.0)) {
        gen_coarse_and_upsample_field(c_field, c_work, psi, ne, ny, nx, ny_c, nx_c, sy, sx,
                                      c_passes, per_x, per_y, seed, 2ULL, ny + 1, nx + 1, 0, 0, true);
        // Subtract ensemble mean on psi (linear operator => exact zero ensemble mean on u', v'!)
        zero_ensemble_mean_3d(psi, ne, ny + 1, nx + 1, 0, 0);

        if (has_y) {
            const double inv_dx = 1.0 / std::max(1.0, grid.cfg.dx);
            const double inv_dy = 1.0 / std::max(1.0, grid.cfg.dy);
            auto psi_v = psi;
            double sum_u2 = 0.0;
            Kokkos::parallel_reduce(
                "stoch.ic_rms_u",
                make_policy_3d({0, 0, 0}, {ne, ny, nx + 1}),
                KOKKOS_LAMBDA(int e, int j, int i, double& acc) {
                    const double du = -(static_cast<double>(psi_v(e, j + 1, i)) -
                                        static_cast<double>(psi_v(e, j, i))) * inv_dy;
                    acc += du * du;
                },
                sum_u2);
            double sum_v2 = 0.0;
            Kokkos::parallel_reduce(
                "stoch.ic_rms_v",
                make_policy_3d({0, 0, 0}, {ne, ny + 1, nx}),
                KOKKOS_LAMBDA(int e, int j, int i, double& acc) {
                    const double dv = (static_cast<double>(psi_v(e, j, i + 1)) -
                                       static_cast<double>(psi_v(e, j, i))) * inv_dx;
                    acc += dv * dv;
                },
                sum_v2);
            const double mean_sq = 0.5 * (sum_u2 / static_cast<double>(ne * ny * (nx + 1)) +
                                          sum_v2 / static_cast<double>(ne * (ny + 1) * nx));
            const double rms = std::sqrt(std::max(0.0, mean_sq));
            if (rms > 1.0e-12) {
                wind_scale = static_cast<Real>(static_cast<double>(amp_wind) / rms);
            }
        } else {
            center_and_scale_3d(psi, ne, 1, nx + 1, 0, 0);
            wind_scale = amp_wind;
        }
    }

    // 4. Apply theta' and saturation-capped qv' (qv_new <= max(qv_old, 0.92 * qsat(T, p)))
    auto thp = state.theta_p;
    auto pip = state.pi_p;
    auto qv  = state.qv;
    auto t2m = state.sfc.t2m;
    auto z_s = grid.z_s;
    auto z_w = grid.z_w;
    const bool has_ref = (ref != nullptr);
    const ReferenceState::RefView r_thb = has_ref ? ref->theta_bar : ReferenceState::RefView();
    const ReferenceState::RefView r_pib = has_ref ? ref->pi_bar    : ReferenceState::RefView();

    Kokkos::parallel_for(
        "stoch.ic_apply_thermo",
        make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            const Real z_agl = z_s(k, j, i) - z_w(0, j, i);
            const Real v_prof = Kokkos::exp(-(z_agl / Real(2500.0)) * (z_agl / Real(2500.0)));
            const Real dth = amp_theta * v_prof * p_th(e, j, i);
            const Real thp_new = thp(e, k, j, i) + dth;
            thp(e, k, j, i) = thp_new;

            if (amp_qv > Real(0.0)) {
                const Real qv_old = qv(e, k, j, i);
                Real qv_new = Kokkos::max(Real(0.0), qv_old + amp_qv * v_prof * p_qv(e, j, i));
                Real qsat_val = Real(0.05);
                if (has_ref) {
                    const Real pi_tot = Kokkos::max(Real(0.05), r_pib(k, j, i) + pip(e, k, j, i));
                    const Real T_k = (r_thb(k, j, i) + thp_new) * pi_tot;
                    const Real p_pa = Real(phys::p0) * Kokkos::pow(pi_tot, Real(phys::cp / phys::Rd));
                    qsat_val = stoch_qsat_liquid(T_k, p_pa);
                } else {
                    const Real t_sfc = (t2m(e, j, i) > Real(180.0)) ? t2m(e, j, i) : Real(290.0);
                    const Real T_est = Kokkos::max(Real(200.0), t_sfc - Real(0.0065) * z_agl);
                    const Real p_est = Real(101325.0) * Kokkos::exp(-z_agl / Real(8500.0));
                    qsat_val = stoch_qsat_liquid(T_est, p_est);
                }
                const Real qv_cap = Kokkos::max(qv_old, Real(0.92) * qsat_val);
                qv(e, k, j, i) = Kokkos::min(qv_new, qv_cap);
            }
        });

    // 5. Apply exact C-grid solenoidal wind perturbations (pure k-dependent vertical profile zeta_s(k)
    //    guarantees exact discrete zero horizontal divergence on every interior cell & level!)
    if (amp_wind > Real(0.0) && wind_scale > Real(0.0)) {
        auto u = state.u;
        auto v = state.v;
        auto psi_v = psi;
        auto zeta_s = grid.zeta_s;
        if (has_y) {
            const Real su = wind_scale / static_cast<Real>(std::max(1.0, grid.cfg.dy));
            const Real sv = wind_scale / static_cast<Real>(std::max(1.0, grid.cfg.dx));
            Kokkos::parallel_for(
                "stoch.ic_apply_u",
                make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx + 1}),
                KOKKOS_LAMBDA(int e, int k, int j, int i) {
                    const Real z_k = zeta_s(k);
                    const Real v_prof = Kokkos::exp(-(z_k / Real(2500.0)) * (z_k / Real(2500.0)));
                    u(e, k, ng + j, ng + i) -= (su * v_prof) * (psi_v(e, j + 1, i) - psi_v(e, j, i));
                });
            Kokkos::parallel_for(
                "stoch.ic_apply_v",
                make_policy_4d({0, 0, 0, 0}, {ne, nz, ny + 1, nx}),
                KOKKOS_LAMBDA(int e, int k, int j, int i) {
                    const Real z_k = zeta_s(k);
                    const Real v_prof = Kokkos::exp(-(z_k / Real(2500.0)) * (z_k / Real(2500.0)));
                    v(e, k, ng + j, ng + i) += (sv * v_prof) * (psi_v(e, j, i + 1) - psi_v(e, j, i));
                });
        } else {
            Kokkos::parallel_for(
                "stoch.ic_apply_u_1d",
                make_policy_4d({0, 0, 0, 0}, {ne, nz, 1, nx + 1}),
                KOKKOS_LAMBDA(int e, int k, int j, int i) {
                    const Real z_k = zeta_s(k);
                    const Real v_prof = Kokkos::exp(-(z_k / Real(2500.0)) * (z_k / Real(2500.0)));
                    u(e, k, ng + j, ng + i) += (wind_scale * v_prof) * psi_v(e, 0, i);
                });
        }
    }

    bc::fill_dynamics_halos(state, grid.cfg);
    bc::fill_moisture_halos(state, grid.cfg);
}

}  // namespace echo::ensemble
