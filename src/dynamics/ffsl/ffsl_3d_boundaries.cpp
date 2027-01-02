#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_3d_internal.hpp"
#include "dynamics/ffsl/ffsl_da.hpp"
#include "dynamics/boundary.hpp"
#include "physics/microphysics/p3.hpp"

namespace echo::ffsl {

using namespace detail;

namespace {

// Smooth isotropic raised-cosine spectral low-pass weight H(K) in [0, 1] for 2D DCT-II modes:
//   H = 1 for wavelength lambda >= lambda_hi (K <= k_hi),
//   H = 0 for wavelength lambda <= lambda_lo (K >= k_lo),
//   C^1 raised-cosine transition on (k_hi, k_lo) -> zero Gibbs ringing!
ECHO_INLINE double dct2_cosine_weight(int mx, int my, double inv_2lx, double inv_2ly,
                                      double k_lo, double k_hi) {
    const double kx = static_cast<double>(mx) * inv_2lx;
    const double ky = static_cast<double>(my) * inv_2ly;
    const double kh = Kokkos::sqrt(kx * kx + ky * ky);
    if (kh <= k_hi) return 1.0;
    if (kh >= k_lo) return 0.0;
    const double t = (kh - k_hi) / Kokkos::max(1.0e-30, k_lo - k_hi);
    return 0.5 * (1.0 + Kokkos::cos(phys::pi_num * t));
}

// Shared global-aware Pass 2 (X DCT-II projection with raised-cosine rolloff) into
// coeff(field, k, my, mx), optional single batched MPI_Allreduce across all nfields, and Pass 3
// (X IDCT reconstruction) into row_x(field, k, my, i) + staggered row_u(k, my, i_face).
inline void dct2_find_local_stride_range(int g_n, int start, int loc_n, int s,
                                         int& out_beg, int& out_end) {
    const int n_glob = (g_n + s - 1) / s;
    out_beg = n_glob;
    out_end = 0;
    for (int idx = 0; idx < n_glob; ++idx) {
        const int g = std::min(g_n - 1, idx * s + s / 2);
        if (g >= start && g < start + loc_n) {
            if (idx < out_beg) out_beg = idx;
            out_end = idx + 1;
        }
    }
    if (out_beg > out_end) out_beg = out_end = 0;
}

inline void dct2_project_x_global(
    int field, int k_start, int nz, int gnx, int is0, int nmx, int nmy,
    int sx, int is_beg, int nsx_loc, int nsy_loc,
    double inv_2lx, double inv_2ly, double k_lo, double k_hi,
    const View2D<double>& Cx, const View3D<double>& tmp_y,
    const View4D<double>& coeff) {
    Kokkos::parallel_for(
        "ffsl3d.dct2_x",
        make_policy_3d({k_start, 0, 0}, {nz, nmy, nmx}),
        KOKKOS_LAMBDA(int k, int my, int mx) {
            const double h_k = dct2_cosine_weight(mx, my, inv_2lx, inv_2ly, k_lo, k_hi);
            if (h_k <= 0.0 || nsx_loc <= 0 || nsy_loc <= 0) {
                coeff(field, k, my, mx) = 0.0;
                return;
            }
            double s = 0.0;
            for (int is_l = 0; is_l < nsx_loc; ++is_l) {
                const int is_g = is_beg + is_l;
                const int i_g  = Kokkos::min(gnx - 1, is_g * sx + sx / 2);
                const int i_l  = i_g - is0;
                const double w_i = static_cast<double>(Kokkos::min(gnx, (is_g + 1) * sx) - is_g * sx);
                s += tmp_y(k, my, is_l) * (w_i * Cx(mx, i_l));
            }
            coeff(field, k, my, mx) = s * h_k;
        });
}

inline void dct2_allreduce_coeffs_mpi(
    const FfslMpiHalo* mpi_halo, int nfields, int k_start, int nz, int nmy, int nmx,
    const View4D<double>& coeff) {
    if (mpi_halo == nullptr || !mpi_halo->is_distributed()) return;
    const int nkz = nz - k_start;
    if (nfields <= 0 || nkz <= 0 || nmy <= 0 || nmx <= 0) return;

    auto h_coeff = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, coeff);
    const size_t total = static_cast<size_t>(nfields) * static_cast<size_t>(nkz) *
                         static_cast<size_t>(nmy) * static_cast<size_t>(nmx);
    std::vector<double> packed(total, 0.0);
    size_t pos = 0;
    for (int f = 0; f < nfields; ++f) {
        for (int k = k_start; k < nz; ++k) {
            for (int my = 0; my < nmy; ++my) {
                for (int mx = 0; mx < nmx; ++mx) {
                    packed[pos++] = h_coeff(f, k, my, mx);
                }
            }
        }
    }
    mpi_halo->allreduce_sum_array(packed.data(), packed.size());
    pos = 0;
    for (int f = 0; f < nfields; ++f) {
        for (int k = k_start; k < nz; ++k) {
            for (int my = 0; my < nmy; ++my) {
                for (int mx = 0; mx < nmx; ++mx) {
                    h_coeff(f, k, my, mx) = packed[pos++];
                }
            }
        }
    }
    Kokkos::deep_copy(ExecSpace(), coeff, h_coeff);
    ExecSpace().fence();
}

inline void dct2_reconstruct_x_all(
    int nfields, int k_start, int nz, int nx, int nmx, int nmy,
    const View2D<double>& Cx, const View2D<double>& Cx_u,
    const View4D<double>& coeff, const View4D<float>& row_x, const View3D<float>& row_u) {
    for (int field = 0; field < nfields; ++field) {
        if (field == 1) {
            Kokkos::parallel_for(
                "ffsl3d.idct2_xu",
                make_policy_3d({k_start, 0, 0}, {nz, nmy, nx + 1}),
                KOKKOS_LAMBDA(int k, int my, int i) {
                    double s = 0.0;
                    for (int mx = 0; mx < nmx; ++mx) s += coeff(1, k, my, mx) * Cx_u(mx, i);
                    row_u(k, my, i) = static_cast<float>(s);
                });
        } else {
            Kokkos::parallel_for(
                "ffsl3d.idct2_x",
                make_policy_3d({k_start, 0, 0}, {nz, nmy, nx}),
                KOKKOS_LAMBDA(int k, int my, int i) {
                    double s = 0.0;
                    for (int mx = 0; mx < nmx; ++mx) s += coeff(field, k, my, mx) * Cx(mx, i);
                    row_x(field, k, my, i) = static_cast<float>(s);
                });
        }
    }
}

}  // namespace

void Ffsl3DDycore::apply_davies_lbc(State& state, double dt) {
    const bool active = state.lbc.active &&
                        (grid_.cfg.bc_x == BoundaryType::Davies || grid_.cfg.bc_y == BoundaryType::Davies) &&
                        (mcfg_.davies_tau > 0.0);
    if (!active) return;

    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;
    const double dt_inv_tau = dt / mcfg_.davies_tau;
    const bool has_moist   = mcfg_.enable_microphysics;
    const bool has_ice     = mcfg_.enable_p3_ice;
    const bool has_2cat    = has_moist && has_ice && mcfg_.enable_p3_2cat_ice && state.has_p3_2cat();
    const bool has_3mom    = has_moist && has_ice && mcfg_.enable_p3_3mom_ice && state.has_p3_3mom();
    const bool has_3mom_c2 = has_3mom && has_2cat && state.has_p3_3mom_cat2();
    const bool has_smoke   = mcfg_.enable_smoke_tracer && state.has_smoke();

    auto dav    = davies_wt_;
    auto u      = state.u;
    auto v      = state.v;
    auto w      = state.w;
    auto thp    = state.theta_p;
    auto pip    = state.pi_p;
    auto qv     = state.qv;
    auto qc     = state.qc;
    auto nc     = state.nc;
    auto qr     = state.qr;
    auto nr     = state.nr;
    auto qi     = state.qi;
    auto qir    = state.qir;
    auto bir    = state.bir;
    auto ni     = state.ni;
    auto qi2    = state.qi2;
    auto qir2   = state.qir2;
    auto bir2   = state.bir2;
    auto ni2    = state.ni2;
    auto zi1    = state.zi1;
    auto zi2    = state.zi2;
    auto qsmk   = state.q_smoke;
    auto rdry   = rho_dry_;
    auto dphi_d = dphi_diab_;
    const bool has_dphi_d = (dphi_diab_.size() > 0);
    auto r_thb  = ref_.theta_bar;
    auto r_pib  = ref_.pi_bar;
    auto r_qvb  = ref_.qv_bar;

    auto u_tgt   = state.lbc.u_tgt;
    auto v_tgt   = state.lbc.v_tgt;
    auto w_tgt   = state.lbc.w_tgt;
    auto thp_tgt = state.lbc.theta_p_tgt;
    auto pip_tgt = state.lbc.pi_p_tgt;
    auto qv_tgt  = state.lbc.qv_tgt;
    auto g_gxw   = grid_.gx_w;
    auto g_gyw   = grid_.gy_w;
    auto g_msf   = grid_.msf;
    const bool has_y = (ny > 1);

    const bool use_dx = (grid_.cfg.bc_x == BoundaryType::Davies);
    const bool use_dy = (grid_.cfg.bc_y == BoundaryType::Davies);
    const int w_dav   = mcfg_.davies_width;
    if (w_dav <= 0) return;

    // Launch ONLY on the 4 non-overlapping Davies rim strips (~44x fewer threads on 3200x2560, zero nested lambdas!)
    const int wx    = use_dx ? std::min(w_dav, nx) : 0;
    const int ex_lo = use_dx ? std::max(wx, nx - wx) : nx;
    const int wy    = use_dy ? std::min(w_dav, ny) : 0;
    const int ny_lo = use_dy ? std::max(wy, ny - wy) : ny;

    const char* strip_labels[4] = {
        "ffsl3d.davies_west", "ffsl3d.davies_east",
        "ffsl3d.davies_south", "ffsl3d.davies_north"
    };
    const int strip_j0[4] = {0,     0,     0,  ny_lo};
    const int strip_j1[4] = {ny,    ny,    wy, ny};
    const int strip_i0[4] = {0,     ex_lo, wx, wx};
    const int strip_i1[4] = {wx,    nx,    ex_lo, ex_lo};

    for (int st = 0; st < 4; ++st) {
        const int j_lo = strip_j0[st], j_hi = strip_j1[st];
        const int i_lo = strip_i0[st], i_hi = strip_i1[st];
        if (j_lo >= j_hi || i_lo >= i_hi) continue;
        Kokkos::parallel_for(
            strip_labels[st],
            make_policy_4d({0, 0, j_lo, i_lo}, {ne, nz, j_hi, i_hi}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                const double wt = dav(j, i);
                if (wt <= 0.0) return;
                auto eval_cand_d_fac = [&](int jj, int ii) -> double {
                    const double f_base = Kokkos::min(1.0, dt_inv_tau * dav(jj, ii));
                    double r6_x = 0.0;
                    if (use_dx) {
                        const int dx_d = Kokkos::min(ii, nx - 1 - ii);
                        if (dx_d < w_dav) {
                            const double r  = (dx_d <= 0) ? 1.0 : static_cast<double>(w_dav - dx_d) / static_cast<double>(w_dav);
                            const double r2 = r * r;
                            r6_x = r2 * r2 * r2;
                        }
                    }
                    double r6_y = 0.0;
                    if (use_dy) {
                        const int dy_d = Kokkos::min(jj, ny - 1 - jj);
                        if (dy_d < w_dav) {
                            const double r  = (dy_d <= 0) ? 1.0 : static_cast<double>(w_dav - dy_d) / static_cast<double>(w_dav);
                            const double r2 = r * r;
                            r6_y = r2 * r2 * r2;
                        }
                    }
                    const double r6 = r6_x + r6_y - r6_x * r6_y;
                    return Kokkos::min(1.0, f_base + (1.0 - f_base) * r6);
                };
                const bool on_x_rim = use_dx && (i == 0 || i == nx - 1);
                const bool on_y_rim = use_dy && (j == 0 || j == ny - 1);
                // Smooth C^2 Davies relaxation + outer r^6 closure (eliminates 1.0 -> 0.27 step shock & corner crease)
                const double fac = (on_x_rim || on_y_rim) ? 1.0 : eval_cand_d_fac(j, i);
                const Real f_r   = static_cast<Real>(fac);
                const int gj = ng + j;
                const int gi = ng + i;

                const Real thp_t = thp_tgt(k, gj, gi);
                const Real pip_t = pip_tgt(k, gj, gi);
                const Real qv_t  = has_moist ? qv_tgt(k, gj, gi) : r_qvb(k, gj, gi);
                const bool hard_rim = (fac >= 1.0);
                thp(e, k, gj, gi) = hard_rim ? thp_t : (thp(e, k, gj, gi) + f_r * (thp_t - thp(e, k, gj, gi)));
                pip(e, k, gj, gi) = hard_rim ? pip_t : (pip(e, k, gj, gi) + f_r * (pip_t - pip(e, k, gj, gi)));
                if (has_dphi_d) {
                    dphi_d(e, k, j, i) = hard_rim ? Real(0.0) : (dphi_d(e, k, j, i) * (Real(1.0) - f_r));
                }
                if (has_moist) {
                    qv(e, k, gj, gi) = hard_rim ? qv_t : (qv(e, k, gj, gi) + f_r * (qv_t - qv(e, k, gj, gi)));
                    // Gentle Davies-rim hydrometeor damping prevents open-boundary inflow trapping;
                    // direct zero overwrite on hard_rim avoids NaN * 0.0 == NaN.
                    if (hard_rim) {
                        qc(e, k, gj, gi) = StorageReal(0.0f);
                        nc(e, k, gj, gi) = StorageReal(0.0f);
                        qr(e, k, gj, gi) = StorageReal(0.0f);
                        nr(e, k, gj, gi) = StorageReal(0.0f);
                        if (has_ice) {
                            qi(e, k, gj, gi)  = StorageReal(0.0f);
                            qir(e, k, gj, gi) = StorageReal(0.0f);
                            bir(e, k, gj, gi) = StorageReal(0.0f);
                            ni(e, k, gj, gi)  = StorageReal(0.0f);
                            if (has_2cat) {
                                qi2(e, k, gj, gi)  = StorageReal(0.0f);
                                qir2(e, k, gj, gi) = StorageReal(0.0f);
                                bir2(e, k, gj, gi) = StorageReal(0.0f);
                                ni2(e, k, gj, gi)  = StorageReal(0.0f);
                            }
                            if (has_3mom) {
                                zi1(e, k, gj, gi) = StorageReal(0.0f);
                                if (has_3mom_c2) zi2(e, k, gj, gi) = StorageReal(0.0f);
                            }
                        }
                    } else {
                        const Real keep_h = Real(1.0) - f_r;
                        qc(e, k, gj, gi)  = StorageReal(static_cast<Real>(qc(e, k, gj, gi)) * keep_h);
                        nc(e, k, gj, gi)  = StorageReal(static_cast<Real>(nc(e, k, gj, gi)) * keep_h);
                        qr(e, k, gj, gi)  = StorageReal(static_cast<Real>(qr(e, k, gj, gi)) * keep_h);
                        nr(e, k, gj, gi)  = StorageReal(static_cast<Real>(nr(e, k, gj, gi)) * keep_h);
                        if (has_ice) {
                            qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi(e, k, gj, gi)) * keep_h);
                            qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qir(e, k, gj, gi)) * keep_h);
                            bir(e, k, gj, gi) = StorageReal(static_cast<Real>(bir(e, k, gj, gi)) * keep_h);
                            ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni(e, k, gj, gi)) * keep_h);
                            if (has_2cat) {
                                qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi2(e, k, gj, gi)) * keep_h);
                                qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qir2(e, k, gj, gi)) * keep_h);
                                bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(bir2(e, k, gj, gi)) * keep_h);
                                ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni2(e, k, gj, gi)) * keep_h);
                            }
                            if (has_3mom) {
                                zi1(e, k, gj, gi) = StorageReal(static_cast<Real>(zi1(e, k, gj, gi)) * keep_h);
                                if (has_3mom_c2) {
                                    zi2(e, k, gj, gi) = StorageReal(static_cast<Real>(zi2(e, k, gj, gi)) * keep_h);
                                }
                            }
                        }
                    }
                }
                if (has_smoke) {
                    qsmk(e, k, gj, gi) = hard_rim
                                             ? StorageReal(0.0f)
                                             : StorageReal(static_cast<Real>(qsmk(e, k, gj, gi)) * (Real(1.0) - f_r));
                }
                const double rho_t = compute_ideal_rho(
                    static_cast<double>(r_thb(k, gj, gi)) + static_cast<double>(thp_t),
                    static_cast<double>(r_pib(k, gj, gi)) + static_cast<double>(pip_t),
                    static_cast<double>(qv_t));
                rdry(e, k, j, i) = hard_rim ? rho_t : (rdry(e, k, j, i) + fac * (rho_t - rdry(e, k, j, i)));

                // Symmetric face relaxation: outer faces (i=0, i=nx; j=0, j=ny) clamped to 1.0,
                // while interior face i=nx-1 matches mirror face i=1 (and j=ny-1 matches j=1).
                const Real fu_w = (use_dx && i == nx - 1 && !on_y_rim && nx > 1)
                                      ? static_cast<Real>(eval_cand_d_fac(j, nx - 2))
                                      : f_r;
                const Real u_tw = u_tgt(k, gj, gi);
                u(e, k, gj, gi) = (fu_w >= Real(1.0)) ? u_tw : (u(e, k, gj, gi) + fu_w * (u_tw - u(e, k, gj, gi)));
                if (i == nx - 1) {
                    const Real fu_e = (use_dx || on_y_rim) ? Real(1.0) : f_r;
                    const Real u_te = u_tgt(k, gj, gi + 1);
                    u(e, k, gj, gi + 1) = (fu_e >= Real(1.0)) ? u_te : (u(e, k, gj, gi + 1) + fu_e * (u_te - u(e, k, gj, gi + 1)));
                }
                const Real fv_s = (use_dy && j == ny - 1 && !on_x_rim && ny > 1)
                                      ? static_cast<Real>(eval_cand_d_fac(ny - 2, i))
                                      : f_r;
                const Real v_ts = v_tgt(k, gj, gi);
                v(e, k, gj, gi) = (fv_s >= Real(1.0)) ? v_ts : (v(e, k, gj, gi) + fv_s * (v_ts - v(e, k, gj, gi)));
                if (j == ny - 1) {
                    const Real fv_n = (use_dy || on_x_rim) ? Real(1.0) : f_r;
                    const Real v_tn = v_tgt(k, gj + 1, gi);
                    v(e, k, gj + 1, gi) = (fv_n >= Real(1.0)) ? v_tn : (v(e, k, gj + 1, gi) + fv_n * (v_tn - v(e, k, gj + 1, gi)));
                }
                // Full Davies rim kinematic-slip w relaxation (X-1):
                // relax w toward w_tgt + w_kin = w_tgt + m*(u_tgt*gx_w + v_tgt*gy_w) across the ENTIRE
                // sloped Davies buffer (dist_rim < w_dav), with outer 4-cell taper for steep boundary cliffs.
                // Prevents relaxing sloped dist_rim = 4..w_dav-1 toward w = 0 (which injected 78 m/s omega shocks!).
                int dist_rim = w_dav;
                if (use_dx) dist_rim = Kokkos::min(dist_rim, Kokkos::min(i, nx - 1 - i));
                if (use_dy) dist_rim = Kokkos::min(dist_rim, Kokkos::min(j, ny - 1 - j));

                if (k == 0) {
                    const Real gxw0 = g_gxw(0, gj, gi);
                    const Real gyw0 = has_y ? g_gyw(0, gj, gi) : Real(0.0);
                    const Real f_w0 = (dist_rim <= 3)
                                          ? Kokkos::max(f_r, Real(1.0) - Real(0.22) * static_cast<Real>(dist_rim))
                                          : f_r;
                    if (gxw0 != Real(0.0) || gyw0 != Real(0.0)) {
                        const Real mc = g_msf(gj, gi);
                        const Real u0 = Real(0.5) * (u_tgt(0, gj, gi) + u_tgt(0, gj, gi + 1));
                        const Real v0 = has_y ? Real(0.5) * (v_tgt(0, gj, gi) + v_tgt(0, gj + 1, gi)) : Real(0.0);
                        const Real w_kin0 = mc * (u0 * gxw0 + v0 * gyw0);
                        w(e, 0, gj, gi) = (f_w0 >= Real(1.0)) ? w_kin0 : (w(e, 0, gj, gi) + f_w0 * (w_kin0 - w(e, 0, gj, gi)));
                    } else if (f_w0 >= Real(1.0)) {
                        w(e, 0, gj, gi) = Real(0.0);
                    }
                } else {
                    const Real gxk = g_gxw(k, gj, gi);
                    const Real gyk = has_y ? g_gyw(k, gj, gi) : Real(0.0);
                    Real w_ref = w_tgt(k, gj, gi);
                    if (gxk != Real(0.0) || gyk != Real(0.0)) {
                        const Real mc = g_msf(gj, gi);
                        const Real u_lo = Real(0.5) * (u_tgt(k - 1, gj, gi) + u_tgt(k - 1, gj, gi + 1));
                        const Real u_hi = Real(0.5) * (u_tgt(k,     gj, gi) + u_tgt(k,     gj, gi + 1));
                        const Real v_lo = has_y ? Real(0.5) * (v_tgt(k - 1, gj, gi) + v_tgt(k - 1, gj + 1, gi)) : Real(0.0);
                        const Real v_hi = has_y ? Real(0.5) * (v_tgt(k,     gj, gi) + v_tgt(k,     gj + 1, gi)) : Real(0.0);
                        w_ref += mc * (Real(0.5) * (u_lo + u_hi) * gxk + Real(0.5) * (v_lo + v_hi) * gyk);
                    }
                    const Real f_w = (dist_rim <= 3)
                                         ? Kokkos::max(f_r, Real(1.0) - Real(0.22) * static_cast<Real>(dist_rim))
                                         : f_r;
                    w(e, k, gj, gi) = (f_w >= Real(1.0)) ? w_ref : (w(e, k, gj, gi) + f_w * (w_ref - w(e, k, gj, gi)));
                }
            });
    }
}

void Ffsl3DDycore::ensure_dct2_tables(int req_nmx, int req_nmy, int req_nfields) {
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    if (nx <= 0 || ny <= 0 || nz <= 0 || req_nmx <= 0 || req_nmy <= 0 || req_nfields <= 0) return;

    const bool mpi_dist = (mpi_halo_ != nullptr && mpi_halo_->is_distributed());
    const int gnx = mpi_dist ? std::max(nx, mpi_halo_->global_nx())
                             : ((dct_global_nx_ > 0) ? dct_global_nx_ : nx);
    const int gny = mpi_dist ? std::max(ny, mpi_halo_->global_ny())
                             : ((dct_global_ny_ > 0) ? dct_global_ny_ : ny);
    const int is0 = mpi_dist ? mpi_halo_->i_start() : dct_i_start_;
    const int js0 = mpi_dist ? mpi_halo_->j_start() : dct_j_start_;

    const bool domain_changed = (gnx != dct_cached_gnx_) || (gny != dct_cached_gny_) ||
                                (is0 != dct_cached_is0_) || (js0 != dct_cached_js0_);

    const int cap_mx = std::min(gnx, std::max(domain_changed ? 0 : dct_cap_mx_, req_nmx));
    const int cap_my = std::min(gny, std::max(domain_changed ? 0 : dct_cap_my_, req_nmy));
    const int cap_nf = std::max(dct_cap_fields_, req_nfields);
    if (!domain_changed && cap_mx == dct_cap_mx_ && cap_my == dct_cap_my_ && cap_nf == dct_cap_fields_ &&
        d_nudge_cx_.size() > 0 && d_nudge_cy_.size() > 0 &&
        d_nudge_cx_u_.size() > 0 && d_nudge_cy_v_.size() > 0) {
        return;
    }

    const bool per_x = (grid_.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid_.cfg.bc_y == BoundaryType::Periodic);

    if (domain_changed || cap_mx != dct_cap_mx_ || d_nudge_cx_.size() == 0 || d_nudge_cx_u_.size() == 0) {
        d_nudge_cx_   = View2D<double>("ffsl3d.nudge_cx", cap_mx, nx);
        d_nudge_cx_u_ = View2D<double>("ffsl3d.nudge_cx_u", cap_mx, nx + 1);
        auto h_cx   = Kokkos::create_mirror_view(d_nudge_cx_);
        auto h_cx_u = Kokkos::create_mirror_view(d_nudge_cx_u_);
        for (int mx = 0; mx < cap_mx; ++mx) {
            const double norm = (mx == 0) ? std::sqrt(1.0 / gnx) : std::sqrt(2.0 / gnx);
            auto cx_at = [&](int ig) {
                const int ic = per_x ? ((ig % gnx + gnx) % gnx) : std::max(0, std::min(gnx - 1, ig));
                return norm * std::cos(phys::pi_num * mx * (static_cast<double>(ic) + 0.5) / gnx);
            };
            for (int i = 0; i < nx; ++i) {
                h_cx(mx, i) = cx_at(is0 + i);
            }
            for (int i = 0; i <= nx; ++i) {
                h_cx_u(mx, i) = 0.5 * (cx_at(is0 + i - 1) + cx_at(is0 + i));
            }
        }
        Kokkos::deep_copy(ExecSpace(), d_nudge_cx_, h_cx);
        Kokkos::deep_copy(ExecSpace(), d_nudge_cx_u_, h_cx_u);
        ExecSpace().fence();
    }
    if (domain_changed || cap_my != dct_cap_my_ || d_nudge_cy_.size() == 0 || d_nudge_cy_v_.size() == 0) {
        d_nudge_cy_   = View2D<double>("ffsl3d.nudge_cy", cap_my, ny);
        d_nudge_cy_v_ = View2D<double>("ffsl3d.nudge_cy_v", cap_my, ny + 1);
        auto h_cy   = Kokkos::create_mirror_view(d_nudge_cy_);
        auto h_cy_v = Kokkos::create_mirror_view(d_nudge_cy_v_);
        for (int my = 0; my < cap_my; ++my) {
            const double norm = (my == 0) ? std::sqrt(1.0 / gny) : std::sqrt(2.0 / gny);
            auto cy_at = [&](int jg) {
                const int jc = per_y ? ((jg % gny + gny) % gny) : std::max(0, std::min(gny - 1, jg));
                return norm * std::cos(phys::pi_num * my * (static_cast<double>(jc) + 0.5) / gny);
            };
            for (int j = 0; j < ny; ++j) {
                h_cy(my, j) = cy_at(js0 + j);
            }
            for (int j = 0; j <= ny; ++j) {
                h_cy_v(my, j) = 0.5 * (cy_at(js0 + j - 1) + cy_at(js0 + j));
            }
        }
        Kokkos::deep_copy(ExecSpace(), d_nudge_cy_, h_cy);
        Kokkos::deep_copy(ExecSpace(), d_nudge_cy_v_, h_cy_v);
        ExecSpace().fence();
    }
    if (cap_my != dct_cap_my_ || d_nudge_tmp_y_.size() == 0) {
        d_nudge_tmp_y_ = View3D<double>("ffsl3d.nudge_tmp_y", nz, cap_my, nx);
    }
    if (cap_mx != dct_cap_mx_ || cap_my != dct_cap_my_ || cap_nf != dct_cap_fields_ || d_nudge_coeff_.size() == 0) {
        d_nudge_coeff_ = View4D<double>("ffsl3d.nudge_coeff", cap_nf, nz, cap_my, cap_mx);
    }
    if (cap_my != dct_cap_my_ || cap_nf != dct_cap_fields_ || d_nudge_row_x_.size() == 0) {
        d_nudge_row_x_ = View4D<float>("ffsl3d.nudge_row_x", cap_nf, nz, cap_my, nx);
    }
    if (cap_my != dct_cap_my_ || d_nudge_row_u_.size() == 0) {
        d_nudge_row_u_ = View3D<float>("ffsl3d.nudge_row_u", nz, cap_my, nx + 1);
    }
    dct_cap_mx_     = cap_mx;
    dct_cap_my_     = cap_my;
    dct_cap_fields_ = cap_nf;
    dct_cached_gnx_ = gnx;
    dct_cached_gny_ = gny;
    dct_cached_is0_ = is0;
    dct_cached_js0_ = js0;
}

void Ffsl3DDycore::apply_spectral_nudging(State& state, double dt) {
    const double tau_s = (spec_nudge_tau_s_ > 0.0) ? spec_nudge_tau_s_ : mcfg_.spectral_nudge_tau;
    if (!mcfg_.enable_spectral_nudging || !state.lbc.active ||
        tau_s <= 0.0 || mcfg_.spectral_nudge_wavelength_m <= 0.0) {
        return;
    }

    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;
    if (ne <= 0 || nx <= 0 || ny <= 0 || nz <= 0) return;

    const int k_start = nudge_k_start_;
    if (k_start >= nz) return;

    const bool mpi_dist = (mpi_halo_ != nullptr && mpi_halo_->is_distributed());
    const int gnx = mpi_dist ? std::max(nx, mpi_halo_->global_nx())
                             : ((dct_global_nx_ > 0) ? dct_global_nx_ : nx);
    const int gny = mpi_dist ? std::max(ny, mpi_halo_->global_ny())
                             : ((dct_global_ny_ > 0) ? dct_global_ny_ : ny);
    const int is0 = mpi_dist ? mpi_halo_->i_start() : dct_i_start_;
    const int js0 = mpi_dist ? mpi_halo_->j_start() : dct_j_start_;

    const double Lx_g = static_cast<double>(gnx) * grid_.cfg.dx;
    const double Ly_g = static_cast<double>(gny) * grid_.cfg.dy;
    const int kx_max  = std::min(12, std::min(gnx - 1, std::max(0, static_cast<int>(std::floor(2.0 * Lx_g / mcfg_.spectral_nudge_wavelength_m)))));
    const int ky_max  = std::min(12, std::min(gny - 1, std::max(0, static_cast<int>(std::floor(2.0 * Ly_g / mcfg_.spectral_nudge_wavelength_m)))));
    const int nmx = kx_max + 1;
    const int nmy = ky_max + 1;
    if (nmx <= 0 || nmy <= 0) return;
    nudge_nmx_ = nmx;
    nudge_nmy_ = nmy;
    ensure_dct2_tables(nmx, nmy, 3);

    const double inv_2lx = 1.0 / (2.0 * Lx_g);
    const double inv_2ly = 1.0 / (2.0 * Ly_g);
    const double k_lo    = 1.0 / mcfg_.spectral_nudge_wavelength_m;
    const double k_hi    = 0.5 * k_lo; // Smooth raised-cosine rolloff over [L_c, 2*L_c] (zero Gibbs ringing!)

    const double inv_tau   = dt / tau_s;
    const float  inv_tau_f = static_cast<float>(inv_tau);
    const float  half_pi_f = 0.5f * static_cast<float>(phys::pi_num);
    const double inv_ne    = 1.0 / static_cast<double>(ne);

    // Global-aligned cell-width-weighted strided DCT-II projection for low synoptic modes:
    // every global sample falls in exactly one rank -> bit-exact 1-GPU vs multi-GPU parity!
    const int sx = std::max(1, gnx / 256);
    const int sy = std::max(1, gny / 256);
    int is_beg = 0, is_end = 0, js_beg = 0, js_end = 0;
    dct2_find_local_stride_range(gnx, is0, nx, sx, is_beg, is_end);
    dct2_find_local_stride_range(gny, js0, ny, sy, js_beg, js_end);
    const int nsx_loc = std::max(0, is_end - is_beg);
    const int nsy_loc = std::max(0, js_end - js_beg);

    auto g_zs    = grid_.z_s;
    auto g_htopo = grid_.h_topo;
    auto Cx      = d_nudge_cx_;
    auto Cy      = d_nudge_cy_;
    auto Cx_u    = d_nudge_cx_u_;
    auto Cy_v    = d_nudge_cy_v_;
    auto tmp_y   = d_nudge_tmp_y_;
    auto coeff   = d_nudge_coeff_;
    auto row_x   = d_nudge_row_x_;
    auto row_u   = d_nudge_row_u_;

    auto v_u     = state.u;
    auto v_v     = state.v;
    auto v_thp   = state.theta_p;
    auto v_utgt  = state.lbc.u_tgt;
    auto v_vtgt  = state.lbc.v_tgt;
    auto v_thtgt = state.lbc.theta_p_tgt;

    // Ensemble-Safe Nudging:
    //   - When n_ens > 1 and !spec_nudge_per_member_lbc_, project (LBC - ensemble_mean) ONCE and apply
    //     the IDENTICAL large-scale increment to every member e = 0..ne-1 (100% spread preservation!).
    //   - When n_ens == 1 or per-member LBC mode is enabled, nudge each member individually.
    const bool mean_only = (ne > 1) && !spec_nudge_per_member_lbc_;
    const int  n_passes  = mean_only ? 1 : ne;

    for (int pass = 0; pass < n_passes; ++pass) {
        const int e_pass = pass;
        for (int field = 0; field < 3; ++field) {
            if (nsx_loc > 0 && nsy_loc > 0) {
                Kokkos::parallel_for(
                    "ffsl3d.nudge_dct_y",
                    make_policy_3d({k_start, 0, 0}, {nz, nmy, nsx_loc}),
                    KOKKOS_LAMBDA(int k, int my, int is_l) {
                        const int is_g = is_beg + is_l;
                        const int i_g  = Kokkos::min(gnx - 1, is_g * sx + sx / 2);
                        const int i    = i_g - is0;
                        const int gi   = ng + i;
                        double acc = 0.0;
                        for (int js_l = 0; js_l < nsy_loc; ++js_l) {
                            const int js_g   = js_beg + js_l;
                            const int j_g    = Kokkos::min(gny - 1, js_g * sy + sy / 2);
                            const int j      = j_g - js0;
                            const int gj     = ng + j;
                            const double w_j = static_cast<double>(Kokkos::min(gny, (js_g + 1) * sy) - js_g * sy);
                            double fc_val  = 0.0;
                            double tgt_val = 0.0;
                            if (field == 0) {
                                tgt_val = static_cast<double>(v_thtgt(k, gj, gi));
                                if (mean_only) {
                                    for (int e = 0; e < ne; ++e) fc_val += static_cast<double>(v_thp(e, k, gj, gi));
                                    fc_val *= inv_ne;
                                } else {
                                    fc_val = static_cast<double>(v_thp(e_pass, k, gj, gi));
                                }
                            } else if (field == 1) {
                                tgt_val = 0.5 * (static_cast<double>(v_utgt(k, gj, gi)) +
                                                 static_cast<double>(v_utgt(k, gj, gi + 1)));
                                if (mean_only) {
                                    for (int e = 0; e < ne; ++e) {
                                        fc_val += 0.5 * (static_cast<double>(v_u(e, k, gj, gi)) +
                                                         static_cast<double>(v_u(e, k, gj, gi + 1)));
                                    }
                                    fc_val *= inv_ne;
                                } else {
                                    fc_val = 0.5 * (static_cast<double>(v_u(e_pass, k, gj, gi)) +
                                                    static_cast<double>(v_u(e_pass, k, gj, gi + 1)));
                                }
                            } else {
                                tgt_val = 0.5 * (static_cast<double>(v_vtgt(k, gj, gi)) +
                                                 static_cast<double>(v_vtgt(k, gj + 1, gi)));
                                if (mean_only) {
                                    for (int e = 0; e < ne; ++e) {
                                        fc_val += 0.5 * (static_cast<double>(v_v(e, k, gj, gi)) +
                                                         static_cast<double>(v_v(e, k, gj + 1, gi)));
                                    }
                                    fc_val *= inv_ne;
                                } else {
                                    fc_val = 0.5 * (static_cast<double>(v_v(e_pass, k, gj, gi)) +
                                                    static_cast<double>(v_v(e_pass, k, gj + 1, gi)));
                                }
                            }
                            acc += (w_j * Cy(my, j)) * (tgt_val - fc_val);
                        }
                        tmp_y(k, my, is_l) = acc;
                    });
            }

            dct2_project_x_global(
                field, k_start, nz, gnx, is0, nmx, nmy, sx, is_beg, nsx_loc, nsy_loc,
                inv_2lx, inv_2ly, k_lo, k_hi, Cx, tmp_y, coeff);
        }

        // Single batched MPI_Allreduce across all 3 * (nz - k_start) * nmy * nmx global DCT-II coefficients!
        dct2_allreduce_coeffs_mpi(mpi_halo_, 3, k_start, nz, nmy, nmx, coeff);

        // Pass 3: Reconstruct X rows (cell-centered for thp/v, exact staggered global midpoint for u)
        dct2_reconstruct_x_all(3, k_start, nz, nx, nmx, nmy, Cx, Cx_u, coeff, row_x, row_u);

        // Fused Pass 4 for (thp, u, v) starting at k_start (> 1400 m) with FP32 sinf!
        // Shares g_zs, g_htopo, and Cy/Cy_v loads across all 3 fields & all ensemble members!
        Kokkos::parallel_for(
            "ffsl3d.nudge_apply_fused",
            make_policy_3d({k_start, 0, 0}, {nz, ny + 1, nx + 1}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const bool in_j = (j < ny);
                const bool in_i = (i < nx);
                if (!in_j && !in_i) return;

                if (in_j && in_i) {
                    const int gj = ng + j, gi = ng + i;
                    const float z_agl_c = static_cast<float>(g_zs(k, gj, gi) - g_htopo(gj, gi));
                    if (z_agl_c > 1500.0f) {
                        const float f   = Kokkos::min(1.0f, (z_agl_c - 1500.0f) * (1.0f / 2000.0f));
                        const float s   = Kokkos::sin(half_pi_f * f);
                        const float fac = Kokkos::min(0.5f, inv_tau_f * (s * s));
                        float d_th = 0.0f;
                        for (int my = 0; my < nmy; ++my) {
                            d_th += static_cast<float>(Cy(my, j)) * row_x(0, k, my, i);
                        }
                        const Real inc = static_cast<Real>(fac * d_th);
                        if (mean_only) {
                            for (int e = 0; e < ne; ++e) v_thp(e, k, gj, gi) += inc;
                        } else {
                            v_thp(e_pass, k, gj, gi) += inc;
                        }
                    }
                }
                if (in_j) {
                    const int gj  = ng + j;
                    const int gil = ng + ((i > 0) ? (i - 1) : 0);
                    const int gir = ng + ((i < nx) ? i : (nx - 1));
                    const float z_agl_u = 0.5f * (static_cast<float>(g_zs(k, gj, gil) - g_htopo(gj, gil)) +
                                                  static_cast<float>(g_zs(k, gj, gir) - g_htopo(gj, gir)));
                    if (z_agl_u > 1500.0f) {
                        const float f   = Kokkos::min(1.0f, (z_agl_u - 1500.0f) * (1.0f / 2000.0f));
                        const float s   = Kokkos::sin(half_pi_f * f);
                        const float fac = Kokkos::min(0.5f, inv_tau_f * (s * s));
                        float d_u = 0.0f;
                        for (int my = 0; my < nmy; ++my) {
                            d_u += static_cast<float>(Cy(my, j)) * row_u(k, my, i);
                        }
                        const Real inc = static_cast<Real>(fac * d_u);
                        if (mean_only) {
                            for (int e = 0; e < ne; ++e) v_u(e, k, gj, ng + i) += inc;
                        } else {
                            v_u(e_pass, k, gj, ng + i) += inc;
                        }
                    }
                }
                if (in_i) {
                    const int gi  = ng + i;
                    const int gjs = ng + ((j > 0) ? (j - 1) : 0);
                    const int gjn = ng + ((j < ny) ? j : (ny - 1));
                    const float z_agl_v = 0.5f * (static_cast<float>(g_zs(k, gjs, gi) - g_htopo(gjs, gi)) +
                                                  static_cast<float>(g_zs(k, gjn, gi) - g_htopo(gjn, gi)));
                    if (z_agl_v > 1500.0f) {
                        const float f   = Kokkos::min(1.0f, (z_agl_v - 1500.0f) * (1.0f / 2000.0f));
                        const float s   = Kokkos::sin(half_pi_f * f);
                        const float fac = Kokkos::min(0.5f, inv_tau_f * (s * s));
                        float d_v = 0.0f;
                        for (int my = 0; my < nmy; ++my) {
                            d_v += static_cast<float>(Cy_v(my, j)) * row_x(2, k, my, i);
                        }
                        const Real inc = static_cast<Real>(fac * d_v);
                        if (mean_only) {
                            for (int e = 0; e < ne; ++e) v_v(e, k, ng + j, gi) += inc;
                        } else {
                            v_v(e_pass, k, ng + j, gi) += inc;
                        }
                    }
                }
            });
    }
}

void Ffsl3DDycore::apply_large_scale_blend(State& state, const State& parent,
                                           double alpha_blend,
                                           double lambda_lo_m,
                                           double lambda_hi_m) {
    const double alpha = std::max(0.0, std::min(1.0, alpha_blend));
    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;
    if (alpha <= 0.0 || ne <= 0 || nx <= 0 || ny <= 0 || nz <= 0 || parent.n_ens <= 0 ||
        parent.nz != nz || parent.ny_tot != state.ny_tot || parent.nx_tot != state.nx_tot) {
        return;
    }

    const int k_start = std::max(0, nudge_k_start_ - 1);
    if (k_start >= nz) return;

    const bool mpi_dist = (mpi_halo_ != nullptr && mpi_halo_->is_distributed());
    const int gnx = mpi_dist ? std::max(nx, mpi_halo_->global_nx())
                             : ((dct_global_nx_ > 0) ? dct_global_nx_ : nx);
    const int gny = mpi_dist ? std::max(ny, mpi_halo_->global_ny())
                             : ((dct_global_ny_ > 0) ? dct_global_ny_ : ny);
    const int is0 = mpi_dist ? mpi_halo_->i_start() : dct_i_start_;
    const int js0 = mpi_dist ? mpi_halo_->j_start() : dct_j_start_;

    const double Lx     = static_cast<double>(gnx) * grid_.cfg.dx;
    const double Ly     = static_cast<double>(gny) * grid_.cfg.dy;
    const double lam_lo = std::max(2.0 * std::max(grid_.cfg.dx, grid_.cfg.dy), lambda_lo_m);
    const double lam_hi = std::max(lam_lo * 1.0001, lambda_hi_m);
    const double k_lo   = 1.0 / lam_lo;
    const double k_hi   = 1.0 / lam_hi;
    const double inv_2lx = 1.0 / (2.0 * Lx);
    const double inv_2ly = 1.0 / (2.0 * Ly);

    const int nmx = std::min(gnx, std::min(64, std::max(0, static_cast<int>(std::floor(2.0 * Lx / lam_lo))) + 1));
    const int nmy = std::min(gny, std::min(64, std::max(0, static_cast<int>(std::floor(2.0 * Ly / lam_lo))) + 1));
    const bool has_moist = mcfg_.enable_microphysics;
    const int nfields = has_moist ? 4 : 3;
    ensure_dct2_tables(nmx, nmy, nfields);

    // Global-aligned strided DCT-II projection (>= 8 samples per highest mode half-wavelength -> zero aliasing!)
    const int sx = std::max(1, std::min(gnx / 256, gnx / std::max(1, 8 * nmx)));
    const int sy = std::max(1, std::min(gny / 256, gny / std::max(1, 8 * nmy)));
    int is_beg = 0, is_end = 0, js_beg = 0, js_end = 0;
    dct2_find_local_stride_range(gnx, is0, nx, sx, is_beg, is_end);
    dct2_find_local_stride_range(gny, js0, ny, sy, js_beg, js_end);
    const int nsx_loc = std::max(0, is_end - is_beg);
    const int nsy_loc = std::max(0, js_end - js_beg);

    const double inv_ne    = 1.0 / static_cast<double>(ne);
    const float  alpha_f   = static_cast<float>(alpha);
    const float  half_pi_f = 0.5f * static_cast<float>(phys::pi_num);
    const Real   p0_r      = static_cast<Real>(phys::p0);
    const Real   cp_rd_r   = static_cast<Real>(phys::cp / phys::Rd);
    const bool   per_x     = (grid_.cfg.bc_x == BoundaryType::Periodic);
    const bool   per_y     = (grid_.cfg.bc_y == BoundaryType::Periodic);

    auto g_zs    = grid_.z_s;
    auto g_htopo = grid_.h_topo;
    auto r_thb   = ref_.theta_bar;
    auto r_pib   = ref_.pi_bar;
    auto Cx      = d_nudge_cx_;
    auto Cy      = d_nudge_cy_;
    auto Cx_u    = d_nudge_cx_u_;
    auto Cy_v    = d_nudge_cy_v_;
    auto tmp_y   = d_nudge_tmp_y_;
    auto coeff   = d_nudge_coeff_;
    auto row_x   = d_nudge_row_x_;
    auto row_u   = d_nudge_row_u_;

    auto v_u     = state.u;
    auto v_v     = state.v;
    auto v_thp   = state.theta_p;
    auto v_pip   = state.pi_p;
    auto v_qv    = state.qv;
    auto p_u     = parent.u;
    auto p_v     = parent.v;
    auto p_thp   = parent.theta_p;
    auto p_qv    = parent.qv;

    // Project mean-only large-scale difference (parent - mean(fcst)) for {theta_p, u, v, [qv]}
    for (int field = 0; field < nfields; ++field) {
        if (nsx_loc > 0 && nsy_loc > 0) {
            Kokkos::parallel_for(
                "ffsl3d.blend_dct_y",
                make_policy_3d({k_start, 0, 0}, {nz, nmy, nsx_loc}),
                KOKKOS_LAMBDA(int k, int my, int is_l) {
                    const int is_g = is_beg + is_l;
                    const int i_g  = Kokkos::min(gnx - 1, is_g * sx + sx / 2);
                    const int i    = i_g - is0;
                    const int gi   = ng + i;
                    double acc = 0.0;
                    for (int js_l = 0; js_l < nsy_loc; ++js_l) {
                        const int js_g   = js_beg + js_l;
                        const int j_g    = Kokkos::min(gny - 1, js_g * sy + sy / 2);
                        const int j      = j_g - js0;
                        const int gj     = ng + j;
                        const double w_j = static_cast<double>(Kokkos::min(gny, (js_g + 1) * sy) - js_g * sy);
                        double fc_mean = 0.0;
                        double par_val = 0.0;
                        if (field == 0) {
                            for (int e = 0; e < ne; ++e) fc_mean += static_cast<double>(v_thp(e, k, gj, gi));
                            par_val = static_cast<double>(p_thp(0, k, gj, gi));
                        } else if (field == 1) {
                            for (int e = 0; e < ne; ++e) {
                                fc_mean += 0.5 * (static_cast<double>(v_u(e, k, gj, gi)) +
                                                  static_cast<double>(v_u(e, k, gj, gi + 1)));
                            }
                            par_val = 0.5 * (static_cast<double>(p_u(0, k, gj, gi)) +
                                             static_cast<double>(p_u(0, k, gj, gi + 1)));
                        } else if (field == 2) {
                            for (int e = 0; e < ne; ++e) {
                                fc_mean += 0.5 * (static_cast<double>(v_v(e, k, gj, gi)) +
                                                  static_cast<double>(v_v(e, k, gj + 1, gi)));
                            }
                            par_val = 0.5 * (static_cast<double>(p_v(0, k, gj, gi)) +
                                             static_cast<double>(p_v(0, k, gj + 1, gi)));
                        } else {
                            for (int e = 0; e < ne; ++e) fc_mean += Kokkos::max(0.0, static_cast<double>(v_qv(e, k, gj, gi)));
                            par_val = Kokkos::max(0.0, static_cast<double>(p_qv(0, k, gj, gi)));
                        }
                        acc += (w_j * Cy(my, j)) * (par_val - fc_mean * inv_ne);
                    }
                    tmp_y(k, my, is_l) = acc;
                });
        }

        dct2_project_x_global(
            field, k_start, nz, gnx, is0, nmx, nmy, sx, is_beg, nsx_loc, nsy_loc,
            inv_2lx, inv_2ly, k_lo, k_hi, Cx, tmp_y, coeff);
    }

    // Single batched MPI_Allreduce across all nfields * (nz - k_start) * nmy * nmx global DCT-II coefficients
    dct2_allreduce_coeffs_mpi(mpi_halo_, nfields, k_start, nz, nmy, nmx, coeff);

    // Reconstruct X rows (cell-centered for thp/v/qv, exact global midpoint for staggered u)
    dct2_reconstruct_x_all(nfields, k_start, nz, nx, nmx, nmy, Cx, Cx_u, coeff, row_x, row_u);

    // Apply identical mean-preserving large-scale increment to all ensemble members e = 0..ne-1
    // with vertical PBL protection W_z = 0 (z_agl <= 1.5 km) -> sin^2 -> 1.0 (z_agl >= 3.0 km)
    Kokkos::parallel_for(
        "ffsl3d.blend_apply_fused",
        make_policy_3d({k_start, 0, 0}, {nz, ny + 1, nx + 1}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const bool in_j = (j < ny);
            const bool in_i = (i < nx);
            if (!in_j && !in_i) return;

            if (in_j && in_i) {
                const int gj = ng + j, gi = ng + i;
                const float z_agl_c = static_cast<float>(g_zs(k, gj, gi) - g_htopo(gj, gi));
                if (z_agl_c > 1500.0f) {
                    const float f   = Kokkos::min(1.0f, (z_agl_c - 1500.0f) * (1.0f / 1500.0f));
                    const float s   = Kokkos::sin(half_pi_f * f);
                    const float fac = alpha_f * (s * s);
                    float d_th = 0.0f;
                    float d_qv = 0.0f;
                    for (int my = 0; my < nmy; ++my) {
                        const float cy_mj = static_cast<float>(Cy(my, j));
                        d_th += cy_mj * row_x(0, k, my, i);
                        if (has_moist) d_qv += cy_mj * row_x(3, k, my, i);
                    }
                    const Real dth_r = static_cast<Real>(fac * d_th);
                    const Real dqv_r = static_cast<Real>(fac * d_qv);
                    for (int e = 0; e < ne; ++e) {
                        v_thp(e, k, gj, gi) += dth_r;
                        if (has_moist) {
                            const Real th_new = r_thb(k, gj, gi) + v_thp(e, k, gj, gi);
                            const Real pi_tot = Kokkos::max(Real(0.05), r_pib(k, gj, gi) + v_pip(e, k, gj, gi));
                            const Real T_new  = th_new * pi_tot;
                            const Real p_new  = p0_r * Kokkos::pow(pi_tot, cp_rd_r);
                            const Real qsat   = echo::microphysics::qsat_from_es(
                                echo::microphysics::esat_liquid(T_new), p_new);
                            const Real qv_old = Kokkos::max(Real(0.0), v_qv(e, k, gj, gi));
                            Real qv_new = Kokkos::max(Real(0.0), qv_old + dqv_r);
                            if (dqv_r > Real(0.0) && qv_new > qsat) qv_new = Kokkos::max(qv_old, qsat);
                            v_qv(e, k, gj, gi) = qv_new;
                        }
                    }
                }
            }
            if (in_j) {
                const int gj = ng + j;
                const int il = (i > 0) ? (i - 1) : (per_x ? (nx - 1) : 0);
                const int ir = (i < nx) ? i : (per_x ? 0 : (nx - 1));
                const int gil = ng + il, gir = ng + ir;
                const float z_agl_u = 0.5f * (static_cast<float>(g_zs(k, gj, gil) - g_htopo(gj, gil)) +
                                              static_cast<float>(g_zs(k, gj, gir) - g_htopo(gj, gir)));
                if (z_agl_u > 1500.0f) {
                    const float f   = Kokkos::min(1.0f, (z_agl_u - 1500.0f) * (1.0f / 1500.0f));
                    const float s   = Kokkos::sin(half_pi_f * f);
                    const float fac = alpha_f * (s * s);
                    float d_u = 0.0f;
                    for (int my = 0; my < nmy; ++my) {
                        d_u += static_cast<float>(Cy(my, j)) * row_u(k, my, i);
                    }
                    const Real du_r = static_cast<Real>(fac * d_u);
                    for (int e = 0; e < ne; ++e) v_u(e, k, gj, ng + i) += du_r;
                }
            }
            if (in_i) {
                const int gi = ng + i;
                const int js = (j > 0) ? (j - 1) : (per_y ? (ny - 1) : 0);
                const int jn = (j < ny) ? j : (per_y ? 0 : (ny - 1));
                const int gjs = ng + js, gjn = ng + jn;
                const float z_agl_v = 0.5f * (static_cast<float>(g_zs(k, gjs, gi) - g_htopo(gjs, gi)) +
                                              static_cast<float>(g_zs(k, gjn, gi) - g_htopo(gjn, gi)));
                if (z_agl_v > 1500.0f) {
                    const float f   = Kokkos::min(1.0f, (z_agl_v - 1500.0f) * (1.0f / 1500.0f));
                    const float s   = Kokkos::sin(half_pi_f * f);
                    const float fac = alpha_f * (s * s);
                    float d_v = 0.0f;
                    for (int my = 0; my < nmy; ++my) {
                        d_v += static_cast<float>(Cy_v(my, j)) * row_x(2, k, my, i);
                    }
                    const Real dv_r = static_cast<Real>(fac * d_v);
                    for (int e = 0; e < ne; ++e) v_v(e, k, ng + j, gi) += dv_r;
                }
            }
        });

    // Mandatory re-enforce exact discrete vertical hydrostatic pi_p anchored at k=0
    // (preserving surface pressure while eliminating Step-1 Lamb waves) & resync conservative rho_dry_!
    hydrostatic_terrain_rebalance(grid_, ref_, state, has_moist, /*anchor_surface=*/true);
    sync_rho_dry_after_iau(state);
    reset_ab2_history();
    bc::fill_dynamics_halos(state, grid_.cfg);
    if (has_moist) bc::fill_scalar_halos(state.qv, grid_.cfg);
}


}  // namespace echo::ffsl
