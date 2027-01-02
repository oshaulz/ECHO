#include "io/var3d_internal.hpp"
#include "physics/microphysics/p3_column.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace echo::io::det3dvar {

double compute_1d_norm_weights(const std::vector<double>& w_edge, int n_passes) {
    const int n = static_cast<int>(w_edge.size()) + 1;
    if (n <= 1 || n_passes <= 0) return 1.0;
    std::vector<double> vec(static_cast<size_t>(n), 0.0);
    std::vector<double> cp(static_cast<size_t>(n), 0.0);
    const int mid = n / 2;
    vec[static_cast<size_t>(mid)] = 1.0;
    for (int p = 0; p < 2 * n_passes; ++p) {
        const double a0 = 1.0 + w_edge[0];
        cp[0] = -w_edge[0] / a0;
        vec[0] /= a0;
        for (int i = 1; i < n; ++i) {
            const double wl = w_edge[static_cast<size_t>(i - 1)];
            const double wr = (i < n - 1) ? w_edge[static_cast<size_t>(i)] : 0.0;
            const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp[static_cast<size_t>(i - 1)]);
            cp[static_cast<size_t>(i)] = -wr * inv_d;
            vec[static_cast<size_t>(i)] = (vec[static_cast<size_t>(i)] + wl * vec[static_cast<size_t>(i - 1)]) * inv_d;
        }
        for (int i = n - 2; i >= 0; --i) {
            vec[static_cast<size_t>(i)] -= cp[static_cast<size_t>(i)] * vec[static_cast<size_t>(i + 1)];
        }
    }
    return 1.0 / std::sqrt(std::max(1.0e-12, vec[static_cast<size_t>(mid)]));
}

void precompute_1d_thomas_uniform(int n, double beta, View1D<double>& d_cp, View1D<double>& d_invd) {
    d_cp   = View1D<double>("var3d.cp1d", std::max(1, n));
    d_invd = View1D<double>("var3d.id1d", std::max(1, n));
    auto h_cp   = Kokkos::create_mirror_view(d_cp);
    auto h_invd = Kokkos::create_mirror_view(d_invd);
    if (n <= 1 || beta <= 0.0) {
        h_cp(0) = 0.0; h_invd(0) = 1.0;
    } else {
        const double a0 = 1.0 + beta;
        h_invd(0) = 1.0 / a0;
        h_cp(0)   = -beta * h_invd(0);
        for (int i = 1; i < n; ++i) {
            const double wr = (i < n - 1) ? beta : 0.0;
            h_invd(i) = 1.0 / (1.0 + beta + wr + beta * h_cp(i - 1));
            h_cp(i)   = -wr * h_invd(i);
        }
    }
    Kokkos::deep_copy(d_cp, h_cp);
    Kokkos::deep_copy(d_invd, h_invd);
}

// Precompute read-only 2D Thomas factors for symmetric tridiagonal (I + L_w) along X & Y on GPU
// (0 B per-thread stack arrays, 0 data races across (c, k) threads, exact self-adjoint!)
void precompute_2d_thomas_x(int ny, int nx, const View2D<double>& cx,
                            View2D<double>& cp_x, View2D<double>& id_x) {
    cp_x = View2D<double>("var3d.cpx2d", ny, std::max(1, nx));
    id_x = View2D<double>("var3d.idx2d", ny, std::max(1, nx));
    auto cp = cp_x;
    auto id = id_x;
    Kokkos::parallel_for("var3d.pre_th_x", ny, KOKKOS_LAMBDA(int j) {
        if (nx <= 1) {
            cp(j, 0) = 0.0;
            id(j, 0) = 1.0;
            return;
        }
        const double w0 = cx(j, 0);
        const double inv0 = 1.0 / (1.0 + w0);
        id(j, 0) = inv0;
        cp(j, 0) = -w0 * inv0;
        for (int i = 1; i < nx; ++i) {
            const double wl = cx(j, i - 1);
            const double wr = (i < nx - 1) ? cx(j, i) : 0.0;
            const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp(j, i - 1));
            id(j, i) = inv_d;
            cp(j, i) = -wr * inv_d;
        }
    });
}

void precompute_2d_thomas_y(int ny, int nx, const View2D<double>& cy,
                            View2D<double>& cp_y, View2D<double>& id_y) {
    cp_y = View2D<double>("var3d.cpy2d", std::max(1, ny), nx);
    id_y = View2D<double>("var3d.idy2d", std::max(1, ny), nx);
    auto cp = cp_y;
    auto id = id_y;
    Kokkos::parallel_for("var3d.pre_th_y", nx, KOKKOS_LAMBDA(int i) {
        if (ny <= 1) {
            cp(0, i) = 0.0;
            id(0, i) = 1.0;
            return;
        }
        const double w0 = cy(0, i);
        const double inv0 = 1.0 / (1.0 + w0);
        id(0, i) = inv0;
        cp(0, i) = -w0 * inv0;
        for (int j = 1; j < ny; ++j) {
            const double wl = cy(j - 1, i);
            const double wr = (j < ny - 1) ? cy(j, i) : 0.0;
            const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp(j - 1, i));
            id(j, i) = inv_d;
            cp(j, i) = -wr * inv_d;
        }
    });
}

// Exact per-cell 1D marginal normalization norm_x(j, i) = 1 / ||S_{x,j} e_i||_2 and
// norm_y(j, i) = 1 / ||S_{y,i} e_j||_2 via strided comb basis probes on ExecSpace.
// Eliminates the 38x-1400x Neumann boundary variance spike on narrow peninsulas / islands /
// coastlines (e.g., 1-pixel Lake Texoma peninsula) and prevents S_y from dragging X-pinched
// coastal variance spikes into 1-pixel-wide vertical rays while preserving exact <1e-15 adjoints.
void compute_2d_marginal_norm_x(int ny, int nx, int n_passes, double beta_nom,
                                const View2D<double>& cx, const View2D<double>& cp_x,
                                const View2D<double>& id_x, View2D<double>& norm_x) {
    norm_x = View2D<double>("var3d.normx2d", std::max(1, ny), std::max(1, nx));
    if (ny <= 0 || nx <= 0) return;
    if (nx <= 1 || beta_nom <= 0.0 || n_passes <= 0) {
        Kokkos::deep_copy(norm_x, 1.0);
        return;
    }
    const int l_cells = static_cast<int>(std::ceil(2.0 * std::sqrt(beta_nom * static_cast<double>(n_passes))));
    const int K       = std::min(nx, std::max(96, 12 * std::max(1, l_cells)));
    const int B_s     = std::min(K, 8);
    const int J_TILE  = std::min(ny, 512);
    const int total_p = 2 * n_passes;
    View3D<double> work("var3d.mwork_x", B_s, J_TILE, nx);

    auto c_x    = cx;
    auto cpx    = cp_x;
    auto idx    = id_x;
    auto nx_out = norm_x;
    for (int j0 = 0; j0 < ny; j0 += J_TILE) {
        const int j_cnt = std::min(J_TILE, ny - j0);
        for (int s0 = 0; s0 < K; s0 += B_s) {
            const int s_cnt = std::min(B_s, K - s0);
            Kokkos::parallel_for(
                "var3d.mnorm_x", make_policy_2d(s_cnt, j_cnt),
                KOKKOS_LAMBDA(int sb, int jb) {
                    const int s = s0 + sb;
                    const int j = j0 + jb;
                    for (int i = 0; i < nx; ++i) {
                        work(sb, jb, i) = ((i % K) == s) ? 1.0 : 0.0;
                    }
                    for (int p = 0; p < total_p; ++p) {
                        work(sb, jb, 0) *= idx(j, 0);
                        for (int i = 1; i < nx; ++i) {
                            work(sb, jb, i) = (work(sb, jb, i) + c_x(j, i - 1) * work(sb, jb, i - 1)) * idx(j, i);
                        }
                        for (int i = nx - 2; i >= 0; --i) {
                            work(sb, jb, i) -= cpx(j, i) * work(sb, jb, i + 1);
                        }
                    }
                    for (int i = s; i < nx; i += K) {
                        const double dval = work(sb, jb, i);
                        nx_out(j, i) = (dval > 1.0e-20) ? (1.0 / Kokkos::sqrt(dval)) : 1.0;
                    }
                });
        }
    }
}

void compute_2d_marginal_norm_y(int ny, int nx, int n_passes, double beta_nom,
                                const View2D<double>& cy, const View2D<double>& cp_y,
                                const View2D<double>& id_y, View2D<double>& norm_y) {
    norm_y = View2D<double>("var3d.normy2d", std::max(1, ny), std::max(1, nx));
    if (ny <= 0 || nx <= 0) return;
    if (ny <= 1 || beta_nom <= 0.0 || n_passes <= 0) {
        Kokkos::deep_copy(norm_y, 1.0);
        return;
    }
    const int l_cells = static_cast<int>(std::ceil(2.0 * std::sqrt(beta_nom * static_cast<double>(n_passes))));
    const int K       = std::min(ny, std::max(96, 12 * std::max(1, l_cells)));
    const int B_s     = std::min(K, 8);
    const int I_TILE  = std::min(nx, 512);
    const int total_p = 2 * n_passes;
    View3D<double> work("var3d.mwork_y", B_s, I_TILE, ny);

    auto c_y    = cy;
    auto cpy    = cp_y;
    auto idy    = id_y;
    auto ny_out = norm_y;
    for (int i0 = 0; i0 < nx; i0 += I_TILE) {
        const int i_cnt = std::min(I_TILE, nx - i0);
        for (int s0 = 0; s0 < K; s0 += B_s) {
            const int s_cnt = std::min(B_s, K - s0);
            Kokkos::parallel_for(
                "var3d.mnorm_y", make_policy_2d(s_cnt, i_cnt),
                KOKKOS_LAMBDA(int sb, int ib) {
                    const int s = s0 + sb;
                    const int i = i0 + ib;
                    for (int j = 0; j < ny; ++j) {
                        work(sb, ib, j) = ((j % K) == s) ? 1.0 : 0.0;
                    }
                    for (int p = 0; p < total_p; ++p) {
                        work(sb, ib, 0) *= idy(0, i);
                        for (int j = 1; j < ny; ++j) {
                            work(sb, ib, j) = (work(sb, ib, j) + c_y(j - 1, i) * work(sb, ib, j - 1)) * idy(j, i);
                        }
                        for (int j = ny - 2; j >= 0; --j) {
                            work(sb, ib, j) -= cpy(j, i) * work(sb, ib, j + 1);
                        }
                    }
                    for (int j = s; j < ny; j += K) {
                        const double dval = work(sb, ib, j);
                        ny_out(j, i) = (dval > 1.0e-20) ? (1.0 / Kokkos::sqrt(dval)) : 1.0;
                    }
                });
        }
    }
}

// Exact per-cell Joint-2D marginal normalization
//   norm_2d(j, i) = 1 / || (S_x^{(1)} S_y^{(1)})^{n_passes} e_{j, i} ||_2
// for the interleaved 2D mask- & terrain-aware surface operator
//   B_sfc^{1/2} = D_2D (S_y^{(1)} S_x^{(1)})^{n_passes} Sigma,
//   B_sfc^{1/2 T} = Sigma (S_x^{(1)} S_y^{(1)})^{n_passes} D_2D.
// Uses batch-innermost work(ny, nx, B_s) layout with B_s <= 32 so BOTH X- and Y-sweeps
// execute 100% stride-1 coalesced warp transactions while sharing Thomas coefficients
// across all 32 comb lanes (eliminating the 8x uncoalesced X-sweep L2 penalty).
void compute_2d_joint_norm_interleaved_sfc(int ny, int nx, int n_passes,
                                           double beta_x, double beta_y,
                                           const View2D<double>& cx, const View2D<double>& cp_x,
                                           const View2D<double>& id_x,
                                           const View2D<double>& cy, const View2D<double>& cp_y,
                                           const View2D<double>& id_y,
                                           View2D<double>& norm_2d) {
    norm_2d = View2D<double>("var3d.norm2d_sfc", std::max(1, ny), std::max(1, nx));
    if (ny <= 0 || nx <= 0) return;
    const bool do_x = (nx > 1 && beta_x > 0.0 && n_passes > 0);
    const bool do_y = (ny > 1 && beta_y > 0.0 && n_passes > 0);
    if (!do_x && !do_y) {
        Kokkos::deep_copy(norm_2d, 1.0);
        return;
    }

    const int lx = do_x ? static_cast<int>(std::ceil(2.0 * std::sqrt(beta_x * static_cast<double>(n_passes)))) : 1;
    const int ly = do_y ? static_cast<int>(std::ceil(2.0 * std::sqrt(beta_y * static_cast<double>(n_passes)))) : 1;
    const int Kx = do_x ? std::min(nx, std::max(64, 3 * std::max(1, lx))) : 1;
    const int Ky = do_y ? std::min(ny, std::max(64, 3 * std::max(1, ly))) : 1;
    const int n_comb = Ky * Kx;
    const int B_s = std::min(n_comb, 32);

    View2D<float> cx_f("var3d.cxf_jn", ny, std::max(1, nx - 1));
    View2D<float> cpx_f("var3d.cpxf_jn", ny, std::max(1, nx));
    View2D<float> idx_f("var3d.idxf_jn", ny, std::max(1, nx));
    // Transposed Y factors (nx, ny) keep sequential j reads contiguous in L1 for each warp
    View2D<float> cy_f_T("var3d.cyfT_jn", nx, std::max(1, ny - 1));
    View2D<float> cpy_f_T("var3d.cpyfT_jn", nx, std::max(1, ny));
    View2D<float> idy_f_T("var3d.idyfT_jn", nx, std::max(1, ny));
    if (do_x) {
        Kokkos::parallel_for(
            "var3d.jn_cast_x", make_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                if (i < nx - 1) cx_f(j, i) = static_cast<float>(cx(j, i));
                cpx_f(j, i) = static_cast<float>(cp_x(j, i));
                idx_f(j, i) = static_cast<float>(id_x(j, i));
            });
    }
    if (do_y) {
        Kokkos::parallel_for(
            "var3d.jn_cast_y", make_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                if (j < ny - 1) cy_f_T(i, j) = static_cast<float>(cy(j, i));
                cpy_f_T(i, j) = static_cast<float>(cp_y(j, i));
                idy_f_T(i, j) = static_cast<float>(id_y(j, i));
            });
    }

    View3D<float> work("var3d.jnorm_work", ny, nx, B_s);
    auto n2_out = norm_2d;

    auto run_x1 = [&](int s_cnt) {
        if (!do_x) return;
        const int64_t n_lines = static_cast<int64_t>(ny) * s_cnt;
        Kokkos::parallel_for(
            "var3d.jn_x1",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_lines),
            KOKKOS_LAMBDA(int64_t tid) {
                const int j  = static_cast<int>(tid / s_cnt);
                const int sb = static_cast<int>(tid - static_cast<int64_t>(j) * s_cnt);
                work(j, 0, sb) *= idx_f(j, 0);
                for (int i = 1; i < nx; ++i) {
                    work(j, i, sb) = (work(j, i, sb) + cx_f(j, i - 1) * work(j, i - 1, sb)) * idx_f(j, i);
                }
                for (int i = nx - 2; i >= 0; --i) {
                    work(j, i, sb) -= cpx_f(j, i) * work(j, i + 1, sb);
                }
            });
    };
    auto run_y1 = [&](int s_cnt) {
        if (!do_y) return;
        const int64_t n_lines = static_cast<int64_t>(nx) * s_cnt;
        Kokkos::parallel_for(
            "var3d.jn_y1",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_lines),
            KOKKOS_LAMBDA(int64_t tid) {
                const int i  = static_cast<int>(tid / s_cnt);
                const int sb = static_cast<int>(tid - static_cast<int64_t>(i) * s_cnt);
                work(0, i, sb) *= idy_f_T(i, 0);
                for (int j = 1; j < ny; ++j) {
                    work(j, i, sb) = (work(j, i, sb) + cy_f_T(i, j - 1) * work(j - 1, i, sb)) * idy_f_T(i, j);
                }
                for (int j = ny - 2; j >= 0; --j) {
                    work(j, i, sb) -= cpy_f_T(i, j) * work(j + 1, i, sb);
                }
            });
    };

    const int ny_tiles = (ny + Ky - 1) / Ky;
    const int nx_tiles = (nx + Kx - 1) / Kx;
    for (int c0 = 0; c0 < n_comb; c0 += B_s) {
        const int s_cnt = std::min(B_s, n_comb - c0);
        const int64_t n_init = static_cast<int64_t>(ny) * nx * s_cnt;
        Kokkos::parallel_for(
            "var3d.jn_init",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_init),
            KOKKOS_LAMBDA(int64_t tid) {
                const int sb = static_cast<int>(tid % s_cnt);
                const int64_t rem = tid / s_cnt;
                const int i  = static_cast<int>(rem % nx);
                const int j  = static_cast<int>(rem / nx);
                const int cid = c0 + sb;
                const int sy  = cid / Kx;
                const int sx  = cid - sy * Kx;
                work(j, i, sb) = (((j % Ky) == sy) && ((i % Kx) == sx)) ? 1.0f : 0.0f;
            });
        // Unnormalized adjoint (S_x^{(1)} S_y^{(1)})^{n_passes}: Y -> X repeated n_passes times
        for (int p = 0; p < n_passes; ++p) {
            run_y1(s_cnt);
            run_x1(s_cnt);
        }
        // Unnormalized forward (S_y^{(1)} S_x^{(1)})^{n_passes}: X -> Y repeated n_passes times
        for (int p = 0; p < n_passes; ++p) {
            run_x1(s_cnt);
            run_y1(s_cnt);
        }
        const int64_t n_gath = static_cast<int64_t>(ny_tiles) * nx_tiles * s_cnt;
        Kokkos::parallel_for(
            "var3d.jn_gather",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_gath),
            KOKKOS_LAMBDA(int64_t tid) {
                const int sb = static_cast<int>(tid % s_cnt);
                const int64_t rem = tid / s_cnt;
                const int tx = static_cast<int>(rem % nx_tiles);
                const int ty = static_cast<int>(rem / nx_tiles);
                const int cid = c0 + sb;
                const int sy  = cid / Kx;
                const int sx  = cid - sy * Kx;
                const int j   = ty * Ky + sy;
                const int i   = tx * Kx + sx;
                if (j < ny && i < nx) {
                    const double dval = static_cast<double>(work(j, i, sb));
                    n2_out(j, i) = (dval > 1.0e-20) ? (1.0 / Kokkos::sqrt(dval)) : 1.0;
                }
            });
    }
}

ECHO_INLINE uint64_t sfc_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Order-independent 64-bit GPU fingerprint of interior land_mask(>=0.5) and h_topo
uint64_t compute_sfc_geom_hash_gpu(int ny, int nx, int ng,
                                   const View2D<Real>& lm,
                                   const View2D<Real>& h_topo) {
    uint64_t hash_sum = 0ULL;
    const int64_t n_tot = static_cast<int64_t>(ny) * nx;
    Kokkos::parallel_reduce(
        "var3d.sfc_geom_hash",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_tot),
        KOKKOS_LAMBDA(int64_t tid, uint64_t& acc) {
            const int j = static_cast<int>(tid / nx);
            const int i = static_cast<int>(tid - static_cast<int64_t>(j) * nx);
            const int gj = ng + j;
            const int gi = ng + i;
            const uint64_t is_land = (static_cast<double>(lm(gj, gi)) >= 0.5) ? 1ULL : 0ULL;
            const double hv = static_cast<double>(h_topo(gj, gi));
            const int64_t hq = Kokkos::isfinite(hv) ? static_cast<int64_t>(hv * 1024.0) : static_cast<int64_t>(0x7fffffffLL);
            const uint64_t key = (static_cast<uint64_t>(j) << 32) ^ static_cast<uint64_t>(i);
            const uint64_t val = (static_cast<uint64_t>(hq) << 1) | is_land;
            acc += sfc_splitmix64(key ^ sfc_splitmix64(val + 0x517cc1b727220a95ULL));
        },
        hash_sum);
    return hash_sum;
}

void transpose_2d_gpu(const View2D<double>& src, View2D<double>& dst) {
    const int n0 = src.extent_int(0);
    const int n1 = src.extent_int(1);
    dst = View2D<double>("var3d.t2d", n1, n0);
    Kokkos::parallel_for(
        "var3d.trans2d", make_policy_2d(n0, n1),
        KOKKOS_LAMBDA(int j, int i) { dst(i, j) = src(j, i); });
}

// Bank-conflict-free 16x16 shared-memory tiled 3D transpose: (C, n0, n1) -> (C, n1, n0)
void transpose_sfc_3d_gpu(const View3D<double>& src, const View3D<double>& dst) {
    const int nc = src.extent_int(0);
    const int n0 = src.extent_int(1);
    const int n1 = src.extent_int(2);
    if (nc <= 0 || n0 <= 0 || n1 <= 0) return;

    const int T = 16;
    const int t0 = (n0 + T - 1) / T;
    const int t1 = (n1 + T - 1) / T;
    const int n_teams = nc * t0 * t1;

    using SfcTeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
    using SfcTeamMember = SfcTeamPolicy::member_type;
    using SfcScratch2D  = Kokkos::View<double**, Kokkos::LayoutRight,
                                       ExecSpace::scratch_memory_space,
                                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const size_t smem_bytes = SfcScratch2D::shmem_size(T, T + 1);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    SfcTeamPolicy policy(n_teams, 256);
#else
    SfcTeamPolicy policy(n_teams, Kokkos::AUTO);
#endif
    policy.set_scratch_size(0, Kokkos::PerTeam(smem_bytes));

    Kokkos::parallel_for(
        "var3d.trans_sfc3d", policy,
        KOKKOS_LAMBDA(const SfcTeamMember& team) {
            SfcScratch2D tile(team.team_scratch(0), T, T + 1);
            const int tid = team.league_rank();
            const int c   = tid / (t0 * t1);
            const int rem = tid - c * (t0 * t1);
            const int bj  = (rem / t1) * T;
            const int bi  = (rem % t1) * T;
            const int tsz = team.team_size();
            for (int idx = team.team_rank(); idx < T * T; idx += tsz) {
                const int r = idx / T;
                const int col = idx - r * T;
                const int j = bj + r;
                const int i = bi + col;
                tile(r, col) = (j < n0 && i < n1) ? src(c, j, i) : 0.0;
            }
            team.team_barrier();
            for (int idx = team.team_rank(); idx < T * T; idx += tsz) {
                const int r = idx / T;
                const int col = idx - r * T;
                const int i_dst = bi + r;
                const int j_dst = bj + col;
                if (i_dst < n1 && j_dst < n0) {
                    dst(c, i_dst, j_dst) = tile(col, r);
                }
            }
        });
}


void compute_q2m_prior_scale_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                                 double bg_sigma_q2m, View2D<double>& out_scale) {
    const int ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne  = 1.0 / static_cast<double>(ne);
    const double p0_d    = double(phys::p0);
    const double cp_rd_d = double(phys::cp) / double(phys::Rd);
    const double sig_cap = std::max(3.2e-4, bg_sigma_q2m);

    out_scale = View2D<double>("var3d.q2m_scale", ny, nx);
    auto t2m   = state.sfc.t2m;
    auto thbar = ref.theta_bar;
    auto pibar = ref.pi_bar;
    auto thp   = state.theta_p;
    auto pip   = state.pi_p;
    auto q2s   = out_scale;

    Kokkos::parallel_for(
        "var3d.q2m_prior_scale",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny, nx}),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            double t2_m = 0.0, pi0_m = 0.0, th0_m = 0.0;
            for (int e = 0; e < ne; ++e) {
                t2_m  += static_cast<double>(t2m(e, gj, gi));
                pi0_m += static_cast<double>(pip(e, 0, gj, gi));
                th0_m += static_cast<double>(thp(e, 0, gj, gi));
            }
            const double pi0 = Kokkos::max(0.05, static_cast<double>(pibar(0, gj, gi)) + pi0_m * inv_ne);
            double t_ref = t2_m * inv_ne;
            if (!Kokkos::isfinite(t_ref) || t_ref < 170.0 || t_ref > 340.0) {
                t_ref = (static_cast<double>(thbar(0, gj, gi)) + th0_m * inv_ne) * pi0;
            }
            t_ref = Kokkos::max(180.0, Kokkos::min(330.0, t_ref));
            const double p_sfc = p0_d * Kokkos::pow(pi0, cp_rd_d);
            const double qs_bg = calc_qsat_eff_dev(t_ref, p_sfc);
            const double sig_q = Kokkos::max(3.2e-4, Kokkos::min(sig_cap, 0.22 * qs_bg));
            q2s(j, i) = (bg_sigma_q2m > 1.0e-12)
                            ? Kokkos::max(0.20, Kokkos::min(1.0, sig_q / bg_sigma_q2m))
                            : 1.0;
        });
}

int resolve_syn_stride(const Grid& grid, const Balanced3DVarConfig& cfg) {
    const int ny = grid.cfg.ny, nx = grid.cfg.nx;
    int stride = (cfg.syn_stride_override > 0)
                     ? cfg.syn_stride_override
                     : ((static_cast<int64_t>(ny) * static_cast<int64_t>(nx) > 1000000LL) ? 4 : 1);
    if (cfg.syn_stride_override > 0 && (ny < 2 * stride || nx < 2 * stride)) {
        stride = 1;
    }
#if defined(KOKKOS_ENABLE_CUDA)
    if (cfg.pass2_meso_mode && stride == 2 &&
        static_cast<int64_t>(ny) * static_cast<int64_t>(nx) > 1000000LL) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            constexpr size_t kMinFreeBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
            if (free_b < kMinFreeBytes) {
                stride = 3;
            }
        }
    }
#endif
    return std::max(1, stride);
}

int resolve_nz_active(const Grid& grid, const Balanced3DVarConfig& cfg) {
    const int nz_full = grid.cfg.nz;
    if (cfg.nz_active <= 0 || cfg.nz_active >= nz_full) return nz_full;
    return std::max(1, std::min(nz_full, cfg.nz_active));
}

void build_var_aux(const Grid& grid, const ReferenceState& ref, const State& state,
                   const Balanced3DVarConfig& cfg, VarAux& aux,
                   const View2D<double>* precomputed_q2m_scale) {
    const int nz_full = grid.cfg.nz;
    const int nz = resolve_nz_active(grid, cfg);
    const int ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const int stride = resolve_syn_stride(grid, cfg);
    const int ny_s = (ny + stride - 1) / stride;
    const int nx_s = (nx + stride - 1) / stride;

    aux.nz = nz; aux.nz_full = nz_full; aux.ny = ny; aux.nx = nx; aux.ng = ng;
    aux.ny_s = ny_s; aux.nx_s = nx_s; aux.stride_syn = stride;
    aux.n_passes = 2;
    aux.pass2_meso_mode = cfg.pass2_meso_mode;
    aux.enable_stability_lz = cfg.enable_stability_lz;
    aux.dx = grid.cfg.dx; aux.dy = grid.cfg.dy;
    aux.dx_s = (nx * grid.cfg.dx) / static_cast<double>(nx_s);
    aux.dy_s = (ny * grid.cfg.dy) / static_cast<double>(ny_s);

    aux.a_th  = View3D<double>("var3d.a_th", nz, ny_s, nx_s);
    aux.a_qv  = View3D<double>("var3d.a_qv", nz, ny_s, nx_s);
    aux.h_hyd = View3D<double>("var3d.h_hyd", nz, ny_s, nx_s);
    if (!cfg.pass2_meso_mode) {
        aux.c_geo  = View3D<double>("var3d.c_geo", nz, ny_s, nx_s);
        aux.rho_dz = View3D<double>("var3d.rho_dz", nz, ny_s, nx_s);
    } else {
        aux.c_geo  = View3D<double>{};
        aux.rho_dz = View3D<double>{};
    }
    aux.w_m0  = View3D<double>("var3d.w_m0", nz, ny_s, nx_s);
    aux.qv_z_scale = View1D<double>("var3d.qv_z_scale", nz);
    {
        auto h_qz  = Kokkos::create_mirror_view(aux.qv_z_scale);
        auto h_thb = ref.host_theta_bar();
        auto h_pib = ref.host_pi_bar();
        const int jc = ng + ny / 2, ic = ng + nx / 2;
        const double cp_rd_q = double(phys::cp) / double(phys::Rd);
        const double p0_q = double(phys::p0);
        auto ref_qsat = [&](int k) {
            const double pi_k = std::max(0.05, static_cast<double>(h_pib(k, jc, ic)));
            const double T_k  = std::max(180.0, static_cast<double>(h_thb(k, jc, ic)) * pi_k);
            const double p_k  = p0_q * std::pow(pi_k, cp_rd_q);
            const double es   = 610.94 * std::exp(17.625 * (T_k - 273.15) / std::max(30.0, T_k - 30.11));
            return std::max(1.0e-6, 0.622 * es / std::max(100.0, p_k - es));
        };
        const double qs0 = ref_qsat(0);
        double prev_qz = 1.0;
        for (int k = 0; k < nz; ++k) {
            const double frac = ref_qsat(k) / std::max(1.0e-6, qs0);
            // lower B_stat qv_z_scale floor 0.03 -> 0.003 with monotonic
            // stratospheric guard to prevent upper-trop WV prior variance explosion.
            const double capped = std::min(prev_qz, std::min(1.0, frac));
            h_qz(k) = std::max(0.003, capped);
            prev_qz = capped;
        }
        Kokkos::deep_copy(aux.qv_z_scale, h_qz);
    }
    aux.cx_sfc = View2D<double>("var3d.cx_sfc", ny, std::max(1, nx - 1));
    aux.cy_sfc = View2D<double>("var3d.cy_sfc", std::max(1, ny - 1), nx);
    if (precomputed_q2m_scale != nullptr &&
        precomputed_q2m_scale->extent_int(0) == ny &&
        precomputed_q2m_scale->extent_int(1) == nx) {
        aux.q2m_scale = *precomputed_q2m_scale;
    } else {
        compute_q2m_prior_scale_gpu(grid, ref, state, cfg.bg_sigma_q2m, aux.q2m_scale);
    }
    aux.is_near_sfc_k = View1D<int>("var3d.near_sfc_k", nz);
    {
        auto h_ns = Kokkos::create_mirror_view(aux.is_near_sfc_k);
        auto h_zs = grid.host_z_s();
        auto h_zw = grid.host_z_w();
        const int jc = ng + ny / 2, ic = ng + nx / 2;
        const double z0_c = static_cast<double>(h_zw(0, jc, ic));
        for (int k = 0; k < nz; ++k) {
            const double z_agl_k = static_cast<double>(h_zs(k, jc, ic)) - z0_c;
            h_ns(k) = (k == 0 || z_agl_k <= 1000.0) ? 1 : 0;
        }
        Kokkos::deep_copy(aux.is_near_sfc_k, h_ns);
    }

    const double denom_p = 4.0 * static_cast<double>(aux.n_passes);
    aux.beta_syn_x = (nx_s > 1) ? ((cfg.syn_horiz_loc_m * cfg.syn_horiz_loc_m) / (denom_p * aux.dx_s * aux.dx_s)) : 0.0;
    aux.beta_syn_y = (ny_s > 1) ? ((cfg.syn_horiz_loc_m * cfg.syn_horiz_loc_m) / (denom_p * aux.dy_s * aux.dy_s)) : 0.0;
    aux.lz2_d      = (cfg.syn_vert_loc_m * cfg.syn_vert_loc_m) / denom_p;
    const double lz_wind_m = (cfg.syn_vert_loc_wind_m > 0.0) ? cfg.syn_vert_loc_wind_m : cfg.syn_vert_loc_m;
    aux.lz2_wind_d = (lz_wind_m * lz_wind_m) / denom_p;
    const double bsx = (nx > 1) ? ((cfg.sfc_horiz_loc_m * cfg.sfc_horiz_loc_m) / (denom_p * aux.dx * aux.dx)) : 0.0;
    const double bsy = (ny > 1) ? ((cfg.sfc_horiz_loc_m * cfg.sfc_horiz_loc_m) / (denom_p * aux.dy * aux.dy)) : 0.0;
    aux.beta_sfc_x = bsx;
    aux.beta_sfc_y = bsy;

    // Exact per-level 1/sqrt(diag(L_z)_k) normalization on stretched 60L vertical grid
    aux.norm_syn_z      = View1D<double>("var3d.norm_syn_z", std::max(1, nz));
    aux.norm_syn_z_wind = View1D<double>("var3d.norm_syn_z_wind", std::max(1, nz));
    {
        auto h_nz_th = Kokkos::create_mirror_view(aux.norm_syn_z);
        auto h_nz_w  = Kokkos::create_mirror_view(aux.norm_syn_z_wind);
        for (int k = 0; k < nz; ++k) { h_nz_th(k) = 1.0; h_nz_w(k) = 1.0; }
        if (nz > 1) {
            auto h_zs = grid.host_z_s();
            const int jc = ng + ny / 2, ic = ng + nx / 2;
            std::vector<double> wz(static_cast<size_t>(nz - 1), 0.0);
            std::vector<double> wz_w(static_cast<size_t>(nz - 1), 0.0);
            for (int k = 0; k < nz - 1; ++k) {
                const double dz_k = std::max(10.0, std::abs(static_cast<double>(h_zs(k + 1, jc, ic) - h_zs(k, jc, ic))));
                wz[static_cast<size_t>(k)]   = aux.lz2_d / (dz_k * dz_k);
                wz_w[static_cast<size_t>(k)] = aux.lz2_wind_d / (dz_k * dz_k);
            }
            auto compute_per_level_z_norm = [&](const std::vector<double>& wv, auto& h_out) {
                std::vector<double> cp(static_cast<size_t>(nz), 0.0), id(static_cast<size_t>(nz), 1.0);
                id[0] = 1.0 / (1.0 + wv[0]);
                cp[0] = -wv[0] * id[0];
                for (int k = 1; k < nz; ++k) {
                    const double wl = wv[static_cast<size_t>(k - 1)];
                    const double wr = (k < nz - 1) ? wv[static_cast<size_t>(k)] : 0.0;
                    id[static_cast<size_t>(k)] = 1.0 / (1.0 + wl + wr + wl * cp[static_cast<size_t>(k - 1)]);
                    cp[static_cast<size_t>(k)] = -wr * id[static_cast<size_t>(k)];
                }
                std::vector<double> v(static_cast<size_t>(nz), 0.0);
                for (int k0 = 0; k0 < nz; ++k0) {
                    std::fill(v.begin(), v.end(), 0.0);
                    v[static_cast<size_t>(k0)] = 1.0;
                    for (int p = 0; p < aux.n_passes; ++p) {
                        v[0] *= id[0];
                        for (int k = 1; k < nz; ++k) {
                            v[static_cast<size_t>(k)] =
                                (v[static_cast<size_t>(k)] + wv[static_cast<size_t>(k - 1)] * v[static_cast<size_t>(k - 1)]) *
                                id[static_cast<size_t>(k)];
                        }
                        for (int k = nz - 2; k >= 0; --k) {
                            v[static_cast<size_t>(k)] -= cp[static_cast<size_t>(k)] * v[static_cast<size_t>(k + 1)];
                        }
                    }
                    double s2 = 0.0;
                    for (int k = 0; k < nz; ++k) s2 += v[static_cast<size_t>(k)] * v[static_cast<size_t>(k)];
                    h_out(k0) = (s2 > 1.0e-30) ? (1.0 / std::sqrt(s2)) : 1.0;
                }
            };
            if (aux.lz2_d > 0.0) compute_per_level_z_norm(wz, h_nz_th);
            if (aux.lz2_wind_d > 0.0) compute_per_level_z_norm(wz_w, h_nz_w);
        }
        Kokkos::deep_copy(aux.norm_syn_z, h_nz_th);
        Kokkos::deep_copy(aux.norm_syn_z_wind, h_nz_w);
    }

    const double sc_3d  = std::sqrt(std::max(0.0, cfg.cascade_3d_var_frac));
    const double sc_sfc = std::sqrt(std::max(0.0, cfg.cascade_sfc_var_frac));
    aux.scale_ps     = cfg.pass2_meso_mode ? 0.0 : cfg.bg_sigma_ps_pi;
    aux.scale_f3[0]  = cfg.bg_sigma_theta_k * sc_3d;
    aux.scale_f3[1]  = cfg.bg_sigma_qv * sc_3d;
    aux.scale_f3[2]  = cfg.bg_sigma_uv_unb * sc_3d;
    aux.scale_f3[3]  = cfg.bg_sigma_uv_unb * sc_3d;
    aux.scale_sfc[0] = cfg.bg_sigma_t2m_k * sc_sfc;
    aux.scale_sfc[1] = cfg.bg_sigma_q2m * sc_sfc;
    aux.scale_sfc[2] = cfg.bg_sigma_uv10 * sc_sfc;
    aux.scale_sfc[3] = cfg.bg_sigma_uv10 * sc_sfc;

    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double rv_m1  = double(phys::rv_rd_m1);
    const double g_cp   = double(phys::g) / double(phys::cp);
    const double cp_d   = double(phys::cp);
    const double geo_w  = cfg.pass2_meso_mode ? 0.0 : cfg.geo_balance_w;
    const double f_min  = std::max(1.0e-6, cfg.f_min_s);
    const double z_top_m = std::max(1000.0, grid.cfg.z_top);
    const double z_geo_lo = 0.55 * z_top_m;
    const double z_geo_hi = 0.85 * z_top_m;
    const double inv_dx = (aux.dx > 0.0) ? (1.0 / aux.dx) : 0.0;
    const double inv_dy = (aux.dy > 0.0) ? (1.0 / aux.dy) : 0.0;

    auto z_s = grid.z_s; auto z_w = grid.z_w; auto dz_s = grid.dz_s; auto h_topo = grid.h_topo;
    auto msf = grid.msf; auto cor = grid.coriolis;
    auto thbar = ref.theta_bar; auto pibar = ref.pi_bar; auto thvbar = ref.thetav_bar; auto rhobar = ref.rho_bar;
    auto thp = state.theta_p; auto qv = state.qv;
    auto a_th = aux.a_th; auto a_qv = aux.a_qv; auto h_hyd = aux.h_hyd; auto c_geo = aux.c_geo;
    auto rho_dz = aux.rho_dz; auto w_m0 = aux.w_m0;
    const bool fill_c_geo = (c_geo.size() > 0);
    const bool fill_rho_dz = (rho_dz.size() > 0);
    const double gamma_rd = double(phys::gamma) * double(phys::Rd);

    Kokkos::parallel_for(
        "var3d.build_aux_syn", make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int js, int is) {
            const int gj = ng + syn_to_fine_idx(js, ny, ny_s);
            const int gi = ng + syn_to_fine_idx(is, nx, nx_s);
            const double f_raw = static_cast<double>(cor(gj, gi));
            const double abs_f = Kokkos::abs(f_raw);
            const double f_eff = ((f_raw < 0.0) ? -1.0 : 1.0) * Kokkos::max(abs_f, f_min);
            const double tau_lat = Kokkos::min(1.0, abs_f / 7.5e-5);
            const double hx = (nx > 1) ? 0.5 * (static_cast<double>(h_topo(gj, gi + 1)) -
                                                static_cast<double>(h_topo(gj, gi - 1))) * inv_dx : 0.0;
            const double hy = (ny > 1) ? 0.5 * (static_cast<double>(h_topo(gj + 1, gi)) -
                                                static_cast<double>(h_topo(gj - 1, gi))) * inv_dy : 0.0;
            const double tau_slope = 1.0 / (1.0 + (hx * hx + hy * hy) / (0.02 * 0.02));
            const double m_val = static_cast<double>(msf(gj, gi));
            const double z0_w  = static_cast<double>(z_w(0, gj, gi));

            double w_m0_sum = 0.0;
            double thv_bg_prev = 150.0;
            for (int k = 0; k < nz; ++k) {
                double thp_m = 0.0, qv_m = 0.0;
                for (int e = 0; e < ne; ++e) {
                    thp_m += static_cast<double>(thp(e, k, gj, gi));
                    qv_m  += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                }
                const double th_b = Kokkos::max(150.0, static_cast<double>(thbar(k, gj, gi)) + thp_m * inv_ne);
                const double thvb = Kokkos::max(150.0, static_cast<double>(thvbar(k, gj, gi)));
                const double a_th_k = 1.0 + rv_m1 * (qv_m * inv_ne);
                const double thv_bg = Kokkos::max(150.0, th_b * a_th_k);
                a_th(k, js, is) = a_th_k;
                a_qv(k, js, is) = rv_m1 * th_b;
                const double rdz = static_cast<double>(rhobar(k, gj, gi)) * static_cast<double>(dz_s(k, gj, gi));
                if (fill_rho_dz) rho_dz(k, js, is) = rdz;
                const double pib_k = Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)));
                const double cs2_k = Kokkos::max(1.0e4, gamma_rd * thvb * pib_k);
                const double wm_k  = Kokkos::max(0.0, rdz * thvb * thvb / cs2_k);
                w_m0(k, js, is) = wm_k;
                w_m0_sum += wm_k;
                if (fill_c_geo) {
                    const double z_agl = Kokkos::max(0.0, static_cast<double>(z_s(k, gj, gi)) - z0_w);
                    const double tau_pbl = Kokkos::min(1.0, z_agl / 1000.0);
                    double tau_top = 1.0;
                    if (z_agl > z_geo_lo) {
                        const double ft = Kokkos::min(1.0, (z_agl - z_geo_lo) / Kokkos::max(1.0, z_geo_hi - z_geo_lo));
                        const double ct = Kokkos::cos(0.5 * 3.14159265358979323846 * ft);
                        tau_top = ct * ct;
                    }
                    c_geo(k, js, is) = geo_w * tau_lat * tau_slope * tau_pbl * tau_top * (cp_d * thvb / f_eff) * m_val;
                }
                if (k == 0) {
                    h_hyd(0, js, is) = 0.0;
                } else {
                    const double dz_k = static_cast<double>(z_s(k, gj, gi) - z_s(k - 1, gj, gi));
                    const double thv_bg_m = Kokkos::max(150.0, 0.5 * (thv_bg_prev + thv_bg));
                    h_hyd(k, js, is) = 0.5 * (g_cp / (thv_bg_m * thv_bg_m)) * dz_k;
                }
                thv_bg_prev = thv_bg;
            }
            const bool valid_wm0 = (w_m0_sum > 1.0e-30);
            const double inv_wm0 = valid_wm0 ? (1.0 / w_m0_sum) : (1.0 / static_cast<double>(Kokkos::max(1, nz)));
            for (int k = 0; k < nz; ++k) {
                w_m0(k, js, is) = valid_wm0 ? (w_m0(k, js, is) * inv_wm0) : inv_wm0;
            }
        });

    // Optional column-specific self-adjoint stability-aware vertical localization L_z(PBLH, Ri_b)
    // Stores compact FP32 edge conductances wz_3d(nz-1, ny_s, nx_s) & exact per-node diagonal
    // normalization norm_z_3d(nz, ny_s, nx_s) so <B^{1/2} x, y> == <x, B^{1/2 T} y> to < 1e-14.
    if (cfg.enable_stability_lz && nz > 1) {
        aux.wz_3d     = View3D<float>("var3d.wz_3d", nz - 1, ny_s, nx_s);
        aux.norm_z_3d = View3D<float>("var3d.norm_z_3d", nz, ny_s, nx_s);
        auto wz3   = aux.wz_3d;
        auto nz3   = aux.norm_z_3d;
        auto u_v   = state.u;
        auto v_v   = state.v;
        auto pblh  = state.sfc.pblh;
        const bool has_pblh = (pblh.size() > 0 &&
                               pblh.extent_int(0) >= ne &&
                               pblh.extent_int(1) >= ny + 2 * ng &&
                               pblh.extent_int(2) >= nx + 2 * ng);
        const double g_acc = double(phys::g);
        const int np_z = aux.n_passes;

        Kokkos::parallel_for(
            "var3d.build_stab_lz_edges", make_policy_2d(ny_s, nx_s),
            KOKKOS_LAMBDA(int js, int is) {
                const int gj = ng + syn_to_fine_idx(js, ny, ny_s);
                const int gi = ng + syn_to_fine_idx(is, nx, nx_s);
                const double z0_w = static_cast<double>(z_w(0, gj, gi));
                double pblh_sum = 0.0;
                if (has_pblh) {
                    for (int e = 0; e < ne; ++e) pblh_sum += static_cast<double>(pblh(e, gj, gi));
                }
                const double pblh_raw = has_pblh ? (pblh_sum * inv_ne) : 500.0;
                const double pblh_col = Kokkos::isfinite(pblh_raw)
                                            ? Kokkos::max(100.0, Kokkos::min(2500.0, pblh_raw))
                                            : 500.0;

                double thv_prev = 280.0, u_prev = 0.0, v_prev = 0.0;
                for (int k = 0; k < nz; ++k) {
                    double thp_m = 0.0, qv_m = 0.0, u_m = 0.0, v_m = 0.0;
                    for (int e = 0; e < ne; ++e) {
                        thp_m += static_cast<double>(thp(e, k, gj, gi));
                        qv_m  += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                        u_m   += 0.5 * static_cast<double>(u_v(e, k, gj, gi) + u_v(e, k, gj, gi + 1));
                        v_m   += 0.5 * static_cast<double>(v_v(e, k, gj, gi) + v_v(e, k, gj + 1, gi));
                    }
                    const double th_k = Kokkos::max(150.0, static_cast<double>(thbar(k, gj, gi)) + thp_m * inv_ne);
                    const double thv_k = Kokkos::max(150.0, th_k * (1.0 + rv_m1 * (qv_m * inv_ne)));
                    const double u_k = u_m * inv_ne;
                    const double v_k = v_m * inv_ne;
                    if (k > 0) {
                        const double zk0 = static_cast<double>(z_s(k - 1, gj, gi));
                        const double zk1 = static_cast<double>(z_s(k, gj, gi));
                        const double dz_k = Kokkos::max(10.0, Kokkos::abs(zk1 - zk0));
                        const double z_mid = Kokkos::max(0.0, 0.5 * (zk0 + zk1) - z0_w);
                        const double thv_mid = Kokkos::max(150.0, 0.5 * (thv_prev + thv_k));
                        const double dthv = thv_k - thv_prev;
                        const double du = u_k - u_prev;
                        const double dv = v_k - v_prev;
                        const double ri_b = (g_acc / thv_mid) * (dthv * dz_k) / (du * du + dv * dv + 1.0);
                        const double dthv_dz = dthv / dz_k;

                        double lz_k = 600.0;
                        if (z_mid <= pblh_col) {
                            if (ri_b <= 0.05) {
                                lz_k = Kokkos::max(250.0, Kokkos::min(900.0, 0.45 * pblh_col));
                            } else {
                                const double ri_c = Kokkos::max(0.0, Kokkos::min(2.5, ri_b));
                                lz_k = Kokkos::max(120.0, 600.0 / (1.0 + 4.0 * ri_c));
                            }
                        }
                        double w_edge = (lz_k * lz_k) / (denom_p * dz_k * dz_k);
                        if (Kokkos::abs(z_mid - pblh_col) < 150.0 || (dthv_dz > 0.008 && ri_b > 0.25)) {
                            const double ri_pos = Kokkos::max(0.0, ri_b);
                            const double r_rat  = ri_pos / 0.5;
                            w_edge *= Kokkos::max(0.02, Kokkos::exp(-(r_rat * r_rat)));
                        }
                        wz3(k - 1, js, is) = static_cast<float>(w_edge);
                    }
                    thv_prev = thv_k;
                    u_prev   = u_k;
                    v_prev   = v_k;
                }
            });

        if (nz <= MAX_NZ_VAR) {
            Kokkos::parallel_for(
                "var3d.build_stab_lz_norm", make_policy_2d(ny_s, nx_s),
                KOKKOS_LAMBDA(int js, int is) {
                    double cp_z[MAX_NZ_VAR];
                    double id_z[MAX_NZ_VAR];
                    double vec[MAX_NZ_VAR];
                    const double w0 = static_cast<double>(wz3(0, js, is));
                    id_z[0] = 1.0 / (1.0 + w0);
                    cp_z[0] = -w0 * id_z[0];
                    for (int k = 1; k < nz; ++k) {
                        const double wl = static_cast<double>(wz3(k - 1, js, is));
                        const double wr = (k < nz - 1) ? static_cast<double>(wz3(k, js, is)) : 0.0;
                        id_z[k] = 1.0 / (1.0 + wl + wr + wl * cp_z[k - 1]);
                        cp_z[k] = -wr * id_z[k];
                    }
                    for (int k0 = 0; k0 < nz; ++k0) {
                        for (int k = 0; k < nz; ++k) vec[k] = 0.0;
                        vec[k0] = 1.0;
                        for (int p = 0; p < np_z; ++p) {
                            vec[0] *= id_z[0];
                            for (int k = 1; k < nz; ++k) {
                                const double wl = static_cast<double>(wz3(k - 1, js, is));
                                vec[k] = (vec[k] + wl * vec[k - 1]) * id_z[k];
                            }
                            for (int k = nz - 2; k >= 0; --k) {
                                vec[k] -= cp_z[k] * vec[k + 1];
                            }
                        }
                        double s2 = 0.0;
                        for (int k = 0; k < nz; ++k) s2 += vec[k] * vec[k];
                        nz3(k0, js, is) = static_cast<float>((s2 > 1.0e-30) ? (1.0 / Kokkos::sqrt(s2)) : 1.0);
                    }
                });
        } else {
            Kokkos::deep_copy(aux.norm_z_3d, 1.0f);
        }
    } else {
        aux.wz_3d     = View3D<float>{};
        aux.norm_z_3d = View3D<float>{};
    }

    // Terrain-damped & coastline-blocked symmetric edge conductances.
    // Restrict var_topo_scale damping strictly to near-surface (<= 1 km AGL: cx_syn_sfc + cx_sfc)
    // so aloft 500/300 hPa synoptic analyses are not damped over mountains.
    const bool do_topo     = (cfg.var_topo_scale_m > 0.0);
    const double inv_dh2   = do_topo ? (1.0 / (cfg.var_topo_scale_m * cfg.var_topo_scale_m)) : 0.0;
    const bool coast_block = cfg.var_coast_block;
    const bool split_sfc   = (do_topo || coast_block);
    auto lm = state.sfc.land_mask;

    // 1. Synoptic 2D edge conductances & precomputed read-only Thomas factors (tiny ny_s x nx_s!)
    aux.lm_syn = View2D<int>("var3d.lm_syn", ny_s, nx_s);
    aux.cx_syn = View2D<double>("var3d.cx_syn", ny_s, std::max(1, nx_s - 1));
    aux.cy_syn = View2D<double>("var3d.cy_syn", std::max(1, ny_s - 1), nx_s);
    if (split_sfc) {
        aux.cx_syn_sfc = View2D<double>("var3d.cx_syn_sfc", ny_s, std::max(1, nx_s - 1));
        aux.cy_syn_sfc = View2D<double>("var3d.cy_syn_sfc", std::max(1, ny_s - 1), nx_s);
    } else {
        aux.cx_syn_sfc = aux.cx_syn;
        aux.cy_syn_sfc = aux.cy_syn;
    }
    const double bx_syn = aux.beta_syn_x;
    const double by_syn = aux.beta_syn_y;
    auto lm_syn = aux.lm_syn;
    auto cx_syn = aux.cx_syn; auto cy_syn = aux.cy_syn;
    auto cx_syn_s = aux.cx_syn_sfc; auto cy_syn_s = aux.cy_syn_sfc;
    Kokkos::parallel_for(
        "var3d.build_syn_edges", make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int js, int is) {
            const int gj0 = ng + syn_to_fine_idx(js, ny, ny_s);
            const int gi0 = ng + syn_to_fine_idx(is, nx, nx_s);
            const double h0 = static_cast<double>(h_topo(gj0, gi0));
            const bool l0   = (static_cast<double>(lm(gj0, gi0)) >= 0.5);
            lm_syn(js, is)  = l0 ? 1 : 0;
            if (is < nx_s - 1) {
                cx_syn(js, is) = bx_syn;
                if (split_sfc) {
                    const int gi1 = ng + syn_to_fine_idx(is + 1, nx, nx_s);
                    const double dh = static_cast<double>(h_topo(gj0, gi1)) - h0;
                    const double w_topo = do_topo ? (bx_syn * Kokkos::exp(-dh * dh * inv_dh2)) : bx_syn;
                    const bool l1 = (static_cast<double>(lm(gj0, gi1)) >= 0.5);
                    cx_syn_s(js, is) = (!coast_block || (l0 == l1)) ? w_topo : 0.0;
                }
            }
            if (js < ny_s - 1) {
                cy_syn(js, is) = by_syn;
                if (split_sfc) {
                    const int gj1 = ng + syn_to_fine_idx(js + 1, ny, ny_s);
                    const double dh = static_cast<double>(h_topo(gj1, gi0)) - h0;
                    const double w_topo = do_topo ? (by_syn * Kokkos::exp(-dh * dh * inv_dh2)) : by_syn;
                    const bool l1 = (static_cast<double>(lm(gj1, gi0)) >= 0.5);
                    cy_syn_s(js, is) = (!coast_block || (l0 == l1)) ? w_topo : 0.0;
                }
            }
        });
    precompute_2d_thomas_x(ny_s, nx_s, aux.cx_syn, aux.cp_syn_x, aux.id_syn_x);
    precompute_2d_thomas_y(ny_s, nx_s, aux.cy_syn, aux.cp_syn_y, aux.id_syn_y);
    const double gx_syn = (nx_s > 1) ? compute_1d_norm_weights(std::vector<double>(static_cast<size_t>(nx_s - 1), aux.beta_syn_x), aux.n_passes) : 1.0;
    const double gy_syn = (ny_s > 1) ? compute_1d_norm_weights(std::vector<double>(static_cast<size_t>(ny_s - 1), aux.beta_syn_y), aux.n_passes) : 1.0;
    aux.norm_syn_x = View2D<double>("var3d.norm_syn_x", std::max(1, ny_s), std::max(1, nx_s));
    aux.norm_syn_y = View2D<double>("var3d.norm_syn_y", std::max(1, ny_s), std::max(1, nx_s));
    Kokkos::deep_copy(aux.norm_syn_x, gx_syn);
    Kokkos::deep_copy(aux.norm_syn_y, gy_syn);
    if (split_sfc) {
        precompute_2d_thomas_x(ny_s, nx_s, aux.cx_syn_sfc, aux.cp_syn_x_sfc, aux.id_syn_x_sfc);
        precompute_2d_thomas_y(ny_s, nx_s, aux.cy_syn_sfc, aux.cp_syn_y_sfc, aux.id_syn_y_sfc);
        // Normalize interior coastline/terrain block variance amplification relative to the unblocked
        // 1D synoptic profile so outer box boundaries never distort geostrophic d(pi)/dx -> v_geo.
        View2D<double> raw_unif_x, raw_unif_y;
        compute_2d_marginal_norm_x(1, nx_s, aux.n_passes, aux.beta_syn_x,
                                   aux.cx_syn, aux.cp_syn_x, aux.id_syn_x, raw_unif_x);
        compute_2d_marginal_norm_y(ny_s, 1, aux.n_passes, aux.beta_syn_y,
                                   aux.cy_syn, aux.cp_syn_y, aux.id_syn_y, raw_unif_y);
        compute_2d_marginal_norm_x(ny_s, nx_s, aux.n_passes, aux.beta_syn_x,
                                   aux.cx_syn_sfc, aux.cp_syn_x_sfc, aux.id_syn_x_sfc, aux.norm_syn_x_sfc);
        compute_2d_marginal_norm_y(ny_s, nx_s, aux.n_passes, aux.beta_syn_y,
                                   aux.cy_syn_sfc, aux.cp_syn_y_sfc, aux.id_syn_y_sfc, aux.norm_syn_y_sfc);
        auto nxs = aux.norm_syn_x_sfc;
        auto nys = aux.norm_syn_y_sfc;
        Kokkos::parallel_for(
            "var3d.rel_syn_sfc_norm", make_policy_2d(ny_s, nx_s),
            KOKKOS_LAMBDA(int js, int is) {
                nxs(js, is) = gx_syn * (nxs(js, is) / Kokkos::max(1.0e-12, raw_unif_x(0, is)));
                nys(js, is) = gy_syn * (nys(js, is) / Kokkos::max(1.0e-12, raw_unif_y(js, 0)));
            });
    } else {
        aux.cp_syn_x_sfc   = aux.cp_syn_x;   aux.id_syn_x_sfc   = aux.id_syn_x;
        aux.cp_syn_y_sfc   = aux.cp_syn_y;   aux.id_syn_y_sfc   = aux.id_syn_y;
        aux.norm_syn_x_sfc = aux.norm_syn_x; aux.norm_syn_y_sfc = aux.norm_syn_y;
    }

    // 2. Native 2D symmetric mask-aware & elevation-barrier surface edge conductances,
    //    Thomas factors, coalesced transposed X-factors, and Joint-2D marginal norm.
    //    Reused zero-copy across legs when cfg.sfc_var_cache matches static geometry & scales.
    bool sfc_cache_hit = false;
    uint64_t geom_hash = 0ULL;
    if (cfg.sfc_var_cache != nullptr) {
        geom_hash = compute_sfc_geom_hash_gpu(ny, nx, ng, lm, h_topo);
        const StaticSfcVarCache& sc = *cfg.sfc_var_cache;
        if (sc.valid &&
            sc.ny == ny && sc.nx == nx && sc.n_passes == aux.n_passes &&
            sc.dx == aux.dx && sc.dy == aux.dy &&
            sc.sfc_horiz_loc_m == cfg.sfc_horiz_loc_m &&
            sc.var_topo_scale_m == cfg.var_topo_scale_m &&
            sc.var_coast_block == cfg.var_coast_block &&
            sc.geom_hash == geom_hash &&
            sc.norm_sfc_2d.extent_int(0) == ny && sc.norm_sfc_2d.extent_int(1) == nx) {
            aux.cx_sfc      = sc.cx_sfc;
            aux.cy_sfc      = sc.cy_sfc;
            aux.cp_sfc_x    = sc.cp_sfc_x;
            aux.id_sfc_x    = sc.id_sfc_x;
            aux.cp_sfc_y    = sc.cp_sfc_y;
            aux.id_sfc_y    = sc.id_sfc_y;
            aux.cx_sfc_T    = sc.cx_sfc_T;
            aux.cp_sfc_x_T  = sc.cp_sfc_x_T;
            aux.id_sfc_x_T  = sc.id_sfc_x_T;
            aux.norm_sfc_2d = sc.norm_sfc_2d;
            ++cfg.sfc_var_cache->hits;
            sfc_cache_hit = true;
        }
    }
    if (!sfc_cache_hit) {
        auto cx_sfc = aux.cx_sfc; auto cy_sfc = aux.cy_sfc;
        Kokkos::parallel_for(
            "var3d.build_aux_sfc", make_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                const int gj = ng + j, gi = ng + i;
                const bool l0 = (static_cast<double>(lm(gj, gi)) >= 0.5);
                if (i < nx - 1) {
                    const bool l1 = (static_cast<double>(lm(gj, gi + 1)) >= 0.5);
                    const bool allow = (!coast_block) || (l0 == l1);
                    const double dh = static_cast<double>(h_topo(gj, gi + 1) - h_topo(gj, gi));
                    const double tf = do_topo ? Kokkos::exp(-dh * dh * inv_dh2) : 1.0;
                    cx_sfc(j, i) = allow ? (bsx * tf) : 0.0;
                }
                if (j < ny - 1) {
                    const bool l1 = (static_cast<double>(lm(gj + 1, gi)) >= 0.5);
                    const bool allow = (!coast_block) || (l0 == l1);
                    const double dh = static_cast<double>(h_topo(gj + 1, gi) - h_topo(gj, gi));
                    const double tf = do_topo ? Kokkos::exp(-dh * dh * inv_dh2) : 1.0;
                    cy_sfc(j, i) = allow ? (bsy * tf) : 0.0;
                }
            });
        precompute_2d_thomas_x(ny, nx, aux.cx_sfc, aux.cp_sfc_x, aux.id_sfc_x);
        precompute_2d_thomas_y(ny, nx, aux.cy_sfc, aux.cp_sfc_y, aux.id_sfc_y);
        if (nx > 1 && aux.beta_sfc_x > 0.0) {
            transpose_2d_gpu(aux.cx_sfc, aux.cx_sfc_T);
            transpose_2d_gpu(aux.cp_sfc_x, aux.cp_sfc_x_T);
            transpose_2d_gpu(aux.id_sfc_x, aux.id_sfc_x_T);
        }
        compute_2d_joint_norm_interleaved_sfc(ny, nx, aux.n_passes, aux.beta_sfc_x, aux.beta_sfc_y,
                                              aux.cx_sfc, aux.cp_sfc_x, aux.id_sfc_x,
                                              aux.cy_sfc, aux.cp_sfc_y, aux.id_sfc_y,
                                              aux.norm_sfc_2d);
        if (cfg.sfc_var_cache != nullptr) {
            StaticSfcVarCache& sc = *cfg.sfc_var_cache;
            sc.valid            = true;
            sc.ny               = ny;
            sc.nx               = nx;
            sc.n_passes         = aux.n_passes;
            sc.dx               = aux.dx;
            sc.dy               = aux.dy;
            sc.sfc_horiz_loc_m  = cfg.sfc_horiz_loc_m;
            sc.var_topo_scale_m = cfg.var_topo_scale_m;
            sc.var_coast_block  = cfg.var_coast_block;
            sc.geom_hash        = geom_hash;
            sc.cx_sfc           = aux.cx_sfc;
            sc.cy_sfc           = aux.cy_sfc;
            sc.cp_sfc_x         = aux.cp_sfc_x;
            sc.id_sfc_x         = aux.id_sfc_x;
            sc.cp_sfc_y         = aux.cp_sfc_y;
            sc.id_sfc_y         = aux.id_sfc_y;
            sc.cx_sfc_T         = aux.cx_sfc_T;
            sc.cp_sfc_x_T       = aux.cp_sfc_x_T;
            sc.id_sfc_x_T       = aux.id_sfc_x_T;
            sc.norm_sfc_2d      = aux.norm_sfc_2d;
            ++sc.misses;
        }
    }
    if (nx > 1 && aux.beta_sfc_x > 0.0) {
        aux.sfc_T = View3D<double>("var3d.sfc_T", 4, nx, ny);
    }
}

// Unified 3D self-adjoint implicit Thomas smoother for all 4 synoptic fields (f3: (4, nz, ny_s, nx_s))
// Axis: 0 = X (D_x S_x forward, S_x D_x adjoint), 1 = Y (D_y S_y forward, S_y D_y adjoint), 2 = Z
template <int Axis>
void smooth_f3_axis_inplace(const View4D<double>& f3, const VarAux& aux, const Grid& grid, bool adj = false) {
    (void)adj;
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s, ny = aux.ny, nx = aux.nx, ng = aux.ng;
    const int np = aux.n_passes;
    if constexpr (Axis == 0) {
        if (nx_s <= 1 || aux.beta_syn_x <= 0.0) return;
        auto cx_a = aux.cx_syn;     auto cp_a = aux.cp_syn_x;     auto id_a = aux.id_syn_x;     auto nx_a = aux.norm_syn_x;
        auto cx_s = aux.cx_syn_sfc; auto cp_s = aux.cp_syn_x_sfc; auto id_s = aux.id_syn_x_sfc; auto nx_s_v = aux.norm_syn_x_sfc;
        auto near_k = aux.is_near_sfc_k;
        Kokkos::parallel_for(
            "var3d.sm3_x", make_policy_3d({0, 0, 0}, {4, nz, ny_s}),
            KOKKOS_LAMBDA(int c, int k, int j) {
                const bool ns = (near_k(k) != 0);
                if (adj) {
                    for (int i = 0; i < nx_s; ++i) {
                        f3(c, k, j, i) *= (ns ? nx_s_v(j, i) : nx_a(j, i));
                    }
                }
                for (int p = 0; p < np; ++p) {
                    f3(c, k, j, 0) *= (ns ? id_s(j, 0) : id_a(j, 0));
                    for (int i = 1; i < nx_s; ++i) {
                        const double wl = ns ? cx_s(j, i - 1) : cx_a(j, i - 1);
                        const double id = ns ? id_s(j, i)     : id_a(j, i);
                        f3(c, k, j, i) = (f3(c, k, j, i) + wl * f3(c, k, j, i - 1)) * id;
                    }
                    for (int i = nx_s - 2; i >= 0; --i) {
                        const double cp = ns ? cp_s(j, i) : cp_a(j, i);
                        f3(c, k, j, i) -= cp * f3(c, k, j, i + 1);
                    }
                }
                if (!adj) {
                    for (int i = 0; i < nx_s; ++i) {
                        f3(c, k, j, i) *= (ns ? nx_s_v(j, i) : nx_a(j, i));
                    }
                }
            });
    } else if constexpr (Axis == 1) {
        if (ny_s <= 1 || aux.beta_syn_y <= 0.0) return;
        auto cy_a = aux.cy_syn;     auto cp_a = aux.cp_syn_y;     auto id_a = aux.id_syn_y;     auto ny_a = aux.norm_syn_y;
        auto cy_s = aux.cy_syn_sfc; auto cp_s = aux.cp_syn_y_sfc; auto id_s = aux.id_syn_y_sfc; auto ny_s_v = aux.norm_syn_y_sfc;
        auto near_k = aux.is_near_sfc_k;
        Kokkos::parallel_for(
            "var3d.sm3_y", make_policy_3d({0, 0, 0}, {4, nz, nx_s}),
            KOKKOS_LAMBDA(int c, int k, int i) {
                const bool ns = (near_k(k) != 0);
                if (adj) {
                    for (int j = 0; j < ny_s; ++j) {
                        f3(c, k, j, i) *= (ns ? ny_s_v(j, i) : ny_a(j, i));
                    }
                }
                for (int p = 0; p < np; ++p) {
                    f3(c, k, 0, i) *= (ns ? id_s(0, i) : id_a(0, i));
                    for (int j = 1; j < ny_s; ++j) {
                        const double wl = ns ? cy_s(j - 1, i) : cy_a(j - 1, i);
                        const double id = ns ? id_s(j, i)     : id_a(j, i);
                        f3(c, k, j, i) = (f3(c, k, j, i) + wl * f3(c, k, j - 1, i)) * id;
                    }
                    for (int j = ny_s - 2; j >= 0; --j) {
                        const double cp = ns ? cp_s(j, i) : cp_a(j, i);
                        f3(c, k, j, i) -= cp * f3(c, k, j + 1, i);
                    }
                }
                if (!adj) {
                    for (int j = 0; j < ny_s; ++j) {
                        f3(c, k, j, i) *= (ns ? ny_s_v(j, i) : ny_a(j, i));
                    }
                }
            });
    } else {
        if (nz <= 1) return;
        if (aux.enable_stability_lz && aux.wz_3d.size() > 0 && aux.norm_z_3d.size() > 0) {
            auto wz3 = aux.wz_3d;
            auto nz3 = aux.norm_z_3d;
            if (adj) {
                Kokkos::parallel_for(
                    "var3d.sm3_z_stab_dadj", make_policy_4d({0, 0, 0, 0}, {4, nz, ny_s, nx_s}),
                    KOKKOS_LAMBDA(int c, int k, int js, int is) {
                        f3(c, k, js, is) *= static_cast<double>(nz3(k, js, is));
                    });
            }
            if (nz <= MAX_NZ_VAR) {
                for (int p = 0; p < np; ++p) {
                    Kokkos::parallel_for(
                        "var3d.sm3_z_stab", make_policy_3d({0, 0, 0}, {4, ny_s, nx_s}),
                        KOKKOS_LAMBDA(int c, int js, int is) {
                            double cp_z[MAX_NZ_VAR];
                            double wr_prev = static_cast<double>(wz3(0, js, is));
                            const double a0 = 1.0 + wr_prev;
                            cp_z[0] = -wr_prev / a0;
                            f3(c, 0, js, is) /= a0;
                            for (int k = 1; k < nz; ++k) {
                                const double wl = wr_prev;
                                const double wr = (k < nz - 1) ? static_cast<double>(wz3(k, js, is)) : 0.0;
                                const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp_z[k - 1]);
                                cp_z[k] = -wr * inv_d;
                                f3(c, k, js, is) = (f3(c, k, js, is) + wl * f3(c, k - 1, js, is)) * inv_d;
                                wr_prev = wr;
                            }
                            for (int k = nz - 2; k >= 0; --k)
                                f3(c, k, js, is) -= cp_z[k] * f3(c, k + 1, js, is);
                        });
                }
            } else {
                View3D<double> cp_z_fb("var3d.cpz_stab_fb", nz, ny_s, nx_s);
                for (int c = 0; c < 4; ++c) {
                    for (int p = 0; p < np; ++p) {
                        Kokkos::parallel_for(
                            "var3d.sm3_z_stab_fb", make_policy_2d(ny_s, nx_s),
                            KOKKOS_LAMBDA(int js, int is) {
                                double wr_prev = static_cast<double>(wz3(0, js, is));
                                const double a0 = 1.0 + wr_prev;
                                cp_z_fb(0, js, is) = -wr_prev / a0;
                                f3(c, 0, js, is) /= a0;
                                for (int k = 1; k < nz; ++k) {
                                    const double wl = wr_prev;
                                    const double wr = (k < nz - 1) ? static_cast<double>(wz3(k, js, is)) : 0.0;
                                    const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp_z_fb(k - 1, js, is));
                                    cp_z_fb(k, js, is) = -wr * inv_d;
                                    f3(c, k, js, is) = (f3(c, k, js, is) + wl * f3(c, k - 1, js, is)) * inv_d;
                                    wr_prev = wr;
                                }
                                for (int k = nz - 2; k >= 0; --k)
                                    f3(c, k, js, is) -= cp_z_fb(k, js, is) * f3(c, k + 1, js, is);
                            });
                    }
                }
            }
            if (!adj) {
                Kokkos::parallel_for(
                    "var3d.sm3_z_stab_dfwd", make_policy_4d({0, 0, 0, 0}, {4, nz, ny_s, nx_s}),
                    KOKKOS_LAMBDA(int c, int k, int js, int is) {
                        f3(c, k, js, is) *= static_cast<double>(nz3(k, js, is));
                    });
            }
            return;
        }
        if (aux.lz2_d <= 0.0 && aux.lz2_wind_d <= 0.0) return;
        const double lz2_th = aux.lz2_d;
        const double lz2_w  = aux.lz2_wind_d;
        auto z_s   = grid.z_s;
        auto nz_th = aux.norm_syn_z;
        auto nz_w  = aux.norm_syn_z_wind;
        if (adj) {
            Kokkos::parallel_for(
                "var3d.sm3_z_dadj", make_policy_4d({0, 0, 0, 0}, {4, nz, ny_s, nx_s}),
                KOKKOS_LAMBDA(int c, int k, int js, int is) {
                    const double lz2 = (c >= 2) ? lz2_w : lz2_th;
                    if (lz2 <= 0.0) return;
                    f3(c, k, js, is) *= (c >= 2) ? nz_w(k) : nz_th(k);
                });
        }
        if (nz <= MAX_NZ_VAR) {
            for (int p = 0; p < np; ++p) {
                Kokkos::parallel_for(
                    "var3d.sm3_z", make_policy_3d({0, 0, 0}, {4, ny_s, nx_s}),
                    KOKKOS_LAMBDA(int c, int js, int is) {
                        const double lz2 = (c >= 2) ? lz2_w : lz2_th;
                        if (lz2 <= 0.0) return;
                        const int gj = ng + syn_to_fine_idx(js, ny, ny_s);
                        const int gi = ng + syn_to_fine_idx(is, nx, nx_s);
                        double cp_z[MAX_NZ_VAR];
                        const double dz0 = Kokkos::max(10.0, Kokkos::abs(static_cast<double>(z_s(1, gj, gi) - z_s(0, gj, gi))));
                        double wr_prev = lz2 / (dz0 * dz0);
                        const double a0 = 1.0 + wr_prev;
                        cp_z[0] = -wr_prev / a0;
                        f3(c, 0, js, is) /= a0;
                        for (int k = 1; k < nz; ++k) {
                            const double wl = wr_prev;
                            double wr = 0.0;
                            if (k < nz - 1) {
                                const double dzk = Kokkos::max(10.0, Kokkos::abs(static_cast<double>(z_s(k + 1, gj, gi) - z_s(k, gj, gi))));
                                wr = lz2 / (dzk * dzk);
                            }
                            const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp_z[k - 1]);
                            cp_z[k] = -wr * inv_d;
                            f3(c, k, js, is) = (f3(c, k, js, is) + wl * f3(c, k - 1, js, is)) * inv_d;
                            wr_prev = wr;
                        }
                        for (int k = nz - 2; k >= 0; --k)
                            f3(c, k, js, is) -= cp_z[k] * f3(c, k + 1, js, is);
                    });
            }
        } else {
            View3D<double> cp_z_fb("var3d.cpz_fb", nz, ny_s, nx_s);
            for (int c = 0; c < 4; ++c) {
                const double lz2 = (c >= 2) ? lz2_w : lz2_th;
                if (lz2 <= 0.0) continue;
                for (int p = 0; p < np; ++p) {
                    Kokkos::parallel_for(
                        "var3d.sm3_z_fb", make_policy_2d(ny_s, nx_s),
                        KOKKOS_LAMBDA(int js, int is) {
                            const int gj = ng + syn_to_fine_idx(js, ny, ny_s);
                            const int gi = ng + syn_to_fine_idx(is, nx, nx_s);
                            const double dz0 = Kokkos::max(10.0, Kokkos::abs(static_cast<double>(z_s(1, gj, gi) - z_s(0, gj, gi))));
                            double wr_prev = lz2 / (dz0 * dz0);
                            const double a0 = 1.0 + wr_prev;
                            cp_z_fb(0, js, is) = -wr_prev / a0;
                            f3(c, 0, js, is) /= a0;
                            for (int k = 1; k < nz; ++k) {
                                const double wl = wr_prev;
                                double wr = 0.0;
                                if (k < nz - 1) {
                                    const double dzk = Kokkos::max(10.0, Kokkos::abs(static_cast<double>(z_s(k + 1, gj, gi) - z_s(k, gj, gi))));
                                    wr = lz2 / (dzk * dzk);
                                }
                                const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp_z_fb(k - 1, js, is));
                                cp_z_fb(k, js, is) = -wr * inv_d;
                                f3(c, k, js, is) = (f3(c, k, js, is) + wl * f3(c, k - 1, js, is)) * inv_d;
                                wr_prev = wr;
                            }
                            for (int k = nz - 2; k >= 0; --k)
                                f3(c, k, js, is) -= cp_z_fb(k, js, is) * f3(c, k + 1, js, is);
                        });
                }
            }
        }
        if (!adj) {
            Kokkos::parallel_for(
                "var3d.sm3_z_dfwd", make_policy_4d({0, 0, 0, 0}, {4, nz, ny_s, nx_s}),
                KOKKOS_LAMBDA(int c, int k, int js, int is) {
                    const double lz2 = (c >= 2) ? lz2_w : lz2_th;
                    if (lz2 <= 0.0) return;
                    f3(c, k, js, is) *= (c >= 2) ? nz_w(k) : nz_th(k);
                });
        }
    }
}

// Unified 2D self-adjoint Thomas smoother (terrain-damped Psfc on synoptic grid)
void smooth_ps_inplace(const View2D<double>& ps, const VarAux& aux, bool reverse_axes) {
    const int ny_s = aux.ny_s, nx_s = aux.nx_s, np = aux.n_passes;
    for (int step = 0; step < 2; ++step) {
        const int ax = reverse_axes ? (1 - step) : step;
        if (ax == 0) {
            if (nx_s <= 1 || aux.beta_syn_x <= 0.0) continue;
            auto cx = aux.cx_syn; auto cp = aux.cp_syn_x; auto id = aux.id_syn_x; auto nx_v = aux.norm_syn_x;
            Kokkos::parallel_for("var3d.smps_x", ny_s, KOKKOS_LAMBDA(int j) {
                if (reverse_axes) {
                    for (int i = 0; i < nx_s; ++i) ps(j, i) *= nx_v(j, i);
                }
                for (int p = 0; p < np; ++p) {
                    ps(j, 0) *= id(j, 0);
                    for (int i = 1; i < nx_s; ++i)
                        ps(j, i) = (ps(j, i) + cx(j, i - 1) * ps(j, i - 1)) * id(j, i);
                    for (int i = nx_s - 2; i >= 0; --i)
                        ps(j, i) -= cp(j, i) * ps(j, i + 1);
                }
                if (!reverse_axes) {
                    for (int i = 0; i < nx_s; ++i) ps(j, i) *= nx_v(j, i);
                }
            });
        } else {
            if (ny_s <= 1 || aux.beta_syn_y <= 0.0) continue;
            auto cy = aux.cy_syn; auto cp = aux.cp_syn_y; auto id = aux.id_syn_y; auto ny_v = aux.norm_syn_y;
            Kokkos::parallel_for("var3d.smps_y", nx_s, KOKKOS_LAMBDA(int i) {
                if (reverse_axes) {
                    for (int j = 0; j < ny_s; ++j) ps(j, i) *= ny_v(j, i);
                }
                for (int p = 0; p < np; ++p) {
                    ps(0, i) *= id(0, i);
                    for (int j = 1; j < ny_s; ++j)
                        ps(j, i) = (ps(j, i) + cy(j - 1, i) * ps(j - 1, i)) * id(j, i);
                    for (int j = ny_s - 2; j >= 0; --j)
                        ps(j, i) -= cp(j, i) * ps(j + 1, i);
                }
                if (!reverse_axes) {
                    for (int j = 0; j < ny_s; ++j) ps(j, i) *= ny_v(j, i);
                }
            });
        }
    }
}

void smooth_sfc_masked_inplace(const View3D<double>& sfc, const VarAux& aux, bool reverse_axes) {
    const int ny = aux.ny, nx = aux.nx, np = aux.n_passes;
    const bool do_x = (nx > 1 && aux.beta_sfc_x > 0.0 && np > 0);
    const bool do_y = (ny > 1 && aux.beta_sfc_y > 0.0 && np > 0);
    if (!do_x && !do_y) return;

    auto cx = aux.cx_sfc; auto cp_x = aux.cp_sfc_x; auto id_x = aux.id_sfc_x;
    auto cy = aux.cy_sfc; auto cp_y = aux.cp_sfc_y; auto id_y = aux.id_sfc_y;
    auto n2d = aux.norm_sfc_2d;
    const bool use_coal_x = (do_x &&
                             aux.sfc_T.extent_int(0) == 4 &&
                             aux.sfc_T.extent_int(1) == nx &&
                             aux.sfc_T.extent_int(2) == ny &&
                             aux.cx_sfc_T.extent_int(0) == nx - 1 &&
                             aux.cp_sfc_x_T.extent_int(0) == nx &&
                             aux.id_sfc_x_T.extent_int(0) == nx);
    auto sfc_T   = aux.sfc_T;
    auto cx_T    = aux.cx_sfc_T;
    auto cp_x_T  = aux.cp_sfc_x_T;
    auto id_x_T  = aux.id_sfc_x_T;

    auto apply_d2d = [&]() {
        Kokkos::parallel_for(
            "var3d.smsfc_d2d", make_policy_3d({0, 0, 0}, {4, ny, nx}),
            KOKKOS_LAMBDA(int c, int j, int i) { sfc(c, j, i) *= n2d(j, i); });
    };
    auto apply_x1 = [&]() {
        if (!do_x) return;
        if (use_coal_x) {
            transpose_sfc_3d_gpu(sfc, sfc_T);
            Kokkos::parallel_for(
                "var3d.smsfc_x1_T",
                Kokkos::RangePolicy<ExecSpace>(0, 4 * ny),
                KOKKOS_LAMBDA(int tid) {
                    const int c = tid / ny;
                    const int j = tid - c * ny;
                    sfc_T(c, 0, j) *= id_x_T(0, j);
                    for (int i = 1; i < nx; ++i)
                        sfc_T(c, i, j) = (sfc_T(c, i, j) + cx_T(i - 1, j) * sfc_T(c, i - 1, j)) * id_x_T(i, j);
                    for (int i = nx - 2; i >= 0; --i)
                        sfc_T(c, i, j) -= cp_x_T(i, j) * sfc_T(c, i + 1, j);
                });
            transpose_sfc_3d_gpu(sfc_T, sfc);
        } else {
            Kokkos::parallel_for("var3d.smsfc_x1", make_policy_2d(4, ny), KOKKOS_LAMBDA(int c, int j) {
                sfc(c, j, 0) *= id_x(j, 0);
                for (int i = 1; i < nx; ++i)
                    sfc(c, j, i) = (sfc(c, j, i) + cx(j, i - 1) * sfc(c, j, i - 1)) * id_x(j, i);
                for (int i = nx - 2; i >= 0; --i)
                    sfc(c, j, i) -= cp_x(j, i) * sfc(c, j, i + 1);
            });
        }
    };
    auto apply_y1 = [&]() {
        if (!do_y) return;
        Kokkos::parallel_for(
            "var3d.smsfc_y1",
            Kokkos::RangePolicy<ExecSpace>(0, 4 * nx),
            KOKKOS_LAMBDA(int tid) {
                const int c = tid / nx;
                const int i = tid - c * nx;
                sfc(c, 0, i) *= id_y(0, i);
                for (int j = 1; j < ny; ++j)
                    sfc(c, j, i) = (sfc(c, j, i) + cy(j - 1, i) * sfc(c, j - 1, i)) * id_y(j, i);
                for (int j = ny - 2; j >= 0; --j)
                    sfc(c, j, i) -= cp_y(j, i) * sfc(c, j + 1, i);
            });
    };

    if (reverse_axes) {
        // Exact adjoint (S_x^{(1)} S_y^{(1)})^{np} D_2D: D_2D -> (Y -> X) x np
        apply_d2d();
        for (int p = 0; p < np; ++p) {
            apply_y1();
            apply_x1();
        }
    } else {
        // Forward D_2D (S_y^{(1)} S_x^{(1)})^{np}: (X -> Y) x np -> D_2D
        for (int p = 0; p < np; ++p) {
            apply_x1();
            apply_y1();
        }
        apply_d2d();
    }
}

void scale_ctrl_inplace(VarCtrl& w, const VarAux& aux) {
    const double s_ps = aux.scale_ps;
    const double sf0 = aux.scale_f3[0], sf1 = aux.scale_f3[1], sf2 = aux.scale_f3[2], sf3 = aux.scale_f3[3];
    const double ss0 = aux.scale_sfc[0], ss1 = aux.scale_sfc[1], ss2 = aux.scale_sfc[2], ss3 = aux.scale_sfc[3];
    auto ps = w.ps; auto f3 = w.f3; auto sfc = w.sfc; auto qz = aux.qv_z_scale;
    auto q2s = aux.q2m_scale;
    const bool has_q2s = (q2s.extent_int(0) == aux.ny && q2s.extent_int(1) == aux.nx);
    Kokkos::parallel_for("var3d.sc_ps", make_policy_2d(aux.ny_s, aux.nx_s),
        KOKKOS_LAMBDA(int j, int i) { ps(j, i) *= s_ps; });
    Kokkos::parallel_for("var3d.sc_f3", make_policy_3d({0, 0, 0}, {aux.nz, aux.ny_s, aux.nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            f3(0, k, j, i) *= sf0; f3(1, k, j, i) *= sf1 * qz(k);
            f3(2, k, j, i) *= sf2; f3(3, k, j, i) *= sf3;
        });
    Kokkos::parallel_for("var3d.sc_sfc", make_policy_2d(aux.ny, aux.nx),
        KOKKOS_LAMBDA(int j, int i) {
            sfc(0, j, i) *= ss0;
            sfc(1, j, i) *= has_q2s ? (ss1 * q2s(j, i)) : ss1;
            sfc(2, j, i) *= ss2;
            sfc(3, j, i) *= ss3;
        });
}

// In-place B^{1/2} = Sigma * S (Z -> X -> Y -> scale) and exact adjoint B^{1/2 T} = S^T * Sigma (scale -> Y -> X -> Z).
// Guarantees diag(B) == Sigma^2 everywhere (no smoothing across spatially varying qv_z_scale / q2m_scale)
// while preserving 0.000000 land<->water isolation and exact discrete self-adjointness (<1e-15).
void apply_B_half_inplace(const VarAux& aux, const Grid& grid, VarCtrl& w) {
    smooth_ps_inplace(w.ps, aux, false);
    smooth_f3_axis_inplace<2>(w.f3, aux, grid, false);
    smooth_f3_axis_inplace<0>(w.f3, aux, grid, false);
    smooth_f3_axis_inplace<1>(w.f3, aux, grid, false);
    smooth_sfc_masked_inplace(w.sfc, aux, false);
    scale_ctrl_inplace(w, aux);
}

void apply_B_half_adj_inplace(const VarAux& aux, const Grid& grid, VarCtrl& w) {
    scale_ctrl_inplace(w, aux);
    smooth_ps_inplace(w.ps, aux, true);
    smooth_f3_axis_inplace<1>(w.f3, aux, grid, true);
    smooth_f3_axis_inplace<0>(w.f3, aux, grid, true);
    smooth_f3_axis_inplace<2>(w.f3, aux, grid, true);
    smooth_sfc_masked_inplace(w.sfc, aux, true);
}

// Exact-adjoint Helmholtz Mode-0-orthogonal hydrostatic integration K_hyd & K_hyd^T for DualRes packed5.
// Preserves barotropic surface-pressure increment ps0 = f5(0,0,j,i) uniformly across ALL k = 0..nz-1
// while projecting thermal hydrostatic pi_bot(k) onto the Helmholtz Mode-0-orthogonal subspace:
//   f5(0, k) = ps0 + pi_bot(k) - sum_m w_m0(m) * pi_bot(m)
// Exact transpose writes g5(0, 0) = sum_k g_in(0, k) and zeroes g5(0, k>=1).
void apply_K_hyd_f5_inplace(const VarAux& aux, const View4D<double>& f5) {
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s;
    auto a_th = aux.a_th; auto a_qv = aux.a_qv; auto h_hyd = aux.h_hyd; auto w_m0 = aux.w_m0;
    Kokkos::parallel_for(
        "var3d.khyd_f5_fwd", make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            const double ps0 = f5(0, 0, j, i);
            double pi_cur = 0.0;
            double c_m0 = 0.0;
            double thv_prev = a_th(0, j, i) * f5(1, 0, j, i) + a_qv(0, j, i) * f5(2, 0, j, i);
            for (int k = 1; k < nz; ++k) {
                const double thv_cur = a_th(k, j, i) * f5(1, k, j, i) + a_qv(k, j, i) * f5(2, k, j, i);
                pi_cur += h_hyd(k, j, i) * (thv_prev + thv_cur);
                f5(0, k, j, i) = pi_cur;
                c_m0 += w_m0(k, j, i) * pi_cur;
                thv_prev = thv_cur;
            }
            const double shift = ps0 - c_m0;
            f5(0, 0, j, i) = shift;
            for (int k = 1; k < nz; ++k) {
                f5(0, k, j, i) += shift;
            }
        });
}

void apply_K_hyd_f5_adj_inplace(const VarAux& aux, const View4D<double>& g5) {
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s;
    auto a_th = aux.a_th; auto a_qv = aux.a_qv; auto h_hyd = aux.h_hyd; auto w_m0 = aux.w_m0;
    Kokkos::parallel_for(
        "var3d.khyd_f5_adj", make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            double s_tot = 0.0;
            for (int k = 0; k < nz; ++k) {
                s_tot += g5(0, k, j, i);
            }
            double s = 0.0, thv_above = 0.0;
            for (int k = nz - 1; k >= 0; --k) {
                double thv_adj_k = thv_above;
                if (k >= 1) {
                    s += g5(0, k, j, i) - w_m0(k, j, i) * s_tot;
                    const double hs = h_hyd(k, j, i) * s;
                    thv_adj_k += hs;
                    thv_above = hs;
                    g5(0, k, j, i) = 0.0;
                } else {
                    g5(0, 0, j, i) = s_tot;
                    thv_above = 0.0;
                }
                g5(1, k, j, i) += a_th(k, j, i) * thv_adj_k;
                g5(2, k, j, i) += a_qv(k, j, i) * thv_adj_k;
            }
        });
}

// Forward Linear Balance K_bal: smoothed control w -> physical increment dx
// Exact-adjoint Helmholtz Mode-0-orthogonal thermal hydrostatic balance:
//   dpi(k) = w.ps + (pi_bot(k) - sum_m w_m0(m) * pi_bot(m))
// Eliminates spurious 310 m/s external Lamb waves from aloft thermal/radiance increments
// while keeping exact discrete hydrostatic balance and FP64 adjoint (< 1e-15).
void apply_K_bal(const VarAux& aux, const VarCtrl& w, VarPhys& dx) {
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s;
    const double inv_dx = (aux.dx_s > 0.0) ? (1.0 / aux.dx_s) : 0.0;
    const double inv_dy = (aux.dy_s > 0.0) ? (1.0 / aux.dy_s) : 0.0;

    auto a_th = aux.a_th; auto a_qv = aux.a_qv; auto h_hyd = aux.h_hyd; auto c_geo = aux.c_geo;
    auto w_m0 = aux.w_m0;
    auto w_ps = w.ps; auto w_f3 = w.f3; auto d_f3 = dx.f3;

    // 1. Copy th, qv and compute Mode-0-orthogonal linear hydrostatic pi + barotropic w.ps
    Kokkos::parallel_for(
        "var3d.kbal_hyd", make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            double pi_cur = 0.0;
            double c_m0 = 0.0;
            const double th0 = w_f3(0, 0, j, i), qv0 = w_f3(1, 0, j, i);
            double thv_prev = a_th(0, j, i) * th0 + a_qv(0, j, i) * qv0;
            d_f3(0, 0, j, i) = 0.0; d_f3(1, 0, j, i) = th0; d_f3(2, 0, j, i) = qv0;
            for (int k = 1; k < nz; ++k) {
                const double thk = w_f3(0, k, j, i), qvk = w_f3(1, k, j, i);
                const double thv_cur = a_th(k, j, i) * thk + a_qv(k, j, i) * qvk;
                pi_cur += h_hyd(k, j, i) * (thv_prev + thv_cur);
                d_f3(0, k, j, i) = pi_cur; d_f3(1, k, j, i) = thk; d_f3(2, k, j, i) = qvk;
                c_m0 += w_m0(k, j, i) * pi_cur;
                thv_prev = thv_cur;
            }
            const double shift = w_ps(j, i) - c_m0;
            for (int k = 0; k < nz; ++k) {
                d_f3(0, k, j, i) += shift;
            }
        });

    // 2. Damped geostrophic / thermal-wind balanced horizontal winds (skipped when c_geo absent in pass2_meso_mode)
    const bool has_c_geo = (c_geo.size() > 0 && c_geo.extent_int(0) >= nz);
    Kokkos::parallel_for(
        "var3d.kbal_geo", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            if (!has_c_geo) {
                d_f3(3, k, j, i) = w_f3(2, k, j, i);
                d_f3(4, k, j, i) = w_f3(3, k, j, i);
                return;
            }
            double dpi_dx = 0.0, dpi_dy = 0.0;
            if (nx_s >= 2) {
                dpi_dx = (i == 0) ? ((d_f3(0, k, j, 1) - d_f3(0, k, j, 0)) * inv_dx)
                       : (i == nx_s - 1) ? ((d_f3(0, k, j, nx_s - 1) - d_f3(0, k, j, nx_s - 2)) * inv_dx)
                       : (0.5 * (d_f3(0, k, j, i + 1) - d_f3(0, k, j, i - 1)) * inv_dx);
            }
            if (ny_s >= 2) {
                dpi_dy = (j == 0) ? ((d_f3(0, k, 1, i) - d_f3(0, k, 0, i)) * inv_dy)
                       : (j == ny_s - 1) ? ((d_f3(0, k, ny_s - 1, i) - d_f3(0, k, ny_s - 2, i)) * inv_dy)
                       : (0.5 * (d_f3(0, k, j + 1, i) - d_f3(0, k, j - 1, i)) * inv_dy);
            }
            const double cg = c_geo(k, j, i);
            d_f3(3, k, j, i) = w_f3(2, k, j, i) - cg * dpi_dy;
            d_f3(4, k, j, i) = w_f3(3, k, j, i) + cg * dpi_dx;
        });

    // 3. Mask-isolated surface control block (strictly zero land->water or aloft leak)
    Kokkos::deep_copy(dx.sfc, w.sfc);
}

// Exact Adjoint K_bal^T: physical gradient g (f3(0, 3..4) overwritten in-place as scratch!) -> w_adj
void apply_K_bal_adj(const VarAux& aux, VarPhys& g, VarCtrl& w_adj) {
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s;
    const double inv_dx = (aux.dx_s > 0.0) ? (1.0 / aux.dx_s) : 0.0;
    const double inv_dy = (aux.dy_s > 0.0) ? (1.0 / aux.dy_s) : 0.0;

    Kokkos::deep_copy(w_adj.sfc, g.sfc);
    auto g_f3 = g.f3;

    // 1. Copy unbalanced wind adjoints into w_adj.f3(2..3) & alias px, py in-place in g_f3(3..4) (0 B extra VRAM!)
    auto c_geo = aux.c_geo; auto o_f3 = w_adj.f3;
    const bool has_c_geo = (c_geo.size() > 0 && c_geo.extent_int(0) >= nz);
    Kokkos::parallel_for(
        "var3d.kbal_adj_geo", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const double gu = g_f3(3, k, j, i), gv = g_f3(4, k, j, i);
            o_f3(2, k, j, i) = gu;
            o_f3(3, k, j, i) = gv;
            if (has_c_geo) {
                const double cg = c_geo(k, j, i);
                g_f3(3, k, j, i) = +cg * gv; // px in-place
                g_f3(4, k, j, i) = -cg * gu; // py in-place
            }
        });

    // 3. Exact D_x^T(px) + D_y^T(py) + Mode-0-orthogonal top-down hydrostatic adjoint
    auto a_th = aux.a_th; auto a_qv = aux.a_qv; auto h_hyd = aux.h_hyd; auto w_m0 = aux.w_m0;
    auto o_ps = w_adj.ps;
    Kokkos::parallel_for(
        "var3d.kbal_adj_hyd", make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            double s_tot = 0.0;
            for (int k = 0; k < nz; ++k) {
                double dx_t = 0.0, dy_t = 0.0;
                if (has_c_geo && nx_s >= 2) {
                    if (i >= 1) dx_t += ((i - 1 == 0) ? 1.0 : 0.5) * g_f3(3, k, j, i - 1);
                    if (i == 0) dx_t -= g_f3(3, k, j, 0);
                    else if (i == nx_s - 1) dx_t += g_f3(3, k, j, nx_s - 1);
                    if (i + 1 < nx_s) dx_t += ((i + 1 == nx_s - 1) ? -1.0 : -0.5) * g_f3(3, k, j, i + 1);
                    dx_t *= inv_dx;
                }
                if (has_c_geo && ny_s >= 2) {
                    if (j >= 1) dy_t += ((j - 1 == 0) ? 1.0 : 0.5) * g_f3(4, k, j - 1, i);
                    if (j == 0) dy_t -= g_f3(4, k, 0, i);
                    else if (j == ny_s - 1) dy_t += g_f3(4, k, ny_s - 1, i);
                    if (j + 1 < ny_s) dy_t += ((j + 1 == ny_s - 1) ? -1.0 : -0.5) * g_f3(4, k, j + 1, i);
                    dy_t *= inv_dy;
                }
                const double g_pi_tot = g_f3(0, k, j, i) + dx_t + dy_t;
                g_f3(0, k, j, i) = g_pi_tot;
                s_tot += g_pi_tot;
            }
            o_ps(j, i) = s_tot;

            double s = 0.0, thv_above = 0.0;
            for (int k = nz - 1; k >= 0; --k) {
                double thv_adj_k = thv_above;
                if (k >= 1) {
                    s += g_f3(0, k, j, i) - w_m0(k, j, i) * s_tot;
                    const double hs = h_hyd(k, j, i) * s;
                    thv_adj_k += hs;
                    thv_above = hs;
                } else {
                    thv_above = 0.0;
                }
                o_f3(0, k, j, i) = g_f3(1, k, j, i) + a_th(k, j, i) * thv_adj_k;
                o_f3(1, k, j, i) = g_f3(2, k, j, i) + a_qv(k, j, i) * thv_adj_k;
            }
        });
}

// Forward H(dx) -> y_out and exact atomic-safe Adjoint H^T(y_in) -> g_out
void apply_H(int n_obs, const View1D<VarObsItem>& d_obs, const VarAux& aux,
             const VarPhys& dx, const View1D<double>& y_out) {
    const int nz = aux.nz;
    auto f3 = dx.f3; auto sfc = dx.sfc; auto a_th = aux.a_th; auto a_qv = aux.a_qv;
    auto rho_dz = aux.rho_dz;
    auto abi_j_pi = aux.abi_j_pi; auto abi_j_th = aux.abi_j_th; auto abi_j_qv = aux.abi_j_qv;
    const bool has_abi_jac = (abi_j_th.extent_int(0) > 0 && abi_j_th.extent_int(1) >= nz);
    Kokkos::parallel_for("var3d.apply_H", n_obs, KOKKOS_LAMBDA(int m) {
        const VarObsItem ob = d_obs(m);
        const auto tp = static_cast<da::ObsType>(ob.type);
        const int jj[2] = {ob.j0, ob.j1}, ii[2] = {ob.i0, ob.i1};
        const double wh[4] = {(1.0 - ob.wy) * (1.0 - ob.wx), (1.0 - ob.wy) * ob.wx,
                              ob.wy * (1.0 - ob.wx), ob.wy * ob.wx};
        double val = 0.0;
        if (ob.type <= 3) {
            for (int c = 0; c < 4; ++c) val += wh[c] * sfc(ob.type, jj[c >> 1], ii[c & 1]);
        } else if (tp == da::ObsType::Psfc) {
            for (int c = 0; c < 4; ++c) {
                const int cj = jj[c >> 1], ci = ii[c & 1];
                const double dthv0 = a_th(0, cj, ci) * f3(1, 0, cj, ci) + a_qv(0, cj, ci) * f3(2, 0, cj, ci);
                val += wh[c] * (ob.c_pi[c] * f3(0, 0, cj, ci) + ob.c_thv[c] * dthv0);
            }
        } else if (tp == da::ObsType::IPW) {
            for (int c = 0; c < 4; ++c) {
                const int cj = jj[c >> 1], ci = ii[c & 1];
                double col_sum = 0.0;
                for (int k = 0; k < nz; ++k) {
                    col_sum += rho_dz(k, cj, ci) * f3(2, k, cj, ci);
                }
                val += wh[c] * col_sum;
            }
        } else if (da::is_col_jac_obs(tp)) {
            if (has_abi_jac && ob.abi_idx >= 0) {
                const int a = ob.abi_idx;
                for (int c = 0; c < 4; ++c) {
                    const int cj = jj[c >> 1], ci = ii[c & 1];
                    double col_sum = 0.0;
                    for (int k = 0; k < nz; ++k) {
                        col_sum += abi_j_pi(a, k) * f3(0, k, cj, ci) +
                                   abi_j_th(a, k) * f3(1, k, cj, ci) +
                                   abi_j_qv(a, k) * f3(2, k, cj, ci);
                    }
                    val += wh[c] * col_sum;
                }
                if (ob.c_tskin != 0.0) {
                    val += ob.c_tskin * sfc(0, ob.j_sfc, ob.i_sfc);
                }
            }
        } else {
            const int kk[2] = {ob.k0, ob.k1};
            const double wz[2] = {1.0 - ob.wz, ob.wz};
            const int comp = (tp == da::ObsType::Theta3D) ? 1 : (tp == da::ObsType::Qv3D) ? 2
                           : (tp == da::ObsType::U3D) ? 3 : 4;
            for (int kz = 0; kz < 2; ++kz) {
                const int ck = kk[kz];
                for (int c = 0; c < 4; ++c) {
                    const int cj = jj[c >> 1], ci = ii[c & 1];
                    const double w8 = wz[kz] * wh[c];
                    if (tp == da::ObsType::T3D) {
                        const int c8 = kz * 4 + c;
                        val += w8 * (ob.t3d_pi[c8] * f3(1, ck, cj, ci) + ob.t3d_th[c8] * f3(0, ck, cj, ci));
                    } else {
                        val += w8 * f3(comp, ck, cj, ci);
                    }
                }
            }
        }
        y_out(m) = val;
    });
}

void apply_H_adj(int n_obs, const View1D<VarObsItem>& d_obs, const VarAux& aux,
                 const View1D<double>& y_in, VarPhys& g_out) {
    Kokkos::deep_copy(g_out.f3, 0.0);
    Kokkos::deep_copy(g_out.sfc, 0.0);
    const int nz = aux.nz;
    auto f3 = g_out.f3; auto sfc = g_out.sfc; auto a_th = aux.a_th; auto a_qv = aux.a_qv;
    auto rho_dz = aux.rho_dz;
    auto abi_j_pi = aux.abi_j_pi; auto abi_j_th = aux.abi_j_th; auto abi_j_qv = aux.abi_j_qv;
    const bool has_abi_jac = (abi_j_th.extent_int(0) > 0 && abi_j_th.extent_int(1) >= nz);
    Kokkos::parallel_for("var3d.apply_H_adj", n_obs, KOKKOS_LAMBDA(int m) {
        const double ym = y_in(m);
        if (ym == 0.0) return;
        const VarObsItem ob = d_obs(m);
        const auto tp = static_cast<da::ObsType>(ob.type);
        const int jj[2] = {ob.j0, ob.j1}, ii[2] = {ob.i0, ob.i1};
        const double wh[4] = {(1.0 - ob.wy) * (1.0 - ob.wx), (1.0 - ob.wy) * ob.wx,
                              ob.wy * (1.0 - ob.wx), ob.wy * ob.wx};
        if (ob.type <= 3) {
            for (int c = 0; c < 4; ++c) Kokkos::atomic_add(&sfc(ob.type, jj[c >> 1], ii[c & 1]), wh[c] * ym);
        } else if (tp == da::ObsType::Psfc) {
            for (int c = 0; c < 4; ++c) {
                const int cj = jj[c >> 1], ci = ii[c & 1];
                const double wy_m = wh[c] * ym;
                Kokkos::atomic_add(&f3(0, 0, cj, ci), wy_m * ob.c_pi[c]);
                const double dthv_a = wy_m * ob.c_thv[c];
                Kokkos::atomic_add(&f3(1, 0, cj, ci), dthv_a * a_th(0, cj, ci));
                Kokkos::atomic_add(&f3(2, 0, cj, ci), dthv_a * a_qv(0, cj, ci));
            }
        } else if (tp == da::ObsType::IPW) {
            for (int c = 0; c < 4; ++c) {
                const int cj = jj[c >> 1], ci = ii[c & 1];
                const double wy_m = wh[c] * ym;
                for (int k = 0; k < nz; ++k) {
                    Kokkos::atomic_add(&f3(2, k, cj, ci), wy_m * rho_dz(k, cj, ci));
                }
            }
        } else if (da::is_col_jac_obs(tp)) {
            if (has_abi_jac && ob.abi_idx >= 0) {
                const int a = ob.abi_idx;
                for (int c = 0; c < 4; ++c) {
                    const int cj = jj[c >> 1], ci = ii[c & 1];
                    const double wy_m = wh[c] * ym;
                    for (int k = 0; k < nz; ++k) {
                        Kokkos::atomic_add(&f3(0, k, cj, ci), wy_m * abi_j_pi(a, k));
                        Kokkos::atomic_add(&f3(1, k, cj, ci), wy_m * abi_j_th(a, k));
                        Kokkos::atomic_add(&f3(2, k, cj, ci), wy_m * abi_j_qv(a, k));
                    }
                }
                if (ob.c_tskin != 0.0) {
                    Kokkos::atomic_add(&sfc(0, ob.j_sfc, ob.i_sfc), ob.c_tskin * ym);
                }
            }
        } else {
            const int kk[2] = {ob.k0, ob.k1};
            const double wz[2] = {1.0 - ob.wz, ob.wz};
            const int comp = (tp == da::ObsType::Theta3D) ? 1 : (tp == da::ObsType::Qv3D) ? 2
                           : (tp == da::ObsType::U3D) ? 3 : 4;
            for (int kz = 0; kz < 2; ++kz) {
                const int ck = kk[kz];
                for (int c = 0; c < 4; ++c) {
                    const int cj = jj[c >> 1], ci = ii[c & 1];
                    const double w8 = wz[kz] * wh[c] * ym;
                    if (tp == da::ObsType::T3D) {
                        const int c8 = kz * 4 + c;
                        Kokkos::atomic_add(&f3(1, ck, cj, ci), w8 * ob.t3d_pi[c8]);
                        Kokkos::atomic_add(&f3(0, ck, cj, ci), w8 * ob.t3d_th[c8]);
                    } else {
                        Kokkos::atomic_add(&f3(comp, ck, cj, ci), w8);
                    }
                }
            }
        }
    });
}

// ============================================================================
// Hybrid 3DEnVar / 4DEnVar Ensemble Covariance Operator U_e & Exact Adjoint U_e^T
//   U_e v_e = sum_{m=0}^{ne-1} x'_m o (L^{1/2} v_{e,m})
//   Reuses ECHO's exact self-adjoint graph-Laplacian smoother for L^{1/2}
//   (mask-aware at coastlines for 0.0 coastal leak!).
// ============================================================================
void build_ens_aux(const Grid& grid, const State& ens_src, const VarAux& aux,
                   const Balanced3DVarConfig& cfg, VarEnsAux& eaux) {
    const int ne = ens_src.n_ens;
    const int nz = aux.nz, ny = aux.ny, nx = aux.nx, ng = aux.ng;
    const int ny_s = aux.ny_s, nx_s = aux.nx_s;
    eaux.ne = ne;
    eaux.nz = nz; eaux.ny = ny; eaux.nx = nx; eaux.ng = ng;
    eaux.ny_s = ny_s; eaux.nx_s = nx_s;
    eaux.n_passes = aux.n_passes;
    eaux.has_4d = false;
    if (ne < 2) return;

    const double denom_p = 4.0 * static_cast<double>(eaux.n_passes);
    const double lh_e = std::max(1000.0, cfg.ens_horiz_loc_m);
    const double lz_e = std::max(100.0, cfg.ens_vert_loc_m);
    const double ls_e = std::max(1000.0, cfg.ens_sfc_loc_m);
    eaux.beta_ens_x = (nx_s > 1) ? ((lh_e * lh_e) / (denom_p * aux.dx_s * aux.dx_s)) : 0.0;
    eaux.beta_ens_y = (ny_s > 1) ? ((lh_e * lh_e) / (denom_p * aux.dy_s * aux.dy_s)) : 0.0;
    eaux.lz2_ens    = (lz_e * lz_e) / denom_p;
    const double besx = (nx > 1) ? ((ls_e * ls_e) / (denom_p * aux.dx * aux.dx)) : 0.0;
    const double besy = (ny > 1) ? ((ls_e * ls_e) / (denom_p * aux.dy * aux.dy)) : 0.0;
    eaux.beta_sfc_x = besx;
    eaux.beta_sfc_y = besy;

    precompute_1d_thomas_uniform(nx_s, eaux.beta_ens_x, eaux.cp_x, eaux.id_x);
    precompute_1d_thomas_uniform(ny_s, eaux.beta_ens_y, eaux.cp_y, eaux.id_y);

    const double gx_e  = (nx_s > 1) ? compute_1d_norm_weights(std::vector<double>(static_cast<size_t>(nx_s - 1), eaux.beta_ens_x), eaux.n_passes) : 1.0;
    const double gy_e  = (ny_s > 1) ? compute_1d_norm_weights(std::vector<double>(static_cast<size_t>(ny_s - 1), eaux.beta_ens_y), eaux.n_passes) : 1.0;

    double gz_e = 1.0;
    if (nz > 1) {
        auto h_zs = grid.host_z_s();
        const int jc = ng + ny / 2, ic = ng + nx / 2;
        std::vector<double> wz(static_cast<size_t>(nz - 1), 0.0);
        for (int k = 0; k < nz - 1; ++k) {
            const double dz_k = std::max(10.0, std::abs(static_cast<double>(h_zs(k + 1, jc, ic) - h_zs(k, jc, ic))));
            wz[static_cast<size_t>(k)] = eaux.lz2_ens / (dz_k * dz_k);
        }
        gz_e = compute_1d_norm_weights(wz, eaux.n_passes);
    }
    eaux.scale_3d  = gx_e * gy_e * gz_e;
    eaux.scale_sfc = 1.0;

    // Mask-aware coastal-isolated & terrain-damped surface localization conductances (exact 0.0 across coastlines!)
    eaux.cx_sfc = View2D<double>("var3d.ens_cx", ny, std::max(1, nx - 1));
    eaux.cy_sfc = View2D<double>("var3d.ens_cy", std::max(1, ny - 1), nx);
    const bool do_topo_e     = (cfg.var_topo_scale_m > 0.0);
    const double inv_dh2     = do_topo_e ? (1.0 / (cfg.var_topo_scale_m * cfg.var_topo_scale_m)) : 0.0;
    const bool coast_block_e = cfg.var_coast_block;
    auto lm = ens_src.sfc.land_mask;
    auto h_topo = grid.h_topo;
    auto cx_s = eaux.cx_sfc; auto cy_s = eaux.cy_sfc;
    Kokkos::parallel_for(
        "var3d.ens_sfc_edges", make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            const bool l0 = (static_cast<double>(lm(gj, gi)) >= 0.5);
            if (i < nx - 1) {
                const bool l1 = (static_cast<double>(lm(gj, gi + 1)) >= 0.5);
                const bool allow = (!coast_block_e) || (l0 == l1);
                const double dh = static_cast<double>(h_topo(gj, gi + 1) - h_topo(gj, gi));
                const double tf = do_topo_e ? Kokkos::exp(-dh * dh * inv_dh2) : 1.0;
                cx_s(j, i) = allow ? (besx * tf) : 0.0;
            }
            if (j < ny - 1) {
                const bool l1 = (static_cast<double>(lm(gj + 1, gi)) >= 0.5);
                const bool allow = (!coast_block_e) || (l0 == l1);
                const double dh = static_cast<double>(h_topo(gj + 1, gi) - h_topo(gj, gi));
                const double tf = do_topo_e ? Kokkos::exp(-dh * dh * inv_dh2) : 1.0;
                cy_s(j, i) = allow ? (besy * tf) : 0.0;
            }
        });
    precompute_2d_thomas_x(ny, nx, eaux.cx_sfc, eaux.cp_sfc_x, eaux.id_sfc_x);
    precompute_2d_thomas_y(ny, nx, eaux.cy_sfc, eaux.cp_sfc_y, eaux.id_sfc_y);
    compute_2d_joint_norm_interleaved_sfc(ny, nx, eaux.n_passes, eaux.beta_sfc_x, eaux.beta_sfc_y,
                                          eaux.cx_sfc, eaux.cp_sfc_x, eaux.id_sfc_x,
                                          eaux.cy_sfc, eaux.cp_sfc_y, eaux.id_sfc_y,
                                          eaux.norm_sfc_2d);

    // Extract normalized ensemble perturbations x'_m = infl * (x_m - mean(x)) / sqrt(ne - 1)
    eaux.xp_3d  = View4D<double>("var3d.xp3d", ne * 5, nz, ny_s, nx_s);
    eaux.xp_sfc = View3D<double>("var3d.xpsfc", ne * 4, ny, nx);
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double norm_p = std::max(0.1, cfg.ens_infl_factor) / std::sqrt(static_cast<double>(ne - 1));

    auto xp3 = eaux.xp_3d; auto xps = eaux.xp_sfc;
    auto pip = ens_src.pi_p; auto thp = ens_src.theta_p; auto qv = ens_src.qv;
    auto u = ens_src.u; auto v = ens_src.v;
    Kokkos::parallel_for(
        "var3d.build_xp3d", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int js, int is) {
            const int gj = ng + syn_to_fine_idx(js, ny, ny_s);
            const int gi = ng + syn_to_fine_idx(is, nx, nx_s);
            double m_pi = 0.0, m_th = 0.0, m_qv = 0.0, m_u = 0.0, m_v = 0.0;
            for (int e = 0; e < ne; ++e) {
                m_pi += static_cast<double>(pip(e, k, gj, gi));
                m_th += static_cast<double>(thp(e, k, gj, gi));
                m_qv += static_cast<double>(qv(e, k, gj, gi));
                m_u  += 0.5 * static_cast<double>(u(e, k, gj, gi) + u(e, k, gj, gi + 1));
                m_v  += 0.5 * static_cast<double>(v(e, k, gj, gi) + v(e, k, gj + 1, gi));
            }
            m_pi *= inv_ne; m_th *= inv_ne; m_qv *= inv_ne; m_u *= inv_ne; m_v *= inv_ne;
            for (int e = 0; e < ne; ++e) {
                const int b = e * 5;
                xp3(b + 0, k, js, is) = (static_cast<double>(pip(e, k, gj, gi)) - m_pi) * norm_p;
                xp3(b + 1, k, js, is) = (static_cast<double>(thp(e, k, gj, gi)) - m_th) * norm_p;
                xp3(b + 2, k, js, is) = (static_cast<double>(qv(e, k, gj, gi))  - m_qv) * norm_p;
                xp3(b + 3, k, js, is) = (0.5 * static_cast<double>(u(e, k, gj, gi) + u(e, k, gj, gi + 1)) - m_u) * norm_p;
                xp3(b + 4, k, js, is) = (0.5 * static_cast<double>(v(e, k, gj, gi) + v(e, k, gj + 1, gi)) - m_v) * norm_p;
            }
        });

    auto t2m = ens_src.sfc.t2m; auto q2m = ens_src.sfc.q2m;
    auto u10 = ens_src.sfc.u10m; auto v10 = ens_src.sfc.v10m;
    Kokkos::parallel_for(
        "var3d.build_xpsfc", make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
            for (int e = 0; e < ne; ++e) {
                m0 += static_cast<double>(t2m(e, gj, gi));
                m1 += static_cast<double>(q2m(e, gj, gi));
                m2 += static_cast<double>(u10(e, gj, gi));
                m3 += static_cast<double>(v10(e, gj, gi));
            }
            m0 *= inv_ne; m1 *= inv_ne; m2 *= inv_ne; m3 *= inv_ne;
            for (int e = 0; e < ne; ++e) {
                const int b = e * 4;
                xps(b + 0, j, i) = (static_cast<double>(t2m(e, gj, gi)) - m0) * norm_p;
                xps(b + 1, j, i) = (static_cast<double>(q2m(e, gj, gi)) - m1) * norm_p;
                xps(b + 2, j, i) = (static_cast<double>(u10(e, gj, gi)) - m2) * norm_p;
                xps(b + 3, j, i) = (static_cast<double>(v10(e, gj, gi)) - m3) * norm_p;
            }
        });
}

template <int Axis>
void smooth_ens_a3_axis_inplace(const View4D<double>& a3, const VarEnsAux& eaux, const Grid& grid) {
    const int ne = eaux.ne, nz = eaux.nz, ny_s = eaux.ny_s, nx_s = eaux.nx_s;
    const int ny = eaux.ny, nx = eaux.nx, ng = eaux.ng, np = eaux.n_passes;
    if constexpr (Axis == 0) {
        if (nx_s <= 1 || eaux.beta_ens_x <= 0.0) return;
        const double b = eaux.beta_ens_x;
        auto cp = eaux.cp_x; auto id = eaux.id_x;
        for (int p = 0; p < np; ++p) {
            Kokkos::parallel_for(
                "var3d.ens_sm_x", make_policy_3d({0, 0, 0}, {ne, nz, ny_s}),
                KOKKOS_LAMBDA(int e, int k, int j) {
                    a3(e, k, j, 0) *= id(0);
                    for (int i = 1; i < nx_s; ++i)
                        a3(e, k, j, i) = (a3(e, k, j, i) + b * a3(e, k, j, i - 1)) * id(i);
                    for (int i = nx_s - 2; i >= 0; --i)
                        a3(e, k, j, i) -= cp(i) * a3(e, k, j, i + 1);
                });
        }
    } else if constexpr (Axis == 1) {
        if (ny_s <= 1 || eaux.beta_ens_y <= 0.0) return;
        const double b = eaux.beta_ens_y;
        auto cp = eaux.cp_y; auto id = eaux.id_y;
        for (int p = 0; p < np; ++p) {
            Kokkos::parallel_for(
                "var3d.ens_sm_y", make_policy_3d({0, 0, 0}, {ne, nz, nx_s}),
                KOKKOS_LAMBDA(int e, int k, int i) {
                    a3(e, k, 0, i) *= id(0);
                    for (int j = 1; j < ny_s; ++j)
                        a3(e, k, j, i) = (a3(e, k, j, i) + b * a3(e, k, j - 1, i)) * id(j);
                    for (int j = ny_s - 2; j >= 0; --j)
                        a3(e, k, j, i) -= cp(j) * a3(e, k, j + 1, i);
                });
        }
    } else {
        if (nz <= 1 || eaux.lz2_ens <= 0.0) return;
        const double lz2 = eaux.lz2_ens;
        auto z_s = grid.z_s;
        if (nz <= MAX_NZ_VAR) {
            for (int p = 0; p < np; ++p) {
                Kokkos::parallel_for(
                    "var3d.ens_sm_z", make_policy_3d({0, 0, 0}, {ne, ny_s, nx_s}),
                    KOKKOS_LAMBDA(int e, int js, int is) {
                        const int gj = ng + syn_to_fine_idx(js, ny, ny_s);
                        const int gi = ng + syn_to_fine_idx(is, nx, nx_s);
                        double cp_z[MAX_NZ_VAR];
                        const double dz0 = Kokkos::max(10.0, Kokkos::abs(static_cast<double>(z_s(1, gj, gi) - z_s(0, gj, gi))));
                        double wr_prev = lz2 / (dz0 * dz0);
                        const double a0 = 1.0 + wr_prev;
                        cp_z[0] = -wr_prev / a0;
                        a3(e, 0, js, is) /= a0;
                        for (int k = 1; k < nz; ++k) {
                            const double wl = wr_prev;
                            double wr = 0.0;
                            if (k < nz - 1) {
                                const double dzk = Kokkos::max(10.0, Kokkos::abs(static_cast<double>(z_s(k + 1, gj, gi) - z_s(k, gj, gi))));
                                wr = lz2 / (dzk * dzk);
                            }
                            const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp_z[k - 1]);
                            cp_z[k] = -wr * inv_d;
                            a3(e, k, js, is) = (a3(e, k, js, is) + wl * a3(e, k - 1, js, is)) * inv_d;
                            wr_prev = wr;
                        }
                        for (int k = nz - 2; k >= 0; --k)
                            a3(e, k, js, is) -= cp_z[k] * a3(e, k + 1, js, is);
                    });
            }
        }
    }
}

void smooth_ens_sfc_masked_inplace(const View3D<double>& asfc, const VarEnsAux& eaux, bool reverse_axes) {
    const int ne = eaux.ne, ny = eaux.ny, nx = eaux.nx, np = eaux.n_passes;
    const bool do_x = (nx > 1 && eaux.beta_sfc_x > 0.0 && np > 0);
    const bool do_y = (ny > 1 && eaux.beta_sfc_y > 0.0 && np > 0);
    if (!do_x && !do_y) return;

    auto cx = eaux.cx_sfc; auto cp_x = eaux.cp_sfc_x; auto id_x = eaux.id_sfc_x;
    auto cy = eaux.cy_sfc; auto cp_y = eaux.cp_sfc_y; auto id_y = eaux.id_sfc_y;
    auto n2d = eaux.norm_sfc_2d;

    auto apply_d2d = [&]() {
        Kokkos::parallel_for(
            "var3d.ens_smsfc_d2d", make_policy_3d({0, 0, 0}, {ne, ny, nx}),
            KOKKOS_LAMBDA(int e, int j, int i) { asfc(e, j, i) *= n2d(j, i); });
    };
    auto apply_x1 = [&]() {
        if (!do_x) return;
        Kokkos::parallel_for("var3d.ens_smsfc_x1", make_policy_2d(ne, ny), KOKKOS_LAMBDA(int e, int j) {
            asfc(e, j, 0) *= id_x(j, 0);
            for (int i = 1; i < nx; ++i)
                asfc(e, j, i) = (asfc(e, j, i) + cx(j, i - 1) * asfc(e, j, i - 1)) * id_x(j, i);
            for (int i = nx - 2; i >= 0; --i)
                asfc(e, j, i) -= cp_x(j, i) * asfc(e, j, i + 1);
        });
    };
    auto apply_y1 = [&]() {
        if (!do_y) return;
        Kokkos::parallel_for("var3d.ens_smsfc_y1", make_policy_2d(ne, nx), KOKKOS_LAMBDA(int e, int i) {
            asfc(e, 0, i) *= id_y(0, i);
            for (int j = 1; j < ny; ++j)
                asfc(e, j, i) = (asfc(e, j, i) + cy(j - 1, i) * asfc(e, j - 1, i)) * id_y(j, i);
            for (int j = ny - 2; j >= 0; --j)
                asfc(e, j, i) -= cp_y(j, i) * asfc(e, j + 1, i);
        });
    };

    if (reverse_axes) {
        apply_d2d();
        for (int p = 0; p < np; ++p) {
            apply_y1();
            apply_x1();
        }
    } else {
        for (int p = 0; p < np; ++p) {
            apply_x1();
            apply_y1();
        }
        apply_d2d();
    }
}

void scale_ens_ctrl_inplace(VarEnsCtrl& ve, const VarEnsAux& eaux) {
    const double s3 = eaux.scale_3d, ss = eaux.scale_sfc;
    auto a3 = ve.a3; auto asfc = ve.asfc;
    Kokkos::parallel_for("var3d.ens_sc3",
        make_policy_4d({0, 0, 0, 0}, {eaux.ne, eaux.nz, eaux.ny_s, eaux.nx_s}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) { a3(e, k, j, i) *= s3; });
    Kokkos::parallel_for("var3d.ens_scs",
        make_policy_3d({0, 0, 0}, {eaux.ne, eaux.ny, eaux.nx}),
        KOKKOS_LAMBDA(int e, int j, int i) { asfc(e, j, i) *= ss; });
}

// Forward L^{1/2} (scale -> X -> Y -> Z) and exact Adjoint L^{1/2 T} (Z -> Y -> X -> scale)
void apply_L_half_inplace(const VarEnsAux& eaux, const Grid& grid, VarEnsCtrl& ve) {
    scale_ens_ctrl_inplace(ve, eaux);
    smooth_ens_a3_axis_inplace<0>(ve.a3, eaux, grid);
    smooth_ens_a3_axis_inplace<1>(ve.a3, eaux, grid);
    smooth_ens_a3_axis_inplace<2>(ve.a3, eaux, grid);
    smooth_ens_sfc_masked_inplace(ve.asfc, eaux, false);
}

void apply_L_half_adj_inplace(const VarEnsAux& eaux, const Grid& grid, VarEnsCtrl& ve) {
    smooth_ens_a3_axis_inplace<2>(ve.a3, eaux, grid);
    smooth_ens_a3_axis_inplace<1>(ve.a3, eaux, grid);
    smooth_ens_a3_axis_inplace<0>(ve.a3, eaux, grid);
    smooth_ens_sfc_masked_inplace(ve.asfc, eaux, true);
    scale_ens_ctrl_inplace(ve, eaux);
}

// Forward U_e: smoothed alpha -> physical increment dx (accumulate or overwrite, scaled by factor)
void apply_U_ens_from_alpha(const VarEnsAux& eaux, const VarEnsCtrl& alpha,
                            VarPhys& dx, double scale_fac, bool accumulate) {
    const int ne = eaux.ne, nz = eaux.nz, ny_s = eaux.ny_s, nx_s = eaux.nx_s, ny = eaux.ny, nx = eaux.nx;
    auto xp3 = eaux.xp_3d; auto xps = eaux.xp_sfc;
    auto a3 = alpha.a3; auto asfc = alpha.asfc;
    auto df3 = dx.f3; auto dsfc = dx.sfc;
    Kokkos::parallel_for(
        "var3d.U_ens_3d", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
            for (int e = 0; e < ne; ++e) {
                const double ae = a3(e, k, j, i);
                const int b = e * 5;
                s0 += xp3(b + 0, k, j, i) * ae;
                s1 += xp3(b + 1, k, j, i) * ae;
                s2 += xp3(b + 2, k, j, i) * ae;
                s3 += xp3(b + 3, k, j, i) * ae;
                s4 += xp3(b + 4, k, j, i) * ae;
            }
            if (accumulate) {
                df3(0, k, j, i) += scale_fac * s0;
                df3(1, k, j, i) += scale_fac * s1;
                df3(2, k, j, i) += scale_fac * s2;
                df3(3, k, j, i) += scale_fac * s3;
                df3(4, k, j, i) += scale_fac * s4;
            } else {
                df3(0, k, j, i) = scale_fac * s0;
                df3(1, k, j, i) = scale_fac * s1;
                df3(2, k, j, i) = scale_fac * s2;
                df3(3, k, j, i) = scale_fac * s3;
                df3(4, k, j, i) = scale_fac * s4;
            }
        });
    Kokkos::parallel_for(
        "var3d.U_ens_sfc", make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int e = 0; e < ne; ++e) {
                const double ae = asfc(e, j, i);
                const int b = e * 4;
                s0 += xps(b + 0, j, i) * ae;
                s1 += xps(b + 1, j, i) * ae;
                s2 += xps(b + 2, j, i) * ae;
                s3 += xps(b + 3, j, i) * ae;
            }
            if (accumulate) {
                dsfc(0, j, i) += scale_fac * s0;
                dsfc(1, j, i) += scale_fac * s1;
                dsfc(2, j, i) += scale_fac * s2;
                dsfc(3, j, i) += scale_fac * s3;
            } else {
                dsfc(0, j, i) = scale_fac * s0;
                dsfc(1, j, i) = scale_fac * s1;
                dsfc(2, j, i) = scale_fac * s2;
                dsfc(3, j, i) = scale_fac * s3;
            }
        });
}

// Exact Adjoint U_e^T: physical gradient g (read-only!) -> unsmoothed alpha_adj, then L^{1/2 T}
void apply_U_ens_adj(const VarEnsAux& eaux, const Grid& grid, const VarPhys& g, VarEnsCtrl& ve_out) {
    const int ne = eaux.ne, nz = eaux.nz, ny_s = eaux.ny_s, nx_s = eaux.nx_s, ny = eaux.ny, nx = eaux.nx;
    auto xp3 = eaux.xp_3d; auto xps = eaux.xp_sfc;
    auto gf3 = g.f3; auto gsfc = g.sfc;
    auto a3 = ve_out.a3; auto asfc = ve_out.asfc;
    Kokkos::parallel_for(
        "var3d.U_ens_adj_3d", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const double g0 = gf3(0, k, j, i), g1 = gf3(1, k, j, i), g2 = gf3(2, k, j, i);
            const double g3 = gf3(3, k, j, i), g4 = gf3(4, k, j, i);
            for (int e = 0; e < ne; ++e) {
                const int b = e * 5;
                a3(e, k, j, i) = xp3(b + 0, k, j, i) * g0 + xp3(b + 1, k, j, i) * g1 +
                                 xp3(b + 2, k, j, i) * g2 + xp3(b + 3, k, j, i) * g3 +
                                 xp3(b + 4, k, j, i) * g4;
            }
        });
    Kokkos::parallel_for(
        "var3d.U_ens_adj_sfc", make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const double g0 = gsfc(0, j, i), g1 = gsfc(1, j, i), g2 = gsfc(2, j, i), g3 = gsfc(3, j, i);
            for (int e = 0; e < ne; ++e) {
                const int b = e * 4;
                asfc(e, j, i) = xps(b + 0, j, i) * g0 + xps(b + 1, j, i) * g1 +
                                xps(b + 2, j, i) * g2 + xps(b + 3, j, i) * g3;
            }
        });
    apply_L_half_adj_inplace(eaux, grid, ve_out);
}

// 4DEnVar observation-space forward (H_4D U_e)(alpha) and exact adjoint (H_4D U_e)^T(y_in)
// Maps smoothed localization fields alpha = L^{1/2} v_e against recorded time-slot perturbations yb_4d_pert(m, e).
// Uses per-obs normalized vertical Jacobian weights col_loc_w(m, k) for column/radiance obs
// instead of uniform 1/nz averaging (preserving vertical localization & obs-space variance).
void apply_H4D_from_alpha(int n_obs, const View1D<VarObsItem>& d_obs, const VarEnsAux& eaux,
                          const VarEnsCtrl& alpha, const View1D<double>& y_out) {
    const int ne = eaux.ne, nz = eaux.nz;
    const double inv_nz = 1.0 / static_cast<double>(std::max(1, nz));
    auto a3 = alpha.a3; auto asfc = alpha.asfc; auto ybp = eaux.yb_4d_pert;
    auto clw = eaux.col_loc_w;
    const bool has_clw = (clw.extent_int(0) >= n_obs && clw.extent_int(1) >= nz);
    Kokkos::parallel_for("var3d.H4D_fwd", n_obs, KOKKOS_LAMBDA(int m) {
        const VarObsItem ob = d_obs(m);
        const auto tp = static_cast<da::ObsType>(ob.type);
        const int jj[2] = {ob.j0, ob.j1}, ii[2] = {ob.i0, ob.i1};
        const double wh[4] = {(1.0 - ob.wy) * (1.0 - ob.wx), (1.0 - ob.wy) * ob.wx,
                              ob.wy * (1.0 - ob.wx), ob.wy * ob.wx};
        double val = 0.0;
        if (ob.type <= 3) {
            for (int e = 0; e < ne; ++e) {
                double ae = 0.0;
                for (int c = 0; c < 4; ++c) ae += wh[c] * asfc(e, jj[c >> 1], ii[c & 1]);
                val += ybp(m, e) * ae;
            }
        } else if (tp == da::ObsType::Psfc) {
            for (int e = 0; e < ne; ++e) {
                double ae = 0.0;
                for (int c = 0; c < 4; ++c) ae += wh[c] * a3(e, 0, jj[c >> 1], ii[c & 1]);
                val += ybp(m, e) * ae;
            }
        } else if (tp == da::ObsType::IPW || da::is_col_jac_obs(tp)) {
            for (int e = 0; e < ne; ++e) {
                double ae = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const int cj = jj[c >> 1], ci = ii[c & 1];
                    double col = 0.0;
                    if (has_clw) {
                        for (int k = 0; k < nz; ++k) col += clw(m, k) * a3(e, k, cj, ci);
                    } else {
                        for (int k = 0; k < nz; ++k) col += inv_nz * a3(e, k, cj, ci);
                    }
                    ae += wh[c] * col;
                }
                val += ybp(m, e) * ae;
            }
        } else {
            const int kk[2] = {ob.k0, ob.k1};
            const double wz[2] = {1.0 - ob.wz, ob.wz};
            for (int e = 0; e < ne; ++e) {
                double ae = 0.0;
                for (int kz = 0; kz < 2; ++kz) {
                    for (int c = 0; c < 4; ++c) {
                        ae += wz[kz] * wh[c] * a3(e, kk[kz], jj[c >> 1], ii[c & 1]);
                    }
                }
                val += ybp(m, e) * ae;
            }
        }
        y_out(m) = val;
    });
}

void apply_H4D_U_ens_adj(int n_obs, const View1D<VarObsItem>& d_obs, const VarEnsAux& eaux,
                         const Grid& grid, const View1D<double>& y_in, VarEnsCtrl& ve_out) {
    Kokkos::deep_copy(ve_out.a3, 0.0);
    Kokkos::deep_copy(ve_out.asfc, 0.0);
    const int ne = eaux.ne, nz = eaux.nz;
    const double inv_nz = 1.0 / static_cast<double>(std::max(1, nz));
    auto a3 = ve_out.a3; auto asfc = ve_out.asfc; auto ybp = eaux.yb_4d_pert;
    auto clw = eaux.col_loc_w;
    const bool has_clw = (clw.extent_int(0) >= n_obs && clw.extent_int(1) >= nz);
    Kokkos::parallel_for("var3d.H4D_adj", n_obs, KOKKOS_LAMBDA(int m) {
        const double ym = y_in(m);
        if (ym == 0.0) return;
        const VarObsItem ob = d_obs(m);
        const auto tp = static_cast<da::ObsType>(ob.type);
        const int jj[2] = {ob.j0, ob.j1}, ii[2] = {ob.i0, ob.i1};
        const double wh[4] = {(1.0 - ob.wy) * (1.0 - ob.wx), (1.0 - ob.wy) * ob.wx,
                              ob.wy * (1.0 - ob.wx), ob.wy * ob.wx};
        if (ob.type <= 3) {
            for (int e = 0; e < ne; ++e) {
                const double w_e = ybp(m, e) * ym;
                for (int c = 0; c < 4; ++c) Kokkos::atomic_add(&asfc(e, jj[c >> 1], ii[c & 1]), wh[c] * w_e);
            }
        } else if (tp == da::ObsType::Psfc) {
            for (int e = 0; e < ne; ++e) {
                const double w_e = ybp(m, e) * ym;
                for (int c = 0; c < 4; ++c) Kokkos::atomic_add(&a3(e, 0, jj[c >> 1], ii[c & 1]), wh[c] * w_e);
            }
        } else if (tp == da::ObsType::IPW || da::is_col_jac_obs(tp)) {
            for (int e = 0; e < ne; ++e) {
                const double w_e = ybp(m, e) * ym;
                for (int c = 0; c < 4; ++c) {
                    const int cj = jj[c >> 1], ci = ii[c & 1];
                    const double wc = wh[c] * w_e;
                    if (has_clw) {
                        for (int k = 0; k < nz; ++k) Kokkos::atomic_add(&a3(e, k, cj, ci), wc * clw(m, k));
                    } else {
                        for (int k = 0; k < nz; ++k) Kokkos::atomic_add(&a3(e, k, cj, ci), wc * inv_nz);
                    }
                }
            }
        } else {
            const int kk[2] = {ob.k0, ob.k1};
            const double wz[2] = {1.0 - ob.wz, ob.wz};
            for (int e = 0; e < ne; ++e) {
                const double w_e = ybp(m, e) * ym;
                for (int kz = 0; kz < 2; ++kz) {
                    for (int c = 0; c < 4; ++c) {
                        Kokkos::atomic_add(&a3(e, kk[kz], jj[c >> 1], ii[c & 1]), wz[kz] * wh[c] * w_e);
                    }
                }
            }
        }
    });
    apply_L_half_adj_inplace(eaux, grid, ve_out);
}

double dot_ens_ctrl(const VarEnsCtrl& a, const VarEnsCtrl& b) {
    double s1 = 0.0, s2 = 0.0;
    auto aa3 = a.a3, ba3 = b.a3;
    Kokkos::parallel_reduce("var3d.ens_da3",
        make_policy_4d({0, 0, 0, 0}, {aa3.extent_int(0), aa3.extent_int(1), aa3.extent_int(2), aa3.extent_int(3)}),
        KOKKOS_LAMBDA(int e, int k, int j, int i, double& l) { l += aa3(e, k, j, i) * ba3(e, k, j, i); }, s1);
    auto aas = a.asfc, bas = b.asfc;
    Kokkos::parallel_reduce("var3d.ens_das",
        make_policy_3d({0, 0, 0}, {aas.extent_int(0), aas.extent_int(1), aas.extent_int(2)}),
        KOKKOS_LAMBDA(int e, int j, int i, double& l) { l += aas(e, j, i) * bas(e, j, i); }, s2);
    return s1 + s2;
}


// Apply P * B_beta * P^T * y_r and accumulate directly into y_acc (strictly SPD, 0 B SMEM!)
void add_varbc_term(int n_obs, const View1D<VarObsItem>& d_obs, const VarBCOp& vbc,
                    const View1D<double>& y_r, const View1D<double>& y_acc,
                    VarBCVec40* v_beta_out, VarBCVec40* dbeta_out) {
    if (!vbc.active) return;
    auto d_pt_y = vbc.d_pt_y;
    auto d_db   = vbc.d_db;
    Kokkos::parallel_for("var3d.varbc_zero", VarBCOp::kSize, KOKKOS_LAMBDA(int i) { d_pt_y(i) = 0.0; });
    Kokkos::parallel_for("var3d.varbc_adj", n_obs, KOKKOS_LAMBDA(int m) {
        const VarObsItem ob = d_obs(m);
        int base = -1;
        if (ob.abi_ch >= 0 && ob.abi_ch < 4) {
            base = ob.abi_ch * 4;
        } else if (ob.mw_ch >= 0 && ob.mw_ch < 6) {
            base = 16 + ob.mw_ch * 4;
        }
        if (base < 0) return;
        const double ym = y_r(m);
        for (int p = 0; p < 4; ++p) {
            Kokkos::atomic_add(&d_pt_y(base + p), ob.abi_pred[p] * ym);
        }
    });

    auto h_pt_y = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_pt_y);
    auto h_db   = Kokkos::create_mirror_view(d_db);
    VarBCVec40 vb{}, db{};
    for (int i = 0; i < VarBCOp::kSize; ++i) {
        vb.v[i] = vbc.bg_std[i] * h_pt_y(i);
        db.v[i] = vbc.bg_std[i] * vb.v[i];
        h_db(i) = db.v[i];
    }
    Kokkos::deep_copy(d_db, h_db);
    if (v_beta_out != nullptr) *v_beta_out = vb;
    if (dbeta_out != nullptr)  *dbeta_out  = db;

    Kokkos::parallel_for("var3d.varbc_fwd", n_obs, KOKKOS_LAMBDA(int m) {
        const VarObsItem ob = d_obs(m);
        int base = -1;
        if (ob.abi_ch >= 0 && ob.abi_ch < 4) {
            base = ob.abi_ch * 4;
        } else if (ob.mw_ch >= 0 && ob.mw_ch < 6) {
            base = 16 + ob.mw_ch * 4;
        }
        if (base < 0) return;
        double delta_b = 0.0;
        for (int p = 0; p < 4; ++p) delta_b += ob.abi_pred[p] * d_db(base + p);
        y_acc(m) += delta_b;
    });
}

double dot_ctrl_weighted(const VarCtrl& a, const VarCtrl& b, double w_syn, double w_sfc) {
    double s1 = 0.0, s2 = 0.0, s3 = 0.0;
    auto aps = a.ps, bps = b.ps;
    Kokkos::parallel_reduce("var3d.dps", make_policy_2d(aps.extent_int(0), aps.extent_int(1)),
        KOKKOS_LAMBDA(int j, int i, double& l) { l += aps(j, i) * bps(j, i); }, s1);
    auto af3 = a.f3, bf3 = b.f3;
    Kokkos::parallel_reduce("var3d.df3",
        make_policy_4d({0, 0, 0, 0}, {4, af3.extent_int(1), af3.extent_int(2), af3.extent_int(3)}),
        KOKKOS_LAMBDA(int c, int k, int j, int i, double& l) { l += af3(c, k, j, i) * bf3(c, k, j, i); }, s2);
    auto as = a.sfc, bs = b.sfc;
    Kokkos::parallel_reduce("var3d.dsfc", make_policy_3d({0, 0, 0}, {4, as.extent_int(1), as.extent_int(2)}),
        KOKKOS_LAMBDA(int c, int j, int i, double& l) { l += as(c, j, i) * bs(c, j, i); }, s3);
    return w_syn * (s1 + s2) + w_sfc * s3;
}

double dot_ctrl(const VarCtrl& a, const VarCtrl& b) {
    return dot_ctrl_weighted(a, b, 1.0, 1.0);
}

double dot_phys(const VarPhys& a, const VarPhys& b) {
    double s1 = 0.0, s2 = 0.0;
    auto af3 = a.f3, bf3 = b.f3;
    Kokkos::parallel_reduce("var3d.pdf3",
        make_policy_4d({0, 0, 0, 0}, {5, af3.extent_int(1), af3.extent_int(2), af3.extent_int(3)}),
        KOKKOS_LAMBDA(int c, int k, int j, int i, double& l) { l += af3(c, k, j, i) * bf3(c, k, j, i); }, s1);
    auto as = a.sfc, bs = b.sfc;
    Kokkos::parallel_reduce("var3d.pdsfc", make_policy_3d({0, 0, 0}, {4, as.extent_int(1), as.extent_int(2)}),
        KOKKOS_LAMBDA(int c, int j, int i, double& l) { l += as(c, j, i) * bs(c, j, i); }, s2);
    return s1 + s2;
}

// QC-filter observations & compute background H(x_b) + tangent linear coefficients (with explicit bounds check & bilinear z_s)

}  // namespace echo::io::det3dvar
