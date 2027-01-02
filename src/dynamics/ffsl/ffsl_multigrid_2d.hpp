#pragma once

#include "core/types.hpp"
#include "dynamics/ffsl/ffsl_types.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace echo::ffsl {

// Warp-coalesced 2D view matching FfslLayout (stride-1 in j on GPU, stride-1 in i on CPU)
template <typename T = Real>
using FfslView2D = Kokkos::View<T**, FfslLayout, MemSpace>;

template <typename T = Real>
using FfslView3DUnmanaged = Kokkos::View<T***, FfslLayout, MemSpace, Kokkos::MemoryUnmanaged>;

// Device-resident batched FP32 2D geometric multigrid V-cycle solver for
// global Yukawa modes: (kappa_m^2 - div_h(m^2 grad_h)) u_m = r_m.
// Uses FfslLayout (ny, nx, n_fast) for coalesced GPU loads and symmetric RBGS smoothing.
ECHO_INLINE int mg2d_idx_c(int k, int n, bool per) {
    if (per) {
        int r = k % n;
        return (r < 0) ? (r + n) : r;
    }
    return (k < 0) ? 0 : ((k >= n) ? (n - 1) : k);
}

ECHO_INLINE int mg2d_wrap_per(int k, int n) {
    int r = k % n;
    return (r < 0) ? (r + n) : r;
}

struct Multigrid2DLevel {
    int   nx = 0;
    int   ny = 0;
    float dx = 2000.0f;
    float dy = 2000.0f;

    // Device-resident face map-scale-squared weights m^2 at x-faces (ny x nx) and y-faces (ny x nx)
    // (For Neumann BCs, boundary face i=nx-1 or j=ny-1 is strictly 0.0f)
    FfslView2D<float> m2_xf;
    FfslView2D<float> m2_yf;

    // Pre-allocated device-resident batched workspaces (ny, nx, n_fast) for coarse levels (lev >= 1, BF16)
    mutable FfslView3D<BFloat16> rhs_lvl;
    mutable FfslView3D<BFloat16> u_lvl;
    mutable FfslView3D<BFloat16> u_out_lvl;  // Non-aliasing output for SRAM-fused prolong+post (lev >= 1 only when >8192)
};

struct Multigrid2DSolver {
    int  n_fast     = 0;
    int  n_smooth   = 2;  // Pre/post RBGS sweeps (strictly SPD R->B pre, B->R post)
    bool periodic_x = true;
    bool periodic_y = true;
    std::vector<Multigrid2DLevel> levels;

    void build(int n_fast_in, int nx, int ny, double dx, double dy,
               bool per_x, bool per_y,
               const std::vector<double>& msf_2d) {
        n_fast     = std::max(1, n_fast_in);
        periodic_x = per_x;
        periodic_y = per_y;
        levels.clear();

        struct HostLvl {
            int nx, ny;
            double dx, dy;
            std::vector<double> m2_xf, m2_yf;
        };
        std::vector<HostLvl> h_levels;

        HostLvl l0;
        l0.nx = nx;
        l0.ny = ny;
        l0.dx = dx;
        l0.dy = dy;
        const size_t n0 = static_cast<size_t>(ny) * static_cast<size_t>(nx);
        l0.m2_xf.assign(n0, 0.0);
        l0.m2_yf.assign(n0, 0.0);

        for (int j = 0; j < ny; ++j) {
            const int jp = (j + 1) % ny;
            for (int i = 0; i < nx; ++i) {
                const int ip = (i + 1) % nx;
                const size_t idx = static_cast<size_t>(j) * nx + i;
                const double m_c = msf_2d.empty() ? 1.0 : msf_2d[idx];
                if (periodic_x || i < nx - 1) {
                    const double m_e = msf_2d.empty() ? 1.0 : msf_2d[static_cast<size_t>(j) * nx + ip];
                    l0.m2_xf[idx] = 0.5 * (m_c * m_c + m_e * m_e);
                }
                if (periodic_y || j < ny - 1) {
                    const double m_n = msf_2d.empty() ? 1.0 : msf_2d[static_cast<size_t>(jp) * nx + i];
                    l0.m2_yf[idx] = 0.5 * (m_c * m_c + m_n * m_n);
                }
            }
        }
        h_levels.push_back(std::move(l0));

        // Build geometric coarsening hierarchy while both dimensions are even and >= 8
        while (true) {
            const auto& f = h_levels.back();
            if (f.nx < 8 || f.ny < 8 || (f.nx % 2 != 0) || (f.ny % 2 != 0)) break;
            HostLvl c;
            c.nx = f.nx / 2;
            c.ny = f.ny / 2;
            c.dx = 2.0 * f.dx;
            c.dy = 2.0 * f.dy;
            const size_t nc = static_cast<size_t>(c.ny) * static_cast<size_t>(c.nx);
            c.m2_xf.assign(nc, 0.0);
            c.m2_yf.assign(nc, 0.0);

            for (int jc = 0; jc < c.ny; ++jc) {
                for (int ic = 0; ic < c.nx; ++ic) {
                    const size_t cidx = static_cast<size_t>(jc) * c.nx + ic;
                    if (periodic_x || ic < c.nx - 1) {
                        const int jf0 = 2 * jc;
                        const int jf1 = 2 * jc + 1;
                        const int ife = 2 * ic + 1;
                        c.m2_xf[cidx] = 0.5 * (f.m2_xf[static_cast<size_t>(jf0) * f.nx + ife] +
                                               f.m2_xf[static_cast<size_t>(jf1) * f.nx + ife]);
                    }
                    if (periodic_y || jc < c.ny - 1) {
                        const int jfn = 2 * jc + 1;
                        const int if0 = 2 * ic;
                        const int if1 = 2 * ic + 1;
                        c.m2_yf[cidx] = 0.5 * (f.m2_yf[static_cast<size_t>(jfn) * f.nx + if0] +
                                               f.m2_yf[static_cast<size_t>(jfn) * f.nx + if1]);
                    }
                }
            }
            h_levels.push_back(std::move(c));
        }

        // Upload all multigrid levels to pre-allocated device Views (once at init!)
        levels.resize(h_levels.size());
        for (size_t lev = 0; lev < h_levels.size(); ++lev) {
            const auto& hl = h_levels[lev];
            auto& dl = levels[lev];
            dl.nx = hl.nx;
            dl.ny = hl.ny;
            dl.dx = static_cast<float>(hl.dx);
            dl.dy = static_cast<float>(hl.dy);
            dl.m2_xf = FfslView2D<float>("ffsl3d.mg_m2_xf", hl.ny, hl.nx);
            dl.m2_yf = FfslView2D<float>("ffsl3d.mg_m2_yf", hl.ny, hl.nx);

            auto hm_x = Kokkos::create_mirror_view(dl.m2_xf);
            auto hm_y = Kokkos::create_mirror_view(dl.m2_yf);
            for (int j = 0; j < hl.ny; ++j) {
                for (int i = 0; i < hl.nx; ++i) {
                    const size_t idx = static_cast<size_t>(j) * hl.nx + i;
                    hm_x(j, i) = static_cast<float>(hl.m2_xf[idx]);
                    hm_y(j, i) = static_cast<float>(hl.m2_yf[idx]);
                }
            }
            Kokkos::deep_copy(dl.m2_xf, hm_x);
            Kokkos::deep_copy(dl.m2_yf, hm_y);

            if (lev > 0) {
                dl.rhs_lvl = FfslView3D<BFloat16>("ffsl3d.mg_rhs", hl.ny, hl.nx, n_fast);
                dl.u_lvl   = FfslView3D<BFloat16>("ffsl3d.mg_u", hl.ny, hl.nx, n_fast);
                if (hl.ny * hl.nx > 8192 && lev + 1 < h_levels.size()) {
                    dl.u_out_lvl = FfslView3D<BFloat16>("ffsl3d.mg_u_out", hl.ny, hl.nx, n_fast);
                }
            }
        }
    }

    // Batched device Red-Black Gauss-Seidel sweep across all n_fast modes (FP32, FfslLayout coalesced)
    // (reverse_order = false => R->B; reverse_order = true => B->R for strict SPD symmetry!)
    // When zero_init_first = true (and !reverse_order), Sweep 0 Red initializes u directly from rhs/diag
    // without touching u neighbors (eliminates Kokkos::deep_copy(u, 0.0f) completely!).
    template <typename ValT>
    void smooth_rbgs_batched(int lev, const View1D<float>& d_kappa2,
                             const FfslView3DUnmanaged<ValT>& rhs, const FfslView3DUnmanaged<ValT>& u,
                             int n_sweeps, bool reverse_order,
                             bool zero_init_first = false) const {
        const auto& L = levels[static_cast<size_t>(lev)];
        const int nf = n_fast;
        const int nx = L.nx;
        const int ny = L.ny;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        const float inv_dx2 = 1.0f / (L.dx * L.dx);
        const float inv_dy2 = 1.0f / (L.dy * L.dy);
        auto m2_xf = L.m2_xf;
        auto m2_yf = L.m2_yf;

        const bool odd_per_x = per_x && ((nx & 1) != 0);
        const bool odd_per_y = per_y && ((ny & 1) != 0);

        if (!odd_per_x && !odd_per_y) {
            const int ny_half = (ny + 1) / 2;
            const int colors[2] = {reverse_order ? 1 : 0, reverse_order ? 0 : 1};
            for (int sw = 0; sw < n_sweeps; ++sw) {
                for (int c_idx = 0; c_idx < 2; ++c_idx) {
                    const int color = colors[c_idx];
                    if (zero_init_first && sw == 0 && c_idx == 0 && !reverse_order) {
                        Kokkos::parallel_for(
                            "ffsl3d.mg2d_rbgs_z0",
                            make_ffsl_policy_3d(ny_half, nx, nf),
                            KOKKOS_LAMBDA(int jh, int i, int m) {
                                const int j = 2 * jh + ((i + color) & 1);
                                if (j >= ny) return;
                                const int im = (i == 0) ? (nx - 1) : (i - 1);
                                const int jm = (j == 0) ? (ny - 1) : (j - 1);

                                const float we = (per_x || i < nx - 1) ? (m2_xf(j, i)  * inv_dx2) : 0.0f;
                                const float ww = (per_x || i > 0)      ? (m2_xf(j, im) * inv_dx2) : 0.0f;
                                const float wn = (per_y || j < ny - 1) ? (m2_yf(j, i)  * inv_dy2) : 0.0f;
                                const float ws = (per_y || j > 0)      ? (m2_yf(jm, i) * inv_dy2) : 0.0f;

                                u(j, i, m) = static_cast<ValT>(static_cast<float>(rhs(j, i, m)) / (d_kappa2(m) + we + ww + wn + ws));
                            });
                    } else {
                        Kokkos::parallel_for(
                            "ffsl3d.mg2d_rbgs",
                            make_ffsl_policy_3d(ny_half, nx, nf),
                            KOKKOS_LAMBDA(int jh, int i, int m) {
                                const int j = 2 * jh + ((i + color) & 1);
                                if (j >= ny) return;
                                const int im = (i == 0) ? (nx - 1) : (i - 1);
                                const int ip = (i == nx - 1) ? 0 : (i + 1);
                                const int jm = (j == 0) ? (ny - 1) : (j - 1);
                                const int jp = (j == ny - 1) ? 0 : (j + 1);

                                const float we = (per_x || i < nx - 1) ? (m2_xf(j, i)  * inv_dx2) : 0.0f;
                                const float ww = (per_x || i > 0)      ? (m2_xf(j, im) * inv_dx2) : 0.0f;
                                const float wn = (per_y || j < ny - 1) ? (m2_yf(j, i)  * inv_dy2) : 0.0f;
                                const float ws = (per_y || j > 0)      ? (m2_yf(jm, i) * inv_dy2) : 0.0f;

                                float sum = static_cast<float>(rhs(j, i, m));
                                if (we > 0.0f) sum += we * static_cast<float>(u(j, ip, m));
                                if (ww > 0.0f) sum += ww * static_cast<float>(u(j, im, m));
                                if (wn > 0.0f) sum += wn * static_cast<float>(u(jp, i, m));
                                if (ws > 0.0f) sum += ws * static_cast<float>(u(jm, i, m));

                                u(j, i, m) = static_cast<ValT>(sum / (d_kappa2(m) + we + ww + wn + ws));
                            });
                    }
                }
            }
        } else {
            if (zero_init_first) {
                Kokkos::deep_copy(ExecSpace(), u, ValT(0.0f));
            }
            // General conflict-free 3x3 coloring for odd periodic dimensions
            for (int sw = 0; sw < n_sweeps; ++sw) {
                for (int c_idx = 0; c_idx < 9; ++c_idx) {
                    const int color = reverse_order ? (8 - c_idx) : c_idx;
                    Kokkos::parallel_for(
                        "ffsl3d.mg2d_rbgs_odd",
                        make_ffsl_policy_3d(ny, nx, nf),
                        KOKKOS_LAMBDA(int j, int i, int m) {
                            const int cx = (odd_per_x && i == nx - 1) ? 2 : (i & 1);
                            const int cy = (odd_per_y && j == ny - 1) ? 2 : (j & 1);
                            if (cy * 3 + cx != color) return;
                            const int im = (i == 0) ? (nx - 1) : (i - 1);
                            const int ip = (i == nx - 1) ? 0 : (i + 1);
                            const int jm = (j == 0) ? (ny - 1) : (j - 1);
                            const int jp = (j == ny - 1) ? 0 : (j + 1);

                            const float we = (per_x || i < nx - 1) ? (m2_xf(j, i)  * inv_dx2) : 0.0f;
                            const float ww = (per_x || i > 0)      ? (m2_xf(j, im) * inv_dx2) : 0.0f;
                            const float wn = (per_y || j < ny - 1) ? (m2_yf(j, i)  * inv_dy2) : 0.0f;
                            const float ws = (per_y || j > 0)      ? (m2_yf(jm, i) * inv_dy2) : 0.0f;

                            float sum = static_cast<float>(rhs(j, i, m));
                            if (we > 0.0f) sum += we * static_cast<float>(u(j, ip, m));
                            if (ww > 0.0f) sum += ww * static_cast<float>(u(j, im, m));
                            if (wn > 0.0f) sum += wn * static_cast<float>(u(jp, i, m));
                            if (ws > 0.0f) sum += ws * static_cast<float>(u(jm, i, m));

                            u(j, i, m) = static_cast<ValT>(sum / (d_kappa2(m) + we + ww + wn + ws));
                        });
                }
            }
        }
    }

    // Fused residual (r_f = rhs_f - A_f u_f) + exact-transpose full-weighting restriction
    // r_c = (1/4) * P^T * r_f (100% gather-only, zero atomics, zero res_lvl VRAM!).
    // Because coarsening only runs when fnx and fny are even, R->B pre-smoothing leaves
    // EVERY Black cell ((jf + if_) & 1 == 1) with EXACT ZERO residual -> exact 2x skip!
    template <typename FineT, typename CoarseT>
    void restrict_residual_batched(int lev_fine, const View1D<float>& d_kappa2,
                                   const FfslView3DUnmanaged<FineT>& rhs_f, const FfslView3DUnmanaged<FineT>& u_f,
                                   const FfslView3DUnmanaged<CoarseT>& rhs_c) const {
        const auto& F = levels[static_cast<size_t>(lev_fine)];
        const auto& C = levels[static_cast<size_t>(lev_fine + 1)];
        const int nf = n_fast;
        const int fnx = F.nx;
        const int fny = F.ny;
        const int cnx = C.nx;
        const int cny = C.ny;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        const float inv_dx2 = 1.0f / (F.dx * F.dx);
        const float inv_dy2 = 1.0f / (F.dy * F.dy);
        auto m2_xf = F.m2_xf;
        auto m2_yf = F.m2_yf;

        Kokkos::parallel_for(
            "ffsl3d.mg2d_restrict_res",
            make_ffsl_policy_3d(cny, cnx, nf),
            KOKKOS_LAMBDA(int jc, int ic, int m) {
                const float k2 = d_kappa2(m);
                int fy_idx[4];
                float fy_wt[4];
                int fx_idx[4];
                float fx_wt[4];

                if (per_y) {
                    fy_idx[0] = (2 * jc - 1 + fny) % fny; fy_wt[0] = 0.25f;
                    fy_idx[1] = 2 * jc;                   fy_wt[1] = 0.75f;
                    fy_idx[2] = 2 * jc + 1;               fy_wt[2] = 0.75f;
                    fy_idx[3] = (2 * jc + 2) % fny;       fy_wt[3] = 0.25f;
                } else {
                    fy_idx[0] = (jc > 0) ? (2 * jc - 1) : 0;         fy_wt[0] = (jc > 0) ? 0.25f : 0.0f;
                    fy_idx[1] = 2 * jc;                              fy_wt[1] = (jc == 0) ? 1.0f : 0.75f;
                    fy_idx[2] = 2 * jc + 1;                          fy_wt[2] = (jc == cny - 1) ? 1.0f : 0.75f;
                    fy_idx[3] = (jc < cny - 1) ? (2 * jc + 2) : 0;   fy_wt[3] = (jc < cny - 1) ? 0.25f : 0.0f;
                }

                if (per_x) {
                    fx_idx[0] = (2 * ic - 1 + fnx) % fnx; fx_wt[0] = 0.25f;
                    fx_idx[1] = 2 * ic;                   fx_wt[1] = 0.75f;
                    fx_idx[2] = 2 * ic + 1;               fx_wt[2] = 0.75f;
                    fx_idx[3] = (2 * ic + 2) % fnx;       fx_wt[3] = 0.25f;
                } else {
                    fx_idx[0] = (ic > 0) ? (2 * ic - 1) : 0;         fx_wt[0] = (ic > 0) ? 0.25f : 0.0f;
                    fx_idx[1] = 2 * ic;                              fx_wt[1] = (ic == 0) ? 1.0f : 0.75f;
                    fx_idx[2] = 2 * ic + 1;                          fx_wt[2] = (ic == cnx - 1) ? 1.0f : 0.75f;
                    fx_idx[3] = (ic < cnx - 1) ? (2 * ic + 2) : 0;   fx_wt[3] = (ic < cnx - 1) ? 0.25f : 0.0f;
                }

                float acc = 0.0f;
                for (int ay = 0; ay < 4; ++ay) {
                    const float wy = fy_wt[ay];
                    if (wy == 0.0f) continue;
                    const int jf = fy_idx[ay];
                    const int jm = (jf == 0) ? (fny - 1) : (jf - 1);
                    const int jp = (jf == fny - 1) ? 0 : (jf + 1);

                    for (int ax = 0; ax < 4; ++ax) {
                        const float wx = fx_wt[ax];
                        if (wx == 0.0f) continue;
                        const int if_ = fx_idx[ax];
                        // Exact zero residual on Black cells right after R->B RBGS sweep!
                        if (((jf + if_) & 1) != 0) continue;
                        const int im = (if_ == 0) ? (fnx - 1) : (if_ - 1);
                        const int ip = (if_ == fnx - 1) ? 0 : (if_ + 1);

                        const float uc = static_cast<float>(u_f(jf, if_, m));
                        const float we = (per_x || if_ < fnx - 1) ? (m2_xf(jf, if_) * inv_dx2) : 0.0f;
                        const float ww = (per_x || if_ > 0)       ? (m2_xf(jf, im)  * inv_dx2) : 0.0f;
                        const float wn = (per_y || jf < fny - 1)  ? (m2_yf(jf, if_) * inv_dy2) : 0.0f;
                        const float ws = (per_y || jf > 0)        ? (m2_yf(jm, if_) * inv_dy2) : 0.0f;

                        float au = (k2 + we + ww + wn + ws) * uc;
                        if (we > 0.0f) au -= we * static_cast<float>(u_f(jf, ip, m));
                        if (ww > 0.0f) au -= ww * static_cast<float>(u_f(jf, im, m));
                        if (wn > 0.0f) au -= wn * static_cast<float>(u_f(jp, if_, m));
                        if (ws > 0.0f) au -= ws * static_cast<float>(u_f(jm, if_, m));

                        acc += (wy * wx) * (static_cast<float>(rhs_f(jf, if_, m)) - au);
                    }
                }
                rhs_c(jc, ic, m) = static_cast<CoarseT>(0.25f * acc);
            });
    }

    // Batched device cell-centered bilinear prolongation u_f += P * u_c (100% gather-only!)
    template <typename FineT, typename CoarseT>
    void prolong_add_batched(int lev_fine, const FfslView3DUnmanaged<CoarseT>& u_c, const FfslView3DUnmanaged<FineT>& u_f) const {
        const auto& F = levels[static_cast<size_t>(lev_fine)];
        const auto& C = levels[static_cast<size_t>(lev_fine + 1)];
        const int nf = n_fast;
        const int fnx = F.nx;
        const int fny = F.ny;
        const int cnx = C.nx;
        const int cny = C.ny;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;

        Kokkos::parallel_for(
            "ffsl3d.mg2d_prolong_add",
            make_ffsl_policy_3d(fny, fnx, nf),
            KOKKOS_LAMBDA(int jf, int if_, int m) {
                const int jc = jf >> 1;
                const int dj = jf & 1;
                const int ic = if_ >> 1;
                const int di = if_ & 1;
                const int jn = mg2d_idx_c(jc + (dj == 0 ? -1 : 1), cny, per_y);
                const int in = mg2d_idx_c(ic + (di == 0 ? -1 : 1), cnx, per_x);

                const float val =
                    (9.0f / 16.0f) * static_cast<float>(u_c(jc, ic, m)) +
                    (3.0f / 16.0f) * static_cast<float>(u_c(jc, in, m)) +
                    (3.0f / 16.0f) * static_cast<float>(u_c(jn, ic, m)) +
                    (1.0f / 16.0f) * static_cast<float>(u_c(jn, in, m));
                u_f(jf, if_, m) = static_cast<FineT>(static_cast<float>(u_f(jf, if_, m)) + val);
            });
    }

    // Team-level device helpers for single-kernel fused V-cycles on small/coarse levels (ny*nx <= 2048)
    template <typename TeamMember, typename ValT>
    ECHO_INLINE static void team_zero_2d(const TeamMember& team, int m, int nx, int ny,
                                         const FfslView3DUnmanaged<ValT>& u) {
        const int n_xy = ny * nx;
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_xy), [&](int p) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
            const int j = p % ny;
            const int i = p / ny;
#else
            const int j = p / nx;
            const int i = p % nx;
#endif
            u(j, i, m) = ValT(0.0f);
        });
        team.team_barrier();
    }

    template <typename TeamMember, typename ValT>
    ECHO_INLINE static void team_rbgs_2d(const TeamMember& team, int m, int nx, int ny,
                                         float inv_dx2, float inv_dy2,
                                         bool per_x, bool per_y, float k2,
                                         const FfslView2D<float>& m2_xf, const FfslView2D<float>& m2_yf,
                                         const FfslView3DUnmanaged<ValT>& rhs, const FfslView3DUnmanaged<ValT>& u,
                                         int n_sweeps, bool reverse_order,
                                         bool zero_init_first = false) {
        const bool odd_per_x = per_x && ((nx & 1) != 0);
        const bool odd_per_y = per_y && ((ny & 1) != 0);

        if (!odd_per_x && !odd_per_y) {
            const int ny_half = (ny + 1) / 2;
            const int n_half  = ny_half * nx;
            const int colors[2] = {reverse_order ? 1 : 0, reverse_order ? 0 : 1};
            for (int sw = 0; sw < n_sweeps; ++sw) {
                for (int c_idx = 0; c_idx < 2; ++c_idx) {
                    const int color = colors[c_idx];
                    const bool skip_u = zero_init_first && (sw == 0) && (c_idx == 0) && !reverse_order;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_half), [&](int p) {
                        const int jh = p % ny_half;
                        const int i  = p / ny_half;
                        const int j  = 2 * jh + ((i + color) & 1);
                        if (j >= ny) return;

                        const int im = (i == 0) ? (nx - 1) : (i - 1);
                        const int jm = (j == 0) ? (ny - 1) : (j - 1);
                        const float we = (per_x || i < nx - 1) ? (m2_xf(j, i)  * inv_dx2) : 0.0f;
                        const float ww = (per_x || i > 0)      ? (m2_xf(j, im) * inv_dx2) : 0.0f;
                        const float wn = (per_y || j < ny - 1) ? (m2_yf(j, i)  * inv_dy2) : 0.0f;
                        const float ws = (per_y || j > 0)      ? (m2_yf(jm, i) * inv_dy2) : 0.0f;

                        float sum = static_cast<float>(rhs(j, i, m));
                        if (!skip_u) {
                            const int ip = (i == nx - 1) ? 0 : (i + 1);
                            const int jp = (j == ny - 1) ? 0 : (j + 1);
                            if (we > 0.0f) sum += we * static_cast<float>(u(j, ip, m));
                            if (ww > 0.0f) sum += ww * static_cast<float>(u(j, im, m));
                            if (wn > 0.0f) sum += wn * static_cast<float>(u(jp, i, m));
                            if (ws > 0.0f) sum += ws * static_cast<float>(u(jm, i, m));
                        }
                        u(j, i, m) = static_cast<ValT>(sum / (k2 + we + ww + wn + ws));
                    });
                    team.team_barrier();
                }
            }
        } else {
            if (zero_init_first) {
                team_zero_2d(team, m, nx, ny, u);
            }
            const int n_xy = ny * nx;
            for (int sw = 0; sw < n_sweeps; ++sw) {
                for (int c_idx = 0; c_idx < 9; ++c_idx) {
                    const int color = reverse_order ? (8 - c_idx) : c_idx;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_xy), [&](int p) {
                        const int j = p % ny;
                        const int i = p / ny;
                        const int cx = (odd_per_x && i == nx - 1) ? 2 : (i & 1);
                        const int cy = (odd_per_y && j == ny - 1) ? 2 : (j & 1);
                        if (cy * 3 + cx != color) return;

                        const int im = (i == 0) ? (nx - 1) : (i - 1);
                        const int ip = (i == nx - 1) ? 0 : (i + 1);
                        const int jm = (j == 0) ? (ny - 1) : (j - 1);
                        const int jp = (j == ny - 1) ? 0 : (j + 1);

                        const float we = (per_x || i < nx - 1) ? (m2_xf(j, i)  * inv_dx2) : 0.0f;
                        const float ww = (per_x || i > 0)      ? (m2_xf(j, im) * inv_dx2) : 0.0f;
                        const float wn = (per_y || j < ny - 1) ? (m2_yf(j, i)  * inv_dy2) : 0.0f;
                        const float ws = (per_y || j > 0)      ? (m2_yf(jm, i) * inv_dy2) : 0.0f;

                        float sum = static_cast<float>(rhs(j, i, m));
                        if (we > 0.0f) sum += we * static_cast<float>(u(j, ip, m));
                        if (ww > 0.0f) sum += ww * static_cast<float>(u(j, im, m));
                        if (wn > 0.0f) sum += wn * static_cast<float>(u(jp, i, m));
                        if (ws > 0.0f) sum += ws * static_cast<float>(u(jm, i, m));

                        u(j, i, m) = static_cast<ValT>(sum / (k2 + we + ww + wn + ws));
                    });
                    team.team_barrier();
                }
            }
        }
    }

    template <typename TeamMember, typename FineT, typename CoarseT>
    ECHO_INLINE static void team_restrict_res_2d(const TeamMember& team, int m,
                                                 int fnx, int fny, int cnx, int cny,
                                                 float inv_dx2, float inv_dy2,
                                                 bool per_x, bool per_y, float k2,
                                                 const FfslView2D<float>& m2_xf, const FfslView2D<float>& m2_yf,
                                                 const FfslView3DUnmanaged<FineT>& rhs_f, const FfslView3DUnmanaged<FineT>& u_f,
                                                 const FfslView3DUnmanaged<CoarseT>& rhs_c) {
        const int nc_xy = cny * cnx;
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nc_xy), [&](int p) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
            const int jc = p % cny;
            const int ic = p / cny;
#else
            const int jc = p / cnx;
            const int ic = p % cnx;
#endif
            int fy_idx[4], fx_idx[4];
            float fy_wt[4], fx_wt[4];

            if (per_y) {
                fy_idx[0] = (2 * jc - 1 + fny) % fny; fy_wt[0] = 0.25f;
                fy_idx[1] = 2 * jc;                   fy_wt[1] = 0.75f;
                fy_idx[2] = 2 * jc + 1;               fy_wt[2] = 0.75f;
                fy_idx[3] = (2 * jc + 2) % fny;       fy_wt[3] = 0.25f;
            } else {
                fy_idx[0] = (jc > 0) ? (2 * jc - 1) : 0;         fy_wt[0] = (jc > 0) ? 0.25f : 0.0f;
                fy_idx[1] = 2 * jc;                              fy_wt[1] = (jc == 0) ? 1.0f : 0.75f;
                fy_idx[2] = 2 * jc + 1;                          fy_wt[2] = (jc == cny - 1) ? 1.0f : 0.75f;
                fy_idx[3] = (jc < cny - 1) ? (2 * jc + 2) : 0;   fy_wt[3] = (jc < cny - 1) ? 0.25f : 0.0f;
            }
            if (per_x) {
                fx_idx[0] = (2 * ic - 1 + fnx) % fnx; fx_wt[0] = 0.25f;
                fx_idx[1] = 2 * ic;                   fx_wt[1] = 0.75f;
                fx_idx[2] = 2 * ic + 1;               fx_wt[2] = 0.75f;
                fx_idx[3] = (2 * ic + 2) % fnx;       fx_wt[3] = 0.25f;
            } else {
                fx_idx[0] = (ic > 0) ? (2 * ic - 1) : 0;         fx_wt[0] = (ic > 0) ? 0.25f : 0.0f;
                fx_idx[1] = 2 * ic;                              fx_wt[1] = (ic == 0) ? 1.0f : 0.75f;
                fx_idx[2] = 2 * ic + 1;                          fx_wt[2] = (ic == cnx - 1) ? 1.0f : 0.75f;
                fx_idx[3] = (ic < cnx - 1) ? (2 * ic + 2) : 0;   fx_wt[3] = (ic < cnx - 1) ? 0.25f : 0.0f;
            }

            float acc = 0.0f;
            for (int ay = 0; ay < 4; ++ay) {
                const float wy = fy_wt[ay];
                if (wy == 0.0f) continue;
                const int jf = fy_idx[ay];
                const int jm = (jf == 0) ? (fny - 1) : (jf - 1);
                const int jp = (jf == fny - 1) ? 0 : (jf + 1);

                for (int ax = 0; ax < 4; ++ax) {
                    const float wx = fx_wt[ax];
                    if (wx == 0.0f) continue;
                    const int if_ = fx_idx[ax];
                    if (((jf + if_) & 1) != 0) continue;
                    const int im = (if_ == 0) ? (fnx - 1) : (if_ - 1);
                    const int ip = (if_ == fnx - 1) ? 0 : (if_ + 1);

                    const float uc = static_cast<float>(u_f(jf, if_, m));
                    const float we = (per_x || if_ < fnx - 1) ? (m2_xf(jf, if_) * inv_dx2) : 0.0f;
                    const float ww = (per_x || if_ > 0)       ? (m2_xf(jf, im)  * inv_dx2) : 0.0f;
                    const float wn = (per_y || jf < fny - 1)  ? (m2_yf(jf, if_) * inv_dy2) : 0.0f;
                    const float ws = (per_y || jf > 0)        ? (m2_yf(jm, if_) * inv_dy2) : 0.0f;

                    float au = (k2 + we + ww + wn + ws) * uc;
                    if (we > 0.0f) au -= we * static_cast<float>(u_f(jf, ip, m));
                    if (ww > 0.0f) au -= ww * static_cast<float>(u_f(jf, im, m));
                    if (wn > 0.0f) au -= wn * static_cast<float>(u_f(jp, if_, m));
                    if (ws > 0.0f) au -= ws * static_cast<float>(u_f(jm, if_, m));

                    acc += (wy * wx) * (static_cast<float>(rhs_f(jf, if_, m)) - au);
                }
            }
            rhs_c(jc, ic, m) = static_cast<CoarseT>(0.25f * acc);
        });
        team.team_barrier();
    }

    template <typename TeamMember, typename FineT, typename CoarseT>
    ECHO_INLINE static void team_prolong_add_2d(const TeamMember& team, int m,
                                                int fnx, int fny, int cnx, int cny,
                                                bool per_x, bool per_y,
                                                const FfslView3DUnmanaged<CoarseT>& u_c, const FfslView3DUnmanaged<FineT>& u_f) {
        const int nf_xy = fny * fnx;
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nf_xy), [&](int p) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
            const int jf  = p % fny;
            const int if_ = p / fny;
#else
            const int jf  = p / fnx;
            const int if_ = p % fnx;
#endif
            const int jc  = jf >> 1;
            const int dj  = jf & 1;
            const int ic  = if_ >> 1;
            const int di  = if_ & 1;
            const int jn  = mg2d_idx_c(jc + (dj == 0 ? -1 : 1), cny, per_y);
            const int in  = mg2d_idx_c(ic + (di == 0 ? -1 : 1), cnx, per_x);

            const float pval = (9.0f / 16.0f) * static_cast<float>(u_c(jc, ic, m)) +
                               (3.0f / 16.0f) * static_cast<float>(u_c(jc, in, m)) +
                               (3.0f / 16.0f) * static_cast<float>(u_c(jn, ic, m)) +
                               (1.0f / 16.0f) * static_cast<float>(u_c(jn, in, m));
            u_f(jf, if_, m) = static_cast<FineT>(static_cast<float>(u_f(jf, if_, m)) + pval);
        });
        team.team_barrier();
    }

    // Fused single-kernel TeamPolicy V-cycle for small/coarse sub-hierarchies (ny*nx <= 2048, <= 4 levels).
    // Executes all levels and all n_vcycles in ONE kernel launch (1 GPU block / 1 CPU thread per mode!).
    template <typename TopT>
    void solve_subhierarchy_fused(int lev_start, const View1D<float>& d_kappa2,
                                  const FfslView3DUnmanaged<TopT>& rhs_top, const FfslView3DUnmanaged<TopT>& u_top,
                                  int n_vcycles, bool zero_top) const {
        const int n_lev = static_cast<int>(levels.size());
        const int n_sub = n_lev - lev_start;  // in [1, 4]
        const int nf = n_fast;
        const int nsw = n_smooth;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;

        const auto& L0 = levels[static_cast<size_t>(lev_start)];
        const auto& L1 = (n_sub > 1) ? levels[static_cast<size_t>(lev_start + 1)] : L0;
        const auto& L2 = (n_sub > 2) ? levels[static_cast<size_t>(lev_start + 2)] : L0;
        const auto& L3 = (n_sub > 3) ? levels[static_cast<size_t>(lev_start + 3)] : L0;

        const int nx0 = L0.nx, ny0 = L0.ny;
        const int nx1 = L1.nx, ny1 = L1.ny;
        const int nx2 = L2.nx, ny2 = L2.ny;
        const int nx3 = L3.nx, ny3 = L3.ny;
        const float idx2_0 = 1.0f / (L0.dx * L0.dx), idy2_0 = 1.0f / (L0.dy * L0.dy);
        const float idx2_1 = 1.0f / (L1.dx * L1.dx), idy2_1 = 1.0f / (L1.dy * L1.dy);
        const float idx2_2 = 1.0f / (L2.dx * L2.dx), idy2_2 = 1.0f / (L2.dy * L2.dy);
        const float idx2_3 = 1.0f / (L3.dx * L3.dx), idy2_3 = 1.0f / (L3.dy * L3.dy);

        auto m2x0 = L0.m2_xf, m2y0 = L0.m2_yf;
        auto m2x1 = L1.m2_xf, m2y1 = L1.m2_yf;
        auto m2x2 = L2.m2_xf, m2y2 = L2.m2_yf;
        auto m2x3 = L3.m2_xf, m2y3 = L3.m2_yf;

        FfslView3DUnmanaged<TopT>     r0 = rhs_top, u0 = u_top;
        FfslView3DUnmanaged<BFloat16> r1 = (n_sub > 1) ? FfslView3DUnmanaged<BFloat16>(L1.rhs_lvl) : FfslView3DUnmanaged<BFloat16>();
        FfslView3DUnmanaged<BFloat16> u1 = (n_sub > 1) ? FfslView3DUnmanaged<BFloat16>(L1.u_lvl)   : FfslView3DUnmanaged<BFloat16>();
        FfslView3DUnmanaged<BFloat16> r2 = (n_sub > 2) ? FfslView3DUnmanaged<BFloat16>(L2.rhs_lvl) : FfslView3DUnmanaged<BFloat16>();
        FfslView3DUnmanaged<BFloat16> u2 = (n_sub > 2) ? FfslView3DUnmanaged<BFloat16>(L2.u_lvl)   : FfslView3DUnmanaged<BFloat16>();
        FfslView3DUnmanaged<BFloat16> r3 = (n_sub > 3) ? FfslView3DUnmanaged<BFloat16>(L3.rhs_lvl) : FfslView3DUnmanaged<BFloat16>();
        FfslView3DUnmanaged<BFloat16> u3 = (n_sub > 3) ? FfslView3DUnmanaged<BFloat16>(L3.u_lvl)   : FfslView3DUnmanaged<BFloat16>();

        using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember = typename TeamPolicy::member_type;

        Kokkos::parallel_for(
            "ffsl3d.mg2d_fused_vcycle",
            TeamPolicy(nf, Kokkos::AUTO),
            KOKKOS_LAMBDA(const TeamMember& team) {
                const int m = team.league_rank();
                const float k2 = d_kappa2(m);

                for (int v = 0; v < n_vcycles; ++v) {
                    const bool z0 = zero_top && (v == 0);
                    // Downward sweep
                    if (n_sub >= 2) {
                        team_rbgs_2d(team, m, nx0, ny0, idx2_0, idy2_0, per_x, per_y, k2, m2x0, m2y0, r0, u0, nsw, false, z0);
                        team_restrict_res_2d(team, m, nx0, ny0, nx1, ny1, idx2_0, idy2_0, per_x, per_y, k2, m2x0, m2y0, r0, u0, r1);
                    }
                    if (n_sub >= 3) {
                        team_rbgs_2d(team, m, nx1, ny1, idx2_1, idy2_1, per_x, per_y, k2, m2x1, m2y1, r1, u1, nsw, false, true);
                        team_restrict_res_2d(team, m, nx1, ny1, nx2, ny2, idx2_1, idy2_1, per_x, per_y, k2, m2x1, m2y1, r1, u1, r2);
                    }
                    if (n_sub >= 4) {
                        team_rbgs_2d(team, m, nx2, ny2, idx2_2, idy2_2, per_x, per_y, k2, m2x2, m2y2, r2, u2, nsw, false, true);
                        team_restrict_res_2d(team, m, nx2, ny2, nx3, ny3, idx2_2, idy2_2, per_x, per_y, k2, m2x2, m2y2, r2, u2, r3);
                    }

                    // Coarsest symmetric RBGS solve (16 forward + 16 reverse = 32 sweeps, strictly SPD!)
                    if (n_sub == 1) {
                        team_rbgs_2d(team, m, nx0, ny0, idx2_0, idy2_0, per_x, per_y, k2, m2x0, m2y0, r0, u0, 16, false, z0);
                        team_rbgs_2d(team, m, nx0, ny0, idx2_0, idy2_0, per_x, per_y, k2, m2x0, m2y0, r0, u0, 16, true, false);
                    } else if (n_sub == 2) {
                        team_rbgs_2d(team, m, nx1, ny1, idx2_1, idy2_1, per_x, per_y, k2, m2x1, m2y1, r1, u1, 16, false, true);
                        team_rbgs_2d(team, m, nx1, ny1, idx2_1, idy2_1, per_x, per_y, k2, m2x1, m2y1, r1, u1, 16, true, false);
                    } else if (n_sub == 3) {
                        team_rbgs_2d(team, m, nx2, ny2, idx2_2, idy2_2, per_x, per_y, k2, m2x2, m2y2, r2, u2, 16, false, true);
                        team_rbgs_2d(team, m, nx2, ny2, idx2_2, idy2_2, per_x, per_y, k2, m2x2, m2y2, r2, u2, 16, true, false);
                    } else {
                        team_rbgs_2d(team, m, nx3, ny3, idx2_3, idy2_3, per_x, per_y, k2, m2x3, m2y3, r3, u3, 16, false, true);
                        team_rbgs_2d(team, m, nx3, ny3, idx2_3, idy2_3, per_x, per_y, k2, m2x3, m2y3, r3, u3, 16, true, false);
                    }

                    // Upward sweep
                    if (n_sub >= 4) {
                        team_prolong_add_2d(team, m, nx2, ny2, nx3, ny3, per_x, per_y, u3, u2);
                        team_rbgs_2d(team, m, nx2, ny2, idx2_2, idy2_2, per_x, per_y, k2, m2x2, m2y2, r2, u2, nsw, true, false);
                    }
                    if (n_sub >= 3) {
                        team_prolong_add_2d(team, m, nx1, ny1, nx2, ny2, per_x, per_y, u2, u1);
                        team_rbgs_2d(team, m, nx1, ny1, idx2_1, idy2_1, per_x, per_y, k2, m2x1, m2y1, r1, u1, nsw, true, false);
                    }
                    if (n_sub >= 2) {
                        team_prolong_add_2d(team, m, nx0, ny0, nx1, ny1, per_x, per_y, u1, u0);
                        team_rbgs_2d(team, m, nx0, ny0, idx2_0, idy2_0, per_x, per_y, k2, m2x0, m2y0, r0, u0, nsw, true, false);
                    }
                }
            });
    }

    // Single-color SRAM RBGS sweep helper for arbitrary rectangular TileY x TileX
    // (NVCC-safe: avoids nested host-default lambdas inside KOKKOS_LAMBDA)
    template <typename TeamMember, typename ScratchCell, typename ScratchWX>
    ECHO_INLINE static void team_sram_rbgs_color_rect(const TeamMember& team,
                                                      const ScratchCell& rhs_s,
                                                      const ScratchCell& u_s,
                                                      const ScratchWX& wx_s,
                                                      const ScratchCell& wy_s,
                                                      float k2, int lo, int span_x, int span_y, int color) {
        const int half_y = span_y >> 1;
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, span_x * half_y), [&](int p) {
            const int lyh = p % half_y;
            const int lx  = lo + (p / half_y);
            const int ly  = lo + 2 * lyh + ((lx + lo + color) & 1);
            const float ww = wx_s(lx, ly);
            const float we = wx_s(lx + 1, ly);
            const float ws = wy_s(lx, ly);
            const float wn = wy_s(lx, ly + 1);
            float sum = rhs_s(lx, ly);
            if (we > 0.0f) sum += we * u_s(lx + 1, ly);
            if (ww > 0.0f) sum += ww * u_s(lx - 1, ly);
            if (wn > 0.0f) sum += wn * u_s(lx, ly + 1);
            if (ws > 0.0f) sum += ws * u_s(lx, ly - 1);
            u_s(lx, ly) = sum / (k2 + we + ww + wn + ws);
        });
        team.team_barrier();
    }

    // Templated SRAM-fused Pre-Smooth (zero-init R->B [NSmooth=1] or R->B->R->B [NSmooth=2]) +
    // Exact Red-Cell Residual + Full-Weighting Restriction over mode slice [m_start, m_start + m_count).
    // Supports rectangular TileY x TileX (e.g. 64x32 for V(1,1) lev 0 -> 1.30x halo amp, <= 43.5 KB SMEM).
    template <int TileY, int TileX, int NSmooth, typename FineT, typename CoarseT>
    void fused_pre_rbgs_restrict_batched(int lev_fine, const View1D<float>& d_kappa2,
                                         const FfslView3DUnmanaged<FineT>& rhs_f,
                                         const FfslView3DUnmanaged<FineT>& u_f,
                                         const FfslView3DUnmanaged<CoarseT>& rhs_c,
                                         int m_start, int m_count) const {
        if (m_count <= 0) return;
        const auto& F = levels[static_cast<size_t>(lev_fine)];
        const auto& C = levels[static_cast<size_t>(lev_fine + 1)];
        const int fnx   = F.nx;
        const int fny   = F.ny;
        const int cnx   = C.nx;
        const int cny   = C.ny;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        const float inv_dx2 = 1.0f / (F.dx * F.dx);
        const float inv_dy2 = 1.0f / (F.dy * F.dy);
        auto m2_xf = F.m2_xf;
        auto m2_yf = F.m2_yf;

        constexpr int H      = 2 * NSmooth + 1;   // 5 (NSmooth=2) or 3 (NSmooth=1)
        constexpr int PX     = TileX + 2 * H;
        constexpr int PY     = TileY + 2 * H;
        constexpr int PY_PAD = PY + 1;            // odd -> zero bank conflicts & holds PY+1 y-faces!
        const int nt_x    = (fnx + TileX - 1) / TileX;
        const int nt_y    = (fny + TileY - 1) / TileY;
        const int n_tiles = nt_x * nt_y;

        using TeamPolicy   = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember   = typename TeamPolicy::member_type;
        using ScratchSpace = typename ExecSpace::scratch_memory_space;
        using ScratchCell  = Kokkos::View<float[PX][PY_PAD], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
        using ScratchWX    = Kokkos::View<float[PX + 1][PY_PAD], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
        const size_t shmem_bytes = 3u * ScratchCell::shmem_size() + ScratchWX::shmem_size() + 512u;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        const int scratch_lvl = (shmem_bytes <= 47104u) ? 0 : 1;
        TeamPolicy policy(n_tiles * m_count, 256);
#else
        const int scratch_lvl = (shmem_bytes <= 30720u) ? 0 : 1;
        TeamPolicy policy(n_tiles * m_count, Kokkos::AUTO);
#endif
        policy.set_scratch_size(scratch_lvl, Kokkos::PerTeam(shmem_bytes));

        Kokkos::parallel_for(
            "ffsl3d.mg2d_fused_pre_restrict",
            policy,
            KOKKOS_LAMBDA(const TeamMember& team) {
                const int t_idx   = team.league_rank();
                const int m_loc   = t_idx / n_tiles;
                const int m       = m_start + m_loc;
                const int tile_id = t_idx - m_loc * n_tiles;
                const int tx      = tile_id % nt_x;
                const int ty      = tile_id / nt_x;
                const int i0      = tx * TileX;
                const int j0      = ty * TileY;
                const float k2    = d_kappa2(m);

                ScratchCell rhs_s(team.team_scratch(scratch_lvl));
                ScratchCell u_s(team.team_scratch(scratch_lvl));
                ScratchCell wy_s(team.team_scratch(scratch_lvl));
                ScratchWX   wx_s(team.team_scratch(scratch_lvl));

                // 1. Cooperative coalesced load of rhs_s (PX x PY), wx_s ((PX+1) x PY), wy_s (PX x (PY+1))
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, PX * PY), [&](int p) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                    const int ly = p % PY;
                    const int lx = p / PY;
#else
                    const int lx = p % PX;
                    const int ly = p / PX;
#endif
                    const int gi_raw = i0 + lx - H;
                    const int gj_raw = j0 + ly - H;
                    const bool in_x  = per_x || (gi_raw >= 0 && gi_raw < fnx);
                    const bool in_y  = per_y || (gj_raw >= 0 && gj_raw < fny);
                    if (in_x && in_y) {
                        const int gi = per_x ? mg2d_wrap_per(gi_raw, fnx) : gi_raw;
                        const int gj = per_y ? mg2d_wrap_per(gj_raw, fny) : gj_raw;
                        rhs_s(lx, ly) = static_cast<float>(rhs_f(gj, gi, m));
                    } else {
                        rhs_s(lx, ly) = 0.0f;
                    }
                    u_s(lx, ly) = 0.0f;
                });

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, (PX + 1) * PY), [&](int p) {
                    const int ly      = p % PY;
                    const int ex      = p / PY;
                    const int gi_left = i0 + ex - H - 1;
                    const int gj_raw  = j0 + ly - H;
                    const bool in_y   = per_y || (gj_raw >= 0 && gj_raw < fny);
                    const bool ok_x   = per_x || (gi_left >= 0 && gi_left < fnx - 1);
                    if (in_y && ok_x) {
                        const int gi = per_x ? mg2d_wrap_per(gi_left, fnx) : gi_left;
                        const int gj = per_y ? mg2d_wrap_per(gj_raw, fny) : gj_raw;
                        wx_s(ex, ly) = m2_xf(gj, gi) * inv_dx2;
                    } else {
                        wx_s(ex, ly) = 0.0f;
                    }
                });

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, PX * (PY + 1)), [&](int p) {
                    const int ey     = p % (PY + 1);
                    const int lx     = p / (PY + 1);
                    const int gi_raw = i0 + lx - H;
                    const int gj_bot = j0 + ey - H - 1;
                    const bool in_x  = per_x || (gi_raw >= 0 && gi_raw < fnx);
                    const bool ok_y  = per_y || (gj_bot >= 0 && gj_bot < fny - 1);
                    if (in_x && ok_y) {
                        const int gi = per_x ? mg2d_wrap_per(gi_raw, fnx) : gi_raw;
                        const int gj = per_y ? mg2d_wrap_per(gj_bot, fny) : gj_bot;
                        wy_s(lx, ey) = m2_yf(gj, gi) * inv_dy2;
                    } else {
                        wy_s(lx, ey) = 0.0f;
                    }
                });
                team.team_barrier();

                // 2. Sweep 0 Red (zero-init, valid on [0, PX-1] x [0, PY-1])
                {
                    constexpr int half_y = PY >> 1;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, PX * half_y), [&](int p) {
                        const int lyh = p % half_y;
                        const int lx  = p / half_y;
                        const int ly  = 2 * lyh + (lx & 1);
                        const float ww = wx_s(lx, ly);
                        const float we = wx_s(lx + 1, ly);
                        const float ws = wy_s(lx, ly);
                        const float wn = wy_s(lx, ly + 1);
                        u_s(lx, ly) = rhs_s(lx, ly) / (k2 + we + ww + wn + ws);
                    });
                    team.team_barrier();
                }

                // 3. Remaining RBGS pre-smooth sweeps strictly inside SRAM
                team_sram_rbgs_color_rect(team, rhs_s, u_s, wx_s, wy_s, k2, 1, PX - 2, PY - 2, 1);  // B0
                if constexpr (NSmooth >= 2) {
                    team_sram_rbgs_color_rect(team, rhs_s, u_s, wx_s, wy_s, k2, 2, PX - 4, PY - 4, 0);  // R1
                    team_sram_rbgs_color_rect(team, rhs_s, u_s, wx_s, wy_s, k2, 3, PX - 6, PY - 6, 1);  // B1
                }

                // 4. Write back interior TileX x TileY u_f (coalesced ly stride-1 on GPU)
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TileX * TileY), [&](int q) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                    const int ly = q % TileY;
                    const int lx = q / TileY;
#else
                    const int lx = q % TileX;
                    const int ly = q / TileX;
#endif
                    const int gj = j0 + ly;
                    const int gi = i0 + lx;
                    if (gj < fny && gi < fnx) {
                        u_f(gj, gi, m) = static_cast<FineT>(u_s(lx + H, ly + H));
                    }
                });

                // 5a. Compute exact Red-cell residual ONCE on [H-1, H+Tile] in-place in rhs_s
                //     (Black cells have exact zero residual right after final B sweep!)
                {
                    constexpr int lo_r    = H - 1;
                    constexpr int span_rx = TileX + 2;
                    constexpr int span_ry = TileY + 2;
                    constexpr int half_ry = span_ry >> 1;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, span_rx * half_ry), [&](int p) {
                        const int lyh = p % half_ry;
                        const int lx  = lo_r + (p / half_ry);
                        const int ly  = lo_r + 2 * lyh + ((lx + lo_r) & 1);
                        const float uc = u_s(lx, ly);
                        const float ww = wx_s(lx, ly);
                        const float we = wx_s(lx + 1, ly);
                        const float ws = wy_s(lx, ly);
                        const float wn = wy_s(lx, ly + 1);
                        float au = (k2 + we + ww + wn + ws) * uc;
                        if (we > 0.0f) au -= we * u_s(lx + 1, ly);
                        if (ww > 0.0f) au -= ww * u_s(lx - 1, ly);
                        if (wn > 0.0f) au -= wn * u_s(lx, ly + 1);
                        if (ws > 0.0f) au -= ws * u_s(lx, ly - 1);
                        rhs_s(lx, ly) -= au;
                    });
                    team.team_barrier();
                }

                // 5b. Full-weighting restriction onto (TileX/2) x (TileY/2) coarse cells
                constexpr int TILE_CX = TileX >> 1;
                constexpr int TILE_CY = TileY >> 1;
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_CX * TILE_CY), [&](int q) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                    const int lcy = q % TILE_CY;
                    const int lcx = q / TILE_CY;
#else
                    const int lcx = q % TILE_CX;
                    const int lcy = q / TILE_CX;
#endif
                    const int jc = (j0 >> 1) + lcy;
                    const int ic = (i0 >> 1) + lcx;
                    if (jc >= cny || ic >= cnx) return;

                    float fy_wt[4];
                    float fx_wt[4];
                    if (per_y) {
                        fy_wt[0] = 0.25f; fy_wt[1] = 0.75f; fy_wt[2] = 0.75f; fy_wt[3] = 0.25f;
                    } else {
                        fy_wt[0] = (jc > 0)        ? 0.25f : 0.0f;
                        fy_wt[1] = (jc == 0)       ? 1.0f  : 0.75f;
                        fy_wt[2] = (jc == cny - 1) ? 1.0f  : 0.75f;
                        fy_wt[3] = (jc < cny - 1)  ? 0.25f : 0.0f;
                    }
                    if (per_x) {
                        fx_wt[0] = 0.25f; fx_wt[1] = 0.75f; fx_wt[2] = 0.75f; fx_wt[3] = 0.25f;
                    } else {
                        fx_wt[0] = (ic > 0)        ? 0.25f : 0.0f;
                        fx_wt[1] = (ic == 0)       ? 1.0f  : 0.75f;
                        fx_wt[2] = (ic == cnx - 1) ? 1.0f  : 0.75f;
                        fx_wt[3] = (ic < cnx - 1)  ? 0.25f : 0.0f;
                    }

                    const int fy0 = H + 2 * lcy - 1;
                    const int fx0 = H + 2 * lcx - 1;
                    float acc = 0.0f;
                    for (int ay = 0; ay < 4; ++ay) {
                        const float wy = fy_wt[ay];
                        if (wy == 0.0f) continue;
                        const int ly = fy0 + ay;
                        for (int ax = 0; ax < 4; ++ax) {
                            const float wx = fx_wt[ax];
                            if (wx == 0.0f) continue;
                            const int lx = fx0 + ax;
                            if (((lx + ly) & 1) != 0) continue;
                            acc += (wy * wx) * rhs_s(lx, ly);
                        }
                    }
                    rhs_c(jc, ic, m) = static_cast<CoarseT>(0.25f * acc);
                });
            });
    }

    // Templated SRAM-fused Bilinear Prolongation + Post-Smooth (B->R [NSmooth=1] or B->R->B->R [NSmooth=2])
    // Writes strictly to non-aliasing u_f_out with exact SPD symmetry matching fused_pre_rbgs_restrict_batched!
    template <int TileY, int TileX, int NSmooth, typename FineT, typename CoarseT>
    void fused_prolong_post_rbgs_batched(int lev_fine, const View1D<float>& d_kappa2,
                                         const FfslView3DUnmanaged<CoarseT>& u_c,
                                         const FfslView3DUnmanaged<FineT>& rhs_f,
                                         const FfslView3DUnmanaged<FineT>& u_f_in,
                                         const FfslView3DUnmanaged<FineT>& u_f_out,
                                         int m_start, int m_count) const {
        if (m_count <= 0) return;
        const auto& F = levels[static_cast<size_t>(lev_fine)];
        const auto& C = levels[static_cast<size_t>(lev_fine + 1)];
        const int fnx   = F.nx;
        const int fny   = F.ny;
        const int cnx   = C.nx;
        const int cny   = C.ny;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        const float inv_dx2 = 1.0f / (F.dx * F.dx);
        const float inv_dy2 = 1.0f / (F.dy * F.dy);
        auto m2_xf = F.m2_xf;
        auto m2_yf = F.m2_yf;

        constexpr int H      = 2 * NSmooth;       // 4 (NSmooth=2) or 2 (NSmooth=1)
        constexpr int PX     = TileX + 2 * H;
        constexpr int PY     = TileY + 2 * H;
        constexpr int PY_PAD = PY + 1;
        const int nt_x    = (fnx + TileX - 1) / TileX;
        const int nt_y    = (fny + TileY - 1) / TileY;
        const int n_tiles = nt_x * nt_y;

        using TeamPolicy   = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember   = typename TeamPolicy::member_type;
        using ScratchSpace = typename ExecSpace::scratch_memory_space;
        using ScratchCell  = Kokkos::View<float[PX][PY_PAD], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
        using ScratchWX    = Kokkos::View<float[PX + 1][PY_PAD], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
        const size_t shmem_bytes = 3u * ScratchCell::shmem_size() + ScratchWX::shmem_size() + 512u;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        const int scratch_lvl = (shmem_bytes <= 47104u) ? 0 : 1;
        TeamPolicy policy(n_tiles * m_count, 256);
#else
        const int scratch_lvl = (shmem_bytes <= 30720u) ? 0 : 1;
        TeamPolicy policy(n_tiles * m_count, Kokkos::AUTO);
#endif
        policy.set_scratch_size(scratch_lvl, Kokkos::PerTeam(shmem_bytes));

        Kokkos::parallel_for(
            "ffsl3d.mg2d_fused_prolong_post",
            policy,
            KOKKOS_LAMBDA(const TeamMember& team) {
                const int t_idx   = team.league_rank();
                const int m_loc   = t_idx / n_tiles;
                const int m       = m_start + m_loc;
                const int tile_id = t_idx - m_loc * n_tiles;
                const int tx      = tile_id % nt_x;
                const int ty      = tile_id / nt_x;
                const int i0      = tx * TileX;
                const int j0      = ty * TileY;
                const float k2    = d_kappa2(m);

                ScratchCell rhs_s(team.team_scratch(scratch_lvl));
                ScratchCell u_s(team.team_scratch(scratch_lvl));
                ScratchCell wy_s(team.team_scratch(scratch_lvl));
                ScratchWX   wx_s(team.team_scratch(scratch_lvl));

                // 1. Cooperative load of rhs_s, u_f + bilinear P*u_c, wx_s, wy_s
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, PX * PY), [&](int p) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                    const int ly = p % PY;
                    const int lx = p / PY;
#else
                    const int lx = p % PX;
                    const int ly = p / PX;
#endif
                    const int gi_raw = i0 + lx - H;
                    const int gj_raw = j0 + ly - H;
                    const bool in_x  = per_x || (gi_raw >= 0 && gi_raw < fnx);
                    const bool in_y  = per_y || (gj_raw >= 0 && gj_raw < fny);
                    if (in_x && in_y) {
                        const int gi = per_x ? mg2d_wrap_per(gi_raw, fnx) : gi_raw;
                        const int gj = per_y ? mg2d_wrap_per(gj_raw, fny) : gj_raw;
                        rhs_s(lx, ly) = static_cast<float>(rhs_f(gj, gi, m));
                        const int jc  = gj >> 1;
                        const int dj  = gj & 1;
                        const int ic  = gi >> 1;
                        const int di  = gi & 1;
                        const int jn  = mg2d_idx_c(jc + (dj == 0 ? -1 : 1), cny, per_y);
                        const int in  = mg2d_idx_c(ic + (di == 0 ? -1 : 1), cnx, per_x);
                        const float pval =
                            (9.0f / 16.0f) * static_cast<float>(u_c(jc, ic, m)) +
                            (3.0f / 16.0f) * static_cast<float>(u_c(jc, in, m)) +
                            (3.0f / 16.0f) * static_cast<float>(u_c(jn, ic, m)) +
                            (1.0f / 16.0f) * static_cast<float>(u_c(jn, in, m));
                        u_s(lx, ly) = static_cast<float>(u_f_in(gj, gi, m)) + pval;
                    } else {
                        rhs_s(lx, ly) = 0.0f;
                        u_s(lx, ly)   = 0.0f;
                    }
                });

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, (PX + 1) * PY), [&](int p) {
                    const int ly      = p % PY;
                    const int ex      = p / PY;
                    const int gi_left = i0 + ex - H - 1;
                    const int gj_raw  = j0 + ly - H;
                    const bool in_y   = per_y || (gj_raw >= 0 && gj_raw < fny);
                    const bool ok_x   = per_x || (gi_left >= 0 && gi_left < fnx - 1);
                    if (in_y && ok_x) {
                        const int gi = per_x ? mg2d_wrap_per(gi_left, fnx) : gi_left;
                        const int gj = per_y ? mg2d_wrap_per(gj_raw, fny) : gj_raw;
                        wx_s(ex, ly) = m2_xf(gj, gi) * inv_dx2;
                    } else {
                        wx_s(ex, ly) = 0.0f;
                    }
                });

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, PX * (PY + 1)), [&](int p) {
                    const int ey     = p % (PY + 1);
                    const int lx     = p / (PY + 1);
                    const int gi_raw = i0 + lx - H;
                    const int gj_bot = j0 + ey - H - 1;
                    const bool in_x  = per_x || (gi_raw >= 0 && gi_raw < fnx);
                    const bool ok_y  = per_y || (gj_bot >= 0 && gj_bot < fny - 1);
                    if (in_x && ok_y) {
                        const int gi = per_x ? mg2d_wrap_per(gi_raw, fnx) : gi_raw;
                        const int gj = per_y ? mg2d_wrap_per(gj_bot, fny) : gj_bot;
                        wy_s(lx, ey) = m2_yf(gj, gi) * inv_dy2;
                    } else {
                        wy_s(lx, ey) = 0.0f;
                    }
                });
                team.team_barrier();

                // 2. Post-smooth: B0 -> R0 (and B1 -> R1 when NSmooth >= 2)
                team_sram_rbgs_color_rect(team, rhs_s, u_s, wx_s, wy_s, k2, 1, PX - 2, PY - 2, 1);  // B0
                team_sram_rbgs_color_rect(team, rhs_s, u_s, wx_s, wy_s, k2, 2, PX - 4, PY - 4, 0);  // R0
                if constexpr (NSmooth >= 2) {
                    team_sram_rbgs_color_rect(team, rhs_s, u_s, wx_s, wy_s, k2, 3, PX - 6, PY - 6, 1);  // B1
                    team_sram_rbgs_color_rect(team, rhs_s, u_s, wx_s, wy_s, k2, 4, PX - 8, PY - 8, 0);  // R1
                }

                // 3. Write back interior TileX x TileY to strictly non-aliasing u_f_out (coalesced ly stride-1 on GPU)
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TileX * TileY), [&](int q) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                    const int ly = q % TileY;
                    const int lx = q / TileY;
#else
                    const int lx = q % TileX;
                    const int ly = q / TileX;
#endif
                    const int gj = j0 + ly;
                    const int gi = i0 + lx;
                    if (gj < fny && gi < fnx) {
                        u_f_out(gj, gi, m) = static_cast<FineT>(u_s(lx + H, ly + H));
                    }
                });
            });
    }

    // Returns the view holding the exact V-cycle output (u_out_opt when SRAM-fused, u_in otherwise).
    template <typename LevelT>
    FfslView3DUnmanaged<LevelT> vcycle_batched(int lev, const View1D<float>& d_kappa2,
                                               const FfslView3DUnmanaged<LevelT>& rhs,
                                               const FfslView3DUnmanaged<LevelT>& u_in,
                                               const FfslView3DUnmanaged<LevelT>& u_out_opt,
                                               bool zero_init = false) const {
        const int n_lev = static_cast<int>(levels.size());
        const auto& L = levels[static_cast<size_t>(lev)];
        const int fuse_thresh = (lev > 0) ? 8192 : 2048;
        if (lev == n_lev - 1 || (L.ny * L.nx <= fuse_thresh && (n_lev - lev) <= 4)) {
            solve_subhierarchy_fused<LevelT>(lev, d_kappa2, rhs, u_in, 1, zero_init);
            return u_in;
        }

        const auto& C = levels[static_cast<size_t>(lev + 1)];
        const FfslView3DUnmanaged<BFloat16> c_rhs(C.rhs_lvl);
        const FfslView3DUnmanaged<BFloat16> c_u(C.u_lvl);
        const FfslView3DUnmanaged<BFloat16> c_u_out(C.u_out_lvl);

        // Strictly SPD, race-free SRAM-fused hybrid V(2,2) [m < 4] + V(1,1) [m >= 4] fast path
        // with rectangular 64x32 level-0 tiles for V(1,1) (cuts halo amp 1.72x -> 1.30x & halves RBGS!)
        const bool has_distinct_out = (u_out_opt.data() != nullptr) && (u_out_opt.data() != u_in.data());
        if (zero_init && n_smooth == 2 && has_distinct_out &&
            (L.nx % 2 == 0) && (L.ny % 2 == 0) && L.nx >= 8 && L.ny >= 8) {
            const int m_v2 = std::min(n_fast, 4);
            const int m_v1 = n_fast - m_v2;
            const bool use_rect64 = (lev == 0) && (L.ny >= 64);

            fused_pre_rbgs_restrict_batched<32, 32, 2, LevelT, BFloat16>(lev, d_kappa2, rhs, u_in, c_rhs, 0, m_v2);
            if (m_v1 > 0) {
                if (use_rect64) {
                    fused_pre_rbgs_restrict_batched<64, 32, 1, LevelT, BFloat16>(lev, d_kappa2, rhs, u_in, c_rhs, m_v2, m_v1);
                } else {
                    fused_pre_rbgs_restrict_batched<32, 32, 1, LevelT, BFloat16>(lev, d_kappa2, rhs, u_in, c_rhs, m_v2, m_v1);
                }
            }

            const auto u_c_res = vcycle_batched<BFloat16>(lev + 1, d_kappa2, c_rhs, c_u, c_u_out, true);

            fused_prolong_post_rbgs_batched<32, 32, 2, LevelT, BFloat16>(lev, d_kappa2, u_c_res, rhs, u_in, u_out_opt, 0, m_v2);
            if (m_v1 > 0) {
                if (use_rect64) {
                    fused_prolong_post_rbgs_batched<64, 32, 1, LevelT, BFloat16>(lev, d_kappa2, u_c_res, rhs, u_in, u_out_opt, m_v2, m_v1);
                } else {
                    fused_prolong_post_rbgs_batched<32, 32, 1, LevelT, BFloat16>(lev, d_kappa2, u_c_res, rhs, u_in, u_out_opt, m_v2, m_v1);
                }
            }
            return u_out_opt;
        }

        // Pre-smooth: RBGS (Red -> Black); zero_init fused into first Red sweep!
        smooth_rbgs_batched<LevelT>(lev, d_kappa2, rhs, u_in, n_smooth, false, zero_init);

        // Fused residual & exact-transpose full-weighting restriction (exact Black-cell skip!)
        restrict_residual_batched<LevelT, BFloat16>(lev, d_kappa2, rhs, u_in, c_rhs);

        // Coarse solve
        const auto u_c_res = vcycle_batched<BFloat16>(lev + 1, d_kappa2, c_rhs, c_u, c_u_out, true);

        // Prolongate & correct
        prolong_add_batched<LevelT, BFloat16>(lev, u_c_res, u_in);

        // Post-smooth: RBGS (Black -> Red) for strict SPD symmetry!
        smooth_rbgs_batched<LevelT>(lev, d_kappa2, rhs, u_in, n_smooth, true, false);
        return u_in;
    }

    // Zero-copy race-free solver: when u_out_lev0 is distinct from u_work, writes level-0 SRAM-fused
    // output directly into u_out_lev0 and returns the exact view holding the solution (0 extra copy!).
    FfslView3DUnmanaged<float> solve_batched_out(const View1D<float>& d_kappa2,
                                                 const FfslView3DUnmanaged<float>& rhs,
                                                 const FfslView3DUnmanaged<float>& u_work,
                                                 const FfslView3DUnmanaged<float>& u_out_lev0,
                                                 int n_vcycles = 1) const {
        const int n_lev = static_cast<int>(levels.size());
        const auto& L0 = levels[0];
        if (L0.ny * L0.nx <= 2048 && n_lev <= 4) {
            solve_subhierarchy_fused<float>(0, d_kappa2, rhs, u_work, n_vcycles, true);
            return u_work;
        }
        FfslView3DUnmanaged<float> cur = vcycle_batched<float>(0, d_kappa2, rhs, u_work, u_out_lev0, true);
        for (int v = 1; v < n_vcycles; ++v) {
            cur = vcycle_batched<float>(0, d_kappa2, rhs, cur, FfslView3DUnmanaged<float>(), false);
        }
        return cur;
    }

    // Backward-compatible overload: solves into u_out in-place (uses race-free fallback at level 0)
    void solve_batched(const View1D<float>& d_kappa2,
                       const FfslView3D<float>& rhs,
                       const FfslView3D<float>& u_out,
                       int n_vcycles = 1) const {
        solve_batched_out(d_kappa2, rhs, u_out, FfslView3DUnmanaged<float>(), n_vcycles);
    }
};

}  // namespace echo::ffsl
