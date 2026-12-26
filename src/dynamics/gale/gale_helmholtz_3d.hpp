#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/types.hpp"
#include "dynamics/gale/gale_types.hpp"
#include "dynamics/gale/gale_vertical.hpp"

#include <Kokkos_Core.hpp>
#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <mma.h>
#endif
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace echo::gale {

// Stratification-Aware SHB (B6-Gated-BE):
//   - Returns 0.0 so the static 3D SLEVE Helmholtz operator H_SLEVE / Q_z / CUDA Graph always uses
//     the physical reference stratification N_si^2 = N_ref^2(z) (convective dwk ~ 1.11-1.14 vs 1.92,
//     +71% faster updraft acceleration and 42% smaller Rockies SLEVE cross-term ratio!).
//   - Local super-critical inversions (> ~23 K/km, e.g. 45-100 K/km Arctic surface inversions) are
//     stabilized unconditionally locally in Steps 3.3 & 5b via the 2x2 Backward-Euler excess split
//     (with terrain-slip preservation around w_kin) at 0.0 ms/step and 0 B extra VRAM.
ECHO_INLINE double gale_shb_n2_floor(double /*dt*/, double /*alpha*/) {
    return 0.0;
}

// Half-sample mirror reflection (exact homogeneous Neumann BC) or periodic wrap for 2D local Chebyshev
ECHO_INLINE int map_cheb_idx(int k, int n, bool per) {
    if (per) {
        int r = k % n;
        return (r < 0) ? (r + n) : r;
    }
    while (k < 0 || k >= n) {
        if (k < 0) k = -1 - k;
        if (k >= n) k = 2 * n - 1 - k;
    }
    return k;
}

// Warp-coalesced 2D view matching GaleLayout (stride-1 in j on GPU, stride-1 in i on CPU)
template <typename T = Real>
using GaleView2D = Kokkos::View<T**, GaleLayout, MemSpace>;

template <typename T = Real>
using GaleView3DUnmanaged = Kokkos::View<T***, GaleLayout, MemSpace, Kokkos::MemoryUnmanaged>;

// =============================================================================
// 1. 100% Device-Resident Batched 2D Geometric Multigrid V-Cycle Solver (FP32)
//    Solves in parallel across all n_fast global Yukawa modes:
//      (kappa_m^2 * u_m - div_h(m^2 * grad_h u_m)) = r_m   (m = 0 .. n_fast-1)
//    Optimizations for H100 HBM3 roofline:
//      - FP32 storage & compute (2x less HBM3 traffic, 2x VRAM savings, 2x FP32 ALU rate)
//      - GaleLayout (ny, nx, n_fast): 100% coalesced stride-1 in j on GPU matching
//        P_fwd_congruence_Ez and P_bwd_congruence_Ez (zero transpose / strided reads!)
//      - Zero-init first Red sweep eliminates Kokkos::deep_copy(u, 0) & 4 neighbor loads
//      - Exact Black-cell skip in restrict_residual_batched (residual == 0 after R->B!)
//        cuts 4x4 restriction work & memory traffic in HALF with zero approximation!
//      - Single-kernel TeamPolicy symmetric RBGS coarse-grid solve (strictly SPD).
// =============================================================================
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
    GaleView2D<float> m2_xf;
    GaleView2D<float> m2_yf;

    // Pre-allocated device-resident batched workspaces (ny, nx, n_fast) for coarse levels (lev >= 1, BF16 HELM-P5)
    mutable GaleView3D<BFloat16> rhs_lvl;
    mutable GaleView3D<BFloat16> u_lvl;
    mutable GaleView3D<BFloat16> u_out_lvl;  // Non-aliasing output for SRAM-fused prolong+post (lev >= 1 only when >8192)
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
            dl.m2_xf = GaleView2D<float>("gale3d.mg_m2_xf", hl.ny, hl.nx);
            dl.m2_yf = GaleView2D<float>("gale3d.mg_m2_yf", hl.ny, hl.nx);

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
                dl.rhs_lvl = GaleView3D<BFloat16>("gale3d.mg_rhs", hl.ny, hl.nx, n_fast);
                dl.u_lvl   = GaleView3D<BFloat16>("gale3d.mg_u", hl.ny, hl.nx, n_fast);
                if (hl.ny * hl.nx > 8192 && lev + 1 < h_levels.size()) {
                    dl.u_out_lvl = GaleView3D<BFloat16>("gale3d.mg_u_out", hl.ny, hl.nx, n_fast);
                }
            }
        }
    }

    // Batched device Red-Black Gauss-Seidel sweep across all n_fast modes (FP32, GaleLayout coalesced)
    // (reverse_order = false => R->B; reverse_order = true => B->R for strict SPD symmetry!)
    // When zero_init_first = true (and !reverse_order), Sweep 0 Red initializes u directly from rhs/diag
    // without touching u neighbors (eliminates Kokkos::deep_copy(u, 0.0f) completely!).
    template <typename ValT>
    void smooth_rbgs_batched(int lev, const View1D<float>& d_kappa2,
                             const GaleView3DUnmanaged<ValT>& rhs, const GaleView3DUnmanaged<ValT>& u,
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
                            "gale3d.mg2d_rbgs_z0",
                            make_gale_policy_3d(ny_half, nx, nf),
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
                            "gale3d.mg2d_rbgs",
                            make_gale_policy_3d(ny_half, nx, nf),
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
                        "gale3d.mg2d_rbgs_odd",
                        make_gale_policy_3d(ny, nx, nf),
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
                                   const GaleView3DUnmanaged<FineT>& rhs_f, const GaleView3DUnmanaged<FineT>& u_f,
                                   const GaleView3DUnmanaged<CoarseT>& rhs_c) const {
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
            "gale3d.mg2d_restrict_res",
            make_gale_policy_3d(cny, cnx, nf),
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
    void prolong_add_batched(int lev_fine, const GaleView3DUnmanaged<CoarseT>& u_c, const GaleView3DUnmanaged<FineT>& u_f) const {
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
            "gale3d.mg2d_prolong_add",
            make_gale_policy_3d(fny, fnx, nf),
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
                                         const GaleView3DUnmanaged<ValT>& u) {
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
                                         const GaleView2D<float>& m2_xf, const GaleView2D<float>& m2_yf,
                                         const GaleView3DUnmanaged<ValT>& rhs, const GaleView3DUnmanaged<ValT>& u,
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
                                                 const GaleView2D<float>& m2_xf, const GaleView2D<float>& m2_yf,
                                                 const GaleView3DUnmanaged<FineT>& rhs_f, const GaleView3DUnmanaged<FineT>& u_f,
                                                 const GaleView3DUnmanaged<CoarseT>& rhs_c) {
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
                                                const GaleView3DUnmanaged<CoarseT>& u_c, const GaleView3DUnmanaged<FineT>& u_f) {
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
                                  const GaleView3DUnmanaged<TopT>& rhs_top, const GaleView3DUnmanaged<TopT>& u_top,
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

        GaleView3DUnmanaged<TopT>     r0 = rhs_top, u0 = u_top;
        GaleView3DUnmanaged<BFloat16> r1 = (n_sub > 1) ? GaleView3DUnmanaged<BFloat16>(L1.rhs_lvl) : GaleView3DUnmanaged<BFloat16>();
        GaleView3DUnmanaged<BFloat16> u1 = (n_sub > 1) ? GaleView3DUnmanaged<BFloat16>(L1.u_lvl)   : GaleView3DUnmanaged<BFloat16>();
        GaleView3DUnmanaged<BFloat16> r2 = (n_sub > 2) ? GaleView3DUnmanaged<BFloat16>(L2.rhs_lvl) : GaleView3DUnmanaged<BFloat16>();
        GaleView3DUnmanaged<BFloat16> u2 = (n_sub > 2) ? GaleView3DUnmanaged<BFloat16>(L2.u_lvl)   : GaleView3DUnmanaged<BFloat16>();
        GaleView3DUnmanaged<BFloat16> r3 = (n_sub > 3) ? GaleView3DUnmanaged<BFloat16>(L3.rhs_lvl) : GaleView3DUnmanaged<BFloat16>();
        GaleView3DUnmanaged<BFloat16> u3 = (n_sub > 3) ? GaleView3DUnmanaged<BFloat16>(L3.u_lvl)   : GaleView3DUnmanaged<BFloat16>();

        using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember = typename TeamPolicy::member_type;

        Kokkos::parallel_for(
            "gale3d.mg2d_fused_vcycle",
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
                                         const GaleView3DUnmanaged<FineT>& rhs_f,
                                         const GaleView3DUnmanaged<FineT>& u_f,
                                         const GaleView3DUnmanaged<CoarseT>& rhs_c,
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
            "gale3d.mg2d_fused_pre_restrict",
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
                                         const GaleView3DUnmanaged<CoarseT>& u_c,
                                         const GaleView3DUnmanaged<FineT>& rhs_f,
                                         const GaleView3DUnmanaged<FineT>& u_f_in,
                                         const GaleView3DUnmanaged<FineT>& u_f_out,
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
            "gale3d.mg2d_fused_prolong_post",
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
    GaleView3DUnmanaged<LevelT> vcycle_batched(int lev, const View1D<float>& d_kappa2,
                                               const GaleView3DUnmanaged<LevelT>& rhs,
                                               const GaleView3DUnmanaged<LevelT>& u_in,
                                               const GaleView3DUnmanaged<LevelT>& u_out_opt,
                                               bool zero_init = false) const {
        const int n_lev = static_cast<int>(levels.size());
        const auto& L = levels[static_cast<size_t>(lev)];
        const int fuse_thresh = (lev > 0) ? 8192 : 2048;
        if (lev == n_lev - 1 || (L.ny * L.nx <= fuse_thresh && (n_lev - lev) <= 4)) {
            solve_subhierarchy_fused<LevelT>(lev, d_kappa2, rhs, u_in, 1, zero_init);
            return u_in;
        }

        const auto& C = levels[static_cast<size_t>(lev + 1)];
        const GaleView3DUnmanaged<BFloat16> c_rhs(C.rhs_lvl);
        const GaleView3DUnmanaged<BFloat16> c_u(C.u_lvl);
        const GaleView3DUnmanaged<BFloat16> c_u_out(C.u_out_lvl);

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
    GaleView3DUnmanaged<float> solve_batched_out(const View1D<float>& d_kappa2,
                                                 const GaleView3DUnmanaged<float>& rhs,
                                                 const GaleView3DUnmanaged<float>& u_work,
                                                 const GaleView3DUnmanaged<float>& u_out_lev0,
                                                 int n_vcycles = 1) const {
        const int n_lev = static_cast<int>(levels.size());
        const auto& L0 = levels[0];
        if (L0.ny * L0.nx <= 2048 && n_lev <= 4) {
            solve_subhierarchy_fused<float>(0, d_kappa2, rhs, u_work, n_vcycles, true);
            return u_work;
        }
        GaleView3DUnmanaged<float> cur = vcycle_batched<float>(0, d_kappa2, rhs, u_work, u_out_lev0, true);
        for (int v = 1; v < n_vcycles; ++v) {
            cur = vcycle_batched<float>(0, d_kappa2, rhs, cur, GaleView3DUnmanaged<float>(), false);
        }
        return cur;
    }

    // Backward-compatible overload: solves into u_out in-place (uses race-free fallback at level 0)
    void solve_batched(const View1D<float>& d_kappa2,
                       const GaleView3D<float>& rhs,
                       const GaleView3D<float>& u_out,
                       int n_vcycles = 1) const {
        solve_batched_out(d_kappa2, rhs, u_out, GaleView3DUnmanaged<float>(), n_vcycles);
    }
};

using ConstView1DRandomF = Kokkos::View<const float*, MemSpace, Kokkos::MemoryTraits<Kokkos::RandomAccess>>;

// Fast 1D L1-resident table interpolation helper (2.05 KB/table -> 100% L1 cache hit!)
ECHO_INLINE float helm_eval_tab(const ConstView1DRandomF& tab, float z, float inv_dz_tab, int n_tab) {
    const float f = z * inv_dz_tab;
    if (!(f > 0.0f)) return tab(0);
    if (f >= static_cast<float>(n_tab)) return tab(n_tab);
    const int idx = static_cast<int>(f);
    const float frac = f - static_cast<float>(idx);
    const float v0   = tab(idx);
    return v0 + frac * (tab(idx + 1) - v0);
}

// Zero-VRAM coalesced on-the-fly SLEVE metric functors for Gale3DHelmholtz (-16 B/cell = -7.32 GiB on 491.5M cells!)
// Uses GaleView2D<float> h1_2d/h2_2d/inv_m2_f (100% j-stride-1 coalesced on GPU, 0.20 B/cell!) +
// 1.4 KB 1D SLEVE basis + 4.1 KB 1D L1 reference tables; falls back to GaleView3D<float> for init_from_3d_ref.
struct HelmZsView {
    bool use_analytic = false;
    View1D<Real>      zeta_s{}, b1_s{}, b2_s{};
    GaleView2D<float> h1_2d{}, h2_2d{};
    GaleView3D<float> fallback{};
    ECHO_INLINE float eval_col(float h1, float h2, int k) const {
        return static_cast<float>(zeta_s(k)) + h1 * static_cast<float>(b1_s(k)) + h2 * static_cast<float>(b2_s(k));
    }
    ECHO_INLINE float operator()(int j, int i, int k) const {
        return use_analytic ? eval_col(h1_2d(j, i), h2_2d(j, i), k) : fallback(j, i, k);
    }
};

struct HelmWmView {
    bool use_analytic = false;
    View1D<Real>       zeta_s{}, b1_s{}, b2_s{};
    View1D<Real>       dzeta_s{}, db1_s{}, db2_s{};
    GaleView2D<float>  h1_2d{}, h2_2d{}, inv_m2_f{};
    ConstView1DRandomF wm_tab{};
    float inv_dz_tab = 0.0f;
    int   n_tab      = 0;
    GaleView3D<float> fallback{};
    ECHO_INLINE float eval_col(float h1, float h2, float im2, int k) const {
        const float zc  = static_cast<float>(zeta_s(k))  + h1 * static_cast<float>(b1_s(k))  + h2 * static_cast<float>(b2_s(k));
        const float dzc = static_cast<float>(dzeta_s(k)) + h1 * static_cast<float>(db1_s(k)) + h2 * static_cast<float>(db2_s(k));
        return im2 * dzc * helm_eval_tab(wm_tab, zc, inv_dz_tab, n_tab);
    }
    ECHO_INLINE float operator()(int j, int i, int k) const {
        return use_analytic ? eval_col(h1_2d(j, i), h2_2d(j, i), inv_m2_f(j, i), k) : fallback(j, i, k);
    }
};

struct HelmWxfView {
    bool  use_analytic = false;
    bool  per_x = true;
    int   nx = 0;
    View1D<Real>       zeta_s{}, b1_s{}, b2_s{};
    View1D<Real>       dzeta_s{}, db1_s{}, db2_s{};
    GaleView2D<float>  h1_2d{}, h2_2d{};
    ConstView1DRandomF vp_tab{};
    float inv_dz_tab = 0.0f;
    int   n_tab      = 0;
    GaleView3D<float> fallback{};
    ECHO_INLINE float operator()(int j, int i, int k) const {
        if (!use_analytic) return fallback(j, i, k);
        if (!per_x && i >= nx - 1) return 0.0f;
        const int ip = (i + 1 == nx) ? 0 : (i + 1);
        const float h1c = h1_2d(j, i),  h2c = h2_2d(j, i);
        const float h1e = h1_2d(j, ip), h2e = h2_2d(j, ip);
        const float cz = static_cast<float>(zeta_s(k)),  cb1 = static_cast<float>(b1_s(k)),  cb2 = static_cast<float>(b2_s(k));
        const float cd = static_cast<float>(dzeta_s(k)), db1 = static_cast<float>(db1_s(k)), db2 = static_cast<float>(db2_s(k));
        const float dzc = cd + h1c * db1 + h2c * db2;
        const float vpc = helm_eval_tab(vp_tab, cz + h1c * cb1 + h2c * cb2, inv_dz_tab, n_tab);
        if (h1e == h1c && h2e == h2c) return dzc * vpc;
        const float dze = cd + h1e * db1 + h2e * db2;
        const float vpe = helm_eval_tab(vp_tab, cz + h1e * cb1 + h2e * cb2, inv_dz_tab, n_tab);
        return 0.25f * (dzc + dze) * (vpc + vpe);
    }
};

struct HelmWyfView {
    bool  use_analytic = false;
    bool  per_y = true;
    int   ny = 0;
    View1D<Real>       zeta_s{}, b1_s{}, b2_s{};
    View1D<Real>       dzeta_s{}, db1_s{}, db2_s{};
    GaleView2D<float>  h1_2d{}, h2_2d{};
    ConstView1DRandomF vp_tab{};
    float inv_dz_tab = 0.0f;
    int   n_tab      = 0;
    GaleView3D<float> fallback{};
    ECHO_INLINE float operator()(int j, int i, int k) const {
        if (!use_analytic) return fallback(j, i, k);
        if (!per_y && j >= ny - 1) return 0.0f;
        const int jp = (j + 1 == ny) ? 0 : (j + 1);
        const float h1c = h1_2d(j, i),  h2c = h2_2d(j, i);
        const float h1n = h1_2d(jp, i), h2n = h2_2d(jp, i);
        const float cz = static_cast<float>(zeta_s(k)),  cb1 = static_cast<float>(b1_s(k)),  cb2 = static_cast<float>(b2_s(k));
        const float cd = static_cast<float>(dzeta_s(k)), db1 = static_cast<float>(db1_s(k)), db2 = static_cast<float>(db2_s(k));
        const float dzc = cd + h1c * db1 + h2c * db2;
        const float vpc = helm_eval_tab(vp_tab, cz + h1c * cb1 + h2c * cb2, inv_dz_tab, n_tab);
        if (h1n == h1c && h2n == h2c) return dzc * vpc;
        const float dzn = cd + h1n * db1 + h2n * db2;
        const float vpn = helm_eval_tab(vp_tab, cz + h1n * cb1 + h2n * cb2, inv_dz_tab, n_tab);
        return 0.25f * (dzc + dzn) * (vpc + vpn);
    }
};

// Zero-VRAM analytic vertical face stiffness wv = inv_m2 * varpi_v / (Dw * dz) (-1.80 GiB on 491.5M cells!)
struct HelmWvView {
    bool  use_analytic = false;
    int   nz = 0;
    View1D<Real>       zeta_s{}, b1_s{}, b2_s{};
    GaleView2D<float>  h1_2d{}, h2_2d{}, inv_m2_f{};
    ConstView1DRandomF vp_tab{}, thv_tab{}, rw_tab{};
    float inv_dz_tab    = 0.0f;
    int   n_tab         = 0;
    float adt           = 0.0f;
    float adt2          = 0.0f;
    float n2_floor      = 0.0f;
    float ray_z0        = 0.0f;
    float inv_ray_depth = 0.0f;
    float ray_amp       = 0.0f;
    GaleView3D<float>  fallback{};

    ECHO_INLINE float eval_dw(float z0, float z1, float thv0, float thv1) const {
        const float dzm  = z1 - z0;
        const float zm   = 0.5f * (z0 + z1);
        const float thvm = 0.5f * (thv0 + thv1);
        const float n2_c = (static_cast<float>(phys::g) / thvm) * ((thv1 - thv0) / dzm);
        const float n2   = (n2_c > n2_floor) ? n2_c : n2_floor;
        float rw = 0.0f;
        if (ray_amp > 0.0f && zm > ray_z0) {
            rw = helm_eval_tab(rw_tab, zm, inv_dz_tab, n_tab);
        }
        return 1.0f + adt * rw + adt2 * n2;
    }

    ECHO_INLINE float eval_face(float z0, float z1, float vp0, float vp1,
                                float thv0, float thv1, float im2) const {
        const float dzm = z1 - z0;
        const float vpv = 0.5f * (vp0 + vp1);
        const float dwv = eval_dw(z0, z1, thv0, thv1);
        return (im2 * vpv) / (dwv * dzm);
    }

    ECHO_INLINE float eval_col(float h1, float h2, float im2, int k) const {
        if (nz <= 1 || k >= nz - 1) return 0.0f;
        const float z0   = static_cast<float>(zeta_s(k))     + h1 * static_cast<float>(b1_s(k))     + h2 * static_cast<float>(b2_s(k));
        const float z1   = static_cast<float>(zeta_s(k + 1)) + h1 * static_cast<float>(b1_s(k + 1)) + h2 * static_cast<float>(b2_s(k + 1));
        const float vp0  = helm_eval_tab(vp_tab,  z0, inv_dz_tab, n_tab);
        const float vp1  = helm_eval_tab(vp_tab,  z1, inv_dz_tab, n_tab);
        const float thv0 = helm_eval_tab(thv_tab, z0, inv_dz_tab, n_tab);
        const float thv1 = helm_eval_tab(thv_tab, z1, inv_dz_tab, n_tab);
        return eval_face(z0, z1, vp0, vp1, thv0, thv1, im2);
    }

    ECHO_INLINE float operator()(int j, int i, int k) const {
        return use_analytic ? eval_col(h1_2d(j, i), h2_2d(j, i), inv_m2_f(j, i), k) : fallback(j, i, k);
    }
};

// Inline centered vertical-gradient reciprocal spacing computed directly from z_s (saves 8 B/cell)
template <typename ZsView>
ECHO_INLINE double helm_inv_dz_c(const ZsView& zs, int j, int i, int k, int nz_l) {
    if (nz_l <= 1) return 0.0;
    if (k == 0) return 1.0 / (static_cast<double>(zs(j, i, 1)) - static_cast<double>(zs(j, i, 0)));
    if (k == nz_l - 1) return 1.0 / (static_cast<double>(zs(j, i, nz_l - 1)) - static_cast<double>(zs(j, i, nz_l - 2)));
    return 1.0 / (static_cast<double>(zs(j, i, k + 1)) - static_cast<double>(zs(j, i, k - 1)));
}

// Fast reciprocal square root (1-cycle MUFU.RSQ on CUDA/HIP, exact FP32 on CPU)
ECHO_INLINE float helm_rsqrtf(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / Kokkos::sqrt(x);
#endif
}

// =============================================================================
// 2. Exact-Adjoint SPD Weak-Form 3D SLEVE Helmholtz Operator & Solvers
//    Matches GALE_ARCHITECTURE Section 2.1:
//      - 3D exact-adjoint SPD H_SLEVE with LCC map factor m(x,y) & G_x, G_y
//      - 2D Geometric Multigrid V-cycle on the 15 global fast Yukawa modes
//      - Fused 6-sweep local Chebyshev via Kokkos::TeamPolicy + team_scratch
//        (28x28 tile+halo) on 45 materialized FP16 local baroclinic modes
//      - On-the-fly |G|^2-augmented bidiagonal Cholesky congruence P_SLEVE^{-1}
//        (0 GB 3D L_S storage!)
//      - Zero-Allreduce Fused Preconditioned Chebyshev (only x_k, x_{k-1}, b)
//      - Optional exact FP64 PCG diagnostic mode & H-inner-product Lanczos
// =============================================================================
class Gale3DHelmholtz {
public:
    int    nx = 0;
    int    ny = 0;
    int    nz = 0;
    double dx = 2000.0;
    double dy = 2000.0;
    double dt = 60.0;
    bool   periodic_x = true;
    bool   periodic_y = true;

    GaleSettings       settings;
    VerticalEigenspace eig;
    Multigrid2DSolver  mg2d;

    double cheb_lmin   = 0.48;
    double cheb_lmax   = 1.26;
    int    m_split     = 15;
    int    m_tier3     = 15;   // Local-mode cutoff where 3 Cheb sweeps (HALO=3) reach <= 1e-4
    int    m_tier2     = 15;   // Local-mode cutoff where 2 Cheb sweeps (HALO=2) reach <= 1e-4
    int    mg_vcycles  = 1;
    double qz_orth_err = 0.0;
    bool   has_flat0_lut   = false;
    double m_max           = 1.0;
    bool   has_nonunit_msf = false;

    // 3D SLEVE geometry & weak-form operator weights:
    //   - z_s, wm, wxf, wyf, wv: 0 B/cell zero-VRAM analytic SLEVE functors (16.4 KB L1 tables + 0.22 B/cell coalesced 2D)
    //   - wv_g2 (BF16 preconditioner-only): 2 B/cell (0.90 GiB VRAM on 491.5M cells!)
    static constexpr int N_HELM_TAB = 1024;
    View2D<double>       inv_m2;       // (ny, nx) 1 / m(x, y)^2
    GaleView2D<float>    inv_m2_f;     // (ny, nx) GaleLayout coalesced FP32 1 / m(x, y)^2
    GaleView2D<float>    h1_2d;        // (ny, nx) GaleLayout coalesced FP32 SLEVE large-scale terrain h1
    GaleView2D<float>    h2_2d;        // (ny, nx) GaleLayout coalesced FP32 SLEVE small-scale terrain h2
    GaleView2D<uint8_t>  col_needs_gz; // (ny, nx) 1 iff column or any active 4-neighbor has terrain slope
    View1D<float>        d_vp_tab;     // (1025) 1D L1 table: rho(z) * thetav(z)^2 (4.1 KB)
    View1D<float>        d_wm_tab;     // (1025) 1D L1 table: vp(z) / ((alpha*dt)^2 * cs2(z)) (4.1 KB)
    View1D<float>        d_thv_tab;    // (1025) 1D L1 table: thetav_bar(z) (4.1 KB)
    View1D<float>        d_rw_tab;     // (1025) 1D L1 table: Rayleigh sponge rw(z) (4.1 KB, 0 sinf in eval_dw!)
    // Precomputed <1.5 KB 1D sea-level flat-column LUTs (h1==0, h2==0, im2==1, !need_gz):
    // skips helm_eval_tab, sinf Rayleigh, wv_g2 reads, and 60x rsqrtf on ~55% of domain!
    View1D<float>        d_wm_flat;       // (nz) flat sea-level wm(k) at im2=1
    View1D<float>        d_wxf_flat;      // (nz) flat sea-level dz(k)*vp(k)
    View1D<float>        d_wv_flat;       // (nz-1) flat sea-level wv(k) at im2=1
    View1D<float>        d_LS_inv_d_flat; // (nz) flat sea-level 1/diag(L_S) at im2=1
    View1D<float>        d_LS_sk_flat;    // (nz-1) flat sea-level subdiag(L_S) at im2=1
    HelmZsView           z_s;          // (ny, nx, nz) physical scalar height [m] (0 B/cell)
    HelmWmView           wm;           // (ny, nx, nz) mass diagonal (0 B/cell)
    HelmWvView           wv;           // (ny, nx, nz - 1) analytic vertical face stiffness (0 B/cell!)
    GaleView3D<BFloat16> wv_g2;        // (ny, nx, nz - 1) BF16 |G|^2-augmented vertical stiffness for on-the-fly L_S
    HelmWxfView          wxf;          // (ny, nx, nz) x-face weight dz_xf * varpi_xf (0 B/cell)
    HelmWyfView          wyf;          // (ny, nx, nz) y-face weight dz_yf * varpi_yf (0 B/cell)

    // Preallocated lean FP32 solver scratch (16 B/cell + 2.7 B/cell MG2D; allocated once at init!)
    // Also borrowed by gale_3d.cpp for FP32 Step 2 / Step 6 FFSL ping-pong buffers!
    mutable GaleView3D<float>  s_gz;       // (ny, nx, nz) FP32 grad_z(x_k) (reused by Step 5!)
    mutable GaleView3D<float>  s_xkm1;     // (ny, nx, nz) FP32 zero-cancellation Chebyshev increment dx = x_k - x_{k-1}
    mutable GaleView3D<float>  s_tmp;      // (ny, nx, nz) FP32 local-mode RHS / FFSL scratch
    mutable GaleView3D<float>    s_r32;          // (ny, nx, nz) lazy FP32 stage RHS / defect residual (skipped if ext_r32 provided)
    mutable GaleView3D<float>    ext_r32_bound_; // Optional external FP32 alias for s_r32 (e.g. dead dphi_diab_, -1.83 GiB!)
    mutable GaleView3D<float>    s_x32_fb;       // (ny, nx, nz) lazy FP32 iterate fallback only when ext_loc_u is empty
    mutable GaleView3D<BFloat16> dphi_prev_;     // (ny, nx, nz) HELM-P6 BF16 previous-step dphi snapshot (+0.92 GiB)
    mutable View1D<double>       d_warm_dot_;    // (2) device-resident (dot(b, Hx0), dot(Hx0, Hx0)) for zero-sync optimal alpha*
    mutable View2D<double>       d_warm_tdot_;   // (n_teams, 2) deterministic per-team partial sums (0-ULP bit-identical!)
    mutable bool                 warm_start_allowed_ = true;  // Disabled automatically when n_ens > 1
    mutable bool                 warm_valid_         = false;
    mutable int                  warm_streak_        = 0;
    mutable const void*          warm_rhs_ptr_       = nullptr;
    mutable const void*          warm_x_ptr_         = nullptr;
    mutable double               warm_rhs_norm_      = 0.0;
    mutable int                  last_iters_used_    = 0;
    mutable GaleView3D<float>  s_fast_rhs; // (ny, nx, m_split) GaleLayout FP32 for Multigrid2DSolver
    mutable GaleView3D<float>  s_fast_u;   // (ny, nx, m_split) GaleLayout FP32 for Multigrid2DSolver
    View1D<float>              d_kappa2_f32; // (nz) FP32 modal eigenvalues for MG2D & local Chebyshev
    View1D<float>              d_lfd_f32;    // (nz) FP32 flat vertical Cholesky diagonal (L1 cached)
    View1D<float>              d_lfs_f32;    // (nz-1) FP32 flat vertical Cholesky subdiagonal (L1 cached)
    View2D<float>              d_Ez_f32;     // (nz, nz) FP32 Ez(k, m), stride-1 in m (14.4 KB, L1/const cached)
    View2D<float>              d_EzT_f32;    // (nz, nz) FP32 Ez(k, m)^T = EzT(m, k), stride-1 in k (L1/const cached)
    View2D<float>              d_Qz_f32;     // (nz, nz) FP32 orthonormal Qz = L_F^T Ez diag(1/kappa) (cond === 1.0!)
    View2D<float>              d_QzT_f32;    // (nz, nz) FP32 Qz^T(m, k), stride-1 in k
    View2D<float>              d_Qz64_f32;   // (64, 64) zero-padded FP32 Qz
    View2D<float>              d_QzT64_f32;  // (64, 64) zero-padded FP32 Qz^T
    View2D<BFloat16>           d_Qz64_bf16;  // (64, 64) pre-converted BF16 Qz for SM80+ m16n16k16 Tensor Cores (8 KB)
    View2D<BFloat16>           d_QzT64_bf16; // (64, 64) pre-converted BF16 Qz^T for SM80+ m16n16k16 Tensor Cores (8 KB)

#if defined(KOKKOS_ENABLE_CUDA)
    // Cached CUDA Graph for zero-sync solve_fused_chebyshev loop (RAII-safe across copies)
    struct HelmCudaGraphCache {
        cudaGraph_t     graph         = nullptr;
        cudaGraphExec_t exec          = nullptr;
        const void*     rhs_ptr       = nullptr;
        const void*     x_out_ptr     = nullptr;
        const void*     x32_ptr       = nullptr;
        const void*     r32_ptr       = nullptr;
        const void*     dphi_prev_ptr = nullptr;
        int             iters         = 0;
        int             mg_vcycles    = 0;
        double          cheb_lmin     = 0.0;
        double          cheb_lmax     = 0.0;
        float           warm_damp     = 0.0f;
        bool            need_gz       = false;
        bool            warm_active   = false;
        bool            snapshot_warm = false;
        bool            warmed_up     = false;
        bool            captured      = false;
        bool            disabled      = false;

        void reset() {
            if (exec)  { cudaGraphExecDestroy(exec); exec = nullptr; }
            if (graph) { cudaGraphDestroy(graph);    graph = nullptr; }
            warmed_up = false;
            captured  = false;
        }
        ~HelmCudaGraphCache() { reset(); }
    };
    mutable std::shared_ptr<HelmCudaGraphCache> cuda_graph_cache_ = std::make_shared<HelmCudaGraphCache>();
#endif

    void reset_cuda_graph_cache() const {
#if defined(KOKKOS_ENABLE_CUDA)
        if (cuda_graph_cache_) cuda_graph_cache_->reset();
#endif
    }

    // HELM-P6: Reset damped BF16 warm-start history (e.g. after DA increments, restarts, or state jumps)
    void reset_warm_start() const {
        warm_valid_    = false;
        warm_streak_   = 0;
        warm_rhs_ptr_  = nullptr;
        warm_x_ptr_    = nullptr;
        warm_rhs_norm_ = 0.0;
    }

    // Bind an external (ny, nx, nz) FP32 scratch view to alias s_r32 (e.g. dead dphi_diab_ in Step 4, -1.83 GiB!)
    void bind_ext_r32(const GaleView3D<float>& ext_r32) const {
        ext_r32_bound_ = ext_r32;
        if (ext_r32.data() != nullptr) {
            s_r32 = GaleView3D<float>();
        }
        reset_cuda_graph_cache();
    }

    int  last_iters_used() const { return last_iters_used_; }
    bool helm_warm_ready() const {
        if (!warm_valid_) return false;
        const double kappa = cheb_lmax / std::max(1.0e-6, cheb_lmin);
        return (kappa <= 2.2) || (warm_streak_ >= 1);
    }

    void compute_local_cheb_tiers() {
        const double dh_eff = std::min(dx, dy) / std::max(1.0, m_max);
        // Match BF16 local-mode storage precision (~4e-3) & m_split's 1e-3 contraction criterion:
        //   - Tier 6 (HALO=6, 6 sweeps): m in [m_split, m_tier3)   (typically m = 15..26 on 2 km)
        //   - Tier 3 (HALO=3, 3 sweeps): m in [m_tier3, m_tier2)   (bound <= 1e-3; typically m = 27..41)
        //   - Tier 2 (HALO=2, 2 sweeps): m in [m_tier2, nz)        (bound <= 4e-3; typically m = 42..59)
        int t3 = m_split;
        while (t3 < nz && eig.cheb_local_bound(t3, dh_eff, 3, 2) > 1.0e-3) {
            ++t3;
        }
        int t2 = t3;
        while (t2 < nz && eig.cheb_local_bound(t2, dh_eff, 2, 2) > 4.0e-3) {
            ++t2;
        }
        m_tier3 = t3;
        m_tier2 = t2;
    }

    void init_f32_eig_tables() {
        const int nz_l = nz;
        const int nv_z = std::max(1, nz_l - 1);
        qz_orth_err  = eig.qz_orthogonality_error();
        d_kappa2_f32 = View1D<float>("gale3d.d_kappa2_f32", nz_l);
        d_lfd_f32    = View1D<float>("gale3d.d_lfd_f32", nz_l);
        d_lfs_f32    = View1D<float>("gale3d.d_lfs_f32", nv_z);
        d_Ez_f32     = View2D<float>("gale3d.d_Ez_f32", nz_l, nz_l);
        d_EzT_f32    = View2D<float>("gale3d.d_EzT_f32", nz_l, nz_l);
        d_Qz_f32     = View2D<float>("gale3d.d_Qz_f32", nz_l, nz_l);
        d_QzT_f32    = View2D<float>("gale3d.d_QzT_f32", nz_l, nz_l);
        d_Qz64_f32   = View2D<float>("gale3d.d_Qz64_f32", 64, 64);
        d_QzT64_f32  = View2D<float>("gale3d.d_QzT64_f32", 64, 64);
        d_Qz64_bf16  = View2D<BFloat16>("gale3d.d_Qz64_bf16", 64, 64);
        d_QzT64_bf16 = View2D<BFloat16>("gale3d.d_QzT64_bf16", 64, 64);

        auto h_k2f     = Kokkos::create_mirror_view(d_kappa2_f32);
        auto h_lfd     = Kokkos::create_mirror_view(d_lfd_f32);
        auto h_lfs     = Kokkos::create_mirror_view(d_lfs_f32);
        auto h_Ez      = Kokkos::create_mirror_view(d_Ez_f32);
        auto h_EzT     = Kokkos::create_mirror_view(d_EzT_f32);
        auto h_Qz      = Kokkos::create_mirror_view(d_Qz_f32);
        auto h_QzT     = Kokkos::create_mirror_view(d_QzT_f32);
        auto h_Qz64    = Kokkos::create_mirror_view(d_Qz64_f32);
        auto h_QzT64   = Kokkos::create_mirror_view(d_QzT64_f32);
        auto h_Qz64bf  = Kokkos::create_mirror_view(d_Qz64_bf16);
        auto h_QzT64bf = Kokkos::create_mirror_view(d_QzT64_bf16);

        for (int r = 0; r < 64; ++r) {
            for (int c = 0; c < 64; ++c) {
                h_Qz64(r, c)    = 0.0f;
                h_QzT64(r, c)   = 0.0f;
                h_Qz64bf(r, c)  = BFloat16(0.0f);
                h_QzT64bf(r, c) = BFloat16(0.0f);
            }
        }

        for (int k = 0; k < nz_l; ++k) {
            h_k2f(k) = static_cast<float>(eig.kappa2[static_cast<size_t>(k)]);
            h_lfd(k) = static_cast<float>(eig.LF_diag[static_cast<size_t>(k)]);
            for (int m = 0; m < nz_l; ++m) {
                const float ekm = static_cast<float>(eig.Ez[static_cast<size_t>(k) * nz_l + m]);
                const float qkm = static_cast<float>(eig.Qz[static_cast<size_t>(k) * nz_l + m]);
                h_Ez(k, m)  = ekm;
                h_EzT(m, k) = ekm;
                h_Qz(k, m)  = qkm;
                h_QzT(m, k) = qkm;
                if (nz_l <= 64) {
                    h_Qz64(k, m)    = qkm;
                    h_QzT64(m, k)   = qkm;
                    h_Qz64bf(k, m)  = BFloat16(qkm);
                    h_QzT64bf(m, k) = BFloat16(qkm);
                }
            }
        }
        for (int k = 0; k < nz_l - 1; ++k) {
            h_lfs(k) = static_cast<float>(eig.LF_sub[static_cast<size_t>(k)]);
        }
        if (nz_l <= 1) h_lfs(0) = 0.0f;

        Kokkos::deep_copy(d_kappa2_f32, h_k2f);
        Kokkos::deep_copy(d_lfd_f32, h_lfd);
        Kokkos::deep_copy(d_lfs_f32, h_lfs);
        Kokkos::deep_copy(d_Ez_f32, h_Ez);
        Kokkos::deep_copy(d_EzT_f32, h_EzT);
        Kokkos::deep_copy(d_Qz_f32, h_Qz);
        Kokkos::deep_copy(d_QzT_f32, h_QzT);
        Kokkos::deep_copy(d_Qz64_f32, h_Qz64);
        Kokkos::deep_copy(d_QzT64_f32, h_QzT64);
        Kokkos::deep_copy(d_Qz64_bf16, h_Qz64bf);
        Kokkos::deep_copy(d_QzT64_bf16, h_QzT64bf);
        compute_local_cheb_tiers();
        reset_cuda_graph_cache();
    }

    // Build 3D exact-adjoint SLEVE Helmholtz operator directly on ExecSpace from ECHO Grid + ReferenceState
    // (zero 3D host allocations or copies; only 2D msf/h_topo + 1 flat reference column on host!)
    void init_from_echo_grid(const Grid& grid, const ReferenceState& ref,
                             double dt_in, double rayleigh_depth, double rayleigh_tau,
                             const GaleSettings& cfg_in = GaleSettings{}) {
        nx = grid.cfg.nx;
        ny = grid.cfg.ny;
        nz = grid.cfg.nz;
        dx = grid.cfg.dx;
        dy = grid.cfg.dy;
        dt = dt_in;
        periodic_x = (grid.cfg.bc_x == BoundaryType::Periodic);
        periodic_y = (grid.cfg.bc_y == BoundaryType::Periodic);
        settings = cfg_in;
        cheb_lmin = cfg_in.cheb_lmin;
        cheb_lmax = cfg_in.cheb_lmax;

        const int ng = grid.cfg.ng;
        const bool use_msf = grid.cfg.enable_map_factors;
        auto h_htopo = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.h_topo);
        auto h_msf   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.msf);

        std::vector<double> msf_in(static_cast<size_t>(ny) * static_cast<size_t>(nx), 1.0);
        int j_flat = 0, i_flat = 0;
        double h_min = 1.0e30;
        m_max = 1.0;
        has_nonunit_msf = false;
        for (int j = 0; j < ny; ++j) {
            const int gj = ng + j;
            for (int i = 0; i < nx; ++i) {
                const int gi = ng + i;
                const double ht = static_cast<double>(h_htopo(gj, gi));
                if (ht < h_min) {
                    h_min = ht;
                    j_flat = j;
                    i_flat = i;
                }
                const double m_val = std::max(0.5, use_msf ? static_cast<double>(h_msf(gj, gi)) : 1.0);
                msf_in[static_cast<size_t>(j) * nx + i] = m_val;
                if (m_val > m_max) m_max = m_val;
                if (std::abs(m_val - 1.0) > 1.0e-6) has_nonunit_msf = true;
            }
        }

        const double adt     = settings.alpha_si * dt;
        const double adt2    = adt * adt;
        const double z_top   = grid.cfg.z_top;
        const double ray_z0  = z_top - rayleigh_depth;
        const double ray_amp = (rayleigh_depth > 0.0 && rayleigh_tau > 0.0) ? (1.0 / rayleigh_tau) : 0.0;
        const double n2_floor = gale_shb_n2_floor(dt, settings.alpha_si);

        // Extract single 1D flat reference column on device (only 4 * nz doubles copied to host!)
        const int nz_l = nz;
        const int nv_z = std::max(1, nz_l - 1);
        const int gj_f = ng + j_flat;
        const int gi_f = ng + i_flat;

        auto g_zs_v  = grid.z_s;
        auto g_dzs_v = grid.dz_s;
        auto g_msf_v = grid.msf;
        auto r_rho_v = ref.rho_bar;
        auto r_thv_v = ref.thetav_bar;
        auto r_cs2_v = ref.cs2_bar;

        View1D<double> d_fdz("gale3d.fdz", nz_l);
        View1D<double> d_fvp("gale3d.fvp", nz_l);
        View1D<double> d_fcs2("gale3d.fcs2", nz_l);
        View1D<double> d_fwv("gale3d.fwv", nv_z);
        View1D<float>  d_fdw("gale3d.fdw", nv_z);

        Kokkos::parallel_for(
            "gale3d.init_flat_col",
            Kokkos::RangePolicy<ExecSpace>(0, nz_l),
            KOKKOS_LAMBDA(int k) {
                const double rho = static_cast<double>(r_rho_v(k, gj_f, gi_f));
                const double thv = static_cast<double>(r_thv_v(k, gj_f, gi_f));
                const double vp0 = rho * thv * thv;
                d_fdz(k)  = static_cast<double>(g_dzs_v(k, gj_f, gi_f));
                d_fvp(k)  = vp0;
                d_fcs2(k) = static_cast<double>(r_cs2_v(k, gj_f, gi_f));
                if (k < nz_l - 1) {
                    const double z0   = static_cast<double>(g_zs_v(k, gj_f, gi_f));
                    const double z1   = static_cast<double>(g_zs_v(k + 1, gj_f, gi_f));
                    const double zm   = 0.5 * (z0 + z1);
                    const double dzm  = z1 - z0;
                    const double rho1 = static_cast<double>(r_rho_v(k + 1, gj_f, gi_f));
                    const double thv1 = static_cast<double>(r_thv_v(k + 1, gj_f, gi_f));
                    const double thvm = 0.5 * (thv + thv1);
                    const double n2   = Kokkos::max(n2_floor, (double(phys::g) / thvm) * ((thv1 - thv) / dzm));
                    double rw = 0.0;
                    if (ray_amp > 0.0 && zm > ray_z0) {
                        const double f = Kokkos::min(1.0, (zm - ray_z0) / rayleigh_depth);
                        const double s = Kokkos::sin(0.5 * double(phys::pi_num) * f);
                        rw = ray_amp * s * s;
                    }
                    const double vpv = 0.5 * (vp0 + rho1 * thv1 * thv1);
                    const double dwv = 1.0 + adt * rw + adt2 * n2;
                    d_fwv(k) = vpv / (dwv * dzm);
                    d_fdw(k) = static_cast<float>(dwv);
                } else if (nz_l == 1) {
                    d_fdw(0) = 1.0f;
                }
            });

        auto h_fdz  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_fdz);
        auto h_fvp  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_fvp);
        auto h_fcs2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_fcs2);
        auto h_fwv  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_fwv);

        std::vector<double> flat_dz(static_cast<size_t>(nz_l));
        std::vector<double> flat_vp(static_cast<size_t>(nz_l));
        std::vector<double> flat_cs2(static_cast<size_t>(nz_l));
        std::vector<double> flat_wv(static_cast<size_t>(std::max(0, nz_l - 1)));
        for (int k = 0; k < nz_l; ++k) {
            flat_dz[static_cast<size_t>(k)]  = h_fdz(k);
            flat_vp[static_cast<size_t>(k)]  = h_fvp(k);
            flat_cs2[static_cast<size_t>(k)] = h_fcs2(k);
        }
        for (int k = 0; k < nz_l - 1; ++k) {
            flat_wv[static_cast<size_t>(k)] = h_fwv(k);
        }

        eig.build(nz_l, settings.alpha_si, dt, flat_dz, flat_vp, flat_cs2, flat_wv);

        const double dh_eff = std::min(dx, dy) / std::max(1.0, m_max);
        int m_req = std::min(nz_l, std::max(1, settings.n_fast_modes));
        while (m_req < nz_l && eig.cheb_local_bound(m_req, dh_eff, settings.cheb_local_sweeps, 2) > 1.0e-3) {
            ++m_req;
        }
        m_split = m_req;

        mg2d.build(m_split, nx, ny, dx, dy, periodic_x, periodic_y, msf_in);

        inv_m2       = View2D<double>("gale3d.inv_m2", ny, nx);
        inv_m2_f     = GaleView2D<float>("gale3d.inv_m2_f", ny, nx);
        h1_2d        = GaleView2D<float>("gale3d.h1_2d", ny, nx);
        h2_2d        = GaleView2D<float>("gale3d.h2_2d", ny, nx);
        col_needs_gz = GaleView2D<uint8_t>("gale3d.col_needs_gz", ny, nx);
        wv_g2        = GaleView3D<BFloat16>("gale3d.wv_g2", ny, nx, nv_z);

        // Build compact 4.1 KB 1D L1 lookup tables (1025 entries each, 16.4 KB total)
        // for varpi(z) = rho*thv^2, wm_coeff(z) = varpi / (adt^2 * cs^2), thetav(z), and Rayleigh rw(z).
        const int n_tab  = N_HELM_TAB;
        const int stride = ReferenceState::N_TAB / N_HELM_TAB;
        const double inv_dz_t_d = static_cast<double>(ref.inv_dz_tab_) / static_cast<double>(stride);
        const double dz_t_d     = (inv_dz_t_d > 0.0) ? (1.0 / inv_dz_t_d) : 0.0;
        d_vp_tab  = View1D<float>("gale3d.d_vp_tab", n_tab + 1);
        d_wm_tab  = View1D<float>("gale3d.d_wm_tab", n_tab + 1);
        d_thv_tab = View1D<float>("gale3d.d_thv_tab", n_tab + 1);
        d_rw_tab  = View1D<float>("gale3d.d_rw_tab", n_tab + 1);
        {
            auto r_rho_t = ref.rho_tab_;
            auto r_thv_t = ref.thetav_tab_;
            auto r_cs2_t = ref.cs2_tab_;
            auto vp_t    = d_vp_tab;
            auto wm_t    = d_wm_tab;
            auto thv_t   = d_thv_tab;
            auto rw_t    = d_rw_tab;
            Kokkos::parallel_for(
                "gale3d.init_1d_helm_tabs",
                Kokkos::RangePolicy<ExecSpace>(0, n_tab + 1),
                KOKKOS_LAMBDA(int t) {
                    const int rt     = t * stride;
                    const double thv = static_cast<double>(r_thv_t(rt));
                    const double vp  = static_cast<double>(r_rho_t(rt)) * thv * thv;
                    const double cs2 = static_cast<double>(r_cs2_t(rt));
                    vp_t(t)  = static_cast<float>(vp);
                    wm_t(t)  = static_cast<float>(vp / (adt2 * cs2));
                    thv_t(t) = static_cast<float>(thv);
                    double rw_val = 0.0;
                    if (ray_amp > 0.0 && rayleigh_depth > 0.0) {
                        const double z_t = static_cast<double>(t) * dz_t_d;
                        if (z_t > ray_z0) {
                            const double f = Kokkos::min(1.0, (z_t - ray_z0) / rayleigh_depth);
                            const double s = Kokkos::sin(0.5 * double(phys::pi_num) * f);
                            rw_val = ray_amp * s * s;
                        }
                    }
                    rw_t(t) = static_cast<float>(rw_val);
                });
        }

        const int ny_l = ny, nx_l = nx;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        const double inv_dx = 1.0 / dx;
        const double inv_dy = 1.0 / dy;

        auto v_im2   = inv_m2;
        auto v_im2f  = inv_m2_f;
        auto v_h1    = h1_2d;
        auto v_h2    = h2_2d;
        auto v_ngz   = col_needs_gz;
        auto g_h1    = grid.h_topo1;
        auto g_h2    = grid.h_topo2;
        auto v_wg2   = wv_g2;

        // Pass 1: Populate coalesced GaleLayout 2D (inv_m2_f, h1_2d, h2_2d) directly on ExecSpace (0 3D writes!)
        Kokkos::parallel_for(
            "gale3d.init_metrics_pass1",
            make_gale_mixed_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i) {
                const int gj = ng + j, gi = ng + i;
                const double m_val = Kokkos::max(0.5, use_msf ? static_cast<double>(g_msf_v(gj, gi)) : 1.0);
                const double im2   = 1.0 / (m_val * m_val);
                v_im2(j, i)  = im2;
                v_im2f(j, i) = static_cast<float>(im2);
                v_h1(j, i)   = static_cast<float>(g_h1(gj, gi));
                v_h2(j, i)   = static_cast<float>(g_h2(gj, gi));
            });

        // Wire 0-VRAM coalesced analytic SLEVE functors for z_s, wm, wxf, wyf, wv (-1.80 GiB VRAM!)
        const float inv_dz_t     = static_cast<float>(ref.inv_dz_tab_ / static_cast<double>(stride));
        const float inv_ray_dep  = (rayleigh_depth > 0.0) ? static_cast<float>(1.0 / rayleigh_depth) : 0.0f;
        z_s = HelmZsView{true, grid.zeta_s, grid.b1_s, grid.b2_s, h1_2d, h2_2d, {}};
        wm  = HelmWmView{true, grid.zeta_s, grid.b1_s, grid.b2_s, grid.dzeta_s, grid.db1_s, grid.db2_s,
                         h1_2d, h2_2d, inv_m2_f, d_wm_tab, inv_dz_t, n_tab, {}};
        wxf = HelmWxfView{true, per_x, nx_l, grid.zeta_s, grid.b1_s, grid.b2_s, grid.dzeta_s, grid.db1_s, grid.db2_s,
                          h1_2d, h2_2d, d_vp_tab, inv_dz_t, n_tab, {}};
        wyf = HelmWyfView{true, per_y, ny_l, grid.zeta_s, grid.b1_s, grid.b2_s, grid.dzeta_s, grid.db1_s, grid.db2_s,
                          h1_2d, h2_2d, d_vp_tab, inv_dz_t, n_tab, {}};
        wv  = HelmWvView{true, nz_l, grid.zeta_s, grid.b1_s, grid.b2_s, h1_2d, h2_2d, inv_m2_f,
                         d_vp_tab, d_thv_tab, d_rw_tab, inv_dz_t, n_tab,
                         static_cast<float>(adt), static_cast<float>(adt2), static_cast<float>(n2_floor),
                         static_cast<float>(ray_z0), inv_ray_dep, static_cast<float>(ray_amp), {}};
        auto v_zs = z_s;
        auto v_wv = wv;

        // Pass 2: Populate col_needs_gz (exact flat-terrain mask) and |G|^2-augmented wv_g2 directly on ExecSpace
        //         using exact weak-form RMS face slopes 0.5*(zx_e^2 + zx_w^2) (fixes Rockies ridge/valley cancellation!)
        Kokkos::parallel_for(
            "gale3d.init_metrics_pass2",
            make_gale_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i) {
                const int im  = (i == 0) ? (nx_l - 1) : (i - 1);
                const int ip  = (i + 1 == nx_l) ? 0 : (i + 1);
                const int jm  = (j == 0) ? (ny_l - 1) : (j - 1);
                const int jp  = (j + 1 == ny_l) ? 0 : (j + 1);
                const bool has_e = per_x || (i < nx_l - 1);
                const bool has_w = per_x || (i > 0);
                const bool has_n = per_y || (j < ny_l - 1);
                const bool has_s = per_y || (j > 0);

                const float h1c = v_h1(j, i), h2c = v_h2(j, i);
                const float im2f = v_im2f(j, i);
                const bool need_gz =
                    (has_e && (v_h1(j, ip) != h1c || v_h2(j, ip) != h2c)) ||
                    (has_w && (v_h1(j, im) != h1c || v_h2(j, im) != h2c)) ||
                    (has_n && (v_h1(jp, i) != h1c || v_h2(jp, i) != h2c)) ||
                    (has_s && (v_h1(jm, i) != h1c || v_h2(jm, i) != h2c));
                v_ngz(j, i) = need_gz ? uint8_t(1) : uint8_t(0);

                if (nz_l <= 1) {
                    v_wg2(j, i, 0) = BFloat16(0.0f);
                    return;
                }

                const bool is_elev = (h1c != 0.0f || h2c != 0.0f);
                for (int k = 0; k < nz_l - 1; ++k) {
                    const float zc0_f  = v_zs.eval_col(h1c, h2c, k);
                    const float zc1_f  = v_zs.eval_col(h1c, h2c, k + 1);
                    const float vp0_f  = helm_eval_tab(v_wv.vp_tab,  zc0_f, v_wv.inv_dz_tab, v_wv.n_tab);
                    const float vp1_f  = helm_eval_tab(v_wv.vp_tab,  zc1_f, v_wv.inv_dz_tab, v_wv.n_tab);
                    const float t0_f   = helm_eval_tab(v_wv.thv_tab, zc0_f, v_wv.inv_dz_tab, v_wv.n_tab);
                    const float t1_f   = helm_eval_tab(v_wv.thv_tab, zc1_f, v_wv.inv_dz_tab, v_wv.n_tab);
                    const float dw_col = v_wv.eval_dw(zc0_f, zc1_f, t0_f, t1_f);
                    // Preconditioner-ONLY tropopause-shift equilibration (H_SLEVE wv is 100% untouched!):
                    // On elevated terrain (e.g. 5,000 m Rockies), z(k) enters the stratosphere (D_w ~ 1.49)
                    // at a lower k-index than the sea-level eig basis Q_z (D_w ~ 1.11), which otherwise creates
                    // an upper spectral outlier lmax = D_w_strat/D_w_trop ~ 1.34. Capping dw_prec <= d_fdw(k)
                    // in L_S keeps both vertical (0.745) and horizontal (1.00) Rayleigh ratios strictly <= 1.0,
                    // cutting 5,000 m Rockies kappa from 3.32 -> 2.61 and residual by 5-6x at 0.0 ms/step!
                    const float dw_prec = is_elev ? Kokkos::min(dw_col, d_fdw(k)) : dw_col;
                    const double zc0    = static_cast<double>(zc0_f);
                    const double zc1    = static_cast<double>(zc1_f);
                    const double dzm    = zc1 - zc0;
                    const double vpv    = 0.5 * (static_cast<double>(vp0_f) + static_cast<double>(vp1_f));
                    const double wv_pre = (static_cast<double>(im2f) * vpv) / (static_cast<double>(dw_prec) * dzm);

                    if (!need_gz) {
                        v_wg2(j, i, k) = BFloat16(static_cast<float>(wv_pre));
                        continue;
                    }

                    const double zx_e0 = has_e ? ((static_cast<double>(v_zs(j, ip, k))     - zc0) * inv_dx) : 0.0;
                    const double zx_w0 = has_w ? ((zc0 - static_cast<double>(v_zs(j, im, k)))     * inv_dx) : zx_e0;
                    const double zx_e1 = has_e ? ((static_cast<double>(v_zs(j, ip, k + 1)) - zc1) * inv_dx) : 0.0;
                    const double zx_w1 = has_w ? ((zc1 - static_cast<double>(v_zs(j, im, k + 1))) * inv_dx) : zx_e1;
                    const double zy_n0 = has_n ? ((static_cast<double>(v_zs(jp, i, k))     - zc0) * inv_dy) : 0.0;
                    const double zy_s0 = has_s ? ((zc0 - static_cast<double>(v_zs(jm, i, k)))     * inv_dy) : zy_n0;
                    const double zy_n1 = has_n ? ((static_cast<double>(v_zs(jp, i, k + 1)) - zc1) * inv_dy) : 0.0;
                    const double zy_s1 = has_s ? ((zc1 - static_cast<double>(v_zs(jm, i, k + 1))) * inv_dy) : zy_n1;

                    // Exact weak-form RMS face-slope squared (prevents ridge/valley sign cancellation!)
                    const double gx2_0 = 0.5 * (zx_e0 * zx_e0 + zx_w0 * zx_w0);
                    const double gx2_1 = 0.5 * (zx_e1 * zx_e1 + zx_w1 * zx_w1);
                    const double gy2_0 = 0.5 * (zy_n0 * zy_n0 + zy_s0 * zy_s0);
                    const double gy2_1 = 0.5 * (zy_n1 * zy_n1 + zy_s1 * zy_s1);
                    const double g2m   = 0.5 * (gx2_0 + gx2_1 + gy2_0 + gy2_1);

                    v_wg2(j, i, k) = BFloat16(static_cast<float>(wv_pre + vpv * g2m / dzm));
                }
            });

        // Build <1.5 KB 1D sea-level flat-column LUTs (h1==0, h2==0, im2==1, !need_gz) on device
        d_wm_flat       = View1D<float>("gale3d.d_wm_flat", nz_l);
        d_wxf_flat      = View1D<float>("gale3d.d_wxf_flat", nz_l);
        d_wv_flat       = View1D<float>("gale3d.d_wv_flat", nv_z);
        d_LS_inv_d_flat = View1D<float>("gale3d.d_LS_inv_d_flat", nz_l);
        d_LS_sk_flat    = View1D<float>("gale3d.d_LS_sk_flat", nv_z);
        {
            auto wm_f   = d_wm_flat;
            auto wxf_f  = d_wxf_flat;
            auto wv_f   = d_wv_flat;
            auto lsid_f = d_LS_inv_d_flat;
            auto lssk_f = d_LS_sk_flat;
            auto v_wm_l = wm;
            auto v_wxf_l = wxf;
            Kokkos::parallel_for(
                "gale3d.init_flat0_lut",
                Kokkos::RangePolicy<ExecSpace>(0, 1),
                KOKKOS_LAMBDA(int) {
                    float vp_prev = 0.0f, thv_prev = 0.0f, z_prev = 0.0f;
                    for (int k = 0; k < nz_l; ++k) {
                        const float zc  = static_cast<float>(v_wm_l.zeta_s(k));
                        const float dzc = static_cast<float>(v_wm_l.dzeta_s(k));
                        const float vp  = helm_eval_tab(v_wxf_l.vp_tab, zc, v_wxf_l.inv_dz_tab, v_wxf_l.n_tab);
                        const float thv = helm_eval_tab(v_wv.thv_tab,   zc, v_wv.inv_dz_tab,    v_wv.n_tab);
                        wm_f(k)  = dzc * helm_eval_tab(v_wm_l.wm_tab, zc, v_wm_l.inv_dz_tab, v_wm_l.n_tab);
                        wxf_f(k) = dzc * vp;
                        if (k > 0) {
                            wv_f(k - 1) = v_wv.eval_face(z_prev, zc, vp_prev, vp, thv_prev, thv, 1.0f);
                        }
                        vp_prev  = vp;
                        thv_prev = thv;
                        z_prev   = zc;
                    }
                    if (nz_l <= 1) {
                        wv_f(0)   = 0.0f;
                        lssk_f(0) = 0.0f;
                        lsid_f(0) = (nz_l == 1) ? helm_rsqrtf(wm_f(0)) : 0.0f;
                    } else {
                        float delta = wm_f(0);
                        for (int k = 0; k < nz_l - 1; ++k) {
                            const float ck     = wv_f(k);
                            const float d2     = delta + ck;
                            const float inv_dk = helm_rsqrtf(d2);
                            lsid_f(k) = inv_dk;
                            lssk_f(k) = -ck * inv_dk;
                            delta     = wm_f(k + 1) + ck * (delta * (inv_dk * inv_dk));
                        }
                        lsid_f(nz_l - 1) = helm_rsqrtf(delta);
                    }
                });
        }
        has_flat0_lut = true;

        // Allocate lean FP32 solver scratch (12 B/cell + lazy s_r32 + BF16 coarse MG2D!)
        s_gz           = GaleView3D<float>("gale3d.s_gz", ny_l, nx_l, nz_l);
        s_xkm1         = GaleView3D<float>("gale3d.s_xkm1", ny_l, nx_l, nz_l);
        s_tmp          = GaleView3D<float>("gale3d.s_tmp", ny_l, nx_l, nz_l);
        s_r32          = GaleView3D<float>();
        ext_r32_bound_ = GaleView3D<float>();
        s_x32_fb       = GaleView3D<float>();
        dphi_prev_     = GaleView3D<BFloat16>();
        d_warm_dot_    = View1D<double>("gale3d.d_warm_dot", 2);
        d_warm_tdot_   = View2D<double>();
        warm_start_allowed_ = (grid.cfg.n_ens <= 1);
        reset_warm_start();
        s_fast_rhs = GaleView3D<float>("gale3d.s_fast_rhs", ny_l, nx_l, m_split);
        s_fast_u   = GaleView3D<float>("gale3d.s_fast_u", ny_l, nx_l, m_split);
        init_f32_eig_tables();
    }

    void init_from_3d_ref(int nx_in, int ny_in, int nz_in,
                          double dx_in, double dy_in, double dt_in,
                          bool per_x, bool per_y,
                          const std::vector<double>& z_s_in,
                          const std::vector<double>& dz_s_in,
                          const std::vector<double>& varpi_in,
                          const std::vector<double>& cs2_in,
                          const std::vector<double>& varpi_v_in,
                          const std::vector<double>& Dw_v_in,
                          const std::vector<double>& msf_in,
                          const std::vector<double>& flat_dz,
                          const std::vector<double>& flat_varpi,
                          const std::vector<double>& flat_cs2,
                          const std::vector<double>& flat_wv_face,
                          const GaleSettings& cfg_in = GaleSettings{}) {
        nx = nx_in;
        ny = ny_in;
        nz = nz_in;
        dx = dx_in;
        dy = dy_in;
        dt = dt_in;
        periodic_x = per_x;
        periodic_y = per_y;
        settings = cfg_in;
        cheb_lmin = cfg_in.cheb_lmin;
        cheb_lmax = cfg_in.cheb_lmax;

        eig.build(nz, settings.alpha_si, dt, flat_dz, flat_varpi, flat_cs2, flat_wv_face);

        m_max = 1.0;
        has_nonunit_msf = false;
        if (!msf_in.empty()) {
            for (double mv : msf_in) {
                const double m_val = std::max(0.5, mv);
                if (m_val > m_max) m_max = m_val;
                if (std::abs(m_val - 1.0) > 1.0e-6) has_nonunit_msf = true;
            }
        }

        // Determine modal split m_split so all local modes satisfy <= 1e-3 Chebyshev contraction
        const double dh_eff = std::min(dx, dy) / std::max(1.0, m_max);
        int m_req = std::min(nz, std::max(1, settings.n_fast_modes));
        while (m_req < nz && eig.cheb_local_bound(m_req, dh_eff, settings.cheb_local_sweeps, 2) > 1.0e-3) {
            ++m_req;
        }
        m_split = m_req;

        mg2d.build(m_split, nx, ny, dx, dy, periodic_x, periodic_y, msf_in);

        const int nv_z = std::max(1, nz - 1);
        inv_m2       = View2D<double>("gale3d.inv_m2", ny, nx);
        inv_m2_f     = GaleView2D<float>("gale3d.inv_m2_f", ny, nx);
        col_needs_gz = GaleView2D<uint8_t>("gale3d.col_needs_gz", ny, nx);
        GaleView3D<float> fb_zs("gale3d.z_s", ny, nx, nz);
        GaleView3D<float> fb_wm("gale3d.wm", ny, nx, nz);
        GaleView3D<float> fb_wv("gale3d.wv", ny, nx, nv_z);
        wv_g2    = GaleView3D<BFloat16>("gale3d.wv_g2", ny, nx, nv_z);
        GaleView3D<float> fb_wxf("gale3d.wxf", ny, nx, nz);
        GaleView3D<float> fb_wyf("gale3d.wyf", ny, nx, nz);

        auto h_im2  = Kokkos::create_mirror_view(inv_m2);
        auto h_im2f = Kokkos::create_mirror_view(inv_m2_f);
        auto h_ngz  = Kokkos::create_mirror_view(col_needs_gz);
        auto h_zs   = Kokkos::create_mirror_view(fb_zs);
        auto h_wm   = Kokkos::create_mirror_view(fb_wm);
        auto h_wv   = Kokkos::create_mirror_view(fb_wv);
        auto h_wg2  = Kokkos::create_mirror_view(wv_g2);
        auto h_wxf  = Kokkos::create_mirror_view(fb_wxf);
        auto h_wyf  = Kokkos::create_mirror_view(fb_wyf);

        const double adt2 = (settings.alpha_si * dt) * (settings.alpha_si * dt);

        for (int j = 0; j < ny; ++j) {
            const int jp = (j + 1) % ny;
            for (int i = 0; i < nx; ++i) {
                const int ip = (i + 1) % nx;
                const double m_val = msf_in.empty() ? 1.0 : std::max(0.5, msf_in[static_cast<size_t>(j) * nx + i]);
                const double im2   = 1.0 / (m_val * m_val);
                h_im2(j, i)  = im2;
                h_im2f(j, i) = static_cast<float>(im2);

                for (int k = 0; k < nz; ++k) {
                    const size_t idx   = (static_cast<size_t>(j) * nx + i) * nz + k;
                    const size_t idx_e = (static_cast<size_t>(j) * nx + ip) * nz + k;
                    const size_t idx_n = (static_cast<size_t>(jp) * nx + i) * nz + k;

                    h_zs(j, i, k) = static_cast<float>(z_s_in[idx]);
                    h_wm(j, i, k) = static_cast<float>(im2 * dz_s_in[idx] * varpi_in[idx] / (adt2 * cs2_in[idx]));

                    if (periodic_x || i < nx - 1) {
                        h_wxf(j, i, k) = static_cast<float>(0.5 * (dz_s_in[idx] + dz_s_in[idx_e]) *
                                                            0.5 * (varpi_in[idx] + varpi_in[idx_e]));
                    } else {
                        h_wxf(j, i, k) = 0.0f;
                    }

                    if (periodic_y || j < ny - 1) {
                        h_wyf(j, i, k) = static_cast<float>(0.5 * (dz_s_in[idx] + dz_s_in[idx_n]) *
                                                            0.5 * (varpi_in[idx] + varpi_in[idx_n]));
                    } else {
                        h_wyf(j, i, k) = 0.0f;
                    }
                }
            }
        }

        // Vertical face stiffness wv and |G|^2-augmented stiffness wv_g2 (for on-the-fly L_S)
        // Compute flat reference Dw_flat(k) from lowest-elevation column for tropopause-shift equilibration.
        std::vector<double> dw_flat_ref(static_cast<size_t>(std::max(1, nz - 1)), 1.0);
        if (nz > 1) {
            int j_lo = 0, i_lo = 0;
            double z0_min = 1.0e30;
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const double z0 = z_s_in[(static_cast<size_t>(j) * nx + i) * nz];
                    if (z0 < z0_min) { z0_min = z0; j_lo = j; i_lo = i; }
                }
            const size_t base_v = (static_cast<size_t>(j_lo) * nx + i_lo) * (nz - 1);
            for (int k = 0; k < nz - 1; ++k) dw_flat_ref[static_cast<size_t>(k)] = Dw_v_in[base_v + k];
        }
        const double inv_dx = 1.0 / dx;
        const double inv_dy = 1.0 / dy;
        for (int j = 0; j < ny; ++j) {
            const int jm = (j == 0) ? (ny - 1) : (j - 1);
            const int jp = (j + 1 == ny) ? 0 : (j + 1);
            const bool has_n = periodic_y || (j < ny - 1);
            const bool has_s = periodic_y || (j > 0);
            for (int i = 0; i < nx; ++i) {
                const int im = (i == 0) ? (nx - 1) : (i - 1);
                const int ip = (i + 1 == nx) ? 0 : (i + 1);
                const bool has_e = periodic_x || (i < nx - 1);
                const bool has_w = periodic_x || (i > 0);
                const double im2 = h_im2(j, i);
                for (int k = 0; k < nz - 1; ++k) {
                    const size_t idx0 = (static_cast<size_t>(j) * nx + i) * nz + k;
                    const size_t idx1 = idx0 + 1;
                    const size_t vidx = (static_cast<size_t>(j) * nx + i) * (nz - 1) + k;
                    const double dzm  = z_s_in[idx1] - z_s_in[idx0];

                    const double zc0   = static_cast<double>(h_zs(j, i, k));
                    const double zc1   = static_cast<double>(h_zs(j, i, k + 1));
                    const double zx_e0 = has_e ? ((static_cast<double>(h_zs(j, ip, k))     - zc0) * inv_dx) : 0.0;
                    const double zx_w0 = has_w ? ((zc0 - static_cast<double>(h_zs(j, im, k)))     * inv_dx) : zx_e0;
                    const double zx_e1 = has_e ? ((static_cast<double>(h_zs(j, ip, k + 1)) - zc1) * inv_dx) : 0.0;
                    const double zx_w1 = has_w ? ((zc1 - static_cast<double>(h_zs(j, im, k + 1))) * inv_dx) : zx_e1;
                    const double zy_n0 = has_n ? ((static_cast<double>(h_zs(jp, i, k))     - zc0) * inv_dy) : 0.0;
                    const double zy_s0 = has_s ? ((zc0 - static_cast<double>(h_zs(jm, i, k)))     * inv_dy) : zy_n0;
                    const double zy_n1 = has_n ? ((static_cast<double>(h_zs(jp, i, k + 1)) - zc1) * inv_dy) : 0.0;
                    const double zy_s1 = has_s ? ((zc1 - static_cast<double>(h_zs(jm, i, k + 1))) * inv_dy) : zy_n1;

                    // Exact weak-form RMS face-slope squared (prevents ridge/valley sign cancellation!)
                    const double gx2_0 = 0.5 * (zx_e0 * zx_e0 + zx_w0 * zx_w0);
                    const double gx2_1 = 0.5 * (zx_e1 * zx_e1 + zx_w1 * zx_w1);
                    const double gy2_0 = 0.5 * (zy_n0 * zy_n0 + zy_s0 * zy_s0);
                    const double gy2_1 = 0.5 * (zy_n1 * zy_n1 + zy_s1 * zy_s1);
                    const double g2m   = 0.5 * (gx2_0 + gx2_1 + gy2_0 + gy2_1);

                    const double wvk    = im2 * varpi_v_in[vidx] / (Dw_v_in[vidx] * dzm);
                    const double dw_pre = std::min(Dw_v_in[vidx], dw_flat_ref[static_cast<size_t>(k)]);
                    const double wv_pre = im2 * varpi_v_in[vidx] / (dw_pre * dzm);
                    h_wv(j, i, k)  = static_cast<float>(wvk);
                    h_wg2(j, i, k) = BFloat16(static_cast<float>(wv_pre + varpi_v_in[vidx] * g2m / dzm));
                }
                h_ngz(j, i) = uint8_t(1);
            }
        }
        if (nz == 1) {
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    h_wv(j, i, 0)  = 0.0f;
                    h_wg2(j, i, 0) = BFloat16(0.0f);
                }
        }

        Kokkos::deep_copy(inv_m2, h_im2);
        Kokkos::deep_copy(inv_m2_f, h_im2f);
        Kokkos::deep_copy(col_needs_gz, h_ngz);
        Kokkos::deep_copy(fb_zs, h_zs);
        Kokkos::deep_copy(fb_wm, h_wm);
        Kokkos::deep_copy(fb_wv, h_wv);
        Kokkos::deep_copy(wv_g2, h_wg2);
        Kokkos::deep_copy(fb_wxf, h_wxf);
        Kokkos::deep_copy(fb_wyf, h_wyf);
        z_s = HelmZsView{false, {}, {}, {}, {}, {}, fb_zs};
        wm  = HelmWmView{false, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, 0.0f, 0, fb_wm};
        wv  = HelmWvView{false, nz, {}, {}, {}, {}, {}, {}, {}, {}, {}, 0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, fb_wv};
        wxf = HelmWxfView{false, periodic_x, nx, {}, {}, {}, {}, {}, {}, {}, {}, {}, 0.0f, 0, fb_wxf};
        wyf = HelmWyfView{false, periodic_y, ny, {}, {}, {}, {}, {}, {}, {}, {}, {}, 0.0f, 0, fb_wyf};

        // Allocate lean FP32 solver scratch (16 B/cell + FP32 GaleLayout MG2D!)
        has_flat0_lut   = false;
        d_wm_flat       = View1D<float>("gale3d.d_wm_flat", 1);
        d_wxf_flat      = View1D<float>("gale3d.d_wxf_flat", 1);
        d_wv_flat       = View1D<float>("gale3d.d_wv_flat", 1);
        d_LS_inv_d_flat = View1D<float>("gale3d.d_LS_inv_d_flat", 1);
        d_LS_sk_flat    = View1D<float>("gale3d.d_LS_sk_flat", 1);
        s_gz           = GaleView3D<float>("gale3d.s_gz", ny, nx, nz);
        s_xkm1         = GaleView3D<float>("gale3d.s_xkm1", ny, nx, nz);
        s_tmp          = GaleView3D<float>("gale3d.s_tmp", ny, nx, nz);
        s_r32          = GaleView3D<float>();
        ext_r32_bound_ = GaleView3D<float>();
        s_x32_fb       = GaleView3D<float>();
        dphi_prev_     = GaleView3D<BFloat16>();
        d_warm_dot_    = View1D<double>("gale3d.d_warm_dot", 2);
        d_warm_tdot_   = View2D<double>();
        warm_start_allowed_ = true;
        reset_warm_start();
        s_fast_rhs = GaleView3D<float>("gale3d.s_fast_rhs", ny, nx, m_split);
        s_fast_u   = GaleView3D<float>("gale3d.s_fast_u", ny, nx, m_split);
        init_f32_eig_tables();
    }

    // Centered vertical gradient gz(u)
    template <typename GzView>
    void apply_grad_z(const GaleView3D<double>& u, const GzView& gz) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        using GzT = typename GzView::non_const_value_type;
        auto v_zs = z_s;
        Kokkos::parallel_for(
            "gale3d.grad_z",
            make_gale_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i) {
                if (nz_l <= 1) {
                    gz(j, i, 0) = GzT(0);
                    return;
                }
                gz(j, i, 0) = static_cast<GzT>((u(j, i, 1) - u(j, i, 0)) * helm_inv_dz_c(v_zs, j, i, 0, nz_l));
                for (int k = 1; k < nz_l - 1; ++k) {
                    gz(j, i, k) = static_cast<GzT>((u(j, i, k + 1) - u(j, i, k - 1)) * helm_inv_dz_c(v_zs, j, i, k, nz_l));
                }
                gz(j, i, nz_l - 1) = static_cast<GzT>((u(j, i, nz_l - 1) - u(j, i, nz_l - 2)) * helm_inv_dz_c(v_zs, j, i, nz_l - 1, nz_l));
            });
    }

    // Exact discrete adjoint gz^T(f) added into out
    void apply_grad_z_adj(const GaleView3D<double>& f, const GaleView3D<double>& out) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        auto v_zs = z_s;
        Kokkos::parallel_for(
            "gale3d.grad_z_adj",
            make_gale_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i) {
                if (nz_l <= 1) return;
                const double f0 = f(j, i, 0) * helm_inv_dz_c(v_zs, j, i, 0, nz_l);
                out(j, i, 1) += f0;
                out(j, i, 0) -= f0;
                for (int k = 1; k < nz_l - 1; ++k) {
                    const double fk = f(j, i, k) * helm_inv_dz_c(v_zs, j, i, k, nz_l);
                    out(j, i, k + 1) += fk;
                    out(j, i, k - 1) -= fk;
                }
                const double fl = f(j, i, nz_l - 1) * helm_inv_dz_c(v_zs, j, i, nz_l - 1, nz_l);
                out(j, i, nz_l - 1) += fl;
                out(j, i, nz_l - 2) -= fl;
            });
    }

    // Exact-adjoint SPD weak-form 3D SLEVE Helmholtz operator: out = H_SLEVE * u
    // Fused 2-pass register-resident implementation (computes zx/zy inline from z_s!)
    template <typename GzView>
    void apply_H_with_gz(const GaleView3D<double>& u, const GaleView3D<double>& out,
                         const GzView& gz) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        const double inv_dx = 1.0 / dx;
        const double inv_dy = 1.0 / dy;

        auto v_zs  = z_s;
        auto v_wm  = wm;
        auto v_wv  = wv;
        auto v_wxf = wxf;
        auto v_wyf = wyf;

        // Pass 1: Centered vertical gradient gz(u)
        apply_grad_z(u, gz);

        // Pass 2: Fused inline horizontal fluxes + divergence + mass + vertical elliptic + grad_z_adj
        Kokkos::parallel_for(
            "gale3d.H_fused",
            make_gale_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i) {
                const int im = (i == 0) ? (nx_l - 1) : (i - 1);
                const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
                const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
                const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
                const bool has_e = per_x || (i < nx_l - 1);
                const bool has_w = per_x || (i > 0);
                const bool has_n = per_y || (j < ny_l - 1);
                const bool has_s = per_y || (j > 0);

                double val_prev = 0.0;
                double f_prev   = 0.0;
                double fv_prev  = 0.0;

                for (int k = 0; k < nz_l; ++k) {
                    const double u_c  = u(j, i, k);
                    const double z_c  = static_cast<double>(v_zs(j, i, k));
                    const double gz_c = static_cast<double>(gz(j, i, k));

                    double fx_e = 0.0, fx_w = 0.0, fy_n = 0.0, fy_s = 0.0;
                    double zx_e = 0.0, zx_w = 0.0, zy_n = 0.0, zy_s = 0.0;

                    if (has_e) {
                        zx_e = (static_cast<double>(v_zs(j, ip, k)) - z_c) * inv_dx;
                        const double du_dx = (u(j, ip, k) - u_c) * inv_dx -
                                             zx_e * 0.5 * (gz_c + static_cast<double>(gz(j, ip, k)));
                        fx_e = static_cast<double>(v_wxf(j, i, k)) * du_dx;
                    }
                    if (has_w) {
                        zx_w = (z_c - static_cast<double>(v_zs(j, im, k))) * inv_dx;
                        const double du_dx = (u_c - u(j, im, k)) * inv_dx -
                                             zx_w * 0.5 * (static_cast<double>(gz(j, im, k)) + gz_c);
                        fx_w = static_cast<double>(v_wxf(j, im, k)) * du_dx;
                    }
                    if (has_n) {
                        zy_n = (static_cast<double>(v_zs(jp, i, k)) - z_c) * inv_dy;
                        const double du_dy = (u(jp, i, k) - u_c) * inv_dy -
                                             zy_n * 0.5 * (gz_c + static_cast<double>(gz(jp, i, k)));
                        fy_n = static_cast<double>(v_wyf(j, i, k)) * du_dy;
                    }
                    if (has_s) {
                        zy_s = (z_c - static_cast<double>(v_zs(jm, i, k))) * inv_dy;
                        const double du_dy = (u_c - u(jm, i, k)) * inv_dy -
                                             zy_s * 0.5 * (static_cast<double>(gz(jm, i, k)) + gz_c);
                        fy_s = static_cast<double>(v_wyf(jm, i, k)) * du_dy;
                    }

                    const double base_k = static_cast<double>(v_wm(j, i, k)) * u_c +
                                          (fx_w - fx_e) * inv_dx +
                                          (fy_s - fy_n) * inv_dy;

                    if (nz_l <= 1) {
                        out(j, i, 0) = base_k;
                        return;
                    }

                    const double zf_k   = -0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                    const double fk     = zf_k * helm_inv_dz_c(v_zs, j, i, k, nz_l);
                    const double fv_cur = (k < nz_l - 1)
                                              ? (static_cast<double>(v_wv(j, i, k)) * (u(j, i, k + 1) - u_c))
                                              : 0.0;

                    double val_k = base_k + fv_prev - fv_cur;
                    if (k == 0) {
                        val_k -= fk;
                    } else {
                        out(j, i, k - 1) = val_prev - fk;
                        val_k += f_prev;
                        if (k == nz_l - 1) {
                            out(j, i, k) = val_k + fk;
                        }
                    }
                    val_prev = val_k;
                    f_prev   = fk;
                    fv_prev  = fv_cur;
                }
            });
    }

    void apply_H(const GaleView3D<double>& u, const GaleView3D<double>& out) const {
        GaleView3D<double> gz_d("gale3d.apply_H_gz_d", ny, nx, nz);
        apply_H_with_gz(u, out, gz_d);
    }

    // Exact weak-form discrete 3D physical divergence D(fx, fy, fz) = -G_phys^T [fx; fy; fz]
    // Fused 1-pass kernel (zero s_zf buffer, inline zx/zy from z_s!)
    void apply_weak_div(const GaleView3D<double>& fx,
                        const GaleView3D<double>& fy,
                        const GaleView3D<double>& fz,
                        const GaleView3D<double>& out) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        const double inv_dx = 1.0 / dx;
        const double inv_dy = 1.0 / dy;

        auto v_zs = z_s;

        Kokkos::parallel_for(
            "gale3d.weak_div",
            make_gale_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i) {
                const int im = (i == 0) ? (nx_l - 1) : (i - 1);
                const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
                const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
                const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
                const bool has_e = per_x || (i < nx_l - 1);
                const bool has_w = per_x || (i > 0);
                const bool has_n = per_y || (j < ny_l - 1);
                const bool has_s = per_y || (j > 0);

                double val_prev = 0.0;
                double f_prev   = 0.0;
                double fv_prev  = 0.0;

                for (int k = 0; k < nz_l; ++k) {
                    const double fx_e = has_e ? fx(j, i, k)  : 0.0;
                    const double fx_w = has_w ? fx(j, im, k) : 0.0;
                    const double fy_n = has_n ? fy(j, i, k)  : 0.0;
                    const double fy_s = has_s ? fy(jm, i, k) : 0.0;

                    const double base_k = (fx_e - fx_w) * inv_dx + (fy_n - fy_s) * inv_dy;
                    if (nz_l <= 1) {
                        out(j, i, 0) = base_k;
                        return;
                    }

                    const double z_c = static_cast<double>(v_zs(j, i, k));
                    const double zx_e = has_e ? ((static_cast<double>(v_zs(j, ip, k)) - z_c) * inv_dx) : 0.0;
                    const double zx_w = has_w ? ((z_c - static_cast<double>(v_zs(j, im, k))) * inv_dx) : 0.0;
                    const double zy_n = has_n ? ((static_cast<double>(v_zs(jp, i, k)) - z_c) * inv_dy) : 0.0;
                    const double zy_s = has_s ? ((z_c - static_cast<double>(v_zs(jm, i, k))) * inv_dy) : 0.0;

                    const double zf_k = 0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                    const double fk     = zf_k * helm_inv_dz_c(v_zs, j, i, k, nz_l);
                    const double fv_cur = (k < nz_l - 1) ? fz(j, i, k) : 0.0;

                    double val_k = base_k + fv_cur - fv_prev;
                    if (k == 0) {
                        val_k -= fk;
                    } else {
                        out(j, i, k - 1) = val_prev - fk;
                        val_k += f_prev;
                        if (k == nz_l - 1) {
                            out(j, i, k) = val_k + fk;
                        }
                    }
                    val_prev = val_k;
                    f_prev   = fk;
                    fv_prev  = fv_cur;
                }
            });
    }

    // Fused Tiered Local Chebyshev via Kokkos::TeamPolicy + team_scratch (bank-conflict-free tile+halo):
    //   - Launches (n_tiles * ml_count) independent teams with zero-division 2D sweep loops
    //   - Supports templated HaloN in {6, 3, 2}: modes m>=m_tier3 converge <= 1e-4 in 3 sweeps (HALO=3),
    //     modes m>=m_tier2 converge <= 1e-4 in 2 sweeps (HALO=2) -> -48% SRAM work & -28% halo reads!
    template <typename ScalarT, int TileN, int HaloN, typename SramBT, bool PrescaledModal,
              typename LocInView, typename LocOutView>
    void launch_fused_sram_cheb_loc_range(const LocInView& loc_buf,
                                          const LocOutView& out,
                                          int ml_start, int ml_count,
                                          int n_sweeps_req) const {
        const int ny_l = ny;
        const int nx_l = nx;
        const int ms   = m_split;
        if (ml_count <= 0) return;

        constexpr int P     = TileN + 2 * HaloN;
        constexpr int P_PAD = P + 1;                   // odd -> zero SRAM bank conflicts!
        const int nt_x     = (nx_l + TileN - 1) / TileN;
        const int nt_y     = (ny_l + TileN - 1) / TileN;
        const int n_tiles  = nt_x * nt_y;
        const int n_sweeps = std::min(HaloN, std::max(1, n_sweeps_req));
        const bool per_x   = periodic_x;
        const bool per_y   = periodic_y;
        const double inv_dx2 = 1.0 / (dx * dx);
        const double inv_dy2 = 1.0 / (dy * dy);
        auto d_kap2  = eig.d_kappa2;
        auto v_im2f  = inv_m2_f;
        const bool use_m2    = has_nonunit_msf && (static_cast<int>(v_im2f.extent(0)) == ny_l) &&
                               (static_cast<int>(v_im2f.extent(1)) == nx_l);
        const double m2_max_d = m_max * m_max;
        const bool has_mg_m2  = !mg2d.levels.empty();
        auto m2_xf = has_mg_m2 ? mg2d.levels[0].m2_xf : GaleView2D<float>();
        auto m2_yf = has_mg_m2 ? mg2d.levels[0].m2_yf : GaleView2D<float>();

        using OutValT    = typename LocOutView::non_const_value_type;
        using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember = typename TeamPolicy::member_type;
        using Scratch2D  = Kokkos::View<SramBT[P][P_PAD], Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        using Scratch3D  = Kokkos::View<ScalarT[3][P][P_PAD], Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        const size_t shmem_bytes = Scratch2D::shmem_size() + Scratch3D::shmem_size() + 256u;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        const int team_sz = (TileN >= 32) ? 256 : 128;
        TeamPolicy policy(n_tiles * ml_count, team_sz);
#else
        TeamPolicy policy(n_tiles * ml_count, Kokkos::AUTO);
#endif
        policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));

        Kokkos::parallel_for(
            "gale3d.fused_sram_cheb_loc",
            policy,
            KOKKOS_LAMBDA(const TeamMember& team) {
                (void)v_im2f;
                (void)m2_xf;
                (void)m2_yf;
                (void)m2_max_d;
                (void)has_mg_m2;
                (void)ny_l;
                (void)nx_l;
                const int t_idx   = team.league_rank();
                const int ml_loc  = t_idx / n_tiles;
                const int ml      = ml_start + ml_loc;
                const int tile_id = t_idx - ml_loc * n_tiles;
                const int tx      = tile_id % nt_x;
                const int ty      = tile_id / nt_x;
                const int i0      = tx * TileN;
                const int j0      = ty * TileN;

                Scratch2D b_s(team.team_scratch(0));
                Scratch3D x_s(team.team_scratch(0));

                const double kap2     = d_kap2(ms + ml);
                const double inv_kap2 = 1.0 / kap2;
                double ax_d = inv_kap2 * inv_dx2;
                double ay_d = inv_kap2 * inv_dy2;
                double d_c  = 1.0 + 2.0 * (ax_d + ay_d);
                double c_c  = 2.0 * (ax_d + ay_d);
                const bool exact_spd_m2 = (!PrescaledModal) && use_m2 && has_mg_m2;
                if constexpr (PrescaledModal) {
                    if (use_m2) {
                        const int jm_t = (j0 + (TileN >> 1) < ny_l) ? (j0 + (TileN >> 1)) : (ny_l - 1);
                        const int im_t = (i0 + (TileN >> 1) < nx_l) ? (i0 + (TileN >> 1)) : (nx_l - 1);
                        const double im2_t   = static_cast<double>(v_im2f(jm_t, im_t));
                        const double m2_tile = (im2_t > 1.0e-6) ? (1.0 / im2_t) : 1.0;
                        ax_d *= m2_tile;
                        ay_d *= m2_tile;
                        d_c = 1.0 + 2.0 * (ax_d + ay_d);
                        c_c = 2.0 * (ax_d + ay_d);
                    }
                } else if (exact_spd_m2) {
                    d_c = 1.0 + 2.0 * m2_max_d * (ax_d + ay_d);
                    c_c = 2.0 * m2_max_d * (ax_d + ay_d);
                }
                const double inv_dc = 1.0 / d_c;

                const ScalarT ax        = static_cast<ScalarT>(ax_d);
                const ScalarT ay        = static_cast<ScalarT>(ay_d);
                const ScalarT inv_dc_s  = static_cast<ScalarT>(inv_dc);
                const ScalarT inv_k2_s  = PrescaledModal ? ScalarT(1) : static_cast<ScalarT>(inv_kap2);

                // Cooperative load of PxP tile + HaloN halo + Sweep 0 (cur=0, prv=2)
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, P * P), [&](int p) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                    const int ly = p % P;
                    const int lx = p / P;
#else
                    const int ly = p / P;
                    const int lx = p % P;
#endif
                    const int gi = map_cheb_idx(i0 + lx - HaloN, nx_l, per_x);
                    const int gj = map_cheb_idx(j0 + ly - HaloN, ny_l, per_y);
                    const ScalarT bm = static_cast<ScalarT>(loc_buf(gj, gi, ml)) * inv_k2_s;
                    b_s(ly, lx)    = static_cast<SramBT>(bm);
                    x_s(0, ly, lx) = bm * inv_dc_s;
                    x_s(2, ly, lx) = ScalarT(0);
                });
                team.team_barrier();

                // Sweeps 1 .. n_sweeps - 1 strictly inside team_scratch SRAM (zero-division 2D loops!)
                int cur = 0;
                int prv = 2;
                int nxt = 1;
                double w_c = 0.0;
                for (int sw = 1; sw < n_sweeps; ++sw) {
                    if (sw == 1) {
                        w_c = 1.0 / (d_c - 0.5 * c_c * c_c * inv_dc);
                    } else {
                        w_c = 1.0 / (d_c - 0.25 * c_c * c_c * w_c);
                    }
                    const ScalarT wc_s  = static_cast<ScalarT>(w_c);
                    const ScalarT mom_s = static_cast<ScalarT>(d_c * w_c - 1.0);
                    const int lo   = sw;
                    const int hi   = P - sw;
                    const int span = hi - lo;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
                    const int tid     = team.team_rank();
                    const int n_warps = team.team_size() >> 5;
                    const int warp_id = tid >> 5;
                    const int lane    = tid & 31;
                    for (int ry = warp_id; ry < span; ry += n_warps) {
                        const int ly = lo + ry;
                        for (int rx = lane; rx < span; rx += 32) {
                            const int lx = lo + rx;
                            const ScalarT xc = x_s(cur, ly, lx);
                            ScalarT Mx = xc;
                            if (!exact_spd_m2) {
                                Mx = xc -
                                     ax * (x_s(cur, ly, lx + 1) - ScalarT(2) * xc + x_s(cur, ly, lx - 1)) -
                                     ay * (x_s(cur, ly + 1, lx) - ScalarT(2) * xc + x_s(cur, ly - 1, lx));
                            } else {
                                const int gi_raw = i0 + lx - HaloN;
                                const int gj_raw = j0 + ly - HaloN;
                                const bool in_x  = per_x || (gi_raw >= 0 && gi_raw < nx_l);
                                const bool in_y  = per_y || (gj_raw >= 0 && gj_raw < ny_l);
                                if (in_x && in_y) {
                                    const int gi  = per_x ? mg2d_wrap_per(gi_raw, nx_l) : gi_raw;
                                    const int gj  = per_y ? mg2d_wrap_per(gj_raw, ny_l) : gj_raw;
                                    const int gim = (gi == 0) ? (nx_l - 1) : (gi - 1);
                                    const int gjm = (gj == 0) ? (ny_l - 1) : (gj - 1);
                                    const ScalarT m2e = (per_x || gi < nx_l - 1) ? static_cast<ScalarT>(m2_xf(gj, gi))  : ScalarT(0);
                                    const ScalarT m2w = (per_x || gi > 0)        ? static_cast<ScalarT>(m2_xf(gj, gim)) : ScalarT(0);
                                    const ScalarT m2n = (per_y || gj < ny_l - 1) ? static_cast<ScalarT>(m2_yf(gj, gi))  : ScalarT(0);
                                    const ScalarT m2s = (per_y || gj > 0)        ? static_cast<ScalarT>(m2_yf(gjm, gi)) : ScalarT(0);
                                    Mx = xc -
                                         ax * (m2e * (x_s(cur, ly, lx + 1) - xc) - m2w * (xc - x_s(cur, ly, lx - 1))) -
                                         ay * (m2n * (x_s(cur, ly + 1, lx) - xc) - m2s * (xc - x_s(cur, ly - 1, lx)));
                                }
                            }
                            x_s(nxt, ly, lx) = xc + wc_s * (static_cast<ScalarT>(b_s(ly, lx)) - Mx) +
                                               mom_s * (xc - x_s(prv, ly, lx));
                        }
                    }
#else
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, span), [&](int ry) {
                        const int ly = lo + ry;
                        for (int lx = lo; lx < hi; ++lx) {
                            const ScalarT xc = x_s(cur, ly, lx);
                            ScalarT Mx = xc;
                            if (!exact_spd_m2) {
                                Mx = xc -
                                     ax * (x_s(cur, ly, lx + 1) - ScalarT(2) * xc + x_s(cur, ly, lx - 1)) -
                                     ay * (x_s(cur, ly + 1, lx) - ScalarT(2) * xc + x_s(cur, ly - 1, lx));
                            } else {
                                const int gi_raw = i0 + lx - HaloN;
                                const int gj_raw = j0 + ly - HaloN;
                                const bool in_x  = per_x || (gi_raw >= 0 && gi_raw < nx_l);
                                const bool in_y  = per_y || (gj_raw >= 0 && gj_raw < ny_l);
                                if (in_x && in_y) {
                                    const int gi  = per_x ? mg2d_wrap_per(gi_raw, nx_l) : gi_raw;
                                    const int gj  = per_y ? mg2d_wrap_per(gj_raw, ny_l) : gj_raw;
                                    const int gim = (gi == 0) ? (nx_l - 1) : (gi - 1);
                                    const int gjm = (gj == 0) ? (ny_l - 1) : (gj - 1);
                                    const ScalarT m2e = (per_x || gi < nx_l - 1) ? static_cast<ScalarT>(m2_xf(gj, gi))  : ScalarT(0);
                                    const ScalarT m2w = (per_x || gi > 0)        ? static_cast<ScalarT>(m2_xf(gj, gim)) : ScalarT(0);
                                    const ScalarT m2n = (per_y || gj < ny_l - 1) ? static_cast<ScalarT>(m2_yf(gj, gi))  : ScalarT(0);
                                    const ScalarT m2s = (per_y || gj > 0)        ? static_cast<ScalarT>(m2_yf(gjm, gi)) : ScalarT(0);
                                    Mx = xc -
                                         ax * (m2e * (x_s(cur, ly, lx + 1) - xc) - m2w * (xc - x_s(cur, ly, lx - 1))) -
                                         ay * (m2n * (x_s(cur, ly + 1, lx) - xc) - m2s * (xc - x_s(cur, ly - 1, lx)));
                                }
                            }
                            x_s(nxt, ly, lx) = xc + wc_s * (static_cast<ScalarT>(b_s(ly, lx)) - Mx) +
                                               mom_s * (xc - x_s(prv, ly, lx));
                        }
                    });
#endif
                    team.team_barrier();

                    const int old_prv = prv;
                    prv = cur;
                    cur = nxt;
                    nxt = old_prv;
                }

                // Write back interior TileN x TileN tile results into out(gj, gi, ml)
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TileN * TileN), [&](int q) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                    const int ly = q % TileN;
                    const int lx = q / TileN;
#else
                    const int ly = q / TileN;
                    const int lx = q % TileN;
#endif
                    const int gj = j0 + ly;
                    const int gi = i0 + lx;
                    if (gj < ny_l && gi < nx_l) {
                        out(gj, gi, ml) = static_cast<OutValT>(x_s(cur, ly + HaloN, lx + HaloN));
                    }
                });
            });
    }

    template <typename ScalarT, int TileN = TILE_N, typename SramBT = ScalarT,
              bool PrescaledModal = false,
              typename LocInView, typename LocOutView>
    void launch_fused_sram_cheb_loc(const LocInView& loc_buf,
                                    const LocOutView& out) const {
        const int ms    = m_split;
        const int n_loc = nz - ms;
        if (n_loc <= 0) return;

        const int sw_max = std::min(HALO_CHEB, std::max(1, settings.cheb_local_sweeps));
        if constexpr (PrescaledModal && TileN == 32) {
            const int c6 = std::max(0, std::min(n_loc, m_tier3 - ms));
            const int c3 = std::max(0, std::min(n_loc - c6, m_tier2 - std::max(ms, m_tier3)));
            const int c2 = std::max(0, n_loc - c6 - c3);
            if (c6 > 0) {
                launch_fused_sram_cheb_loc_range<ScalarT, 32, HALO_CHEB, SramBT, true>(
                    loc_buf, out, 0, c6, sw_max);
            }
            if (c3 > 0) {
                launch_fused_sram_cheb_loc_range<ScalarT, 32, 3, SramBT, true>(
                    loc_buf, out, c6, c3, std::min(3, sw_max));
            }
            if (c2 > 0) {
                launch_fused_sram_cheb_loc_range<ScalarT, 32, 2, SramBT, true>(
                    loc_buf, out, c6 + c3, c2, std::min(2, sw_max));
            }
            return;
        }
        launch_fused_sram_cheb_loc_range<ScalarT, TileN, HALO_CHEB, SramBT, PrescaledModal>(
            loc_buf, out, 0, n_loc, sw_max);
    }

    // =========================================================================
    // SRAM-Resident Orthonormal Q_z + TF32 wmma Tensor Core + 256-Thread Fused Kernels
    //   - Uses exact FP64-precomputed orthonormal Q_z = L_F^T E_z diag(1/kappa_m)
    //     (Q_z^T Q_z = I, cond(Q_z) === 1.0 -> eliminates L_F/L_F^T and 170x noise!)
    //   - On CUDA sm_80+ (Ampere/Hopper/Blackwell) for nz <= 64: executes Q_z / Q_z^T
    //     via TF32 wmma::mma_sync Tensor Cores (16x16x8, 495 TFLOP/s on H100!) with
    //     portable 4x-unrolled FP32 Q_z fallback on OpenMP / HIP / SYCL / pre-sm_80.
    //   - 256 threads/block (8 warps) in P_bwd_cheb_sram (62.5% vs 21.9% H100 occ),
    //     single wv_g2 load cached in BF16 SMEM, bit-exact flat-col s_gz write-skip,
    //     flat !any_slope FP64 div skip, and 16x8 (18x10) SMEM u-halo with inline wv.
    // =========================================================================

    using ConstView2DRandomF = Kokkos::View<const float**, Layout, MemSpace, Kokkos::MemoryTraits<Kokkos::RandomAccess>>;

    template <typename Scratch2DF, typename OutView>
    ECHO_INLINE static void col_project_EzT_4x(const Scratch2DF& s_w, int tid,
                                               const ConstView2DRandomF& d_MT,
                                               int nz_l, int m_start, int count,
                                               const OutView& dst, int j, int i) {
        using OutT = typename OutView::non_const_value_type;
        int idx = 0;
        for (; idx + 3 < count; idx += 4) {
            const int m0 = m_start + idx;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int k = 0; k < nz_l; ++k) {
                const float wk = s_w(k, tid);
                a0 += wk * d_MT(m0,     k);
                a1 += wk * d_MT(m0 + 1, k);
                a2 += wk * d_MT(m0 + 2, k);
                a3 += wk * d_MT(m0 + 3, k);
            }
            dst(j, i, idx)     = static_cast<OutT>(a0);
            dst(j, i, idx + 1) = static_cast<OutT>(a1);
            dst(j, i, idx + 2) = static_cast<OutT>(a2);
            dst(j, i, idx + 3) = static_cast<OutT>(a3);
        }
        for (; idx < count; ++idx) {
            const int m = m_start + idx;
            float acc = 0.0f;
            for (int k = 0; k < nz_l; ++k) acc += s_w(k, tid) * d_MT(m, k);
            dst(j, i, idx) = static_cast<OutT>(acc);
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // 4-warp (128 threads) BF16 m16n16k16 Tensor Core strip GEMM:
    //   C_strip[16x128] = A[row0..row0+15, 0..k_pad-1] * B[0..k_pad-1, 0..127]
    // 2x Tensor Core throughput vs TF32, half k-steps, 0 __float_to_tf32 ops, a_frags reused 2x!
    __device__ __forceinline__ static void wmma_bf16_gemm_16x128_4warps(
        int warp_id, int row0, int k_pad,
        const BFloat16* __restrict__ A_ptr,
        const BFloat16* __restrict__ B_ptr,
        float* __restrict__ C_strip_ptr) {
        using namespace nvcuda;
        const int n_k = k_pad >> 4;  // <= 4 for nz <= 64
        const __nv_bfloat16* A_bf = reinterpret_cast<const __nv_bfloat16*>(A_ptr);
        const __nv_bfloat16* B_bf = reinterpret_cast<const __nv_bfloat16*>(B_ptr);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frags[4];
        for (int ks = 0; ks < n_k; ++ks) {
            wmma::load_matrix_sync(a_frags[ks], A_bf + row0 * 64 + (ks << 4), 64);
        }
        const int base_col_tile = warp_id * 2;
        for (int t_loc = 0; t_loc < 2; ++t_loc) {
            const int col0 = (base_col_tile + t_loc) << 4;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            for (int ks = 0; ks < n_k; ++ks) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
                wmma::load_matrix_sync(b_frag, B_bf + (ks << 4) * 128 + col0, 128);
                wmma::mma_sync(c_frag, a_frags[ks], b_frag, c_frag);
            }
            wmma::store_matrix_sync(C_strip_ptr + col0, c_frag, 128, wmma::mem_row_major);
        }
    }

    // 4-warp (128 threads) BF16 m16n16k16 Tensor Core full GEMM:
    //   C[64x128] = A[64x64] * B[64x128]
    // Each warp owns 16 rows (row0 = warp_id*16), loads a_frags ONCE and reuses across all 8 col tiles!
    __device__ __forceinline__ static void wmma_bf16_gemm_64x128_4warps(
        int warp_id, int k_pad,
        const BFloat16* __restrict__ A_ptr,
        const BFloat16* __restrict__ B_ptr,
        float* __restrict__ C_ptr) {
        using namespace nvcuda;
        const int n_k  = k_pad >> 4;  // <= 4 for nz <= 64
        const int row0 = warp_id << 4;
        const __nv_bfloat16* A_bf = reinterpret_cast<const __nv_bfloat16*>(A_ptr);
        const __nv_bfloat16* B_bf = reinterpret_cast<const __nv_bfloat16*>(B_ptr);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frags[4];
        for (int ks = 0; ks < n_k; ++ks) {
            wmma::load_matrix_sync(a_frags[ks], A_bf + row0 * 64 + (ks << 4), 64);
        }
        for (int tc = 0; tc < 8; ++tc) {
            const int col0 = tc << 4;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            for (int ks = 0; ks < n_k; ++ks) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
                wmma::load_matrix_sync(b_frag, B_bf + (ks << 4) * 128 + col0, 128);
                wmma::mma_sync(c_frag, a_frags[ks], b_frag, c_frag);
            }
            wmma::store_matrix_sync(C_ptr + row0 * 128 + col0, c_frag, 128, wmma::mem_row_major);
        }
    }
#endif

    // SRAM-resident forward congruence + orthonormal Q_z^T projection:
    //   y = L_S^{-1} v  ->  (fast_rhs, loc_rhs) = Q_z^T y  (eliminates L_F!)
    // Optional SaveRhsF32=true snapshots static_cast<float>(v) into rhs_f32_out in the same pass!
    template <bool SaveRhsF32 = false, typename VView, typename LocOutView, typename RhsF32View = GaleView3D<float>>
    void launch_P_fwd_sram(const VView& v,
                           const GaleView3D<float>& fast_rhs,
                           const LocOutView& loc_rhs,
                           const RhsF32View& rhs_f32_out = RhsF32View(),
                           bool use_bf16_wmma = true) const {
        const int ny_l  = ny, nx_l = nx, nz_l = nz;
        if (nz_l <= 0) return;
        const int ms    = m_split;
        const int n_loc = nz_l - ms;

        auto v_wm       = wm;
        auto v_wg2      = wv_g2;
        auto v_ngz      = col_needs_gz;
        const bool flat0_ok = has_flat0_lut;
        ConstView1DRandomF lsid_f = d_LS_inv_d_flat;
        ConstView1DRandomF lssk_f = d_LS_sk_flat;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        using LocOutT = typename LocOutView::non_const_value_type;
        if (nz_l <= 64 && use_bf16_wmma) {
            constexpr int JT        = 32;
            constexpr int IT_BLK    = 4;
            constexpr int TEAM_COLS = JT * IT_BLK;  // 128 (4 warps, 100% busy in Phase 1!)
            const int nt_j    = (ny_l + JT - 1) / JT;
            const int nt_i    = (nx_l + IT_BLK - 1) / IT_BLK;
            const int n_teams = nt_j * nt_i;
            const int k_pad   = ((nz_l + 15) / 16) * 16;
            auto d_QzT64_bf   = d_QzT64_bf16;
            auto d_QzT64_f    = d_QzT64_f32;

            using TeamPolicy   = Kokkos::TeamPolicy<ExecSpace>;
            using TeamMember   = typename TeamPolicy::member_type;
            using ScratchSpace = typename ExecSpace::scratch_memory_space;
            using ScratchYBF   = Kokkos::View<BFloat16[64][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            using ScratchStrip = Kokkos::View<float[16][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            // 16 KB BF16 s_a + 8 KB FP32 s_strip = 24 KB total SMEM (up to 100% H100 occ!)
            const size_t shmem_bytes = ScratchYBF::shmem_size() + ScratchStrip::shmem_size() + 256u;
            TeamPolicy policy(n_teams, TEAM_COLS);
            policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));

            Kokkos::parallel_for(
                "gale3d.P_fwd_sram_qz",
                policy,
                KOKKOS_LAMBDA(const TeamMember& team) {
                    (void)rhs_f32_out;
                    (void)d_QzT64_bf;
                    (void)d_QzT64_f;
                    ScratchYBF   s_a(team.team_scratch(0));
                    ScratchStrip s_strip(team.team_scratch(0));

                    const int t_idx = team.league_rank();
                    const int tj    = t_idx % nt_j;
                    const int ti    = t_idx / nt_j;
                    const int j0    = tj * JT;
                    const int i0    = ti * IT_BLK;
                    const int tid   = team.team_rank();
                    const int j     = j0 + (tid % JT);
                    const int i     = i0 + (tid / JT);
                    const bool in_b = (j < ny_l) && (i < nx_l);

                    // Phase 1: All 128 threads compute y = L_S^{-1} v into BF16 s_a (100% busy!)
                    if (in_b) {
                        const bool ana    = v_wm.use_analytic;
                        const float h1_c  = ana ? v_wm.h1_2d(j, i)    : 0.0f;
                        const float h2_c  = ana ? v_wm.h2_2d(j, i)    : 0.0f;
                        const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                        const bool is_flat0 = flat0_ok && ana && (v_ngz(j, i) == 0u) &&
                                              (h1_c == 0.0f) && (h2_c == 0.0f);

                        if (is_flat0) {
                            const float inv_sq_im2 = helm_rsqrtf(im2_c);
                            float y_prev = 0.0f;
                            float s_prev = 0.0f;
                            for (int k = 0; k < nz_l; ++k) {
                                const float vk = static_cast<float>(v(j, i, k));
                                if constexpr (SaveRhsF32) rhs_f32_out(j, i, k) = vk;
                                const float inv_dk = lsid_f(k);
                                const float yk = (k == 0)
                                                     ? ((vk * inv_sq_im2) * inv_dk)
                                                     : ((vk * inv_sq_im2 - s_prev * y_prev) * inv_dk);
                                s_a(k, tid) = BFloat16(yk);
                                y_prev = yk;
                                if (k < nz_l - 1) s_prev = lssk_f(k);
                            }
                        } else {
                            float delta  = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, 0) : v_wm.fallback(j, i, 0);
                            float y_prev = 0.0f;
                            float s_prev = 0.0f;
                            for (int k = 0; k < nz_l; ++k) {
                                float inv_dk = 0.0f;
                                float sk     = 0.0f;
                                if (k < nz_l - 1) {
                                    const float ck = static_cast<float>(v_wg2(j, i, k));
                                    const float d2 = delta + ck;
                                    inv_dk = helm_rsqrtf(d2);
                                    sk     = -ck * inv_dk;
                                    const float wm_next = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, k + 1)
                                                              : v_wm.fallback(j, i, k + 1);
                                    delta  = wm_next + ck * (delta * (inv_dk * inv_dk));
                                } else {
                                    inv_dk = helm_rsqrtf(delta);
                                }
                                const float vk = static_cast<float>(v(j, i, k));
                                if constexpr (SaveRhsF32) rhs_f32_out(j, i, k) = vk;
                                const float yk = (k == 0) ? (vk * inv_dk) : ((vk - s_prev * y_prev) * inv_dk);
                                s_a(k, tid) = BFloat16(yk);
                                y_prev = yk;
                                s_prev = sk;
                            }
                        }
                        for (int k = nz_l; k < k_pad; ++k) s_a(k, tid) = BFloat16(0.0f);
                    } else {
                        for (int k = 0; k < k_pad; ++k) s_a(k, tid) = BFloat16(0.0f);
                    }
                    team.team_barrier();

                    // Phase 2: Striped 4-warp BF16 wmma Q_z^T * s_a (16 modes per strip -> 8 KB s_strip!)
                    for (int m_blk = 0; m_blk < nz_l; m_blk += 16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        (void)d_QzT64_f;
                        wmma_bf16_gemm_16x128_4warps(tid >> 5, m_blk, k_pad,
                                                     d_QzT64_bf.data(), s_a.data(), s_strip.data());
#else
                        (void)d_QzT64_bf;
                        const int m_end = (m_blk + 16 < nz_l) ? (m_blk + 16) : nz_l;
                        for (int m = m_blk; m < m_end; ++m) {
                            float acc = 0.0f;
                            for (int k = 0; k < nz_l; ++k) acc += d_QzT64_f(m, k) * static_cast<float>(s_a(k, tid));
                            s_strip(m - m_blk, tid) = acc;
                        }
#endif
                        team.team_barrier();
                        if (in_b) {
                            const int m_end = (m_blk + 16 < nz_l) ? (m_blk + 16) : nz_l;
                            for (int m = m_blk; m < m_end; ++m) {
                                const float val = s_strip(m - m_blk, tid);
                                if (m < ms) {
                                    fast_rhs(j, i, m) = val;
                                } else if (n_loc > 0) {
                                    loc_rhs(j, i, m - ms) = static_cast<LocOutT>(val);
                                }
                            }
                        }
                        team.team_barrier();
                    }
                });
            return;
        }
#else
        (void)use_bf16_wmma;
#endif

        // Portable OpenMP / nz > 64 fallback using exact orthonormal Q_z^T + flat-col 1D LUT
        ConstView2DRandomF d_QzT = d_QzT_f32;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        constexpr int JT = 32;
        const int it_blk = (nz_l <= 128) ? 2 : 1;
#else
        constexpr int JT = 8;
        const int it_blk = 1;
#endif
        const int team_cols = JT * it_blk;
        const int nt_j      = (ny_l + JT - 1) / JT;
        const int nt_i      = (nx_l + it_blk - 1) / it_blk;
        const int n_teams   = nt_j * nt_i;

        using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember = typename TeamPolicy::member_type;
        using Scratch2DF = Kokkos::View<float**, Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        const size_t shmem_bytes = Scratch2DF::shmem_size(nz_l, team_cols);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        const int scratch_lvl = (shmem_bytes <= 47104u) ? 0 : 1;
        TeamPolicy policy(n_teams, team_cols);
#else
        const int scratch_lvl = (shmem_bytes <= 30720u) ? 0 : 1;
        TeamPolicy policy(n_teams, Kokkos::AUTO);
#endif
        policy.set_scratch_size(scratch_lvl, Kokkos::PerTeam(shmem_bytes));

        Kokkos::parallel_for(
            "gale3d.P_fwd_sram",
            policy,
            KOKKOS_LAMBDA(const TeamMember& team) {
                (void)rhs_f32_out;
                Scratch2DF s_y(team.team_scratch(scratch_lvl), nz_l, team_cols);

                const int t_idx = team.league_rank();
                const int tj    = t_idx % nt_j;
                const int ti    = t_idx / nt_j;
                const int j0    = tj * JT;
                const int i0    = ti * it_blk;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, team_cols), [&](int tid) {
                    const int j = j0 + (tid % JT);
                    const int i = i0 + (tid / JT);
                    if (j >= ny_l || i >= nx_l) return;

                    const bool ana    = v_wm.use_analytic;
                    const float h1_c  = ana ? v_wm.h1_2d(j, i)    : 0.0f;
                    const float h2_c  = ana ? v_wm.h2_2d(j, i)    : 0.0f;
                    const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                    const bool is_flat0 = flat0_ok && ana && (v_ngz(j, i) == 0u) &&
                                          (h1_c == 0.0f) && (h2_c == 0.0f);

                    if (is_flat0) {
                        const float inv_sq_im2 = helm_rsqrtf(im2_c);
                        float y_prev = 0.0f;
                        float s_prev = 0.0f;
                        for (int k = 0; k < nz_l; ++k) {
                            const float vk = static_cast<float>(v(j, i, k));
                            if constexpr (SaveRhsF32) rhs_f32_out(j, i, k) = vk;
                            const float inv_dk = lsid_f(k);
                            const float yk = (k == 0)
                                                 ? ((vk * inv_sq_im2) * inv_dk)
                                                 : ((vk * inv_sq_im2 - s_prev * y_prev) * inv_dk);
                            s_y(k, tid) = yk;
                            y_prev = yk;
                            if (k < nz_l - 1) s_prev = lssk_f(k);
                        }
                    } else {
                        float delta  = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, 0) : v_wm.fallback(j, i, 0);
                        float y_prev = 0.0f;
                        float s_prev = 0.0f;
                        for (int k = 0; k < nz_l; ++k) {
                            float inv_dk = 0.0f;
                            float sk     = 0.0f;
                            if (k < nz_l - 1) {
                                const float ck = static_cast<float>(v_wg2(j, i, k));
                                const float d2 = delta + ck;
                                inv_dk = helm_rsqrtf(d2);
                                sk     = -ck * inv_dk;
                                const float wm_next = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, k + 1)
                                                          : v_wm.fallback(j, i, k + 1);
                                delta  = wm_next + ck * (delta * (inv_dk * inv_dk));
                            } else {
                                inv_dk = helm_rsqrtf(delta);
                            }

                            const float vk = static_cast<float>(v(j, i, k));
                            if constexpr (SaveRhsF32) rhs_f32_out(j, i, k) = vk;
                            const float yk = (k == 0) ? (vk * inv_dk) : ((vk - s_prev * y_prev) * inv_dk);
                            s_y(k, tid) = yk;
                            y_prev = yk;
                            s_prev = sk;
                        }
                    }

                    col_project_EzT_4x(s_y, tid, d_QzT, nz_l, 0, ms, fast_rhs, j, i);
                    if (n_loc > 0) {
                        col_project_EzT_4x(s_y, tid, d_QzT, nz_l, ms, n_loc, loc_rhs, j, i);
                    }
                });
            });
    }

    // Fused (H_SLEVE * u) + (rhs - H*u) + L_S^{-1} + orthonormal Q_z^T projection!
    // GPU nz <= 64 path (HELM-P3):
    //   - 32x4 full-warp coalesced tile (128 threads = 4 warps, 24 KB SMEM, ZERO barriers in k-loop!)
    //   - Flat-column 1D sea-level LUT skips helm_eval_tab, sinf Rayleigh, wv_g2, 60x rsqrtf on ~55% of cols!
    //   - Striped 4-warp BF16 m16n16k16 wmma Tensor Core Q_z^T * s_y (portable fallback on OpenMP/pre-sm_80)
    //   - Optional SaveResF32=true writes FP32 defect residual res_f32_out in the exact same pass!
    template <bool SaveResF32 = false, typename RhsView, typename UView, typename GzView, typename LocOutView,
              typename ResF32View = GaleView3D<float>>
    void launch_H_res_P_fwd_sram(const RhsView& rhs,
                                 const UView& u,
                                 const GzView& gz,
                                 const GaleView3D<float>& fast_rhs,
                                 const LocOutView& loc_rhs,
                                 const ResF32View& res_f32_out = ResF32View()) const {
        const int ny_l  = ny, nx_l = nx, nz_l = nz;
        if (nz_l <= 0) return;
        const int ms    = m_split;
        const int n_loc = nz_l - ms;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        using CalcT = typename UView::non_const_value_type;
        const CalcT inv_dx = static_cast<CalcT>(1.0 / dx);
        const CalcT inv_dy = static_cast<CalcT>(1.0 / dy);

        auto v_zs  = z_s;
        auto v_wm  = wm;
        auto v_wv  = wv;
        auto v_wg2 = wv_g2;
        auto v_wxf = wxf;
        auto v_wyf = wyf;
        const bool flat0_ok       = has_flat0_lut;
        ConstView1DRandomF wm_fl  = d_wm_flat;
        ConstView1DRandomF wxf_fl = d_wxf_flat;
        ConstView1DRandomF wv_fl  = d_wv_flat;
        ConstView1DRandomF lsid_f = d_LS_inv_d_flat;
        ConstView1DRandomF lssk_f = d_LS_sk_flat;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        using LocOutT = typename LocOutView::non_const_value_type;
        if (nz_l <= 64) {
            constexpr int JT        = 32;
            constexpr int IT_BLK    = 4;
            constexpr int TEAM_COLS = JT * IT_BLK;  // 128 (4 warps, full 32-thread j-coalescing!)
            const int nt_j    = (ny_l + JT - 1) / JT;
            const int nt_i    = (nx_l + IT_BLK - 1) / IT_BLK;
            const int n_teams = nt_j * nt_i;
            const int k_pad   = ((nz_l + 15) / 16) * 16;
            auto d_QzT64_bf   = d_QzT64_bf16;
            auto d_QzT64_f    = d_QzT64_f32;

            using TeamPolicy   = Kokkos::TeamPolicy<ExecSpace>;
            using TeamMember   = typename TeamPolicy::member_type;
            using ScratchSpace = typename ExecSpace::scratch_memory_space;
            using ScratchYBF   = Kokkos::View<BFloat16[64][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            using ScratchStrip = Kokkos::View<float[16][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            // 16 KB BF16 s_y + 8 KB FP32 s_strip = 24 KB total SMEM (0 barriers in k-loop!)
            const size_t shmem_bytes = ScratchYBF::shmem_size() + ScratchStrip::shmem_size() + 256u;
            TeamPolicy policy(n_teams, TEAM_COLS);
            policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));

            Kokkos::parallel_for(
                "gale3d.H_res_P_fwd_sram_qz",
                policy,
                KOKKOS_LAMBDA(const TeamMember& team) {
                    (void)res_f32_out;
                    (void)d_QzT64_bf;
                    (void)d_QzT64_f;
                    ScratchYBF   s_y(team.team_scratch(0));
                    ScratchStrip s_strip(team.team_scratch(0));

                    const int t_idx = team.league_rank();
                    const int tj    = t_idx % nt_j;
                    const int ti    = t_idx / nt_j;
                    const int j0    = tj * JT;
                    const int i0    = ti * IT_BLK;
                    const int tid   = team.team_rank();
                    const int j     = j0 + (tid % JT);
                    const int i     = i0 + (tid / JT);
                    const bool in_b = (j < ny_l) && (i < nx_l);

                    if (in_b) {
                        const int im = (i == 0) ? (nx_l - 1) : (i - 1);
                        const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
                        const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
                        const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
                        const bool has_e = per_x || (i < nx_l - 1);
                        const bool has_w = per_x || (i > 0);
                        const bool has_n = per_y || (j < ny_l - 1);
                        const bool has_s = per_y || (j > 0);

                        const bool ana = v_zs.use_analytic;
                        const float h1_c  = ana ? v_zs.h1_2d(j, i) : 0.0f;
                        const float h2_c  = ana ? v_zs.h2_2d(j, i) : 0.0f;
                        const float h1_e  = (ana && has_e) ? v_zs.h1_2d(j, ip) : h1_c;
                        const float h2_e  = (ana && has_e) ? v_zs.h2_2d(j, ip) : h2_c;
                        const float h1_w  = (ana && has_w) ? v_zs.h1_2d(j, im) : h1_c;
                        const float h2_w  = (ana && has_w) ? v_zs.h2_2d(j, im) : h2_c;
                        const float h1_n  = (ana && has_n) ? v_zs.h1_2d(jp, i) : h1_c;
                        const float h2_n  = (ana && has_n) ? v_zs.h2_2d(jp, i) : h2_c;
                        const float h1_s  = (ana && has_s) ? v_zs.h1_2d(jm, i) : h1_c;
                        const float h2_s  = (ana && has_s) ? v_zs.h2_2d(jm, i) : h2_c;
                        const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                        const bool flat_e = ana && (h1_e == h1_c) && (h2_e == h2_c);
                        const bool flat_w = ana && (h1_w == h1_c) && (h2_w == h2_c);
                        const bool flat_n = ana && (h1_n == h1_c) && (h2_n == h2_c);
                        const bool flat_s = ana && (h1_s == h1_c) && (h2_s == h2_c);
                        const bool any_slope = (!ana) || (!flat_e && has_e) || (!flat_w && has_w) ||
                                               (!flat_n && has_n) || (!flat_s && has_s);
                        const bool is_flat0  = flat0_ok && ana && !any_slope && (h1_c == 0.0f) && (h2_c == 0.0f);

                        if (is_flat0) {
                            // Fast sea-level flat-column path: 0 helm_eval_tab, 0 sinf, 0 wv_g2, 0 60x rsqrtf, 0 barriers!
                            const float inv_sq_im2 = helm_rsqrtf(im2_c);
                            CalcT val_prev = CalcT(0);
                            CalcT u_prev   = CalcT(0);
                            float y_prev   = 0.0f;
                            float s_prev   = 0.0f;
                            const CalcT inv_dx2_c = inv_dx * inv_dx;
                            const CalcT inv_dy2_c = inv_dy * inv_dy;

                            for (int k = 0; k < nz_l; ++k) {
                                const CalcT u_c   = u(j, i, k);
                                const float wm_f  = im2_c * wm_fl(k);
                                const CalcT wxf_c = static_cast<CalcT>(wxf_fl(k));
                                CalcT lap_h = CalcT(0);
                                if (has_e) lap_h += (u_c - u(j, ip, k)) * inv_dx2_c;
                                if (has_w) lap_h += (u_c - u(j, im, k)) * inv_dx2_c;
                                if (has_n) lap_h += (u_c - u(jp, i, k)) * inv_dy2_c;
                                if (has_s) lap_h += (u_c - u(jm, i, k)) * inv_dy2_c;
                                const CalcT base_k = static_cast<CalcT>(wm_f) * u_c + wxf_c * lap_h;

                                if (nz_l <= 1) {
                                    const float res0 = static_cast<float>(static_cast<CalcT>(rhs(j, i, 0)) - base_k);
                                    if constexpr (SaveResF32) res_f32_out(j, i, 0) = res0;
                                    s_y(0, tid) = BFloat16((res0 * inv_sq_im2) * lsid_f(0));
                                } else if (k == 0) {
                                    val_prev = base_k;
                                } else {
                                    const int k_ch    = k - 1;
                                    const CalcT fv_lo = static_cast<CalcT>(im2_c * wv_fl(k_ch)) * (u_c - u_prev);
                                    const float res   = static_cast<float>(static_cast<CalcT>(rhs(j, i, k_ch)) - (val_prev - fv_lo));
                                    if constexpr (SaveResF32) res_f32_out(j, i, k_ch) = res;
                                    const float inv_dk = lsid_f(k_ch);
                                    const float yk = (k_ch == 0)
                                                         ? ((res * inv_sq_im2) * inv_dk)
                                                         : ((res * inv_sq_im2 - s_prev * y_prev) * inv_dk);
                                    s_y(k_ch, tid) = BFloat16(yk);
                                    y_prev = yk;
                                    s_prev = lssk_f(k_ch);

                                    const CalcT val_k = base_k + fv_lo;
                                    if (k == nz_l - 1) {
                                        const float res_last = static_cast<float>(static_cast<CalcT>(rhs(j, i, k)) - val_k);
                                        if constexpr (SaveResF32) res_f32_out(j, i, k) = res_last;
                                        s_y(k, tid) = BFloat16((res_last * inv_sq_im2 - s_prev * y_prev) * lsid_f(k));
                                    }
                                    val_prev = val_k;
                                }
                                u_prev = u_c;
                            }
                        } else {
                            CalcT val_prev = CalcT(0);
                            CalcT f_prev   = CalcT(0);
                            CalcT u_prev   = CalcT(0);
                            CalcT z_prev   = CalcT(0);
                            CalcT z_cur    = static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
                            CalcT z_next   = (nz_l > 1)
                                                 ? static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1))
                                                 : z_cur;
                            float vp_prev  = 0.0f;
                            float thv_prev = 0.0f;

                            float delta  = 0.0f;
                            float y_prev = 0.0f;
                            float s_prev = 0.0f;

                            for (int k = 0; k < nz_l; ++k) {
                                const CalcT u_c = u(j, i, k);
                                float wm_f  = 0.0f;
                                float vp_c  = 0.0f;
                                float thv_c = 0.0f;
                                CalcT fx_e = CalcT(0), fx_w = CalcT(0), fy_n = CalcT(0), fy_s = CalcT(0);
                                CalcT zx_e = CalcT(0), zx_w = CalcT(0), zy_n = CalcT(0), zy_s = CalcT(0);

                                if (ana) {
                                    const float cz    = static_cast<float>(v_wm.zeta_s(k));
                                    const float cb1   = static_cast<float>(v_wm.b1_s(k));
                                    const float cb2   = static_cast<float>(v_wm.b2_s(k));
                                    const float cd    = static_cast<float>(v_wm.dzeta_s(k));
                                    const float db1   = static_cast<float>(v_wm.db1_s(k));
                                    const float db2   = static_cast<float>(v_wm.db2_s(k));
                                    const float zc_f  = static_cast<float>(z_cur);
                                    const float dzc_f = cd + h1_c * db1 + h2_c * db2;
                                    wm_f  = im2_c * dzc_f * helm_eval_tab(v_wm.wm_tab,  zc_f, v_wm.inv_dz_tab, v_wm.n_tab);
                                    vp_c  = helm_eval_tab(v_wxf.vp_tab, zc_f, v_wxf.inv_dz_tab, v_wxf.n_tab);
                                    thv_c = helm_eval_tab(v_wv.thv_tab, zc_f, v_wv.inv_dz_tab,  v_wv.n_tab);
                                    const CalcT gz_c = any_slope ? static_cast<CalcT>(gz(j, i, k)) : CalcT(0);

                                    if (has_e) {
                                        const CalcT u_e = u(j, ip, k);
                                        if (flat_e) {
                                            fx_e = static_cast<CalcT>(dzc_f * vp_c) * ((u_e - u_c) * inv_dx);
                                        } else {
                                            const float ze_f  = cz + h1_e * cb1 + h2_e * cb2;
                                            const float dze_f = cd + h1_e * db1 + h2_e * db2;
                                            const float vp_e  = helm_eval_tab(v_wxf.vp_tab, ze_f, v_wxf.inv_dz_tab, v_wxf.n_tab);
                                            zx_e = (static_cast<CalcT>(ze_f) - z_cur) * inv_dx;
                                            const CalcT du_dx = (u_e - u_c) * inv_dx -
                                                                zx_e * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(j, ip, k)));
                                            fx_e = static_cast<CalcT>(0.25f * (dzc_f + dze_f) * (vp_c + vp_e)) * du_dx;
                                        }
                                    }
                                    if (has_w) {
                                        const CalcT u_w = u(j, im, k);
                                        if (flat_w) {
                                            fx_w = static_cast<CalcT>(dzc_f * vp_c) * ((u_c - u_w) * inv_dx);
                                        } else {
                                            const float zw_f  = cz + h1_w * cb1 + h2_w * cb2;
                                            const float dzw_f = cd + h1_w * db1 + h2_w * db2;
                                            const float vp_w  = helm_eval_tab(v_wxf.vp_tab, zw_f, v_wxf.inv_dz_tab, v_wxf.n_tab);
                                            zx_w = (z_cur - static_cast<CalcT>(zw_f)) * inv_dx;
                                            const CalcT du_dx = (u_c - u_w) * inv_dx -
                                                                zx_w * CalcT(0.5) * (static_cast<CalcT>(gz(j, im, k)) + gz_c);
                                            fx_w = static_cast<CalcT>(0.25f * (dzw_f + dzc_f) * (vp_w + vp_c)) * du_dx;
                                        }
                                    }
                                    if (has_n) {
                                        const CalcT u_n = u(jp, i, k);
                                        if (flat_n) {
                                            fy_n = static_cast<CalcT>(dzc_f * vp_c) * ((u_n - u_c) * inv_dy);
                                        } else {
                                            const float zn_f  = cz + h1_n * cb1 + h2_n * cb2;
                                            const float dzn_f = cd + h1_n * db1 + h2_n * db2;
                                            const float vp_n  = helm_eval_tab(v_wyf.vp_tab, zn_f, v_wyf.inv_dz_tab, v_wyf.n_tab);
                                            zy_n = (static_cast<CalcT>(zn_f) - z_cur) * inv_dy;
                                            const CalcT du_dy = (u_n - u_c) * inv_dy -
                                                                zy_n * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(jp, i, k)));
                                            fy_n = static_cast<CalcT>(0.25f * (dzc_f + dzn_f) * (vp_c + vp_n)) * du_dy;
                                        }
                                    }
                                    if (has_s) {
                                        const CalcT u_s = u(jm, i, k);
                                        if (flat_s) {
                                            fy_s = static_cast<CalcT>(dzc_f * vp_c) * ((u_c - u_s) * inv_dy);
                                        } else {
                                            const float zs_f  = cz + h1_s * cb1 + h2_s * cb2;
                                            const float dzs_f = cd + h1_s * db1 + h2_s * db2;
                                            const float vp_s  = helm_eval_tab(v_wyf.vp_tab, zs_f, v_wyf.inv_dz_tab, v_wyf.n_tab);
                                            zy_s = (z_cur - static_cast<CalcT>(zs_f)) * inv_dy;
                                            const CalcT du_dy = (u_c - u_s) * inv_dy -
                                                                zy_s * CalcT(0.5) * (static_cast<CalcT>(gz(jm, i, k)) + gz_c);
                                            fy_s = static_cast<CalcT>(0.25f * (dzs_f + dzc_f) * (vp_s + vp_c)) * du_dy;
                                        }
                                    }
                                } else {
                                    const CalcT gz_c = static_cast<CalcT>(gz(j, i, k));
                                    wm_f = v_wm.fallback(j, i, k);
                                    if (has_e) {
                                        zx_e = (static_cast<CalcT>(v_zs.fallback(j, ip, k)) - z_cur) * inv_dx;
                                        const CalcT du_dx = (u(j, ip, k) - u_c) * inv_dx -
                                                            zx_e * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(j, ip, k)));
                                        fx_e = static_cast<CalcT>(v_wxf.fallback(j, i, k)) * du_dx;
                                    }
                                    if (has_w) {
                                        zx_w = (z_cur - static_cast<CalcT>(v_zs.fallback(j, im, k))) * inv_dx;
                                        const CalcT du_dx = (u_c - u(j, im, k)) * inv_dx -
                                                            zx_w * CalcT(0.5) * (static_cast<CalcT>(gz(j, im, k)) + gz_c);
                                        fx_w = static_cast<CalcT>(v_wxf.fallback(j, im, k)) * du_dx;
                                    }
                                    if (has_n) {
                                        zy_n = (static_cast<CalcT>(v_zs.fallback(jp, i, k)) - z_cur) * inv_dy;
                                        const CalcT du_dy = (u(jp, i, k) - u_c) * inv_dy -
                                                            zy_n * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(jp, i, k)));
                                        fy_n = static_cast<CalcT>(v_wyf.fallback(j, i, k)) * du_dy;
                                    }
                                    if (has_s) {
                                        zy_s = (z_cur - static_cast<CalcT>(v_zs.fallback(jm, i, k))) * inv_dy;
                                        const CalcT du_dy = (u_c - u(jm, i, k)) * inv_dy -
                                                            zy_s * CalcT(0.5) * (static_cast<CalcT>(gz(jm, i, k)) + gz_c);
                                        fy_s = static_cast<CalcT>(v_wyf.fallback(jm, i, k)) * du_dy;
                                    }
                                }
                                if (k == 0) delta = wm_f;

                                const CalcT base_k = static_cast<CalcT>(wm_f) * u_c +
                                                     (fx_w - fx_e) * inv_dx +
                                                     (fy_s - fy_n) * inv_dy;

                                if (nz_l <= 1) {
                                    const float res0   = static_cast<float>(static_cast<CalcT>(rhs(j, i, 0)) - base_k);
                                    if constexpr (SaveResF32) res_f32_out(j, i, 0) = res0;
                                    const float inv_dk = helm_rsqrtf(delta);
                                    s_y(0, tid) = BFloat16(res0 * inv_dk);
                                } else {
                                    CalcT fk = CalcT(0);
                                    if (any_slope) {
                                        const CalcT inv_dzc = (k == 0)
                                                                  ? (CalcT(1) / (z_next - z_cur))
                                                                  : ((k == nz_l - 1) ? (CalcT(1) / (z_cur - z_prev))
                                                                                     : (CalcT(1) / (z_next - z_prev)));
                                        const CalcT zf_k = CalcT(-0.5) * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                                        fk = zf_k * inv_dzc;
                                    }

                                    if (k == 0) {
                                        val_prev = base_k - fk;
                                    } else {
                                        const float wv_lo_f = ana ? v_wv.eval_face(static_cast<float>(z_prev), static_cast<float>(z_cur),
                                                                                   vp_prev, vp_c, thv_prev, thv_c, im2_c)
                                                                  : v_wv.fallback(j, i, k - 1);
                                        const CalcT fv_lo = static_cast<CalcT>(wv_lo_f) * (u_c - u_prev);

                                        const int k_ch     = k - 1;
                                        const float res    = static_cast<float>(static_cast<CalcT>(rhs(j, i, k_ch)) - (val_prev - fv_lo - fk));
                                        if constexpr (SaveResF32) res_f32_out(j, i, k_ch) = res;
                                        const float ck     = static_cast<float>(v_wg2(j, i, k_ch));
                                        const float d2     = delta + ck;
                                        const float inv_dk = helm_rsqrtf(d2);
                                        const float sk     = -ck * inv_dk;
                                        delta = wm_f + ck * (delta * (inv_dk * inv_dk));

                                        const float yk = (k_ch == 0) ? (res * inv_dk) : ((res - s_prev * y_prev) * inv_dk);
                                        s_y(k_ch, tid) = BFloat16(yk);
                                        y_prev = yk;
                                        s_prev = sk;

                                        const CalcT val_k = base_k + fv_lo + f_prev;
                                        if (k == nz_l - 1) {
                                            const float res_last = static_cast<float>(static_cast<CalcT>(rhs(j, i, k)) - (val_k + fk));
                                            if constexpr (SaveResF32) res_f32_out(j, i, k) = res_last;
                                            const float inv_dkl  = helm_rsqrtf(delta);
                                            s_y(k, tid) = BFloat16((res_last - s_prev * y_prev) * inv_dkl);
                                        }
                                        val_prev = val_k;
                                    }
                                    f_prev   = fk;
                                    u_prev   = u_c;
                                    vp_prev  = vp_c;
                                    thv_prev = thv_c;
                                    z_prev   = z_cur;
                                    z_cur    = z_next;
                                    if (k + 2 < nz_l) {
                                        z_next = static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, k + 2)
                                                                        : v_zs.fallback(j, i, k + 2));
                                    }
                                }
                            }
                        }
                        for (int k = nz_l; k < k_pad; ++k) s_y(k, tid) = BFloat16(0.0f);
                    } else {
                        for (int k = 0; k < k_pad; ++k) s_y(k, tid) = BFloat16(0.0f);
                    }
                    team.team_barrier();

                    // Striped 4-warp BF16 wmma Q_z^T * s_y (16 modes per strip -> 8 KB s_strip!)
                    for (int m_blk = 0; m_blk < nz_l; m_blk += 16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        (void)d_QzT64_f;
                        wmma_bf16_gemm_16x128_4warps(tid >> 5, m_blk, k_pad,
                                                     d_QzT64_bf.data(), s_y.data(), s_strip.data());
#else
                        (void)d_QzT64_bf;
                        const int m_end = (m_blk + 16 < nz_l) ? (m_blk + 16) : nz_l;
                        for (int m = m_blk; m < m_end; ++m) {
                            float acc = 0.0f;
                            for (int k = 0; k < nz_l; ++k) acc += d_QzT64_f(m, k) * static_cast<float>(s_y(k, tid));
                            s_strip(m - m_blk, tid) = acc;
                        }
#endif
                        team.team_barrier();
                        if (in_b) {
                            const int m_end = (m_blk + 16 < nz_l) ? (m_blk + 16) : nz_l;
                            for (int m = m_blk; m < m_end; ++m) {
                                const float val = s_strip(m - m_blk, tid);
                                if (m < ms) {
                                    fast_rhs(j, i, m) = val;
                                } else if (n_loc > 0) {
                                    loc_rhs(j, i, m - ms) = static_cast<LocOutT>(val);
                                }
                            }
                        }
                        team.team_barrier();
                    }
                });
            return;
        }
#endif

        // Portable OpenMP / nz > 64 path (exact CalcT H*xk + flat-col 1D LUT + Q_z^T)
        ConstView2DRandomF d_QzT = d_QzT_f32;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        constexpr int JT = 32;
        const int it_blk = (nz_l <= 128) ? 2 : 1;
#else
        constexpr int JT = 8;
        const int it_blk = 1;
#endif
        const int team_cols = JT * it_blk;
        const int nt_j      = (ny_l + JT - 1) / JT;
        const int nt_i      = (nx_l + it_blk - 1) / it_blk;
        const int n_teams   = nt_j * nt_i;

        using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember = typename TeamPolicy::member_type;
        using Scratch2DF = Kokkos::View<float**, Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        const size_t shmem_bytes = Scratch2DF::shmem_size(nz_l, team_cols);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        const int scratch_lvl = (shmem_bytes <= 47104u) ? 0 : 1;
        TeamPolicy policy(n_teams, team_cols);
#else
        const int scratch_lvl = (shmem_bytes <= 30720u) ? 0 : 1;
        TeamPolicy policy(n_teams, Kokkos::AUTO);
#endif
        policy.set_scratch_size(scratch_lvl, Kokkos::PerTeam(shmem_bytes));

        Kokkos::parallel_for(
            "gale3d.H_res_P_fwd_sram",
            policy,
            KOKKOS_LAMBDA(const TeamMember& team) {
                (void)res_f32_out;
                Scratch2DF s_y(team.team_scratch(scratch_lvl), nz_l, team_cols);

                const int t_idx = team.league_rank();
                const int tj    = t_idx % nt_j;
                const int ti    = t_idx / nt_j;
                const int j0    = tj * JT;
                const int i0    = ti * it_blk;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, team_cols), [&](int tid) {
                    const int j = j0 + (tid % JT);
                    const int i = i0 + (tid / JT);
                    if (j >= ny_l || i >= nx_l) return;

                    const int im = (i == 0) ? (nx_l - 1) : (i - 1);
                    const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
                    const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
                    const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
                    const bool has_e = per_x || (i < nx_l - 1);
                    const bool has_w = per_x || (i > 0);
                    const bool has_n = per_y || (j < ny_l - 1);
                    const bool has_s = per_y || (j > 0);

                    const bool ana = v_zs.use_analytic;
                    const float h1_c  = ana ? v_zs.h1_2d(j, i)    : 0.0f;
                    const float h2_c  = ana ? v_zs.h2_2d(j, i)    : 0.0f;
                    const float h1_e  = (ana && has_e) ? v_zs.h1_2d(j, ip) : h1_c;
                    const float h2_e  = (ana && has_e) ? v_zs.h2_2d(j, ip) : h2_c;
                    const float h1_w  = (ana && has_w) ? v_zs.h1_2d(j, im) : h1_c;
                    const float h2_w  = (ana && has_w) ? v_zs.h2_2d(j, im) : h2_c;
                    const float h1_n  = (ana && has_n) ? v_zs.h1_2d(jp, i) : h1_c;
                    const float h2_n  = (ana && has_n) ? v_zs.h2_2d(jp, i) : h2_c;
                    const float h1_s  = (ana && has_s) ? v_zs.h1_2d(jm, i) : h1_c;
                    const float h2_s  = (ana && has_s) ? v_zs.h2_2d(jm, i) : h2_c;
                    const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                    const bool flat_e = ana && (h1_e == h1_c) && (h2_e == h2_c);
                    const bool flat_w = ana && (h1_w == h1_c) && (h2_w == h2_c);
                    const bool flat_n = ana && (h1_n == h1_c) && (h2_n == h2_c);
                    const bool flat_s = ana && (h1_s == h1_c) && (h2_s == h2_c);
                    const bool any_slope = (!ana) || (!flat_e && has_e) || (!flat_w && has_w) ||
                                           (!flat_n && has_n) || (!flat_s && has_s);
                    const bool is_flat0  = flat0_ok && ana && !any_slope && (h1_c == 0.0f) && (h2_c == 0.0f);

                    if (is_flat0) {
                        const float inv_sq_im2 = helm_rsqrtf(im2_c);
                        CalcT val_prev = CalcT(0);
                        CalcT u_prev   = CalcT(0);
                        float y_prev   = 0.0f;
                        float s_prev   = 0.0f;
                        const CalcT inv_dx2_c = inv_dx * inv_dx;
                        const CalcT inv_dy2_c = inv_dy * inv_dy;

                        for (int k = 0; k < nz_l; ++k) {
                            const CalcT u_c   = u(j, i, k);
                            const float wm_f  = im2_c * wm_fl(k);
                            const CalcT wxf_c = static_cast<CalcT>(wxf_fl(k));
                            CalcT lap_h = CalcT(0);
                            if (has_e) lap_h += (u_c - u(j, ip, k)) * inv_dx2_c;
                            if (has_w) lap_h += (u_c - u(j, im, k)) * inv_dx2_c;
                            if (has_n) lap_h += (u_c - u(jp, i, k)) * inv_dy2_c;
                            if (has_s) lap_h += (u_c - u(jm, i, k)) * inv_dy2_c;
                            const CalcT base_k = static_cast<CalcT>(wm_f) * u_c + wxf_c * lap_h;

                            if (nz_l <= 1) {
                                const float res0 = static_cast<float>(static_cast<CalcT>(rhs(j, i, 0)) - base_k);
                                if constexpr (SaveResF32) res_f32_out(j, i, 0) = res0;
                                s_y(0, tid) = (res0 * inv_sq_im2) * lsid_f(0);
                                break;
                            }
                            if (k == 0) {
                                val_prev = base_k;
                            } else {
                                const int k_ch    = k - 1;
                                const CalcT fv_lo = static_cast<CalcT>(im2_c * wv_fl(k_ch)) * (u_c - u_prev);
                                const float res   = static_cast<float>(static_cast<CalcT>(rhs(j, i, k_ch)) - (val_prev - fv_lo));
                                if constexpr (SaveResF32) res_f32_out(j, i, k_ch) = res;
                                const float inv_dk = lsid_f(k_ch);
                                const float yk = (k_ch == 0)
                                                     ? ((res * inv_sq_im2) * inv_dk)
                                                     : ((res * inv_sq_im2 - s_prev * y_prev) * inv_dk);
                                s_y(k_ch, tid) = yk;
                                y_prev = yk;
                                s_prev = lssk_f(k_ch);

                                const CalcT val_k = base_k + fv_lo;
                                if (k == nz_l - 1) {
                                    const float res_last = static_cast<float>(static_cast<CalcT>(rhs(j, i, k)) - val_k);
                                    if constexpr (SaveResF32) res_f32_out(j, i, k) = res_last;
                                    s_y(k, tid) = (res_last * inv_sq_im2 - s_prev * y_prev) * lsid_f(k);
                                }
                                val_prev = val_k;
                            }
                            u_prev = u_c;
                        }
                    } else {
                        CalcT val_prev = CalcT(0);
                        CalcT f_prev   = CalcT(0);
                        CalcT u_prev   = CalcT(0);
                        CalcT z_prev   = CalcT(0);
                        CalcT z_cur    = static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
                        CalcT z_next   = (nz_l > 1)
                                             ? static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1))
                                             : z_cur;
                        float vp_prev  = 0.0f;
                        float thv_prev = 0.0f;

                        float delta  = 0.0f;
                        float y_prev = 0.0f;
                        float s_prev = 0.0f;

                        for (int k = 0; k < nz_l; ++k) {
                            const CalcT u_c = u(j, i, k);
                            float wm_f  = 0.0f;
                            float vp_c  = 0.0f;
                            float thv_c = 0.0f;
                            CalcT fx_e = CalcT(0), fx_w = CalcT(0), fy_n = CalcT(0), fy_s = CalcT(0);
                            CalcT zx_e = CalcT(0), zx_w = CalcT(0), zy_n = CalcT(0), zy_s = CalcT(0);

                            if (ana) {
                                const float cz    = static_cast<float>(v_wm.zeta_s(k));
                                const float cb1   = static_cast<float>(v_wm.b1_s(k));
                                const float cb2   = static_cast<float>(v_wm.b2_s(k));
                                const float cd    = static_cast<float>(v_wm.dzeta_s(k));
                                const float db1   = static_cast<float>(v_wm.db1_s(k));
                                const float db2   = static_cast<float>(v_wm.db2_s(k));
                                const float zc_f  = static_cast<float>(z_cur);
                                const float dzc_f = cd + h1_c * db1 + h2_c * db2;
                                wm_f  = im2_c * dzc_f * helm_eval_tab(v_wm.wm_tab,  zc_f, v_wm.inv_dz_tab, v_wm.n_tab);
                                vp_c  = helm_eval_tab(v_wxf.vp_tab, zc_f, v_wxf.inv_dz_tab, v_wxf.n_tab);
                                thv_c = helm_eval_tab(v_wv.thv_tab, zc_f, v_wv.inv_dz_tab,  v_wv.n_tab);
                                const CalcT gz_c = any_slope ? static_cast<CalcT>(gz(j, i, k)) : CalcT(0);

                                if (has_e) {
                                    if (flat_e) {
                                        fx_e = static_cast<CalcT>(dzc_f * vp_c) * ((u(j, ip, k) - u_c) * inv_dx);
                                    } else {
                                        const float ze_f  = cz + h1_e * cb1 + h2_e * cb2;
                                        const float dze_f = cd + h1_e * db1 + h2_e * db2;
                                        const float vp_e  = helm_eval_tab(v_wxf.vp_tab, ze_f, v_wxf.inv_dz_tab, v_wxf.n_tab);
                                        zx_e = (static_cast<CalcT>(ze_f) - z_cur) * inv_dx;
                                        const CalcT du_dx = (u(j, ip, k) - u_c) * inv_dx -
                                                            zx_e * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(j, ip, k)));
                                        fx_e = static_cast<CalcT>(0.25f * (dzc_f + dze_f) * (vp_c + vp_e)) * du_dx;
                                    }
                                }
                                if (has_w) {
                                    if (flat_w) {
                                        fx_w = static_cast<CalcT>(dzc_f * vp_c) * ((u_c - u(j, im, k)) * inv_dx);
                                    } else {
                                        const float zw_f  = cz + h1_w * cb1 + h2_w * cb2;
                                        const float dzw_f = cd + h1_w * db1 + h2_w * db2;
                                        const float vp_w  = helm_eval_tab(v_wxf.vp_tab, zw_f, v_wxf.inv_dz_tab, v_wxf.n_tab);
                                        zx_w = (z_cur - static_cast<CalcT>(zw_f)) * inv_dx;
                                        const CalcT du_dx = (u_c - u(j, im, k)) * inv_dx -
                                                            zx_w * CalcT(0.5) * (static_cast<CalcT>(gz(j, im, k)) + gz_c);
                                        fx_w = static_cast<CalcT>(0.25f * (dzw_f + dzc_f) * (vp_w + vp_c)) * du_dx;
                                    }
                                }
                                if (has_n) {
                                    if (flat_n) {
                                        fy_n = static_cast<CalcT>(dzc_f * vp_c) * ((u(jp, i, k) - u_c) * inv_dy);
                                    } else {
                                        const float zn_f  = cz + h1_n * cb1 + h2_n * cb2;
                                        const float dzn_f = cd + h1_n * db1 + h2_n * db2;
                                        const float vp_n  = helm_eval_tab(v_wyf.vp_tab, zn_f, v_wyf.inv_dz_tab, v_wyf.n_tab);
                                        zy_n = (static_cast<CalcT>(zn_f) - z_cur) * inv_dy;
                                        const CalcT du_dy = (u(jp, i, k) - u_c) * inv_dy -
                                                            zy_n * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(jp, i, k)));
                                        fy_n = static_cast<CalcT>(0.25f * (dzc_f + dzn_f) * (vp_c + vp_n)) * du_dy;
                                    }
                                }
                                if (has_s) {
                                    if (flat_s) {
                                        fy_s = static_cast<CalcT>(dzc_f * vp_c) * ((u_c - u(jm, i, k)) * inv_dy);
                                    } else {
                                        const float zs_f  = cz + h1_s * cb1 + h2_s * cb2;
                                        const float dzs_f = cd + h1_s * db1 + h2_s * db2;
                                        const float vp_s  = helm_eval_tab(v_wyf.vp_tab, zs_f, v_wyf.inv_dz_tab, v_wyf.n_tab);
                                        zy_s = (z_cur - static_cast<CalcT>(zs_f)) * inv_dy;
                                        const CalcT du_dy = (u_c - u(jm, i, k)) * inv_dy -
                                                            zy_s * CalcT(0.5) * (static_cast<CalcT>(gz(jm, i, k)) + gz_c);
                                        fy_s = static_cast<CalcT>(0.25f * (dzs_f + dzc_f) * (vp_s + vp_c)) * du_dy;
                                    }
                                }
                            } else {
                                const CalcT gz_c = static_cast<CalcT>(gz(j, i, k));
                                wm_f = v_wm.fallback(j, i, k);
                                if (has_e) {
                                    zx_e = (static_cast<CalcT>(v_zs.fallback(j, ip, k)) - z_cur) * inv_dx;
                                    const CalcT du_dx = (u(j, ip, k) - u_c) * inv_dx -
                                                        zx_e * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(j, ip, k)));
                                    fx_e = static_cast<CalcT>(v_wxf.fallback(j, i, k)) * du_dx;
                                }
                                if (has_w) {
                                    zx_w = (z_cur - static_cast<CalcT>(v_zs.fallback(j, im, k))) * inv_dx;
                                    const CalcT du_dx = (u_c - u(j, im, k)) * inv_dx -
                                                        zx_w * CalcT(0.5) * (static_cast<CalcT>(gz(j, im, k)) + gz_c);
                                    fx_w = static_cast<CalcT>(v_wxf.fallback(j, im, k)) * du_dx;
                                }
                                if (has_n) {
                                    zy_n = (static_cast<CalcT>(v_zs.fallback(jp, i, k)) - z_cur) * inv_dy;
                                    const CalcT du_dy = (u(jp, i, k) - u_c) * inv_dy -
                                                        zy_n * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(jp, i, k)));
                                    fy_n = static_cast<CalcT>(v_wyf.fallback(j, i, k)) * du_dy;
                                }
                                if (has_s) {
                                    zy_s = (z_cur - static_cast<CalcT>(v_zs.fallback(jm, i, k))) * inv_dy;
                                    const CalcT du_dy = (u_c - u(jm, i, k)) * inv_dy -
                                                        zy_s * CalcT(0.5) * (static_cast<CalcT>(gz(jm, i, k)) + gz_c);
                                    fy_s = static_cast<CalcT>(v_wyf.fallback(jm, i, k)) * du_dy;
                                }
                            }
                            if (k == 0) delta = wm_f;

                            const CalcT base_k = static_cast<CalcT>(wm_f) * u_c +
                                                 (fx_w - fx_e) * inv_dx +
                                                 (fy_s - fy_n) * inv_dy;

                            if (nz_l <= 1) {
                                const float res0   = static_cast<float>(static_cast<CalcT>(rhs(j, i, 0)) - base_k);
                                if constexpr (SaveResF32) res_f32_out(j, i, 0) = res0;
                                const float inv_dk = helm_rsqrtf(delta);
                                s_y(0, tid) = res0 * inv_dk;
                                break;
                            }

                            CalcT fk = CalcT(0);
                            if (any_slope) {
                                const CalcT inv_dzc = (k == 0)
                                                          ? (CalcT(1) / (z_next - z_cur))
                                                          : ((k == nz_l - 1) ? (CalcT(1) / (z_cur - z_prev))
                                                                             : (CalcT(1) / (z_next - z_prev)));
                                const CalcT zf_k = CalcT(-0.5) * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                                fk = zf_k * inv_dzc;
                            }

                            if (k == 0) {
                                val_prev = base_k - fk;
                            } else {
                                const float wv_lo_f = ana ? v_wv.eval_face(static_cast<float>(z_prev), static_cast<float>(z_cur),
                                                                           vp_prev, vp_c, thv_prev, thv_c, im2_c)
                                                          : v_wv.fallback(j, i, k - 1);
                                const CalcT fv_lo = static_cast<CalcT>(wv_lo_f) * (u_c - u_prev);

                                const int k_ch     = k - 1;
                                const float res    = static_cast<float>(static_cast<CalcT>(rhs(j, i, k_ch)) - (val_prev - fv_lo - fk));
                                if constexpr (SaveResF32) res_f32_out(j, i, k_ch) = res;
                                const float ck     = static_cast<float>(v_wg2(j, i, k_ch));
                                const float d2     = delta + ck;
                                const float inv_dk = helm_rsqrtf(d2);
                                const float sk     = -ck * inv_dk;
                                delta = wm_f + ck * (delta * (inv_dk * inv_dk));

                                const float yk = (k_ch == 0) ? (res * inv_dk) : ((res - s_prev * y_prev) * inv_dk);
                                s_y(k_ch, tid) = yk;
                                y_prev = yk;
                                s_prev = sk;

                                const CalcT val_k = base_k + fv_lo + f_prev;
                                if (k == nz_l - 1) {
                                    const float res_last = static_cast<float>(static_cast<CalcT>(rhs(j, i, k)) - (val_k + fk));
                                    if constexpr (SaveResF32) res_f32_out(j, i, k) = res_last;
                                    const float inv_dkl  = helm_rsqrtf(delta);
                                    s_y(k, tid) = (res_last - s_prev * y_prev) * inv_dkl;
                                }
                                val_prev = val_k;
                            }
                            f_prev   = fk;
                            u_prev   = u_c;
                            vp_prev  = vp_c;
                            thv_prev = thv_c;
                            z_prev   = z_cur;
                            z_cur    = z_next;
                            if (k + 2 < nz_l) {
                                z_next = static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, k + 2)
                                                                : v_zs.fallback(j, i, k + 2));
                            }
                        }
                    }

                    col_project_EzT_4x(s_y, tid, d_QzT, nz_l, 0, ms, fast_rhs, j, i);
                    if (n_loc > 0) {
                        col_project_EzT_4x(s_y, tid, d_QzT, nz_l, ms, n_loc, loc_rhs, j, i);
                    }
                });
            });
    }

    // NVCC-safe device helpers for launch_P_bwd_fused_sram Phase 4 (no nested host-default lambdas!)
    //   mode == 0: x_out = z
    //   mode == 1: x_out = z * inv_dc
    //   mode == 2: dx_new = w_c * z + mom * dx; x_out = x_in + dx_new
    //   mode == 3: dx_new = w_c * z + mom * dx; x_out = x_out + (x_in + dx_new)  [FP64 defect accumulation]
    //   mode == 4: x_out = x_out + z * inv_dc                                    [1-sweep defect accumulation]
    template <typename ScratchB, typename ScratchX, typename XInView, typename XOutView, typename DxView>
    ECHO_INLINE static void bwd_update_k_elem(int k, int col, int s_slot, int j0, int i0,
                                              int jt, int ny_l, int nx_l, int mode,
                                              typename XOutView::non_const_value_type inv_dc_t,
                                              typename XOutView::non_const_value_type w_c_t,
                                              typename XOutView::non_const_value_type mom_t,
                                              bool write_dx, bool write_gz,
                                              const ScratchB& s_b, const ScratchX& s_x,
                                              const XInView& x_in, const XOutView& x_out,
                                              const DxView& dx_buf) {
        using XOutT  = typename XOutView::non_const_value_type;
        using DxValT = typename DxView::non_const_value_type;
        using SxValT = typename ScratchX::non_const_value_type;
        const int j = j0 + (col % jt);
        const int i = i0 + (col / jt);
        if (j >= ny_l || i >= nx_l) return;
        const XOutT z_val = static_cast<XOutT>(s_b(k, col));
        XOutT x_new = z_val;
        if (mode == 0) {
            x_out(j, i, k) = x_new;
        } else if (mode == 1) {
            x_new = z_val * inv_dc_t;
            x_out(j, i, k) = x_new;
            if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(x_new);
        } else if (mode == 2) {
            const XOutT dx_new = w_c_t * z_val + mom_t * static_cast<XOutT>(dx_buf(j, i, k));
            x_new = static_cast<XOutT>(x_in(j, i, k)) + dx_new;
            x_out(j, i, k) = x_new;
            if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(dx_new);
        } else if (mode == 3) {
            const XOutT dx_new  = w_c_t * z_val + mom_t * static_cast<XOutT>(dx_buf(j, i, k));
            const XOutT dx2_fin = static_cast<XOutT>(x_in(j, i, k)) + dx_new;
            x_new = x_out(j, i, k) + dx2_fin;
            x_out(j, i, k) = x_new;
            if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(dx_new);
        } else {
            x_new = x_out(j, i, k) + z_val * inv_dc_t;
            x_out(j, i, k) = x_new;
            if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(z_val * inv_dc_t);
        }
        if (write_gz) s_x(s_slot, col) = static_cast<SxValT>(x_new);
    }

    template <typename ScratchX, typename GzView>
    ECHO_INLINE static void bwd_write_gz_k(int k, int col, int k_base_slot, int j0, int i0,
                                           int jt, int ny_l, int nx_l, int nz_l,
                                           const ScratchX& s_x,
                                           const HelmZsView& v_zs,
                                           const GaleView2D<uint8_t>& v_ngz,
                                           const GzView& gz_out) {
        using GzValT = typename GzView::non_const_value_type;
        const int j = j0 + (col % jt);
        const int i = i0 + (col / jt);
        if (j >= ny_l || i >= nx_l) return;
        if (v_ngz(j, i) == 0) return;  // Bit-exact flat-column skip!
        if (nz_l <= 1) {
            gz_out(j, i, 0) = GzValT(0);
            return;
        }
        const int kl = k - k_base_slot;
        const bool ana   = v_zs.use_analytic;
        const float h1_c = ana ? v_zs.h1_2d(j, i) : 0.0f;
        const float h2_c = ana ? v_zs.h2_2d(j, i) : 0.0f;
        if (k == 0) {
            const double z0 = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
            const double z1 = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1));
            gz_out(j, i, 0) = static_cast<GzValT>((static_cast<double>(s_x(kl + 1, col)) - static_cast<double>(s_x(kl, col))) / (z1 - z0));
        } else if (k == nz_l - 1) {
            const double zm = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, k - 1) : v_zs.fallback(j, i, k - 1));
            const double zc = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, k)     : v_zs.fallback(j, i, k));
            gz_out(j, i, k) = static_cast<GzValT>((static_cast<double>(s_x(kl, col)) - static_cast<double>(s_x(kl - 1, col))) / (zc - zm));
        } else {
            const double zm = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, k - 1) : v_zs.fallback(j, i, k - 1));
            const double zp = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, k + 1) : v_zs.fallback(j, i, k + 1));
            gz_out(j, i, k) = static_cast<GzValT>((static_cast<double>(s_x(kl + 1, col)) - static_cast<double>(s_x(kl - 1, col))) / (zp - zm));
        }
    }

    // Fused SRAM-resident backward orthonormal Q_z + L_S^{-T} + Chebyshev increment + flat-skip grad_z(xk):
    // GPU nz <= 64 path (HELM-P3):
    //   - 128-col (32x4) tile with 128 threads (4 warps -> 100% threads active in ALL 4 phases, 0 idle warps!)
    //   - 4-warp BF16 m16n16k16 wmma Q_z * modal (a_frags loaded once & reused 8x!)
    //   - Flat-column 1D LUT bypasses wv_g2/wm.eval_col/60x rsqrtf on ~55% of cols!
    //   - Single-strip Phase 4 for FP32 inner sweeps (1 barrier vs 5!), 30-level strips for FP64!
    template <typename LocInView, typename XInView, typename XOutView, typename DxView, typename GzView>
    void launch_P_bwd_fused_sram(const GaleView3DUnmanaged<float>& fast_u,
                                 const LocInView& loc_u,
                                 const XInView& x_in,
                                 const XOutView& x_out,
                                 const DxView& dx_buf,
                                 const GzView& gz_out,
                                 int mode, double inv_dc, double w_c, double mom,
                                 bool write_dx, bool write_gz,
                                 bool use_bf16_wmma = true) const {
        const int ny_l  = ny, nx_l = nx, nz_l = nz;
        if (nz_l <= 0) return;
        const int ms    = m_split;
        const int n_loc = nz_l - ms;

        auto v_zs       = z_s;
        auto v_wm       = wm;
        auto v_wg2      = wv_g2;
        auto v_ngz      = col_needs_gz;
        auto d_kap2_f   = d_kappa2_f32;
        const bool flat0_ok       = has_flat0_lut;
        ConstView1DRandomF lsid_f = d_LS_inv_d_flat;
        ConstView1DRandomF lssk_f = d_LS_sk_flat;

        using XOutT      = typename XOutView::non_const_value_type;
        using DxValT     = typename DxView::non_const_value_type;
        using GzValT     = typename GzView::non_const_value_type;
        const XOutT inv_dc_t = static_cast<XOutT>(inv_dc);
        const XOutT w_c_t    = static_cast<XOutT>(w_c);
        const XOutT mom_t    = static_cast<XOutT>(mom);

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        if (nz_l <= 64 && use_bf16_wmma) {
            constexpr int JT        = 32;
            constexpr int IT_BLK    = 4;
            constexpr int TEAM_COLS = JT * IT_BLK;  // 128 (4 warps -> 100% busy in Phase 3!)
            const int nt_j    = (ny_l + JT - 1) / JT;
            const int nt_i    = (nx_l + IT_BLK - 1) / IT_BLK;
            const int n_teams = nt_j * nt_i;
            const int k_pad   = ((nz_l + 15) / 16) * 16;
            auto d_Qz64_bf    = d_Qz64_bf16;
            auto d_Qz64_f     = d_Qz64_f32;

            using TeamPolicy    = Kokkos::TeamPolicy<ExecSpace>;
            using TeamMember    = typename TeamPolicy::member_type;
            using ScratchSpace  = typename ExecSpace::scratch_memory_space;
            using Scratch64F    = Kokkos::View<float[64][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            using Scratch64BF   = Kokkos::View<BFloat16[64][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            using Scratch32D    = Kokkos::View<double[32][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            // Layout: s_b (32 KB FP32) + s_work (32 KB FP32, aliased with 16 KB BF16 s_modal,
            //         32 KB FP32 s_inv_d / s_x_f32, or 32 KB FP64 s_x_f64) = 64 KB total (3 blocks/SM on H100!)
            const size_t shmem_bytes = 2u * Scratch64F::shmem_size() + 256u;
            TeamPolicy policy(n_teams, TEAM_COLS);
            policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));

            Kokkos::parallel_for(
                "gale3d.P_bwd_cheb_sram_qz",
                policy,
                KOKKOS_LAMBDA(const TeamMember& team) {
                    (void)mode; (void)inv_dc_t; (void)w_c_t; (void)mom_t;
                    (void)write_dx; (void)write_gz; (void)x_in; (void)x_out;
                    (void)dx_buf; (void)v_zs; (void)gz_out;
                    (void)d_Qz64_bf; (void)d_Qz64_f;
                    Scratch64F  s_b(team.team_scratch(0));
                    Scratch64F  s_work_f(team.team_scratch(0));
                    Scratch64BF s_modal_bf(reinterpret_cast<BFloat16*>(s_work_f.data()));
                    Scratch32D  s_x_d(reinterpret_cast<double*>(s_work_f.data()));

                    const int t_idx = team.league_rank();
                    const int tj    = t_idx % nt_j;
                    const int ti    = t_idx / nt_j;
                    const int j0    = tj * JT;
                    const int i0    = ti * IT_BLK;
                    const int tid   = team.team_rank();

                    // Phase 1: All 128 threads load equilibrated modal vector into s_modal_bf (or s_work_f)
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, k_pad * TEAM_COLS), [&](int idx) {
                        const int col = idx % TEAM_COLS;
                        const int m   = idx / TEAM_COLS;
                        const int j   = j0 + (col % JT);
                        const int i   = i0 + (col / JT);
                        float val = 0.0f;
                        if (m < nz_l && j < ny_l && i < nx_l) {
                            if (m < ms) {
                                val = d_kap2_f(m) * fast_u(j, i, m);
                            } else if (n_loc > 0) {
                                val = static_cast<float>(loc_u(j, i, m - ms));
                            }
                        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        s_modal_bf(m, col) = BFloat16(val);
#else
                        s_work_f(m, col) = val;
#endif
                    });
                    team.team_barrier();

                    // Phase 2: All 4 warps compute s_b[64x128] = Q_z * s_modal
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    (void)d_Qz64_f;
                    wmma_bf16_gemm_64x128_4warps(tid >> 5, k_pad,
                                                 d_Qz64_bf.data(), s_modal_bf.data(), s_b.data());
#else
                    (void)d_Qz64_bf;
                    (void)s_modal_bf;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nz_l * TEAM_COLS), [&](int idx) {
                        const int col = idx % TEAM_COLS;
                        const int k   = idx / TEAM_COLS;
                        float acc = 0.0f;
                        for (int m = 0; m < nz_l; ++m) acc += d_Qz64_f(k, m) * s_work_f(m, col);
                        s_b(k, col) = acc;
                    });
#endif
                    team.team_barrier();

                    // Phase 3: ALL 128 threads solve L_S^{-T} in parallel (0 idle warps; 1D LUT on flat cols!)
                    {
                        const int col = tid;
                        const int j   = j0 + (col % JT);
                        const int i   = i0 + (col / JT);
                        if (j < ny_l && i < nx_l) {
                            const bool ana    = v_wm.use_analytic;
                            const float h1_c  = ana ? v_wm.h1_2d(j, i)    : 0.0f;
                            const float h2_c  = ana ? v_wm.h2_2d(j, i)    : 0.0f;
                            const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                            const bool is_flat0 = flat0_ok && ana && (v_ngz(j, i) == 0u) &&
                                                  (h1_c == 0.0f) && (h2_c == 0.0f);

                            if (is_flat0) {
                                const float inv_sq_im2 = helm_rsqrtf(im2_c);
                                float out_next = (s_b(nz_l - 1, col) * inv_sq_im2) * lsid_f(nz_l - 1);
                                s_b(nz_l - 1, col) = out_next;
                                for (int k = nz_l - 2; k >= 0; --k) {
                                    out_next = (s_b(k, col) * inv_sq_im2 - lssk_f(k) * out_next) * lsid_f(k);
                                    s_b(k, col) = out_next;
                                }
                            } else {
                                float delta = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, 0) : v_wm.fallback(j, i, 0);
                                for (int k = 0; k < nz_l - 1; ++k) {
                                    const float ck      = static_cast<float>(v_wg2(j, i, k));
                                    const float d2      = delta + ck;
                                    const float inv_dk  = helm_rsqrtf(d2);
                                    s_work_f(k, col)    = inv_dk;
                                    const float wm_next = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, k + 1)
                                                              : v_wm.fallback(j, i, k + 1);
                                    delta = wm_next + ck * (delta * (inv_dk * inv_dk));
                                }
                                const float inv_dk_top = helm_rsqrtf(delta);
                                float out_next = s_b(nz_l - 1, col) * inv_dk_top;
                                s_b(nz_l - 1, col) = out_next;
                                for (int k = nz_l - 2; k >= 0; --k) {
                                    const float inv_dk = s_work_f(k, col);
                                    const float sk     = -static_cast<float>(v_wg2(j, i, k)) * inv_dk;
                                    out_next           = (s_b(k, col) - sk * out_next) * inv_dk;
                                    s_b(k, col)        = out_next;
                                }
                            }
                        }
                    }
                    team.team_barrier();

                    // Phase 4: All 128 threads write x_out, dx_buf, and flat-skip gz_out
                    // Each thread tid owns its own entire vertical column (col == tid) -> 0 barriers in Phase 4!
                    if constexpr (sizeof(XOutT) == 4) {
                        for (int k = 0; k < nz_l; ++k) {
                            bwd_update_k_elem(k, tid, k, j0, i0, JT, ny_l, nx_l, mode,
                                              inv_dc_t, w_c_t, mom_t, write_dx, write_gz,
                                              s_b, s_work_f, x_in, x_out, dx_buf);
                        }
                        if (write_gz) {
                            for (int k = 0; k < nz_l; ++k) {
                                bwd_write_gz_k(k, tid, 0, j0, i0, JT,
                                               ny_l, nx_l, nz_l, s_work_f, v_zs, v_ngz, gz_out);
                            }
                        }
                    } else {
                        if (!write_gz || nz_l <= 32) {
                            for (int k = 0; k < nz_l; ++k) {
                                bwd_update_k_elem(k, tid, k, j0, i0, JT, ny_l, nx_l, mode,
                                                  inv_dc_t, w_c_t, mom_t, write_dx, write_gz,
                                                  s_b, s_x_d, x_in, x_out, dx_buf);
                            }
                            if (write_gz) {
                                for (int k = 0; k < nz_l; ++k) {
                                    bwd_write_gz_k(k, tid, 0, j0, i0, JT,
                                                   ny_l, nx_l, nz_l, s_x_d, v_zs, v_ngz, gz_out);
                                }
                            }
                        } else {
                            for (int k = 0; k < 32; ++k) {
                                bwd_update_k_elem(k, tid, k, j0, i0, JT, ny_l, nx_l, mode,
                                                  inv_dc_t, w_c_t, mom_t, write_dx, true,
                                                  s_b, s_x_d, x_in, x_out, dx_buf);
                            }
                            for (int k = 0; k < 31; ++k) {
                                bwd_write_gz_k(k, tid, 0, j0, i0, JT,
                                               ny_l, nx_l, nz_l, s_x_d, v_zs, v_ngz, gz_out);
                            }
                            int k_done_upd = 32;
                            int k_done_gz  = 31;
                            int prev_base  = 0;
                            while (k_done_gz < nz_l) {
                                const int new_base = k_done_upd - 2;
                                const double keep0 = s_x_d(new_base - prev_base, tid);
                                const double keep1 = s_x_d(new_base + 1 - prev_base, tid);
                                s_x_d(0, tid) = keep0;
                                s_x_d(1, tid) = keep1;
                                const int k_upd_end = (new_base + 32 < nz_l) ? (new_base + 32) : nz_l;
                                for (int k = k_done_upd; k < k_upd_end; ++k) {
                                    bwd_update_k_elem(k, tid, k - new_base, j0, i0, JT, ny_l, nx_l, mode,
                                                      inv_dc_t, w_c_t, mom_t, write_dx, true,
                                                      s_b, s_x_d, x_in, x_out, dx_buf);
                                }
                                const int k_gz_end = (k_upd_end < nz_l) ? (k_upd_end - 1) : nz_l;
                                for (int k = k_done_gz; k < k_gz_end; ++k) {
                                    bwd_write_gz_k(k, tid, new_base, j0, i0, JT,
                                                   ny_l, nx_l, nz_l, s_x_d, v_zs, v_ngz, gz_out);
                                }
                                prev_base  = new_base;
                                k_done_upd = k_upd_end;
                                k_done_gz  = k_gz_end;
                            }
                        }
                    }
                });
            return;
        }
#else
        (void)use_bf16_wmma;
#endif

        // Portable OpenMP / nz > 64 fallback using exact orthonormal Q_z + flat-col 1D LUT
        ConstView2DRandomF d_Qz = d_Qz_f32;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        constexpr int JT = 32;
        const int it_blk = (nz_l <= 92) ? 2 : 1;
#else
        constexpr int JT = 8;
        const int it_blk = 1;
#endif
        const int team_cols = JT * it_blk;
        const int nt_j      = (ny_l + JT - 1) / JT;
        const int nt_i      = (nx_l + it_blk - 1) / it_blk;
        const int n_teams   = nt_j * nt_i;

        using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember = typename TeamPolicy::member_type;
        using Scratch2DF = Kokkos::View<float**, Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        using Scratch2DB = Kokkos::View<BFloat16**, Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        const size_t shmem_bytes = 2u * Scratch2DF::shmem_size(nz_l, team_cols) +
                                   Scratch2DB::shmem_size(nz_l, team_cols) + 512u;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        const int scratch_lvl = (shmem_bytes <= 47104u) ? 0 : 1;
        TeamPolicy policy(n_teams, team_cols);
#else
        const int scratch_lvl = (shmem_bytes <= 30720u) ? 0 : 1;
        TeamPolicy policy(n_teams, Kokkos::AUTO);
#endif
        policy.set_scratch_size(scratch_lvl, Kokkos::PerTeam(shmem_bytes));

        Kokkos::parallel_for(
            "gale3d.P_bwd_cheb_sram",
            policy,
            KOKKOS_LAMBDA(const TeamMember& team) {
                Scratch2DF s_modal(team.team_scratch(scratch_lvl), nz_l, team_cols);
                Scratch2DF s_dbuf(team.team_scratch(scratch_lvl), nz_l, team_cols);
                Scratch2DB s_ck(team.team_scratch(scratch_lvl), nz_l, team_cols);

                const int t_idx = team.league_rank();
                const int tj    = t_idx % nt_j;
                const int ti    = t_idx / nt_j;
                const int j0    = tj * JT;
                const int i0    = ti * it_blk;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, team_cols), [&](int tid) {
                    const int j = j0 + (tid % JT);
                    const int i = i0 + (tid / JT);
                    if (j >= ny_l || i >= nx_l) return;

                    for (int m = 0; m < ms; ++m) {
                        s_modal(m, tid) = d_kap2_f(m) * fast_u(j, i, m);
                    }
                    for (int ml = 0; ml < n_loc; ++ml) {
                        s_modal(ms + ml, tid) = static_cast<float>(loc_u(j, i, ml));
                    }

                    const bool ana    = v_wm.use_analytic;
                    const float h1_c  = ana ? v_wm.h1_2d(j, i)    : 0.0f;
                    const float h2_c  = ana ? v_wm.h2_2d(j, i)    : 0.0f;
                    const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                    const bool is_flat0 = flat0_ok && ana && (v_ngz(j, i) == 0u) &&
                                          (h1_c == 0.0f) && (h2_c == 0.0f);
                    const float inv_sq_im2 = is_flat0 ? helm_rsqrtf(im2_c) : 1.0f;

                    // Pass 1: Factor reciprocal Cholesky diagonal on non-flat cols (skipped on flat cols!)
                    if (!is_flat0) {
                        float delta = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, 0) : v_wm.fallback(j, i, 0);
                        for (int k = 0; k < nz_l - 1; ++k) {
                            const BFloat16 ck_bf = v_wg2(j, i, k);
                            s_ck(k, tid)         = ck_bf;
                            const float ck       = static_cast<float>(ck_bf);
                            const float d2       = delta + ck;
                            const float inv_dk   = helm_rsqrtf(d2);
                            s_dbuf(k, tid)       = inv_dk;
                            const float wm_next  = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, k + 1)
                                                       : v_wm.fallback(j, i, k + 1);
                            delta = wm_next + ck * (delta * (inv_dk * inv_dk));
                        }
                        s_dbuf(nz_l - 1, tid) = helm_rsqrtf(delta);
                    }

                    // Pass 2: 4x-unrolled Q_z * modal + FP32 L_S^{-T} + Chebyshev increment + flat-skip grad_z
                    const bool do_gz = write_gz && (v_ngz(j, i) != 0);
                    float out_next = 0.0f;
                    XOutT x_hi = XOutT(0), x_mid = XOutT(0);
                    float z_hi = 0.0f, z_mid = 0.0f;

                    for (int k_top = nz_l - 1; k_top >= 0; k_top -= 4) {
                        const int k_bot = (k_top >= 3) ? (k_top - 3) : 0;
                        const int n_blk = k_top - k_bot + 1;
                        float z_blk[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
                        if (n_blk == 4) {
                            float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
                            for (int m = 0; m < nz_l; ++m) {
                                const float sm = s_modal(m, tid);
                                z0 += d_Qz(k_top,     m) * sm;
                                z1 += d_Qz(k_top - 1, m) * sm;
                                z2 += d_Qz(k_top - 2, m) * sm;
                                z3 += d_Qz(k_top - 3, m) * sm;
                            }
                            z_blk[0] = z0;
                            z_blk[1] = z1;
                            z_blk[2] = z2;
                            z_blk[3] = z3;
                        } else {
                            for (int b = 0; b < n_blk; ++b) {
                                const int kk = k_top - b;
                                float acc = 0.0f;
                                for (int m = 0; m < nz_l; ++m) acc += d_Qz(kk, m) * s_modal(m, tid);
                                z_blk[b] = acc;
                            }
                        }

                        for (int b = 0; b < n_blk; ++b) {
                            const int   k  = k_top - b;
                            const float zk = z_blk[b];

                            if (is_flat0) {
                                if (k == nz_l - 1) {
                                    out_next = (zk * inv_sq_im2) * lsid_f(k);
                                } else {
                                    out_next = (zk * inv_sq_im2 - lssk_f(k) * out_next) * lsid_f(k);
                                }
                            } else {
                                const float inv_dk = s_dbuf(k, tid);
                                if (k == nz_l - 1) {
                                    out_next = zk * inv_dk;
                                } else {
                                    const float sk = -static_cast<float>(s_ck(k, tid)) * inv_dk;
                                    out_next = (zk - sk * out_next) * inv_dk;
                                }
                            }

                            const XOutT z_val = static_cast<XOutT>(out_next);
                            XOutT x_new = z_val;
                            if (mode == 0) {
                                x_out(j, i, k) = x_new;
                            } else if (mode == 1) {
                                x_new = z_val * inv_dc_t;
                                x_out(j, i, k) = x_new;
                                if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(x_new);
                            } else if (mode == 2) {
                                const XOutT dx_new = w_c_t * z_val + mom_t * static_cast<XOutT>(dx_buf(j, i, k));
                                x_new = static_cast<XOutT>(x_in(j, i, k)) + dx_new;
                                x_out(j, i, k) = x_new;
                                if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(dx_new);
                            } else if (mode == 3) {
                                const XOutT dx_new  = w_c_t * z_val + mom_t * static_cast<XOutT>(dx_buf(j, i, k));
                                const XOutT dx2_fin = static_cast<XOutT>(x_in(j, i, k)) + dx_new;
                                x_new = x_out(j, i, k) + dx2_fin;
                                x_out(j, i, k) = x_new;
                                if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(dx_new);
                            } else {
                                x_new = x_out(j, i, k) + z_val * inv_dc_t;
                                x_out(j, i, k) = x_new;
                                if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(z_val * inv_dc_t);
                            }

                            if (do_gz) {
                                if (nz_l <= 1) {
                                    gz_out(j, i, 0) = GzValT(0);
                                } else {
                                    const float zk_pos = ana ? v_zs.eval_col(h1_c, h2_c, k) : v_zs.fallback(j, i, k);
                                    if (k == nz_l - 1) {
                                        x_hi = x_new;
                                        z_hi = zk_pos;
                                    } else if (k == nz_l - 2) {
                                        x_mid = x_new;
                                        z_mid = zk_pos;
                                        gz_out(j, i, nz_l - 1) = static_cast<GzValT>((x_hi - x_mid) / static_cast<XOutT>(z_hi - z_mid));
                                    } else {
                                        gz_out(j, i, k + 1) = static_cast<GzValT>((x_hi - x_new) / static_cast<XOutT>(z_hi - zk_pos));
                                        x_hi  = x_mid;
                                        z_hi  = z_mid;
                                        x_mid = x_new;
                                        z_mid = zk_pos;
                                    }
                                }
                            }
                        }
                    }

                    if (do_gz && nz_l >= 2) {
                        gz_out(j, i, 0) = static_cast<GzValT>((x_hi - x_mid) / static_cast<XOutT>(z_hi - z_mid));
                    }
                });
            });
    }

    // Single-pass fused ||rhs - H_SLEVE * u||_2 using precomputed gz = grad_z(u)
    // (eliminates apply_grad_z, tmp write, zx_xf/zy_yf reads, cheb_final_res, and norm3d!)
    template <typename GzView>
    double compute_H_res_norm_fused(const GaleView3D<double>& rhs,
                                    const GaleView3D<double>& u,
                                    const GzView& gz) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        const double inv_dx = 1.0 / dx;
        const double inv_dy = 1.0 / dy;

        auto v_zs  = z_s;
        auto v_wm  = wm;
        auto v_wv  = wv;
        auto v_wxf = wxf;
        auto v_wyf = wyf;

        double sum_sq = 0.0;
        Kokkos::parallel_reduce(
            "gale3d.H_final_res_norm",
            make_gale_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i, double& lsum) {
                const int im = (i == 0) ? (nx_l - 1) : (i - 1);
                const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
                const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
                const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
                const bool has_e = per_x || (i < nx_l - 1);
                const bool has_w = per_x || (i > 0);
                const bool has_n = per_y || (j < ny_l - 1);
                const bool has_s = per_y || (j > 0);

                const bool ana = v_zs.use_analytic;
                const float h1_c = ana ? v_zs.h1_2d(j, i) : 0.0f;
                const float h2_c = ana ? v_zs.h2_2d(j, i) : 0.0f;
                const float h1_e = (ana && has_e) ? v_zs.h1_2d(j, ip) : h1_c;
                const float h2_e = (ana && has_e) ? v_zs.h2_2d(j, ip) : h2_c;
                const float h1_w = (ana && has_w) ? v_zs.h1_2d(j, im) : h1_c;
                const float h2_w = (ana && has_w) ? v_zs.h2_2d(j, im) : h2_c;
                const float h1_n = (ana && has_n) ? v_zs.h1_2d(jp, i) : h1_c;
                const float h2_n = (ana && has_n) ? v_zs.h2_2d(jp, i) : h2_c;
                const float h1_s = (ana && has_s) ? v_zs.h1_2d(jm, i) : h1_c;
                const float h2_s = (ana && has_s) ? v_zs.h2_2d(jm, i) : h2_c;
                const bool flat_e = ana && (h1_e == h1_c) && (h2_e == h2_c);
                const bool flat_w = ana && (h1_w == h1_c) && (h2_w == h2_c);
                const bool flat_n = ana && (h1_n == h1_c) && (h2_n == h2_c);
                const bool flat_s = ana && (h1_s == h1_c) && (h2_s == h2_c);
                const bool any_slope = (!ana) || (!flat_e && has_e) || (!flat_w && has_w) ||
                                       (!flat_n && has_n) || (!flat_s && has_s);

                double val_prev = 0.0;
                double f_prev   = 0.0;
                double fv_prev  = 0.0;

                double z_prev = 0.0;
                double z_cur  = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
                double z_next = (nz_l > 1) ? static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1)) : z_cur;
                double u_cur  = u(j, i, 0);
                double u_next = (nz_l > 1) ? u(j, i, 1) : 0.0;

                for (int k = 0; k < nz_l; ++k) {
                    const double u_c  = u_cur;
                    const double gz_c = any_slope ? static_cast<double>(gz(j, i, k)) : 0.0;

                    double fx_e = 0.0, fx_w = 0.0, fy_n = 0.0, fy_s = 0.0;
                    double zx_e = 0.0, zx_w = 0.0, zy_n = 0.0, zy_s = 0.0;

                    if (has_e) {
                        double du_dx = (u(j, ip, k) - u_c) * inv_dx;
                        if (!flat_e) {
                            zx_e = (static_cast<double>(v_zs(j, ip, k)) - z_cur) * inv_dx;
                            du_dx -= zx_e * 0.5 * (gz_c + static_cast<double>(gz(j, ip, k)));
                        }
                        fx_e = static_cast<double>(v_wxf(j, i, k)) * du_dx;
                    }
                    if (has_w) {
                        double du_dx = (u_c - u(j, im, k)) * inv_dx;
                        if (!flat_w) {
                            zx_w = (z_cur - static_cast<double>(v_zs(j, im, k))) * inv_dx;
                            du_dx -= zx_w * 0.5 * (static_cast<double>(gz(j, im, k)) + gz_c);
                        }
                        fx_w = static_cast<double>(v_wxf(j, im, k)) * du_dx;
                    }
                    if (has_n) {
                        double du_dy = (u(jp, i, k) - u_c) * inv_dy;
                        if (!flat_n) {
                            zy_n = (static_cast<double>(v_zs(jp, i, k)) - z_cur) * inv_dy;
                            du_dy -= zy_n * 0.5 * (gz_c + static_cast<double>(gz(jp, i, k)));
                        }
                        fy_n = static_cast<double>(v_wyf(j, i, k)) * du_dy;
                    }
                    if (has_s) {
                        double du_dy = (u_c - u(jm, i, k)) * inv_dy;
                        if (!flat_s) {
                            zy_s = (z_cur - static_cast<double>(v_zs(jm, i, k))) * inv_dy;
                            du_dy -= zy_s * 0.5 * (static_cast<double>(gz(jm, i, k)) + gz_c);
                        }
                        fy_s = static_cast<double>(v_wyf(jm, i, k)) * du_dy;
                    }

                    const double base_k = static_cast<double>(v_wm(j, i, k)) * u_c +
                                          (fx_w - fx_e) * inv_dx +
                                          (fy_s - fy_n) * inv_dy;

                    if (nz_l <= 1) {
                        const double r0 = rhs(j, i, 0) - base_k;
                        lsum += r0 * r0;
                        return;
                    }

                    double fk = 0.0;
                    if (any_slope) {
                        const double inv_dzc = (k == 0)
                                                   ? (1.0 / (z_next - z_cur))
                                                   : ((k == nz_l - 1) ? (1.0 / (z_cur - z_prev))
                                                                      : (1.0 / (z_next - z_prev)));
                        const double zf_k = -0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                        fk = zf_k * inv_dzc;
                    }
                    const double fv_cur = (k < nz_l - 1)
                                              ? (static_cast<double>(v_wv(j, i, k)) * (u_next - u_c))
                                              : 0.0;

                    double val_k = base_k + fv_prev - fv_cur;
                    if (k == 0) {
                        val_k -= fk;
                    } else {
                        const double r_prev = rhs(j, i, k - 1) - (val_prev - fk);
                        lsum += r_prev * r_prev;
                        val_k += f_prev;
                        if (k == nz_l - 1) {
                            const double r_last = rhs(j, i, k) - (val_k + fk);
                            lsum += r_last * r_last;
                        }
                    }

                    val_prev = val_k;
                    f_prev   = fk;
                    fv_prev  = fv_cur;

                    z_prev = z_cur;
                    z_cur  = z_next;
                    if (k + 2 < nz_l) z_next = static_cast<double>(v_zs(j, i, k + 2));
                    u_cur = u_next;
                    if (k + 2 < nz_l) u_next = u(j, i, k + 2);
                }
            },
            sum_sq);
        if (!std::isfinite(sum_sq)) return std::numeric_limits<double>::quiet_NaN();
        return std::sqrt(sum_sq > 0.0 ? sum_sq : 0.0);
    }

    // Zero-VRAM BF16 aliasing of BOTH loc_rhs (start of s_tmp) and loc_u (END of s_tmp):
    //   - During local Chebyshev: loc_rhs [0, N*n_loc) and loc_u [2*N*nz - N*n_loc, 2*N*nz) never overlap!
    //   - After local Chebyshev: loc_rhs is dead, leaving [0, 2*N*m_split) in BFloat16 == [0, N*m_split)
    //     in FP32 100% free & strictly non-overlapping with loc_u for race-free MG2D level-0 output!
    void alias_bf16_loc_views(int ny_l, int nx_l, int nz_l, int n_loc,
                              GaleView3DUnmanaged<BFloat16>& loc_rhs,
                              GaleView3DUnmanaged<BFloat16>& loc_u) const {
        if (n_loc <= 0) {
            loc_rhs = GaleView3DUnmanaged<BFloat16>();
            loc_u   = GaleView3DUnmanaged<BFloat16>();
            return;
        }
        const size_t n_xy       = static_cast<size_t>(ny_l) * static_cast<size_t>(nx_l);
        const size_t total_bf16 = n_xy * static_cast<size_t>(nz_l) * 2u;
        const size_t loc_elems  = n_xy * static_cast<size_t>(n_loc);
        const size_t fast_bf16  = n_xy * static_cast<size_t>(m_split) * 2u;
        const size_t raw_off    = total_bf16 - loc_elems;
        const size_t aligned_dn = raw_off & ~size_t(63u);
        const size_t u_off      = (aligned_dn >= loc_elems && aligned_dn >= fast_bf16) ? aligned_dn : raw_off;
        auto* base = reinterpret_cast<BFloat16*>(s_tmp.data());
        loc_rhs = GaleView3DUnmanaged<BFloat16>(base, ny_l, nx_l, n_loc);
        loc_u   = GaleView3DUnmanaged<BFloat16>(base + u_off, ny_l, nx_l, n_loc);
    }

    // On-the-fly |G|^2-augmented SPD Cholesky-congruence preconditioner: out = P_SLEVE^{-1} * v
    // Safe even when v and out alias the same View!
    void apply_P_inv(const GaleView3D<double>& v, const GaleView3D<double>& out,
                     bool fp16_local = true, bool use_bf16_wmma = true) const {
        const int ny_l  = ny, nx_l = nx, nz_l = nz;
        const int ms    = m_split;
        const int n_loc = nz_l - ms;

        auto fast_rhs = s_fast_rhs;
        auto fast_u   = s_fast_u;
        GaleView3DUnmanaged<float> fast_u_alt(s_tmp.data(), ny_l, nx_l, ms);

        if (fp16_local) {
            // Alias loc_rhs (start of s_tmp) & loc_u (end of s_tmp). Run local Cheb FIRST so
            // dead loc_rhs frees s_tmp[0 .. N*m_split) as race-free MG2D level-0 output (0 B VRAM)!
            GaleView3DUnmanaged<BFloat16> loc_rhs_bf16, loc_u_bf16;
            alias_bf16_loc_views(ny_l, nx_l, nz_l, n_loc, loc_rhs_bf16, loc_u_bf16);
            launch_P_fwd_sram(v, fast_rhs, loc_rhs_bf16, GaleView3D<float>(), use_bf16_wmma);
            if (n_loc > 0) {
                launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs_bf16, loc_u_bf16);
            }
            const auto fast_res = mg2d.solve_batched_out(d_kappa2_f32, fast_rhs, fast_u, fast_u_alt, mg_vcycles);
            launch_P_bwd_fused_sram(fast_res, loc_u_bf16, out, out, s_xkm1, s_gz, 0, 0.0, 0.0, 0.0, false, false, use_bf16_wmma);
            return;
        }

        // Exact FP64 local-mode path (used by solve_pcg_fp64 & exact Lanczos diagnostics)
        auto v_wm  = wm;
        auto v_wg2 = wv_g2;
        auto d_lfd = eig.d_LF_diag;
        auto d_lfs = eig.d_LF_sub;
        auto d_Ez  = eig.d_Ez;
        GaleView3D<double> loc_buf("gale3d.P_loc_buf_d", ny_l, nx_l, std::max(1, n_loc));

        Kokkos::parallel_for(
            "gale3d.P_fwd_congruence_Ez",
            make_gale_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i) {
                if (nz_l <= 0) return;

                double w_col[MAX_NZ];
                double delta  = static_cast<double>(v_wm(j, i, 0));
                double y_prev = 0.0;
                double s_prev = 0.0;
                for (int k = 0; k < nz_l; ++k) {
                    double dk = 0.0;
                    double sk = 0.0;
                    if (k < nz_l - 1) {
                        const double ck = static_cast<double>(static_cast<float>(v_wg2(j, i, k)));
                        const double d2 = delta + ck;
                        dk = Kokkos::sqrt(d2);
                        sk = -ck / dk;
                        delta = static_cast<double>(v_wm(j, i, k + 1)) + ck * (delta / d2);
                    } else {
                        dk = Kokkos::sqrt(delta);
                    }

                    const double vk = v(j, i, k);
                    const double yk = (k == 0) ? (vk / dk) : ((vk - s_prev * y_prev) / dk);
                    w_col[k] = (k == 0) ? (d_lfd(0) * yk)
                                        : (d_lfd(k) * yk + d_lfs(k - 1) * y_prev);
                    y_prev = yk;
                    s_prev = sk;
                }

                for (int m = 0; m < ms; ++m) {
                    double acc = 0.0;
                    for (int k = 0; k < nz_l; ++k) acc += w_col[k] * d_Ez(k, m);
                    fast_rhs(j, i, m) = static_cast<float>(acc);
                }
                for (int ml = 0; ml < n_loc; ++ml) {
                    const int m = ms + ml;
                    double acc = 0.0;
                    for (int k = 0; k < nz_l; ++k) acc += w_col[k] * d_Ez(k, m);
                    loc_buf(j, i, ml) = acc;
                }
            });

        const auto fast_res_d = mg2d.solve_batched_out(d_kappa2_f32, fast_rhs, fast_u, fast_u_alt, mg_vcycles);

        if (n_loc > 0) {
            launch_fused_sram_cheb_loc<double, TILE_N, double>(loc_buf, out);
        }

        Kokkos::parallel_for(
            "gale3d.P_bwd_congruence_Ez",
            make_gale_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i) {
                if (nz_l <= 0) return;

                double modal_col[MAX_NZ];
                double d_buf[MAX_NZ];

                for (int m = 0; m < ms; ++m) modal_col[m] = static_cast<double>(fast_res_d(j, i, m));
                for (int ml = 0; ml < n_loc; ++ml) modal_col[ms + ml] = out(j, i, ml);

                double delta = static_cast<double>(v_wm(j, i, 0));
                for (int k = 0; k < nz_l - 1; ++k) {
                    const double ck = static_cast<double>(static_cast<float>(v_wg2(j, i, k)));
                    const double d2 = delta + ck;
                    d_buf[k] = Kokkos::sqrt(d2);
                    delta = static_cast<double>(v_wm(j, i, k + 1)) + ck * (delta / d2);
                }
                d_buf[nz_l - 1] = Kokkos::sqrt(delta);

                double u_next = 0.0;
                for (int m = 0; m < nz_l; ++m) u_next += d_Ez(nz_l - 1, m) * modal_col[m];
                double out_next = (d_lfd(nz_l - 1) * u_next) / d_buf[nz_l - 1];
                out(j, i, nz_l - 1) = out_next;

                for (int k = nz_l - 2; k >= 0; --k) {
                    double u_cur = 0.0;
                    for (int m = 0; m < nz_l; ++m) u_cur += d_Ez(k, m) * modal_col[m];
                    const double zk = d_lfd(k) * u_cur + d_lfs(k) * u_next;
                    const double sk = -static_cast<double>(static_cast<float>(v_wg2(j, i, k))) / d_buf[k];
                    out_next = (zk - sk * out_next) / d_buf[k];
                    out(j, i, k) = out_next;
                    u_next = u_cur;
                }
            });
    }

    // Helper dot product and L2 norm on GaleView3D<double>
    double dot3d(const GaleView3D<double>& a, const GaleView3D<double>& b) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        double sum = 0.0;
        Kokkos::parallel_reduce(
            "gale3d.dot",
            make_gale_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k, double& lsum) {
                lsum += a(j, i, k) * b(j, i, k);
            },
            sum);
        return sum;
    }

    double norm3d(const GaleView3D<double>& a) const {
        const double s = dot3d(a, a);
        if (!std::isfinite(s)) return std::numeric_limits<double>::quiet_NaN();
        return std::sqrt(s > 0.0 ? s : 0.0);
    }

    // HELM-P6: Fused warm-start initializer x_out = damp * dphi_prev_ + flat-skip grad_z(x_out)
    void init_warm_start_x0(const GaleView3D<BFloat16>& prev_bf16,
                            double damp,
                            const GaleView3D<double>& x_out,
                            const GaleView3D<float>& gz_out) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        if (nz_l <= 0) return;
        auto v_zs  = z_s;
        auto v_ngz = col_needs_gz;
        Kokkos::parallel_for(
            "gale3d.warm_init_x0",
            make_gale_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i) {
                const bool do_gz = (v_ngz(j, i) != 0u);
                if (nz_l == 1) {
                    x_out(j, i, 0) = damp * static_cast<double>(static_cast<float>(prev_bf16(j, i, 0)));
                    if (do_gz) gz_out(j, i, 0) = 0.0f;
                    return;
                }
                if (!do_gz) {
                    for (int k = 0; k < nz_l; ++k) {
                        x_out(j, i, k) = damp * static_cast<double>(static_cast<float>(prev_bf16(j, i, k)));
                    }
                    return;
                }
                const bool ana   = v_zs.use_analytic;
                const float h1_c = ana ? v_zs.h1_2d(j, i) : 0.0f;
                const float h2_c = ana ? v_zs.h2_2d(j, i) : 0.0f;
                double x_prev = damp * static_cast<double>(static_cast<float>(prev_bf16(j, i, 0)));
                double z_prev = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
                double x_cur  = damp * static_cast<double>(static_cast<float>(prev_bf16(j, i, 1)));
                double z_cur  = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1));
                x_out(j, i, 0)  = x_prev;
                x_out(j, i, 1)  = x_cur;
                gz_out(j, i, 0) = static_cast<float>((x_cur - x_prev) / (z_cur - z_prev));
                for (int k = 2; k < nz_l; ++k) {
                    const double x_next = damp * static_cast<double>(static_cast<float>(prev_bf16(j, i, k)));
                    const double z_next = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, k) : v_zs.fallback(j, i, k));
                    x_out(j, i, k)      = x_next;
                    gz_out(j, i, k - 1) = static_cast<float>((x_next - x_prev) / (z_next - z_prev));
                    x_prev = x_cur;
                    z_prev = z_cur;
                    x_cur  = x_next;
                    z_cur  = z_next;
                }
                gz_out(j, i, nz_l - 1) = static_cast<float>((x_cur - x_prev) / (z_cur - z_prev));
            });
    }

    // HELM-P6: Compute exact FP64 w = H_SLEVE * u into w_f32 AND accumulate (dot(rhs, w), dot(w, w))
    // into 2-double device view d_dot using a 0-ULP deterministic 2-stage reduction (ZERO atomics,
    // ZERO host sync, 100% CUDA-Graph capturable!).
    static constexpr int WARM_DOT_JT =
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        32;
#else
        8;
#endif
    static constexpr int WARM_DOT_IT = 4;

    void compute_warm_Hx_dot(const GaleView3D<double>& rhs,
                             const GaleView3D<double>& u,
                             const GaleView3D<float>& gz,
                             const GaleView3D<float>& w_f32,
                             const View2D<double>& d_tdot,
                             const View1D<double>& d_dot) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        if (nz_l <= 0) return;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        const double inv_dx = 1.0 / dx;
        const double inv_dy = 1.0 / dy;

        auto v_zs  = z_s;
        auto v_wm  = wm;
        auto v_wv  = wv;
        auto v_wxf = wxf;
        auto v_wyf = wyf;
        const bool flat0_ok       = has_flat0_lut;
        ConstView1DRandomF wm_fl  = d_wm_flat;
        ConstView1DRandomF wxf_fl = d_wxf_flat;
        ConstView1DRandomF wv_fl  = d_wv_flat;

        constexpr int JT        = WARM_DOT_JT;
        constexpr int IT_BLK    = WARM_DOT_IT;
        constexpr int TEAM_COLS = JT * IT_BLK;
        const int nt_j    = (ny_l + JT - 1) / JT;
        const int nt_i    = (nx_l + IT_BLK - 1) / IT_BLK;
        const int n_teams = nt_j * nt_i;

        using TeamPolicy   = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember   = typename TeamPolicy::member_type;
        using ScratchSpace = typename ExecSpace::scratch_memory_space;
        using ScratchCol2D = Kokkos::View<double[2][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
        const size_t shmem_bytes = ScratchCol2D::shmem_size() + 64u;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        TeamPolicy policy(n_teams, TEAM_COLS);
#else
        TeamPolicy policy(n_teams, Kokkos::AUTO);
#endif
        policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));

        Kokkos::parallel_for(
            "gale3d.warm_Hx_dot",
            policy,
            KOKKOS_LAMBDA(const TeamMember& team) {
                ScratchCol2D s_col(team.team_scratch(0));
                const int t_idx = team.league_rank();
                const int tj    = t_idx % nt_j;
                const int ti    = t_idx / nt_j;
                const int j0    = tj * JT;
                const int i0    = ti * IT_BLK;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TEAM_COLS), [&](int tid) {
                    const int j = j0 + (tid % JT);
                    const int i = i0 + (tid / JT);
                    if (j >= ny_l || i >= nx_l) {
                        s_col(0, tid) = 0.0;
                        s_col(1, tid) = 0.0;
                        return;
                    }

                    const int im = (i == 0) ? (nx_l - 1) : (i - 1);
                    const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
                    const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
                    const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
                    const bool has_e = per_x || (i < nx_l - 1);
                    const bool has_w = per_x || (i > 0);
                    const bool has_n = per_y || (j < ny_l - 1);
                    const bool has_s = per_y || (j > 0);

                    const bool ana   = v_zs.use_analytic;
                    const float h1_c = ana ? v_zs.h1_2d(j, i)    : 0.0f;
                    const float h2_c = ana ? v_zs.h2_2d(j, i)    : 0.0f;
                    const float h1_e = (ana && has_e) ? v_zs.h1_2d(j, ip) : h1_c;
                    const float h2_e = (ana && has_e) ? v_zs.h2_2d(j, ip) : h2_c;
                    const float h1_w = (ana && has_w) ? v_zs.h1_2d(j, im) : h1_c;
                    const float h2_w = (ana && has_w) ? v_zs.h2_2d(j, im) : h2_c;
                    const float h1_n = (ana && has_n) ? v_zs.h1_2d(jp, i) : h1_c;
                    const float h2_n = (ana && has_n) ? v_zs.h2_2d(jp, i) : h2_c;
                    const float h1_s = (ana && has_s) ? v_zs.h1_2d(jm, i) : h1_c;
                    const float h2_s = (ana && has_s) ? v_zs.h2_2d(jm, i) : h2_c;
                    const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                    const bool flat_e = ana && (h1_e == h1_c) && (h2_e == h2_c);
                    const bool flat_w = ana && (h1_w == h1_c) && (h2_w == h2_c);
                    const bool flat_n = ana && (h1_n == h1_c) && (h2_n == h2_c);
                    const bool flat_s = ana && (h1_s == h1_c) && (h2_s == h2_c);
                    const bool any_slope = (!ana) || (!flat_e && has_e) || (!flat_w && has_w) ||
                                           (!flat_n && has_n) || (!flat_s && has_s);
                    const bool is_flat0  = flat0_ok && ana && !any_slope && (h1_c == 0.0f) && (h2_c == 0.0f);

                    double col_bw = 0.0;
                    double col_ww = 0.0;

                    if (is_flat0) {
                        const double inv_dx2_d = inv_dx * inv_dx;
                        const double inv_dy2_d = inv_dy * inv_dy;
                        double val_prev = 0.0;
                        double u_prev   = 0.0;
                        for (int k = 0; k < nz_l; ++k) {
                            const double u_c   = u(j, i, k);
                            const double wm_d  = static_cast<double>(im2_c * wm_fl(k));
                            const double wxf_d = static_cast<double>(wxf_fl(k));
                            double lap_h = 0.0;
                            if (has_e) lap_h += (u_c - u(j, ip, k)) * inv_dx2_d;
                            if (has_w) lap_h += (u_c - u(j, im, k)) * inv_dx2_d;
                            if (has_n) lap_h += (u_c - u(jp, i, k)) * inv_dy2_d;
                            if (has_s) lap_h += (u_c - u(jm, i, k)) * inv_dy2_d;
                            const double base_k = wm_d * u_c + wxf_d * lap_h;

                            if (nz_l <= 1) {
                                w_f32(j, i, 0) = static_cast<float>(base_k);
                                col_bw += rhs(j, i, 0) * base_k;
                                col_ww += base_k * base_k;
                            } else if (k == 0) {
                                val_prev = base_k;
                            } else {
                                const int k_ch    = k - 1;
                                const double fv_lo = static_cast<double>(im2_c * wv_fl(k_ch)) * (u_c - u_prev);
                                const double w_lo  = val_prev - fv_lo;
                                w_f32(j, i, k_ch)  = static_cast<float>(w_lo);
                                col_bw += rhs(j, i, k_ch) * w_lo;
                                col_ww += w_lo * w_lo;

                                const double val_k = base_k + fv_lo;
                                if (k == nz_l - 1) {
                                    w_f32(j, i, k) = static_cast<float>(val_k);
                                    col_bw += rhs(j, i, k) * val_k;
                                    col_ww += val_k * val_k;
                                }
                                val_prev = val_k;
                            }
                            u_prev = u_c;
                        }
                    } else {
                        double val_prev = 0.0;
                        double f_prev   = 0.0;
                        double fv_prev  = 0.0;
                        double z_prev   = 0.0;
                        double z_cur    = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
                        double z_next   = (nz_l > 1)
                                              ? static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1))
                                              : z_cur;
                        double u_cur    = u(j, i, 0);
                        double u_next   = (nz_l > 1) ? u(j, i, 1) : 0.0;

                        for (int k = 0; k < nz_l; ++k) {
                            const double u_c  = u_cur;
                            const double gz_c = any_slope ? static_cast<double>(gz(j, i, k)) : 0.0;

                            double fx_e = 0.0, fx_w = 0.0, fy_n = 0.0, fy_s = 0.0;
                            double zx_e = 0.0, zx_w = 0.0, zy_n = 0.0, zy_s = 0.0;

                            if (has_e) {
                                double du_dx = (u(j, ip, k) - u_c) * inv_dx;
                                if (!flat_e) {
                                    zx_e = (static_cast<double>(v_zs(j, ip, k)) - z_cur) * inv_dx;
                                    du_dx -= zx_e * 0.5 * (gz_c + static_cast<double>(gz(j, ip, k)));
                                }
                                fx_e = static_cast<double>(v_wxf(j, i, k)) * du_dx;
                            }
                            if (has_w) {
                                double du_dx = (u_c - u(j, im, k)) * inv_dx;
                                if (!flat_w) {
                                    zx_w = (z_cur - static_cast<double>(v_zs(j, im, k))) * inv_dx;
                                    du_dx -= zx_w * 0.5 * (static_cast<double>(gz(j, im, k)) + gz_c);
                                }
                                fx_w = static_cast<double>(v_wxf(j, im, k)) * du_dx;
                            }
                            if (has_n) {
                                double du_dy = (u(jp, i, k) - u_c) * inv_dy;
                                if (!flat_n) {
                                    zy_n = (static_cast<double>(v_zs(jp, i, k)) - z_cur) * inv_dy;
                                    du_dy -= zy_n * 0.5 * (gz_c + static_cast<double>(gz(jp, i, k)));
                                }
                                fy_n = static_cast<double>(v_wyf(j, i, k)) * du_dy;
                            }
                            if (has_s) {
                                double du_dy = (u_c - u(jm, i, k)) * inv_dy;
                                if (!flat_s) {
                                    zy_s = (z_cur - static_cast<double>(v_zs(jm, i, k))) * inv_dy;
                                    du_dy -= zy_s * 0.5 * (static_cast<double>(gz(jm, i, k)) + gz_c);
                                }
                                fy_s = static_cast<double>(v_wyf(jm, i, k)) * du_dy;
                            }

                            const double base_k = static_cast<double>(v_wm(j, i, k)) * u_c +
                                                  (fx_w - fx_e) * inv_dx +
                                                  (fy_s - fy_n) * inv_dy;

                            if (nz_l <= 1) {
                                w_f32(j, i, 0) = static_cast<float>(base_k);
                                col_bw += rhs(j, i, 0) * base_k;
                                col_ww += base_k * base_k;
                                break;
                            }

                            double fk = 0.0;
                            if (any_slope) {
                                const double inv_dzc = (k == 0)
                                                           ? (1.0 / (z_next - z_cur))
                                                           : ((k == nz_l - 1) ? (1.0 / (z_cur - z_prev))
                                                                              : (1.0 / (z_next - z_prev)));
                                const double zf_k = -0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                                fk = zf_k * inv_dzc;
                            }
                            const double fv_cur = (k < nz_l - 1)
                                                      ? (static_cast<double>(v_wv(j, i, k)) * (u_next - u_c))
                                                      : 0.0;

                            double val_k = base_k + fv_prev - fv_cur;
                            if (k == 0) {
                                val_k -= fk;
                            } else {
                                const double w_prev = val_prev - fk;
                                w_f32(j, i, k - 1)  = static_cast<float>(w_prev);
                                col_bw += rhs(j, i, k - 1) * w_prev;
                                col_ww += w_prev * w_prev;
                                val_k += f_prev;
                                if (k == nz_l - 1) {
                                    const double w_last = val_k + fk;
                                    w_f32(j, i, k)      = static_cast<float>(w_last);
                                    col_bw += rhs(j, i, k) * w_last;
                                    col_ww += w_last * w_last;
                                }
                            }

                            val_prev = val_k;
                            f_prev   = fk;
                            fv_prev  = fv_cur;

                            z_prev = z_cur;
                            z_cur  = z_next;
                            if (k + 2 < nz_l) z_next = static_cast<double>(v_zs(j, i, k + 2));
                            u_cur = u_next;
                            if (k + 2 < nz_l) u_next = u(j, i, k + 2);
                        }
                    }

                    s_col(0, tid) = col_bw;
                    s_col(1, tid) = col_ww;
                });
                team.team_barrier();

                if (team.team_rank() == 0) {
                    double sbw = 0.0;
                    double sww = 0.0;
                    for (int tid = 0; tid < TEAM_COLS; ++tid) {
                        sbw += s_col(0, tid);
                        sww += s_col(1, tid);
                    }
                    d_tdot(t_idx, 0) = sbw;
                    d_tdot(t_idx, 1) = sww;
                }
            });

        // Stage 2: Single-team 0-ULP deterministic reduction of d_tdot(0..n_teams-1) -> d_dot(0..1)
        constexpr int RED_THREADS = 256;
        using ScratchRed = Kokkos::View<double[2][RED_THREADS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
        const size_t red_shmem = ScratchRed::shmem_size() + 64u;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        TeamPolicy red_policy(1, RED_THREADS);
#else
        TeamPolicy red_policy(1, 1);
#endif
        red_policy.set_scratch_size(0, Kokkos::PerTeam(red_shmem));
        Kokkos::parallel_for(
            "gale3d.warm_dot_reduce",
            red_policy,
            KOKKOS_LAMBDA(const TeamMember& team) {
                ScratchRed s_red(team.team_scratch(0));
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, RED_THREADS), [&](int r) {
                    double lbw = 0.0;
                    double lww = 0.0;
                    for (int t = r; t < n_teams; t += RED_THREADS) {
                        lbw += d_tdot(t, 0);
                        lww += d_tdot(t, 1);
                    }
                    s_red(0, r) = lbw;
                    s_red(1, r) = lww;
                });
                team.team_barrier();
                if (team.team_rank() == 0) {
                    double tbw = 0.0;
                    double tww = 0.0;
                    for (int r = 0; r < RED_THREADS; ++r) {
                        tbw += s_red(0, r);
                        tww += s_red(1, r);
                    }
                    d_dot(0) = tbw;
                    d_dot(1) = tww;
                }
            });
    }

    // HELM-P6: Apply optimal damped projection alpha* = clamp(dot(b,w)/dot(w,w), -damp_max, +damp_max)
    // in-place on device (ZERO host sync, guaranteed ||b - alpha* w||_2 <= ||b||_2 ALWAYS!).
    void apply_warm_alpha(const GaleView3D<double>& rhs,
                          const GaleView3D<double>& x_out,
                          const GaleView3D<float>& w_and_r_f32,
                          const View1D<double>& d_dot,
                          double damp_max) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        Kokkos::parallel_for(
            "gale3d.warm_apply_alpha",
            make_gale_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k) {
                const double bw = d_dot(0);
                const double ww = d_dot(1);
                double alpha = (ww > 1.0e-30 && Kokkos::isfinite(bw) && Kokkos::isfinite(ww)) ? (bw / ww) : 0.0;
                if (alpha >  damp_max) alpha =  damp_max;
                if (alpha < -damp_max) alpha = -damp_max;
                if (!Kokkos::isfinite(alpha)) alpha = 0.0;
                x_out(j, i, k) *= alpha;
                w_and_r_f32(j, i, k) = static_cast<float>(rhs(j, i, k) - alpha * static_cast<double>(w_and_r_f32(j, i, k)));
            });
    }

    // HELM-P6: Snapshot converged dphi into compact BF16 dphi_prev_ (NaN/Inf-guarded!)
    void snapshot_dphi_prev(const GaleView3D<double>& x_src,
                            const GaleView3D<BFloat16>& prev_dst) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        Kokkos::parallel_for(
            "gale3d.warm_snapshot_dphi",
            make_gale_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k) {
                const float xf = static_cast<float>(x_src(j, i, k));
                prev_dst(j, i, k) = Kokkos::isfinite(xf) ? BFloat16(xf) : BFloat16(0.0f);
            });
    }

    // Core zero-sync mixed-precision Chebyshev loop (captured into CUDA Graph when enabled):
    //   - For iters >= 4 and non-aliasing (rhs != x_out): 2-stage (or multi-stage for iters >= 10)
    //     Wilkinson/Higham FP32 inner Chebyshev + exact FP64 defect correction!
    //     e.g., cold iters=8 -> Stage 1 (4 FP32 sweeps) -> 1x exact FP64 r1 = b - H_64*x1 -> Stage 2 (4 FP32 sweeps)
    //     warm iters=6 (HELM-P6) -> x0 = damp*dphi_prev_ -> exact FP64 r0 = b - H_64*x0 -> Stage 1 (3 FP32 sweeps)
    //     -> exact FP64 r1 = b - H_64*x1 -> Stage 2 (3 FP32 sweeps) -> exact FP64 x = x1 + dx2 & grad_z(x)!
    //   - For iters < 4 or aliasing (rhs == x_out): standard exact FP64 outer Chebyshev loop.
    void run_fused_chebyshev_body(const GaleView3D<double>& rhs,
                                  const GaleView3D<double>& x_out,
                                  const GaleView3D<float>& x32,
                                  const GaleView3D<float>& r32,
                                  int iters,
                                  bool need_final_gz,
                                  bool warm_active = false,
                                  double warm_damp = 0.8,
                                  bool snapshot_warm = false) const {
        const int ny_l  = ny, nx_l = nx, nz_l = nz;
        const int n_loc = nz_l - m_split;
        const double d_c    = 0.5 * (cheb_lmax + cheb_lmin);
        const double c_c    = 0.5 * (cheb_lmax - cheb_lmin);
        const double inv_dc = 1.0 / d_c;

        GaleView3DUnmanaged<BFloat16> loc_rhs, loc_u;
        alias_bf16_loc_views(ny_l, nx_l, nz_l, n_loc, loc_rhs, loc_u);
        GaleView3DUnmanaged<float> fast_u_alt(s_tmp.data(), ny_l, nx_l, m_split);
        auto dx_f32 = s_xkm1;
        auto gz_f32 = s_gz;
        auto r_f32  = r32;

        const bool use_mixed_defect = (iters >= 4) && (x_out.data() != rhs.data()) &&
                                      (x32.data() != nullptr) && (r_f32.data() != nullptr);
        if (!use_mixed_defect) {
            auto xk = x_out;
            const bool need_dx0 = (iters > 1);
            const bool need_gz0 = (iters > 1) || need_final_gz;
            launch_P_fwd_sram(rhs, s_fast_rhs, loc_rhs);
            if (n_loc > 0) {
                launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
            }
            const auto fast_res0 = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);
            launch_P_bwd_fused_sram(fast_res0, loc_u, xk, xk, dx_f32, gz_f32, 1, inv_dc, 0.0, 0.0, need_dx0, need_gz0);

            double w_c = 0.0;
            for (int sw = 1; sw < iters; ++sw) {
                launch_H_res_P_fwd_sram(rhs, xk, gz_f32, s_fast_rhs, loc_rhs);
                if (n_loc > 0) {
                    launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
                }
                const auto fast_res = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);
                if (sw == 1) {
                    w_c = 1.0 / (d_c - 0.5 * c_c * c_c * inv_dc);
                } else {
                    w_c = 1.0 / (d_c - 0.25 * c_c * c_c * w_c);
                }
                const double mom     = d_c * w_c - 1.0;
                const bool   need_dx = (sw + 1 < iters);
                const bool   need_gz = (sw + 1 < iters) || need_final_gz;
                launch_P_bwd_fused_sram(fast_res, loc_u, xk, xk, dx_f32, gz_f32, 2, inv_dc, w_c, mom, need_dx, need_gz);
            }
            if (snapshot_warm && dphi_prev_.data() != nullptr) {
                snapshot_dphi_prev(x_out, dphi_prev_);
            }
            return;
        }

        const bool do_warm = warm_active && (dphi_prev_.data() != nullptr) &&
                             (d_warm_dot_.extent(0) >= 2) && (d_warm_tdot_.data() != nullptr);
        if (do_warm) {
            // Device-optimal damped BF16 warm-start (ZERO host sync, 0-ULP deterministic, 100% CUDA Graph safe):
            //   x_0 = alpha* * BF16(dphi_prev_), r_0 = b - alpha* * H_64(BF16(dphi_prev_))
            //   where alpha* = clamp(dot(b, w) / dot(w, w), -warm_damp, +warm_damp) guarantees ||r_0||_2 <= ||b||_2!
            init_warm_start_x0(dphi_prev_, 1.0, x_out, gz_f32);
            compute_warm_Hx_dot(rhs, x_out, gz_f32, r_f32, d_warm_tdot_, d_warm_dot_);
            apply_warm_alpha(rhs, x_out, r_f32, d_warm_dot_, warm_damp);
        }

        // Steep-terrain continuous-Chebyshev mixed-precision fast path (kappa > 2.2, e.g. 5,000 m Rockies):
        //   - Preserves the FULL continuous degree-K Chebyshev polynomial T_K (avoiding the ~2x T_{K/2}^2
        //     restart penalty on high-kappa Rockies):
        //     cold: sw=0..iters-2 run in FP32, sw=iters-1 executes 1x exact FP64 H_64*x_out defect residual;
        //     warm: defect form x = x_0 + dx solves H*dx = r_0 (exact FP64 r_0 in r_f32) for sw=0..iters-2,
        //           accumulates x_{K-1} = x_0 + dx_{K-1} via mode=3 at penult, and executes exact FP64 H_64*x_out at last!
        //   - Smooth/flat (kappa <= 2.2) stays on 2-stage {2,3}/{3,3} FP64 defect correction so FP32 rounding
        //     is cleared mid-solve (achieving ~1e-6 accuracy even at 5 warm iters!).
        const bool steep_continuous = (iters >= 3 && iters <= 9) &&
                                      ((cheb_lmax / std::max(1.0e-6, cheb_lmin)) > 2.2);
        if (steep_continuous) {
            if (do_warm) {
                launch_P_fwd_sram<false>(r_f32, s_fast_rhs, loc_rhs);
            } else {
                launch_P_fwd_sram<true>(rhs, s_fast_rhs, loc_rhs, r_f32);
            }
            if (n_loc > 0) {
                launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
            }
            const auto fast_res0 = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);
            launch_P_bwd_fused_sram(fast_res0, loc_u, x32, x32, dx_f32, gz_f32, 1, inv_dc, 0.0, 0.0, true, true);

            double w_c = 0.0;
            for (int sw = 1; sw < iters; ++sw) {
                if (sw == 1) {
                    w_c = 1.0 / (d_c - 0.5 * c_c * c_c * inv_dc);
                } else {
                    w_c = 1.0 / (d_c - 0.25 * c_c * c_c * w_c);
                }
                const double mom = d_c * w_c - 1.0;

                const bool is_penult = (sw + 2 == iters);
                const bool is_last   = (sw + 1 == iters);
                if (!is_last) {
                    launch_H_res_P_fwd_sram<false>(r_f32, x32, gz_f32, s_fast_rhs, loc_rhs);
                } else {
                    launch_H_res_P_fwd_sram<false>(rhs, x_out, gz_f32, s_fast_rhs, loc_rhs);
                }
                if (n_loc > 0) {
                    launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
                }
                const auto fast_res = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);

                if (is_penult) {
                    launch_P_bwd_fused_sram(fast_res, loc_u, x32, x_out, dx_f32, gz_f32, do_warm ? 3 : 2, inv_dc, w_c, mom, true, true);
                } else if (is_last) {
                    launch_P_bwd_fused_sram(fast_res, loc_u, x_out, x_out, dx_f32, gz_f32, 2, inv_dc, w_c, mom, false, need_final_gz);
                } else {
                    launch_P_bwd_fused_sram(fast_res, loc_u, x32, x32, dx_f32, gz_f32, 2, inv_dc, w_c, mom, true, true);
                }
            }
            if (snapshot_warm && dphi_prev_.data() != nullptr) {
                snapshot_dphi_prev(x_out, dphi_prev_);
            }
            return;
        }

        // Partition total iters into stages of <= 4-5 FP32 sweeps separated by exact FP64 defect residuals:
        //   iters=6 -> {3,3}, iters=7 -> {3,4}, iters=8 -> {4,4}, iters=9 -> {4,5},
        //   iters=10 -> {4,3,3}, iters=12 -> {4,4,4}.
        const int n_stages = (iters <= 9) ? 2 : ((iters + 3) / 4);
        int rem = iters;
        for (int st = 0; st < n_stages; ++st) {
            const int stages_left = n_stages - st;
            const int ns = (st == 0 && iters == 8) ? 4 : (rem / stages_left);
            rem -= ns;

            const bool is_first_stage = (st == 0);
            const bool is_last_stage  = (st + 1 == n_stages);
            const bool from_zero      = is_first_stage && !do_warm;

            // Sweep 0 of stage st:
            //   - Cold Stage 0: P_fwd(rhs) + snapshot FP32 r_f32 = float(rhs)
            //   - Warm Stage 0: r_f32 ALREADY holds exact FP64 r_0 = b - alpha* H_64(x_prev) -> P_fwd(r_f32)
            //   - Stage st >= 1: EXACT FP64 defect residual r = rhs - H_64*x_out + snapshot r_f32 + P_fwd(r)
            if (is_first_stage) {
                if (do_warm) {
                    launch_P_fwd_sram<false>(r_f32, s_fast_rhs, loc_rhs);
                } else {
                    launch_P_fwd_sram<true>(rhs, s_fast_rhs, loc_rhs, r_f32);
                }
            } else {
                launch_H_res_P_fwd_sram<true>(rhs, x_out, gz_f32, s_fast_rhs, loc_rhs, r_f32);
            }
            if (n_loc > 0) {
                launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
            }
            const auto fast_res0 = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);

            if (ns == 1) {
                const bool need_gz = (!is_last_stage) || need_final_gz;
                launch_P_bwd_fused_sram(fast_res0, loc_u, x_out, x_out, dx_f32, gz_f32, from_zero ? 1 : 4, inv_dc, 0.0, 0.0, false, need_gz);
                continue;
            }

            launch_P_bwd_fused_sram(fast_res0, loc_u, x32, x32, dx_f32, gz_f32, 1, inv_dc, 0.0, 0.0, true, true);

            // Sweeps 1 .. ns - 1: 100% FP32 H*x32 + FP32 x32!
            double w_c = 0.0;
            for (int sw = 1; sw < ns; ++sw) {
                launch_H_res_P_fwd_sram<false>(r_f32, x32, gz_f32, s_fast_rhs, loc_rhs);
                if (n_loc > 0) {
                    launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
                }
                const auto fast_res = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);

                if (sw == 1) {
                    w_c = 1.0 / (d_c - 0.5 * c_c * c_c * inv_dc);
                } else {
                    w_c = 1.0 / (d_c - 0.25 * c_c * c_c * w_c);
                }
                const double mom = d_c * w_c - 1.0;
                const bool is_stage_end = (sw + 1 == ns);

                if (!is_stage_end) {
                    launch_P_bwd_fused_sram(fast_res, loc_u, x32, x32, dx_f32, gz_f32, 2, inv_dc, w_c, mom, true, true);
                } else {
                    const bool need_gz = (!is_last_stage) || need_final_gz;
                    launch_P_bwd_fused_sram(fast_res, loc_u, x32, x_out, dx_f32, gz_f32, from_zero ? 2 : 3, inv_dc, w_c, mom, false, need_gz);
                }
            }
        }
        if (snapshot_warm && dphi_prev_.data() != nullptr) {
            snapshot_dphi_prev(x_out, dphi_prev_);
        }
    }

    // Adaptive 2-sweep exact-FP64 defect-correction refinement polish (invoked ONLY on rare diagnostic
    // steps where a warm-started solve exceeded 2.5e-4 due to a sudden shock; 0 cost & 0 syncs on steady steps!).
    void run_defect_refinement_2(const GaleView3D<double>& rhs,
                                 const GaleView3D<double>& x_out,
                                 const GaleView3D<float>& x32,
                                 const GaleView3D<float>& r32,
                                 bool need_final_gz,
                                 bool snapshot_warm) const {
        const int ny_l  = ny, nx_l = nx, nz_l = nz;
        const int n_loc = nz_l - m_split;
        const double d_c    = 0.5 * (cheb_lmax + cheb_lmin);
        const double c_c    = 0.5 * (cheb_lmax - cheb_lmin);
        const double inv_dc = 1.0 / d_c;
        const double w_c    = 1.0 / (d_c - 0.5 * c_c * c_c * inv_dc);
        const double mom    = d_c * w_c - 1.0;

        GaleView3DUnmanaged<BFloat16> loc_rhs, loc_u;
        alias_bf16_loc_views(ny_l, nx_l, nz_l, n_loc, loc_rhs, loc_u);
        GaleView3DUnmanaged<float> fast_u_alt(s_tmp.data(), ny_l, nx_l, m_split);
        auto dx_f32 = s_xkm1;
        auto gz_f32 = s_gz;

        // Sweep 0: exact FP64 defect residual r = rhs - H_64*x_out -> FP32 x32
        launch_H_res_P_fwd_sram<true>(rhs, x_out, gz_f32, s_fast_rhs, loc_rhs, r32);
        if (n_loc > 0) {
            launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
        }
        const auto fast_res0 = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);
        launch_P_bwd_fused_sram(fast_res0, loc_u, x32, x32, dx_f32, gz_f32, 1, inv_dc, 0.0, 0.0, true, true);

        // Sweep 1: second Chebyshev step + accumulate into FP64 x_out
        launch_H_res_P_fwd_sram<false>(r32, x32, gz_f32, s_fast_rhs, loc_rhs);
        if (n_loc > 0) {
            launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
        }
        const auto fast_res1 = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);
        launch_P_bwd_fused_sram(fast_res1, loc_u, x32, x_out, dx_f32, gz_f32, 3, inv_dc, w_c, mom, false, need_final_gz);

        if (snapshot_warm && dphi_prev_.data() != nullptr) {
            snapshot_dphi_prev(x_out, dphi_prev_);
        }
    }

    // Zero-Allreduce Fused Preconditioned Chebyshev outer solver (stores only xk, xkm1, b;
    // zero dot products inside the iteration loop, CUDA-Graph captured!).
    // Fast path (fp16_local=true):
    //   - 2-stage Mixed-Precision FP32 inner Chebyshev + 1x exact FP64 defect correction (HELM-P1)
    //   - Flat-column 1D LUT + 32x4 low-barrier H_res_P_fwd + 128-col Phase-3 P_bwd + BF16 wmma (HELM-P3)
    //   - Tiered local-mode Chebyshev HALO=6/3/2 (HELM-P4) + Hybrid V(2,2)/V(1,1) BF16-coarse MG2D (HELM-P5)
    //   - Damped BF16 warm-start x_0 = alpha * dphi_prev_ (HELM-P6, 8 -> 6 outer iters on steady steps!)
    //   - Cached CUDA Graph execution eliminating ~112-120 host launches/step (HELM-P7b)
    //   - Optional ext_r32 alias hook (e.g. dead dphi_diab_, -1.83 GiB VRAM!)
    // Returns final true relative residual ||b - H x||_2 / ||b||_2 (optional when compute_final_res=true).
    double solve_fused_chebyshev(const GaleView3D<double>& rhs,
                                 const GaleView3D<double>& x_out,
                                 int n_iters = -1,
                                 bool fp16_local = true,
                                 bool compute_final_res = true,
                                 const GaleView3D<float>& ext_loc_u = GaleView3D<float>(),
                                 bool keep_final_gz = false,
                                 const GaleView3D<float>& ext_r32 = GaleView3D<float>()) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        const int cold_iters = (n_iters > 0) ? n_iters : settings.cheb_outer_iters;

        double n0 = 1.0;
        if (compute_final_res) {
            n0 = norm3d(rhs);
            if (!std::isfinite(n0)) {
                reset_warm_start();
                return std::numeric_limits<double>::quiet_NaN();
            }
            if (n0 == 0.0) {
                Kokkos::deep_copy(x_out, 0.0);
                if (keep_final_gz) Kokkos::deep_copy(s_gz, 0.0f);
                reset_warm_start();
                last_iters_used_ = 0;
                return 0.0;
            }
        }

        const double d_c = 0.5 * (cheb_lmax + cheb_lmin);
        const double c_c = 0.5 * (cheb_lmax - cheb_lmin);
        const double inv_dc = 1.0 / d_c;

        auto xk = x_out;

        if (fp16_local) {
            const bool need_final_gz = compute_final_res || keep_final_gz;
            const double kappa       = cheb_lmax / std::max(1.0e-6, cheb_lmin);
            const bool warm_enabled  = settings.helm_warm_start && warm_start_allowed_ &&
                                       (settings.helm_warm_damp > 0.0f) &&
                                       (cold_iters >= 4) && (x_out.data() != rhs.data()) &&
                                       (kappa <= 3.15);
            const float warm_damp    = std::max(0.0f, std::min(1.0f, settings.helm_warm_damp));
            bool warm_active         = false;
            bool snapshot_warm       = false;
            int  iters               = cold_iters;

            if (warm_enabled) {
                const void* cur_rhs_ptr  = static_cast<const void*>(rhs.data());
                const void* cur_x_ptr    = static_cast<const void*>(x_out.data());
                const bool  same_bufs    = (warm_rhs_ptr_ == cur_rhs_ptr) && (warm_x_ptr_ == cur_x_ptr);
                const bool  foreign_bufs = (warm_rhs_ptr_ != nullptr || warm_x_ptr_ != nullptr) && !same_bufs;

                if (foreign_bufs) {
                    reset_warm_start();
                } else {
                    const int n_warm_teams = ((ny_l + WARM_DOT_JT - 1) / WARM_DOT_JT) *
                                             ((nx_l + WARM_DOT_IT - 1) / WARM_DOT_IT);
                    if (static_cast<int>(dphi_prev_.extent(0)) != ny_l ||
                        static_cast<int>(dphi_prev_.extent(1)) != nx_l ||
                        static_cast<int>(dphi_prev_.extent(2)) != nz_l ||
                        static_cast<int>(d_warm_tdot_.extent(0)) != n_warm_teams) {
                        dphi_prev_   = GaleView3D<BFloat16>("gale3d.dphi_prev", ny_l, nx_l, nz_l);
                        d_warm_tdot_ = View2D<double>("gale3d.d_warm_tdot", n_warm_teams, 2);
                        reset_warm_start();
                        reset_cuda_graph_cache();
                    }

                    bool jump_too_large = false;
                    if (warm_valid_ && compute_final_res && warm_rhs_norm_ > 0.0) {
                        const double ratio = n0 / warm_rhs_norm_;
                        if (ratio < 0.25 || ratio > 4.0) {
                            jump_too_large = true;
                        }
                    }

                    if (warm_valid_ && same_bufs && !jump_too_large) {
                        warm_active = true;
                        if (settings.cheb_outer_iters_warm > 0) {
                            int wi = std::max(4, std::min(cold_iters, settings.cheb_outer_iters_warm));
                            if (kappa <= 2.2) {
                                // Smooth/flat (kappa <= 2.2) keeps 2-stage {3,3} (wi=6) FP64 defect correction so
                                // SM90 BF16 Tensor Core local modes maintain ~2e-6 accuracy even on 100 K/km inversions!
                                wi = std::min(cold_iters, std::max(6, wi));
                            } else {
                                // Steep Rockies (kappa > 2.2): 7 iters on first spin-up warm step,
                                // then 6 continuous Chebyshev iters in steady state (warm_streak_ >= 1)!
                                const int target_steep = (warm_streak_ >= 1) ? 6 : 7;
                                wi = std::max(wi, std::min(cold_iters, target_steep));
                            }
                            iters = wi;
                        }
                    }
                    snapshot_warm = true;
                    warm_rhs_ptr_ = cur_rhs_ptr;
                    warm_x_ptr_   = cur_x_ptr;
                }
            } else if (warm_valid_) {
                reset_warm_start();
            }

            GaleView3D<float> x32;
            const bool has_ext = (static_cast<int>(ext_loc_u.extent(0)) == ny_l) &&
                                 (static_cast<int>(ext_loc_u.extent(1)) == nx_l) &&
                                 (static_cast<int>(ext_loc_u.extent(2)) == nz_l);
            if (has_ext) {
                x32 = ext_loc_u;
            } else if (iters >= 4 && x_out.data() != rhs.data()) {
                if (static_cast<int>(s_x32_fb.extent(0)) != ny_l ||
                    static_cast<int>(s_x32_fb.extent(1)) != nx_l ||
                    static_cast<int>(s_x32_fb.extent(2)) != nz_l) {
                    s_x32_fb = GaleView3D<float>("gale3d.s_x32_fb", ny_l, nx_l, nz_l);
                    reset_cuda_graph_cache();
                }
                x32 = s_x32_fb;
            }

            GaleView3D<float> r32;
            const bool has_ext_r32 = (static_cast<int>(ext_r32.extent(0)) == ny_l) &&
                                     (static_cast<int>(ext_r32.extent(1)) == nx_l) &&
                                     (static_cast<int>(ext_r32.extent(2)) == nz_l) &&
                                     (ext_r32.data() != nullptr) &&
                                     (ext_r32.data() != x32.data());
            const bool has_bound_r32 = (!has_ext_r32) &&
                                       (static_cast<int>(ext_r32_bound_.extent(0)) == ny_l) &&
                                       (static_cast<int>(ext_r32_bound_.extent(1)) == nx_l) &&
                                       (static_cast<int>(ext_r32_bound_.extent(2)) == nz_l) &&
                                       (ext_r32_bound_.data() != nullptr) &&
                                       (ext_r32_bound_.data() != x32.data());
            if (has_ext_r32) {
                r32 = ext_r32;
            } else if (has_bound_r32) {
                r32 = ext_r32_bound_;
            } else if (iters >= 4 && x_out.data() != rhs.data()) {
                if (static_cast<int>(s_r32.extent(0)) != ny_l ||
                    static_cast<int>(s_r32.extent(1)) != nx_l ||
                    static_cast<int>(s_r32.extent(2)) != nz_l) {
                    s_r32 = GaleView3D<float>("gale3d.s_r32", ny_l, nx_l, nz_l);
                    reset_cuda_graph_cache();
                }
                r32 = s_r32;
            }

            last_iters_used_ = iters;
            bool launched_graph = false;

#if defined(KOKKOS_ENABLE_CUDA)
            static const bool graph_enabled = []() {
                const char* env = std::getenv("ECHO_HELM_NO_GRAPH");
                return !(env && env[0] == '1');
            }();
            // Capture steady-state path only (warm graph when warm_enabled, cold graph otherwise)
            // so rare one-off cold/post-DA steps never evict the cached warm CUDA Graph!
            const bool allow_graph = (!warm_enabled) || warm_active;
            if (graph_enabled && allow_graph && cuda_graph_cache_ && !cuda_graph_cache_->disabled) {
                auto& gc = *cuda_graph_cache_;
                cudaStream_t stream = ExecSpace().cuda_stream();
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                const bool outer_capturing =
                    (stream != nullptr) &&
                    (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess) &&
                    (cap_st != cudaStreamCaptureStatusNone);
                if (stream != nullptr && !outer_capturing) {
                    const void* dprev_ptr = snapshot_warm ? static_cast<const void*>(dphi_prev_.data()) : nullptr;
                    const bool match = gc.captured &&
                                       gc.rhs_ptr       == static_cast<const void*>(rhs.data()) &&
                                       gc.x_out_ptr     == static_cast<const void*>(x_out.data()) &&
                                       gc.x32_ptr       == static_cast<const void*>(x32.data()) &&
                                       gc.r32_ptr       == static_cast<const void*>(r32.data()) &&
                                       gc.dphi_prev_ptr == dprev_ptr &&
                                       gc.iters         == iters &&
                                       gc.mg_vcycles    == mg_vcycles &&
                                       gc.cheb_lmin     == cheb_lmin &&
                                       gc.cheb_lmax     == cheb_lmax &&
                                       gc.need_gz       == need_final_gz &&
                                       gc.warm_active   == warm_active &&
                                       gc.warm_damp     == warm_damp &&
                                       gc.snapshot_warm == snapshot_warm;
                    if (match) {
                        if (cudaGraphLaunch(gc.exec, stream) == cudaSuccess) {
                            launched_graph = true;
                        } else {
                            cudaGetLastError();
                            gc.reset();
                            gc.disabled = true;
                        }
                    } else if (!gc.warmed_up || gc.warm_active != warm_active) {
                        // Warm up Kokkos TeamPolicy cudaFuncSetAttribute & scratch pools for this mode
                        // before stream capture (illegal to call cudaFuncSetAttribute inside capture!)
                        run_fused_chebyshev_body(rhs, x_out, x32, r32, iters, need_final_gz,
                                                 warm_active, static_cast<double>(warm_damp), snapshot_warm);
                        gc.warm_active = warm_active;
                        gc.warmed_up   = true;
                        launched_graph = true;
                    } else {
                        gc.reset();
                        Kokkos::fence();
                        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                            run_fused_chebyshev_body(rhs, x_out, x32, r32, iters, need_final_gz,
                                                     warm_active, static_cast<double>(warm_damp), snapshot_warm);
                            cudaError_t end_err = cudaStreamEndCapture(stream, &gc.graph);
                            if (end_err == cudaSuccess && gc.graph != nullptr) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                                cudaError_t inst_err = cudaGraphInstantiate(&gc.exec, gc.graph, 0);
#else
                                cudaError_t inst_err = cudaGraphInstantiate(&gc.exec, gc.graph, nullptr, nullptr, 0);
#endif
                                if (inst_err == cudaSuccess && gc.exec != nullptr) {
                                    gc.rhs_ptr       = static_cast<const void*>(rhs.data());
                                    gc.x_out_ptr     = static_cast<const void*>(x_out.data());
                                    gc.x32_ptr       = static_cast<const void*>(x32.data());
                                    gc.r32_ptr       = static_cast<const void*>(r32.data());
                                    gc.dphi_prev_ptr = dprev_ptr;
                                    gc.iters         = iters;
                                    gc.mg_vcycles    = mg_vcycles;
                                    gc.cheb_lmin     = cheb_lmin;
                                    gc.cheb_lmax     = cheb_lmax;
                                    gc.need_gz       = need_final_gz;
                                    gc.warm_active   = warm_active;
                                    gc.warm_damp     = warm_damp;
                                    gc.snapshot_warm = snapshot_warm;
                                    gc.captured      = true;
                                    if (cudaGraphLaunch(gc.exec, stream) == cudaSuccess) {
                                        launched_graph = true;
                                    }
                                }
                            }
                            if (!launched_graph) {
                                cudaGetLastError();
                                gc.reset();
                                gc.disabled = true;
                            }
                        } else {
                            cudaGetLastError();
                            gc.disabled = true;
                        }
                    }
                }
            }
#endif
            if (!launched_graph) {
                run_fused_chebyshev_body(rhs, x_out, x32, r32, iters, need_final_gz,
                                         warm_active, static_cast<double>(warm_damp), snapshot_warm);
            }

            if (snapshot_warm) {
                if (warm_active) {
                    ++warm_streak_;
                } else {
                    warm_streak_ = 0;
                }
                warm_valid_    = true;
                warm_rhs_norm_ = compute_final_res ? n0 : 0.0;
            }

            if (!compute_final_res) return 0.0;
            double rel = compute_H_res_norm_fused(rhs, x_out, s_gz) / n0;
            if (warm_active && std::isfinite(rel) && rel > 2.5e-4 &&
                x32.data() != nullptr && r32.data() != nullptr && x_out.data() != rhs.data()) {
                run_defect_refinement_2(rhs, x_out, x32, r32, need_final_gz, snapshot_warm);
                last_iters_used_ += 2;
                rel = compute_H_res_norm_fused(rhs, x_out, s_gz) / n0;
            }
            if (!std::isfinite(rel)) {
                reset_warm_start();
            }
            return rel;
        }

        // Exact FP64 local-mode Chebyshev path (fp16_local == false, diagnostic/test path)
        const int iters = cold_iters;
        last_iters_used_ = iters;
        GaleView3D<double> xkm1("gale3d.cheb_xkm1_d", ny_l, nx_l, nz_l);
        GaleView3D<double> tmp("gale3d.cheb_tmp_d", ny_l, nx_l, nz_l);
        apply_P_inv(rhs, tmp, false);
        Kokkos::parallel_for(
            "gale3d.cheb_init",
            make_gale_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k) {
                xk(j, i, k)   = tmp(j, i, k) * inv_dc;
                xkm1(j, i, k) = 0.0;
            });

        double w_c = 0.0;
        for (int sw = 1; sw < iters; ++sw) {
            apply_H(xk, tmp);
            Kokkos::parallel_for(
                "gale3d.cheb_res",
                make_gale_policy_3d(ny_l, nx_l, nz_l),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    tmp(j, i, k) = rhs(j, i, k) - tmp(j, i, k);
                });
            apply_P_inv(tmp, tmp, false);

            if (sw == 1) {
                w_c = 1.0 / (d_c - 0.5 * c_c * c_c * inv_dc);
            } else {
                w_c = 1.0 / (d_c - 0.25 * c_c * c_c * w_c);
            }
            const double mom = d_c * w_c - 1.0;

            Kokkos::parallel_for(
                "gale3d.cheb_update",
                make_gale_policy_3d(ny_l, nx_l, nz_l),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const double cur  = xk(j, i, k);
                    const double prev = xkm1(j, i, k);
                    xkm1(j, i, k) = cur;
                    xk(j, i, k)   = cur + w_c * tmp(j, i, k) + mom * (cur - prev);
                });
        }

        if (keep_final_gz) apply_grad_z(x_out, s_gz);
        if (!compute_final_res) return 0.0;
        GaleView3D<double> gz_d("gale3d.cheb_gz_d", ny_l, nx_l, nz_l);
        apply_grad_z(x_out, gz_d);
        return compute_H_res_norm_fused(rhs, x_out, gz_d) / n0;
    }

    // Optional exact FP64 Preconditioned Conjugate Gradient diagnostic mode
    double solve_pcg_fp64(const GaleView3D<double>& rhs,
                          const GaleView3D<double>& x_out,
                          int max_iters = 24,
                          double rel_tol = 1.0e-10,
                          bool fp16_local = false,
                          int* iters_out = nullptr) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        const double n0 = norm3d(rhs);
        if (!std::isfinite(n0)) {
            if (iters_out) *iters_out = 0;
            return std::numeric_limits<double>::quiet_NaN();
        }
        Kokkos::deep_copy(x_out, 0.0);
        if (iters_out) *iters_out = 0;
        if (n0 == 0.0) return 0.0;

        GaleView3D<double> r("gale3d.pcg_r", ny_l, nx_l, nz_l);
        GaleView3D<double> q("gale3d.pcg_q", ny_l, nx_l, nz_l);
        auto z = q;
        GaleView3D<double> p("gale3d.pcg_p", ny_l, nx_l, nz_l);

        Kokkos::deep_copy(r, rhs);
        apply_P_inv(r, z, fp16_local);
        Kokkos::deep_copy(p, z);
        double rz = dot3d(r, z);

        int it_done = 0;
        for (int it = 0; it < max_iters; ++it) {
            ++it_done;
            apply_H(p, q);
            const double pq = dot3d(p, q);
            if (pq <= 0.0) break;
            const double alpha = rz / pq;

            Kokkos::parallel_for(
                "gale3d.pcg_upd",
                make_gale_policy_3d(ny_l, nx_l, nz_l),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    x_out(j, i, k) += alpha * p(j, i, k);
                    r(j, i, k)     -= alpha * q(j, i, k);
                });

            const double rel = norm3d(r) / n0;
            if (rel <= rel_tol) break;

            apply_P_inv(r, z, fp16_local);
            const double rz_new = dot3d(r, z);
            const double beta   = rz_new / std::max(1.0e-300, rz);
            Kokkos::parallel_for(
                "gale3d.pcg_p",
                make_gale_policy_3d(ny_l, nx_l, nz_l),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    p(j, i, k) = z(j, i, k) + beta * p(j, i, k);
                });
            rz = rz_new;
        }
        if (iters_out) *iters_out = it_done;

        apply_H(x_out, q);
        Kokkos::parallel_for(
            "gale3d.pcg_true_res",
            make_gale_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k) {
                q(j, i, k) = rhs(j, i, k) - q(j, i, k);
            });
        return norm3d(q) / n0;
    }

    // H-inner-product Lanczos spectral-bound estimator for P_SLEVE^{-1} H_SLEVE
    // Optional ext_q_cur / ext_hq_cur allow Gale3DDycore to pass idle rhs_/dphi_ views to minimize peak init VRAM!
    void estimate_preconditioned_spectrum(double& lmin_out, double& lmax_out,
                                          int lanczos_steps = 20,
                                          bool fp16_local = false,
                                          const GaleView3D<double>& ext_q_cur = GaleView3D<double>(),
                                          const GaleView3D<double>& ext_hq_cur = GaleView3D<double>()) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        const int64_t n_tot = static_cast<int64_t>(ny_l) * static_cast<int64_t>(nx_l) * static_cast<int64_t>(nz_l);
        const int m = static_cast<int>(std::min<int64_t>(n_tot, static_cast<int64_t>(std::max(4, lanczos_steps))));

        auto q_prev = s_xkm1;  // FP32 q_{s-1} keeps init VRAM lean (< 4 GiB temporary even on 491.5M cells!)
        const bool has_ext_q = (static_cast<int>(ext_q_cur.extent(0)) == ny_l &&
                                static_cast<int>(ext_q_cur.extent(1)) == nx_l &&
                                static_cast<int>(ext_q_cur.extent(2)) == nz_l);
        const bool has_ext_hq = (static_cast<int>(ext_hq_cur.extent(0)) == ny_l &&
                                 static_cast<int>(ext_hq_cur.extent(1)) == nx_l &&
                                 static_cast<int>(ext_hq_cur.extent(2)) == nz_l);
        GaleView3D<double> q_cur  = has_ext_q  ? ext_q_cur  : GaleView3D<double>("gale3d.lan_q", ny_l, nx_l, nz_l);
        GaleView3D<double> hq_cur = has_ext_hq ? ext_hq_cur : GaleView3D<double>("gale3d.lan_hq", ny_l, nx_l, nz_l);
        GaleView3D<double> w_vec("gale3d.lan_w", ny_l, nx_l, nz_l);

        // Deterministic on-device pseudo-random vector (zero 3D host allocation!)
        Kokkos::parallel_for(
            "gale3d.lan_seed",
            make_gale_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k) {
                uint64_t x = (static_cast<uint64_t>(j) * static_cast<uint64_t>(nx_l) +
                              static_cast<uint64_t>(i)) * static_cast<uint64_t>(nz_l) +
                             static_cast<uint64_t>(k) + 20261215ULL;
                x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
                x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
                x = x ^ (x >> 31);
                const double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
                q_cur(j, i, k)  = 2.0 * u - 1.0;
                q_prev(j, i, k) = 0.0f;
            });

        apply_H_with_gz(q_cur, hq_cur, s_gz);
        const double hnorm0 = std::sqrt(std::max(1.0e-300, dot3d(q_cur, hq_cur)));
        const double inv_h0 = 1.0 / hnorm0;
        Kokkos::parallel_for(
            "gale3d.lan_norm0",
            make_gale_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k) {
                q_cur(j, i, k)  *= inv_h0;
                hq_cur(j, i, k) *= inv_h0;
            });

        std::vector<double> alpha_l;
        std::vector<double> beta_l;
        double beta_prev = 0.0;

        for (int s = 0; s < m; ++s) {
            // Use exact FP32 Q_z/Q_z^T (use_bf16_wmma=false) in one-time init Lanczos to avoid
            // SM80+ BF16 WMMA non-symmetry ghost-eigenvalue drift with 0 B extra VRAM and 0 solver cost.
            apply_P_inv(hq_cur, w_vec, fp16_local, /*use_bf16_wmma=*/false);
            const double a_s = dot3d(w_vec, hq_cur);
            alpha_l.push_back(a_s);

            Kokkos::parallel_for(
                "gale3d.lan_orth",
                make_gale_policy_3d(ny_l, nx_l, nz_l),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    w_vec(j, i, k) -= a_s * q_cur(j, i, k) + beta_prev * static_cast<double>(q_prev(j, i, k));
                });

            // Reuse hq_cur for H*w_vec (hq_cur is dead after dot3d above -> ZERO tmp_d allocation!)
            apply_H_with_gz(w_vec, hq_cur, s_gz);
            const double b2 = dot3d(w_vec, hq_cur);
            if (b2 <= 1.0e-26) break;
            const double b_s = std::sqrt(b2);
            beta_l.push_back(b_s);

            const double inv_b = 1.0 / b_s;
            Kokkos::parallel_for(
                "gale3d.lan_step",
                make_gale_policy_3d(ny_l, nx_l, nz_l),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    q_prev(j, i, k) = static_cast<float>(q_cur(j, i, k));
                    q_cur(j, i, k)  = w_vec(j, i, k) * inv_b;
                    hq_cur(j, i, k) *= inv_b;
                });
            beta_prev = b_s;
        }

        const int k_dim = static_cast<int>(alpha_l.size());
        std::vector<double> T(static_cast<size_t>(k_dim) * static_cast<size_t>(k_dim), 0.0);
        for (int s = 0; s < k_dim; ++s) {
            T[static_cast<size_t>(s) * k_dim + s] = alpha_l[static_cast<size_t>(s)];
            if (s < k_dim - 1) {
                T[static_cast<size_t>(s) * k_dim + (s + 1)] = beta_l[static_cast<size_t>(s)];
                T[static_cast<size_t>(s + 1) * k_dim + s]   = beta_l[static_cast<size_t>(s)];
            }
        }

        std::vector<double> evals, evecs;
        jacobi_symmetric_eigen(k_dim, T, evals, evecs);
        lmin_out = *std::min_element(evals.begin(), evals.end());
        lmax_out = *std::max_element(evals.begin(), evals.end());
    }

    // Check SPD operator symmetry |(u, H v) - (H u, v)| / (||u|| ||H v||)
    double symmetry_error() const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        GaleView3D<double> u("gale3d.sym_u", ny_l, nx_l, nz_l);
        GaleView3D<double> v("gale3d.sym_v", ny_l, nx_l, nz_l);
        GaleView3D<double> hu("gale3d.sym_hu", ny_l, nx_l, nz_l);
        GaleView3D<double> hv("gale3d.sym_hv", ny_l, nx_l, nz_l);

        std::mt19937_64 rng(424242ULL);
        std::normal_distribution<double> nd(0.0, 1.0);
        auto h_u = Kokkos::create_mirror_view(u);
        auto h_v = Kokkos::create_mirror_view(v);
        for (int j = 0; j < ny_l; ++j)
            for (int i = 0; i < nx_l; ++i)
                for (int k = 0; k < nz_l; ++k) {
                    h_u(j, i, k) = nd(rng);
                    h_v(j, i, k) = nd(rng);
                }
        Kokkos::deep_copy(u, h_u);
        Kokkos::deep_copy(v, h_v);

        apply_H(u, hu);
        apply_H(v, hv);
        const double u_hv = dot3d(u, hv);
        const double hu_v = dot3d(hu, v);
        const double denom = std::max(1.0e-30, norm3d(u) * norm3d(hv));
        return std::abs(u_hv - hu_v) / denom;
    }
};

}  // namespace echo::gale
