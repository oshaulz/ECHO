#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/types.hpp"
#include "dynamics/gale/gale_types.hpp"
#include "dynamics/gale/gale_vertical.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

namespace echo::gale {

// Exact Simmons-Hoskins-Burridge (1978) / Jury semi-implicit stability floor for N_si^2 [s^-2]:
//   - Zero for dt <= ~35 s (zero extra vertical inertia in convective runs at dt = 15-25 s).
//   - At dt = 60 s, enforces L_target = dt^2 * 1.6e-3 <= 0.90 * 4*(1 + (alpha*dt)^2*N_si^2)/(4*alpha - 1),
//     stabilizing lowered polar tropopauses and sharp ~45 K/km winter inversions with zero steady-state bias.
ECHO_INLINE double gale_shb_n2_floor(double dt, double alpha) {
    const double adt = alpha * dt;
    if (adt <= 0.0) return 0.0;
    const double numer = ((4.0 * alpha - 1.0) / 3.6) * (dt * dt * 1.6e-3) - 1.0;
    return (numer > 0.0) ? (numer / (adt * adt)) : 0.0;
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

struct Multigrid2DLevel {
    int   nx = 0;
    int   ny = 0;
    float dx = 2000.0f;
    float dy = 2000.0f;

    // Device-resident face map-scale-squared weights m^2 at x-faces (ny x nx) and y-faces (ny x nx)
    // (For Neumann BCs, boundary face i=nx-1 or j=ny-1 is strictly 0.0f)
    GaleView2D<float> m2_xf;
    GaleView2D<float> m2_yf;

    // Pre-allocated device-resident batched workspaces (ny, nx, n_fast) for coarse levels (lev >= 1)
    mutable GaleView3D<float> rhs_lvl;
    mutable GaleView3D<float> u_lvl;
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
                dl.rhs_lvl = GaleView3D<float>("gale3d.mg_rhs", hl.ny, hl.nx, n_fast);
                dl.u_lvl   = GaleView3D<float>("gale3d.mg_u", hl.ny, hl.nx, n_fast);
            }
        }
    }

    // Batched device Red-Black Gauss-Seidel sweep across all n_fast modes (FP32, GaleLayout coalesced)
    // (reverse_order = false => R->B; reverse_order = true => B->R for strict SPD symmetry!)
    // When zero_init_first = true (and !reverse_order), Sweep 0 Red initializes u directly from rhs/diag
    // without touching u neighbors (eliminates Kokkos::deep_copy(u, 0.0f) completely!).
    void smooth_rbgs_batched(int lev, const View1D<float>& d_kappa2,
                             const GaleView3D<float>& rhs, const GaleView3D<float>& u,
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

                                u(j, i, m) = rhs(j, i, m) / (d_kappa2(m) + we + ww + wn + ws);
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

                                float sum = rhs(j, i, m);
                                if (we > 0.0f) sum += we * u(j, ip, m);
                                if (ww > 0.0f) sum += ww * u(j, im, m);
                                if (wn > 0.0f) sum += wn * u(jp, i, m);
                                if (ws > 0.0f) sum += ws * u(jm, i, m);

                                u(j, i, m) = sum / (d_kappa2(m) + we + ww + wn + ws);
                            });
                    }
                }
            }
        } else {
            if (zero_init_first) {
                Kokkos::deep_copy(u, 0.0f);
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

                            float sum = rhs(j, i, m);
                            if (we > 0.0f) sum += we * u(j, ip, m);
                            if (ww > 0.0f) sum += ww * u(j, im, m);
                            if (wn > 0.0f) sum += wn * u(jp, i, m);
                            if (ws > 0.0f) sum += ws * u(jm, i, m);

                            u(j, i, m) = sum / (d_kappa2(m) + we + ww + wn + ws);
                        });
                }
            }
        }
    }

    // Fused residual (r_f = rhs_f - A_f u_f) + exact-transpose full-weighting restriction
    // r_c = (1/4) * P^T * r_f (100% gather-only, zero atomics, zero res_lvl VRAM!).
    // Because coarsening only runs when fnx and fny are even, R->B pre-smoothing leaves
    // EVERY Black cell ((jf + if_) & 1 == 1) with EXACT ZERO residual -> exact 2x skip!
    void restrict_residual_batched(int lev_fine, const View1D<float>& d_kappa2,
                                   const GaleView3D<float>& rhs_f, const GaleView3D<float>& u_f,
                                   const GaleView3D<float>& rhs_c) const {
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

                        const float uc = u_f(jf, if_, m);
                        const float we = (per_x || if_ < fnx - 1) ? (m2_xf(jf, if_) * inv_dx2) : 0.0f;
                        const float ww = (per_x || if_ > 0)       ? (m2_xf(jf, im)  * inv_dx2) : 0.0f;
                        const float wn = (per_y || jf < fny - 1)  ? (m2_yf(jf, if_) * inv_dy2) : 0.0f;
                        const float ws = (per_y || jf > 0)        ? (m2_yf(jm, if_) * inv_dy2) : 0.0f;

                        float au = (k2 + we + ww + wn + ws) * uc;
                        if (we > 0.0f) au -= we * u_f(jf, ip, m);
                        if (ww > 0.0f) au -= ww * u_f(jf, im, m);
                        if (wn > 0.0f) au -= wn * u_f(jp, if_, m);
                        if (ws > 0.0f) au -= ws * u_f(jm, if_, m);

                        acc += (wy * wx) * (rhs_f(jf, if_, m) - au);
                    }
                }
                rhs_c(jc, ic, m) = 0.25f * acc;
            });
    }

    // Batched device cell-centered bilinear prolongation u_f += P * u_c (100% gather-only!)
    void prolong_add_batched(int lev_fine, const GaleView3D<float>& u_c, const GaleView3D<float>& u_f) const {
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
                    (9.0f / 16.0f) * u_c(jc, ic, m) +
                    (3.0f / 16.0f) * u_c(jc, in, m) +
                    (3.0f / 16.0f) * u_c(jn, ic, m) +
                    (1.0f / 16.0f) * u_c(jn, in, m);
                u_f(jf, if_, m) += val;
            });
    }

    // Team-level device helpers for single-kernel fused V-cycles on small/coarse levels (ny*nx <= 2048)
    template <typename TeamMember>
    ECHO_INLINE static void team_zero_2d(const TeamMember& team, int m, int nx, int ny,
                                         const GaleView3D<float>& u) {
        const int n_xy = ny * nx;
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_xy), [&](int p) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
            const int j = p % ny;
            const int i = p / ny;
#else
            const int j = p / nx;
            const int i = p % nx;
#endif
            u(j, i, m) = 0.0f;
        });
        team.team_barrier();
    }

    template <typename TeamMember>
    ECHO_INLINE static void team_rbgs_2d(const TeamMember& team, int m, int nx, int ny,
                                         float inv_dx2, float inv_dy2,
                                         bool per_x, bool per_y, float k2,
                                         const GaleView2D<float>& m2_xf, const GaleView2D<float>& m2_yf,
                                         const GaleView3D<float>& rhs, const GaleView3D<float>& u,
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

                        float sum = rhs(j, i, m);
                        if (!skip_u) {
                            const int ip = (i == nx - 1) ? 0 : (i + 1);
                            const int jp = (j == ny - 1) ? 0 : (j + 1);
                            if (we > 0.0f) sum += we * u(j, ip, m);
                            if (ww > 0.0f) sum += ww * u(j, im, m);
                            if (wn > 0.0f) sum += wn * u(jp, i, m);
                            if (ws > 0.0f) sum += ws * u(jm, i, m);
                        }
                        u(j, i, m) = sum / (k2 + we + ww + wn + ws);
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

                        float sum = rhs(j, i, m);
                        if (we > 0.0f) sum += we * u(j, ip, m);
                        if (ww > 0.0f) sum += ww * u(j, im, m);
                        if (wn > 0.0f) sum += wn * u(jp, i, m);
                        if (ws > 0.0f) sum += ws * u(jm, i, m);

                        u(j, i, m) = sum / (k2 + we + ww + wn + ws);
                    });
                    team.team_barrier();
                }
            }
        }
    }

    template <typename TeamMember>
    ECHO_INLINE static void team_restrict_res_2d(const TeamMember& team, int m,
                                                 int fnx, int fny, int cnx, int cny,
                                                 float inv_dx2, float inv_dy2,
                                                 bool per_x, bool per_y, float k2,
                                                 const GaleView2D<float>& m2_xf, const GaleView2D<float>& m2_yf,
                                                 const GaleView3D<float>& rhs_f, const GaleView3D<float>& u_f,
                                                 const GaleView3D<float>& rhs_c) {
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

                    const float uc = u_f(jf, if_, m);
                    const float we = (per_x || if_ < fnx - 1) ? (m2_xf(jf, if_) * inv_dx2) : 0.0f;
                    const float ww = (per_x || if_ > 0)       ? (m2_xf(jf, im)  * inv_dx2) : 0.0f;
                    const float wn = (per_y || jf < fny - 1)  ? (m2_yf(jf, if_) * inv_dy2) : 0.0f;
                    const float ws = (per_y || jf > 0)        ? (m2_yf(jm, if_) * inv_dy2) : 0.0f;

                    float au = (k2 + we + ww + wn + ws) * uc;
                    if (we > 0.0f) au -= we * u_f(jf, ip, m);
                    if (ww > 0.0f) au -= ww * u_f(jf, im, m);
                    if (wn > 0.0f) au -= wn * u_f(jp, if_, m);
                    if (ws > 0.0f) au -= ws * u_f(jm, if_, m);

                    acc += (wy * wx) * (rhs_f(jf, if_, m) - au);
                }
            }
            rhs_c(jc, ic, m) = 0.25f * acc;
        });
        team.team_barrier();
    }

    template <typename TeamMember>
    ECHO_INLINE static void team_prolong_add_2d(const TeamMember& team, int m,
                                                int fnx, int fny, int cnx, int cny,
                                                bool per_x, bool per_y,
                                                const GaleView3D<float>& u_c, const GaleView3D<float>& u_f) {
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

            u_f(jf, if_, m) += (9.0f / 16.0f) * u_c(jc, ic, m) +
                               (3.0f / 16.0f) * u_c(jc, in, m) +
                               (3.0f / 16.0f) * u_c(jn, ic, m) +
                               (1.0f / 16.0f) * u_c(jn, in, m);
        });
        team.team_barrier();
    }

    // Fused single-kernel TeamPolicy V-cycle for small/coarse sub-hierarchies (ny*nx <= 2048, <= 4 levels).
    // Executes all levels and all n_vcycles in ONE kernel launch (1 GPU block / 1 CPU thread per mode!).
    void solve_subhierarchy_fused(int lev_start, const View1D<float>& d_kappa2,
                                  const GaleView3D<float>& rhs_top, const GaleView3D<float>& u_top,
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

        auto r0 = rhs_top, u0 = u_top;
        auto r1 = (n_sub > 1) ? L1.rhs_lvl : rhs_top;
        auto u1 = (n_sub > 1) ? L1.u_lvl   : u_top;
        auto r2 = (n_sub > 2) ? L2.rhs_lvl : rhs_top;
        auto u2 = (n_sub > 2) ? L2.u_lvl   : u_top;
        auto r3 = (n_sub > 3) ? L3.rhs_lvl : rhs_top;
        auto u3 = (n_sub > 3) ? L3.u_lvl   : u_top;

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

    void vcycle_batched(int lev, const View1D<float>& d_kappa2,
                        const GaleView3D<float>& rhs, const GaleView3D<float>& u,
                        bool zero_init = false) const {
        const int n_lev = static_cast<int>(levels.size());
        const auto& L = levels[static_cast<size_t>(lev)];
        if (lev == n_lev - 1 || (L.ny * L.nx <= 2048 && (n_lev - lev) <= 4)) {
            solve_subhierarchy_fused(lev, d_kappa2, rhs, u, 1, zero_init);
            return;
        }

        const auto& C = levels[static_cast<size_t>(lev + 1)];

        // Pre-smooth: RBGS (Red -> Black); zero_init fused into first Red sweep!
        smooth_rbgs_batched(lev, d_kappa2, rhs, u, n_smooth, false, zero_init);

        // Fused residual & exact-transpose full-weighting restriction (exact Black-cell skip!)
        restrict_residual_batched(lev, d_kappa2, rhs, u, C.rhs_lvl);

        // Coarse solve
        vcycle_batched(lev + 1, d_kappa2, C.rhs_lvl, C.u_lvl, true);

        // Prolongate & correct
        prolong_add_batched(lev, C.u_lvl, u);

        // Post-smooth: RBGS (Black -> Red) for strict SPD symmetry!
        smooth_rbgs_batched(lev, d_kappa2, rhs, u, n_smooth, true, false);
    }

    // Solve all n_fast 2D Yukawa modes on device from u = 0 with n_vcycles symmetric V-cycles
    void solve_batched(const View1D<float>& d_kappa2,
                       const GaleView3D<float>& rhs,
                       const GaleView3D<float>& u_out,
                       int n_vcycles = 1) const {
        const int n_lev = static_cast<int>(levels.size());
        const auto& L0 = levels[0];
        if (L0.ny * L0.nx <= 2048 && n_lev <= 4) {
            solve_subhierarchy_fused(0, d_kappa2, rhs, u_out, n_vcycles, true);
            return;
        }
        for (int v = 0; v < n_vcycles; ++v) {
            vcycle_batched(0, d_kappa2, rhs, u_out, v == 0);
        }
    }
};

using ConstView1DRandomF = Kokkos::View<const float*, MemSpace, Kokkos::MemoryTraits<Kokkos::RandomAccess>>;

// Fast 1D L1-resident table interpolation helper (2.05 KB/table -> 100% L1 cache hit!)
ECHO_INLINE float helm_eval_tab(const ConstView1DRandomF& tab, float z, float inv_dz_tab, int n_tab) {
    const float f = z * inv_dz_tab;
    if (f <= 0.0f) return tab(0);
    const int idx = static_cast<int>(f);
    if (idx >= n_tab) return tab(n_tab);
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
    return 1.0f / std::sqrt(x);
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

    double cheb_lmin = 0.48;
    double cheb_lmax = 1.26;
    int    m_split   = 15;
    int    mg_vcycles = 1;

    // 3D SLEVE geometry & weak-form operator weights:
    //   - z_s, wm, wxf, wyf: 0 B/cell zero-VRAM analytic SLEVE functors (4.1 KB L1 tables + 0.20 B/cell coalesced 2D h1/h2/inv_m2)
    //   - wv (FP32) + wv_g2 (BF16 preconditioner-only): 6 B/cell (-0.92 GiB VRAM on 491.5M cells!)
    static constexpr int N_HELM_TAB = 1024;
    View2D<double>       inv_m2;    // (ny, nx) 1 / m(x, y)^2
    GaleView2D<float>    inv_m2_f;  // (ny, nx) GaleLayout coalesced FP32 1 / m(x, y)^2
    GaleView2D<float>    h1_2d;     // (ny, nx) GaleLayout coalesced FP32 SLEVE large-scale terrain h1
    GaleView2D<float>    h2_2d;     // (ny, nx) GaleLayout coalesced FP32 SLEVE small-scale terrain h2
    View1D<float>        d_vp_tab;  // (1025) 1D L1 table: rho(z) * thetav(z)^2 (4.1 KB)
    View1D<float>        d_wm_tab;  // (1025) 1D L1 table: vp(z) / ((alpha*dt)^2 * cs2(z)) (4.1 KB)
    HelmZsView           z_s;       // (ny, nx, nz) physical scalar height [m] (0 B/cell)
    HelmWmView           wm;        // (ny, nx, nz) mass diagonal (0 B/cell)
    GaleView3D<float>    wv;        // (ny, nx, nz - 1) vertical face stiffness inv_m2 * varpi_v / (Dw * dz)
    GaleView3D<BFloat16> wv_g2;     // (ny, nx, nz - 1) BF16 |G|^2-augmented vertical stiffness for on-the-fly L_S
    HelmWxfView          wxf;       // (ny, nx, nz) x-face weight dz_xf * varpi_xf (0 B/cell)
    HelmWyfView          wyf;       // (ny, nx, nz) y-face weight dz_yf * varpi_yf (0 B/cell)

    // Preallocated lean FP32 solver scratch (12 B/cell + 2.7 B/cell MG2D; allocated once at init!)
    // Also borrowed by gale_3d.cpp for FP32 Step 2 / Step 6 FFSL ping-pong buffers!
    mutable GaleView3D<float>  s_gz;       // (ny, nx, nz) FP32 grad_z(x_k) (reused by Step 5!)
    mutable GaleView3D<float>  s_xkm1;     // (ny, nx, nz) FP32 zero-cancellation Chebyshev increment dx = x_k - x_{k-1}
    mutable GaleView3D<float>  s_tmp;      // (ny, nx, nz) FP32 local-mode RHS / FFSL scratch
    mutable GaleView3D<float>  s_fast_rhs; // (ny, nx, m_split) GaleLayout FP32 for Multigrid2DSolver
    mutable GaleView3D<float>  s_fast_u;   // (ny, nx, m_split) GaleLayout FP32 for Multigrid2DSolver
    View1D<float>              d_kappa2_f32; // (nz) FP32 modal eigenvalues for MG2D & local Chebyshev
    View1D<float>              d_lfd_f32;    // (nz) FP32 flat vertical Cholesky diagonal (L1 cached)
    View1D<float>              d_lfs_f32;    // (nz-1) FP32 flat vertical Cholesky subdiagonal (L1 cached)
    View2D<float>              d_Ez_f32;     // (nz, nz) FP32 Ez(k, m), stride-1 in m (14.4 KB, L1/const cached)
    View2D<float>              d_EzT_f32;    // (nz, nz) FP32 Ez(k, m)^T = EzT(m, k), stride-1 in k (L1/const cached)

    void init_f32_eig_tables() {
        const int nz_l = nz;
        const int nv_z = std::max(1, nz_l - 1);
        d_kappa2_f32 = View1D<float>("gale3d.d_kappa2_f32", nz_l);
        d_lfd_f32    = View1D<float>("gale3d.d_lfd_f32", nz_l);
        d_lfs_f32    = View1D<float>("gale3d.d_lfs_f32", nv_z);
        d_Ez_f32     = View2D<float>("gale3d.d_Ez_f32", nz_l, nz_l);
        d_EzT_f32    = View2D<float>("gale3d.d_EzT_f32", nz_l, nz_l);

        auto h_k2f  = Kokkos::create_mirror_view(d_kappa2_f32);
        auto h_lfd  = Kokkos::create_mirror_view(d_lfd_f32);
        auto h_lfs  = Kokkos::create_mirror_view(d_lfs_f32);
        auto h_Ez   = Kokkos::create_mirror_view(d_Ez_f32);
        auto h_EzT  = Kokkos::create_mirror_view(d_EzT_f32);

        for (int k = 0; k < nz_l; ++k) {
            h_k2f(k) = static_cast<float>(eig.kappa2[static_cast<size_t>(k)]);
            h_lfd(k) = static_cast<float>(eig.LF_diag[static_cast<size_t>(k)]);
            for (int m = 0; m < nz_l; ++m) {
                const float ekm = static_cast<float>(eig.Ez[static_cast<size_t>(k) * nz_l + m]);
                h_Ez(k, m)  = ekm;
                h_EzT(m, k) = ekm;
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
                const double m_val = use_msf ? static_cast<double>(h_msf(gj, gi)) : 1.0;
                msf_in[static_cast<size_t>(j) * nx + i] = std::max(0.5, m_val);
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
                    // SHB (1978) upper-envelope SI stability floor (matches gale_3d.cpp)
                    const double n2   = Kokkos::max(n2_floor, (phys::g / thvm) * ((thv1 - thv) / dzm));
                    double rw = 0.0;
                    if (ray_amp > 0.0 && zm > ray_z0) {
                        const double f = Kokkos::min(1.0, (zm - ray_z0) / rayleigh_depth);
                        const double s = Kokkos::sin(0.5 * phys::pi_num * f);
                        rw = ray_amp * s * s;
                    }
                    const double vpv = 0.5 * (vp0 + rho1 * thv1 * thv1);
                    const double dwv = 1.0 + adt * rw + adt2 * n2;
                    d_fwv(k) = vpv / (dwv * dzm);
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

        const double dh_min = std::min(dx, dy);
        int m_req = std::min(nz_l, std::max(1, settings.n_fast_modes));
        while (m_req < nz_l && eig.cheb_local_bound(m_req, dh_min, settings.cheb_local_sweeps, 2) > 1.0e-3) {
            ++m_req;
        }
        m_split = m_req;

        mg2d.build(m_split, nx, ny, dx, dy, periodic_x, periodic_y, msf_in);

        inv_m2   = View2D<double>("gale3d.inv_m2", ny, nx);
        inv_m2_f = GaleView2D<float>("gale3d.inv_m2_f", ny, nx);
        h1_2d    = GaleView2D<float>("gale3d.h1_2d", ny, nx);
        h2_2d    = GaleView2D<float>("gale3d.h2_2d", ny, nx);
        wv       = GaleView3D<float>("gale3d.wv", ny, nx, nv_z);
        wv_g2    = GaleView3D<BFloat16>("gale3d.wv_g2", ny, nx, nv_z);

        // Build compact 2.05 KB 1D L1 lookup tables (513 entries, 4.1 KB total vs 32.8 KB!)
        // for varpi(z) = rho*thv^2 and wm_coeff(z) = varpi / (adt^2 * cs^2).
        const int n_tab  = N_HELM_TAB;
        const int stride = ReferenceState::N_TAB / N_HELM_TAB;
        d_vp_tab = View1D<float>("gale3d.d_vp_tab", n_tab + 1);
        d_wm_tab = View1D<float>("gale3d.d_wm_tab", n_tab + 1);
        {
            auto r_rho_t = ref.rho_tab_;
            auto r_thv_t = ref.thetav_tab_;
            auto r_cs2_t = ref.cs2_tab_;
            auto vp_t    = d_vp_tab;
            auto wm_t    = d_wm_tab;
            Kokkos::parallel_for(
                "gale3d.init_1d_helm_tabs",
                Kokkos::RangePolicy<ExecSpace>(0, n_tab + 1),
                KOKKOS_LAMBDA(int t) {
                    const int rt     = t * stride;
                    const double thv = static_cast<double>(r_thv_t(rt));
                    const double vp  = static_cast<double>(r_rho_t(rt)) * thv * thv;
                    const double cs2 = static_cast<double>(r_cs2_t(rt));
                    vp_t(t) = static_cast<float>(vp);
                    wm_t(t) = static_cast<float>(vp / (adt2 * cs2));
                });
        }

        const int ny_l = ny, nx_l = nx;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        const double inv_dx = 1.0 / dx;
        const double inv_dy = 1.0 / dy;

        auto v_im2  = inv_m2;
        auto v_im2f = inv_m2_f;
        auto v_h1   = h1_2d;
        auto v_h2   = h2_2d;
        auto g_h1   = grid.h_topo1;
        auto g_h2   = grid.h_topo2;
        auto v_wv   = wv;
        auto v_wg2  = wv_g2;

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

        // Wire 0-VRAM coalesced analytic SLEVE functors for z_s, wm, wxf, wyf
        const float inv_dz_t = static_cast<float>(ref.inv_dz_tab_ / static_cast<double>(stride));
        z_s = HelmZsView{true, grid.zeta_s, grid.b1_s, grid.b2_s, h1_2d, h2_2d, {}};
        wm  = HelmWmView{true, grid.zeta_s, grid.b1_s, grid.b2_s, grid.dzeta_s, grid.db1_s, grid.db2_s,
                         h1_2d, h2_2d, inv_m2_f, d_wm_tab, inv_dz_t, n_tab, {}};
        wxf = HelmWxfView{true, per_x, nx_l, grid.zeta_s, grid.b1_s, grid.b2_s, grid.dzeta_s, grid.db1_s, grid.db2_s,
                          h1_2d, h2_2d, d_vp_tab, inv_dz_t, n_tab, {}};
        wyf = HelmWyfView{true, per_y, ny_l, grid.zeta_s, grid.b1_s, grid.b2_s, grid.dzeta_s, grid.db1_s, grid.db2_s,
                          h1_2d, h2_2d, d_vp_tab, inv_dz_t, n_tab, {}};
        auto v_zs = z_s;

        // Pass 2: Populate vertical face stiffness wv and |G|^2-augmented wv_g2 directly on ExecSpace
        Kokkos::parallel_for(
            "gale3d.init_metrics_pass2",
            make_gale_mixed_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i) {
                if (nz_l <= 1) {
                    v_wv(j, i, 0)  = 0.0f;
                    v_wg2(j, i, 0) = BFloat16(0.0f);
                    return;
                }
                const int im  = (i == 0) ? (nx_l - 1) : (i - 1);
                const int ip  = (i + 1 == nx_l) ? 0 : (i + 1);
                const int jm  = (j == 0) ? (ny_l - 1) : (j - 1);
                const int jp  = (j + 1 == ny_l) ? 0 : (j + 1);
                const int gj  = ng + j;
                const int gi  = ng + i;
                const double im2 = v_im2(j, i);
                const bool has_e = per_x || (i < nx_l - 1);
                const bool has_w = per_x || (i > 0);
                const bool has_n = per_y || (j < ny_l - 1);
                const bool has_s = per_y || (j > 0);

                for (int k = 0; k < nz_l - 1; ++k) {
                    const double z0   = static_cast<double>(g_zs_v(k, gj, gi));
                    const double z1   = static_cast<double>(g_zs_v(k + 1, gj, gi));
                    const double zm   = 0.5 * (z0 + z1);
                    const double dzm  = z1 - z0;
                    const double thv0 = static_cast<double>(r_thv_v(k, gj, gi));
                    const double thv1 = static_cast<double>(r_thv_v(k + 1, gj, gi));
                    const double vp0  = static_cast<double>(r_rho_v(k, gj, gi)) * thv0 * thv0;
                    const double vp1  = static_cast<double>(r_rho_v(k + 1, gj, gi)) * thv1 * thv1;
                    const double vpv  = 0.5 * (vp0 + vp1);
                    const double thvm = 0.5 * (thv0 + thv1);
                    // SHB (1978) upper-envelope SI stability floor (matches gale_3d.cpp)
                    const double n2   = Kokkos::max(n2_floor, (phys::g / thvm) * ((thv1 - thv0) / dzm));
                    double rw = 0.0;
                    if (ray_amp > 0.0 && zm > ray_z0) {
                        const double f = Kokkos::min(1.0, (zm - ray_z0) / rayleigh_depth);
                        const double s = Kokkos::sin(0.5 * phys::pi_num * f);
                        rw = ray_amp * s * s;
                    }
                    const double dwv = 1.0 + adt * rw + adt2 * n2;

                    const double zc0   = static_cast<double>(v_zs(j, i, k));
                    const double zc1   = static_cast<double>(v_zs(j, i, k + 1));
                    const double zx_e0 = has_e ? ((static_cast<double>(v_zs(j, ip, k))     - zc0) * inv_dx) : 0.0;
                    const double zx_w0 = has_w ? ((zc0 - static_cast<double>(v_zs(j, im, k)))     * inv_dx) : zx_e0;
                    const double zx_e1 = has_e ? ((static_cast<double>(v_zs(j, ip, k + 1)) - zc1) * inv_dx) : 0.0;
                    const double zx_w1 = has_w ? ((zc1 - static_cast<double>(v_zs(j, im, k + 1))) * inv_dx) : zx_e1;
                    const double zy_n0 = has_n ? ((static_cast<double>(v_zs(jp, i, k))     - zc0) * inv_dy) : 0.0;
                    const double zy_s0 = has_s ? ((zc0 - static_cast<double>(v_zs(jm, i, k)))     * inv_dy) : zy_n0;
                    const double zy_n1 = has_n ? ((static_cast<double>(v_zs(jp, i, k + 1)) - zc1) * inv_dy) : 0.0;
                    const double zy_s1 = has_s ? ((zc1 - static_cast<double>(v_zs(jm, i, k + 1))) * inv_dy) : zy_n1;

                    const double gx0 = 0.5 * (zx_e0 + zx_w0);
                    const double gx1 = 0.5 * (zx_e1 + zx_w1);
                    const double gy0 = 0.5 * (zy_n0 + zy_s0);
                    const double gy1 = 0.5 * (zy_n1 + zy_s1);
                    const double g2m = 0.5 * (gx0 * gx0 + gx1 * gx1 + gy0 * gy0 + gy1 * gy1);

                    const double wvk = im2 * vpv / (dwv * dzm);
                    v_wv(j, i, k)  = static_cast<float>(wvk);
                    v_wg2(j, i, k) = BFloat16(static_cast<float>(wvk + vpv * g2m / dzm));
                }
            });

        // Allocate lean FP32 solver scratch (12 B/cell + FP32 GaleLayout MG2D!)
        s_gz       = GaleView3D<float>("gale3d.s_gz", ny_l, nx_l, nz_l);
        s_xkm1     = GaleView3D<float>("gale3d.s_xkm1", ny_l, nx_l, nz_l);
        s_tmp      = GaleView3D<float>("gale3d.s_tmp", ny_l, nx_l, nz_l);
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

        // Determine modal split m_split so all local modes satisfy <= 1e-3 Chebyshev contraction
        const double dh_min = std::min(dx, dy);
        int m_req = std::min(nz, std::max(1, settings.n_fast_modes));
        while (m_req < nz && eig.cheb_local_bound(m_req, dh_min, settings.cheb_local_sweeps, 2) > 1.0e-3) {
            ++m_req;
        }
        m_split = m_req;

        mg2d.build(m_split, nx, ny, dx, dy, periodic_x, periodic_y, msf_in);

        const int nv_z = std::max(1, nz - 1);
        inv_m2   = View2D<double>("gale3d.inv_m2", ny, nx);
        GaleView3D<float> fb_zs("gale3d.z_s", ny, nx, nz);
        GaleView3D<float> fb_wm("gale3d.wm", ny, nx, nz);
        wv       = GaleView3D<float>("gale3d.wv", ny, nx, nv_z);
        wv_g2    = GaleView3D<BFloat16>("gale3d.wv_g2", ny, nx, nv_z);
        GaleView3D<float> fb_wxf("gale3d.wxf", ny, nx, nz);
        GaleView3D<float> fb_wyf("gale3d.wyf", ny, nx, nz);

        auto h_im2 = Kokkos::create_mirror_view(inv_m2);
        auto h_zs  = Kokkos::create_mirror_view(fb_zs);
        auto h_wm  = Kokkos::create_mirror_view(fb_wm);
        auto h_wv  = Kokkos::create_mirror_view(wv);
        auto h_wg2 = Kokkos::create_mirror_view(wv_g2);
        auto h_wxf = Kokkos::create_mirror_view(fb_wxf);
        auto h_wyf = Kokkos::create_mirror_view(fb_wyf);

        const double adt2 = (settings.alpha_si * dt) * (settings.alpha_si * dt);

        for (int j = 0; j < ny; ++j) {
            const int jp = (j + 1) % ny;
            for (int i = 0; i < nx; ++i) {
                const int ip = (i + 1) % nx;
                const double m_val = msf_in.empty() ? 1.0 : msf_in[static_cast<size_t>(j) * nx + i];
                const double im2   = 1.0 / (m_val * m_val);
                h_im2(j, i) = im2;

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

                    const double gx0 = 0.5 * (zx_e0 + zx_w0);
                    const double gx1 = 0.5 * (zx_e1 + zx_w1);
                    const double gy0 = 0.5 * (zy_n0 + zy_s0);
                    const double gy1 = 0.5 * (zy_n1 + zy_s1);
                    const double g2m = 0.5 * (gx0 * gx0 + gx1 * gx1 + gy0 * gy0 + gy1 * gy1);

                    const double wvk = im2 * varpi_v_in[vidx] / (Dw_v_in[vidx] * dzm);
                    h_wv(j, i, k)  = static_cast<float>(wvk);
                    h_wg2(j, i, k) = BFloat16(static_cast<float>(wvk + varpi_v_in[vidx] * g2m / dzm));
                }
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
        Kokkos::deep_copy(fb_zs, h_zs);
        Kokkos::deep_copy(fb_wm, h_wm);
        Kokkos::deep_copy(wv, h_wv);
        Kokkos::deep_copy(wv_g2, h_wg2);
        Kokkos::deep_copy(fb_wxf, h_wxf);
        Kokkos::deep_copy(fb_wyf, h_wyf);
        z_s = HelmZsView{false, {}, {}, {}, {}, {}, fb_zs};
        wm  = HelmWmView{false, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, 0.0f, 0, fb_wm};
        wxf = HelmWxfView{false, periodic_x, nx, {}, {}, {}, {}, {}, {}, {}, {}, {}, 0.0f, 0, fb_wxf};
        wyf = HelmWyfView{false, periodic_y, ny, {}, {}, {}, {}, {}, {}, {}, {}, {}, 0.0f, 0, fb_wyf};

        // Allocate lean FP32 solver scratch (12 B/cell + FP32 GaleLayout MG2D!)
        s_gz       = GaleView3D<float>("gale3d.s_gz", ny, nx, nz);
        s_xkm1     = GaleView3D<float>("gale3d.s_xkm1", ny, nx, nz);
        s_tmp      = GaleView3D<float>("gale3d.s_tmp", ny, nx, nz);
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

    // Fused 6-Sweep Local Chebyshev via Kokkos::TeamPolicy + team_scratch (bank-conflict-free tile+halo):
    //   - Launches (n_tiles * n_loc) independent teams to saturate all GPU SMs
    //   - Uses 3-buffer rotating SRAM scratch (x_s(3, P, P+1)) -> zero copy loop, zero SRAM bank conflicts
    //   - Fast path: TileN = 32, HALO_CHEB = 6 (P = 44, P_PAD = 45), SramBT = BFloat16 (3.96 KB),
    //     ScalarT = float (23.76 KB) -> 27.1 KB/block @ 256 threads = 100% H100 occupancy (8 blocks/SM),
    //     3.24x less loc_rhs HBM3 read traffic & 4x fewer thread blocks with full FP32 recurrence!
    //   - Exact FP64 PCG/Lanczos path: TileN = TILE_N (16), ScalarT = SramBT = double.
    template <typename ScalarT, int TileN = TILE_N, typename SramBT = ScalarT,
              typename LocInView, typename LocOutView>
    void launch_fused_sram_cheb_loc(const LocInView& loc_buf,
                                    const LocOutView& out) const {
        const int ny_l  = ny;
        const int nx_l  = nx;
        const int ms    = m_split;
        const int n_loc = nz - ms;
        if (n_loc <= 0) return;

        constexpr int P     = TileN + 2 * HALO_CHEB;   // 44 (fast) or 28 (FP64)
        constexpr int P_PAD = P + 1;                   // 45 or 29 (odd -> zero SRAM bank conflicts!)
        const int nt_x     = (nx_l + TileN - 1) / TileN;
        const int nt_y     = (ny_l + TileN - 1) / TileN;
        const int n_tiles  = nt_x * nt_y;
        const int n_sweeps = std::min(HALO_CHEB, std::max(1, settings.cheb_local_sweeps));
        const bool per_x   = periodic_x;
        const bool per_y   = periodic_y;
        const double inv_dx2 = 1.0 / (dx * dx);
        const double inv_dy2 = 1.0 / (dy * dy);
        auto d_kap2 = eig.d_kappa2;

        using OutValT    = typename LocOutView::non_const_value_type;
        using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember = typename TeamPolicy::member_type;
        using Scratch2D  = Kokkos::View<SramBT[P][P_PAD], Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        using Scratch3D  = Kokkos::View<ScalarT[3][P][P_PAD], Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        const size_t shmem_bytes = Scratch2D::shmem_size() + Scratch3D::shmem_size();

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        const int team_sz = (TileN >= 32) ? 256 : 128;
        TeamPolicy policy(n_tiles * n_loc, team_sz);
#else
        TeamPolicy policy(n_tiles * n_loc, Kokkos::AUTO);
#endif
        policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));

        Kokkos::parallel_for(
            "gale3d.fused_sram_cheb_loc",
            policy,
            KOKKOS_LAMBDA(const TeamMember& team) {
                const int t_idx   = team.league_rank();
                const int ml      = t_idx / n_tiles;
                const int tile_id = t_idx - ml * n_tiles;
                const int tx      = tile_id % nt_x;
                const int ty      = tile_id / nt_x;
                const int i0      = tx * TileN;
                const int j0      = ty * TileN;

                Scratch2D b_s(team.team_scratch(0));
                Scratch3D x_s(team.team_scratch(0));

                const double kap2     = d_kap2(ms + ml);
                const double inv_kap2 = 1.0 / kap2;
                const double ax_d     = inv_kap2 * inv_dx2;
                const double ay_d     = inv_kap2 * inv_dy2;
                const double d_c      = 1.0 + 2.0 * (ax_d + ay_d);
                const double c_c      = 2.0 * (ax_d + ay_d);
                const double inv_dc   = 1.0 / d_c;

                const ScalarT ax        = static_cast<ScalarT>(ax_d);
                const ScalarT ay        = static_cast<ScalarT>(ay_d);
                const ScalarT inv_dc_s  = static_cast<ScalarT>(inv_dc);
                const ScalarT inv_k2_s  = static_cast<ScalarT>(inv_kap2);

                // Cooperative load of PxP tile + 6-cell halo + Sweep 0 (cur=0, prv=2)
                // (ly stride-1 on GPU LayoutLeft for coalesced HBM3 reads from loc_buf!)
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, P * P), [&](int p) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                    const int ly = p % P;
                    const int lx = p / P;
#else
                    const int ly = p / P;
                    const int lx = p % P;
#endif
                    const int gi = map_cheb_idx(i0 + lx - HALO_CHEB, nx_l, per_x);
                    const int gj = map_cheb_idx(j0 + ly - HALO_CHEB, ny_l, per_y);
                    const ScalarT bm = static_cast<ScalarT>(loc_buf(gj, gi, ml)) * inv_k2_s;
                    b_s(ly, lx)    = static_cast<SramBT>(bm);
                    x_s(0, ly, lx) = bm * inv_dc_s;
                    x_s(2, ly, lx) = ScalarT(0);
                });
                team.team_barrier();

                // Sweeps 1 .. n_sweeps - 1 strictly inside team_scratch SRAM using 3-buffer index rotation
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

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, span * span), [&](int q) {
                        const int ly = lo + q / span;
                        const int lx = lo + q % span;
                        const ScalarT xc = x_s(cur, ly, lx);
                        const ScalarT Mx = xc -
                                           ax * (x_s(cur, ly, lx + 1) - ScalarT(2) * xc + x_s(cur, ly, lx - 1)) -
                                           ay * (x_s(cur, ly + 1, lx) - ScalarT(2) * xc + x_s(cur, ly - 1, lx));
                        x_s(nxt, ly, lx) = xc + wc_s * (static_cast<ScalarT>(b_s(ly, lx)) - Mx) +
                                           mom_s * (xc - x_s(prv, ly, lx));
                    });
                    team.team_barrier();

                    const int old_prv = prv;
                    prv = cur;
                    cur = nxt;
                    nxt = old_prv;
                }

                // Write back interior TileN x TileN tile results into out(gj, gi, ml)
                // (ly stride-1 on GPU LayoutLeft for coalesced HBM3 writes!)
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
                        out(gj, gi, ml) = static_cast<OutValT>(x_s(cur, ly + HALO_CHEB, lx + HALO_CHEB));
                    }
                });
            });
    }

    // =========================================================================
    // SRAM-Resident Zero-Spill Congruence + Ez Transform + Chebyshev Fused Kernels
    //   - Reads d_Ez_f32 / d_EzT_f32 (14.4 KB) directly from L1/const cache with
    //     warp-uniform broadcast (saves 14.4 KB SRAM/block & barrier -> 2x occupancy!)
    //   - Pure FP32 rsqrtf Cholesky congruence (zero FP64 sqrt/div!) + 4x unrolled
    //     Ez / Ez^T matvecs (4x fewer SRAM loads + 4-way FP32 FMA ILP)
    //   - Computes terrain slopes zx/zy inline from z_s (-8 B/cell HBM3 reads)
    //   - Uses FP32 Chebyshev increment s_dx (zero cancellation) & FP32 s_gz (-16 B/cell!)
    // =========================================================================

    using ConstView2DRandomF = Kokkos::View<const float**, Layout, MemSpace, Kokkos::MemoryTraits<Kokkos::RandomAccess>>;

    template <typename Scratch2DF, typename OutView>
    ECHO_INLINE static void col_project_EzT_4x(const Scratch2DF& s_w, int tid,
                                               const ConstView2DRandomF& d_EzT,
                                               int nz_l, int m_start, int count,
                                               const OutView& dst, int j, int i) {
        using OutT = typename OutView::non_const_value_type;
        int idx = 0;
        for (; idx + 3 < count; idx += 4) {
            const int m0 = m_start + idx;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int k = 0; k < nz_l; ++k) {
                const float wk = s_w(k, tid);
                a0 += wk * d_EzT(m0,     k);
                a1 += wk * d_EzT(m0 + 1, k);
                a2 += wk * d_EzT(m0 + 2, k);
                a3 += wk * d_EzT(m0 + 3, k);
            }
            dst(j, i, idx)     = static_cast<OutT>(a0);
            dst(j, i, idx + 1) = static_cast<OutT>(a1);
            dst(j, i, idx + 2) = static_cast<OutT>(a2);
            dst(j, i, idx + 3) = static_cast<OutT>(a3);
        }
        for (; idx < count; ++idx) {
            const int m = m_start + idx;
            float acc = 0.0f;
            for (int k = 0; k < nz_l; ++k) acc += s_w(k, tid) * d_EzT(m, k);
            dst(j, i, idx) = static_cast<OutT>(acc);
        }
    }

    // SRAM-resident forward congruence + Ez^T projection: v -> (fast_rhs [FP32], loc_rhs [LocOutView])
    template <typename LocOutView>
    void launch_P_fwd_sram(const GaleView3D<double>& v,
                           const GaleView3D<float>& fast_rhs,
                           const LocOutView& loc_rhs) const {
        const int ny_l  = ny, nx_l = nx, nz_l = nz;
        if (nz_l <= 0) return;
        const int ms    = m_split;
        const int n_loc = nz_l - ms;

        auto v_wm  = wm;
        auto v_wg2 = wv_g2;
        auto d_lfd = d_lfd_f32;
        auto d_lfs = d_lfs_f32;
        ConstView2DRandomF d_EzT = d_EzT_f32;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        constexpr int JT = 32;
        const int it_blk = (nz_l <= 88) ? 4 : ((nz_l <= 128) ? 2 : 1);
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
                Scratch2DF s_w(team.team_scratch(scratch_lvl), nz_l, team_cols);

                const int t_idx = team.league_rank();
                const int tj    = t_idx % nt_j;
                const int ti    = t_idx / nt_j;
                const int j0    = tj * JT;
                const int i0    = ti * it_blk;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, team_cols), [&](int tid) {
                    const int j = j0 + (tid % JT);
                    const int i = i0 + (tid / JT);
                    if (j >= ny_l || i >= nx_l) return;

                    const bool ana = v_wm.use_analytic;
                    const float h1_c  = ana ? v_wm.h1_2d(j, i)    : 0.0f;
                    const float h2_c  = ana ? v_wm.h2_2d(j, i)    : 0.0f;
                    const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;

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
                        const float yk = (k == 0) ? (vk * inv_dk) : ((vk - s_prev * y_prev) * inv_dk);
                        const float wk = (k == 0) ? (d_lfd(0) * yk)
                                                  : (d_lfd(k) * yk + d_lfs(k - 1) * y_prev);
                        s_w(k, tid) = wk;
                        y_prev = yk;
                        s_prev = sk;
                    }

                    col_project_EzT_4x(s_w, tid, d_EzT, nz_l, 0, ms, fast_rhs, j, i);
                    if (n_loc > 0) {
                        col_project_EzT_4x(s_w, tid, d_EzT, nz_l, ms, n_loc, loc_rhs, j, i);
                    }
                });
            });
    }

    // Fused (H_SLEVE * u) + (rhs - H*u) + SRAM-resident P_fwd_congruence_Ez!
    // Templated on RhsView / UView: fast path uses FP32 rhs_f & x_f (~58 regs/thread -> 2.5x Hopper occupancy,
    // 2x less HBM3 traffic, 2x FP32 ALU!), while fallback uses FP64 views seamlessly.
    template <typename RhsView, typename UView, typename GzView, typename LocOutView>
    void launch_H_res_P_fwd_sram(const RhsView& rhs,
                                 const UView& u,
                                 const GzView& gz,
                                 const GaleView3D<float>& fast_rhs,
                                 const LocOutView& loc_rhs) const {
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
        auto d_lfd = d_lfd_f32;
        auto d_lfs = d_lfs_f32;
        ConstView2DRandomF d_EzT = d_EzT_f32;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        constexpr int JT = 32;
        const int it_blk = (nz_l <= 88) ? 4 : ((nz_l <= 128) ? 2 : 1);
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
                Scratch2DF s_w(team.team_scratch(scratch_lvl), nz_l, team_cols);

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
                    // Hoist all 5 coalesced 2D SLEVE terrain pairs + map factor ONCE per column!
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

                    CalcT val_prev = CalcT(0);
                    CalcT f_prev   = CalcT(0);
                    CalcT fv_prev  = CalcT(0);

                    CalcT z_prev = CalcT(0);
                    CalcT z_cur  = static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
                    CalcT z_next = (nz_l > 1)
                                       ? static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1))
                                       : z_cur;
                    CalcT u_cur  = u(j, i, 0);
                    CalcT u_next = (nz_l > 1) ? u(j, i, 1) : CalcT(0);

                    // On-the-fly FP32 rsqrtf Cholesky state (reuses wm_k loaded for H*u!)
                    float delta  = 0.0f;
                    float y_prev = 0.0f;
                    float s_prev = 0.0f;

                    for (int k = 0; k < nz_l; ++k) {
                        const CalcT u_c = u_cur;
                        float wm_f = 0.0f;
                        CalcT fx_e = CalcT(0), fx_w = CalcT(0), fy_n = CalcT(0), fy_s = CalcT(0);
                        CalcT zx_e = CalcT(0), zx_w = CalcT(0), zy_n = CalcT(0), zy_s = CalcT(0);

                        if (ana) {
                            const float cz  = static_cast<float>(v_wm.zeta_s(k));
                            const float cb1 = static_cast<float>(v_wm.b1_s(k));
                            const float cb2 = static_cast<float>(v_wm.b2_s(k));
                            const float cd  = static_cast<float>(v_wm.dzeta_s(k));
                            const float db1 = static_cast<float>(v_wm.db1_s(k));
                            const float db2 = static_cast<float>(v_wm.db2_s(k));
                            const float zc_f  = static_cast<float>(z_cur);
                            const float dzc_f = cd + h1_c * db1 + h2_c * db2;
                            wm_f = im2_c * dzc_f * helm_eval_tab(v_wm.wm_tab, zc_f, v_wm.inv_dz_tab, v_wm.n_tab);
                            const float vp_c = helm_eval_tab(v_wxf.vp_tab, zc_f, v_wxf.inv_dz_tab, v_wxf.n_tab);
                            const bool any_slope = (!flat_e && has_e) || (!flat_w && has_w) ||
                                                   (!flat_n && has_n) || (!flat_s && has_s);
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
                            const float inv_dk = helm_rsqrtf(delta);
                            s_w(0, tid) = d_lfd(0) * (res0 * inv_dk);
                            break;
                        }

                        const CalcT inv_dzc = (k == 0)
                                                  ? (CalcT(1) / (z_next - z_cur))
                                                  : ((k == nz_l - 1) ? (CalcT(1) / (z_cur - z_prev))
                                                                     : (CalcT(1) / (z_next - z_prev)));
                        const CalcT zf_k   = CalcT(-0.5) * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                        const CalcT fk     = zf_k * inv_dzc;
                        const CalcT fv_cur = (k < nz_l - 1)
                                                 ? (static_cast<CalcT>(v_wv(j, i, k)) * (u_next - u_c))
                                                 : CalcT(0);

                        CalcT val_k = base_k + fv_prev - fv_cur;
                        if (k == 0) {
                            val_k -= fk;
                        } else {
                            // Level k_ch = k - 1 residual is now complete -> advance FP32 rsqrtf Cholesky step!
                            const int k_ch     = k - 1;
                            const float res    = static_cast<float>(static_cast<CalcT>(rhs(j, i, k_ch)) - (val_prev - fk));
                            const float ck     = static_cast<float>(v_wg2(j, i, k_ch));
                            const float d2     = delta + ck;
                            const float inv_dk = helm_rsqrtf(d2);
                            const float sk     = -ck * inv_dk;
                            delta = wm_f + ck * (delta * (inv_dk * inv_dk));

                            const float yk = (k_ch == 0) ? (res * inv_dk) : ((res - s_prev * y_prev) * inv_dk);
                            const float wk = (k_ch == 0) ? (d_lfd(0) * yk)
                                                         : (d_lfd(k_ch) * yk + d_lfs(k_ch - 1) * y_prev);
                            s_w(k_ch, tid) = wk;
                            y_prev = yk;
                            s_prev = sk;

                            val_k += f_prev;
                            if (k == nz_l - 1) {
                                const float res_last = static_cast<float>(static_cast<CalcT>(rhs(j, i, k)) - (val_k + fk));
                                const float inv_dkl  = helm_rsqrtf(delta);
                                const float yk_l     = (res_last - s_prev * y_prev) * inv_dkl;
                                s_w(k, tid) = d_lfd(k) * yk_l + d_lfs(k - 1) * y_prev;
                            }
                        }

                        val_prev = val_k;
                        f_prev   = fk;
                        fv_prev  = fv_cur;

                        z_prev = z_cur;
                        z_cur  = z_next;
                        if (k + 2 < nz_l) {
                            z_next = static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, k + 2)
                                                            : v_zs.fallback(j, i, k + 2));
                        }
                        u_cur = u_next;
                        if (k + 2 < nz_l) u_next = u(j, i, k + 2);
                    }

                    col_project_EzT_4x(s_w, tid, d_EzT, nz_l, 0, ms, fast_rhs, j, i);
                    if (n_loc > 0) {
                        col_project_EzT_4x(s_w, tid, d_EzT, nz_l, ms, n_loc, loc_rhs, j, i);
                    }
                });
            });
    }

    // Fused SRAM-resident backward Ez + L_S^{-T} L_F^T congruence + Chebyshev increment update + grad_z(xk):
    //   mode == 0: standalone P_bwd -> writes x_out(j, i, k) = z_k
    //   mode == 1: Chebyshev init (sw=0) -> x_out = z_k * inv_dc; (if write_dx) dx = x_new
    //   mode == 2: Chebyshev sw>=1 -> dx_new = w_c * z_k + mom * dx; x_out = x_in + dx_new; (if write_dx) dx = dx_new
    template <typename LocInView, typename XInView, typename XOutView, typename DxView, typename GzView>
    void launch_P_bwd_fused_sram(const GaleView3D<float>& fast_u,
                                 const LocInView& loc_u,
                                 const XInView& x_in,
                                 const XOutView& x_out,
                                 const DxView& dx_buf,
                                 const GzView& gz_out,
                                 int mode, double inv_dc, double w_c, double mom,
                                 bool write_dx, bool write_gz) const {
        const int ny_l  = ny, nx_l = nx, nz_l = nz;
        if (nz_l <= 0) return;
        const int ms    = m_split;
        const int n_loc = nz_l - ms;

        auto v_zs  = z_s;
        auto v_wm  = wm;
        auto v_wg2 = wv_g2;
        auto d_lfd = d_lfd_f32;
        auto d_lfs = d_lfs_f32;
        ConstView2DRandomF d_Ez = d_Ez_f32;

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

        using XOutT      = typename XOutView::non_const_value_type;
        using DxValT     = typename DxView::non_const_value_type;
        using GzValT     = typename GzView::non_const_value_type;
        const XOutT inv_dc_t = static_cast<XOutT>(inv_dc);
        const XOutT w_c_t    = static_cast<XOutT>(w_c);
        const XOutT mom_t    = static_cast<XOutT>(mom);
        using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember = typename TeamPolicy::member_type;
        using Scratch2DF = Kokkos::View<float**, Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        const size_t shmem_bytes = 2u * Scratch2DF::shmem_size(nz_l, team_cols);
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
                        s_modal(m, tid) = fast_u(j, i, m);
                    }
                    for (int ml = 0; ml < n_loc; ++ml) {
                        s_modal(ms + ml, tid) = static_cast<float>(loc_u(j, i, ml));
                    }

                    const bool ana = v_wm.use_analytic;
                    const float h1_c  = ana ? v_wm.h1_2d(j, i)    : 0.0f;
                    const float h2_c  = ana ? v_wm.h2_2d(j, i)    : 0.0f;
                    const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;

                    // Pass 1: Factor reciprocal Cholesky diagonal in FP32 via rsqrtf -> store inv_dk in SRAM!
                    float delta = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, 0) : v_wm.fallback(j, i, 0);
                    for (int k = 0; k < nz_l - 1; ++k) {
                        const float ck      = static_cast<float>(v_wg2(j, i, k));
                        const float d2      = delta + ck;
                        const float inv_dk  = helm_rsqrtf(d2);
                        s_dbuf(k, tid) = inv_dk;
                        const float wm_next = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, k + 1)
                                                  : v_wm.fallback(j, i, k + 1);
                        delta = wm_next + ck * (delta * (inv_dk * inv_dk));
                    }
                    s_dbuf(nz_l - 1, tid) = helm_rsqrtf(delta);

                    // Pass 2: 4x-unrolled Ez * modal + FP32 L_S^{-T} L_F^T + Chebyshev increment + grad_z
                    float u_next   = 0.0f;
                    float out_next = 0.0f;
                    XOutT x_hi = XOutT(0), x_mid = XOutT(0);
                    float z_hi = 0.0f, z_mid = 0.0f;

                    for (int k_top = nz_l - 1; k_top >= 0; k_top -= 4) {
                        const int k_bot = (k_top >= 3) ? (k_top - 3) : 0;
                        const int n_blk = k_top - k_bot + 1;
                        float u_blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        if (n_blk == 4) {
                            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                            for (int m = 0; m < nz_l; ++m) {
                                const float sm = s_modal(m, tid);
                                u0 += d_Ez(k_top,     m) * sm;
                                u1 += d_Ez(k_top - 1, m) * sm;
                                u2 += d_Ez(k_top - 2, m) * sm;
                                u3 += d_Ez(k_top - 3, m) * sm;
                            }
                            u_blk[0] = u0;
                            u_blk[1] = u1;
                            u_blk[2] = u2;
                            u_blk[3] = u3;
                        } else {
                            for (int b = 0; b < n_blk; ++b) {
                                const int kk = k_top - b;
                                float acc = 0.0f;
                                for (int m = 0; m < nz_l; ++m) acc += d_Ez(kk, m) * s_modal(m, tid);
                                u_blk[b] = acc;
                            }
                        }

                        for (int b = 0; b < n_blk; ++b) {
                            const int   k      = k_top - b;
                            const float u_cur  = u_blk[b];
                            const float inv_dk = s_dbuf(k, tid);

                            if (k == nz_l - 1) {
                                out_next = (d_lfd(k) * u_cur) * inv_dk;
                            } else {
                                const float zk = d_lfd(k) * u_cur + d_lfs(k) * u_next;
                                const float sk = -static_cast<float>(v_wg2(j, i, k)) * inv_dk;
                                out_next = (zk - sk * out_next) * inv_dk;
                            }
                            u_next = u_cur;

                            const XOutT z_val = static_cast<XOutT>(out_next);
                            XOutT x_new = z_val;
                            if (mode == 0) {
                                x_out(j, i, k) = x_new;
                            } else if (mode == 1) {
                                x_new = z_val * inv_dc_t;
                                x_out(j, i, k) = x_new;
                                if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(x_new);
                            } else {
                                const XOutT dx_new = w_c_t * z_val + mom_t * static_cast<XOutT>(dx_buf(j, i, k));
                                x_new = static_cast<XOutT>(x_in(j, i, k)) + dx_new;
                                x_out(j, i, k) = x_new;
                                if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(dx_new);
                            }

                            if (write_gz) {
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

                    if (write_gz && nz_l >= 2) {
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

                double val_prev = 0.0;
                double f_prev   = 0.0;
                double fv_prev  = 0.0;

                double z_prev = 0.0;
                double z_cur  = static_cast<double>(v_zs(j, i, 0));
                double z_next = (nz_l > 1) ? static_cast<double>(v_zs(j, i, 1)) : z_cur;
                double u_cur  = u(j, i, 0);
                double u_next = (nz_l > 1) ? u(j, i, 1) : 0.0;

                for (int k = 0; k < nz_l; ++k) {
                    const double u_c  = u_cur;
                    const double gz_c = static_cast<double>(gz(j, i, k));

                    double fx_e = 0.0, fx_w = 0.0, fy_n = 0.0, fy_s = 0.0;
                    double zx_e = 0.0, zx_w = 0.0, zy_n = 0.0, zy_s = 0.0;

                    if (has_e) {
                        zx_e = (static_cast<double>(v_zs(j, ip, k)) - z_cur) * inv_dx;
                        const double du_dx = (u(j, ip, k) - u_c) * inv_dx -
                                             zx_e * 0.5 * (gz_c + static_cast<double>(gz(j, ip, k)));
                        fx_e = static_cast<double>(v_wxf(j, i, k)) * du_dx;
                    }
                    if (has_w) {
                        zx_w = (z_cur - static_cast<double>(v_zs(j, im, k))) * inv_dx;
                        const double du_dx = (u_c - u(j, im, k)) * inv_dx -
                                             zx_w * 0.5 * (static_cast<double>(gz(j, im, k)) + gz_c);
                        fx_w = static_cast<double>(v_wxf(j, im, k)) * du_dx;
                    }
                    if (has_n) {
                        zy_n = (static_cast<double>(v_zs(jp, i, k)) - z_cur) * inv_dy;
                        const double du_dy = (u(jp, i, k) - u_c) * inv_dy -
                                             zy_n * 0.5 * (gz_c + static_cast<double>(gz(jp, i, k)));
                        fy_n = static_cast<double>(v_wyf(j, i, k)) * du_dy;
                    }
                    if (has_s) {
                        zy_s = (z_cur - static_cast<double>(v_zs(jm, i, k))) * inv_dy;
                        const double du_dy = (u_c - u(jm, i, k)) * inv_dy -
                                             zy_s * 0.5 * (static_cast<double>(gz(jm, i, k)) + gz_c);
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

                    const double inv_dzc = (k == 0)
                                               ? (1.0 / (z_next - z_cur))
                                               : ((k == nz_l - 1) ? (1.0 / (z_cur - z_prev))
                                                                  : (1.0 / (z_next - z_prev)));
                    const double zf_k   = -0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                    const double fk     = zf_k * inv_dzc;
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
        return std::sqrt(std::max(0.0, sum_sq));
    }

    // Zero-VRAM BF16 aliasing of BOTH loc_rhs and loc_u inside s_tmp (FP32 nz = 2*nz BF16 >= 2*n_loc!)
    void alias_bf16_loc_views(int ny_l, int nx_l, int nz_l, int n_loc,
                              GaleView3DUnmanaged<BFloat16>& loc_rhs,
                              GaleView3DUnmanaged<BFloat16>& loc_u) const {
        if (n_loc <= 0) {
            loc_rhs = GaleView3DUnmanaged<BFloat16>();
            loc_u   = GaleView3DUnmanaged<BFloat16>();
            return;
        }
        const size_t total_bf16 = static_cast<size_t>(ny_l) * static_cast<size_t>(nx_l) *
                                  static_cast<size_t>(nz_l) * 2u;
        const size_t loc_elems  = static_cast<size_t>(ny_l) * static_cast<size_t>(nx_l) *
                                  static_cast<size_t>(n_loc);
        const size_t aligned    = (loc_elems + 63u) & ~size_t(63u);
        const size_t u_off      = (aligned + loc_elems <= total_bf16) ? aligned : loc_elems;
        auto* base = reinterpret_cast<BFloat16*>(s_tmp.data());
        loc_rhs = GaleView3DUnmanaged<BFloat16>(base, ny_l, nx_l, n_loc);
        loc_u   = GaleView3DUnmanaged<BFloat16>(base + u_off, ny_l, nx_l, n_loc);
    }

    // On-the-fly |G|^2-augmented SPD Cholesky-congruence preconditioner: out = P_SLEVE^{-1} * v
    // Safe even when v and out alias the same View!
    void apply_P_inv(const GaleView3D<double>& v, const GaleView3D<double>& out,
                     bool fp16_local = true) const {
        const int ny_l  = ny, nx_l = nx, nz_l = nz;
        const int ms    = m_split;
        const int n_loc = nz_l - ms;

        auto fast_rhs = s_fast_rhs;
        auto fast_u   = s_fast_u;

        if (fp16_local) {
            // Alias BOTH BF16 loc_rhs and loc_u inside s_tmp (0 B extra VRAM, s_gz untouched!)
            GaleView3DUnmanaged<BFloat16> loc_rhs_bf16, loc_u_bf16;
            alias_bf16_loc_views(ny_l, nx_l, nz_l, n_loc, loc_rhs_bf16, loc_u_bf16);
            launch_P_fwd_sram(v, fast_rhs, loc_rhs_bf16);
            mg2d.solve_batched(d_kappa2_f32, fast_rhs, fast_u, mg_vcycles);
            if (n_loc > 0) {
                launch_fused_sram_cheb_loc<float, 32, BFloat16>(loc_rhs_bf16, loc_u_bf16);
            }
            launch_P_bwd_fused_sram(fast_u, loc_u_bf16, out, out, s_xkm1, s_gz, 0, 0.0, 0.0, 0.0, false, false);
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

        mg2d.solve_batched(d_kappa2_f32, fast_rhs, fast_u, mg_vcycles);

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

                for (int m = 0; m < ms; ++m) modal_col[m] = static_cast<double>(fast_u(j, i, m));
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
        return std::sqrt(std::max(0.0, dot3d(a, a)));
    }

    // Zero-Allreduce Fused Preconditioned Chebyshev outer solver (stores only xk, xkm1, b;
    // zero dot products inside the iteration loop, Kokkos-Graph friendly!).
    // Fast path (fp16_local=true):
    //   - Uses 2 fused SRAM-resident 3D kernels per iteration (H_res_P_fwd_sram + P_bwd_cheb_sram)
    //     + FP32 GaleLayout Multigrid2DSolver + zero-VRAM FP32 local Chebyshev aliased inside s_tmp!
    //   - Eliminates apply_grad_z, cheb_res, cheb_init, cheb_update, and all tmp round-trips!
    // Returns final true relative residual ||b - H x||_2 / ||b||_2 (optional when compute_final_res=true).
    double solve_fused_chebyshev(const GaleView3D<double>& rhs,
                                 const GaleView3D<double>& x_out,
                                 int n_iters = -1,
                                 bool fp16_local = true,
                                 bool compute_final_res = true,
                                 const GaleView3D<float>& ext_loc_u = GaleView3D<float>(),
                                 bool keep_final_gz = false) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        const int iters = (n_iters > 0) ? n_iters : settings.cheb_outer_iters;

        double n0 = 1.0;
        if (compute_final_res) {
            n0 = norm3d(rhs);
            if (n0 == 0.0) {
                Kokkos::deep_copy(x_out, 0.0);
                if (keep_final_gz) Kokkos::deep_copy(s_gz, 0.0f);
                return 0.0;
            }
        }

        const double d_c = 0.5 * (cheb_lmax + cheb_lmin);
        const double c_c = 0.5 * (cheb_lmax - cheb_lmin);
        const double inv_dc = 1.0 / d_c;

        auto xk = x_out;

        if (fp16_local) {
            const int n_loc = nz_l - m_split;
            // Zero-VRAM BF16 aliasing of BOTH loc_rhs and loc_u inside s_tmp (2x less HBM3 I/O!)
            GaleView3DUnmanaged<BFloat16> loc_rhs, loc_u;
            alias_bf16_loc_views(ny_l, nx_l, nz_l, n_loc, loc_rhs, loc_u);

            // FP32 Chebyshev increment dx = x_k - x_{k-1} (s_xkm1) & FP32 grad_z (s_gz)
            auto dx_f32 = s_xkm1;
            auto gz_f32 = s_gz;
            (void)ext_loc_u;

            const bool need_dx0 = (iters > 1);
            const bool need_gz0 = (iters > 1) || compute_final_res || keep_final_gz;

            // Iteration 1 (sw = 0): x_1 = P^{-1} b / d_c, also produces gz_f32(x_1) & dx_f32 when needed!
            launch_P_fwd_sram(rhs, s_fast_rhs, loc_rhs);
            mg2d.solve_batched(d_kappa2_f32, s_fast_rhs, s_fast_u, mg_vcycles);
            if (n_loc > 0) {
                launch_fused_sram_cheb_loc<float, 32, BFloat16>(loc_rhs, loc_u);
            }
            launch_P_bwd_fused_sram(s_fast_u, loc_u, xk, xk, dx_f32, gz_f32, 1, inv_dc, 0.0, 0.0, need_dx0, need_gz0);

            // Iterations 2..iters: fused (H*xk + rhs-H*xk + P_fwd) -> (MG + 32x32 BF16 loc_cheb) -> (P_bwd + cheb_upd + grad_z)
            double w_c = 0.0;
            for (int sw = 1; sw < iters; ++sw) {
                launch_H_res_P_fwd_sram(rhs, xk, gz_f32, s_fast_rhs, loc_rhs);
                mg2d.solve_batched(d_kappa2_f32, s_fast_rhs, s_fast_u, mg_vcycles);
                if (n_loc > 0) {
                    launch_fused_sram_cheb_loc<float, 32, BFloat16>(loc_rhs, loc_u);
                }

                if (sw == 1) {
                    w_c = 1.0 / (d_c - 0.5 * c_c * c_c * inv_dc);
                } else {
                    w_c = 1.0 / (d_c - 0.25 * c_c * c_c * w_c);
                }
                const double mom     = d_c * w_c - 1.0;
                const bool   need_dx = (sw + 1 < iters);
                const bool   need_gz = (sw + 1 < iters) || compute_final_res || keep_final_gz;
                launch_P_bwd_fused_sram(s_fast_u, loc_u, xk, xk, dx_f32, gz_f32, 2, inv_dc, w_c, mom, need_dx, need_gz);
            }

            if (!compute_final_res) return 0.0;
            return compute_H_res_norm_fused(rhs, x_out, gz_f32) / n0;
        }

        // Exact FP64 local-mode Chebyshev path (fp16_local == false, diagnostic/test path)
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
        const int n_tot = ny_l * nx_l * nz_l;
        const int m = std::min(n_tot, std::max(4, lanczos_steps));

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
            apply_P_inv(hq_cur, w_vec, fp16_local);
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
