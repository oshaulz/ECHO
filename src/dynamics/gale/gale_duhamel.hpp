#pragma once

#include "core/types.hpp"
#include "dynamics/gale/gale_types.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

namespace echo::gale {

// =============================================================================
// 1. Coalesced Catmull-Rom Bicubic Pullback Kernels (2D Periodic & 3D-Ready)
// =============================================================================
ECHO_INLINE void catmull_rom_weights(double t, double w[4]) {
    const double t2 = t * t;
    const double t3 = t2 * t;
    w[0] = -0.5 * t + t2 - 0.5 * t3;
    w[1] =  1.0 - 2.5 * t2 + 1.5 * t3;
    w[2] =  0.5 * t + 2.0 * t2 - 1.5 * t3;
    w[3] = -0.5 * t2 + 0.5 * t3;
}

ECHO_INLINE int wrap_index(int i, int n) {
    int r = i % n;
    return (r < 0) ? (r + n) : r;
}

ECHO_INLINE double wrap_coord(double x, double L) {
    double r = Kokkos::fmod(x, L);
    return (r < 0.0) ? (r + L) : r;
}

// 2D periodic Catmull-Rom bicubic interpolation on an (nx x ny) row-major [i * ny + j] grid
// covering [0, lx) x [0, ly) with cell centers at (i + 0.5) * dx, (j + 0.5) * dy.
template <typename FieldT>
inline double bicubic_periodic_2d(const FieldT* field, int nx, int ny,
                                  double xq, double yq, double lx, double ly) {
    const double u = wrap_coord(xq, lx) / lx * static_cast<double>(nx) - 0.5;
    const double v = wrap_coord(yq, ly) / ly * static_cast<double>(ny) - 0.5;

    const int i0 = static_cast<int>(std::floor(u));
    const int j0 = static_cast<int>(std::floor(v));
    const double fx = u - static_cast<double>(i0);
    const double fy = v - static_cast<double>(j0);

    double wx[4];
    double wy[4];
    catmull_rom_weights(fx, wx);
    catmull_rom_weights(fy, wy);

    double out = 0.0;
    for (int a = 0; a < 4; ++a) {
        const int ia = wrap_index(i0 + a - 1, nx);
        const FieldT* row_ptr = field + static_cast<size_t>(ia) * static_cast<size_t>(ny);
        double row = 0.0;
        for (int b = 0; b < 4; ++b) {
            const int jb = wrap_index(j0 + b - 1, ny);
            row += wy[b] * static_cast<double>(row_ptr[jb]);
        }
        out += wx[a] * row;
    }
    return out;
}

// =============================================================================
// 2. Reusable 2D (3D-Ready) Forced Duhamel Scalar Transport Engine
//    - 2 composed 2x-coarse relative-displacement flow maps Delta X
//    - Coalesced Catmull-Rom bicubic pullback from fine snapshot q_w
//    - Fine-resolution accumulated forcing Delta q_S
//    - Donor-capped (Zalesak) tile-local FV boundary-flux mass budget
//    - Sign-aware tile-local Priestley restoration (min q >= 0, tile err < 1e-12)
// =============================================================================
struct Duhamel2DConfig {
    int    nx             = 64;
    int    ny             = 64;
    double lx             = 128.0;
    double ly             = 128.0;
    int    coarse_factor  = 2;       // 2x-coarse maps (e.g. 4 km for 2 km fine)
    int    tile_n         = TILE_N;  // 16x16 FV tiles
    int    window_steps   = 18;      // Steps per composed map
    int    max_maps       = 2;       // 2 composed relative-displacement maps
    bool   nonnegative    = true;    // Strict non-negativity (moisture) vs sign-changing theta'
    bool   use_bf16_snap  = false;   // Optional BF16 snapshot storage matching Table 2
};

struct Duhamel2DTransport {
    Duhamel2DConfig cfg;
    int nx_c = 0;
    int ny_c = 0;
    int nt_x = 0;
    int nt_y = 0;
    double dx = 1.0;
    double dy = 1.0;
    double dx_c = 2.0;
    double dy_c = 2.0;

    // Fine snapshot q_w (either FP64 or BF16), fine accumulated impulse dq_S
    std::vector<double>   q_snap_f64;
    std::vector<BFloat16> q_snap_bf16;
    std::vector<double>   dq_S;

    // 2 composed 2x-coarse relative-displacement maps (dx_map, dy_map)
    std::vector<std::vector<double>> maps_dx;
    std::vector<std::vector<double>> maps_dy;
    std::vector<double> cur_dx;
    std::vector<double> cur_dy;

    // Exact tile-local conservative FV mass budget M_{q,e}^{FV} [nt_x x nt_y]
    std::vector<double> tile_mass;

    int step_in_window = 0;

    explicit Duhamel2DTransport(const Duhamel2DConfig& config = Duhamel2DConfig{}) : cfg(config) {
        nx_c = cfg.nx / cfg.coarse_factor;
        ny_c = cfg.ny / cfg.coarse_factor;
        nt_x = cfg.nx / cfg.tile_n;
        nt_y = cfg.ny / cfg.tile_n;
        dx   = cfg.lx / static_cast<double>(cfg.nx);
        dy   = cfg.ly / static_cast<double>(cfg.ny);
        dx_c = cfg.lx / static_cast<double>(nx_c);
        dy_c = cfg.ly / static_cast<double>(ny_c);

        const size_t n_fine   = static_cast<size_t>(cfg.nx) * static_cast<size_t>(cfg.ny);
        const size_t n_coarse = static_cast<size_t>(nx_c) * static_cast<size_t>(ny_c);
        q_snap_f64.assign(n_fine, 0.0);
        q_snap_bf16.assign(n_fine, BFloat16(0.0f));
        dq_S.assign(n_fine, 0.0);
        cur_dx.assign(n_coarse, 0.0);
        cur_dy.assign(n_coarse, 0.0);
        tile_mass.assign(static_cast<size_t>(nt_x) * static_cast<size_t>(nt_y), 0.0);
    }

    // Initialize from fine 2D field q0 [nx * ny] (row-major i * ny + j)
    void init(const std::vector<double>& q0) {
        const size_t n_fine = static_cast<size_t>(cfg.nx) * static_cast<size_t>(cfg.ny);
        q_snap_f64 = q0;
        if (cfg.use_bf16_snap) {
            for (size_t idx = 0; idx < n_fine; ++idx) {
                q_snap_bf16[idx] = BFloat16(static_cast<float>(q0[idx]));
            }
        }
        std::fill(dq_S.begin(), dq_S.end(), 0.0);
        std::fill(cur_dx.begin(), cur_dx.end(), 0.0);
        std::fill(cur_dy.begin(), cur_dy.end(), 0.0);
        maps_dx.clear();
        maps_dy.clear();
        step_in_window = 0;

        // Exact initial tile-local FV mass budgets
        const double cell_area = dx * dy;
        for (int ti = 0; ti < nt_x; ++ti) {
            for (int tj = 0; tj < nt_y; ++tj) {
                double m = 0.0;
                for (int li = 0; li < cfg.tile_n; ++li) {
                    const int i = ti * cfg.tile_n + li;
                    for (int lj = 0; lj < cfg.tile_n; ++lj) {
                        const int j = tj * cfg.tile_n + lj;
                        m += q0[static_cast<size_t>(i) * cfg.ny + j] * cell_area;
                    }
                }
                tile_mass[static_cast<size_t>(ti) * nt_y + tj] = m;
            }
        }
    }

    // Evaluate raw Duhamel reconstruction q_w(X_comp(xp, yp)) + dq_S(xp, yp) at arbitrary (xp, yp)
    double eval_q_at(double xp, double yp, bool include_dqS = true) const {
        double xq = wrap_coord(xp + bicubic_periodic_2d(cur_dx.data(), nx_c, ny_c, xp, yp, cfg.lx, cfg.ly), cfg.lx);
        double yq = wrap_coord(yp + bicubic_periodic_2d(cur_dy.data(), nx_c, ny_c, xp, yp, cfg.lx, cfg.ly), cfg.ly);

        for (int m = static_cast<int>(maps_dx.size()) - 1; m >= 0; --m) {
            const double ddx = bicubic_periodic_2d(maps_dx[static_cast<size_t>(m)].data(),
                                                   nx_c, ny_c, xq, yq, cfg.lx, cfg.ly);
            const double ddy = bicubic_periodic_2d(maps_dy[static_cast<size_t>(m)].data(),
                                                   nx_c, ny_c, xq, yq, cfg.lx, cfg.ly);
            xq = wrap_coord(xq + ddx, cfg.lx);
            yq = wrap_coord(yq + ddy, cfg.ly);
        }

        const double qw = cfg.use_bf16_snap
                              ? bicubic_periodic_2d(q_snap_bf16.data(), cfg.nx, cfg.ny, xq, yq, cfg.lx, cfg.ly)
                              : bicubic_periodic_2d(q_snap_f64.data(), cfg.nx, cfg.ny, xq, yq, cfg.lx, cfg.ly);
        if (!include_dqS) return qw;
        return qw + bicubic_periodic_2d(dq_S.data(), cfg.nx, cfg.ny, xp, yp, cfg.lx, cfg.ly);
    }

    // Advance one timestep [t_start, t_start + dt] with velocity vel(x, y, t, u, v)
    // and nonlinear source src(x, y, q).
    template <typename VelFn, typename SrcFn>
    void step(double t_start, double dt, VelFn&& vel, SrcFn&& src) {
        const double t_n   = t_start + dt;
        const double t_mid = t_start + 0.5 * dt;

        // 1. Compute shared tile-boundary FV fluxes (fx on x-faces, fy on y-faces)
        std::vector<double> fx(static_cast<size_t>(nt_x) * static_cast<size_t>(nt_y), 0.0);
        std::vector<double> fy(static_cast<size_t>(nt_x) * static_cast<size_t>(nt_y), 0.0);

        for (int ti = 0; ti < nt_x; ++ti) {
            const double xf = static_cast<double>(ti * cfg.tile_n) * dx;
            for (int tj = 0; tj < nt_y; ++tj) {
                double sum_f = 0.0;
                for (int lj = 0; lj < cfg.tile_n; ++lj) {
                    const double yf = (static_cast<double>(tj * cfg.tile_n + lj) + 0.5) * dy;
                    double uf = 0.0, vf = 0.0;
                    vel(xf, yf, t_mid, uf, vf);
                    double qf = eval_q_at(xf - 0.5 * dt * uf, yf - 0.5 * dt * vf, true);
                    if (cfg.nonnegative) qf = std::max(0.0, qf);
                    sum_f += uf * qf;
                }
                fx[static_cast<size_t>(ti) * nt_y + tj] = sum_f * dy * dt;
            }
        }

        for (int ti = 0; ti < nt_x; ++ti) {
            for (int tj = 0; tj < nt_y; ++tj) {
                const double yf = static_cast<double>(tj * cfg.tile_n) * dy;
                double sum_f = 0.0;
                for (int li = 0; li < cfg.tile_n; ++li) {
                    const double xf = (static_cast<double>(ti * cfg.tile_n + li) + 0.5) * dx;
                    double uf = 0.0, vf = 0.0;
                    vel(xf, yf, t_mid, uf, vf);
                    double qf = eval_q_at(xf - 0.5 * dt * uf, yf - 0.5 * dt * vf, true);
                    if (cfg.nonnegative) qf = std::max(0.0, qf);
                    sum_f += vf * qf;
                }
                fy[static_cast<size_t>(ti) * nt_y + tj] = sum_f * dx * dt;
            }
        }

        // 2. Donor-limited Zalesak cap on shared tile fluxes (guarantees tile_mass >= 0 & exact telescoping)
        if (cfg.nonnegative) {
            std::vector<double> ratio(static_cast<size_t>(nt_x) * static_cast<size_t>(nt_y), 1.0);
            for (int ti = 0; ti < nt_x; ++ti) {
                const int tip = (ti + 1) % nt_x;
                for (int tj = 0; tj < nt_y; ++tj) {
                    const int tjp = (tj + 1) % nt_y;
                    const double f_right = fx[static_cast<size_t>(tip) * nt_y + tj];
                    const double f_left  = fx[static_cast<size_t>(ti) * nt_y + tj];
                    const double f_top   = fy[static_cast<size_t>(ti) * nt_y + tjp];
                    const double f_bot   = fy[static_cast<size_t>(ti) * nt_y + tj];
                    const double outflow = std::max(0.0, f_right) + std::max(0.0, -f_left) +
                                           std::max(0.0, f_top)   + std::max(0.0, -f_bot);
                    if (outflow > 1.0e-18) {
                        ratio[static_cast<size_t>(ti) * nt_y + tj] =
                            std::min(1.0, std::max(0.0, tile_mass[static_cast<size_t>(ti) * nt_y + tj]) / outflow);
                    }
                }
            }
            for (int ti = 0; ti < nt_x; ++ti) {
                const int tim = (ti - 1 + nt_x) % nt_x;
                for (int tj = 0; tj < nt_y; ++tj) {
                    const int tjm = (tj - 1 + nt_y) % nt_y;
                    double& f_x = fx[static_cast<size_t>(ti) * nt_y + tj];
                    f_x *= (f_x >= 0.0) ? ratio[static_cast<size_t>(tim) * nt_y + tj]
                                        : ratio[static_cast<size_t>(ti) * nt_y + tj];
                    double& f_y = fy[static_cast<size_t>(ti) * nt_y + tj];
                    f_y *= (f_y >= 0.0) ? ratio[static_cast<size_t>(ti) * nt_y + tjm]
                                        : ratio[static_cast<size_t>(ti) * nt_y + tj];
                }
            }
        }

        // 3. Advance active 2x-coarse relative-displacement flow map (dx_map, dy_map)
        std::vector<double> next_dx(cur_dx.size(), 0.0);
        std::vector<double> next_dy(cur_dy.size(), 0.0);
        for (int ic = 0; ic < nx_c; ++ic) {
            const double xc = (static_cast<double>(ic) + 0.5) * dx_c;
            for (int jc = 0; jc < ny_c; ++jc) {
                const double yc = (static_cast<double>(jc) + 0.5) * dy_c;
                double u0 = 0.0, v0 = 0.0, um = 0.0, vm = 0.0;
                vel(xc, yc, t_n, u0, v0);
                vel(xc - 0.5 * dt * u0, yc - 0.5 * dt * v0, t_mid, um, vm);
                const double xd = xc - dt * um;
                const double yd = yc - dt * vm;
                const size_t idx = static_cast<size_t>(ic) * ny_c + jc;
                next_dx[idx] = (xd - xc) + bicubic_periodic_2d(cur_dx.data(), nx_c, ny_c, xd, yd, cfg.lx, cfg.ly);
                next_dy[idx] = (yd - yc) + bicubic_periodic_2d(cur_dy.data(), nx_c, ny_c, xd, yd, cfg.lx, cfg.ly);
            }
        }
        cur_dx.swap(next_dx);
        cur_dy.swap(next_dy);

        // 4. Advance fine-resolution accumulated forcing dq_S and update exact tile_mass budgets
        std::vector<double> next_dqS(dq_S.size(), 0.0);
        std::vector<double> src_tile(static_cast<size_t>(nt_x) * static_cast<size_t>(nt_y), 0.0);
        const double cell_area = dx * dy;

        for (int i = 0; i < cfg.nx; ++i) {
            const double xf = (static_cast<double>(i) + 0.5) * dx;
            const int ti = i / cfg.tile_n;
            for (int j = 0; j < cfg.ny; ++j) {
                const double yf = (static_cast<double>(j) + 0.5) * dy;
                const int tj = j / cfg.tile_n;
                double u0 = 0.0, v0 = 0.0, um = 0.0, vm = 0.0;
                vel(xf, yf, t_n, u0, v0);
                const double xm = xf - 0.5 * dt * u0;
                const double ym = yf - 0.5 * dt * v0;
                vel(xm, ym, t_mid, um, vm);
                const double xd = xf - dt * um;
                const double yd = yf - dt * vm;

                const double dq_dep = bicubic_periodic_2d(dq_S.data(), cfg.nx, cfg.ny, xd, yd, cfg.lx, cfg.ly);
                const double q_est  = eval_q_at(xf, yf, false) + dq_dep;
                const double sf     = src(xm, ym, q_est);
                next_dqS[static_cast<size_t>(i) * cfg.ny + j] = dq_dep + dt * sf;
                src_tile[static_cast<size_t>(ti) * nt_y + tj] += sf * cell_area * dt;
            }
        }
        dq_S.swap(next_dqS);

        for (int ti = 0; ti < nt_x; ++ti) {
            const int tip = (ti + 1) % nt_x;
            for (int tj = 0; tj < nt_y; ++tj) {
                const int tjp = (tj + 1) % nt_y;
                const size_t t_idx = static_cast<size_t>(ti) * nt_y + tj;
                const double net_x = fx[t_idx] - fx[static_cast<size_t>(tip) * nt_y + tj];
                const double net_y = fy[t_idx] - fy[static_cast<size_t>(ti) * nt_y + tjp];
                tile_mass[t_idx] += net_x + net_y + src_tile[t_idx];
            }
        }

        // 5. Window boundary: archive completed map into the 2-map stack
        ++step_in_window;
        if (step_in_window >= cfg.window_steps) {
            if (static_cast<int>(maps_dx.size()) + 1 < cfg.max_maps) {
                maps_dx.push_back(cur_dx);
                maps_dy.push_back(cur_dy);
                std::fill(cur_dx.begin(), cur_dx.end(), 0.0);
                std::fill(cur_dy.begin(), cur_dy.end(), 0.0);
                step_in_window = 0;
            }
        }
    }

    // Reconstruct fine field q and apply sign-aware tile-local Priestley mass restoration (Eq. 8).
    // Optionally accepts density weights rho [nx*ny] (default nullptr => uniform rho = 1).
    std::vector<double> reconstruct_and_restore(const double* rho_opt = nullptr) const {
        const size_t n_fine = static_cast<size_t>(cfg.nx) * static_cast<size_t>(cfg.ny);
        std::vector<double> q_out(n_fine, 0.0);

        for (int i = 0; i < cfg.nx; ++i) {
            const double xf = (static_cast<double>(i) + 0.5) * dx;
            for (int j = 0; j < cfg.ny; ++j) {
                const double yf = (static_cast<double>(j) + 0.5) * dy;
                double val = eval_q_at(xf, yf, true);
                if (cfg.nonnegative) val = std::max(0.0, val);
                q_out[static_cast<size_t>(i) * cfg.ny + j] = val;
            }
        }

        const int T = cfg.tile_n;
        const double cell_area = dx * dy;
        std::vector<double> qt(static_cast<size_t>(T) * static_cast<size_t>(T));
        std::vector<double> rt(static_cast<size_t>(T) * static_cast<size_t>(T));
        std::vector<double> grad_t(static_cast<size_t>(T) * static_cast<size_t>(T));

        for (int ti = 0; ti < nt_x; ++ti) {
            for (int tj = 0; tj < nt_y; ++tj) {
                for (int li = 0; li < T; ++li) {
                    const int i = ti * T + li;
                    for (int lj = 0; lj < T; ++lj) {
                        const int j = tj * T + lj;
                        const size_t g_idx = static_cast<size_t>(i) * cfg.ny + j;
                        const size_t l_idx = static_cast<size_t>(li) * T + lj;
                        qt[l_idx] = q_out[g_idx];
                        rt[l_idx] = rho_opt ? rho_opt[g_idx] : 1.0;
                    }
                }

                // Tile-local |grad q| (central interior, one-sided at tile edges)
                for (int li = 0; li < T; ++li) {
                    const int im = std::max(0, li - 1);
                    const int ip = std::min(T - 1, li + 1);
                    const double d_x = static_cast<double>(ip - im) * dx;
                    for (int lj = 0; lj < T; ++lj) {
                        const int jm = std::max(0, lj - 1);
                        const int jp = std::min(T - 1, lj + 1);
                        const double d_y = static_cast<double>(jp - jm) * dy;
                        const double gx = (qt[static_cast<size_t>(ip) * T + lj] - qt[static_cast<size_t>(im) * T + lj]) / d_x;
                        const double gy = (qt[static_cast<size_t>(li) * T + jp] - qt[static_cast<size_t>(li) * T + jm]) / d_y;
                        grad_t[static_cast<size_t>(li) * T + lj] = std::hypot(gx, gy);
                    }
                }

                const double target_mass = tile_mass[static_cast<size_t>(ti) * nt_y + tj];
                auto cur_mass_fn = [&]() {
                    double m = 0.0;
                    for (size_t idx = 0; idx < qt.size(); ++idx) m += rt[idx] * qt[idx] * cell_area;
                    return m;
                };

                const double dM = target_mass - cur_mass_fn();
                if (!cfg.nonnegative || dM >= 0.0) {
                    double w_sum = 0.0;
                    for (size_t idx = 0; idx < qt.size(); ++idx) w_sum += rt[idx] * grad_t[idx] * cell_area;
                    if (w_sum > 1.0e-12 * static_cast<double>(T * T) * cell_area) {
                        const double scale = dM / w_sum;
                        for (size_t idx = 0; idx < qt.size(); ++idx) {
                            qt[idx] += scale * grad_t[idx];
                        }
                    } else {
                        double r_sum = 0.0;
                        for (size_t idx = 0; idx < qt.size(); ++idx) r_sum += rt[idx] * cell_area;
                        const double dq = (r_sum > 0.0) ? (dM / r_sum) : 0.0;
                        for (size_t idx = 0; idx < qt.size(); ++idx) qt[idx] += dq;
                    }
                } else {
                    // Nonnegative q >= 0 with dM < 0: iterative sign-aware Priestley (Eq. 8)
                    for (int iter = 0; iter < 12; ++iter) {
                        const double rem = target_mass - cur_mass_fn();
                        if (std::abs(rem) <= 1.0e-15 * std::max(1.0, std::abs(target_mass))) {
                            break;
                        }
                        double w_sum = 0.0;
                        for (size_t idx = 0; idx < qt.size(); ++idx) {
                            w_sum += rt[idx] * qt[idx] * (grad_t[idx] + 1.0e-3) * cell_area;
                        }
                        if (w_sum <= 1.0e-18) {
                            const double m_cur = cur_mass_fn();
                            if (m_cur > 0.0) {
                                const double fac = std::max(0.0, target_mass) / m_cur;
                                for (size_t idx = 0; idx < qt.size(); ++idx) qt[idx] *= fac;
                            }
                            break;
                        }
                        const double scale = rem / w_sum;
                        for (size_t idx = 0; idx < qt.size(); ++idx) {
                            const double dq = scale * qt[idx] * (grad_t[idx] + 1.0e-3);
                            qt[idx] += std::max(-qt[idx], dq);
                        }
                    }
                }

                for (int li = 0; li < T; ++li) {
                    const int i = ti * T + li;
                    for (int lj = 0; lj < T; ++lj) {
                        const int j = tj * T + lj;
                        q_out[static_cast<size_t>(i) * cfg.ny + j] = qt[static_cast<size_t>(li) * T + lj];
                    }
                }
            }
        }

        return q_out;
    }

    // Maximum tile-local FV conservation residual across all tiles
    double max_tile_conservation_error(const std::vector<double>& q_field,
                                       const double* rho_opt = nullptr) const {
        const int T = cfg.tile_n;
        const double cell_area = dx * dy;
        double max_err = 0.0;
        for (int ti = 0; ti < nt_x; ++ti) {
            for (int tj = 0; tj < nt_y; ++tj) {
                double m = 0.0;
                for (int li = 0; li < T; ++li) {
                    const int i = ti * T + li;
                    for (int lj = 0; lj < T; ++lj) {
                        const int j = tj * T + lj;
                        const size_t g_idx = static_cast<size_t>(i) * cfg.ny + j;
                        const double r = rho_opt ? rho_opt[g_idx] : 1.0;
                        m += r * q_field[g_idx] * cell_area;
                    }
                }
                max_err = std::max(max_err, std::abs(m - tile_mass[static_cast<size_t>(ti) * nt_y + tj]));
            }
        }
        return max_err;
    }
};

// Standard fine-grid cubic semi-Lagrangian single step (reference comparison for Gate 0D)
template <typename VelFn, typename SrcFn>
inline void step_cubic_sl_2d(std::vector<double>& q, int nx, int ny,
                             double lx, double ly, double t_start, double dt,
                             VelFn&& vel, SrcFn&& src) {
    const double dx = lx / static_cast<double>(nx);
    const double dy = ly / static_cast<double>(ny);
    const double t_n   = t_start + dt;
    const double t_mid = t_start + 0.5 * dt;

    std::vector<double> q_next(q.size(), 0.0);
    for (int i = 0; i < nx; ++i) {
        const double xf = (static_cast<double>(i) + 0.5) * dx;
        for (int j = 0; j < ny; ++j) {
            const double yf = (static_cast<double>(j) + 0.5) * dy;
            double u0 = 0.0, v0 = 0.0, um = 0.0, vm = 0.0;
            vel(xf, yf, t_n, u0, v0);
            const double xm = xf - 0.5 * dt * u0;
            const double ym = yf - 0.5 * dt * v0;
            vel(xm, ym, t_mid, um, vm);
            const double q_dep = bicubic_periodic_2d(q.data(), nx, ny, xf - dt * um, yf - dt * vm, lx, ly);
            q_next[static_cast<size_t>(i) * ny + j] = q_dep + dt * src(xm, ym, q_dep);
        }
    }
    q.swap(q_next);
}

}  // namespace echo::gale
