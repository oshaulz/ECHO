#include "physics/turbulence/smagorinsky.hpp"
#include "dynamics/boundary.hpp"

namespace echo::turbulence {

namespace {
ECHO_INLINE Real eval_kh_inline(const View4D<Real>& km, int e, int k, int j, int i,
                                Real kh_scale, Real k_cap, bool const_visc) {
    Real kv = km(e, k, j, i) * kh_scale;
    return const_visc ? kv : Kokkos::min(kv, k_cap);
}
}  // namespace

void add_smagorinsky_tendencies(const Grid& grid, const ReferenceState& ref,
                                const ModelConfig& mcfg, State& state, DycoreWorkspace& ws,
                                bool recompute_eddy_visc) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const Real cs2 = static_cast<Real>(mcfg.smag_cs * mcfg.smag_cs);
    const Real inv_pr = static_cast<Real>(1.0 / mcfg.prandtl_t);
    const Real inv_pr_h = static_cast<Real>(1.0 / std::max(0.1, mcfg.prandtl_t_horiz));
    const Real k_min = static_cast<Real>(mcfg.k_min);
    const bool has_y = (ny > 1);
    const bool do_vert = !mcfg.enable_pbl_tke;  // Avoid double-counting vertical mixing when PBL TKE is active
    const bool const_visc = (mcfg.smag_cs == 0.0);

    auto u = state.u;
    auto v = state.v;
    auto w = state.w;
    auto thp = state.theta_p;
    auto km = state.km;

    auto th_bar = ref.theta_bar;
    auto dz_s = grid.dz_s;
    auto dz_w = grid.dz_w;
    auto dx_s_v   = grid.dx_s;
    auto dy_s_v   = grid.dy_s;
    auto inv_dx_s = grid.inv_dx_s;
    auto inv_dx_u = grid.inv_dx_u;
    auto inv_dy_s = grid.inv_dy_s;
    auto inv_dy_v = grid.inv_dy_v;
    auto msf      = grid.msf;

    // 1. Compute eddy viscosity Km ONCE per RK3 macro-step (Kh = Km / Pr_t evaluated inline)
    const Real dt_safe = Kokkos::max(Real(0.1), static_cast<Real>(mcfg.dt));
    if (recompute_eddy_visc) {
        if (const_visc) {
            Kokkos::deep_copy(km, k_min);
        } else {
            const Real cs2_2d = cs2;  // Honor configured mcfg.smag_cs (parity with gale_3d.cpp)
            Kokkos::parallel_for(
                "turb.smag_eddy_visc",
                Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<4>>(
                    {0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
                KOKKOS_LAMBDA(int e, int k, int j, int i) {
                    Real m_c    = msf(j, i);
                    Real inv_m  = Real(1.0) / Kokkos::max(Real(0.25), m_c);
                    Real dx_loc = dx_s_v(i) * inv_m;
                    Real dy_loc = has_y ? (dy_s_v(j) * inv_m) : dx_loc;
                    Real idx_l  = inv_dx_s(i) * m_c;
                    Real idy_l  = inv_dy_s(j) * m_c;
                    Real dh_min = Kokkos::min(dx_loc, dy_loc);

                    Real u_x = (u(e, k, j, i + 1) - u(e, k, j, i)) * idx_l;
                    Real v_y = has_y ? (v(e, k, j + 1, i) - v(e, k, j, i)) * idy_l : Real(0.0);
                    Real u_y = Real(0.0);
                    Real v_x = Real(0.0);
                    if (has_y) {
                        u_y = Real(0.25) * ((u(e, k, j + 1, i) + u(e, k, j + 1, i + 1)) -
                                            (u(e, k, j - 1, i) + u(e, k, j - 1, i + 1))) * idy_l;
                        v_x = Real(0.25) * ((v(e, k, j, i + 1) + v(e, k, j + 1, i + 1)) -
                                            (v(e, k, j, i - 1) + v(e, k, j + 1, i - 1))) * idx_l;
                    }

                    Real km_val = Real(0.0);

                    if (!do_vert) {
                        // Decoupled 2D Horizontal Smagorinsky (WRF km_opt=4):
                        //   D_h^2 = (u_x - v_y)^2 + (u_y + v_x)^2, l_h^2 = c_s^2 * dx * dy
                        //   NO dry -N^2/Pr killer, and strictly horizontal CFL stability cap!
                        Real dh_t  = u_x - v_y;
                        Real dh_s  = u_y + v_x;
                        Real def_h = Kokkos::sqrt(dh_t * dh_t + dh_s * dh_s);
                        Real lh2   = cs2_2d * dx_loc * dy_loc;
                        Real k_cap_h = Real(0.12) * dh_min * dh_min / dt_safe;
                        km_val = Kokkos::min(k_min + lh2 * def_h, k_cap_h);
                    } else {
                        // Full 3D Smagorinsky-Lilly (LES / idealized benchmarks without PBL)
                        Real dz = dz_s(k, j, i);
                        Real inv_dz = Real(1.0) / dz;
                        Real delta = has_y ? Kokkos::cbrt(dx_loc * dy_loc * dz)
                                           : Kokkos::sqrt(dx_loc * dz);
                        Real l2 = cs2 * delta * delta;

                        Real s11 = u_x;
                        Real s22 = v_y;
                        Real s33 = (w(e, k + 1, j, i) - w(e, k, j, i)) * inv_dz;

                        int km_i = Kokkos::max(0, k - 1);
                        int kp_i = Kokkos::min(nz - 1, k + 1);
                        Real dz_span = (k > 0 && k < nz - 1) ? (dz_w(k, j, i) + dz_w(k + 1, j, i)) : dz;
                        Real inv_dz2 = Real(1.0) / dz_span;

                        Real du_dz = Real(0.5) * ((u(e, kp_i, j, i) + u(e, kp_i, j, i + 1)) -
                                                  (u(e, km_i, j, i) + u(e, km_i, j, i + 1))) * inv_dz2;
                        Real dw_dx = Real(0.25) * ((w(e, k, j, i + 1) + w(e, k + 1, j, i + 1)) -
                                                   (w(e, k, j, i - 1) + w(e, k + 1, j, i - 1))) * idx_l;
                        Real s13 = Real(0.5) * (du_dz + dw_dx);

                        Real s12 = has_y ? (Real(0.5) * (u_y + v_x)) : Real(0.0);
                        Real s23 = Real(0.0);
                        if (has_y) {
                            Real dv_dz = Real(0.5) * ((v(e, kp_i, j, i) + v(e, kp_i, j + 1, i)) -
                                                      (v(e, km_i, j, i) + v(e, km_i, j + 1, i))) * inv_dz2;
                            Real dw_dy = Real(0.25) * ((w(e, k, j + 1, i) + w(e, k + 1, j + 1, i)) -
                                                       (w(e, k, j - 1, i) + w(e, k + 1, j - 1, i))) * idy_l;
                            s23 = Real(0.5) * (dv_dz + dw_dy);
                        }

                        Real def2 = Real(2.0) * (s11 * s11 + s22 * s22 + s33 * s33) +
                                    Real(4.0) * (s12 * s12 + s13 * s13 + s23 * s23);

                        Real th_top = th_bar(kp_i, j, i) + thp(e, kp_i, j, i);
                        Real th_bot = th_bar(km_i, j, i) + thp(e, km_i, j, i);
                        Real th_c = th_bar(k, j, i) + thp(e, k, j, i);
                        Real n2 = static_cast<Real>(phys::g) * (th_top - th_bot) * inv_dz2 / th_c;

                        Real eff_def2 = Kokkos::max(Real(0.0), def2 - inv_pr * n2);
                        km_val = k_min + l2 * Kokkos::sqrt(eff_def2);

                        Real k_cap = Real(0.12) * Kokkos::min(dh_min * dh_min, dz * dz) / dt_safe;
                        km_val = Kokkos::min(km_val, k_cap);
                    }

                    km(e, k, j, i) = km_val;
                });

            bc::fill_scalar_halos_1(km, grid.cfg);
        }
    }

    auto ru = ws.ru;
    auto rv = ws.rv;
    auto rw = ws.rw;
    auto rth = ws.rtheta;
    auto qv = state.qv;
    auto rqv = ws.rqv;
    const bool has_moist = mcfg.enable_microphysics;

    // 2. Diffusive flux divergence for u
    Kokkos::parallel_for(
        "turb.diff_u",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<4>>(
            {0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx + 1}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            Real m_u = Real(0.5) * (msf(j, i - 1) + msf(j, i));
            Real diff = (km(e, k, j, i) * (u(e, k, j, i + 1) - u(e, k, j, i)) * inv_dx_s(i) -
                         km(e, k, j, i - 1) * (u(e, k, j, i) - u(e, k, j, i - 1)) * inv_dx_s(i - 1)) * inv_dx_u(i);

            if (has_y) {
                Real kn = Real(0.25) * (km(e, k, j, i - 1) + km(e, k, j, i) +
                                        km(e, k, j + 1, i - 1) + km(e, k, j + 1, i));
                Real ks = Real(0.25) * (km(e, k, j - 1, i - 1) + km(e, k, j - 1, i) +
                                        km(e, k, j, i - 1) + km(e, k, j, i));
                diff += (kn * (u(e, k, j + 1, i) - u(e, k, j, i)) * inv_dy_v(j + 1) -
                         ks * (u(e, k, j, i) - u(e, k, j - 1, i)) * inv_dy_v(j)) * inv_dy_s(j);
            }
            diff *= (m_u * m_u);

            if (do_vert) {
                Real dz_c = Real(0.5) * (dz_s(k, j, i - 1) + dz_s(k, j, i));
                Real fz_t = Real(0.0);
                Real fz_b = Real(0.0);
                if (k < nz - 1) {
                    Real kt = Real(0.25) * (km(e, k, j, i - 1) + km(e, k, j, i) +
                                            km(e, k + 1, j, i - 1) + km(e, k + 1, j, i));
                    Real dzt = Real(0.5) * (dz_w(k + 1, j, i - 1) + dz_w(k + 1, j, i));
                    fz_t = kt * (u(e, k + 1, j, i) - u(e, k, j, i)) / dzt;
                }
                if (k > 0) {
                    Real kb = Real(0.25) * (km(e, k - 1, j, i - 1) + km(e, k - 1, j, i) +
                                            km(e, k, j, i - 1) + km(e, k, j, i));
                    Real dzb = Real(0.5) * (dz_w(k, j, i - 1) + dz_w(k, j, i));
                    fz_b = kb * (u(e, k, j, i) - u(e, k - 1, j, i)) / dzb;
                }
                diff += (fz_t - fz_b) / dz_c;
            }
            ru(e, k, j, i) += diff;
        });

    // 3. Diffusive flux divergence for v (when 3D)
    if (has_y) {
        Kokkos::parallel_for(
            "turb.diff_v",
            Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<4>>(
                {0, 0, ng, ng}, {ne, nz, ng + ny + 1, ng + nx}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                Real m_v = Real(0.5) * (msf(j - 1, i) + msf(j, i));
                Real ke = Real(0.25) * (km(e, k, j - 1, i) + km(e, k, j, i) +
                                        km(e, k, j - 1, i + 1) + km(e, k, j, i + 1));
                Real kw = Real(0.25) * (km(e, k, j - 1, i - 1) + km(e, k, j, i - 1) +
                                        km(e, k, j - 1, i) + km(e, k, j, i));
                Real diff = (ke * (v(e, k, j, i + 1) - v(e, k, j, i)) * inv_dx_u(i + 1) -
                             kw * (v(e, k, j, i) - v(e, k, j, i - 1)) * inv_dx_u(i)) * inv_dx_s(i);

                diff += (km(e, k, j, i) * (v(e, k, j + 1, i) - v(e, k, j, i)) * inv_dy_s(j) -
                         km(e, k, j - 1, i) * (v(e, k, j, i) - v(e, k, j - 1, i)) * inv_dy_s(j - 1)) * inv_dy_v(j);
                diff *= (m_v * m_v);

                if (do_vert) {
                    Real dz_c = Real(0.5) * (dz_s(k, j - 1, i) + dz_s(k, j, i));
                    Real fz_t = Real(0.0);
                    Real fz_b = Real(0.0);
                    if (k < nz - 1) {
                        Real kt = Real(0.25) * (km(e, k, j - 1, i) + km(e, k, j, i) +
                                                km(e, k + 1, j - 1, i) + km(e, k + 1, j, i));
                        Real dzt = Real(0.5) * (dz_w(k + 1, j - 1, i) + dz_w(k + 1, j, i));
                        fz_t = kt * (v(e, k + 1, j, i) - v(e, k, j, i)) / dzt;
                    }
                    if (k > 0) {
                        Real kb = Real(0.25) * (km(e, k - 1, j - 1, i) + km(e, k - 1, j, i) +
                                                km(e, k, j - 1, i) + km(e, k, j, i));
                        Real dzb = Real(0.5) * (dz_w(k, j - 1, i) + dz_w(k, j, i));
                        fz_b = kb * (v(e, k, j, i) - v(e, k - 1, j, i)) / dzb;
                    }
                    diff += (fz_t - fz_b) / dz_c;
                }
                rv(e, k, j, i) += diff;
            });
    }

    // 4. Diffusive flux divergence for w
    Kokkos::parallel_for(
        "turb.diff_w",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<4>>(
            {0, 1, ng, ng}, {ne, nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            Real m_c = msf(j, i);
            Real ke = Real(0.25) * (km(e, k - 1, j, i) + km(e, k, j, i) +
                                    km(e, k - 1, j, i + 1) + km(e, k, j, i + 1));
            Real kw = Real(0.25) * (km(e, k - 1, j, i - 1) + km(e, k, j, i - 1) +
                                    km(e, k - 1, j, i) + km(e, k, j, i));
            Real diff = (ke * (w(e, k, j, i + 1) - w(e, k, j, i)) * inv_dx_u(i + 1) -
                         kw * (w(e, k, j, i) - w(e, k, j, i - 1)) * inv_dx_u(i)) * inv_dx_s(i);

            if (has_y) {
                Real kn = Real(0.25) * (km(e, k - 1, j, i) + km(e, k, j, i) +
                                        km(e, k - 1, j + 1, i) + km(e, k, j + 1, i));
                Real ks = Real(0.25) * (km(e, k - 1, j - 1, i) + km(e, k, j - 1, i) +
                                        km(e, k - 1, j, i) + km(e, k, j, i));
                diff += (kn * (w(e, k, j + 1, i) - w(e, k, j, i)) * inv_dy_v(j + 1) -
                         ks * (w(e, k, j, i) - w(e, k, j - 1, i)) * inv_dy_v(j)) * inv_dy_s(j);
            }
            diff *= (m_c * m_c);

            if (do_vert) {
                Real fz_t = km(e, k, j, i) * (w(e, k + 1, j, i) - w(e, k, j, i)) / dz_s(k, j, i);
                Real fz_b = km(e, k - 1, j, i) * (w(e, k, j, i) - w(e, k - 1, j, i)) / dz_s(k - 1, j, i);
                diff += (fz_t - fz_b) / dz_w(k, j, i);
            }
            rw(e, k, j, i) += diff;
        });

    // 5. Fused diffusive flux divergence for theta_p and qv (Kh evaluated inline from Km / Pr_t!)
    //    Use mcfg.prandtl_t_horiz in 2D horizontal mode (!do_vert) and mcfg.prandtl_t in 3D LES (do_vert).
    const Real kh_scale = const_visc ? Real(1.0) : (do_vert ? inv_pr : inv_pr_h);
    Kokkos::parallel_for(
        "turb.diff_theta_qv",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<4>>(
            {0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            Real m_c    = msf(j, i);
            Real inv_m  = Real(1.0) / Kokkos::max(Real(0.25), m_c);
            Real m2_c   = m_c * m_c;
            Real dx_loc = dx_s_v(i) * inv_m;
            Real dy_loc = has_y ? (dy_s_v(j) * inv_m) : dx_loc;
            Real dh_min = Kokkos::min(dx_loc, dy_loc);
            Real dz_c   = dz_s(k, j, i);
            Real k_cap  = do_vert ? (Real(0.12) * Kokkos::min(dh_min * dh_min, dz_c * dz_c) / dt_safe)
                                  : (Real(0.12) * dh_min * dh_min / dt_safe);
            Real kh_c = eval_kh_inline(km, e, k, j, i, kh_scale, k_cap, const_visc);
            Real ke = Real(0.5) * (kh_c + eval_kh_inline(km, e, k, j, i + 1, kh_scale, k_cap, const_visc));
            Real kw = Real(0.5) * (eval_kh_inline(km, e, k, j, i - 1, kh_scale, k_cap, const_visc) + kh_c);
            Real kn = has_y ? Real(0.5) * (kh_c + eval_kh_inline(km, e, k, j + 1, i, kh_scale, k_cap, const_visc)) : Real(0.0);
            Real ks = has_y ? Real(0.5) * (eval_kh_inline(km, e, k, j - 1, i, kh_scale, k_cap, const_visc) + kh_c) : Real(0.0);

            Real kt_dz = Real(0.0);
            Real kb_dz = Real(0.0);
            Real inv_dzs = Real(1.0) / dz_c;
            if (do_vert) {
                if (k < nz - 1) kt_dz = Real(0.5) * (kh_c + eval_kh_inline(km, e, k + 1, j, i, kh_scale, k_cap, const_visc)) / dz_w(k + 1, j, i);
                if (k > 0)      kb_dz = Real(0.5) * (eval_kh_inline(km, e, k - 1, j, i, kh_scale, k_cap, const_visc) + kh_c) / dz_w(k, j, i);
            }

            // theta_p
            Real tc = thp(e, k, j, i);
            Real idx_c = inv_dx_s(i), idy_c = inv_dy_s(j);
            Real idx_e = inv_dx_u(i + 1), idx_w = inv_dx_u(i);
            Real idy_n = inv_dy_v(j + 1), idy_s = inv_dy_v(j);
            Real dth = (ke * (thp(e, k, j, i + 1) - tc) * idx_e - kw * (tc - thp(e, k, j, i - 1)) * idx_w) * idx_c;
            if (has_y) {
                dth += (kn * (thp(e, k, j + 1, i) - tc) * idy_n - ks * (tc - thp(e, k, j - 1, i)) * idy_s) * idy_c;
            }
            dth *= m2_c;
            if (do_vert) {
                Real ft = (k < nz - 1) ? kt_dz * (thp(e, k + 1, j, i) - tc) : Real(0.0);
                Real fb = (k > 0)      ? kb_dz * (tc - thp(e, k - 1, j, i)) : Real(0.0);
                dth += (ft - fb) * inv_dzs;
            }
            rth(e, k, j, i) += dth;

            // qv (fused!)
            if (has_moist) {
                Real qc_v = qv(e, k, j, i);
                Real dqv = (ke * (qv(e, k, j, i + 1) - qc_v) * idx_e - kw * (qc_v - qv(e, k, j, i - 1)) * idx_w) * idx_c;
                if (has_y) {
                    dqv += (kn * (qv(e, k, j + 1, i) - qc_v) * idy_n - ks * (qc_v - qv(e, k, j - 1, i)) * idy_s) * idy_c;
                }
                dqv *= m2_c;
                if (do_vert) {
                    Real ft = (k < nz - 1) ? kt_dz * (qv(e, k + 1, j, i) - qc_v) : Real(0.0);
                    Real fb = (k > 0)      ? kb_dz * (qc_v - qv(e, k - 1, j, i)) : Real(0.0);
                    dqv += (ft - fb) * inv_dzs;
                }
                rqv(e, k, j, i) += dqv;
            }
        });
}

}  // namespace echo::turbulence
