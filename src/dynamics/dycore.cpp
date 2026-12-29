#include "dynamics/dycore.hpp"
#include "dynamics/boundary.hpp"
#include "dynamics/weno.hpp"
#include "physics/microphysics/p3.hpp"
#include "physics/radiation/radiation.hpp"
#include "physics/surface/surface_layer.hpp"
#include "physics/turbulence/pbl_tke.hpp"
#include "physics/turbulence/smagorinsky.hpp"
#include <algorithm>
#include <cmath>
#include <type_traits>
#include <utility>

namespace echo {

using Policy2DRight = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;

Dycore::Dycore(const Grid& grid, const ReferenceState& ref, const ModelConfig& mcfg)
    : grid_(grid), ref_(ref), mcfg_(mcfg), ws_(grid.cfg), stoch_(grid.cfg, mcfg.rng_seed) {
    init_damping();
}

Dycore::~Dycore() = default;

void Dycore::init_damping() {
    const int nz = grid_.cfg.nz;
    const int ny_t = grid_.cfg.ny_tot();
    const int nx_t = grid_.cfg.nx_tot();
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;

    // 1. Upper-lid Klemp (2008) implicit Rayleigh damping gamma(k, j, i)
    const double z_top = grid_.cfg.z_top;
    const double z_d = z_top - mcfg_.rayleigh_depth;
    const double inv_tau = (mcfg_.rayleigh_tau > 0.0 && mcfg_.rayleigh_depth > 0.0)
                               ? (1.0 / mcfg_.rayleigh_tau)
                               : 0.0;
    auto v_zw = grid_.z_w;
    auto v_gam = ws_.rayleigh_gamma;

    Kokkos::parallel_for(
        "dycore.init_rayleigh",
        make_policy_3d({0, 0, 0}, {nz + 1, ny_t, nx_t}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            double z = v_zw(k, j, i);
            if (inv_tau > 0.0 && z > z_d) {
                double frac = (z - z_d) / (z_top - z_d);
                if (frac > 1.0) frac = 1.0;
                double s = Kokkos::sin(0.5 * phys::pi_num * frac);
                v_gam(k, j, i) = static_cast<Real>(inv_tau * s * s);
            } else {
                v_gam(k, j, i) = Real(0.0);
            }
        });

    // 2. Lateral Davies relaxation weights in [0, 1]
    const int w_dav = mcfg_.davies_width;
    const bool use_dx = (grid_.cfg.bc_x == BoundaryType::Davies);
    const bool use_dy = (grid_.cfg.bc_y == BoundaryType::Davies);
    auto v_dav = ws_.davies_weight;

    Kokkos::parallel_for(
        "dycore.init_davies",
        Policy2DRight({0, 0}, {ny_t, nx_t}),
        KOKKOS_LAMBDA(int j, int i) {
            Real wt = Real(0.0);
            if (w_dav > 0) {
                if (use_dx) {
                    int dist_x = Kokkos::min(i - ng, (ng + nx - 1) - i);
                    if (dist_x < w_dav) {
                        Real r = (dist_x <= 0) ? Real(1.0) : Real(w_dav - dist_x) / Real(w_dav);
                        wt = Kokkos::max(wt, r * r);
                    }
                }
                if (use_dy) {
                    int dist_y = Kokkos::min(j - ng, (ng + ny - 1) - j);
                    if (dist_y < w_dav) {
                        Real r = (dist_y <= 0) ? Real(1.0) : Real(w_dav - dist_y) / Real(w_dav);
                        wt = Kokkos::max(wt, r * r);
                    }
                }
            }
            v_dav(j, i) = wt;
        });

    // 3. Precompute static horizontal mass-flux face ratios rthj_{e,w,n,s}
    auto rho_bar = ref_.rho_bar;
    auto thv_bar = ref_.thetav_bar;
    auto jac = grid_.jac;
    auto rthj_e = ws_.rthj_e;
    auto rthj_w = ws_.rthj_w;
    auto rthj_n = ws_.rthj_n;
    auto rthj_s = ws_.rthj_s;
    const bool has_y = (ny > 1);

    Kokkos::parallel_for(
        "dycore.init_rthj_ratios",
        make_policy_3d({0, ng, ng}, {nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            Real c = rho_bar(k, j, i) * thv_bar(k, j, i) * jac(k, j, i);
            Real inv_c = Real(1.0) / c;
            Real ce = rho_bar(k, j, i + 1) * thv_bar(k, j, i + 1) * jac(k, j, i + 1);
            Real cw = rho_bar(k, j, i - 1) * thv_bar(k, j, i - 1) * jac(k, j, i - 1);
            rthj_e(k, j, i) = Real(0.5) * (c + ce) * inv_c;
            rthj_w(k, j, i) = Real(0.5) * (c + cw) * inv_c;
            if (has_y) {
                Real cn = rho_bar(k, j + 1, i) * thv_bar(k, j + 1, i) * jac(k, j + 1, i);
                Real cs = rho_bar(k, j - 1, i) * thv_bar(k, j - 1, i) * jac(k, j - 1, i);
                rthj_n(k, j, i) = Real(0.5) * (c + cn) * inv_c;
                rthj_s(k, j, i) = Real(0.5) * (c + cs) * inv_c;
            } else {
                rthj_n(k, j, i) = Real(1.0);
                rthj_s(k, j, i) = Real(1.0);
            }
        });
}

void Dycore::prefactor_hevi(double dtau) {
    if (std::abs(dtau - ws_.hevi_cached_dtau) < 1.0e-12) return;
    ws_.hevi_cached_dtau = dtau;

    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;

    const SolverReal dt_s = static_cast<SolverReal>(dtau);
    const SolverReal beta_f = static_cast<SolverReal>(0.5 * (1.0 + mcfg_.hevi_beta));
    const SolverReal cp_s = static_cast<SolverReal>(phys::cp);
    const SolverReal rd_cv_s = static_cast<SolverReal>(phys::Rd_cv);

    auto rho_bar = ref_.rho_bar;
    auto thv_bar = ref_.thetav_bar;
    auto pi_bar  = ref_.pi_bar;
    auto dz_s    = grid_.dz_s;
    auto dz_w    = grid_.dz_w;
    auto gam_ray = ws_.rayleigh_gamma;

    auto M_v   = ws_.hevi_M;
    auto A_v   = ws_.hevi_A;
    auto B_v   = ws_.hevi_B;
    auto a_v   = ws_.hevi_a;
    auto cp_v  = ws_.hevi_cp;
    auto id_v  = ws_.hevi_inv_den;
    auto ctop_v = ws_.hevi_c_top;

    // Pre-factor static Thomas LU decomposition ONCE across the 2D horizontal grid (shared by all ens!)
    Kokkos::parallel_for(
        "dycore.prefactor_hevi",
        Policy2DRight({ng, ng}, {ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int j, int i) {
            M_v(0, j, i) = static_cast<SolverReal>(rho_bar(0, j, i)) *
                           static_cast<SolverReal>(thv_bar(0, j, i));
            for (int k = 1; k < nz; ++k) {
                SolverReal m0 = static_cast<SolverReal>(rho_bar(k - 1, j, i)) *
                                static_cast<SolverReal>(thv_bar(k - 1, j, i));
                SolverReal m1 = static_cast<SolverReal>(rho_bar(k, j, i)) *
                                static_cast<SolverReal>(thv_bar(k, j, i));
                M_v(k, j, i) = SolverReal(0.5) * (m0 + m1);
            }
            M_v(nz, j, i) = static_cast<SolverReal>(rho_bar(nz - 1, j, i)) *
                            static_cast<SolverReal>(thv_bar(nz - 1, j, i));

            for (int k = 0; k < nz; ++k) {
                SolverReal rth_c = static_cast<SolverReal>(rho_bar(k, j, i)) *
                                   static_cast<SolverReal>(thv_bar(k, j, i));
                B_v(k, j, i) = rd_cv_s * static_cast<SolverReal>(pi_bar(k, j, i)) /
                               (rth_c * static_cast<SolverReal>(dz_s(k, j, i)));
            }

            SolverReal cp_prev = SolverReal(0.0);
            for (int k = 1; k < nz; ++k) {
                SolverReal thv_w = SolverReal(0.5) *
                                   (static_cast<SolverReal>(thv_bar(k - 1, j, i)) +
                                    static_cast<SolverReal>(thv_bar(k, j, i)));
                SolverReal A_k = cp_s * thv_w / static_cast<SolverReal>(dz_w(k, j, i));
                SolverReal gam_k = static_cast<SolverReal>(gam_ray(k, j, i));
                SolverReal coef = dt_s * dt_s * beta_f * beta_f * A_k;

                SolverReal a_k = -coef * B_v(k - 1, j, i) * M_v(k - 1, j, i);
                SolverReal b_k = (SolverReal(1.0) + dt_s * gam_k) +
                                 coef * (B_v(k, j, i) + B_v(k - 1, j, i)) * M_v(k, j, i);
                SolverReal c_k = -coef * B_v(k, j, i) * M_v(k + 1, j, i);

                A_v(k, j, i) = A_k;
                a_v(k, j, i) = a_k;
                ctop_v(k, j, i) = c_k;

                SolverReal a_eff = (k == 1) ? SolverReal(0.0) : a_k;
                SolverReal c_eff = (k == nz - 1) ? SolverReal(0.0) : c_k;
                SolverReal inv_den = SolverReal(1.0) / (b_k - a_eff * cp_prev);
                SolverReal cp_k = c_eff * inv_den;

                id_v(k, j, i) = inv_den;
                cp_v(k, j, i) = cp_k;
                cp_prev = cp_k;
            }
        });
}

void Dycore::save_time_level_n(const State& state) {
    ExecSpace exec;
    Kokkos::deep_copy(exec, ws_.u_n, state.u);
    Kokkos::deep_copy(exec, ws_.v_n, state.v);
    Kokkos::deep_copy(exec, ws_.w_n, state.w);
    Kokkos::deep_copy(exec, ws_.theta_n, state.theta_p);
    Kokkos::deep_copy(exec, ws_.pi_n, state.pi_p);
    if (mcfg_.enable_microphysics) {
        Kokkos::deep_copy(exec, ws_.qv_n, state.qv);
    }
}

void Dycore::compute_contravariant_omega(const State& state) {
    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;

    auto u = state.u;
    auto v = state.v;
    auto w = state.w;
    auto omega = ws_.omega;
    auto gxw = grid_.gx_w;
    auto gyw = grid_.gy_w;
    auto jac = grid_.jac;
    auto msf = grid_.msf;

    Kokkos::parallel_for(
        "dycore.omega",
        make_policy_4d({0, 0, ng, ng}, {ne, nz + 1, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            if (k == 0 || k == nz) {
                omega(e, k, j, i) = Real(0.0);
            } else {
                Real u_w = Real(0.25) * (u(e, k - 1, j, i) + u(e, k - 1, j, i + 1) +
                                         u(e, k, j, i) + u(e, k, j, i + 1));
                Real v_w = Real(0.25) * (v(e, k - 1, j, i) + v(e, k - 1, j + 1, i) +
                                         v(e, k, j, i) + v(e, k, j + 1, i));
                Real jac_w = Real(0.5) * (jac(k - 1, j, i) + jac(k, j, i));
                Real mf = msf(j, i);
                omega(e, k, j, i) = (w(e, k, j, i) - mf * (u_w * gxw(k, j, i) + v_w * gyw(k, j, i))) / jac_w;
            }
        });
}

// Device-safe free helpers for vertical scalar/momentum advection & slow-tendency Y/Z/buoyancy
// (zero inner [&] closures inside KOKKOS_LAMBDA -> strict nvcc --expt-extended-lambda safe!)
template <typename Scalar>
ECHO_INLINE Real vertical_scalar_face_val(const View4D<Scalar>& q, int e, int kf, int j, int i,
                                          int nz, Real vel, bool positive_definite) {
    if (kf <= 0 || kf >= nz) return Real(0.0);
    const int km2 = Kokkos::max(0, kf - 3);
    const int km1 = Kokkos::max(0, kf - 2);
    const int k0  = kf - 1;
    const int kp1 = kf;
    const int kp2 = Kokkos::min(nz - 1, kf + 1);
    const int kp3 = Kokkos::min(nz - 1, kf + 2);
    if (kf >= 3 && kf <= nz - 3) {
        return positive_definite
                   ? weno::weno5z_positive_face(vel,
                                                static_cast<Real>(q(e, km2, j, i)),
                                                static_cast<Real>(q(e, km1, j, i)),
                                                static_cast<Real>(q(e, k0,  j, i)),
                                                static_cast<Real>(q(e, kp1, j, i)),
                                                static_cast<Real>(q(e, kp2, j, i)),
                                                static_cast<Real>(q(e, kp3, j, i)))
                   : weno::weno5z_face(vel,
                                       static_cast<Real>(q(e, km2, j, i)),
                                       static_cast<Real>(q(e, km1, j, i)),
                                       static_cast<Real>(q(e, k0,  j, i)),
                                       static_cast<Real>(q(e, kp1, j, i)),
                                       static_cast<Real>(q(e, kp2, j, i)),
                                       static_cast<Real>(q(e, kp3, j, i)));
    }
    return weno::muscl_face(vel,
                            static_cast<Real>(q(e, km1, j, i)),
                            static_cast<Real>(q(e, k0,  j, i)),
                            static_cast<Real>(q(e, kp1, j, i)),
                            static_cast<Real>(q(e, kp2, j, i)));
}

template <typename Scalar>
ECHO_INLINE Real vertical_scalar_adv_tend(const View4D<Scalar>& q,
                                          const View4D<Real>& omega,
                                          const View1D<Real>& dzeta_s,
                                          int e, int k, int j, int i, int nz,
                                          bool positive_definite) {
    const Real om_b = omega(e, k, j, i);
    const Real om_t = omega(e, k + 1, j, i);
    const Real qb = vertical_scalar_face_val(q, e, k,     j, i, nz, om_b, positive_definite);
    const Real qt = vertical_scalar_face_val(q, e, k + 1, j, i, nz, om_t, positive_definite);
    const Real qc_val = static_cast<Real>(q(e, k, j, i));
    return -((om_t * qt - om_b * qb) - qc_val * (om_t - om_b)) / dzeta_s(k);
}

ECHO_INLINE Real dycore_vel_zface(const View4D<Real>& vel_field, int e, int kf, int j, int i,
                                  int nz, Real vel) {
    if (kf <= 0 || kf >= nz) return Real(0.0);
    if (kf >= 3 && kf <= nz - 3) {
        return weno::weno5z_face(vel, vel_field(e, kf - 3, j, i), vel_field(e, kf - 2, j, i),
                                 vel_field(e, kf - 1, j, i), vel_field(e, kf, j, i),
                                 vel_field(e, kf + 1, j, i), vel_field(e, kf + 2, j, i));
    }
    return weno::muscl_face(vel, vel_field(e, Kokkos::max(0, kf - 2), j, i), vel_field(e, kf - 1, j, i),
                            vel_field(e, kf, j, i), vel_field(e, Kokkos::min(nz - 1, kf + 1), j, i));
}

ECHO_INLINE void dycore_slow_u_yz_cor(const View4D<Real>& u, const View4D<Real>& v,
                                      const View4D<Real>& omega, const View4D<StorageReal>& ru,
                                      const View2D<Real>& msf, const View2D<Real>& cor,
                                      const View1D<Real>& inv_dy_s, const View1D<Real>& dzeta_s,
                                      int e, int k, int j, int i, int nz, bool has_y,
                                      Real uc, Real adv_x) {
    Real mf = Real(0.5) * (msf(j, i - 1) + msf(j, i));
    Real adv_y = Real(0.0);
    if (has_y) {
        Real vn_vel = Real(0.5) * (v(e, k, j + 1, i - 1) + v(e, k, j + 1, i));
        Real vs_vel = Real(0.5) * (v(e, k, j, i - 1) + v(e, k, j, i));
        Real un = weno::weno5z_face(vn_vel, u(e, k, j - 2, i), u(e, k, j - 1, i), uc,
                                    u(e, k, j + 1, i), u(e, k, j + 2, i), u(e, k, j + 3, i));
        Real us = weno::weno5z_face(vs_vel, u(e, k, j - 3, i), u(e, k, j - 2, i),
                                    u(e, k, j - 1, i), uc, u(e, k, j + 1, i), u(e, k, j + 2, i));
        adv_y = -mf * ((vn_vel * un - vs_vel * us) - uc * (vn_vel - vs_vel)) * inv_dy_s(j);
    }
    Real om_t = Real(0.5) * (omega(e, k + 1, j, i - 1) + omega(e, k + 1, j, i));
    Real om_b = Real(0.5) * (omega(e, k, j, i - 1) + omega(e, k, j, i));
    Real ut = dycore_vel_zface(u, e, k + 1, j, i, nz, om_t);
    Real ub = dycore_vel_zface(u, e, k,     j, i, nz, om_b);
    Real adv_z = -((om_t * ut - om_b * ub) - uc * (om_t - om_b)) / dzeta_s(k);
    Real f_cor = Real(0.5) * (cor(j, i - 1) + cor(j, i));
    Real v_at_u = Real(0.25) * (v(e, k, j, i - 1) + v(e, k, j, i) +
                                v(e, k, j + 1, i - 1) + v(e, k, j + 1, i));
    ru(e, k, j, i) = StorageReal(adv_x + adv_y + adv_z + f_cor * v_at_u);
}

ECHO_INLINE void dycore_slow_v_yz_cor(const View4D<Real>& u, const View4D<Real>& v,
                                      const View4D<Real>& omega, const View4D<StorageReal>& rv,
                                      const View2D<Real>& msf, const View2D<Real>& cor,
                                      const View1D<Real>& inv_dy_v, const View1D<Real>& dzeta_s,
                                      int e, int k, int j, int i, int nz,
                                      Real vc, Real adv_x) {
    Real mf = Real(0.5) * (msf(j - 1, i) + msf(j, i));
    Real vn_vel = Real(0.5) * (vc + v(e, k, j + 1, i));
    Real vs_vel = Real(0.5) * (v(e, k, j - 1, i) + vc);
    Real vn = weno::weno5z_face(vn_vel, v(e, k, j - 2, i), v(e, k, j - 1, i), vc,
                                v(e, k, j + 1, i), v(e, k, j + 2, i), v(e, k, j + 3, i));
    Real vs = weno::weno5z_face(vs_vel, v(e, k, j - 3, i), v(e, k, j - 2, i),
                                v(e, k, j - 1, i), vc, v(e, k, j + 1, i), v(e, k, j + 2, i));
    Real adv_y = -mf * ((vn_vel * vn - vs_vel * vs) - vc * (vn_vel - vs_vel)) * inv_dy_v(j);

    Real om_t = Real(0.5) * (omega(e, k + 1, j - 1, i) + omega(e, k + 1, j, i));
    Real om_b = Real(0.5) * (omega(e, k, j - 1, i) + omega(e, k, j, i));
    Real vt = dycore_vel_zface(v, e, k + 1, j, i, nz, om_t);
    Real vb = dycore_vel_zface(v, e, k,     j, i, nz, om_b);
    Real adv_z = -((om_t * vt - om_b * vb) - vc * (om_t - om_b)) / dzeta_s(k);
    Real f_cor = Real(0.5) * (cor(j - 1, i) + cor(j, i));
    Real u_at_v = Real(0.25) * (u(e, k, j - 1, i) + u(e, k, j, i) +
                                u(e, k, j - 1, i + 1) + u(e, k, j, i + 1));
    rv(e, k, j, i) = StorageReal(adv_x + adv_y + adv_z - f_cor * u_at_v);
}

ECHO_INLINE Real dycore_eval_buoy(const ReferenceState::RefView& th_bar,
                                  const ReferenceState::RefView& thv_bar,
                                  const View4D<Real>& thp, const View4D<Real>& qv,
                                  const View4D<StorageReal>& qc, const View4D<StorageReal>& qr,
                                  const View4D<StorageReal>& qi, const View4D<StorageReal>& qi2,
                                  int e, int kk, int j, int i,
                                  bool has_moist, bool has_ice, bool has_2cat) {
    Real th_tot = th_bar(kk, j, i) + thp(e, kk, j, i);
    Real qv_k = has_moist ? qv(e, kk, j, i) : Real(0.0);
    Real thv = th_tot * (Real(1.0) + static_cast<Real>(phys::rv_rd_m1) * qv_k);
    Real thv0 = thv_bar(kk, j, i);
    Real q_load = Real(0.0);
    if (has_moist) {
        q_load = static_cast<Real>(qc(e, kk, j, i)) + static_cast<Real>(qr(e, kk, j, i));
        if (has_ice) q_load += static_cast<Real>(qi(e, kk, j, i));
        if (has_2cat) q_load += static_cast<Real>(qi2(e, kk, j, i));
    }
    return static_cast<Real>(phys::g) * ((thv - thv0) / thv0 - q_load);
}

ECHO_INLINE void dycore_slow_w_yz_buoy(const View4D<Real>& v, const View4D<Real>& w,
                                       const View4D<Real>& omega, const View4D<StorageReal>& rw,
                                       const ReferenceState::RefView& th_bar,
                                       const ReferenceState::RefView& thv_bar,
                                       const View4D<Real>& thp, const View4D<Real>& qv,
                                       const View4D<StorageReal>& qc, const View4D<StorageReal>& qr,
                                       const View4D<StorageReal>& qi, const View4D<StorageReal>& qi2,
                                       const View2D<Real>& msf, const View1D<Real>& inv_dy_s,
                                       const View1D<Real>& dzeta_w,
                                       int e, int k, int j, int i, int nz,
                                       bool has_y, bool has_moist, bool has_ice, bool has_2cat,
                                       Real wc, Real adv_x) {
    Real mf = msf(j, i);
    Real adv_y = Real(0.0);
    if (has_y) {
        Real vn_vel = Real(0.5) * (v(e, k - 1, j + 1, i) + v(e, k, j + 1, i));
        Real vs_vel = Real(0.5) * (v(e, k - 1, j, i) + v(e, k, j, i));
        Real wn = weno::weno5z_face(vn_vel, w(e, k, j - 2, i), w(e, k, j - 1, i), wc,
                                    w(e, k, j + 1, i), w(e, k, j + 2, i), w(e, k, j + 3, i));
        Real ws_f = weno::weno5z_face(vs_vel, w(e, k, j - 3, i), w(e, k, j - 2, i),
                                      w(e, k, j - 1, i), wc, w(e, k, j + 1, i), w(e, k, j + 2, i));
        adv_y = -mf * ((vn_vel * wn - vs_vel * ws_f) - wc * (vn_vel - vs_vel)) * inv_dy_s(j);
    }
    Real om_t = Real(0.5) * (omega(e, k, j, i) + omega(e, k + 1, j, i));
    Real om_b = Real(0.5) * (omega(e, k - 1, j, i) + omega(e, k, j, i));
    Real wt = weno::muscl_face(om_t, w(e, Kokkos::max(0, k - 1), j, i), wc,
                               w(e, k + 1, j, i), w(e, Kokkos::min(nz, k + 2), j, i));
    Real wb = weno::muscl_face(om_b, w(e, Kokkos::max(0, k - 2), j, i),
                               w(e, k - 1, j, i), wc, w(e, k + 1, j, i));
    Real adv_z = -((om_t * wt - om_b * wb) - wc * (om_t - om_b)) / dzeta_w(k);

    Real buoy = Real(0.5) * (dycore_eval_buoy(th_bar, thv_bar, thp, qv, qc, qr, qi, qi2,
                                              e, k - 1, j, i, has_moist, has_ice, has_2cat) +
                             dycore_eval_buoy(th_bar, thv_bar, thp, qv, qc, qr, qi, qi2,
                                              e, k,     j, i, has_moist, has_ice, has_2cat));
    rw(e, k, j, i) = StorageReal(adv_x + adv_y + adv_z + buoy);
}

ECHO_INLINE void dycore_slow_scalars_yz(const View4D<Real>& v, const View4D<Real>& omega,
                                        const View4D<Real>& thp, const View4D<Real>& pip,
                                        const View4D<Real>& qv,
                                        const View4D<StorageReal>& rth,
                                        const View4D<StorageReal>& rpi,
                                        const View4D<StorageReal>& rqv,
                                        const View2D<Real>& msf, const View1D<Real>& inv_dy_s,
                                        const View1D<Real>& dzeta_s,
                                        int e, int k, int j, int i, int nz,
                                        bool has_y, bool has_moist,
                                        Real tc, Real pc, Real qc_v,
                                        Real tx_a, Real px_a, Real qx_a) {
    Real mf = msf(j, i);
    Real vn = has_y ? v(e, k, j + 1, i) : Real(0.0);
    Real vs = has_y ? v(e, k, j, i)     : Real(0.0);
    Real dv_y = vn - vs;

    Real ty = Real(0.0), py = Real(0.0), qy = Real(0.0);
    if (has_y) {
        Real tn = weno::weno5z_face(vn, thp(e, k, j - 2, i), thp(e, k, j - 1, i), tc,
                                    thp(e, k, j + 1, i), thp(e, k, j + 2, i), thp(e, k, j + 3, i));
        Real ts = weno::weno5z_face(vs, thp(e, k, j - 3, i), thp(e, k, j - 2, i),
                                    thp(e, k, j - 1, i), tc, thp(e, k, j + 1, i), thp(e, k, j + 2, i));
        ty = -mf * ((vn * tn - vs * ts) - tc * dv_y) * inv_dy_s(j);

        Real pn = weno::upwind3_face(vn, pip(e, k, j - 1, i), pc, pip(e, k, j + 1, i), pip(e, k, j + 2, i));
        Real ps = weno::upwind3_face(vs, pip(e, k, j - 2, i), pip(e, k, j - 1, i), pc, pip(e, k, j + 1, i));
        py = -mf * ((vn * pn - vs * ps) - pc * dv_y) * inv_dy_s(j);

        if (has_moist) {
            Real qn = weno::weno5z_positive_face(vn, qv(e, k, j - 2, i), qv(e, k, j - 1, i),
                                                 qc_v, qv(e, k, j + 1, i), qv(e, k, j + 2, i),
                                                 qv(e, k, j + 3, i));
            Real qs = weno::weno5z_positive_face(vs, qv(e, k, j - 3, i), qv(e, k, j - 2, i),
                                                 qv(e, k, j - 1, i), qc_v, qv(e, k, j + 1, i),
                                                 qv(e, k, j + 2, i));
            qy = -mf * ((vn * qn - vs * qs) - qc_v * dv_y) * inv_dy_s(j);
        }
    }

    Real tz = vertical_scalar_adv_tend(thp, omega, dzeta_s, e, k, j, i, nz, false);
    rth(e, k, j, i) = StorageReal(tx_a + ty + tz);

    Real om_b = omega(e, k, j, i);
    Real om_t = omega(e, k + 1, j, i);
    Real pb = (k > 0)      ? Real(0.5) * (pip(e, k - 1, j, i) + pc) : Real(0.0);
    Real pt = (k < nz - 1) ? Real(0.5) * (pc + pip(e, k + 1, j, i)) : Real(0.0);
    Real pz = -((om_t * pt - om_b * pb) - pc * (om_t - om_b)) / dzeta_s(k);
    rpi(e, k, j, i) = StorageReal(px_a + py + pz);

    if (has_moist) {
        Real qz = vertical_scalar_adv_tend(qv, omega, dzeta_s, e, k, j, i, nz, true);
        rqv(e, k, j, i) = StorageReal(qx_a + qy + qz);
    }
}

void Dycore::compute_slow_tendencies(State& state, int stage_idx) {
    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;
    auto inv_dx_s = grid_.inv_dx_s;
    auto inv_dx_u = grid_.inv_dx_u;
    auto inv_dy_s = grid_.inv_dy_s;
    auto inv_dy_v = grid_.inv_dy_v;

    bc::fill_dynamics_halos(state, grid_.cfg);
    if (mcfg_.enable_microphysics) {
        bc::fill_scalar_halos(state.qv, grid_.cfg);
    }
    compute_contravariant_omega(state);

    auto u = state.u;
    auto v = state.v;
    auto w = state.w;
    auto thp = state.theta_p;
    auto pip = state.pi_p;
    auto qv = state.qv;
    auto qc = state.qc;
    auto qr = state.qr;
    auto qi = state.qi;
    auto qi2 = state.qi2;

    auto ru = ws_.ru;
    auto rv = ws_.rv;
    auto rw = ws_.rw;
    auto rth = ws_.rtheta;
    auto rpi = ws_.rpi;
    auto rqv = ws_.rqv;
    auto omega = ws_.omega;

    auto th_bar = ref_.theta_bar;
    auto thv_bar = ref_.thetav_bar;
    auto dzeta_s = grid_.dzeta_s;
    auto dzeta_w = grid_.dzeta_w;
    auto msf = grid_.msf;
    auto cor = grid_.coriolis;
    const bool has_moist = mcfg_.enable_microphysics;
    const bool has_ice = mcfg_.enable_microphysics && mcfg_.enable_p3_ice;
    const bool has_2cat = has_ice && mcfg_.enable_p3_2cat_ice && state.has_p3_2cat();
    const bool has_y = (ny > 1);

    using WenoTeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
    using WenoMember     = WenoTeamPolicy::member_type;
    using WenoScratch1D  = Kokkos::View<Real*, ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    constexpr int TILE_X = 64;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    constexpr int WENO_TEAM_SIZE = TILE_X;
    constexpr bool USE_SHMEM_WENO = true;
#else
    constexpr int WENO_TEAM_SIZE = 1;
    constexpr bool USE_SHMEM_WENO = false;
#endif

    // 1. Slow tendency for u (sliding-window / shared-mem WENO5-Z: 2x fewer x-WENO5 FLOPs + Coriolis)
    {
        const int64_t n_iu = nx + 1;
        const int64_t ntx_u = (n_iu + TILE_X - 1) / TILE_X;
        const int64_t n_teams_u = static_cast<int64_t>(ne) * nz * ny * ntx_u;
        Kokkos::TeamPolicy<ExecSpace, Kokkos::IndexType<int64_t>> pol_u(n_teams_u, WENO_TEAM_SIZE);
        if constexpr (USE_SHMEM_WENO) {
            size_t shm = WenoScratch1D::shmem_size(TILE_X + 6) + WenoScratch1D::shmem_size(TILE_X + 1) + 512u;
            pol_u.set_scratch_size(0, Kokkos::PerTeam(shm));
        }

        Kokkos::parallel_for(
            "dycore.slow_u", pol_u,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace, Kokkos::IndexType<int64_t>>::member_type& team) {
                const int64_t tr = team.league_rank();
                const int tx = static_cast<int>(tr % ntx_u);
                const int64_t r1 = tr / ntx_u;
                const int j  = ng + static_cast<int>(r1 % ny);
                const int64_t r2 = r1 / ny;
                const int k  = static_cast<int>(r2 % nz);
                const int e  = static_cast<int>(r2 / nz);

                const int i_beg = ng + tx * TILE_X;
                const int len   = Kokkos::min(int(TILE_X), ng + static_cast<int>(n_iu) - i_beg);

                if (USE_SHMEM_WENO) {
                    WenoScratch1D su(team.team_scratch(0), TILE_X + 6);
                    WenoScratch1D sf(team.team_scratch(0), TILE_X + 1);
                    for (int t = team.team_rank(); t < len + 6; t += team.team_size()) {
                        su(t) = u(e, k, j, i_beg - 3 + t);
                    }
                    team.team_barrier();
                    for (int t = team.team_rank(); t <= len; t += team.team_size()) {
                        Real vel = Real(0.5) * (su(t + 2) + su(t + 3));
                        sf(t) = vel * weno::weno5z_face(vel, su(t), su(t + 1), su(t + 2),
                                                        su(t + 3), su(t + 4), su(t + 5));
                    }
                    team.team_barrier();
                    int ti = team.team_rank();
                    if (ti < len) {
                        int i = i_beg + ti;
                        Real uc = su(ti + 3);
                        Real mf = Real(0.5) * (msf(j, i - 1) + msf(j, i));
                        Real ur_vel = Real(0.5) * (uc + su(ti + 4));
                        Real ul_vel = Real(0.5) * (su(ti + 2) + uc);
                        Real adv_x = -mf * ((sf(ti + 1) - sf(ti)) - uc * (ur_vel - ul_vel)) * inv_dx_u(i);
                        dycore_slow_u_yz_cor(u, v, omega, ru, msf, cor, inv_dy_s, dzeta_s,
                                             e, k, j, i, nz, has_y, uc, adv_x);
                    }
                } else {
                    // Register sliding-window carry along contiguous i: computes each unique x-face ONCE!
                    Real ul_vel = Real(0.5) * (u(e, k, j, i_beg - 1) + u(e, k, j, i_beg));
                    Real fl_prev = ul_vel * weno::weno5z_face(
                        ul_vel, u(e, k, j, i_beg - 3), u(e, k, j, i_beg - 2), u(e, k, j, i_beg - 1),
                        u(e, k, j, i_beg), u(e, k, j, i_beg + 1), u(e, k, j, i_beg + 2));
                    for (int ti = 0; ti < len; ++ti) {
                        int i = i_beg + ti;
                        Real uc = u(e, k, j, i);
                        Real mf = Real(0.5) * (msf(j, i - 1) + msf(j, i));
                        Real ur_vel = Real(0.5) * (uc + u(e, k, j, i + 1));
                        Real fr = ur_vel * weno::weno5z_face(
                            ur_vel, u(e, k, j, i - 2), u(e, k, j, i - 1), uc,
                            u(e, k, j, i + 1), u(e, k, j, i + 2), u(e, k, j, i + 3));
                        Real adv_x = -mf * ((fr - fl_prev) - uc * (ur_vel - ul_vel)) * inv_dx_u(i);
                        dycore_slow_u_yz_cor(u, v, omega, ru, msf, cor, inv_dy_s, dzeta_s,
                                             e, k, j, i, nz, has_y, uc, adv_x);
                        ul_vel = ur_vel;
                        fl_prev = fr;
                    }
                }
            });
    }

    // 2. Slow tendency for v (sliding-window / shared-mem WENO5-Z along x; only when 3D)
    if (has_y) {
        const int ntx_v = (nx + TILE_X - 1) / TILE_X;
        const int n_jv = ny + 1;
        const int n_teams_v = ne * nz * n_jv * ntx_v;
        WenoTeamPolicy pol_v(n_teams_v, WENO_TEAM_SIZE);
        if constexpr (USE_SHMEM_WENO) {
            size_t shm = WenoScratch1D::shmem_size(TILE_X + 6) + WenoScratch1D::shmem_size(TILE_X + 1) + 512u;
            pol_v.set_scratch_size(0, Kokkos::PerTeam(shm));
        }

        Kokkos::parallel_for(
            "dycore.slow_v", pol_v,
            KOKKOS_LAMBDA(const WenoMember& team) {
                const int tr = team.league_rank();
                const int tx = tr % ntx_v;
                const int r1 = tr / ntx_v;
                const int j  = ng + (r1 % n_jv);
                const int r2 = r1 / n_jv;
                const int k  = r2 % nz;
                const int e  = r2 / nz;

                const int i_beg = ng + tx * TILE_X;
                const int len   = Kokkos::min(int(TILE_X), ng + nx - i_beg);

                if (USE_SHMEM_WENO) {
                    WenoScratch1D sv(team.team_scratch(0), TILE_X + 6);
                    WenoScratch1D sf(team.team_scratch(0), TILE_X + 1);
                    for (int t = team.team_rank(); t < len + 6; t += team.team_size()) {
                        sv(t) = v(e, k, j, i_beg - 3 + t);
                    }
                    team.team_barrier();
                    for (int t = team.team_rank(); t <= len; t += team.team_size()) {
                        Real vel = Real(0.5) * (u(e, k, j - 1, i_beg + t) + u(e, k, j, i_beg + t));
                        sf(t) = vel * weno::weno5z_face(vel, sv(t), sv(t + 1), sv(t + 2),
                                                        sv(t + 3), sv(t + 4), sv(t + 5));
                    }
                    team.team_barrier();
                    int ti = team.team_rank();
                    if (ti < len) {
                        int i = i_beg + ti;
                        Real vc = sv(ti + 3);
                        Real mf = Real(0.5) * (msf(j - 1, i) + msf(j, i));
                        Real ue_vel = Real(0.5) * (u(e, k, j - 1, i + 1) + u(e, k, j, i + 1));
                        Real uw_vel = Real(0.5) * (u(e, k, j - 1, i) + u(e, k, j, i));
                        Real adv_x = -mf * ((sf(ti + 1) - sf(ti)) - vc * (ue_vel - uw_vel)) * inv_dx_s(i);
                        dycore_slow_v_yz_cor(u, v, omega, rv, msf, cor, inv_dy_v, dzeta_s,
                                             e, k, j, i, nz, vc, adv_x);
                    }
                } else {
                    Real uw_vel = Real(0.5) * (u(e, k, j - 1, i_beg) + u(e, k, j, i_beg));
                    Real fw_prev = uw_vel * weno::weno5z_face(
                        uw_vel, v(e, k, j, i_beg - 3), v(e, k, j, i_beg - 2), v(e, k, j, i_beg - 1),
                        v(e, k, j, i_beg), v(e, k, j, i_beg + 1), v(e, k, j, i_beg + 2));
                    for (int ti = 0; ti < len; ++ti) {
                        int i = i_beg + ti;
                        Real vc = v(e, k, j, i);
                        Real mf = Real(0.5) * (msf(j - 1, i) + msf(j, i));
                        Real ue_vel = Real(0.5) * (u(e, k, j - 1, i + 1) + u(e, k, j, i + 1));
                        Real fe = ue_vel * weno::weno5z_face(
                            ue_vel, v(e, k, j, i - 2), v(e, k, j, i - 1), vc,
                            v(e, k, j, i + 1), v(e, k, j, i + 2), v(e, k, j, i + 3));
                        Real adv_x = -mf * ((fe - fw_prev) - vc * (ue_vel - uw_vel)) * inv_dx_s(i);
                        dycore_slow_v_yz_cor(u, v, omega, rv, msf, cor, inv_dy_v, dzeta_s,
                                             e, k, j, i, nz, vc, adv_x);
                        uw_vel = ue_vel;
                        fw_prev = fe;
                    }
                }
            });
    }

    // 3. Slow tendency for w (sliding-window / shared-mem WENO5-Z along x + moist buoyancy)
    {
        const int ntx_w = (nx + TILE_X - 1) / TILE_X;
        const int n_kw  = Kokkos::max(0, nz - 1);
        const int n_teams_w = ne * n_kw * ny * ntx_w;
        WenoTeamPolicy pol_w(n_teams_w, WENO_TEAM_SIZE);
        if constexpr (USE_SHMEM_WENO) {
            size_t shm = WenoScratch1D::shmem_size(TILE_X + 6) + WenoScratch1D::shmem_size(TILE_X + 1) + 512u;
            pol_w.set_scratch_size(0, Kokkos::PerTeam(shm));
        }

        Kokkos::parallel_for(
            "dycore.slow_w", pol_w,
            KOKKOS_LAMBDA(const WenoMember& team) {
                const int tr = team.league_rank();
                const int tx = tr % ntx_w;
                const int r1 = tr / ntx_w;
                const int j  = ng + (r1 % ny);
                const int r2 = r1 / ny;
                const int k  = 1 + (r2 % n_kw);
                const int e  = r2 / n_kw;

                const int i_beg = ng + tx * TILE_X;
                const int len   = Kokkos::min(int(TILE_X), ng + nx - i_beg);

                if (USE_SHMEM_WENO) {
                    WenoScratch1D sw(team.team_scratch(0), TILE_X + 6);
                    WenoScratch1D sf(team.team_scratch(0), TILE_X + 1);
                    for (int t = team.team_rank(); t < len + 6; t += team.team_size()) {
                        sw(t) = w(e, k, j, i_beg - 3 + t);
                    }
                    team.team_barrier();
                    for (int t = team.team_rank(); t <= len; t += team.team_size()) {
                        Real vel = Real(0.5) * (u(e, k - 1, j, i_beg + t) + u(e, k, j, i_beg + t));
                        sf(t) = vel * weno::weno5z_face(vel, sw(t), sw(t + 1), sw(t + 2),
                                                        sw(t + 3), sw(t + 4), sw(t + 5));
                    }
                    team.team_barrier();
                    int ti = team.team_rank();
                    if (ti < len) {
                        int i = i_beg + ti;
                        Real wc = sw(ti + 3);
                        Real mf = msf(j, i);
                        Real ue_vel = Real(0.5) * (u(e, k - 1, j, i + 1) + u(e, k, j, i + 1));
                        Real uw_vel = Real(0.5) * (u(e, k - 1, j, i) + u(e, k, j, i));
                        Real adv_x = -mf * ((sf(ti + 1) - sf(ti)) - wc * (ue_vel - uw_vel)) * inv_dx_s(i);
                        dycore_slow_w_yz_buoy(v, w, omega, rw, th_bar, thv_bar, thp, qv, qc, qr, qi, qi2,
                                              msf, inv_dy_s, dzeta_w, e, k, j, i, nz,
                                              has_y, has_moist, has_ice, has_2cat, wc, adv_x);
                    }
                } else {
                    Real uw_vel = Real(0.5) * (u(e, k - 1, j, i_beg) + u(e, k, j, i_beg));
                    Real fw_prev = uw_vel * weno::weno5z_face(
                        uw_vel, w(e, k, j, i_beg - 3), w(e, k, j, i_beg - 2), w(e, k, j, i_beg - 1),
                        w(e, k, j, i_beg), w(e, k, j, i_beg + 1), w(e, k, j, i_beg + 2));
                    for (int ti = 0; ti < len; ++ti) {
                        int i = i_beg + ti;
                        Real wc = w(e, k, j, i);
                        Real mf = msf(j, i);
                        Real ue_vel = Real(0.5) * (u(e, k - 1, j, i + 1) + u(e, k, j, i + 1));
                        Real fe = ue_vel * weno::weno5z_face(
                            ue_vel, w(e, k, j, i - 2), w(e, k, j, i - 1), wc,
                            w(e, k, j, i + 1), w(e, k, j, i + 2), w(e, k, j, i + 3));
                        Real adv_x = -mf * ((fe - fw_prev) - wc * (ue_vel - uw_vel)) * inv_dx_s(i);
                        dycore_slow_w_yz_buoy(v, w, omega, rw, th_bar, thv_bar, thp, qv, qc, qr, qi, qi2,
                                              msf, inv_dy_s, dzeta_w, e, k, j, i, nz,
                                              has_y, has_moist, has_ice, has_2cat, wc, adv_x);
                        uw_vel = ue_vel;
                        fw_prev = fe;
                    }
                }
            });
    }

    // 4. Fused slow tendencies for theta_p (WENO5-Z), pi_p (upwind3), and qv (pos WENO5-Z)
    //    Uses sliding-window / shared-mem x-face reuse: 2x fewer x-WENO5 FLOPs + single u/v/omega load!
    {
        const int64_t ntx_s = (static_cast<int64_t>(nx) + TILE_X - 1) / TILE_X;
        const int64_t n_teams_s = static_cast<int64_t>(ne) * nz * ny * ntx_s;
        Kokkos::TeamPolicy<ExecSpace, Kokkos::IndexType<int64_t>> pol_s(n_teams_s, WENO_TEAM_SIZE);
        if constexpr (USE_SHMEM_WENO) {
            size_t shm = 3 * WenoScratch1D::shmem_size(TILE_X + 6) +
                         3 * WenoScratch1D::shmem_size(TILE_X + 1) + 512u;
            pol_s.set_scratch_size(0, Kokkos::PerTeam(shm));
        }

        Kokkos::parallel_for(
            "dycore.slow_theta_pi_qv", pol_s,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace, Kokkos::IndexType<int64_t>>::member_type& team) {
                const int64_t tr = team.league_rank();
                const int tx = static_cast<int>(tr % ntx_s);
                const int64_t r1 = tr / ntx_s;
                const int j  = ng + static_cast<int>(r1 % ny);
                const int64_t r2 = r1 / ny;
                const int k  = static_cast<int>(r2 % nz);
                const int e  = static_cast<int>(r2 / nz);

                const int i_beg = ng + tx * TILE_X;
                const int len   = Kokkos::min(int(TILE_X), ng + nx - i_beg);

                if (USE_SHMEM_WENO) {
                    WenoScratch1D sth(team.team_scratch(0), TILE_X + 6);
                    WenoScratch1D spi(team.team_scratch(0), TILE_X + 6);
                    WenoScratch1D sqv(team.team_scratch(0), TILE_X + 6);
                    WenoScratch1D fth(team.team_scratch(0), TILE_X + 1);
                    WenoScratch1D fpi(team.team_scratch(0), TILE_X + 1);
                    WenoScratch1D fqv(team.team_scratch(0), TILE_X + 1);

                    for (int t = team.team_rank(); t < len + 6; t += team.team_size()) {
                        int ii = i_beg - 3 + t;
                        sth(t) = thp(e, k, j, ii);
                        spi(t) = pip(e, k, j, ii);
                        if (has_moist) sqv(t) = qv(e, k, j, ii);
                    }
                    team.team_barrier();

                    for (int t = team.team_rank(); t <= len; t += team.team_size()) {
                        Real vel = u(e, k, j, i_beg + t);
                        fth(t) = vel * weno::weno5z_face(vel, sth(t), sth(t + 1), sth(t + 2),
                                                         sth(t + 3), sth(t + 4), sth(t + 5));
                        fpi(t) = vel * weno::upwind3_face(vel, spi(t + 1), spi(t + 2), spi(t + 3), spi(t + 4));
                        if (has_moist) {
                            fqv(t) = vel * weno::weno5z_positive_face(vel, sqv(t), sqv(t + 1), sqv(t + 2),
                                                                      sqv(t + 3), sqv(t + 4), sqv(t + 5));
                        }
                    }
                    team.team_barrier();

                    int ti = team.team_rank();
                    if (ti < len) {
                        int i = i_beg + ti;
                        Real mf = msf(j, i);
                        Real du_x = u(e, k, j, i + 1) - u(e, k, j, i);
                        Real tc = sth(ti + 3), pc = spi(ti + 3), qc_v = has_moist ? sqv(ti + 3) : Real(0.0);
                        Real idxs = inv_dx_s(i);
                        Real tx_a = -mf * ((fth(ti + 1) - fth(ti)) - tc * du_x) * idxs;
                        Real px_a = -mf * ((fpi(ti + 1) - fpi(ti)) - pc * du_x) * idxs;
                        Real qx_a = has_moist ? (-mf * ((fqv(ti + 1) - fqv(ti)) - qc_v * du_x) * idxs) : Real(0.0);
                        dycore_slow_scalars_yz(v, omega, thp, pip, qv, rth, rpi, rqv,
                                               msf, inv_dy_s, dzeta_s, e, k, j, i, nz,
                                               has_y, has_moist, tc, pc, qc_v, tx_a, px_a, qx_a);
                    }
                } else {
                    Real uw = u(e, k, j, i_beg);
                    Real ftw = uw * weno::weno5z_face(uw, thp(e, k, j, i_beg - 3), thp(e, k, j, i_beg - 2),
                                                      thp(e, k, j, i_beg - 1), thp(e, k, j, i_beg),
                                                      thp(e, k, j, i_beg + 1), thp(e, k, j, i_beg + 2));
                    Real fpw = uw * weno::upwind3_face(uw, pip(e, k, j, i_beg - 2), pip(e, k, j, i_beg - 1),
                                                       pip(e, k, j, i_beg), pip(e, k, j, i_beg + 1));
                    Real fqw = has_moist
                                   ? (uw * weno::weno5z_positive_face(
                                               uw, qv(e, k, j, i_beg - 3), qv(e, k, j, i_beg - 2),
                                               qv(e, k, j, i_beg - 1), qv(e, k, j, i_beg),
                                               qv(e, k, j, i_beg + 1), qv(e, k, j, i_beg + 2)))
                                   : Real(0.0);

                    for (int ti = 0; ti < len; ++ti) {
                        int i = i_beg + ti;
                        Real mf = msf(j, i);
                        Real ue = u(e, k, j, i + 1);
                        Real du_x = ue - uw;
                        Real tc = thp(e, k, j, i);
                        Real pc = pip(e, k, j, i);
                        Real qc_v = has_moist ? qv(e, k, j, i) : Real(0.0);

                        Real fte = ue * weno::weno5z_face(ue, thp(e, k, j, i - 2), thp(e, k, j, i - 1), tc,
                                                          thp(e, k, j, i + 1), thp(e, k, j, i + 2), thp(e, k, j, i + 3));
                        Real fpe = ue * weno::upwind3_face(ue, pip(e, k, j, i - 1), pc,
                                                           pip(e, k, j, i + 1), pip(e, k, j, i + 2));
                        Real fqe = has_moist
                                       ? (ue * weno::weno5z_positive_face(
                                                   ue, qv(e, k, j, i - 2), qv(e, k, j, i - 1), qc_v,
                                                   qv(e, k, j, i + 1), qv(e, k, j, i + 2), qv(e, k, j, i + 3)))
                                       : Real(0.0);

                        Real idxs = inv_dx_s(i);
                        Real tx_a = -mf * ((fte - ftw) - tc * du_x) * idxs;
                        Real px_a = -mf * ((fpe - fpw) - pc * du_x) * idxs;
                        Real qx_a = has_moist ? (-mf * ((fqe - fqw) - qc_v * du_x) * idxs) : Real(0.0);
                        dycore_slow_scalars_yz(v, omega, thp, pip, qv, rth, rpi, rqv,
                                               msf, inv_dy_s, dzeta_s, e, k, j, i, nz,
                                               has_y, has_moist, tc, pc, qc_v, tx_a, px_a, qx_a);

                        uw = ue;
                        ftw = fte;
                        fpw = fpe;
                        fqw = fqe;
                    }
                }
            });
    }

    // 5. Add subgrid turbulence / diffusion tendencies (recompute eddy viscosity ONLY on Stage 0!)
    if (mcfg_.enable_turbulence) {
        turbulence::add_smagorinsky_tendencies(grid_, ref_, mcfg_, state, ws_, stage_idx == 0);
    }
}

void Dycore::acoustic_substeps(State& state, double dt_stage, int n_sub, int stage_idx) {
    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;

    const double dtau = dt_stage / static_cast<double>(n_sub);
    prefactor_hevi(dtau);

    const Real dtau_r = static_cast<Real>(dtau);
    const Real div_alpha_dt = static_cast<Real>(mcfg_.div_damp_alpha / dtau);
    const SolverReal beta_f = static_cast<SolverReal>(0.5 * (1.0 + mcfg_.hevi_beta));
    const SolverReal beta_b = static_cast<SolverReal>(0.5 * (1.0 - mcfg_.hevi_beta));
    const bool has_y = (ny > 1);
    auto dx_s_v   = grid_.dx_s;
    auto dy_s_v   = grid_.dy_s;
    auto inv_dx_s = grid_.inv_dx_s;
    auto inv_dx_u = grid_.inv_dx_u;
    auto inv_dy_s = grid_.inv_dy_s;
    auto inv_dy_v = grid_.inv_dy_v;

    // Start acoustic sub-stepping from time-level n state (skip redundant copy on Stage 0!)
    if (stage_idx > 0) {
        ExecSpace exec;
        Kokkos::deep_copy(exec, state.u, ws_.u_n);
        Kokkos::deep_copy(exec, state.v, ws_.v_n);
        Kokkos::deep_copy(exec, state.w, ws_.w_n);
        Kokkos::deep_copy(exec, state.theta_p, ws_.theta_n);
        Kokkos::deep_copy(exec, state.pi_p, ws_.pi_n);
    }

    auto u = state.u;
    auto v = state.v;
    auto w = state.w;
    auto thp = state.theta_p;
    auto pip = state.pi_p;

    auto ru = ws_.ru;
    auto rv = ws_.rv;
    auto rw = ws_.rw;
    auto rth = ws_.rtheta;
    auto rpi = ws_.rpi;
    auto pi_dag = ws_.pi_dag;

    auto thv_bar = ref_.thetav_bar;
    auto pi_bar = ref_.pi_bar;
    auto dth_dz = ref_.dth_dz_bar;

    auto dz_s = grid_.dz_s;
    auto dz_w = grid_.dz_w;
    auto gxu = grid_.gx_u;
    auto gyv = grid_.gy_v;
    auto gxw = grid_.gx_w;
    auto gyw = grid_.gy_w;
    auto msf = grid_.msf;

    // Pre-factored static HEVI LU views (shared across all ensemble members!)
    auto M_v    = ws_.hevi_M;
    auto A_v    = ws_.hevi_A;
    auto B_v    = ws_.hevi_B;
    auto a_v    = ws_.hevi_a;
    auto cp_v   = ws_.hevi_cp;
    auto id_v   = ws_.hevi_inv_den;
    auto rthj_e = ws_.rthj_e;
    auto rthj_w = ws_.rthj_w;
    auto rthj_n = ws_.rthj_n;
    auto rthj_s = ws_.rthj_s;

    // Initial 1-cell halo fill before first substep (subsequent substeps refresh once at step end)
    bc::fill_u_halos_1(u, grid_.cfg);
    if (has_y) bc::fill_v_halos_1(v, grid_.cfg);

    for (int s = 0; s < n_sub; ++s) {
        // Step A: Compute Skamarock-Klemp divergence-damped pressure pi_dag (1-cell halo only!)
        // Uses contravariant J*omega = w - m*(u_w*gx + v_w*gy) so steep terrain has zero spurious div_damp dipole.
        Kokkos::parallel_for(
            "dycore.div_damp",
            make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                Real mf = msf(j, i);
                Real du_dx = mf * (u(e, k, j, i + 1) - u(e, k, j, i)) * inv_dx_s(i);
                Real dv_dy = has_y ? mf * (v(e, k, j + 1, i) - v(e, k, j, i)) * inv_dy_s(j) : Real(0.0);
                Real j_om_bot = Real(0.0);
                if (k > 0) {
                    Real u_wb = Real(0.25) * (u(e, k - 1, j, i) + u(e, k - 1, j, i + 1) +
                                              u(e, k, j, i) + u(e, k, j, i + 1));
                    Real v_wb = has_y ? Real(0.25) * (v(e, k - 1, j, i) + v(e, k - 1, j + 1, i) +
                                                      v(e, k, j, i) + v(e, k, j + 1, i))
                                      : Real(0.0);
                    j_om_bot = w(e, k, j, i) - mf * (u_wb * gxw(k, j, i) + v_wb * gyw(k, j, i));
                }
                Real j_om_top = Real(0.0);
                if (k + 1 < nz) {
                    Real u_wt = Real(0.25) * (u(e, k, j, i) + u(e, k, j, i + 1) +
                                              u(e, k + 1, j, i) + u(e, k + 1, j, i + 1));
                    Real v_wt = has_y ? Real(0.25) * (v(e, k, j, i) + v(e, k, j + 1, i) +
                                                      v(e, k + 1, j, i) + v(e, k + 1, j + 1, i))
                                      : Real(0.0);
                    j_om_top = w(e, k + 1, j, i) - mf * (u_wt * gxw(k + 1, j, i) + v_wt * gyw(k + 1, j, i));
                }
                Real dw_dz = (j_om_top - j_om_bot) / dz_s(k, j, i);
                Real div = du_dx + dv_dy + dw_dz;
                Real d_loc = has_y ? Kokkos::min(dx_s_v(i), dy_s_v(j)) : dx_s_v(i);
                Real nu_div = div_alpha_dt * d_loc * d_loc;
                Real damp_coef = nu_div / (static_cast<Real>(phys::cp) * thv_bar(k, j, i));
                pi_dag(e, k, j, i) = pip(e, k, j, i) - damp_coef * div;
            });
        bc::fill_scalar_halos_1(pi_dag, grid_.cfg);

        // Step B: Explicit forward horizontal momentum u^{tau+1} and v^{tau+1}
        Kokkos::parallel_for(
            "dycore.acoustic_u",
            make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx + 1}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                Real mf = Real(0.5) * (msf(j, i - 1) + msf(j, i));
                Real thv_u = Real(0.5) * (thv_bar(k, j, i - 1) + thv_bar(k, j, i));
                Real dpi_dx_zeta = (pi_dag(e, k, j, i) - pi_dag(e, k, j, i - 1)) * inv_dx_u(i);

                Real gx = gxu(k, j, i);
                Real dpi_dz = Real(0.0);
                if (Kokkos::abs(gx) > Real(1.0e-12)) {
                    int km = Kokkos::max(0, k - 1);
                    int kp = Kokkos::min(nz - 1, k + 1);
                    Real pi_top = Real(0.5) * (pi_dag(e, kp, j, i - 1) + pi_dag(e, kp, j, i));
                    Real pi_bot = Real(0.5) * (pi_dag(e, km, j, i - 1) + pi_dag(e, km, j, i));
                    Real dz_span = Real(0.5) * (dz_w(k + 1, j, i - 1) + dz_w(k + 1, j, i));
                    if (k > 0 && k < nz - 1) {
                        dz_span = Real(0.5) * (dz_w(k, j, i - 1) + dz_w(k, j, i) +
                                               dz_w(k + 1, j, i - 1) + dz_w(k + 1, j, i));
                    }
                    dpi_dz = (pi_top - pi_bot) / dz_span;
                }

                Real pgf = -static_cast<Real>(phys::cp) * thv_u * mf * (dpi_dx_zeta - gx * dpi_dz);
                u(e, k, j, i) += dtau_r * (pgf + ru(e, k, j, i));
            });

        if (has_y) {
            Kokkos::parallel_for(
                "dycore.acoustic_v",
                make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny + 1, ng + nx}),
                KOKKOS_LAMBDA(int e, int k, int j, int i) {
                    Real mf = Real(0.5) * (msf(j - 1, i) + msf(j, i));
                    Real thv_v = Real(0.5) * (thv_bar(k, j - 1, i) + thv_bar(k, j, i));
                    Real dpi_dy_zeta = (pi_dag(e, k, j, i) - pi_dag(e, k, j - 1, i)) * inv_dy_v(j);

                    Real gy = gyv(k, j, i);
                    Real dpi_dz = Real(0.0);
                    if (Kokkos::abs(gy) > Real(1.0e-12)) {
                        int km = Kokkos::max(0, k - 1);
                        int kp = Kokkos::min(nz - 1, k + 1);
                        Real pi_top = Real(0.5) * (pi_dag(e, kp, j - 1, i) + pi_dag(e, kp, j, i));
                        Real pi_bot = Real(0.5) * (pi_dag(e, km, j - 1, i) + pi_dag(e, km, j, i));
                        Real dz_span = Real(0.5) * (dz_w(k + 1, j - 1, i) + dz_w(k + 1, j, i));
                        if (k > 0 && k < nz - 1) {
                            dz_span = Real(0.5) * (dz_w(k, j - 1, i) + dz_w(k, j, i) +
                                                   dz_w(k + 1, j - 1, i) + dz_w(k + 1, j, i));
                        }
                        dpi_dz = (pi_top - pi_bot) / dz_span;
                    }

                    Real pgf = -static_cast<Real>(phys::cp) * thv_v * mf * (dpi_dy_zeta - gy * dpi_dz);
                    v(e, k, j, i) += dtau_r * (pgf + rv(e, k, j, i));
                });
        }

        // Single 1-cell halo fill of updated u, v (serves both HEVI below & next substep's div_damp!)
        bc::fill_u_halos_1(u, grid_.cfg);
        if (has_y) bc::fill_v_halos_1(v, grid_.cfg);

        // Step C: Ultra-Lean Pre-Factored HEVI Column Solve (zero divisions, 3x smaller stack!)
        constexpr int MAX_NZ = 128;
        Kokkos::parallel_for(
            "dycore.hevi_column",
            make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
            KOKKOS_LAMBDA(int e, int j, int i) {
                SolverReal pi_rhs[MAX_NZ];
                SolverReal d_prime[MAX_NZ];

                const SolverReal dt_s = static_cast<SolverReal>(dtau);
                const SolverReal rd_cv_s = static_cast<SolverReal>(phys::Rd_cv);
                const Real mf = msf(j, i);

                Real u_sfc = Real(0.5) * (u(e, 0, j, i) + u(e, 0, j, i + 1));
                Real v_sfc = has_y ? Real(0.5) * (v(e, 0, j, i) + v(e, 0, j + 1, i)) : Real(0.0);
                SolverReal w0_new = static_cast<SolverReal>(mf * (u_sfc * gxw(0, j, i) + v_sfc * gyw(0, j, i)));

                // 1. Explicit pressure RHS using precomputed static rthj ratios & B_v/M_v
                // Includes exact contravariant terrain-metric mass flux -M_v * w_met at every face
                // (beta_b + beta_f == 1 => net +B_v*(M_{k+1}*w_met_{k+1} - M_k*w_met_k) with unchanged LU!).
                SolverReal w_met_bot = w0_new;
                for (int k = 0; k < nz; ++k) {
                    SolverReal hdiv = static_cast<SolverReal>(mf * inv_dx_s(i)) *
                                      (static_cast<SolverReal>(rthj_e(k, j, i)) * static_cast<SolverReal>(u(e, k, j, i + 1)) -
                                       static_cast<SolverReal>(rthj_w(k, j, i)) * static_cast<SolverReal>(u(e, k, j, i)));
                    if (has_y) {
                        hdiv += static_cast<SolverReal>(mf * inv_dy_s(j)) *
                                (static_cast<SolverReal>(rthj_n(k, j, i)) * static_cast<SolverReal>(v(e, k, j + 1, i)) -
                                 static_cast<SolverReal>(rthj_s(k, j, i)) * static_cast<SolverReal>(v(e, k, j, i)));
                    }

                    SolverReal w_met_top = SolverReal(0.0);
                    if (k + 1 < nz) {
                        Real u_wt = Real(0.25) * (u(e, k, j, i) + u(e, k, j, i + 1) +
                                                  u(e, k + 1, j, i) + u(e, k + 1, j, i + 1));
                        Real v_wt = has_y ? Real(0.25) * (v(e, k, j, i) + v(e, k, j + 1, i) +
                                                          v(e, k + 1, j, i) + v(e, k + 1, j + 1, i))
                                          : Real(0.0);
                        w_met_top = static_cast<SolverReal>(mf * (u_wt * gxw(k + 1, j, i) + v_wt * gyw(k + 1, j, i)));
                    }

                    SolverReal vflux_old = M_v(k + 1, j, i) * static_cast<SolverReal>(w(e, k + 1, j, i)) -
                                           M_v(k, j, i) * static_cast<SolverReal>(w(e, k, j, i));
                    SolverReal vflux_met = M_v(k + 1, j, i) * w_met_top - M_v(k, j, i) * w_met_bot;
                    pi_rhs[k] = static_cast<SolverReal>(pip(e, k, j, i)) +
                                dt_s * (static_cast<SolverReal>(rpi(e, k, j, i)) -
                                        rd_cv_s * static_cast<SolverReal>(pi_bar(k, j, i)) * hdiv -
                                        beta_b * B_v(k, j, i) * vflux_old +
                                        B_v(k, j, i) * vflux_met);
                    w_met_bot = w_met_top;
                }

                // 2. Forward elimination using pre-factored a_v, inv_den (ZERO divisions!)
                SolverReal dp_prev = SolverReal(0.0);
                for (int k = 1; k < nz; ++k) {
                    SolverReal A_k = A_v(k, j, i);
                    SolverReal pi_old_grad = static_cast<SolverReal>(pip(e, k, j, i)) -
                                             static_cast<SolverReal>(pip(e, k - 1, j, i));
                    SolverReal w_rhs = static_cast<SolverReal>(w(e, k, j, i)) +
                                       dt_s * (static_cast<SolverReal>(rw(e, k, j, i)) -
                                               beta_b * A_k * pi_old_grad);
                    SolverReal d_k = w_rhs - dt_s * beta_f * A_k * (pi_rhs[k] - pi_rhs[k - 1]);
                    if (k == 1) {
                        d_k -= a_v(1, j, i) * w0_new;
                        dp_prev = d_k * id_v(1, j, i);
                    } else {
                        dp_prev = (d_k - a_v(k, j, i) * dp_prev) * id_v(k, j, i);
                    }
                    d_prime[k] = dp_prev;
                }

                // 3. Back substitution directly into w(e, k, j, i) + simultaneous pi_p & theta_p update!
                w(e, 0, j, i)  = static_cast<Real>(w0_new);
                w(e, nz, j, i) = Real(0.0);
                SolverReal w_above = SolverReal(0.0);
                for (int k = nz - 1; k >= 1; --k) {
                    SolverReal w_k = d_prime[k] - cp_v(k, j, i) * w_above;
                    w(e, k, j, i) = static_cast<Real>(w_k);

                    // Update cell k immediately (uses w_k at bottom and w_above at top!)
                    SolverReal vflux_new = M_v(k + 1, j, i) * w_above - M_v(k, j, i) * w_k;
                    pip(e, k, j, i) = static_cast<Real>(pi_rhs[k] - dt_s * beta_f * B_v(k, j, i) * vflux_new);

                    SolverReal w_dth = SolverReal(0.5) *
                                       (w_k * static_cast<SolverReal>(dth_dz(k, j, i)) +
                                        w_above * static_cast<SolverReal>(dth_dz(k + 1, j, i)));
                    thp(e, k, j, i) += dtau_r * (rth(e, k, j, i) - static_cast<Real>(w_dth));
                    w_above = w_k;
                }
                // Update bottom cell k = 0
                {
                    SolverReal vflux_new = M_v(1, j, i) * w_above - M_v(0, j, i) * w0_new;
                    pip(e, 0, j, i) = static_cast<Real>(pi_rhs[0] - dt_s * beta_f * B_v(0, j, i) * vflux_new);

                    SolverReal w_dth = SolverReal(0.5) *
                                       (w0_new * static_cast<SolverReal>(dth_dz(0, j, i)) +
                                        w_above * static_cast<SolverReal>(dth_dz(1, j, i)));
                    thp(e, 0, j, i) += dtau_r * (rth(e, 0, j, i) - static_cast<Real>(w_dth));
                }
            });
    }
}

void Dycore::advance_qv_stage(State& state, double dt_stage) {
    if (!mcfg_.enable_microphysics) return;

    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;
    const Real dt_r = static_cast<Real>(dt_stage);

    auto qv = state.qv;
    auto qv_n = ws_.qv_n;
    auto rqv = ws_.rqv;

    Kokkos::parallel_for(
        "dycore.advance_qv",
        make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            qv(e, k, j, i) = Kokkos::max(Real(0.0), qv_n(e, k, j, i) + dt_r * rqv(e, k, j, i));
        });
}

namespace {

template <typename Scalar>
void advect_hydrometeor_field(const Grid& grid, DycoreWorkspace& ws,
                              const View4D<Real>& u, const View4D<Real>& v,
                              View4D<Scalar>& q_field, Real dt_r, const char* label) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const bool has_y = (ny > 1);
    auto inv_dx_s = grid.inv_dx_s;
    auto inv_dy_s = grid.inv_dy_s;
    auto omega = ws.omega;
    auto dzeta_s = grid.dzeta_s;
    auto msf = grid.msf;

    bc::fill_scalar_halos(q_field, grid.cfg);
    auto src = q_field;
    auto dst = ws.hydro_tmp;

    Kokkos::parallel_for(
        label,
        make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            Real qc_v = static_cast<Real>(src(e, k, j, i));
            // Fast dry-stencil check: if center + immediate neighbors are all zero, skip WENO5-Z!
            Real q_max = qc_v + static_cast<Real>(src(e, k, j, i - 1)) + static_cast<Real>(src(e, k, j, i + 1)) +
                         static_cast<Real>(src(e, k, j, i - 2)) + static_cast<Real>(src(e, k, j, i + 2));
            if (has_y) {
                q_max += static_cast<Real>(src(e, k, j - 1, i)) + static_cast<Real>(src(e, k, j + 1, i)) +
                         static_cast<Real>(src(e, k, j - 2, i)) + static_cast<Real>(src(e, k, j + 2, i));
            }
            if (k > 0)      q_max += static_cast<Real>(src(e, k - 1, j, i));
            if (k < nz - 1) q_max += static_cast<Real>(src(e, k + 1, j, i));
            if (q_max <= Real(1.0e-18)) {
                dst(e, k, j, i) = Real(0.0);
                return;
            }

            Real mf = msf(j, i);
            Real ue = u(e, k, j, i + 1);
            Real uw = u(e, k, j, i);
            Real qe = weno::weno5z_positive_face(ue,
                                                 static_cast<Real>(src(e, k, j, i - 2)),
                                                 static_cast<Real>(src(e, k, j, i - 1)),
                                                 qc_v,
                                                 static_cast<Real>(src(e, k, j, i + 1)),
                                                 static_cast<Real>(src(e, k, j, i + 2)),
                                                 static_cast<Real>(src(e, k, j, i + 3)));
            Real qw = weno::weno5z_positive_face(uw,
                                                 static_cast<Real>(src(e, k, j, i - 3)),
                                                 static_cast<Real>(src(e, k, j, i - 2)),
                                                 static_cast<Real>(src(e, k, j, i - 1)),
                                                 qc_v,
                                                 static_cast<Real>(src(e, k, j, i + 1)),
                                                 static_cast<Real>(src(e, k, j, i + 2)));
            Real tend = -mf * ((ue * qe - uw * qw) - qc_v * (ue - uw)) * inv_dx_s(i);

            if (has_y) {
                Real vn = v(e, k, j + 1, i);
                Real vs = v(e, k, j, i);
                Real qn = weno::weno5z_positive_face(vn,
                                                     static_cast<Real>(src(e, k, j - 2, i)),
                                                     static_cast<Real>(src(e, k, j - 1, i)),
                                                     qc_v,
                                                     static_cast<Real>(src(e, k, j + 1, i)),
                                                     static_cast<Real>(src(e, k, j + 2, i)),
                                                     static_cast<Real>(src(e, k, j + 3, i)));
                Real qs = weno::weno5z_positive_face(vs,
                                                     static_cast<Real>(src(e, k, j - 3, i)),
                                                     static_cast<Real>(src(e, k, j - 2, i)),
                                                     static_cast<Real>(src(e, k, j - 1, i)),
                                                     qc_v,
                                                     static_cast<Real>(src(e, k, j + 1, i)),
                                                     static_cast<Real>(src(e, k, j + 2, i)));
                tend -= mf * ((vn * qn - vs * qs) - qc_v * (vn - vs)) * inv_dy_s(j);
            }

            tend += vertical_scalar_adv_tend(src, omega, dzeta_s, e, k, j, i, nz, true);
            dst(e, k, j, i) = Kokkos::max(Real(0.0), qc_v + dt_r * tend);
        });

    // O(1) pointer swap for Real views; coalesced cast writeback for BF16 StorageReal views!
    if constexpr (std::is_same_v<Scalar, Real>) {
        std::swap(q_field, ws.hydro_tmp);
    } else {
        Kokkos::parallel_for(
            "dycore.s3_hydro_bf16_wb",
            make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                src(e, k, j, i) = Scalar(dst(e, k, j, i));
            });
    }
}

}  // namespace

void Dycore::advect_hydrometeors_stage3(State& state, double dt) {
    const bool has_smoke = mcfg_.enable_smoke_tracer && state.has_smoke();
    if (!mcfg_.enable_microphysics && !has_smoke) return;

    const Real dt_r = static_cast<Real>(dt);
    const bool has_y = (grid_.cfg.ny > 1);

    // Refresh contravariant omega from final Stage-3 winds
    bc::fill_u_halos(state.u, grid_.cfg);
    if (has_y) bc::fill_v_halos(state.v, grid_.cfg);
    bc::fill_scalar_halos(state.w, grid_.cfg);
    compute_contravariant_omega(state);

    // Zero-copy Stage-3-only positive-definite advection with dry-stencil early exit!
    // Cuts hydrometeor advection traffic by ~10x (skips WENO5-Z on clear-sky cells & runs once per step).
    if (mcfg_.enable_microphysics) {
        advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.qc, dt_r, "dycore.s3_qc");
        advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.nc, dt_r, "dycore.s3_nc");
        advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.qr, dt_r, "dycore.s3_qr");
        advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.nr, dt_r, "dycore.s3_nr");
        if (mcfg_.enable_p3_ice) {
            advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.qi,  dt_r, "dycore.s3_qi");
            advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.qir, dt_r, "dycore.s3_qir");
            advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.bir, dt_r, "dycore.s3_bir");
            advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.ni,  dt_r, "dycore.s3_ni");
            if (mcfg_.enable_p3_3mom_ice && state.has_p3_3mom()) {
                advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.zi1, dt_r, "dycore.s3_zi1");
            }
            if (mcfg_.enable_p3_2cat_ice && state.has_p3_2cat()) {
                advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.qi2,  dt_r, "dycore.s3_qi2");
                advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.qir2, dt_r, "dycore.s3_qir2");
                advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.bir2, dt_r, "dycore.s3_bir2");
                advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.ni2,  dt_r, "dycore.s3_ni2");
                if (mcfg_.enable_p3_3mom_ice && state.has_p3_3mom_cat2()) {
                    advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.zi2, dt_r, "dycore.s3_zi2");
                }
            }
        }
    }
    if (has_smoke) {
        advect_hydrometeor_field(grid_, ws_, state.u, state.v, state.q_smoke, dt_r, "dycore.s3_q_smoke");
    }
}

void Dycore::apply_davies_sponge(State& state, double dt) {
    if (grid_.cfg.bc_x != BoundaryType::Davies && grid_.cfg.bc_y != BoundaryType::Davies) {
        return;
    }
    if (mcfg_.davies_tau <= 0.0) return;

    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;
    const Real alpha = static_cast<Real>(std::min(1.0, dt / mcfg_.davies_tau));
    const bool has_lbc = state.lbc.active;
    const bool has_moist = mcfg_.enable_microphysics;
    const bool has_y = (ny > 1);

    auto dav = ws_.davies_weight;
    auto u = state.u;
    auto v = state.v;
    auto w = state.w;
    auto thp = state.theta_p;
    auto pip = state.pi_p;
    auto qv = state.qv;

    auto u_t   = state.lbc.u_tgt;
    auto v_t   = state.lbc.v_tgt;
    auto w_t   = state.lbc.w_tgt;
    auto thp_t = state.lbc.theta_p_tgt;
    auto pip_t = state.lbc.pi_p_tgt;
    auto qv_t  = state.lbc.qv_tgt;
    auto qv_b  = ref_.qv_bar;

    Kokkos::parallel_for(
        "dycore.davies_sponge_scalars",
        make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            Real wt = alpha * dav(j, i);
            if (wt > Real(0.0)) {
                Real th_tgt = has_lbc ? thp_t(k, j, i) : Real(0.0);
                Real pi_tgt = has_lbc ? pip_t(k, j, i) : Real(0.0);
                Real w_ref  = has_lbc ? w_t(k, j, i)   : Real(0.0);
                thp(e, k, j, i) += wt * (th_tgt - thp(e, k, j, i));
                pip(e, k, j, i) += wt * (pi_tgt - pip(e, k, j, i));
                w(e, k, j, i)   += wt * (w_ref  - w(e, k, j, i));
                if (has_moist) {
                    Real q_ref = has_lbc ? qv_t(k, j, i) : qv_b(k, j, i);
                    qv(e, k, j, i) += wt * (q_ref - qv(e, k, j, i));
                }
            }
        });

    if (has_lbc) {
        Kokkos::parallel_for(
            "dycore.davies_sponge_u",
            make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx + 1}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                Real wt = alpha * Real(0.5) * (dav(j, i - 1) + dav(j, i));
                if (wt > Real(0.0)) {
                    u(e, k, j, i) += wt * (u_t(k, j, i) - u(e, k, j, i));
                }
            });
        if (has_y) {
            Kokkos::parallel_for(
                "dycore.davies_sponge_v",
                make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny + 1, ng + nx}),
                KOKKOS_LAMBDA(int e, int k, int j, int i) {
                    Real wt = alpha * Real(0.5) * (dav(j - 1, i) + dav(j, i));
                    if (wt > Real(0.0)) {
                        v(e, k, j, i) += wt * (v_t(k, j, i) - v(e, k, j, i));
                    }
                });
        }
    }
}

void Dycore::run_rk3_core(State& state, double dt) {
    // 2. Wicker & Skamarock (2002) 3-stage RK3 with pre-factored HEVI acoustics
    save_time_level_n(state);

    const int ns3 = std::max(1, mcfg_.n_acoustic);
    const int ns1 = std::max(1, ns3 / 3);
    const int ns2 = std::max(1, ns3 / 2);

    // Stage 0: dt / 3
    compute_slow_tendencies(state, 0);
    acoustic_substeps(state, dt / 3.0, ns1, 0);
    advance_qv_stage(state, dt / 3.0);

    // Stage 1: dt / 2
    compute_slow_tendencies(state, 1);
    acoustic_substeps(state, dt / 2.0, ns2, 1);
    advance_qv_stage(state, dt / 2.0);

    // Stage 2: dt
    compute_slow_tendencies(state, 2);
    acoustic_substeps(state, dt, ns3, 2);
    advance_qv_stage(state, dt);

    // Stage-3-only positive-definite hydrometeor advection with dry-stencil early exit!
    advect_hydrometeors_stage3(state, dt);
}

void Dycore::step(State& state, double dt) {
    // 1. Update cached 2-stream SW/LW radiation fluxes at rad_dt cadence
    if (mcfg_.enable_radiation) {
        if (time_since_rad_ >= mcfg_.rad_dt - 1.0e-6) {
            const bool has_smoke_rad = mcfg_.enable_smoke_tracer && mcfg_.smoke_rad_feedback && state.has_smoke();
            radiation::compute_radiation(grid_, ref_, mcfg_, state, state.sim_time_s,
                                         has_smoke_rad ? &state.q_smoke : nullptr, has_smoke_rad);
            last_rad_sw_utc_s_ = mcfg_.start_utc_seconds + state.sim_time_s +
                                 ((mcfg_.rad_dt > 0.0) ? (0.5 * mcfg_.rad_dt) : 0.0);
            time_since_rad_ = 0.0;
        }
        if (last_rad_sw_utc_s_ >= 0.0 && mcfg_.rad_dt > 0.0) {
            const double cur_utc_s = mcfg_.start_utc_seconds + state.sim_time_s;
            radiation::rescale_sw_zenith(grid_, mcfg_, state, last_rad_sw_utc_s_, cur_utc_s);
            last_rad_sw_utc_s_ = cur_utc_s;
        }
        time_since_rad_ += dt;
    }

    // 2. Execute 3-stage RK3 core directly.
    //    Raw cudaStreamBeginCapture is disabled because Kokkos 5.3.0's internal
    //    CudaSpace::allocate / cuda_device_synchronize calls cannot run inside raw
    //    stream capture (causes cudaErrorStreamCaptureUnsupported).
    run_rk3_core(state, dt);

    // 3. Save pre-physics state for SPPT and/or diabatic Exner expansion coupling
    const bool use_sppt = mcfg_.enable_sppt && (grid_.cfg.n_ens > 1);
    const bool use_skeb = mcfg_.enable_skeb && (grid_.cfg.n_ens > 1);
    const bool use_spp  = stoch_.spp_enabled();
    const bool has_diabatic = mcfg_.enable_surface || mcfg_.enable_pbl_tke ||
                              mcfg_.enable_radiation || mcfg_.enable_microphysics;
    if (use_sppt || use_skeb) {
        stoch_.advance_patterns(grid_.cfg, dt, mcfg_.sppt_tau);
    } else if (use_spp) {
        stoch_.advance_spp(grid_.cfg, dt);
    }
    const ensemble::SPPFields* spp_ptr = use_spp ? &stoch_.spp_fields() : nullptr;
    if (use_sppt || has_diabatic) {
        Kokkos::deep_copy(ws_.theta_n, state.theta_p);
        if (mcfg_.enable_microphysics) {
            Kokkos::deep_copy(ws_.qv_n, state.qv);
        }
    }

    // 4. Column Physics Suite: Surface MOST/Lakes/Soil -> 1.5-Order TKE PBL -> Radiation -> P3 Microphysics
    if (mcfg_.enable_surface) {
        surface::step_surface(grid_, ref_, mcfg_, state, dt, spp_ptr);
    }
    if (mcfg_.enable_pbl_tke) {
        turbulence::step_pbl_tke(grid_, ref_, mcfg_, state, dt, false, spp_ptr);
    }
    if (mcfg_.enable_radiation) {
        radiation::apply_radiation_tendency(grid_, mcfg_, state, dt);
    }
    if (mcfg_.enable_microphysics) {
        microphysics::step_p3(grid_, ref_, mcfg_, state, dt, spp_ptr);
    }

    // 5. Stochastic Ensemble Physics (SPPT / SKEB)
    if (use_sppt) {
        stoch_.apply_sppt(grid_, mcfg_, state, ws_.theta_n, ws_.qv_n);
    }
    if (mcfg_.enable_skeb && grid_.cfg.n_ens > 1) {
        stoch_.apply_skeb(grid_, mcfg_, state, dt);
    }

    // 5B. Diabatic Exner expansion coupling: d(pi') = (Rd/cv) * ((pi_bar + pi') / theta_v) * d(theta_v)
    //     Eliminates silent constant-pressure diabatic heating shocks on the next acoustic step.
    if (has_diabatic) {
        const int ne = grid_.cfg.n_ens;
        const int nz = grid_.cfg.nz;
        const int ny = grid_.cfg.ny;
        const int nx = grid_.cfg.nx;
        const int ng = grid_.cfg.ng;
        const bool has_moist = mcfg_.enable_microphysics;
        constexpr Real rd_cv = static_cast<Real>(phys::Rd_cv);
        constexpr Real rv_m1 = static_cast<Real>(phys::rv_rd_m1);

        auto th_bar = ref_.theta_bar;
        auto pi_bar = ref_.pi_bar;
        auto th_pre = ws_.theta_n;
        auto qv_pre = ws_.qv_n;
        auto thp    = state.theta_p;
        auto pip    = state.pi_p;
        auto qv     = state.qv;

        Kokkos::parallel_for(
            "dycore.diabatic_exner_coupling",
            make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                Real thb = th_bar(k, j, i);
                Real th_old = thb + th_pre(e, k, j, i);
                Real th_new = thb + thp(e, k, j, i);
                Real qv_old = has_moist ? Kokkos::max(Real(0.0), qv_pre(e, k, j, i)) : Real(0.0);
                Real qv_new = has_moist ? Kokkos::max(Real(0.0), qv(e, k, j, i))     : Real(0.0);
                Real thv_old = th_old * (Real(1.0) + rv_m1 * qv_old);
                Real thv_new = th_new * (Real(1.0) + rv_m1 * qv_new);
                Real dthv = thv_new - thv_old;
                if (dthv != Real(0.0)) {
                    Real pi_tot  = Kokkos::max(Real(0.05), pi_bar(k, j, i) + pip(e, k, j, i));
                    Real thv_mid = Kokkos::max(Real(100.0), Real(0.5) * (thv_old + thv_new));
                    pip(e, k, j, i) += rd_cv * (pi_tot / thv_mid) * dthv;
                }
            });
    }

    // 6. Lateral Davies boundary relaxation (when enabled)
    apply_davies_sponge(state, dt);

    // Refresh 2 m T/q and 10 m winds after PBL, radiation, microphysics, and Davies LBC
    if (mcfg_.enable_surface) {
        surface::refresh_surface_diagnostics(grid_, ref_, mcfg_, state);
    }

    // 7. Advance clock & final halo refresh
    state.sim_time_s += dt;
    bc::fill_dynamics_halos(state, grid_.cfg);
    if (mcfg_.enable_microphysics) {
        bc::fill_scalar_halos(state.qv, grid_.cfg);
    }
}

void Dycore::advance(State& state, int n_steps, double dt) {
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        step(state, dt);
    }
}

}  // namespace echo
