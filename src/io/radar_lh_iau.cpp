#include "io/real_case_io.hpp"
#include "io/real_case_io_internal.hpp"
#include "dynamics/boundary.hpp"
#include "physics/microphysics/p3_column.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mutex>
#include <vector>

namespace echo::io {

using namespace detail;

namespace {

// Free CUDA-safe GPU kernel for Innovation-Gated Dual-dar Latent Heating,
// Houze Stratiform/Convective Profile, ICON-D2 Clear-Air Suppression, & Moving-Storm LH-IAU:
//   Clear-Air (-900 < dbz < 5 dBZ, dbz_mod >= 25 dBZ, z >= 1500 m): gentle aloft qv drying to 0.85*qsat.
// (Aloft >=1200 m AGL, >=25 dBZ): innovation-gated warming (<=1.2 K, non-increasing RH <=0.96);
//            sinusoidal convective profile (>=40 dBZ) & strictly above-0 C stratiform profile (<38 dBZ).
// (Sub-cloud <2500 m AGL, T>274.15 K, >=35 dBZ, RH<0.88, w<=2 m/s): exact First-Law
//            constant-enthalpy wet-bulb cooling (cp*dT + Lv*dqv = 0, |dth|<=2.5 K, RH<=0.92).
// Leaves Ffsl3DDycore::rho_dry_ and momentum/pressure fields untouched.
void lh_iau_apply_kernel_gpu(const Grid& grid,
                             const ReferenceState& ref,
                             const View3D<float>& d_dbz,
                             const View3D<float>& d_dbz_end,
                             const View4D<float>& d_cum_dth,
                             const LatentHeatingIAUConfig& cfg,
                             double f_t_d,
                             double frac_t_d,
                             double dt_eff_d,
                             State& state) {
    const int ne = state.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const bool has_end = (d_dbz_end.extent_int(0) == nz &&
                          d_dbz_end.extent_int(1) == ny &&
                          d_dbz_end.extent_int(2) == nx);

    const float  min_dbz_f    = static_cast<float>(cfg.min_dbz);
    const double min_dbz_d    = cfg.min_dbz;
    const double dbz_span_d   = std::max(1.0e-6, cfg.full_dbz - cfg.min_dbz);
    const double q_max_d      = std::max(0.0, cfg.max_rate_k_s);
    const double z_min_d      = cfg.z_agl_min_m;
    const double z_ramp_d     = std::max(z_min_d + 1.0, cfg.z_agl_ramp_m);
    const double z_top0_d     = cfg.z_agl_top0_m;
    const double z_top1_d     = std::max(z_top0_d + 1.0, cfg.z_agl_top1_m);
    const double z_conv_top_d = std::max(z_min_d + 1000.0, std::min(z_top1_d, 11500.0));
    const double min_temp_d   = cfg.min_temp_k;
    const double w_up_start_d = cfg.w_up_start;
    const double w_up_zero_d  = std::max(w_up_start_d + 1.0e-6, cfg.w_up_zero);
    const double w_dn_zero_d  = cfg.w_dn_zero;
    const double w_dn_start_d = std::max(w_dn_zero_d + 1.0e-6, cfg.w_dn_start);
    const double max_cum_d    = std::max(0.0, cfg.max_cum_dth_k);
    const double cum_taper_d  = std::max(1.0e-6, cfg.cum_taper_k);
    const double max_rh_cap_d = std::max(0.0, std::min(1.0, cfg.max_rh_cap));

    // sub-cloud evaporative cold-pool nudging parameters
    const bool   do_cool       = cfg.enable_cold_pool_cooling;
    const double c_min_dbz_d   = cfg.cool_min_dbz;
    const double c_dbz_span_d  = std::max(1.0e-6, cfg.cool_full_dbz - cfg.cool_min_dbz);
    const double c_q_max_d     = std::max(0.0, cfg.cool_max_rate_k_s);
    const double c_min_temp_d  = cfg.cool_min_temp_k;
    const double c_z_max_d     = cfg.cool_z_agl_max_m;
    const double c_z_taper_d   = std::min(c_z_max_d - 1.0, cfg.cool_z_agl_taper_m);
    const double c_rh_start_d  = cfg.cool_rh_start;
    const double c_rh_span_d   = std::max(1.0e-6, cfg.cool_rh_start - cfg.cool_rh_full);
    const double c_rh_cap_d    = std::max(0.0, std::min(1.0, cfg.cool_rh_cap));
    const double c_w_start_d   = cfg.cool_w_up_start;
    const double c_w_zero_d    = std::max(c_w_start_d + 1.0e-6, cfg.cool_w_up_zero);
    const double c_max_cum_d   = std::max(0.0, cfg.cool_max_cum_dth_k);
    const double c_cum_taper_d = std::max(1.0e-6, cfg.cool_cum_taper_k);

    // ICON-D2 clear-air suppression parameters
    const bool   do_clr        = cfg.enable_clear_air_suppress;
    const float  clr_obs_max_f = static_cast<float>(cfg.clear_air_obs_max_dbz);
    const double clr_mod_min_d = cfg.clear_air_mod_min_dbz;
    const double clr_z_min_d   = cfg.clear_air_z_min_m;
    const double clr_tgt_rh_d  = std::max(0.0, std::min(1.0, cfg.clear_air_target_rh));
    const double clr_relax_d   = 1.0 - std::exp(-dt_eff_d / std::max(1.0, cfg.clear_air_tau_s));

    // guarded stratiform (15..25 dBZ) shield maintenance parameters
    const bool   do_strat          = cfg.enable_stratiform_maint && (cfg.strat_min_dbz < cfg.min_dbz);
    const float  strat_min_dbz_f   = static_cast<float>(cfg.strat_min_dbz);
    const double strat_min_dbz_d   = cfg.strat_min_dbz;
    const double strat_dbz_span_d  = std::max(1.0e-6, cfg.min_dbz - cfg.strat_min_dbz);
    const double strat_rate_sc_d   = std::max(0.0, std::min(0.5, cfg.strat_rate_scale));
    const double strat_max_cum_d   = std::max(0.0, cfg.strat_max_cum_dth_k);
    const double strat_w_up_zero_d = std::max(0.1, cfg.strat_w_up_zero);
    const double strat_z_min_d        = std::max(z_min_d, cfg.strat_z_min_m);
    const double strat_qv_relax_d     = 1.0 - std::exp(-dt_eff_d / std::max(1.0, cfg.strat_qv_tau_s));
    const bool   strat_qv_cold_only_b = cfg.strat_qv_cold_only;

    const double cp_d          = double(phys::cp);
    const double lv_d          = double(phys::Lv);
    const double cp_lv_d       = cp_d / lv_d;
    const double lv_cp_d       = lv_d / cp_d;
    const double p0_d          = double(phys::p0);
    const double t0_d          = double(phys::T0);
    const double pi_num_d      = double(phys::pi_num);
    const double cp_rd_d       = double(phys::cp) / double(phys::Rd);

    auto zs   = grid.z_s;
    auto zw   = grid.z_w;
    auto thb  = ref.theta_bar;
    auto pib  = ref.pi_bar;
    auto rhob = ref.rho_bar;
    auto w    = state.w;
    auto thp  = state.theta_p;
    auto pip  = state.pi_p;
    auto qv   = state.qv;
    auto qc   = state.qc;
    auto qr   = state.qr;
    auto nr   = state.nr;
    auto qi   = state.qi;
    auto qir  = state.qir;
    auto bir  = state.bir;
    auto ni   = state.ni;
    const bool has_2cat      = state.has_p3_2cat();
    const bool has_3mom      = state.has_p3_3mom();
    const bool has_3mom_cat2 = state.has_p3_3mom_cat2();
    auto qi2  = state.qi2;
    auto qir2 = state.qir2;
    auto bir2 = state.bir2;
    auto ni2  = state.ni2;
    auto zi1  = state.zi1;
    auto zi2  = state.zi2;

    Kokkos::parallel_for(
        "io.lh_iau_apply",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            const float dbz0 = d_dbz(k, j, i);
            float dbz = dbz0;
            if (has_end) {
                const float dbz1 = d_dbz_end(k, j, i);
                const bool v0 = Kokkos::isfinite(dbz0) && (dbz0 > -900.0f);
                const bool v1 = Kokkos::isfinite(dbz1) && (dbz1 > -900.0f);
                if (v0 && v1) {
                    // fix: Blend moving_end reflectivity in dBZ space (treating sub-threshold
                    // clear air cleanly) so translating storms never double-heat both origin A and destination B.
                    if (dbz0 <= -50.0f && dbz1 <= -50.0f) {
                        dbz = -99.0f;
                    } else {
                        const double d0 = Kokkos::max(0.0, Kokkos::min(85.0, static_cast<double>(dbz0)));
                        const double d1 = Kokkos::max(0.0, Kokkos::min(85.0, static_cast<double>(dbz1)));
                        dbz = static_cast<float>((1.0 - frac_t_d) * d0 + frac_t_d * d1);
                    }
                } else if (v0) {
                    dbz = dbz0;
                } else if (v1) {
                    dbz = dbz1;
                } else {
                    return;
                }
            } else {
                if (!Kokkos::isfinite(dbz) || dbz <= -900.0f) return;
            }

            const int jg = j + ng;
            const int ig = i + ng;

            const double z_sfc = static_cast<double>(zw(0, jg, ig));
            const double z_agl = static_cast<double>(zs(k, jg, ig)) - z_sfc;
            const double pi_tot = Kokkos::max(
                0.05, static_cast<double>(pib(k, jg, ig)) + static_cast<double>(pip(e, k, jg, ig)));
            const Real   thp_old_r = thp(e, k, jg, ig);
            const double th_old    = static_cast<double>(thb(k, jg, ig)) + static_cast<double>(thp_old_r);
            const double T_old     = th_old * pi_tot;

            // ICON-D2 Clear-Air Suppression: where radar confirms clear air (<5 dBZ) aloft (>=1500 m)
            // and the model holds a false storm (>=25 dBZ), gently dry qv toward 0.85*qsat (0 PBL/rho_dry touch)
            if (dbz < clr_obs_max_f) {
                if (do_clr && z_agl >= clr_z_min_d) {
                    const Real rho_k = rhob(k, jg, ig);
                    const Real qr_k  = static_cast<Real>(qr(e, k, jg, ig));
                    const Real nr_k  = static_cast<Real>(nr(e, k, jg, ig));
                    const Real qi_k  = static_cast<Real>(qi(e, k, jg, ig));
                    const Real qir_k = static_cast<Real>(qir(e, k, jg, ig));
                    const Real bir_k = static_cast<Real>(bir(e, k, jg, ig));
                    const Real ni_k  = static_cast<Real>(ni(e, k, jg, ig));
                    const Real T_r   = static_cast<Real>(T_old);
                    double dbz_mod = -30.0;
                    if (has_3mom) {
                        const Real ql_k = static_cast<Real>(qc(e, k, jg, ig)) + qr_k;
                        double ze_tot = static_cast<double>(ensemble::compute_p3_rain_ze_mm6_m3(rho_k, qr_k, nr_k)) +
                                        static_cast<double>(microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                            rho_k, qi_k, qir_k, bir_k, ni_k,
                                            static_cast<Real>(zi1(e, k, jg, ig)), T_r, ql_k));
                        if (has_2cat) {
                            const Real qi2_k  = static_cast<Real>(qi2(e, k, jg, ig));
                            const Real qir2_k = static_cast<Real>(qir2(e, k, jg, ig));
                            const Real bir2_k = static_cast<Real>(bir2(e, k, jg, ig));
                            const Real ni2_k  = static_cast<Real>(ni2(e, k, jg, ig));
                            ze_tot += has_3mom_cat2
                                ? static_cast<double>(microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                      rho_k, qi2_k, qir2_k, bir2_k, ni2_k,
                                      static_cast<Real>(zi2(e, k, jg, ig)), T_r, ql_k))
                                : static_cast<double>(ensemble::compute_p3_ice_ze_mm6_m3(
                                      rho_k, qi2_k, qir2_k, bir2_k, ni2_k, T_r, ql_k));
                        }
                        dbz_mod = (ze_tot <= 1.0e-3) ? -30.0 : (10.0 * Kokkos::log10(ze_tot));
                    } else {
                        dbz_mod = static_cast<double>(
                            has_2cat
                                ? ensemble::compute_p3_reflectivity_dbz(
                                      rho_k, qr_k, nr_k, qi_k, qir_k, bir_k, ni_k,
                                      static_cast<Real>(qi2(e, k, jg, ig)), static_cast<Real>(qir2(e, k, jg, ig)),
                                      static_cast<Real>(bir2(e, k, jg, ig)), static_cast<Real>(ni2(e, k, jg, ig)),
                                      T_r)
                                : ensemble::compute_p3_reflectivity_dbz(
                                      rho_k, qr_k, nr_k, qi_k, qir_k, bir_k, ni_k, T_r));
                    }
                    // Guard cold upper-level stratiform/cirrus shields (T < -15 C) inside far-range
                    // NEXRAD disks from continuous 85% RH drying: require >= 25 dBZ for cold convective
                    // cores while keeping clr_mod_min_d (15 dBZ) for warm/mixed-phase false storms.
                    const double clr_thresh_eff = (T_old < 258.15) ? Kokkos::max(clr_mod_min_d, 25.0) : clr_mod_min_d;
                    if (dbz_mod >= clr_thresh_eff) {
                        const double p_pa = p0_d * Kokkos::pow(pi_tot, cp_rd_d);
                        const double qv_tgt = clr_tgt_rh_d * calc_qsat_eff_dev(T_old, p_pa);
                        const double qv_old = Kokkos::max(0.0, static_cast<double>(qv(e, k, jg, ig)));
                        if (qv_old > qv_tgt && qv_tgt > 0.0) {
                            const double qv_new = qv_old - f_t_d * clr_relax_d * (qv_old - qv_tgt);
                            qv(e, k, jg, ig) = static_cast<Real>(Kokkos::max(qv_tgt, qv_new));
                        }
                    }
                }
                return;
            }

            const double w_c = 0.5 * (static_cast<double>(w(e, k, jg, ig)) +
                                      static_cast<double>(w(e, k + 1, jg, ig)));
            const double cum = static_cast<double>(d_cum_dth(e, k, j, i));

            // Guarded Sub-Cloud Evaporative Cold-Pool Nudging (exact First-Law wet-bulb path;
            // strictly gated on !has_model_rain (qr < 0.1 g/kg) so P3 rain evaporation is NEVER double-counted,
            // plus single-sign lock cum <= 1e-6 preventing oscillation)
            const bool has_model_rain = (static_cast<double>(static_cast<float>(qr(e, k, jg, ig))) >= 1.0e-4);
            if (do_cool && !has_model_rain && cum <= 1.0e-6 && static_cast<double>(dbz) >= c_min_dbz_d &&
                z_agl < c_z_max_d && T_old > c_min_temp_d && w_c < c_w_zero_d) {
                const double p_pa = p0_d * Kokkos::pow(pi_tot, cp_rd_d);
                const double qsat_old = calc_qsat_eff_dev(T_old, p_pa);
                const Real   qv_old_r = qv(e, k, jg, ig);
                const double qv_old   = Kokkos::max(0.0, static_cast<double>(qv_old_r));
                const double rh_old   = (qsat_old > 1.0e-9) ? (qv_old / qsat_old) : 1.0;

                if (rh_old < c_rh_start_d) {
                    const double cum_cool = Kokkos::max(0.0, -cum);
                    const double rem_cool = c_max_cum_d - cum_cool;
                    if (rem_cool <= 0.0) return;

                    const double f_dbz_c = Kokkos::max(
                        0.0, Kokkos::min(1.0, (static_cast<double>(dbz) - c_min_dbz_d) / c_dbz_span_d));
                    const double f_z_c = (z_agl <= c_z_taper_d)
                                             ? 1.0
                                             : Kokkos::max(0.0, Kokkos::min(1.0, (c_z_max_d - z_agl) /
                                                                                 (c_z_max_d - c_z_taper_d)));
                    const double f_rh_c = Kokkos::max(
                        0.0, Kokkos::min(1.0, (c_rh_start_d - rh_old) / c_rh_span_d));
                    const double f_w_c = Kokkos::max(
                        0.0, Kokkos::min(1.0, (c_w_zero_d - w_c) / (c_w_zero_d - c_w_start_d)));
                    const double f_th_c = Kokkos::max(0.0, Kokkos::min(1.0, rem_cool / c_cum_taper_d));

                    const double dT_raw = c_q_max_d * f_t_d * f_dbz_c * f_z_c * f_rh_c * f_w_c * f_th_c * dt_eff_d;
                    double dT_step = Kokkos::min(dT_raw, Kokkos::min(rem_cool * pi_tot, T_old - c_min_temp_d));
                    if (dT_step <= 0.0) return;

                    // Monotone bisection ceiling so wet-bulb cooling NEVER exceeds RH <= c_rh_cap (0.92)
                    const double rh_cap_safe = c_rh_cap_d * (1.0 - 1.0e-5);
                    const double qv_hi = qv_old + cp_lv_d * dT_step;
                    const double qs_hi = calc_qsat_eff_dev(T_old - dT_step, p_pa);
                    if (qs_hi <= 1.0e-9 || qv_hi > rh_cap_safe * qs_hi) {
                        double lo = 0.0, hi = dT_step;
                        for (int bi = 0; bi < 10; ++bi) {
                            const double mid = 0.5 * (lo + hi);
                            const double qv_m = qv_old + cp_lv_d * mid;
                            const double qs_m = calc_qsat_eff_dev(T_old - mid, p_pa);
                            if (qs_m <= 1.0e-9 || qv_m > rh_cap_safe * qs_m) hi = mid;
                            else lo = mid;
                        }
                        dT_step = lo;
                    }
                    if (dT_step <= 1.0e-9) return;

                    // Quantize qv first, then compute exact First-Law theta_p change: cp*dT + Lv*dqv == 0
                    const Real qv_new_r = static_cast<Real>(qv_old + cp_lv_d * dT_step);
                    const double dqv_actual = static_cast<double>(qv_new_r) - static_cast<double>(qv_old_r);
                    if (dqv_actual <= 0.0) return;
                    const double dth_actual = (lv_cp_d * dqv_actual) / pi_tot;
                    if (dth_actual > rem_cool + 1.0e-6) return;

                    const Real thp_new_r  = static_cast<Real>(static_cast<double>(thp_old_r) - dth_actual);
                    thp(e, k, jg, ig)     = thp_new_r;
                    qv(e, k, jg, ig)      = qv_new_r;
                    d_cum_dth(e, k, j, i) = static_cast<float>(cum - dth_actual);
                    return;
                }
            }

            // Updraft-Deficit-Gated Aloft Latent Heating + Relaxed Houze Profile
            // Decoupled from post-nudge dbz_mod (Pass A/B already seeds dbz_mod ~ dbz_obs without an updraft!):
            // gated directly on observed dbz_obs and dynamic updraft deficit (f_w_up shuts off as w_c -> w_up_zero).
            if (cum < -1.0e-6) return;
            if (dbz < min_dbz_f) {
                // Guarded Stratiform (15..25 dBZ) Shield Maintenance (strictly z_agl >= 1500 m,
                // w_c < 1.0 m/s, pure Houze above-0 C stratiform heating <= 0.25 K so warm high-CAPE air
                // receives exact 0.0 K warming, plus gentle sub-saturated qv maintenance toward RH=0.86..0.93).
                if (!do_strat || dbz < strat_min_dbz_f) return;
                if (z_agl < strat_z_min_d || z_agl >= z_top1_d) return;
                if (w_c >= strat_w_up_zero_d || w_c <= w_dn_zero_d) return;
                if (T_old <= min_temp_d) return;

                const double t_st = Kokkos::max(
                    0.0, Kokkos::min(1.0, (static_cast<double>(dbz) - strat_min_dbz_d) / strat_dbz_span_d));
                const double s_st = t_st * t_st * (3.0 - 2.0 * t_st);
                if (s_st <= 0.0) return;

                double f_z_st = 1.0;
                if (z_agl < z_ramp_d) {
                    f_z_st = (z_agl - strat_z_min_d) / Kokkos::max(1.0, z_ramp_d - strat_z_min_d);
                } else if (z_agl > z_top0_d) {
                    f_z_st = (z_top1_d - z_agl) / (z_top1_d - z_top0_d);
                }
                f_z_st = Kokkos::max(0.0, Kokkos::min(1.0, f_z_st));
                if (f_z_st <= 0.0) return;

                const double w_half_st = 0.5 * strat_w_up_zero_d;
                const double f_w_up_st = (w_c <= w_half_st)
                                             ? 1.0
                                             : Kokkos::max(0.0, Kokkos::min(1.0, (strat_w_up_zero_d - w_c) /
                                                                                 Kokkos::max(1.0e-6, w_half_st)));
                const double f_w_dn_st = Kokkos::max(
                    0.0, Kokkos::min(1.0, (w_c - w_dn_zero_d) / (w_dn_start_d - w_dn_zero_d)));
                const double f_w_st = f_w_up_st * f_w_dn_st;
                if (f_w_st <= 0.0) return;

                // Pure stratiform Houze heating (w_conv == 0 -> strictly above 0 C melting level, 0.0 K in warm air!)
                Real thp_cur_r = thp_old_r;
                if (T_old < t0_d && strat_rate_sc_d > 0.0 && cum < strat_max_cum_d) {
                    const double f_melt_st = Kokkos::min(1.0, (t0_d - T_old) * 0.5);
                    const double rem_st    = strat_max_cum_d - cum;
                    const double f_th_st   = Kokkos::max(0.0, Kokkos::min(1.0, rem_st / 0.10));
                    const double dT_st     = (strat_rate_sc_d * q_max_d) * f_t_d * (f_z_st * f_melt_st) *
                                             s_st * f_w_st * f_th_st * dt_eff_d;
                    const double dth_st    = Kokkos::min(dT_st / pi_tot, rem_st);
                    if (dth_st > 0.0) {
                        thp_cur_r             = static_cast<Real>(static_cast<double>(thp_old_r) + dth_st);
                        thp(e, k, jg, ig)     = thp_cur_r;
                        d_cum_dth(e, k, j, i) = static_cast<float>(cum + dth_st);
                    }
                }

                // Gentle phase-aware sub-saturated qv maintenance toward RH_target = 0.86 + 0.07*smoothstep(15,25)
                if (!strat_qv_cold_only_b || T_old < t0_d) {
                    const double T_post_st =
                        (static_cast<double>(thb(k, jg, ig)) + static_cast<double>(thp_cur_r)) * pi_tot;
                    const double p_pa_st   = p0_d * Kokkos::pow(pi_tot, cp_rd_d);
                    const double qsat_st   = calc_qsat_eff_dev(T_post_st, p_pa_st);
                    const double qv_cur    = Kokkos::max(0.0, static_cast<double>(qv(e, k, jg, ig)));
                    const double qv_tgt_st = (0.86 + 0.07 * s_st) * qsat_st;
                    if (qsat_st > 1.0e-9 && qv_cur < qv_tgt_st) {
                        const double w_q_st  = f_t_d * f_z_st * f_w_st * strat_qv_relax_d;
                        const double qv_next = Kokkos::min(qv_tgt_st, qv_cur + w_q_st * (qv_tgt_st - qv_cur));
                        if (qv_next > qv_cur) {
                            qv(e, k, jg, ig) = static_cast<Real>(qv_next);
                        }
                    }
                }
                return;
            }
            if (z_agl < z_min_d || z_agl >= z_top1_d) return;

            // High-CAPE guard: smoothstep(25, 38 dBZ) with weaker base rate below 35 dBZ so weak
            // initiating 25..34 dBZ cells in high-CAPE air don't detonate into spurious blowups.
            const double f_dbz_lin = Kokkos::max(
                0.0, Kokkos::min(1.0, (static_cast<double>(dbz) - min_dbz_d) / dbz_span_d));
            const double t_wk  = Kokkos::max(0.0, Kokkos::min(1.0, (static_cast<double>(dbz) - 25.0) / 13.0));
            const double s_wk  = t_wk * t_wk * (3.0 - 2.0 * t_wk);
            const double f_dbz = f_dbz_lin * (0.25 + 0.75 * s_wk);
            if (f_dbz <= 0.0) return;

            // Relaxed Houze convective/stratiform blend (25..38 dBZ) so initiating northern cells
            // below the 0 C level still build balanced warm-base + deep updrafts.
            const double w_conv = Kokkos::max(0.0, Kokkos::min(1.0, (static_cast<double>(dbz) - 25.0) / 13.0));
            const double f_melt = (T_old >= t0_d)
                                      ? w_conv
                                      : (w_conv + (1.0 - w_conv) * Kokkos::min(1.0, (t0_d - T_old) * 0.5));
            if (f_melt <= 0.0) return;

            const double xi_conv = (z_agl < z_conv_top_d)
                                       ? Kokkos::max(0.0, Kokkos::min(1.0, (z_agl - z_min_d) / (z_conv_top_d - z_min_d)))
                                       : 0.0;
            const double f_z_conv = (z_agl < z_conv_top_d) ? Kokkos::sin(pi_num_d * xi_conv) : 0.0;
            double f_z_strat = 1.0;
            if (z_agl < z_ramp_d) {
                f_z_strat = (z_agl - z_min_d) / (z_ramp_d - z_min_d);
            } else if (z_agl > z_top0_d) {
                f_z_strat = (z_top1_d - z_agl) / (z_top1_d - z_top0_d);
            }
            f_z_strat = Kokkos::max(0.0, Kokkos::min(1.0, f_z_strat));
            const double f_z = (w_conv * f_z_conv + (1.0 - w_conv) * f_z_strat) * f_melt;
            if (f_z <= 0.0) return;

            if (w_c >= w_up_zero_d || w_c <= w_dn_zero_d) return;
            const double f_w_up = Kokkos::max(
                0.0, Kokkos::min(1.0, (w_up_zero_d - w_c) / (w_up_zero_d - w_up_start_d)));
            const double f_w_dn = Kokkos::max(
                0.0, Kokkos::min(1.0, (w_c - w_dn_zero_d) / (w_dn_start_d - w_dn_zero_d)));
            const double f_w = f_w_up * f_w_dn;
            if (f_w <= 0.0) return;

            // Baroclinic-safe cumulative leg warming ceiling (never gates on raw state.theta_p!)
            const double rem = max_cum_d - cum;
            if (rem <= 0.0) return;
            const double f_th = Kokkos::max(0.0, Kokkos::min(1.0, rem / cum_taper_d));
            if (f_th <= 0.0) return;

            if (T_old <= min_temp_d) return;

            const double dT_raw  = q_max_d * f_t_d * f_z * f_dbz * f_w * f_th * dt_eff_d;
            const double dth_raw = dT_raw / pi_tot;
            const double dth     = Kokkos::min(dth_raw, rem);
            if (dth <= 0.0) return;

            const Real thp_new_r  = static_cast<Real>(static_cast<double>(thp_old_r) + dth);
            thp(e, k, jg, ig)     = thp_new_r;
            d_cum_dth(e, k, j, i) = static_cast<float>(cum + dth);

            // Companion RH-preserving qv update evaluated at stored FP32 thp_new_r (zero 60-step FP32 RH creep)
            const double T_new_stored =
                (static_cast<double>(thb(k, jg, ig)) + static_cast<double>(thp_new_r)) * pi_tot;
            const double p_pa = p0_d * Kokkos::pow(pi_tot, cp_rd_d);
            const double qsat_old = calc_qsat_eff_dev(T_old, p_pa);
            const double qsat_new = calc_qsat_eff_dev(T_new_stored, p_pa);
            const double qv_old   = Kokkos::max(0.0, static_cast<double>(qv(e, k, jg, ig)));
            if (qsat_old > 1.0e-9 && qsat_new > qsat_old && qv_old > 0.0) {
                const double qv_cap = max_rh_cap_d * qsat_new * (1.0 - 1.0e-6);
                if (qv_old < qv_cap) {
                    const double qv_iso_rh = qv_old * (qsat_new / qsat_old);
                    const double qv_new    = Kokkos::min(qv_cap, qv_iso_rh);
                    if (qv_new > qv_old) {
                        qv(e, k, jg, ig) = static_cast<Real>(qv_new);
                    }
                }
            }
        });
}

// Shared NetCDF -> ECHO interior 3D radar reflectivity binner (preserves confirmed clear air > -900 dBZ).
// Preserves prior d_out allocation when NetCDF read fails, and reuses matching (nz, ny, nx) GPU storage
// in-place (0 B extra VRAM, 0 fragmentation) across sub-hourly waypoint swaps.
bool bin_radar_dbz_to_echo_grid(const std::string& path,
                                const Grid& grid,
                                const LatentHeatingIAUConfig& cfg,
                                View3D<float>& d_out,
                                int& n_echo_out,
                                int& n_clear_out,
                                bool force_upload = false) {
    n_echo_out  = 0;
    n_clear_out = 0;
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    std::vector<float> z_vec, lat_vec, lon_vec, dbz_rad;
    int nz_r = 0, ny_r = 0, nx_r = 0;
    bool has_z = false, has_lat = false, has_lon = false, has_dbz = false;
    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) return false;
        has_z   = read_var_float_opt(ncid, "z", z_vec) ||
                  read_var_float_opt(ncid, "altitude", z_vec) ||
                  read_var_float_opt(ncid, "height", z_vec);
        has_lat = read_var_float_opt(ncid, "lat", lat_vec) ||
                  read_var_float_opt(ncid, "latitude", lat_vec);
        has_lon = read_var_float_opt(ncid, "lon", lon_vec) ||
                  read_var_float_opt(ncid, "longitude", lon_vec);
        has_dbz = read_var_3d_or_4d_last(ncid, "reflectivity", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "DBZH", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "dbz", dbz_rad, nz_r, ny_r, nx_r);
        nc_close(ncid);
    }
    if (!has_z || !has_lat || !has_lon || !has_dbz || nz_r <= 0 || ny_r <= 0 || nx_r <= 0) {
        return false;
    }

    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const double lx = nx * grid.cfg.dx, ly = ny * grid.cfg.dy;
    const size_t n_echo = static_cast<size_t>(nz) * static_cast<size_t>(ny) * static_cast<size_t>(nx);
    auto h_zs = grid.host_z_s();
    auto h_zw = grid.host_z_w();
    std::vector<float> e_dbz(n_echo, -9999.0f);

    const int nzr_eff = std::min(nz_r, static_cast<int>(z_vec.size()));
    const bool is_1d_ll = (lat_vec.size() == static_cast<size_t>(ny_r) && lon_vec.size() == static_cast<size_t>(nx_r));
    const bool is_2d_ll = (lat_vec.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r) &&
                           lon_vec.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r));

    std::vector<uint8_t> col_hit(static_cast<size_t>(ny) * static_cast<size_t>(nx), 0);
    for (int j = 0; j < ny_r; ++j) {
        for (int i = 0; i < nx_r; ++i) {
            double lat = 0.0, lon = 0.0;
            if (is_2d_ll) {
                const size_t id2r = static_cast<size_t>(j) * nx_r + i;
                lat = lat_vec[id2r]; lon = lon_vec[id2r];
            } else if (is_1d_ll) {
                lat = lat_vec[j]; lon = lon_vec[i];
            } else {
                continue;
            }
            double xc = 0.0, yc = 0.0;
            grid.proj.latlon_to_xy(lat, lon, xc, yc);
            const int ei = static_cast<int>(std::floor((xc + 0.5 * lx) / grid.cfg.dx));
            const int ej = static_cast<int>(std::floor((yc + 0.5 * ly) / grid.cfg.dy));
            if (ei < 0 || ei >= nx || ej < 0 || ej >= ny) continue;

            const double z_sfc = static_cast<double>(h_zw(0, ej + ng, ei + ng));
            for (int kr = 0; kr < nzr_eff; ++kr) {
                const float zdbz = dbz_rad[(static_cast<size_t>(kr) * ny_r + j) * nx_r + i];
                if (!std::isfinite(zdbz) || zdbz <= -900.0f || zdbz >= 900.0f) continue;
                col_hit[static_cast<size_t>(ej) * nx + ei] = 1;
                if (static_cast<double>(z_vec[kr]) < z_sfc + 10.0) continue;

                int best_k = 0;
                double best_dz = 1.0e9;
                for (int ke = 0; ke < nz; ++ke) {
                    const double dz = std::abs(static_cast<double>(h_zs(ke, ej + ng, ei + ng)) -
                                               static_cast<double>(z_vec[kr]));
                    if (dz < best_dz) { best_dz = dz; best_k = ke; }
                }
                if (best_dz > 1200.0) continue;
                const size_t eid = (static_cast<size_t>(best_k) * ny + ej) * nx + ei;
                if (zdbz > e_dbz[eid]) e_dbz[eid] = zdbz;
            }
        }
    }

    // Horizontal gap-fill for 1D ascending rectilinear MRMS grids (eliminates Swiss-cheese holes in LH-IAU)
    if (is_1d_ll && ny_r >= 2 && nx_r >= 2 &&
        lat_vec.front() < lat_vec.back() && lon_vec.front() < lon_vec.back()) {
        auto h_lat = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lat);
        auto h_lon = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
        const float dlat_max = std::abs(lat_vec[1] - lat_vec[0]) * 1.5f;
        const float dlon_max = std::abs(lon_vec[1] - lon_vec[0]) * 1.5f;
        for (int ej = 0; ej < ny; ++ej) {
            for (int ei = 0; ei < nx; ++ei) {
                const size_t cid = static_cast<size_t>(ej) * nx + ei;
                if (col_hit[cid] != 0) continue;
                const float la = static_cast<float>(h_lat(ej + ng, ei + ng));
                const float lo = static_cast<float>(h_lon(ej + ng, ei + ng));
                if (la < lat_vec.front() - dlat_max || la > lat_vec.back() + dlat_max ||
                    lo < lon_vec.front() - dlon_max || lo > lon_vec.back() + dlon_max) {
                    continue;
                }
                auto it_y = std::lower_bound(lat_vec.begin(), lat_vec.end(), la);
                int jr = static_cast<int>(it_y - lat_vec.begin());
                if (jr >= ny_r) jr = ny_r - 1;
                else if (jr > 0 && std::abs(lat_vec[jr - 1] - la) < std::abs(lat_vec[jr] - la)) --jr;

                auto it_x = std::lower_bound(lon_vec.begin(), lon_vec.end(), lo);
                int ir = static_cast<int>(it_x - lon_vec.begin());
                if (ir >= nx_r) ir = nx_r - 1;
                else if (ir > 0 && std::abs(lon_vec[ir - 1] - lo) < std::abs(lon_vec[ir] - lo)) --ir;

                const double z_sfc = static_cast<double>(h_zw(0, ej + ng, ei + ng));
                for (int kr = 0; kr < nzr_eff; ++kr) {
                    const float zdbz = dbz_rad[(static_cast<size_t>(kr) * ny_r + jr) * nx_r + ir];
                    if (!std::isfinite(zdbz) || zdbz <= -900.0f || zdbz >= 900.0f) continue;
                    col_hit[cid] = 1;
                    if (static_cast<double>(z_vec[kr]) < z_sfc + 10.0) continue;
                    int best_k = 0;
                    double best_dz = 1.0e9;
                    for (int ke = 0; ke < nz; ++ke) {
                        const double dz = std::abs(static_cast<double>(h_zs(ke, ej + ng, ei + ng)) -
                                                   static_cast<double>(z_vec[kr]));
                        if (dz < best_dz) { best_dz = dz; best_k = ke; }
                    }
                    if (best_dz > 1200.0) continue;
                    const size_t eid = (static_cast<size_t>(best_k) * ny + ej) * nx + ei;
                    if (zdbz > e_dbz[eid]) e_dbz[eid] = zdbz;
                }
            }
        }
    }

    // Vertically interpolate sparse MRMS levels onto ALL interior ECHO k levels (linear in dBZ;
    // preserves clear-air -99 outside echo so LH-IAU heats full storm columns, not thin pancake layers)
    {
        std::vector<int> hit_k;
        hit_k.reserve(static_cast<size_t>(nz));
        for (int ej = 0; ej < ny; ++ej) {
            const int gj = ej + ng;
            for (int ei = 0; ei < nx; ++ei) {
                if (col_hit[static_cast<size_t>(ej) * nx + ei] == 0) continue;
                const int gi = ei + ng;
                hit_k.clear();
                for (int ke = 0; ke < nz; ++ke) {
                    const size_t eid = (static_cast<size_t>(ke) * ny + ej) * nx + ei;
                    if (e_dbz[eid] > -900.0f && e_dbz[eid] < 900.0f) {
                        hit_k.push_back(ke);
                    }
                }
                if (hit_k.size() < 2u) continue;
                for (size_t idx = 0; idx + 1u < hit_k.size(); ++idx) {
                    const int ka = hit_k[idx];
                    const int kb = hit_k[idx + 1u];
                    if (kb <= ka + 1) continue;
                    const double za = static_cast<double>(h_zs(ka, gj, gi));
                    const double zb = static_cast<double>(h_zs(kb, gj, gi));
                    const double dz_ab = zb - za;
                    if (dz_ab <= 1.0 || dz_ab > 3500.0) continue;
                    const float va = e_dbz[(static_cast<size_t>(ka) * ny + ej) * nx + ei];
                    const float vb = e_dbz[(static_cast<size_t>(kb) * ny + ej) * nx + ei];
                    const bool echo_a = (va > -50.0f);
                    const bool echo_b = (vb > -50.0f);
                    for (int km = ka + 1; km < kb; ++km) {
                        const size_t eidm = (static_cast<size_t>(km) * ny + ej) * nx + ei;
                        if (echo_a && echo_b) {
                            const double zm = static_cast<double>(h_zs(km, gj, gi));
                            const float frac = static_cast<float>(std::max(0.0, std::min(1.0, (zm - za) / dz_ab)));
                            e_dbz[eidm] = (1.0f - frac) * va + frac * vb;
                        } else {
                            e_dbz[eidm] = -99.0f;
                        }
                    }
                }
            }
        }
    }

    const float min_echo_f = static_cast<float>(
        cfg.enable_stratiform_maint ? std::min(cfg.min_dbz, cfg.strat_min_dbz) : cfg.min_dbz);
    const float max_clr_f  = static_cast<float>(cfg.clear_air_obs_max_dbz);
    for (size_t idx = 0; idx < n_echo; ++idx) {
        if (e_dbz[idx] >= min_echo_f) ++n_echo_out;
        else if (e_dbz[idx] > -900.0f && e_dbz[idx] < max_clr_f) ++n_clear_out;
    }
    if (!force_upload && n_echo_out <= 0 && (!cfg.enable_clear_air_suppress || n_clear_out <= 0)) {
        d_out = View3D<float>();
        return true;
    }

    if (d_out.extent_int(0) != nz || d_out.extent_int(1) != ny || d_out.extent_int(2) != nx) {
        d_out = View3D<float>("lh_iau.dbz", nz, ny, nx);
    }
    auto h_dbz = Kokkos::create_mirror_view(d_out);
    if (h_dbz.span_is_contiguous()) {
        std::memcpy(h_dbz.data(), e_dbz.data(), n_echo * sizeof(float));
    } else {
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    h_dbz(k, j, i) = e_dbz[(static_cast<size_t>(k) * ny + j) * nx + i];
    }
    Kokkos::deep_copy(d_out, h_dbz);
    return true;
#else
    (void)path; (void)grid; (void)cfg; (void)d_out; (void)force_upload;
    return false;
#endif
}

}  // namespace

bool RadarLatentHeatingIAU::init(const std::string& path,
                                 const Grid& grid,
                                 const LatentHeatingIAUConfig& cfg) {
    active_ = false;
    n_echo_cells_ = 0;
    d_dbz_ = View3D<float>();
    d_dbz_end_ = View3D<float>();
    d_cum_dth_ = View4D<float>();
    waypoints_.clear();
    wp_prev_idx_ = 0;
    wp_next_idx_ = 0;
    n_swaps_ = 0;
    cfg_ = cfg;
    // Hard safety cap: never heat stationary radar coordinates for > 60 min
    cfg_.duration_s = std::max(0.0, std::min(3600.0, cfg.duration_s));
    if (cfg_.duration_s <= 0.0) return false;

    int n_clear = 0;
    if (!bin_radar_dbz_to_echo_grid(path, grid, cfg_, d_dbz_, n_echo_cells_, n_clear)) {
        return false;
    }
    if (d_dbz_.size() == 0) {
        return true;
    }
    d_cum_dth_ = View4D<float>("lh_iau.cum_dth", std::max(1, grid.cfg.n_ens),
                               grid.cfg.nz, grid.cfg.ny, grid.cfg.nx);
    Kokkos::deep_copy(d_cum_dth_, 0.0f);
    active_ = true;
    return true;
}

bool RadarLatentHeatingIAU::set_end_reflectivity(const std::string& path, const Grid& grid) {
    if (!active_) return false;
    int n_echo_e = 0, n_clear_e = 0;
    return bin_radar_dbz_to_echo_grid(path, grid, cfg_, d_dbz_end_, n_echo_e, n_clear_e);
}

bool RadarLatentHeatingIAU::init_waypoints(const std::vector<std::pair<double, std::string>>& waypoints_s,
                                           const Grid& grid,
                                           const LatentHeatingIAUConfig& cfg) {
    active_ = false;
    n_echo_cells_ = 0;
    d_dbz_ = View3D<float>();
    d_dbz_end_ = View3D<float>();
    d_cum_dth_ = View4D<float>();
    waypoints_.clear();
    wp_prev_idx_ = 0;
    wp_next_idx_ = 0;
    n_swaps_ = 0;
    cfg_ = cfg;
    cfg_.duration_s = std::max(0.0, std::min(3600.0, cfg.duration_s));
    if (cfg_.duration_s <= 0.0) return false;

    std::vector<std::pair<double, std::string>> cleaned;
    cleaned.reserve(waypoints_s.size());
    for (const auto& wp : waypoints_s) {
        if (!wp.second.empty() && std::isfinite(wp.first) && wp.first >= 0.0) {
            cleaned.push_back(wp);
        }
    }
    if (cleaned.empty()) return false;

    std::stable_sort(cleaned.begin(), cleaned.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::pair<double, std::string>> dedup;
    dedup.reserve(cleaned.size());
    for (const auto& wp : cleaned) {
        if (dedup.empty() || (wp.first - dedup.back().first) > 1.0e-6) {
            dedup.push_back(wp);
        }
    }
    if (dedup.size() == 1u) {
        return init(dedup[0].second, grid, cfg);
    }

    waypoints_ = std::move(dedup);
    bool found0 = false;
    for (size_t i = 0; i < waypoints_.size(); ++i) {
        int n_e = 0, n_c = 0;
        if (bin_radar_dbz_to_echo_grid(waypoints_[i].second, grid, cfg_, d_dbz_, n_e, n_c, /*force_upload=*/true)) {
            wp_prev_idx_ = i;
            n_echo_cells_ = n_e;
            found0 = true;
            break;
        }
    }
    if (!found0) {
        waypoints_.clear();
        return false;
    }

    wp_next_idx_ = wp_prev_idx_;
    for (size_t j = wp_prev_idx_ + 1u; j < waypoints_.size(); ++j) {
        int n_e = 0, n_c = 0;
        if (bin_radar_dbz_to_echo_grid(waypoints_[j].second, grid, cfg_, d_dbz_end_, n_e, n_c, /*force_upload=*/true)) {
            wp_next_idx_ = j;
            n_echo_cells_ = std::max(n_echo_cells_, n_e);
            break;
        }
    }

    d_cum_dth_ = View4D<float>("lh_iau.cum_dth", std::max(1, grid.cfg.n_ens),
                               grid.cfg.nz, grid.cfg.ny, grid.cfg.nx);
    Kokkos::deep_copy(d_cum_dth_, 0.0f);
    active_ = true;
    return true;
}

bool RadarLatentHeatingIAU::apply_step(double sim_time_s,
                                       double dt,
                                       const Grid& grid,
                                       const ReferenceState& ref,
                                       State& state) {
    if (!active_ || dt <= 0.0 || cfg_.duration_s <= 0.0 || sim_time_s >= cfg_.duration_s) {
        return false;
    }
    const double t0 = std::max(0.0, sim_time_s);
    const double dt_eff = std::min(dt, cfg_.duration_s - t0);
    if (dt_eff <= 0.0) return false;

    // Temporal Tukey taper (15% cosine ramp-in / 15% cosine ramp-out) over heating window duration_s
    const double t_mid = t0 + 0.5 * dt_eff;
    const double tau   = std::max(0.0, std::min(1.0, t_mid / cfg_.duration_s));
    const double tf    = std::max(0.0, std::min(0.49, cfg_.tukey_frac));
    constexpr double kPi = 3.14159265358979323846;
    double f_t = 1.0;
    if (cfg_.decay_from_t0) {
        // Strictly causal linear ramp-down 1 -> 0 over [0, duration_s] (HRRR DFI-TTEN)
        f_t = 1.0 - tau;
    } else if (tf > 0.0 && tau < tf) {
        f_t = 0.5 * (1.0 - std::cos(kPi * tau / tf));
    } else if (tf > 0.0 && tau > 1.0 - tf) {
        f_t = 0.5 * (1.0 - std::cos(kPi * (1.0 - tau) / tf));
    }
    if (f_t <= 1.0e-12) return false;

    double frac_t = 0.0;
    if (waypoints_.empty()) {
        // Legacy 1-file / 2-file mode (0-ULP identical)
        const double end_span_s = (cfg_.end_time_s > 0.0) ? cfg_.end_time_s : cfg_.duration_s;
        frac_t = std::max(0.0, std::min(1.0, t_mid / end_span_s));
    } else {
        // Streaming 2-slice in-place waypoint handoff (0 B extra GPU VRAM, 0 kernel changes)
        if (wp_next_idx_ > wp_prev_idx_ &&
            t_mid > waypoints_[wp_next_idx_].first &&
            wp_next_idx_ + 1u < waypoints_.size()) {
            size_t k_target = wp_next_idx_;
            while (k_target + 1u < waypoints_.size() && waypoints_[k_target + 1u].first <= t_mid) {
                ++k_target;
            }
            if (k_target + 1u >= waypoints_.size() && waypoints_.size() >= 2u) {
                k_target = waypoints_.size() - 2u;
            }

            Kokkos::fence("lh_iau.wp_swap");
            if (k_target == wp_next_idx_) {
                // O(1) sequential 1-step handoff: swap existing GPU buffers and overwrite d_dbz_end_ in-place
                std::swap(d_dbz_, d_dbz_end_);
                wp_prev_idx_ = wp_next_idx_;
                bool loaded_next = false;
                for (size_t j = wp_prev_idx_ + 1u; j < waypoints_.size(); ++j) {
                    int n_e = 0, n_c = 0;
                    if (bin_radar_dbz_to_echo_grid(waypoints_[j].second, grid, cfg_, d_dbz_end_, n_e, n_c, /*force_upload=*/true)) {
                        wp_next_idx_ = j;
                        n_echo_cells_ = std::max(n_echo_cells_, n_e);
                        loaded_next = true;
                        break;
                    }
                }
                ++n_swaps_;
                if (!loaded_next) {
                    d_dbz_end_ = View3D<float>();
                    wp_next_idx_ = wp_prev_idx_;
                }
            } else {
                // Jump-ahead bracket reload in-place
                size_t loaded_prev = wp_next_idx_;
                bool found_prev = false;
                for (size_t k = k_target; k > wp_next_idx_; --k) {
                    int n_e = 0, n_c = 0;
                    if (bin_radar_dbz_to_echo_grid(waypoints_[k].second, grid, cfg_, d_dbz_, n_e, n_c, /*force_upload=*/true)) {
                        loaded_prev = k;
                        n_echo_cells_ = std::max(n_echo_cells_, n_e);
                        found_prev = true;
                        break;
                    }
                }
                if (!found_prev) {
                    std::swap(d_dbz_, d_dbz_end_);
                    loaded_prev = wp_next_idx_;
                }
                wp_prev_idx_ = loaded_prev;
                bool loaded_next = false;
                for (size_t j = wp_prev_idx_ + 1u; j < waypoints_.size(); ++j) {
                    int n_e = 0, n_c = 0;
                    if (bin_radar_dbz_to_echo_grid(waypoints_[j].second, grid, cfg_, d_dbz_end_, n_e, n_c, /*force_upload=*/true)) {
                        wp_next_idx_ = j;
                        n_echo_cells_ = std::max(n_echo_cells_, n_e);
                        loaded_next = true;
                        break;
                    }
                }
                ++n_swaps_;
                if (!loaded_next) {
                    d_dbz_end_ = View3D<float>();
                    wp_next_idx_ = wp_prev_idx_;
                }
            }
        }
        if (wp_next_idx_ > wp_prev_idx_) {
            const double ta = waypoints_[wp_prev_idx_].first;
            const double tb = waypoints_[wp_next_idx_].first;
            frac_t = (tb > ta + 1.0e-9) ? std::max(0.0, std::min(1.0, (t_mid - ta) / (tb - ta))) : 1.0;
        } else {
            frac_t = 0.0;
        }
    }

    const int ne = state.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    if (d_cum_dth_.extent_int(0) != ne || d_cum_dth_.extent_int(1) != nz ||
        d_cum_dth_.extent_int(2) != ny || d_cum_dth_.extent_int(3) != nx) {
        d_cum_dth_ = View4D<float>("lh_iau.cum_dth", ne, nz, ny, nx);
        Kokkos::deep_copy(d_cum_dth_, 0.0f);
    }

    lh_iau_apply_kernel_gpu(grid, ref, d_dbz_, d_dbz_end_, d_cum_dth_, cfg_, f_t, frac_t, dt_eff, state);
    bc::fill_scalar_halos(state.theta_p, grid.cfg);
    bc::fill_scalar_halos(state.qv, grid.cfg);
    return true;
}


}  // namespace echo::io
