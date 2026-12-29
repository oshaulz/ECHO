#include "ensemble/diagnostics.hpp"
#include "io/ensemble_products.hpp"
#include "physics/microphysics/p3.hpp"
#include "physics/microphysics/p3_column.hpp"
#include <cmath>
#include <vector>

namespace echo::ensemble {

namespace {

constexpr int MAX_NZ_DIAG = 128;

// Smooth C^1 moist-condensate gate for 2-5 km & 0-3 km Updraft Helicity (MXUPHL):
// Zeroes dry terrain / warm-lake rotors (q_cond_col_max <= 1e-5 kg/kg -> 0) while preserving
// 100% of moist convective updrafts (LP & classic supercells, q_cond_col_max >= 4e-5 kg/kg -> 1).
ECHO_INLINE Real moist_uh_gate_smoothstep(Real q_cond_col_max) {
    const Real t = Kokkos::max(Real(0.0),
                               Kokkos::min(Real(1.0),
                                           (q_cond_col_max - Real(1.0e-5)) / Real(3.0e-5)));
    return t * t * (Real(3.0) - Real(2.0) * t);
}

// Shared P3 rime density, prognostic hail sizing (2M or W3.3A 3M) & McCaul (2009) lightning flux accumulator
ECHO_INLINE void accum_p3_ice_hazards(Real qi_k, Real qir_k, Real bir_k, Real ni_k,
                                      Real rho_k, Real dzk, Real zk, Real T_k, Real wk,
                                      Real& rho_eff_weighted, Real& qi_weight_sum,
                                      Real& iwp_rime, Real& w_qir_flux_m15,
                                      Real& max_hail_aloft_mm,
                                      bool use_3mom = false, Real zi_k = Real(0.0)) {
    if (qi_k <= Real(1.0e-7)) return;
    const Real fr = qir_k / qi_k;
    const Real rho_r = (bir_k > Real(1.0e-15) && qir_k > Real(1.0e-9))
                           ? Kokkos::max(Real(50.0), Kokkos::min(Real(900.0), qir_k / bir_k))
                           : Real(300.0);
    const Real rho_eff = (Real(1.0) - fr) * Real(100.0) + fr * rho_r;
    if (zk < Real(4000.0)) {
        rho_eff_weighted += qi_k * rho_eff;
        qi_weight_sum += qi_k;
    }
    iwp_rime += rho_k * qir_k * dzk;
    if (T_k >= Real(250.0) && T_k <= Real(266.0) && wk > Real(0.0)) {
        const Real flux = wk * rho_k * qir_k;
        if (flux > w_qir_flux_m15) w_qir_flux_m15 = flux;
    }
    if (qir_k > Real(1.0e-4) && rho_r > Real(400.0)) {
        Real d_mm = Real(0.0);
        if (use_3mom) {
            d_mm = microphysics::compute_p3_hail_diam_3mom_mm(rho_k, qi_k, qir_k, bir_k, ni_k, zi_k);
        } else {
            const Real m_stone = qir_k / Kokkos::max(Real(10.0), ni_k);
            const Real d_p3_mm = Real(6500.0) * Kokkos::cbrt(Real(6.0) * m_stone / (static_cast<Real>(phys::pi_num) * rho_r));
            const Real lam_h = Kokkos::pow(static_cast<Real>(phys::pi_num) * rho_r * Real(4.0e4) /
                                           Kokkos::max(Real(1.0e-6), rho_k * qir_k), Real(0.25));
            const Real d_dsd_mm = Real(13000.0) / Kokkos::max(Real(100.0), lam_h);
            d_mm = Kokkos::min(Real(95.0), Kokkos::max(d_p3_mm, d_dsd_mm) * Kokkos::sqrt(rho_r / Real(900.0)));
        }
        if (d_mm > max_hail_aloft_mm) max_hail_aloft_mm = d_mm;
    }
}

// Pseudoadiabatic parcel lift returning CAPE [J/kg], CIN [J/kg] (<=0), and LCL height [m AGL]
ECHO_INLINE void lift_parcel_cape_cin(int nz, Real th_p0, Real qv_p0, Real T_p0, Real p_p0,
                                      const Real* z_agl, const Real* dz_c, const Real* pi_c,
                                      const Real* p_c, const Real* thv_env,
                                      Real& cape_out, Real& cin_out, Real& lcl_out) {
    constexpr Real g_r  = static_cast<Real>(phys::g);
    constexpr Real cp_r = static_cast<Real>(phys::cp);
    constexpr Real lv_r = static_cast<Real>(phys::Lv);
    constexpr Real rv_r = static_cast<Real>(phys::Rv);

    // Exact Bolton (1980) LCL temperature & height estimate (clamped against non-positive T or denom)
    Real T_safe = Kokkos::max(Real(120.0), T_p0);
    Real e_pa = qv_p0 * p_p0 / (static_cast<Real>(phys::eps_v) + qv_p0);
    Real es_0 = microphysics::esat_liquid(T_safe);
    Real rh_0 = Kokkos::max(Real(0.02), Kokkos::min(Real(1.0), e_pa / Kokkos::max(Real(1.0), es_0)));
    Real lcl_denom = Kokkos::max(
        Real(1.0),
        Real(3.5) * Kokkos::log(T_safe) - Kokkos::log(Kokkos::max(Real(0.1), e_pa * Real(0.01))) - Real(4.805));
    Real t_lcl = Real(55.0) + Real(2840.0) / lcl_denom;
    // Fallback / guard via Espy relation ~125 m per K dewpoint depression
    Real lcl_z = Kokkos::max(Real(0.0), (T_safe - Kokkos::min(T_safe, t_lcl)) * (cp_r / g_r));
    if (rh_0 > Real(0.995)) lcl_z = Real(0.0);
    lcl_out = Kokkos::min(Real(5000.0), lcl_z);

    Real th_par = th_p0;
    Real qv_par = qv_p0;
    Real best_cape = Real(0.0);
    Real best_cin  = Real(0.0);
    Real cur_cape  = Real(0.0);
    Real cur_lfc_cin = Real(0.0);
    Real neg_cum   = Real(0.0);
    bool in_pos    = false;

    for (int k = 1; k < nz; ++k) {
        Real pi_k = pi_c[k];
        // 2-iteration pseudoadiabatic saturation adjustment (accurate across thick upper levels)
        for (int iter = 0; iter < 2; ++iter) {
            Real T_par = th_par * pi_k;
            Real es = microphysics::esat_liquid(T_par);
            Real qs = microphysics::qsat_from_es(es, p_c[k]);
            if (qv_par > qs) {
                Real dqs_dT = qs * lv_r / (rv_r * T_par * T_par);
                Real dq = (qv_par - qs) / (Real(1.0) + (lv_r / cp_r) * dqs_dT);
                qv_par -= dq;
                th_par += (lv_r / (cp_r * pi_k)) * dq;
            }
        }
        Real thv_par = th_par * (Real(1.0) + static_cast<Real>(phys::rv_rd_m1) * qv_par);
        Real buoy = g_r * ((thv_par - thv_env[k]) / thv_env[k]) * dz_c[k];
        if (buoy > Real(0.0)) {
            // Primary-LFC state machine: snapshot cumulative negative buoyancy at the base of
            // each contiguous tropospheric positive-buoyancy layer, selecting the layer with
            // maximum CAPE so shallow k=1 superadiabatic blips never erase an elevated cap.
            if (!in_pos) {
                if (z_agl[k] < Real(12000.0)) {
                    cur_lfc_cin = neg_cum;
                    cur_cape = Real(0.0);
                    in_pos = true;
                }
            }
            if (in_pos) {
                cur_cape += buoy;
                if (cur_cape > best_cape) {
                    best_cape = cur_cape;
                    best_cin  = cur_lfc_cin;
                }
            }
        } else {
            in_pos = false;
            neg_cum += buoy;
        }
    }

    cape_out = best_cape;
    cin_out  = best_cin;
}

// Templatized column diagnostic kernel (<64> for nz<=64 cuts local stack 4,096 -> 1,536 B/thread!)
template <int MAX_K>
void compute_convective_diagnostics_impl(const Grid& grid, const ReferenceState& ref,
                                         const State& state, EnsembleDiagnostics& out) {
    constexpr int MAX_SRH_K = MAX_K / 2;
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const Real inv_dx = static_cast<Real>(1.0 / grid.cfg.dx);
    const Real inv_dy = static_cast<Real>(1.0 / grid.cfg.dy);
    const bool has_y = (ny > 1);

    auto u   = state.u;
    auto v   = state.v;
    auto w   = state.w;
    auto thp = state.theta_p;
    auto pip = state.pi_p;
    auto qv  = state.qv;
    auto qc  = state.qc;
    auto qr  = state.qr;
    auto nr  = state.nr;
    auto qi  = state.qi;
    auto qir = state.qir;
    auto bir = state.bir;
    auto ni  = state.ni;
    const bool has_2cat      = state.has_p3_2cat();
    const bool has_3mom      = state.has_p3_3mom();
    const bool has_3mom_cat2 = has_2cat && state.has_p3_3mom_cat2();
    auto qi2  = state.qi2;
    auto qir2 = state.qir2;
    auto bir2 = state.bir2;
    auto ni2  = state.ni2;
    auto zi1  = state.zi1;
    auto zi2  = state.zi2;
    auto tke = state.tke;
    auto u10 = state.sfc.u10m;
    auto v10 = state.sfc.v10m;
    auto t2m = state.sfc.t2m;
    auto pblh = state.sfc.pblh;
    auto hfx  = state.sfc.hfx;

    auto th_bar  = ref.theta_bar;
    auto pi_bar  = ref.pi_bar;
    auto rho_bar = ref.rho_bar;
    auto z_s     = grid.z_s;
    auto z_w     = grid.z_w;
    auto dz_s    = grid.dz_s;
    auto msf     = grid.msf;

    auto dbz_out   = out.dbz_comp;
    auto dbz1k_out = out.dbz_1km;
    auto uh25_out  = out.uh_2_5;
    auto uh03_out  = out.uh_0_3;
    auto cape_out  = out.cape;
    auto cin_out   = out.sbcin;
    auto mlc_out   = out.mlcape;
    auto lcl_out   = out.lcl_m;
    auto pwat_out  = out.pwat_mm;
    auto srh1_out  = out.srh_0_1;
    auto srh3_out  = out.srh_0_3;
    auto shr6_out  = out.shear_0_6;
    auto stp_out   = out.stp;
    auto gust_out  = out.gust_10m;
    auto hail_out  = out.hail_diam_mm;
    auto hke_out   = out.hail_ke;
    auto ltng_out  = out.lightning_rate;
    auto slr_out   = out.slr;
    auto ptype_out = out.ptype;

    constexpr Real p0_r  = static_cast<Real>(phys::p0);
    constexpr Real rd_r  = static_cast<Real>(phys::Rd);
    constexpr Real t0_r  = static_cast<Real>(phys::T0);
    const Real rv_rd_r   = static_cast<Real>(phys::Rv / phys::Rd);

    Kokkos::parallel_for(
        "diag.severe_winter_column",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            Real z_sfc = z_w(0, j, i);

            Real z_agl[MAX_K];
            Real dz_c[MAX_K];
            Real pi_c[MAX_K];
            Real p_c[MAX_K];
            Real thv_env[MAX_K];
            Real u_srh[MAX_SRH_K];
            Real v_srh[MAX_SRH_K];

            Real max_dbz = Real(-30.0);
            Real dbz_1km_val = Real(-30.0);
            Real best_1km_dist = Real(1.0e9);
            Real uh25_sum = Real(0.0);
            Real uh03_sum = Real(0.0);
            Real q_cond_col_max = Real(0.0);
            Real pwat_sum = Real(0.0);
            Real t_max_col = Real(220.0);
            Real rho_eff_weighted = Real(0.0);
            Real qi_weight_sum = Real(0.0);
            Real T0_k = Real(273.15);
            int  k_top5 = 0;

            // Mixed-layer (0-1 km) parcel averages
            Real ml_th_sum = Real(0.0), ml_qv_sum = Real(0.0), ml_dz_sum = Real(0.0);

            // On-the-fly Bunkers (2000) mean/low/upper wind accumulators (eliminates full-nz u_c/v_c!)
            Real u_mean = Real(0.0), v_mean = Real(0.0);
            Real u_low  = Real(0.0), v_low  = Real(0.0);
            Real u_hi   = Real(0.0), v_hi   = Real(0.0);
            Real u0_k   = Real(0.0), v0_k   = Real(0.0);
            Real u_last = Real(0.0), v_last = Real(0.0);
            int  n_mean = 0, n_low = 0, n_hi = 0;

            // P3 hail & McCaul lightning accumulators
            Real max_hail_aloft_mm = Real(0.0);
            Real warm_melt_deg_m   = Real(0.0);
            Real iwp_rime = Real(0.0);
            Real w_qir_flux_m15 = Real(0.0);

            // PBL & downdraft gust tracking
            Real max_pbl_spd = Real(0.0);
            Real max_low_spd = Real(0.0);
            Real max_low_dn  = Real(0.0);
            Real max_low_tke = Real(0.0);
            Real h_pbl = Kokkos::max(Real(20.0), pblh(e, j, i));
            Real z_tke_cap = Kokkos::min(Real(500.0), h_pbl);
            bool has_low_precip = false;

            for (int k = 0; k < nz; ++k) {
                Real zk = z_s(k, j, i) - z_sfc;
                Real dzk = dz_s(k, j, i);
                Real rho_k = rho_bar(k, j, i);
                Real pi_k = Kokkos::max(Real(0.05), pi_bar(k, j, i) + pip(e, k, j, i));
                Real p_k  = p0_r * pi_k * pi_k * pi_k * Kokkos::sqrt(pi_k);
                Real th_k = th_bar(k, j, i) + thp(e, k, j, i);
                Real T_k  = th_k * pi_k;
                Real qv_k = Kokkos::max(Real(0.0), qv(e, k, j, i));
                Real uk   = Real(0.5) * (u(e, k, j, i) + u(e, k, j, i + 1));
                Real vk   = has_y ? Real(0.5) * (v(e, k, j, i) + v(e, k, j + 1, i)) : Real(0.0);
                Real wk   = Real(0.5) * (w(e, k, j, i) + w(e, k + 1, j, i));

                z_agl[k]   = zk;
                dz_c[k]    = dzk;
                pi_c[k]    = pi_k;
                p_c[k]     = p_k;
                thv_env[k] = th_k * (Real(1.0) + static_cast<Real>(phys::rv_rd_m1) * qv_k);
                if (k == 0) { T0_k = T_k; u0_k = uk; v0_k = vk; }
                u_last = uk; v_last = vk;
                if (zk <= Real(5500.0)) k_top5 = k;

                if (has_y) {
                    if (k < MAX_SRH_K) { u_srh[k] = uk; v_srh[k] = vk; }
                    if (zk <= Real(6000.0)) { u_mean += uk; v_mean += vk; ++n_mean; }
                    if (zk <= Real(500.0))  { u_low  += uk; v_low  += vk; ++n_low; }
                    if (zk >= Real(5000.0) && zk <= Real(6500.0)) { u_hi += uk; v_hi += vk; ++n_hi; }
                }

                const Real rho_d_k = p_k / (rd_r * Kokkos::max(Real(100.0), T_k) *
                                            (Real(1.0) + rv_rd_r * qv_k));
                pwat_sum += rho_d_k * qv_k * dzk;  // kg m^-2 == mm (exact dry-air density * mixing ratio)
                if (zk < Real(5000.0) && T_k > t_max_col) t_max_col = T_k;
                if (zk <= Real(1000.0)) {
                    ml_th_sum += th_k * dzk;
                    ml_qv_sum += qv_k * dzk;
                    ml_dz_sum += dzk;
                }

                // Gust contributors in PBL & low-level downdrafts
                Real spd_k = Kokkos::sqrt(uk * uk + vk * vk);
                if (zk <= h_pbl && spd_k > max_pbl_spd) max_pbl_spd = spd_k;
                if (zk <= Real(1500.0) && spd_k > max_low_spd) max_low_spd = spd_k;
                if (zk <= Real(2500.0) && -wk > max_low_dn) max_low_dn = -wk;
                if (zk <= z_tke_cap && tke(e, k, j, i) > max_low_tke) max_low_tke = tke(e, k, j, i);

                // 1. Composite & 1 km AGL P3 Reflectivity (2M or W3.3A 3M + wet-hail dielectric)
                Real qc_k  = Kokkos::max(Real(0.0), static_cast<Real>(qc(e, k, j, i)));
                Real qr_k  = Kokkos::max(Real(0.0), static_cast<Real>(qr(e, k, j, i)));
                Real qi_k  = Kokkos::max(Real(0.0), static_cast<Real>(qi(e, k, j, i)));
                Real qir_k = Kokkos::min(qi_k, Kokkos::max(Real(0.0), static_cast<Real>(qir(e, k, j, i))));
                Real bir_k = Kokkos::max(Real(0.0), static_cast<Real>(bir(e, k, j, i)));
                Real ni_k  = Kokkos::max(Real(0.0), static_cast<Real>(ni(e, k, j, i)));
                Real zi1_k = has_3mom ? Kokkos::max(Real(0.0), static_cast<Real>(zi1(e, k, j, i))) : Real(0.0);
                Real qi2_k = Real(0.0), qir2_k = Real(0.0), bir2_k = Real(0.0), ni2_k = Real(0.0), zi2_k = Real(0.0);
                if (has_2cat) {
                    qi2_k  = Kokkos::max(Real(0.0), static_cast<Real>(qi2(e, k, j, i)));
                    qir2_k = Kokkos::min(qi2_k, Kokkos::max(Real(0.0), static_cast<Real>(qir2(e, k, j, i))));
                    bir2_k = Kokkos::max(Real(0.0), static_cast<Real>(bir2(e, k, j, i)));
                    ni2_k  = Kokkos::max(Real(0.0), static_cast<Real>(ni2(e, k, j, i)));
                    if (has_3mom_cat2) zi2_k = Kokkos::max(Real(0.0), static_cast<Real>(zi2(e, k, j, i)));
                }
                const Real q_cond_k = qc_k + qr_k + qi_k + qi2_k;
                if (zk >= Real(1000.0) && zk <= Real(7000.0) && q_cond_k > q_cond_col_max) {
                    q_cond_col_max = q_cond_k;
                }

                if (zk < Real(2000.0) && (qr_k + qi_k + qi2_k > Real(1.0e-6))) has_low_precip = true;

                const Real q_liq_k = qc_k + qr_k;
                Real dbz_k = Real(-30.0);
                if (has_3mom) {
                    double ze_mm6 = compute_p3_rain_ze_mm6_m3(rho_k, qr_k, static_cast<Real>(nr(e, k, j, i))) +
                                    microphysics::compute_p3_ice_ze_3mom_mm6_m3(rho_k, qi_k, qir_k, bir_k, ni_k, zi1_k, T_k, q_liq_k);
                    if (has_2cat) {
                        ze_mm6 += has_3mom_cat2
                                      ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(rho_k, qi2_k, qir2_k, bir2_k, ni2_k, zi2_k, T_k, q_liq_k)
                                      : compute_p3_ice_ze_mm6_m3(rho_k, qi2_k, qir2_k, bir2_k, ni2_k, T_k, q_liq_k);
                    }
                    if (ze_mm6 > 1.0e-3) dbz_k = static_cast<Real>(10.0 * Kokkos::log10(ze_mm6));
                } else {
                    dbz_k = has_2cat
                                ? compute_p3_reflectivity_dbz(rho_k, qr_k, static_cast<Real>(nr(e, k, j, i)),
                                                              qi_k, qir_k, bir_k, ni_k,
                                                              qi2_k, qir2_k, bir2_k, ni2_k, T_k, q_liq_k)
                                : compute_p3_reflectivity_dbz(rho_k, qr_k, static_cast<Real>(nr(e, k, j, i)),
                                                              qi_k, qir_k, bir_k, ni_k, T_k, q_liq_k);
                }
                if (dbz_k > max_dbz) max_dbz = dbz_k;
                Real d1k = Kokkos::abs(zk - Real(1000.0));
                if (d1k < best_1km_dist) {
                    best_1km_dist = d1k;
                    dbz_1km_val = dbz_k;
                }

                // 2. Two-layer Updraft Helicity (0-3 km & 2-5 km) with exact map-scale factor
                if (has_y && wk > Real(0.0) && zk <= Real(5000.0)) {
                    Real dv_dx = Real(0.25) * ((v(e, k, j, i + 1) + v(e, k, j + 1, i + 1)) -
                                               (v(e, k, j, i - 1) + v(e, k, j + 1, i - 1))) * inv_dx;
                    Real du_dy = Real(0.25) * ((u(e, k, j + 1, i) + u(e, k, j + 1, i + 1)) -
                                               (u(e, k, j - 1, i) + u(e, k, j - 1, i + 1))) * inv_dy;
                    Real uh_k = wk * msf(j, i) * (dv_dx - du_dy) * dzk;
                    if (zk >= Real(2000.0)) uh25_sum += uh_k;
                    if (zk <= Real(3000.0)) uh03_sum += uh_k;
                }

                // 3. P3 Rime Density, Prognostic Hail Sizing & McCaul (2009) Lightning Flux
                if (T_k > t0_r && zk < Real(5500.0)) {
                    warm_melt_deg_m += (T_k - t0_r) * dzk;
                }
                accum_p3_ice_hazards(qi_k, qir_k, bir_k, ni_k, rho_k, dzk, zk, T_k, wk,
                                     rho_eff_weighted, qi_weight_sum, iwp_rime, w_qir_flux_m15,
                                     max_hail_aloft_mm, has_3mom, zi1_k);
                if (has_2cat) {
                    accum_p3_ice_hazards(qi2_k, qir2_k, bir2_k, ni2_k, rho_k, dzk, zk, T_k, wk,
                                         rho_eff_weighted, qi_weight_sum, iwp_rime, w_qir_flux_m15,
                                         max_hail_aloft_mm, has_3mom_cat2, zi2_k);
                }
            }

            // 4. Surface-Based & Mixed-Layer CAPE / CIN / LCL
            Real sb_cape = Real(0.0), sb_cin = Real(0.0), sb_lcl = Real(0.0);
            lift_parcel_cape_cin(nz, th_bar(0, j, i) + thp(e, 0, j, i),
                                 Kokkos::max(Real(0.0), qv(e, 0, j, i)), T0_k, p_c[0],
                                 z_agl, dz_c, pi_c, p_c, thv_env, sb_cape, sb_cin, sb_lcl);

            Real ml_cape = sb_cape, ml_cin = sb_cin, ml_lcl = sb_lcl;
            if (ml_dz_sum > Real(1.0)) {
                Real th_ml = ml_th_sum / ml_dz_sum;
                Real qv_ml = ml_qv_sum / ml_dz_sum;
                lift_parcel_cape_cin(nz, th_ml, qv_ml, th_ml * pi_c[0], p_c[0],
                                     z_agl, dz_c, pi_c, p_c, thv_env, ml_cape, ml_cin, ml_lcl);
            }

            // 5. Bunkers Right-Mover SRH (0-1 & 0-3 km), 0-6 km Shear & Significant Tornado Parameter (STP)
            Real srh1 = Real(0.0), srh3 = Real(0.0), shr6 = Real(0.0);
            if (has_y && n_mean > 0) {
                u_mean /= static_cast<Real>(n_mean);
                v_mean /= static_cast<Real>(n_mean);
                if (n_low > 0) { u_low /= static_cast<Real>(n_low); v_low /= static_cast<Real>(n_low); }
                else           { u_low = u0_k; v_low = v0_k; }
                if (n_hi > 0)  { u_hi /= static_cast<Real>(n_hi); v_hi /= static_cast<Real>(n_hi); }
                else           { u_hi = u_last; v_hi = v_last; }

                Real su = u_hi - u_low;
                Real sv = v_hi - v_low;
                Real smag = Kokkos::sqrt(su * su + sv * sv);
                shr6 = smag;

                Real c_u = u_mean;
                Real c_v = v_mean;
                if (smag > Real(0.5)) {
                    Real inv_s = Real(7.5) / smag;
                    c_u += sv * inv_s;
                    c_v -= su * inv_s;
                }
                for (int k = 0; k < nz - 1; ++k) {
                    Real z_mid = Real(0.5) * (z_agl[k] + z_agl[k + 1]);
                    if (z_mid > Real(3000.0)) break;
                    Real uk0 = (k < MAX_SRH_K) ? u_srh[k] : Real(0.5) * (u(e, k, j, i) + u(e, k, j, i + 1));
                    Real vk0 = (k < MAX_SRH_K) ? v_srh[k] : Real(0.5) * (v(e, k, j, i) + v(e, k, j + 1, i));
                    Real uk1 = (k + 1 < MAX_SRH_K) ? u_srh[k + 1] : Real(0.5) * (u(e, k + 1, j, i) + u(e, k + 1, j, i + 1));
                    Real vk1 = (k + 1 < MAX_SRH_K) ? v_srh[k + 1] : Real(0.5) * (v(e, k + 1, j, i) + v(e, k + 1, j + 1, i));
                    Real hel = (uk1 - c_u) * (vk0 - c_v) - (uk0 - c_u) * (vk1 - c_v);
                    srh3 += hel;
                    if (z_mid <= Real(1000.0)) srh1 += hel;
                }
            }
            Real stp_lcl = (ml_lcl >= Real(2000.0)) ? Real(0.0)
                                                    : Kokkos::min(Real(1.0), (Real(2000.0) - ml_lcl) / Real(1000.0));
            Real stp_shr = (shr6 < Real(12.5)) ? Real(0.0) : Kokkos::min(Real(1.5), shr6 / Real(20.0));
            Real stp_cin = (ml_cin <= Real(-200.0)) ? Real(0.0)
                                                    : Kokkos::min(Real(1.0), (Real(200.0) + ml_cin) / Real(150.0));
            Real stp_val = (ml_cape / Real(1500.0)) * stp_lcl * (Kokkos::max(Real(0.0), srh1) / Real(150.0)) *
                           stp_shr * stp_cin;

            // 6. Diagnostic 10m Surface Wind Gust Envelope (stability-gated PBL downmixing + TKE + moist downdraft mixdown)
            const Real w_moist_uh = moist_uh_gate_smoothstep(q_cond_col_max);
            Real spd10 = Kokkos::sqrt(u10(e, j, i) * u10(e, j, i) + v10(e, j, i) * v10(e, j, i));
            Real s_hfx = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (hfx(e, j, i) + Real(5.0)) / Real(30.0)));
            Real w_stab = Real(0.05) + Real(0.95) * s_hfx * s_hfx * (Real(3.0) - Real(2.0) * s_hfx);
            Real gust_pbl = spd10 + Real(0.55) * w_stab * Kokkos::max(Real(0.0), max_pbl_spd - spd10) +
                            Real(1.8) * Kokkos::sqrt(max_low_tke);
            Real w_dn_mix = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (max_low_dn - Real(0.5)) * Real(0.25)));
            Real t_mb = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (max_low_dn - Real(6.0)) * Real(0.25)));
            Real w_conv_gust = Kokkos::max(w_moist_uh, t_mb * t_mb * (Real(3.0) - Real(2.0) * t_mb));
            Real gust_conv_jet = spd10 + w_conv_gust * (Real(0.65) * w_dn_mix * Kokkos::max(Real(0.0), max_low_spd - spd10) +
                                                        Real(0.85) * max_low_dn);
            Real gust_conv = Kokkos::max(spd10 + w_conv_gust * Real(1.35) * max_low_dn, gust_conv_jet);
            Real gust_val  = Kokkos::max(spd10, Kokkos::max(gust_pbl, gust_conv));

            // 7. Surface Hail Diameter via Rasmussen-Heymsfield quadratic melting law
            Real d2_sfc = max_hail_aloft_mm * max_hail_aloft_mm - Real(0.0035) * warm_melt_deg_m;
            Real d_sfc_mm = (d2_sfc > Real(25.0)) ? Kokkos::sqrt(d2_sfc) : Real(0.0);
            Real hke_val = Real(0.0);
            if (d_sfc_mm >= Real(5.0)) {
                Real vt = Kokkos::max(Real(8.0), Real(4.2) * Kokkos::sqrt(d_sfc_mm));
                Real oblique = Kokkos::min(Real(3.0), Real(1.0) + (spd10 * spd10) / (vt * vt));
                Real d32 = d_sfc_mm * d_sfc_mm * d_sfc_mm * Kokkos::pow(d_sfc_mm, Real(0.2));
                hke_val = Real(0.004) * d32 * oblique;
            }

            // 8. McCaul et al. (2009) Blended Lightning Threat [flashes km^-2 (5 min)^-1]
            Real ltng_val = Real(0.95) * (Real(42.0) * w_qir_flux_m15) + Real(0.05) * (Real(0.20) * iwp_rime);
            if (ltng_val < Real(0.01)) ltng_val = Real(0.0);

            // 9. P3-informed Snow-to-Liquid Ratio (SLR): physical 1000 / rho_bulk(T, fr)
            Real slr_kuch = (t_max_col > Real(271.16))
                                ? Real(12.0) + Real(2.0) * (Real(271.16) - t_max_col)
                                : Real(12.0) + Real(1.0) * (Real(271.16) - t_max_col);
            slr_kuch = Kokkos::max(Real(4.0), Kokkos::min(Real(25.0), slr_kuch));
            Real slr_val = slr_kuch;
            if (qi_weight_sum > Real(1.0e-7)) {
                Real mean_rho_ice = rho_eff_weighted / qi_weight_sum;
                Real rho_bulk = Kokkos::max(Real(40.0),
                                            Kokkos::min(Real(500.0),
                                                        Real(1000.0) / slr_kuch +
                                                            Real(0.5) * Kokkos::max(Real(0.0), mean_rho_ice - Real(100.0))));
                slr_val = Kokkos::max(Real(3.0), Kokkos::min(Real(25.0), Real(1000.0) / rho_bulk));
            }

            // 10. Bourgouin (2000) Physical Precipitation-Type Classifier (bottom-up pa_sfc / na_cold / pa_elev)
            Real pt_code = Real(0.0);
            if (has_low_precip || max_dbz >= Real(5.0)) {
                Real pa_sfc  = Real(0.0);
                Real na_cold = Real(0.0);
                Real pa_elev = Real(0.0);
                int  regime  = 0;  // 0: sfc warm, 1: cold layer, 2: elevated warm nose, 3: aloft cloud
                for (int k = 0; k <= k_top5; ++k) {
                    Real dlnp = (k < k_top5)
                                    ? Kokkos::log(Kokkos::max(Real(1.0001), p_c[k] / Kokkos::max(Real(100.0), p_c[k + 1])))
                                    : Real(0.005);
                    Real T_k = (k == 0) ? T0_k : ((th_bar(k, j, i) + thp(e, k, j, i)) * pi_c[k]);
                    if (T_k > t0_r) {
                        if (regime == 0) {
                            pa_sfc += rd_r * (T_k - t0_r) * dlnp;
                        } else if (regime == 1 || regime == 2) {
                            regime = 2;
                            pa_elev += rd_r * (T_k - t0_r) * dlnp;
                        }
                    } else {
                        if (regime == 0 || regime == 1) {
                            regime = 1;
                            na_cold += rd_r * (t0_r - T_k) * dlnp;
                        } else if (regime == 2) {
                            regime = 3;
                        }
                    }
                }
                Real t_sfc_eff = Kokkos::min(T0_k, t2m(e, j, i));
                if (pa_elev < Real(2.0)) {
                    pt_code = (pa_sfc >= Real(5.6) || t_sfc_eff > Real(274.5)) ? Real(1.0) : Real(4.0);
                } else if (t_sfc_eff > t0_r) {
                    Real na_crit = Real(46.0) + Real(0.66) * pa_elev;
                    pt_code = (pa_sfc >= Real(5.6) || na_cold < na_crit) ? Real(1.0) : Real(3.0);
                } else {
                    Real na_crit = Real(46.0) + Real(0.66) * pa_elev;
                    pt_code = (na_cold >= na_crit) ? Real(3.0) : Real(2.0);
                }
            }

            dbz_out(e, j, i)   = max_dbz;
            dbz1k_out(e, j, i) = dbz_1km_val;
            uh25_out(e, j, i)  = w_moist_uh * uh25_sum;
            uh03_out(e, j, i)  = w_moist_uh * uh03_sum;
            cape_out(e, j, i)  = sb_cape;
            cin_out(e, j, i)   = sb_cin;
            mlc_out(e, j, i)   = ml_cape;
            lcl_out(e, j, i)   = sb_lcl;
            pwat_out(e, j, i)  = pwat_sum;
            srh1_out(e, j, i)  = srh1;
            srh3_out(e, j, i)  = srh3;
            shr6_out(e, j, i)  = shr6;
            stp_out(e, j, i)   = stp_val;
            gust_out(e, j, i)  = gust_val;
            hail_out(e, j, i)  = d_sfc_mm;
            hke_out(e, j, i)   = hke_val;
            ltng_out(e, j, i)  = ltng_val;
            slr_out(e, j, i)   = slr_val;
            ptype_out(e, j, i) = pt_code;
        });
}

}  // namespace

void compute_convective_diagnostics(const Grid& grid, const ReferenceState& ref,
                                    const State& state, EnsembleDiagnostics& out) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const bool has_y = (ny > 1);

    if (nz <= 0 || nz > MAX_NZ_DIAG) return;
    if (nz <= 64) compute_convective_diagnostics_impl<64>(grid, ref, state, out);
    else          compute_convective_diagnostics_impl<MAX_NZ_DIAG>(grid, ref, state, out);

    auto u       = state.u;
    auto v       = state.v;
    auto thp     = state.theta_p;
    auto pip     = state.pi_p;
    auto qv      = state.qv;
    auto th_bar  = ref.theta_bar;
    auto pi_bar  = ref.pi_bar;
    auto z_s     = grid.z_s;
    auto z_w     = grid.z_w;
    constexpr Real p0_r = static_cast<Real>(phys::p0);

    // 11. Ensemble-mean 500 hPa grid-relative winds (log-pressure interpolated strictly above ground;
    //     explicitly voided to -999.0f wherever p_sfc < 50000 Pa so underground levels are never extrapolated)
    auto u500_out = out.u500_mean;
    auto v500_out = out.v500_mean;
    if (u500_out.extent(0) > 0 && v500_out.extent(0) > 0) {
        constexpr Real p500_pa  = Real(50000.0);
        constexpr Real fill_val = Real(-999.0);
        constexpr Real g_over_cp = static_cast<Real>(phys::g / phys::cp);
        const Real ln_p500 = Kokkos::log(p500_pa);

        using Policy2DRight = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;
        Kokkos::parallel_for(
            "diag.jet_500hpa",
            Policy2DRight({ng, ng}, {ng + ny, ng + nx}),
            KOKKOS_LAMBDA(int j, int i) {
                Real u_sum = Real(0.0);
                Real v_sum = Real(0.0);
                int n_valid = 0;
                const Real z_sfc = z_w(0, j, i);
                const Real z_agl0 = Kokkos::max(Real(0.0), z_s(0, j, i) - z_sfc);

                for (int e = 0; e < ne; ++e) {
                    const Real pi0 = Kokkos::max(Real(0.05), pi_bar(0, j, i) + pip(e, 0, j, i));
                    const Real th0 = th_bar(0, j, i) + thp(e, 0, j, i);
                    const Real qv0 = Kokkos::max(Real(0.0), qv(e, 0, j, i));
                    const Real thv0 = Kokkos::max(Real(150.0), th0 * (Real(1.0) + static_cast<Real>(phys::rv_rd_m1) * qv0));
                    const Real pi_sfc = pi0 + g_over_cp * (z_agl0 / thv0);
                    const Real p_sfc  = p0_r * pi_sfc * pi_sfc * pi_sfc * Kokkos::sqrt(pi_sfc);
                    if (p_sfc < p500_pa) {
                        continue;  // 500 hPa is underground -> never extrapolate
                    }

                    Real p_prev = p0_r * pi0 * pi0 * pi0 * Kokkos::sqrt(pi0);
                    Real u_prev = Real(0.5) * (u(e, 0, j, i) + u(e, 0, j, i + 1));
                    Real v_prev = has_y ? Real(0.5) * (v(e, 0, j, i) + v(e, 0, j + 1, i)) : Real(0.0);

                    if (p_prev <= p500_pa) {
                        // 500 hPa lies within the lowest half-cell [z_sfc, z_s(0)]
                        u_sum += u_prev;
                        v_sum += v_prev;
                        ++n_valid;
                        continue;
                    }

                    for (int k = 1; k < nz; ++k) {
                        const Real pi_k = Kokkos::max(Real(0.05), pi_bar(k, j, i) + pip(e, k, j, i));
                        const Real p_k  = p0_r * pi_k * pi_k * pi_k * Kokkos::sqrt(pi_k);
                        const Real u_k  = Real(0.5) * (u(e, k, j, i) + u(e, k, j, i + 1));
                        const Real v_k  = has_y ? Real(0.5) * (v(e, k, j, i) + v(e, k, j + 1, i)) : Real(0.0);

                        if (p_k <= p500_pa) {
                            const Real ln_p0 = Kokkos::log(Kokkos::max(Real(100.0), p_prev));
                            const Real ln_p1 = Kokkos::log(Kokkos::max(Real(100.0), p_k));
                            const Real denom = ln_p1 - ln_p0;
                            const Real wt = (Kokkos::abs(denom) > Real(1.0e-7))
                                                ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (ln_p500 - ln_p0) / denom))
                                                : Real(0.0);
                            u_sum += (Real(1.0) - wt) * u_prev + wt * u_k;
                            v_sum += (Real(1.0) - wt) * v_prev + wt * v_k;
                            ++n_valid;
                            break;
                        }
                        p_prev = p_k;
                        u_prev = u_k;
                        v_prev = v_k;
                    }
                }

                if (n_valid > 0) {
                    const Real inv_n = Real(1.0) / static_cast<Real>(n_valid);
                    u500_out(j, i) = u_sum * inv_n;
                    v500_out(j, i) = v_sum * inv_n;
                } else {
                    u500_out(j, i) = fill_val;
                    v500_out(j, i) = fill_val;
                }
            });
    }
}

void compute_swath_only_diagnostics(const Grid& grid, const ReferenceState& ref,
                                    const State& state, EnsembleDiagnostics& out) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    if (nz <= 0) return;

    const Real inv_dx = static_cast<Real>(1.0 / grid.cfg.dx);
    const Real inv_dy = static_cast<Real>(1.0 / grid.cfg.dy);
    const bool has_y  = (ny > 1);

    auto u    = state.u;
    auto v    = state.v;
    auto w    = state.w;
    auto thp  = state.theta_p;
    auto pip  = state.pi_p;
    auto qc   = state.qc;
    auto qr   = state.qr;
    auto nr   = state.nr;
    auto qi   = state.qi;
    auto qir  = state.qir;
    auto bir  = state.bir;
    auto ni   = state.ni;
    const bool has_2cat      = state.has_p3_2cat();
    const bool has_3mom      = state.has_p3_3mom();
    const bool has_3mom_cat2 = has_2cat && state.has_p3_3mom_cat2();
    auto qi2  = state.qi2;
    auto qir2 = state.qir2;
    auto bir2 = state.bir2;
    auto ni2  = state.ni2;
    auto zi1  = state.zi1;
    auto zi2  = state.zi2;
    auto tke  = state.tke;
    auto u10  = state.sfc.u10m;
    auto v10  = state.sfc.v10m;
    auto t2m  = state.sfc.t2m;
    auto pblh = state.sfc.pblh;
    auto hfx  = state.sfc.hfx;

    auto th_bar  = ref.theta_bar;
    auto pi_bar  = ref.pi_bar;
    auto rho_bar = ref.rho_bar;
    auto z_s     = grid.z_s;
    auto z_w     = grid.z_w;
    auto dz_s    = grid.dz_s;
    auto msf     = grid.msf;

    auto dbz_out   = out.dbz_comp;
    auto dbz1k_out = out.dbz_1km;
    auto uh25_out  = out.uh_2_5;
    auto uh03_out  = out.uh_0_3;
    auto gust_out  = out.gust_10m;
    auto hail_out  = out.hail_diam_mm;
    auto hke_out   = out.hail_ke;
    auto ltng_out  = out.lightning_rate;
    auto slr_out   = out.slr;
    auto ptype_out = out.ptype;

    constexpr Real p0_r = static_cast<Real>(phys::p0);
    constexpr Real rd_r = static_cast<Real>(phys::Rd);
    constexpr Real t0_r = static_cast<Real>(phys::T0);

    // Zero local-memory stack arrays (0 B/thread!): skips parcel-lift CAPE/CIN, Bunkers SRH/STP,
    // PWAT, and 500 hPa jet while remaining bit-exact on all swath & winter-precip fields.
    Kokkos::parallel_for(
        "diag.swath_only_column",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const Real z_sfc = z_w(0, j, i);
            Real max_dbz = Real(-30.0);
            Real dbz_1km_val = Real(-30.0);
            Real best_1km_dist = Real(1.0e9);
            Real uh25_sum = Real(0.0);
            Real uh03_sum = Real(0.0);
            Real q_cond_col_max = Real(0.0);
            Real t_max_col = Real(220.0);
            Real rho_eff_weighted = Real(0.0);
            Real qi_weight_sum = Real(0.0);
            Real T0_k = Real(273.15);
            int  k_top5 = 0;

            Real max_hail_aloft_mm = Real(0.0);
            Real warm_melt_deg_m   = Real(0.0);
            Real iwp_rime = Real(0.0);
            Real w_qir_flux_m15 = Real(0.0);

            Real max_pbl_spd = Real(0.0);
            Real max_low_spd = Real(0.0);
            Real max_low_dn  = Real(0.0);
            Real max_low_tke = Real(0.0);
            const Real h_pbl = Kokkos::max(Real(20.0), pblh(e, j, i));
            const Real z_tke_cap = Kokkos::min(Real(500.0), h_pbl);
            bool has_low_precip = false;

            for (int k = 0; k < nz; ++k) {
                const Real zk    = z_s(k, j, i) - z_sfc;
                const Real dzk   = dz_s(k, j, i);
                const Real rho_k = rho_bar(k, j, i);
                const Real pi_k  = Kokkos::max(Real(0.05), pi_bar(k, j, i) + pip(e, k, j, i));
                const Real T_k   = (th_bar(k, j, i) + thp(e, k, j, i)) * pi_k;
                const Real wk    = Real(0.5) * (w(e, k, j, i) + w(e, k + 1, j, i));

                if (k == 0) T0_k = T_k;
                if (zk <= Real(5500.0)) k_top5 = k;
                if (zk < Real(5000.0) && T_k > t_max_col) t_max_col = T_k;

                if (zk <= h_pbl || zk <= Real(1500.0)) {
                    const Real uk = Real(0.5) * (u(e, k, j, i) + u(e, k, j, i + 1));
                    const Real vk = has_y ? Real(0.5) * (v(e, k, j, i) + v(e, k, j + 1, i)) : Real(0.0);
                    const Real spd_k = Kokkos::sqrt(uk * uk + vk * vk);
                    if (zk <= h_pbl && spd_k > max_pbl_spd) max_pbl_spd = spd_k;
                    if (zk <= Real(1500.0) && spd_k > max_low_spd) max_low_spd = spd_k;
                }
                if (zk <= Real(2500.0) && -wk > max_low_dn) max_low_dn = -wk;
                if (zk <= z_tke_cap && tke(e, k, j, i) > max_low_tke) max_low_tke = tke(e, k, j, i);

                const Real qc_k  = Kokkos::max(Real(0.0), static_cast<Real>(qc(e, k, j, i)));
                const Real qr_k  = Kokkos::max(Real(0.0), static_cast<Real>(qr(e, k, j, i)));
                const Real qi_k  = Kokkos::max(Real(0.0), static_cast<Real>(qi(e, k, j, i)));
                const Real qir_k = Kokkos::min(qi_k, Kokkos::max(Real(0.0), static_cast<Real>(qir(e, k, j, i))));
                const Real bir_k = Kokkos::max(Real(0.0), static_cast<Real>(bir(e, k, j, i)));
                const Real ni_k  = Kokkos::max(Real(0.0), static_cast<Real>(ni(e, k, j, i)));
                const Real zi1_k = has_3mom ? Kokkos::max(Real(0.0), static_cast<Real>(zi1(e, k, j, i))) : Real(0.0);
                Real qi2_k = Real(0.0), qir2_k = Real(0.0), bir2_k = Real(0.0), ni2_k = Real(0.0), zi2_k = Real(0.0);
                if (has_2cat) {
                    qi2_k  = Kokkos::max(Real(0.0), static_cast<Real>(qi2(e, k, j, i)));
                    qir2_k = Kokkos::min(qi2_k, Kokkos::max(Real(0.0), static_cast<Real>(qir2(e, k, j, i))));
                    bir2_k = Kokkos::max(Real(0.0), static_cast<Real>(bir2(e, k, j, i)));
                    ni2_k  = Kokkos::max(Real(0.0), static_cast<Real>(ni2(e, k, j, i)));
                    if (has_3mom_cat2) zi2_k = Kokkos::max(Real(0.0), static_cast<Real>(zi2(e, k, j, i)));
                }
                const Real q_cond_k = qc_k + qr_k + qi_k + qi2_k;
                if (zk >= Real(1000.0) && zk <= Real(7000.0) && q_cond_k > q_cond_col_max) {
                    q_cond_col_max = q_cond_k;
                }

                if (zk < Real(2000.0) && (qr_k + qi_k + qi2_k > Real(1.0e-6))) has_low_precip = true;

                const Real q_liq_k = qc_k + qr_k;
                Real dbz_k = Real(-30.0);
                if (has_3mom) {
                    double ze_mm6 = compute_p3_rain_ze_mm6_m3(rho_k, qr_k, static_cast<Real>(nr(e, k, j, i))) +
                                    microphysics::compute_p3_ice_ze_3mom_mm6_m3(rho_k, qi_k, qir_k, bir_k, ni_k, zi1_k, T_k, q_liq_k);
                    if (has_2cat) {
                        ze_mm6 += has_3mom_cat2
                                      ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(rho_k, qi2_k, qir2_k, bir2_k, ni2_k, zi2_k, T_k, q_liq_k)
                                      : compute_p3_ice_ze_mm6_m3(rho_k, qi2_k, qir2_k, bir2_k, ni2_k, T_k, q_liq_k);
                    }
                    if (ze_mm6 > 1.0e-3) dbz_k = static_cast<Real>(10.0 * Kokkos::log10(ze_mm6));
                } else {
                    dbz_k = has_2cat
                                ? compute_p3_reflectivity_dbz(rho_k, qr_k, static_cast<Real>(nr(e, k, j, i)),
                                                              qi_k, qir_k, bir_k, ni_k,
                                                              qi2_k, qir2_k, bir2_k, ni2_k, T_k, q_liq_k)
                                : compute_p3_reflectivity_dbz(rho_k, qr_k, static_cast<Real>(nr(e, k, j, i)),
                                                              qi_k, qir_k, bir_k, ni_k, T_k, q_liq_k);
                }
                if (dbz_k > max_dbz) max_dbz = dbz_k;
                const Real d1k = Kokkos::abs(zk - Real(1000.0));
                if (d1k < best_1km_dist) {
                    best_1km_dist = d1k;
                    dbz_1km_val = dbz_k;
                }

                if (has_y && wk > Real(0.0) && zk <= Real(5000.0)) {
                    const Real dv_dx = Real(0.25) * ((v(e, k, j, i + 1) + v(e, k, j + 1, i + 1)) -
                                                     (v(e, k, j, i - 1) + v(e, k, j + 1, i - 1))) * inv_dx;
                    const Real du_dy = Real(0.25) * ((u(e, k, j + 1, i) + u(e, k, j + 1, i + 1)) -
                                                     (u(e, k, j - 1, i) + u(e, k, j - 1, i + 1))) * inv_dy;
                    const Real uh_k = wk * msf(j, i) * (dv_dx - du_dy) * dzk;
                    if (zk >= Real(2000.0)) uh25_sum += uh_k;
                    if (zk <= Real(3000.0)) uh03_sum += uh_k;
                }

                if (T_k > t0_r && zk < Real(5500.0)) {
                    warm_melt_deg_m += (T_k - t0_r) * dzk;
                }
                accum_p3_ice_hazards(qi_k, qir_k, bir_k, ni_k, rho_k, dzk, zk, T_k, wk,
                                     rho_eff_weighted, qi_weight_sum, iwp_rime, w_qir_flux_m15,
                                     max_hail_aloft_mm, has_3mom, zi1_k);
                if (has_2cat) {
                    accum_p3_ice_hazards(qi2_k, qir2_k, bir2_k, ni2_k, rho_k, dzk, zk, T_k, wk,
                                         rho_eff_weighted, qi_weight_sum, iwp_rime, w_qir_flux_m15,
                                         max_hail_aloft_mm, has_3mom_cat2, zi2_k);
                }
            }

            const Real w_moist_uh = moist_uh_gate_smoothstep(q_cond_col_max);
            const Real spd10 = Kokkos::sqrt(u10(e, j, i) * u10(e, j, i) + v10(e, j, i) * v10(e, j, i));
            const Real s_hfx = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (hfx(e, j, i) + Real(5.0)) / Real(30.0)));
            const Real w_stab = Real(0.05) + Real(0.95) * s_hfx * s_hfx * (Real(3.0) - Real(2.0) * s_hfx);
            const Real gust_pbl = spd10 + Real(0.55) * w_stab * Kokkos::max(Real(0.0), max_pbl_spd - spd10) +
                                  Real(1.8) * Kokkos::sqrt(max_low_tke);
            const Real w_dn_mix = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (max_low_dn - Real(0.5)) * Real(0.25)));
            const Real t_mb = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (max_low_dn - Real(6.0)) * Real(0.25)));
            const Real w_conv_gust = Kokkos::max(w_moist_uh, t_mb * t_mb * (Real(3.0) - Real(2.0) * t_mb));
            const Real gust_conv_jet = spd10 + w_conv_gust * (Real(0.65) * w_dn_mix * Kokkos::max(Real(0.0), max_low_spd - spd10) +
                                                              Real(0.85) * max_low_dn);
            const Real gust_conv = Kokkos::max(spd10 + w_conv_gust * Real(1.35) * max_low_dn, gust_conv_jet);
            const Real gust_val  = Kokkos::max(spd10, Kokkos::max(gust_pbl, gust_conv));

            const Real d2_sfc = max_hail_aloft_mm * max_hail_aloft_mm - Real(0.0035) * warm_melt_deg_m;
            const Real d_sfc_mm = (d2_sfc > Real(25.0)) ? Kokkos::sqrt(d2_sfc) : Real(0.0);
            Real hke_val = Real(0.0);
            if (d_sfc_mm >= Real(5.0)) {
                const Real vt = Kokkos::max(Real(8.0), Real(4.2) * Kokkos::sqrt(d_sfc_mm));
                const Real oblique = Kokkos::min(Real(3.0), Real(1.0) + (spd10 * spd10) / (vt * vt));
                const Real d32 = d_sfc_mm * d_sfc_mm * d_sfc_mm * Kokkos::pow(d_sfc_mm, Real(0.2));
                hke_val = Real(0.004) * d32 * oblique;
            }

            Real ltng_val = Real(0.95) * (Real(42.0) * w_qir_flux_m15) + Real(0.05) * (Real(0.20) * iwp_rime);
            if (ltng_val < Real(0.01)) ltng_val = Real(0.0);

            Real slr_kuch = (t_max_col > Real(271.16))
                                ? Real(12.0) + Real(2.0) * (Real(271.16) - t_max_col)
                                : Real(12.0) + Real(1.0) * (Real(271.16) - t_max_col);
            slr_kuch = Kokkos::max(Real(4.0), Kokkos::min(Real(25.0), slr_kuch));
            Real slr_val = slr_kuch;
            if (qi_weight_sum > Real(1.0e-7)) {
                const Real mean_rho_ice = rho_eff_weighted / qi_weight_sum;
                const Real rho_bulk = Kokkos::max(Real(40.0),
                                                  Kokkos::min(Real(500.0),
                                                              Real(1000.0) / slr_kuch +
                                                                  Real(0.5) * Kokkos::max(Real(0.0), mean_rho_ice - Real(100.0))));
                slr_val = Kokkos::max(Real(3.0), Kokkos::min(Real(25.0), Real(1000.0) / rho_bulk));
            }

            Real pt_code = Real(0.0);
            if (has_low_precip || max_dbz >= Real(5.0)) {
                Real pa_sfc  = Real(0.0);
                Real na_cold = Real(0.0);
                Real pa_elev = Real(0.0);
                int  regime  = 0;  // 0: sfc warm, 1: cold layer, 2: elevated warm nose, 3: aloft cloud
                const Real pi_bot = Kokkos::max(Real(0.05), pi_bar(0, j, i) + pip(e, 0, j, i));
                Real p_cur = p0_r * pi_bot * pi_bot * pi_bot * Kokkos::sqrt(pi_bot);
                for (int k = 0; k <= k_top5; ++k) {
                    const Real pi_k = Kokkos::max(Real(0.05), pi_bar(k, j, i) + pip(e, k, j, i));
                    const Real T_k  = (k == 0) ? T0_k : ((th_bar(k, j, i) + thp(e, k, j, i)) * pi_k);
                    Real p_above = p_cur;
                    Real dlnp = Real(0.005);
                    if (k < k_top5) {
                        const Real pi_a = Kokkos::max(Real(0.05), pi_bar(k + 1, j, i) + pip(e, k + 1, j, i));
                        p_above = p0_r * pi_a * pi_a * pi_a * Kokkos::sqrt(pi_a);
                        dlnp = Kokkos::log(Kokkos::max(Real(1.0001), p_cur / Kokkos::max(Real(100.0), p_above)));
                    }
                    if (T_k > t0_r) {
                        if (regime == 0) {
                            pa_sfc += rd_r * (T_k - t0_r) * dlnp;
                        } else if (regime == 1 || regime == 2) {
                            regime = 2;
                            pa_elev += rd_r * (T_k - t0_r) * dlnp;
                        }
                    } else {
                        if (regime == 0 || regime == 1) {
                            regime = 1;
                            na_cold += rd_r * (t0_r - T_k) * dlnp;
                        } else if (regime == 2) {
                            regime = 3;
                        }
                    }
                    p_cur = p_above;
                }
                const Real t_sfc_eff = Kokkos::min(T0_k, t2m(e, j, i));
                if (pa_elev < Real(2.0)) {
                    pt_code = (pa_sfc >= Real(5.6) || t_sfc_eff > Real(274.5)) ? Real(1.0) : Real(4.0);
                } else if (t_sfc_eff > t0_r) {
                    const Real na_crit = Real(46.0) + Real(0.66) * pa_elev;
                    pt_code = (pa_sfc >= Real(5.6) || na_cold < na_crit) ? Real(1.0) : Real(3.0);
                } else {
                    const Real na_crit = Real(46.0) + Real(0.66) * pa_elev;
                    pt_code = (na_cold >= na_crit) ? Real(3.0) : Real(2.0);
                }
            }

            dbz_out(e, j, i)   = max_dbz;
            dbz1k_out(e, j, i) = dbz_1km_val;
            uh25_out(e, j, i)  = w_moist_uh * uh25_sum;
            uh03_out(e, j, i)  = w_moist_uh * uh03_sum;
            gust_out(e, j, i)  = gust_val;
            hail_out(e, j, i)  = d_sfc_mm;
            hke_out(e, j, i)   = hke_val;
            ltng_out(e, j, i)  = ltng_val;
            slr_out(e, j, i)   = slr_val;
            ptype_out(e, j, i) = pt_code;
        });
}

void update_hazard_swaths(const Grid& grid, const ReferenceState& ref,
                          const State& state, EnsembleDiagnostics& out) {
    // Refresh only swath-consumed severe/winter fields (0 stack arrays, skips CAPE/SRH/500hPa)
    compute_swath_only_diagnostics(grid, ref, state, out);

    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    auto w      = state.w;
    auto z_w    = grid.z_w;
    auto pr_r   = state.precip_rain;
    auto pr_i   = state.precip_ice;
    auto prev_r = out.prev_precip_rain;
    auto prev_i = out.prev_precip_ice;

    auto uh25   = out.uh_2_5;
    auto uh03   = out.uh_0_3;
    auto gust   = out.gust_10m;
    auto dbz    = out.dbz_comp;
    auto hail   = out.hail_diam_mm;
    auto ltng   = out.lightning_rate;
    auto slr    = out.slr;
    auto ptype  = out.ptype;

    auto s_uh25 = out.swath_uh_2_5;
    auto s_uh03 = out.swath_uh_0_3;
    auto s_wup  = out.swath_w_up;
    auto s_wdn  = out.swath_w_dn;
    auto s_gust = out.swath_gust_10m;
    auto s_dbz  = out.swath_dbz;
    auto s_hail = out.swath_hail_mm;
    auto s_ltng = out.swath_lightning;
    auto fzra   = out.fzra_accum_mm;
    auto snowcm = out.snow_accum_cm;

    // Exclude outer dist < 4 Davies lateral sponge cells and mid-stratospheric Rayleigh sponge
    // levels (z > 18 km MSL) from convective updraft/downdraft swath maxima so boundary/lid
    // transients never pollute tropospheric convective swaths (full-column max|w| remains in main.cpp).
    const bool dav_rim_x = (grid.cfg.bc_x == BoundaryType::Davies) && (nx > 12);
    const bool dav_rim_y = (grid.cfg.bc_y == BoundaryType::Davies) && (ny > 12);
    constexpr Real w_swath_z_max = Real(18000.0);

    Kokkos::parallel_for(
        "diag.update_swaths",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const int i_loc = i - ng;
            const int j_loc = j - ng;
            const bool in_rim4 = (dav_rim_x && (i_loc < 4 || i_loc >= nx - 4)) ||
                                 (dav_rim_y && (j_loc < 4 || j_loc >= ny - 4));
            Real w_up = Real(0.0), w_dn = Real(0.0);
            if (!in_rim4) {
                for (int k = 1; k < nz; ++k) {
                    if (z_w(k, j, i) > w_swath_z_max) break;
                    Real wk = w(e, k, j, i);
                    if (wk > w_up) w_up = wk;
                    if (-wk > w_dn) w_dn = -wk;
                }
            }
            s_uh25(e, j, i) = Kokkos::max(s_uh25(e, j, i), uh25(e, j, i));
            s_uh03(e, j, i) = Kokkos::max(s_uh03(e, j, i), uh03(e, j, i));
            if (!in_rim4) {
                s_wup(e, j, i) = Kokkos::max(s_wup(e, j, i), w_up);
                s_wdn(e, j, i) = Kokkos::max(s_wdn(e, j, i), w_dn);
            }
            s_gust(e, j, i) = Kokkos::max(s_gust(e, j, i), gust(e, j, i));
            s_dbz(e, j, i)  = Kokkos::max(s_dbz(e, j, i), dbz(e, j, i));
            s_hail(e, j, i) = Kokkos::max(s_hail(e, j, i), hail(e, j, i));
            s_ltng(e, j, i) = Kokkos::max(s_ltng(e, j, i), ltng(e, j, i));

            // Incremental freezing-rain ice accretion [mm] & P3 snowfall depth [cm]
            Real cur_r = pr_r(e, j, i);
            Real cur_i = pr_i(e, j, i);
            Real dr = Kokkos::max(Real(0.0), cur_r - prev_r(e, j, i));
            Real di = Kokkos::max(Real(0.0), cur_i - prev_i(e, j, i));
            prev_r(e, j, i) = cur_r;
            prev_i(e, j, i) = cur_i;

            int pt = static_cast<int>(ptype(e, j, i) + Real(0.5));
            if (pt == static_cast<int>(PrecipType::FreezingRain)) {
                fzra(e, j, i) += dr + di;
            } else if (pt == static_cast<int>(PrecipType::Snow)) {
                snowcm(e, j, i) += Real(0.1) * (di + dr) * slr(e, j, i);
            } else if (pt == static_cast<int>(PrecipType::IcePellets) && di > Real(0.0)) {
                snowcm(e, j, i) += Real(0.1) * di * slr(e, j, i);
            }
        });
}

void reset_hazard_swaths(EnsembleDiagnostics& diag) {
    if (diag.swath_uh_2_5.size() > 0)    Kokkos::deep_copy(diag.swath_uh_2_5, Real(0.0));
    if (diag.swath_uh_0_3.size() > 0)    Kokkos::deep_copy(diag.swath_uh_0_3, Real(0.0));
    if (diag.swath_w_up.size() > 0)      Kokkos::deep_copy(diag.swath_w_up, Real(0.0));
    if (diag.swath_w_dn.size() > 0)      Kokkos::deep_copy(diag.swath_w_dn, Real(0.0));
    if (diag.swath_gust_10m.size() > 0)  Kokkos::deep_copy(diag.swath_gust_10m, Real(0.0));
    if (diag.swath_dbz.size() > 0)       Kokkos::deep_copy(diag.swath_dbz, Real(-30.0));
    if (diag.swath_hail_mm.size() > 0)   Kokkos::deep_copy(diag.swath_hail_mm, Real(0.0));
    if (diag.swath_lightning.size() > 0) Kokkos::deep_copy(diag.swath_lightning, Real(0.0));
}

void compute_ensemble_stats(const GridConfig& cfg, const View3D<Real>& field3d, Real threshold,
                            View2D<Real>& mean2d, View2D<Real>& spread2d, View2D<Real>& prob2d) {
    const int ne = cfg.n_ens;
    const int ny = cfg.ny;
    const int nx = cfg.nx;
    const int ng = cfg.ng;

    using Policy2DRight = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;
    Kokkos::parallel_for(
        "diag.ensemble_stats",
        Policy2DRight({ng, ng}, {ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int j, int i) {
            Real sum = Real(0.0);
            int hits = 0;
            for (int e = 0; e < ne; ++e) {
                Real v = field3d(e, j, i);
                sum += v;
                if (v >= threshold) ++hits;
            }
            Real mean = sum / static_cast<Real>(ne);
            Real var = Real(0.0);
            if (ne > 1) {
                for (int e = 0; e < ne; ++e) {
                    Real d = field3d(e, j, i) - mean;
                    var += d * d;
                }
                var /= static_cast<Real>(ne - 1);
            }
            mean2d(j, i)   = mean;
            spread2d(j, i) = Kokkos::sqrt(var);
            prob2d(j, i)   = static_cast<Real>(hits) / static_cast<Real>(ne);
        });
}

EnsembleProbabilisticMetrics compute_ensemble_prob_metrics(const GridConfig& cfg,
                                                           const View3D<Real>& field3d,
                                                           const View2D<Real>& truth2d) {
    const int ne = cfg.n_ens;
    const int ny = cfg.ny;
    const int nx = cfg.nx;
    const int ng = cfg.ng;
    EnsembleProbabilisticMetrics out;
    if (ne <= 0 || ny <= 0 || nx <= 0) return out;

    auto h_f = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, field3d);
    auto h_t = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth2d);

    const size_t n_pts = static_cast<size_t>(ny) * static_cast<size_t>(nx);
    std::vector<float> mem(static_cast<size_t>(ne) * n_pts);
    std::vector<float> obs(n_pts);

    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const size_t idx = static_cast<size_t>(j) * static_cast<size_t>(nx) + static_cast<size_t>(i);
            obs[idx] = static_cast<float>(h_t(ng + j, ng + i));
            for (int e = 0; e < ne; ++e) {
                mem[static_cast<size_t>(e) * n_pts + idx] = static_cast<float>(h_f(e, ng + j, ng + i));
            }
        }
    }

    const auto sc = ens_prod::compute_probabilistic_scorecard(mem.data(), ne, n_pts, obs.data());
    out.n_valid            = sc.n_valid;
    out.fair_crps          = sc.fair_crps;
    out.rmse               = sc.rmse;
    out.bias               = sc.bias;
    out.spread_raw         = sc.spread_raw;
    out.spread_corrected   = sc.spread_corrected;
    out.spread_skill_ratio = sc.spread_skill_ratio;
    return out;
}

double compute_brier_skill_score(const GridConfig& cfg,
                                 const View2D<Real>& prob2d,
                                 const View2D<Real>& truth2d,
                                 Real threshold,
                                 double* out_bs,
                                 double* out_bs_ref,
                                 double climo_rate) {
    const int ny = cfg.ny;
    const int nx = cfg.nx;
    const int ng = cfg.ng;
    if (ny <= 0 || nx <= 0) return 0.0;

    auto h_p = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, prob2d);
    auto h_t = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth2d);

    const size_t n_pts = static_cast<size_t>(ny) * static_cast<size_t>(nx);
    std::vector<float> prob(n_pts);
    std::vector<float> obs(n_pts);

    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const size_t idx = static_cast<size_t>(j) * static_cast<size_t>(nx) + static_cast<size_t>(i);
            prob[idx] = static_cast<float>(h_p(ng + j, ng + i));
            obs[idx]  = static_cast<float>(h_t(ng + j, ng + i));
        }
    }

    const auto res = ens_prod::compute_brier_skill_score(
        prob.data(), obs.data(), n_pts, static_cast<float>(threshold), climo_rate);
    if (out_bs) *out_bs = res.brier_score;
    if (out_bs_ref) *out_bs_ref = res.brier_ref;
    return res.bss;
}

}  // namespace echo::ensemble
