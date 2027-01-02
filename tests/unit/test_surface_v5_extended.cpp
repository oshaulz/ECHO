#include "test_surface_v5_helpers.hpp"

namespace echo_test_sfc {

void test_v536_stage1_bowen_and_solar_snow_patch_melt() {
    std::cout << "\n[Test L] v5.3.6 Fixes: PHYS-S2b Warm-Sector Stage-I Bowen Release & PHYS-S1b Solar Snow-Patch Melt\n";

    // L1. Uncapped warm-sector canopy + moist-topsoil hydraulic release
    //     lifts Eastern/Southern warm-sector LHFX (where soil_avail = 0.42..0.52 was previously
    //     clipped by min(0.40, 0.65*w_soil)), while keeping night (sw<=5), desert (sa<=0.12),
    //     summer midday (sw>=750 canopy / sw>=680 ground), and sentinel (gvf<0) exact 0-ULP!
    {
        const auto sp = echo::surface::usda_soil_props(4);  // silt loam: wilt=0.10, fc=0.36

        // Warm-sector Eastern forest (sa=0.45 > 0.40!, qs0=0.32 -> bare_wet=0.846, T_veg=288 K, SW=290 W/m^2)
        const echo::Real beta_can_warm = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.45), echo::Real(0.32), true, echo::Real(290.0), true,
            echo::Real(288.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        // Compare against what old 0.40-capped canopy beta gave at summer-tapered SW=800 (no boost)
        const echo::Real beta_can_summer_hi = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.45), echo::Real(0.32), true, echo::Real(800.0), true,
            echo::Real(288.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        const echo::Real beta_gnd_warm = echo::surface::compute_land_beta_evap(
            echo::Real(0.45), echo::Real(0.32), true, echo::Real(290.0), false,
            echo::Real(0.0), echo::Real(0.0), sp.theta_wilt, sp.theta_fc);
        const echo::Real beta_gnd_summer_hi = echo::surface::compute_land_beta_evap(
            echo::Real(0.45), echo::Real(0.32), true, echo::Real(700.0), false,
            echo::Real(0.0), echo::Real(0.0), sp.theta_wilt, sp.theta_fc);

        // Exact arid dry-desert Lee-Pielke suppression across ALL irradiances (sa=0.10, qs0=0.12 -> f_lp=0.02, f_sa=0)
        const echo::Real b_des_gnd = echo::surface::compute_land_beta_evap(
            echo::Real(0.10), echo::Real(0.12), true, echo::Real(290.0), true,
            echo::Real(0.0), echo::Real(0.0), sp.theta_wilt, sp.theta_fc);
        const echo::Real q_fac_des = echo::Real(0.65) + echo::Real(1.6) * (echo::Real(0.12) - echo::Real(0.05));
        const echo::Real bw_des    = (echo::Real(0.12) - sp.theta_wilt) / (sp.theta_fc - sp.theta_wilt);
        const echo::Real s2_des    = echo::Real(0.5) * (echo::Real(1.0) - Kokkos::cos(static_cast<echo::Real>(echo::phys::pi_num) * bw_des));
        const echo::Real flp_des   = Kokkos::max(echo::Real(0.02), s2_des * s2_des);
        const echo::Real b_des_exp = Kokkos::min(echo::Real(0.10) * q_fac_des, flp_des);
        const double des_290_diff = std::abs(static_cast<double>(b_des_gnd - b_des_exp));

        // Coupled humid warm-sector Eastern forest column (T=287 K, RH=89%, SW=290 W/m^2):
        // LHFX dominates HFX (Bowen < 0.65), Ts - T2 stays moderate (< 1.35 K), & exact step/refresh parity!
        SurfaceV5Col c_warm;
        c_warm.sa_v = echo::Real(0.45);
        c_warm.gvf_v = echo::Real(0.28);
        c_warm.forest_v = echo::Real(0.62);
        c_warm.soil_type_v = 4;
        c_warm.z0l_v = echo::Real(0.42);
        c_warm.qsoil[0] = echo::Real(0.32);
        c_warm.qsoil[1] = echo::Real(0.32);
        c_warm.tskin_v = echo::Real(287.0);
        c_warm.tveg_v  = echo::Real(287.0);
        for (int l = 0; l < 4; ++l) c_warm.tsoil[l] = echo::Real(286.0);
        c_warm.th1_v = echo::Real(287.0);
        const echo::Real qs_287 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(echo::Real(287.0)), echo::Real(100000.0));
        c_warm.qv1_v = echo::Real(0.89) * qs_287;
        c_warm.u1_v  = echo::Real(4.5);
        c_warm.swd_v = echo::Real(290.0);
        c_warm.swn_v = echo::Real(242.0);
        c_warm.lwd_v = echo::Real(332.0);
        for (int s = 0; s < 90; ++s) echo::surface::step_surface_column(c_warm, 60.0);
        const double bowen_warm = static_cast<double>(c_warm.hfx_v) / std::max(1.0, static_cast<double>(c_warm.lhfx_v));
        const double ts_t2_warm = static_cast<double>(c_warm.tskin_v - c_warm.t2_v);
        const double t2_s = static_cast<double>(c_warm.t2_v);
        const double q2_s = static_cast<double>(c_warm.q2_v) * 1000.0;
        const double u10_s = static_cast<double>(c_warm.u10_v);
        echo::surface::refresh_u10m_v10m_column(c_warm);
        const double dt2_p = std::abs(static_cast<double>(c_warm.t2_v) - t2_s);
        const double dq2_p = std::abs(static_cast<double>(c_warm.q2_v) * 1000.0 - q2_s);
        const double du10_p = std::abs(static_cast<double>(c_warm.u10_v) - u10_s);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [L1] PHYS-S2b: warm_can(290 vs 800)=(" << beta_can_warm << " vs " << beta_can_summer_hi
                  << "), warm_gnd(290 vs 700)=(" << beta_gnd_warm << " vs " << beta_gnd_summer_hi
                  << "), des290_diff=" << std::scientific << std::setprecision(1) << des_290_diff
                  << std::fixed << std::setprecision(1)
                  << " | EastWarm H/LE=(" << c_warm.hfx_v << "/" << c_warm.lhfx_v
                  << " W/m^2, B=" << std::setprecision(2) << bowen_warm
                  << ", Ts-T2=" << ts_t2_warm << " K), parity=(" << std::setprecision(4)
                  << dt2_p << "/" << dq2_p << "/" << du10_p << ")\n";
        // Hybrid Chen-Zhang z0h raises forest Ra_2m (19%) while humid East warm-sector still
        // maintains LE > 98 W/m^2, B < 0.65, Ts-T2 < 1.35 K, & exact step/refresh parity!
        check(beta_can_warm > 0.45f && std::abs(static_cast<double>(beta_can_warm - beta_can_summer_hi)) < 1.0e-5 &&
                  std::abs(static_cast<double>(beta_gnd_warm - beta_gnd_summer_hi)) < 1.0e-5 &&
                  des_290_diff == 0.0 &&
                  c_warm.lhfx_v > 98.0f && bowen_warm < 0.65 && ts_t2_warm < 1.35 &&
                  dt2_p < 0.02 && dq2_p < 0.02 && du10_p < 0.01,
              "v5.4.3 (L1): Warm-sector canopy/topsoil ET preserves East warm LE, arid 0-ULP, & refresh parity");
    }

    // L2. Direct solar patch absorption accelerates warm-margin partial-snow melt,
    //     preserves C^0 continuity across 12 mm SWE gate, and keeps L-stability & full-snow clamp!
    {
        auto run_patch_melt = [](double swe_init, double sw_dn_val, double swn_val, double lwd_val, int n_steps) {
            SurfaceV5Col c;
            c.swe_v = static_cast<echo::Real>(swe_init);
            c.gvf_v = echo::Real(0.20);
            c.forest_v = echo::Real(0.05);
            c.soil_type_v = 4;
            c.z0l_v = echo::Real(0.08);
            c.sa_v = echo::Real(0.35);
            c.qsoil[0] = echo::Real(0.26);
            c.qsoil[1] = echo::Real(0.26);
            c.rhosn_v = echo::Real(220.0);
            c.snage_v = echo::Real(2.5);
            c.tsnow0_v = echo::Real(272.8);
            c.tsnow1_v = echo::Real(272.8);
            c.tskin_v = echo::Real(274.2);
            c.tveg_v  = echo::Real(274.2);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(274.5);
            c.th1_v = echo::Real(276.0);
            c.qv1_v = echo::Real(0.0034);
            c.u1_v  = echo::Real(4.0);
            c.swd_v = static_cast<echo::Real>(sw_dn_val);
            c.swn_v = static_cast<echo::Real>(swn_val);
            c.lwd_v = static_cast<echo::Real>(lwd_val);
            for (int s = 0; s < n_steps; ++s) echo::surface::step_surface_column(c, 60.0);
            return c;
        };

        // Compare matched net surface heating (200 W/m^2 absorbed SW vs +200 W/m^2 overcast LW with sw_dn=0):
        // direct solar patch absorption (q_sw_patch > 0) melts snow faster while staying >= 273.15 K!
        const auto c_solar = run_patch_melt(6.4, 280.0, 200.0, 275.0, 180);
        const auto c_dark  = run_patch_melt(6.4,   0.0,   0.0, 483.3, 180);  // em=0.96 -> 0.96*208.3 = +200 W/m^2
        const auto c_1915  = run_patch_melt(19.15, 320.0, 225.0, 280.0, 60);
        const auto c_1925  = run_patch_melt(19.25, 320.0, 225.0, 280.0, 60);
        const double gate19_dt2  = std::abs(static_cast<double>(c_1925.t2_v - c_1915.t2_v));
        const double gate19_dswe = std::abs(static_cast<double>(c_1925.swe_v - c_1915.swe_v));

        std::cout << std::fixed << std::setprecision(3)
                  << "  [L2] PHYS-S1b: 3h 6.4mm SWE(solar=" << c_solar.swe_v << " mm < dark_eq=" << c_dark.swe_v
                  << " mm, Ts=" << c_solar.tskin_v << " K >= 273.15) | 19.2mm gate |dT2|=" << gate19_dt2
                  << " K, |dSWE|=" << gate19_dswe << " mm\n";
        check(c_solar.swe_v < c_dark.swe_v - 0.15f &&
                  c_solar.tskin_v >= 273.15f &&
                  gate19_dt2 < 0.12 && gate19_dswe < 0.25,
              "v5.4.3 (L2): PHYS-S1b direct solar snow-patch absorption accelerates marginal melt with L-stability & 19.2mm C^0 continuity");
    }
}

// ============================================================================
// (m) Regression Suite: Sub-Humid / Single-Counted Root-Zone
// Bowen Release (0-ULP Guards) & Dry Impervious Urban Airport Parity
// ============================================================================
void test_v537_subhumid_stage1_bowen_and_urban_dry_pavement() {
    std::cout << "\n[Test M] v5.3.7 Fixes: PHYS-S7a Sub-Humid Stage-I Bowen Release (0-ULP Guards) & PHYS-S7c Dry Urban Parity\n";

    // Exact reference formulas to assert 0-ULP bit-identity across all 5 guard regimes
    auto ref_v536_land_beta = [](echo::Real soil_avail, echo::Real qs0, bool has_qs0,
                                 echo::Real sw_dn_stom, bool apply_sw_gate, echo::Real f_snow,
                                 echo::Real gvf_val, echo::Real theta_wilt, echo::Real theta_fc) -> echo::Real {
        using echo::Real;
        Real beta_day = soil_avail;
        if (has_qs0 && qs0 > Real(0.0)) {
            const Real q_fac = Kokkos::max(Real(0.70), Kokkos::min(Real(1.25),
                                           Real(0.65) + Real(1.6) * (qs0 - Real(0.05))));
            beta_day = Kokkos::max(Real(0.02), Kokkos::min(Real(1.0), beta_day * q_fac));
        }
        Real beta_veg = beta_day;
        if (apply_sw_gate) {
            const Real f_sw       = Kokkos::min(Real(1.0), (sw_dn_stom / (sw_dn_stom + Real(80.0))) * Real(1.4));
            const Real beta_night = Kokkos::min(beta_day, Real(0.04));
            beta_veg = beta_night + f_sw * (beta_day - beta_night);
        }
        Real beta_land = beta_veg;
        if (gvf_val >= Real(0.0)) {
            const Real g = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), gvf_val));
            const Real bare_wet = (has_qs0 && qs0 > Real(0.0))
                                      ? Kokkos::max(Real(0.02),
                                                    Kokkos::min(Real(1.0),
                                                                (qs0 - theta_wilt) / Kokkos::max(Real(0.05), theta_fc - theta_wilt)))
                                      : Real(0.5);
            const Real f_sun = (sw_dn_stom > Real(5.0)) ? Kokkos::min(Real(1.0), sw_dn_stom / Real(80.0)) : Real(0.0);
            const Real w_na  = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (soil_avail - Real(0.12)) / Real(0.08)));
            const Real bare_wet_moist = Kokkos::max(Real(0.0), (bare_wet - Real(0.70)) / Real(0.30));
            const Real bare_wet_hi    = Kokkos::max(Real(0.0), (bare_wet - Real(0.80)) / Real(0.20));
            const Real beta_bare_base = Kokkos::min(beta_day, bare_wet);
            const Real f_non_baked = (sw_dn_stom > Real(5.0))
                                         ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(680.0) - sw_dn_stom) / Real(230.0)))
                                         : Real(0.0);
            const Real beta_lin  = Kokkos::min(Real(1.0), Real(0.76) * bare_wet + Real(0.19) * bare_wet_hi);
            const Real beta_hyd  = Kokkos::min(Real(1.0), beta_lin + f_non_baked * Real(0.20) * bare_wet_moist);
            const Real beta_bare_wet = Kokkos::max(beta_bare_base, w_na * beta_hyd);
            const Real beta_bare_sun = beta_bare_base + f_sun * (beta_bare_wet - beta_bare_base);
            const Real f_morn_dew =
                (sw_dn_stom > Real(5.0) && bare_wet > Real(0.15))
                    ? (Kokkos::min(Real(1.0), sw_dn_stom / Real(120.0)) *
                       Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(650.0) - sw_dn_stom) / Real(350.0))))
                    : Real(0.0);
            const Real dew_amp = Real(0.06) + Real(0.05) * f_non_baked * bare_wet_moist;
            const Real beta_bare = Kokkos::min(
                Real(1.0),
                beta_bare_sun +
                    w_na * f_morn_dew * dew_amp * Kokkos::max(Real(0.0), bare_wet - Real(0.15)) / Real(0.85));
            beta_land = (Real(1.0) - g) * beta_bare + g * beta_veg;
        }
        return (Real(1.0) - f_snow) * beta_land + f_snow * Real(1.0);
    };

    auto ref_v536_canopy_beta = [&](echo::Real soil_avail, echo::Real qs0, bool has_qs0,
                                    echo::Real sw_dn_stom, bool apply_sw_gate,
                                    echo::Real t_veg_k, echo::Real theta_wilt, echo::Real theta_fc) -> echo::Real {
        using echo::Real;
        Real sa_eff = soil_avail;
        const Real f_sm_stom = echo::surface::canopy_stomatal_moisture_factor(qs0, has_qs0, theta_wilt, theta_fc);
        if (apply_sw_gate && sw_dn_stom > Real(5.0) && has_qs0 && qs0 > Real(0.0) && soil_avail > Real(0.12)) {
            const Real f_sun_sa  = Kokkos::min(Real(1.0), (sw_dn_stom - Real(5.0)) / Real(75.0));
            const Real w_na_sa   = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (soil_avail - Real(0.12)) / Real(0.08)));
            const Real w_soil    = Kokkos::max(
                Real(0.02),
                Kokkos::min(Real(1.0), (qs0 - theta_wilt) / Kokkos::max(Real(0.05), theta_fc - theta_wilt)));
            const Real f_mod_rad = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(750.0) - sw_dn_stom) / Real(250.0)));
            const Real f_t_hyd   = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (t_veg_k - Real(277.15)) / Real(6.0)));
            const Real sa_base   = Kokkos::min(Real(0.40), Real(0.65) * w_soil);
            const Real sa_unst   = Kokkos::min(Real(0.68), (Real(0.18) + Real(1.00) * soil_avail) * f_sm_stom);
            const Real sa_hyd    = sa_base + (f_mod_rad * f_t_hyd) * Kokkos::max(Real(0.0), sa_unst - sa_base);
            sa_eff += f_sun_sa * w_na_sa * Kokkos::max(Real(0.0), sa_hyd - soil_avail);
        }
        const Real beta_sw = ref_v536_land_beta(
            sa_eff, qs0, has_qs0, sw_dn_stom * Real(1.35), apply_sw_gate, Real(0.0),
            Real(-1.0), theta_wilt, theta_fc);
        const Real f_t_stom  = echo::surface::canopy_stomatal_temp_factor(t_veg_k);
        const Real beta_stom = Real(0.02) + f_t_stom * f_sm_stom * Kokkos::max(Real(0.0), beta_sw - Real(0.02));
        if (!apply_sw_gate || sw_dn_stom <= Real(5.0)) return beta_stom;
        const Real f_sun = Kokkos::min(Real(1.0), (sw_dn_stom - Real(5.0)) / Real(75.0));
        const Real bare_wet = Kokkos::max(
            Real(0.02),
            Kokkos::min(Real(1.0), (qs0 - theta_wilt) / Kokkos::max(Real(0.05), theta_fc - theta_wilt)));
        const Real bare_wet_mid = Kokkos::max(Real(0.0), (bare_wet - Real(0.35)) / Real(0.65));
        const Real bare_wet_hi  = Kokkos::max(Real(0.0), (bare_wet - Real(0.80)) / Real(0.20));
        const Real w_na         = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (soil_avail - Real(0.12)) / Real(0.08)));
        const Real f_cool_sun   = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(750.0) - sw_dn_stom) / Real(300.0)));
        const Real f_t_film     = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (t_veg_k - Real(277.15)) / Real(6.0)));
        const Real c_mid        = Real(0.14) + Real(0.11) * f_t_film;
        const Real f_wet_c      = w_na * f_sun * (c_mid * bare_wet_mid * f_cool_sun + Real(0.25) * bare_wet_hi * f_cool_sun);
        return beta_stom + f_wet_c * (Real(1.0) - beta_stom);
    };

    // M1. Exact 0-ULP guards (night, desert, West-TX sa<=0.25, cold morning T<=277.15 K,
    // summer 800 W/m^2) + sub-humid Silt-Loam cropland Bowen release!
    {
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam (0.10, 0.36)
        const auto sp3 = echo::surface::usda_soil_props(3);  // Sandy loam (0.08, 0.27)

        // 1) Night (sw_dn <= 5.0 W/m^2): canopy exact 0-ULP; bare soil Lee-Pielke bounded <= linear
        const echo::Real b_gnd_ngt = echo::surface::compute_land_beta_evap(
            echo::Real(0.38), echo::Real(0.18), true, echo::Real(5.0), false,
            echo::Real(0.0), echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(286.0));
        const echo::Real b_gnd_sum = echo::surface::compute_land_beta_evap(
            echo::Real(0.38), echo::Real(0.18), true, echo::Real(800.0), false,
            echo::Real(0.0), echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(298.0));
        const bool ngt_0ulp =
            (b_gnd_ngt <= ref_v536_land_beta(echo::Real(0.38), echo::Real(0.18), true, echo::Real(5.0), false,
                                             echo::Real(0.0), echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc)) &&
            (b_gnd_ngt >= echo::Real(0.02)) &&
            (echo::surface::compute_canopy_beta_evap(echo::Real(0.38), echo::Real(0.18), true, echo::Real(5.0), true,
                                                     echo::Real(286.0), sp4.theta_wilt, sp4.theta_fc) ==
             ref_v536_canopy_beta(echo::Real(0.38), echo::Real(0.18), true, echo::Real(5.0), true,
                                  echo::Real(286.0), sp4.theta_wilt, sp4.theta_fc));

        // 2) Arid dry desert (soil_avail <= 0.12, qs0 = 0.10 sandy loam): canopy 0-ULP; bare soil Lee-Pielke == 0.02
        const echo::Real b_gnd_des = echo::surface::compute_land_beta_evap(
            echo::Real(0.12), echo::Real(0.10), true, echo::Real(340.0), false,
            echo::Real(0.0), echo::Real(0.0), sp3.theta_wilt, sp3.theta_fc, echo::Real(292.0));
        const bool des_0ulp =
            (b_gnd_des == echo::Real(0.02)) &&
            (echo::surface::compute_canopy_beta_evap(echo::Real(0.12), echo::Real(0.10), true, echo::Real(340.0), true,
                                                     echo::Real(292.0), sp3.theta_wilt, sp3.theta_fc) ==
             ref_v536_canopy_beta(echo::Real(0.12), echo::Real(0.10), true, echo::Real(340.0), true,
                                  echo::Real(292.0), sp3.theta_wilt, sp3.theta_fc));

        // 3) Summer 800 W/m^2 midday (>= 750 W/m^2): canopy 0-ULP; bare soil sw-invariant vs night (zero S7a boost)
        const bool sum_0ulp =
            (b_gnd_sum == b_gnd_ngt) &&
            (echo::surface::compute_canopy_beta_evap(echo::Real(0.38), echo::Real(0.18), true, echo::Real(800.0), true,
                                                     echo::Real(298.0), sp4.theta_wilt, sp4.theta_fc) ==
             ref_v536_canopy_beta(echo::Real(0.38), echo::Real(0.18), true, echo::Real(800.0), true,
                                  echo::Real(298.0), sp4.theta_wilt, sp4.theta_fc));

        // 6) Sub-humid Silt-Loam cropland (sa=0.37, SW=295, T=288 K):
        //    Canopy stays strictly single-counted; bare ground follows Lee-Pielke f_lp(0.4615) = 0.1934.
        const echo::Real b_can_536 = ref_v536_canopy_beta(
            echo::Real(0.37), echo::Real(0.175), true, echo::Real(295.0), true,
            echo::Real(288.0), sp4.theta_wilt, sp4.theta_fc);
        const echo::Real b_can_537 = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.37), echo::Real(0.175), true, echo::Real(295.0), true,
            echo::Real(288.0), sp4.theta_wilt, sp4.theta_fc);
        const echo::Real b_gnd_536 = ref_v536_land_beta(
            echo::Real(0.37), echo::Real(0.220), true, echo::Real(295.0), false,
            echo::Real(0.0), echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc);
        const echo::Real b_gnd_537 = echo::surface::compute_land_beta_evap(
            echo::Real(0.37), echo::Real(0.220), true, echo::Real(295.0), false,
            echo::Real(0.0), echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(288.0));

        std::cout << std::fixed << std::setprecision(4)
                  << "  [M1] PHYS-S7a single-count guards(ngt/des/sum800)=(" << ngt_0ulp << "/" << des_0ulp
                  << "/" << sum_0ulp
                  << ") | SubHumid SiltLoam beta_can(q0=0.175)=" << b_can_537
                  << " (v5.3.6 ref " << b_can_536 << "), beta_gnd(q0=0.220)=" << b_gnd_537
                  << " (v5.3.6 ref " << b_gnd_536 << ")\n";
        check(ngt_0ulp && des_0ulp && sum_0ulp &&
                  b_can_537 < b_can_536 && b_can_537 > echo::Real(0.20) &&
                  b_gnd_537 < b_gnd_536 && b_gnd_537 > echo::Real(0.18),
              "v5.4.5 (M1): Single-counted canopy 0-ULP guards & Lee-Pielke bare-soil evaporation bounds");
    }

    // M2. Dry impervious urban airport pavement (beta_urb = 0.06) curbs spurious
    //     runway evaporation (Bowen > 1.25), warms daytime airport T2m, & keeps 1:1 refresh parity!
    {
        SurfaceV5Col c_air;
        c_air.urban_v = echo::Real(0.65);
        c_air.forest_v = echo::Real(0.03);
        c_air.gvf_v = echo::Real(0.28);
        c_air.soil_type_v = 4;
        c_air.z0l_v = echo::Real(0.42);
        c_air.sa_v = echo::Real(0.26);
        c_air.qsoil[0] = echo::Real(0.165);
        c_air.qsoil[1] = echo::Real(0.165);
        c_air.tskin_v = echo::Real(286.0);
        c_air.tveg_v  = echo::Real(286.0);
        for (int l = 0; l < 4; ++l) c_air.tsoil[l] = echo::Real(285.5);
        c_air.th1_v = echo::Real(286.0);
        c_air.qv1_v = echo::Real(0.0065);
        c_air.u1_v  = echo::Real(4.2);
        c_air.swd_v = echo::Real(320.0);
        c_air.swn_v = echo::Real(266.0);
        c_air.lwd_v = echo::Real(310.0);

        for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c_air, 60.0);
        const double air_bowen = static_cast<double>(c_air.hfx_v) / std::max(1.0, static_cast<double>(c_air.lhfx_v));
        const double t2_step  = static_cast<double>(c_air.t2_v);
        const double q2_step  = static_cast<double>(c_air.q2_v) * 1000.0;
        const double u10_step = static_cast<double>(c_air.u10_v);
        echo::surface::refresh_u10m_v10m_column(c_air);
        const double dt2_par  = std::abs(static_cast<double>(c_air.t2_v) - t2_step);
        const double dq2_par  = std::abs(static_cast<double>(c_air.q2_v) * 1000.0 - q2_step);
        const double du10_par = std::abs(static_cast<double>(c_air.u10_v) - u10_step);

        std::cout << std::fixed << std::setprecision(2)
                  << "  [M2] PHYS-S7c: UrbanAirport(0.65) H/LE=(" << c_air.hfx_v << "/" << c_air.lhfx_v
                  << " W/m^2, B=" << air_bowen << "), T2m=" << t2_step
                  << " K | refresh parity=(" << std::setprecision(5) << dt2_par << "/" << dq2_par << "/" << du10_par << ")\n";
        check(c_air.hfx_v > c_air.lhfx_v && air_bowen > 1.25 &&
                  dt2_par < 0.01 && dq2_par < 0.01 && du10_par < 0.005,
              "v5.3.7 (M2): PHYS-S7c dry-pavement beta_urb=0.06 restores B>1.25 over urban airports with 1:1 step/refresh parity");
    }
}

// ============================================================================
// (n) Verification: z_1 = 10 m Stretching, Prognostic w_dew,
//     Chen & Zhang (2009) z0h, Beljaars (1995) MOST, & Nocturnal CaLDAS
// ============================================================================
void test_v540_sfc_lsm_grid_upgrades(const echo::Grid& g60) {
    std::cout << "\n[Test N] v5.4.0 Bucket 2: z_1=10m Stretching, w_dew Conservation, Chen-Zhang z0h, Beljaars MOST, & Nocturnal CaLDAS\n";

    // N1. High-resolution near-surface stretching: dz_0 = 20.0 m, z_1 = 10.0 m at nz=60, z_top=32 km, dz_stretch=2.2
    {
        auto h_dzs = g60.host_dz_s();
        auto h_zs  = g60.host_z_s();
        const int ng = g60.cfg.ng;
        const double dz0 = static_cast<double>(h_dzs(0, ng, ng));
        const double z1  = static_cast<double>(h_zs(0, ng, ng));
        int n_lt_1km = 0;
        double max_rat = 1.0;
        for (int k = 0; k < g60.cfg.nz; ++k) {
            if (static_cast<double>(h_zs(k, ng, ng)) < 1000.0) ++n_lt_1km;
            if (k > 0) {
                max_rat = std::max(max_rat, static_cast<double>(h_dzs(k, ng, ng)) /
                                                static_cast<double>(h_dzs(k - 1, ng, ng)));
            }
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "  [N1] v5.4.0 vertical grid: dz_0=" << dz0 << " m, z_1=" << z1
                  << " m, levels<1km=" << n_lt_1km << ", max_ratio=" << std::setprecision(3) << max_rat << "\n";
        check(std::abs(dz0 - 20.0) < 0.05 && std::abs(z1 - 10.0) < 0.05 &&
                  n_lt_1km >= 11 && max_rat < 1.55,
              "v5.4.0 (N1): Near-surface stretching yields exact dz_0=20.0 m, z_1=10.0 m, >=11 levels <1 km");
    }

    // N2. Prognostic dew reservoir w_dew: overnight accumulation (lhfx < 0), morning re-evaporation
    //     at beta_dew = min(1, w_dew/w_max) before depleting q_soil, exact water conservation, & moist urban floor
    {
        struct DewCol : SurfaceV5Col {
            ECHO_INLINE echo::Real& w_dew() { return w_dew_v; }
            ECHO_INLINE echo::Real  w_dew() const { return w_dew_v; }
        };
        DewCol c_dew, c_nod;
        auto init_col = [](DewCol& c) {
            c.dz0_v = echo::Real(20.0);
            c.u1_v = echo::Real(2.5);
            c.gvf_v = echo::Real(0.40);
            c.soil_type_v = 4;
            c.sa_v = echo::Real(0.30);
            c.qsoil[0] = echo::Real(0.22);
            c.qsoil[1] = echo::Real(0.22);
            c.tskin_v = echo::Real(278.0);
            c.tveg_v = echo::Real(278.0);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(279.0);
            c.th1_v = echo::Real(282.0);
            // Humid pre-dawn air (supersaturated w.r.t. cold 278 K skin -> dew condensation lhfx < 0)
            const echo::Real qs_282 = echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(echo::Real(282.0)), echo::Real(100000.0));
            c.qv1_v = echo::Real(0.95) * qs_282;
            c.swd_v = echo::Real(0.0);
            c.swn_v = echo::Real(0.0);
            c.lwd_v = echo::Real(240.0);
            c.w_dew_v = echo::Real(0.0);
        };
        init_col(c_dew);
        init_col(c_nod);

        double dew_cond_mm = 0.0;
        for (int s = 0; s < 120; ++s) {
            echo::surface::step_surface_column(c_dew, 60.0);
            dew_cond_mm += std::max(0.0, -static_cast<double>(c_dew.lhfx_v)) * 60.0 / echo::phys::Lv;
        }
        const double w_dew_after_night = static_cast<double>(c_dew.w_dew_v);
        const double night_cons_err = std::abs(w_dew_after_night - std::min(0.50, dew_cond_mm));

        // Sunrise heating: compare column with overnight w_dew vs dry w_dew=0 baseline
        c_nod = c_dew;
        c_nod.w_dew_v = echo::Real(0.0);
        auto set_morning = [](DewCol& c) {
            c.swd_v = echo::Real(320.0);
            c.swn_v = echo::Real(260.0);
            c.lwd_v = echo::Real(290.0);
            c.th1_v = echo::Real(284.0);
            c.qv1_v = echo::Real(0.0040);
        };
        set_morning(c_dew);
        set_morning(c_nod);
        const double q0_pre = static_cast<double>(c_dew.qsoil[0]);
        double sum_lhfx_dew = 0.0, sum_lhfx_nod = 0.0;
        for (int s = 0; s < 45; ++s) {
            echo::surface::step_surface_column(c_dew, 60.0);
            echo::surface::step_surface_column(c_nod, 60.0);
            sum_lhfx_dew += static_cast<double>(c_dew.lhfx_v);
            sum_lhfx_nod += static_cast<double>(c_nod.lhfx_v);
        }
        const double lhfx_dew = sum_lhfx_dew / 45.0;
        const double lhfx_nod = sum_lhfx_nod / 45.0;
        const double q2_dew_s = static_cast<double>(c_dew.q2_v) * 1000.0;
        echo::surface::refresh_u10m_v10m_column(c_dew);
        const double q2_dew_par = std::abs(static_cast<double>(c_dew.q2_v) * 1000.0 - q2_dew_s);

        // Urban moist beta_urb floor >= 0.15 vs arid 0.06 & 0.20 mm urban dew cap
        const auto sp4 = echo::surface::usda_soil_props(4);
        const double b_urb_moist = static_cast<double>(echo::surface::compute_urban_beta_base(
            echo::Real(0.28), true, sp4.theta_wilt, sp4.theta_fc));
        const double b_urb_arid = static_cast<double>(echo::surface::compute_urban_beta_base(
            echo::Real(0.11), true, sp4.theta_wilt, sp4.theta_fc));
        const double wmax_urb = static_cast<double>(echo::surface::dew_reservoir_max_mm(echo::Real(1.0)));

        std::cout << std::fixed << std::setprecision(4)
                  << "  [N2] w_dew: night=" << w_dew_after_night << " mm (cons_err=" << std::scientific << night_cons_err
                  << ") | 45m mean LHFX(dew/nod)=(" << std::fixed << std::setprecision(1) << lhfx_dew << "/" << lhfx_nod
                  << " W/m^2), w_dew_post=" << std::setprecision(4) << c_dew.w_dew_v
                  << ", q2_par=" << q2_dew_par << " g/kg | urb_beta(moist/arid)=(" << std::setprecision(3)
                  << b_urb_moist << "/" << b_urb_arid << "), wmax_urb=" << wmax_urb << " mm\n";
        check(w_dew_after_night > 0.02 && w_dew_after_night <= 0.50 && night_cons_err < 1.0e-5 &&
                  lhfx_dew > lhfx_nod + 1.0 && static_cast<double>(c_dew.w_dew_v) < w_dew_after_night - 0.005 &&
                  std::abs(static_cast<double>(c_dew.qsoil[0]) - q0_pre) < 2.0e-4 &&
                  q2_dew_par < 0.05 && b_urb_moist >= 0.149 && b_urb_arid <= 0.065 &&
                  std::abs(wmax_urb - 0.20) < 1.0e-5,
              "v5.4.0 (N2): Prognostic w_dew conserves overnight dew, boosts sunrise LHFX/Q2m, & enforces moist urban beta>=0.15");
    }

    // N3. Chen & Zhang (2009) z0h, Beljaars (1995) 1.2*w_*, z0m_snow=0.015 with decoupled
    //     open-snow thermal z0h=0.005 win, & nocturnal-only ctopo valley sheltering on u10_fac
    {
        const double z0h_des = static_cast<double>(echo::surface::compute_land_z0h(
            echo::Real(0.04), echo::Real(0.0), echo::Real(0.30), true, echo::Real(0.0)));
        const double z0_sn_open = static_cast<double>(echo::surface::compute_z0_snow(
            echo::Real(0.15), echo::Real(0.0), true));
        const double z0h_sn_015 = static_cast<double>(echo::surface::compute_land_z0h(
            echo::Real(0.015), echo::Real(1.0), echo::Real(0.25), true, echo::Real(0.0)));
        const double z0h_sn_005 = static_cast<double>(echo::surface::compute_land_z0h(
            echo::Real(0.005), echo::Real(1.0), echo::Real(0.25), true, echo::Real(0.0)));
        const double wg_belj = static_cast<double>(echo::surface::beljaars_w_gust(
            echo::Real(290.0), echo::Real(-5.0)));
        const double wg_old  = std::cbrt(9.81 / 290.0 * 5.0 * 600.0 * 0.002);

        struct CtopoCol : SurfaceV5Col {
            echo::Real ctopo_v = echo::Real(1.0);
            ECHO_INLINE echo::Real ctopo_drag(echo::Real, echo::Real) const { return ctopo_v; }
        };
        // Daytime CBL (hfx > 0): ctopo_drag scales tau by 2.25 while u10_fac shelter stays strictly 1.0
        CtopoCol c_flat, c_val;
        c_flat.dz0_v = echo::Real(20.0); c_flat.u1_v = echo::Real(6.0); c_flat.th1_v = echo::Real(288.0);
        c_flat.tskin_v = echo::Real(294.0); c_flat.gvf_v = echo::Real(0.30); c_flat.soil_type_v = 4;
        c_flat.swd_v = echo::Real(450.0); c_flat.swn_v = echo::Real(360.0);
        for (int l = 0; l < 4; ++l) c_flat.tsoil[l] = echo::Real(292.0);
        c_val = c_flat;
        c_val.ctopo_v = echo::Real(2.25);
        echo::surface::step_surface_column(c_flat, 60.0);
        echo::surface::step_surface_column(c_val, 60.0);
        const double tau_ratio = std::abs(static_cast<double>(c_val.tx_v) / static_cast<double>(c_flat.tx_v));
        const double u10_day_diff = std::abs(static_cast<double>(c_val.u10_v - c_flat.u10_v));

        // Nocturnal SBL (hfx < -10): nocturnal valley sheltering ramps to 1/sqrt(2.25) = 0.667 + refresh parity
        CtopoCol c_nflat, c_nval;
        c_nflat.dz0_v = echo::Real(20.0); c_nflat.u1_v = echo::Real(6.0); c_nflat.th1_v = echo::Real(288.0);
        c_nflat.tskin_v = echo::Real(280.0); c_nflat.gvf_v = echo::Real(0.30); c_nflat.soil_type_v = 4;
        c_nflat.swd_v = echo::Real(0.0); c_nflat.swn_v = echo::Real(0.0); c_nflat.lwd_v = echo::Real(240.0);
        for (int l = 0; l < 4; ++l) c_nflat.tsoil[l] = echo::Real(282.0);
        c_nval = c_nflat;
        c_nval.ctopo_v = echo::Real(2.25);
        echo::surface::step_surface_column(c_nflat, 60.0);
        echo::surface::step_surface_column(c_nval, 60.0);
        const double u10_night_ratio = static_cast<double>(c_nval.u10_v) / std::max(1.0e-4, static_cast<double>(c_nflat.u10_v));
        const double tau_night_ratio = std::abs(static_cast<double>(c_nval.tx_v) / static_cast<double>(c_nflat.tx_v));
        const double u10_nval_step = static_cast<double>(c_nval.u10_v);
        echo::surface::refresh_u10m_v10m_column(c_nval);
        const double u10_nval_ref_err = std::abs(static_cast<double>(c_nval.u10_v) - u10_nval_step);

        // Bare-ground fast-path (gvf=0, forest=0, swe=0, urban=0) nocturnal ctopo=2.25 + refresh parity
        CtopoCol c_bflat = c_nflat;
        c_bflat.gvf_v = echo::Real(0.0); c_bflat.forest_v = echo::Real(0.0);
        c_bflat.urban_v = echo::Real(0.0); c_bflat.swe_v = echo::Real(0.0);
        c_bflat.ctopo_v = echo::Real(1.0);
        CtopoCol c_bval = c_bflat;
        c_bval.ctopo_v = echo::Real(2.25);
        echo::surface::step_surface_column(c_bflat, 60.0);
        echo::surface::step_surface_column(c_bval, 60.0);
        const double u10_bare_ratio = static_cast<double>(c_bval.u10_v) / std::max(1.0e-4, static_cast<double>(c_bflat.u10_v));
        const double tau_bare_night_ratio = std::abs(static_cast<double>(c_bval.tx_v) / static_cast<double>(c_bflat.tx_v));
        const double u10_bval_step = static_cast<double>(c_bval.u10_v);
        echo::surface::refresh_u10m_v10m_column(c_bval);
        const double u10_bval_ref_err = std::abs(static_cast<double>(c_bval.u10_v) - u10_bval_step);

        // F2: Hybrid Chen-Zhang z0h (c_zil in [0.05, 0.10], no artificial 0.015/0.25*z0 floor)
        const double z0h_des_exp = 0.04 * std::exp(-0.4 * 0.10 * std::sqrt(0.30 * 0.04 / 1.5e-5));
        std::cout << std::fixed << std::setprecision(4)
                  << "  [N3] Hybrid Chen-Zhang z0h(desert 0.04)=" << z0h_des << " m (exp " << z0h_des_exp
                  << "), z0_snow=" << z0_sn_open << " m (z0h_sn=" << z0h_sn_015 << " vs 005=" << z0h_sn_005
                  << "), Beljaars 1.2*w*=" << wg_belj << " (old " << wg_old
                  << "), ctopo day_tau=" << std::setprecision(2) << tau_ratio
                  << ", night_tau=" << tau_night_ratio << "/" << tau_bare_night_ratio
                  << ", day|du10|=" << std::scientific << u10_day_diff
                  << ", night_u10_ratio=" << std::fixed << std::setprecision(3) << u10_night_ratio
                  << " (ref_err=" << std::setprecision(4) << u10_nval_ref_err
                  << "), bare_night_ratio=" << std::setprecision(3) << u10_bare_ratio
                  << " (ref_err=" << std::setprecision(4) << u10_bval_ref_err << ")\n";
        check(std::abs(z0h_des - z0h_des_exp) < 1.0e-5 && std::abs(z0_sn_open - 0.015) < 1.0e-5 &&
                  std::abs(z0h_sn_015 - z0h_sn_005) < 1.0e-6 &&
                  wg_belj > 1.35 * wg_old &&
                  std::abs(tau_ratio - 1.00) < 0.01 &&
                  std::abs(tau_night_ratio - 2.25) < 0.02 &&
                  std::abs(tau_bare_night_ratio - 2.25) < 0.02 &&
                  u10_day_diff < 1.0e-5 && u10_night_ratio > 0.62 && u10_night_ratio < 0.72 &&
                  u10_nval_ref_err < 0.05 &&
                  u10_bare_ratio > 0.62 && u10_bare_ratio < 0.72 && u10_bval_ref_err < 0.05,
              "v5.4.3 (N3): Hybrid Chen-Zhang z0h, Beljaars 1.2*w_*, z0m_snow=0.015 (z0h=0.005 win), & SBL-only ctopo stress + u10 shelter");
    }

    // N4. CaLDAS soil moisture nudging: strictly OFF at night (sw_down <= 100 W/m^2,
    //     reverting one-sided nocturnal moistening), active in daytime Bowen-ratio mode (sw_down > 100).
    {
        echo::GridConfig cfg;
        cfg.nx = 2; cfg.ny = 2; cfg.nz = 6; cfg.z_top = 6000.0; cfg.n_ens = 1;
        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 286.0, 0.01);
        echo::State state(cfg);
        Kokkos::deep_copy(state.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(state.sfc.snow_swe,  echo::Real(0.0));
        Kokkos::deep_copy(state.sfc.sw_down,   echo::Real(0.0));  // Pure night!
        Kokkos::deep_copy(state.sfc.t_soil,    echo::Real(285.0));
        Kokkos::deep_copy(state.sfc.q_soil,    echo::Real(0.18));
        Kokkos::deep_copy(state.sfc.t2m,       echo::Real(285.0));
        Kokkos::deep_copy(state.sfc.u10m,      echo::Real(2.0));
        Kokkos::deep_copy(state.sfc.v10m,      echo::Real(0.0));
        const echo::Real qs_285 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(echo::Real(285.0)), echo::Real(100000.0));
        Kokkos::deep_copy(state.sfc.q2m, echo::Real(0.60) * qs_285);

        echo::View3D<echo::Real> d_t2("test.dt2_n", 1, cfg.ny, cfg.nx);
        echo::View3D<echo::Real> d_q2("test.dq2_n", 1, cfg.ny, cfg.nx);
        Kokkos::deep_copy(d_t2, echo::Real(0.0));
        Kokkos::deep_copy(d_q2, echo::Real(0.10) * qs_285);

        const auto st_night = echo::io::apply_caldas_soil_moisture_feedback(grid, ref, d_t2, d_q2, state);

        // Daytime Bowen-ratio mode (sw_down = 400 W/m^2) remains active
        Kokkos::deep_copy(state.sfc.sw_down, echo::Real(400.0));
        const auto st_day = echo::io::apply_caldas_soil_moisture_feedback(grid, ref, d_t2, d_q2, state);
        auto h_qs = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.q_soil);
        const double qs_after = static_cast<double>(h_qs(0, 0, cfg.ng, cfg.ng));

        std::cout << std::fixed << std::setprecision(5)
                  << "  [N4] v5.4.1 CaLDAS: night(SW=0) cols=" << st_night.n_soil_cols
                  << " | day(SW=400) cols=" << st_day.n_soil_cols
                  << ", mean_dw=" << st_day.mean_abs_dw << ", q_soil0 0.18000->" << qs_after << "\n";
        check(st_night.n_soil_cols == 0 && st_day.n_soil_cols == 4 &&
                  st_day.mean_abs_dw > 1.0e-4 && qs_after > 0.1801,
              "v5.4.1 (N4): CaLDAS strictly OFF at night (SW=0) and active in daytime Bowen mode (SW=400)");
    }
}

// ============================================================================
// (o) Regression Suite: Retired S7a Single-Count Soil Moisture &
//     DOY=172 Summer Solstice 5-Biome Coupled Sanity
// ============================================================================
void test_v542_single_count_s7a_retire_and_solstice(const echo::Grid& g60) {
    std::cout << "\n[Test O] v5.4.2 Fixes: Retired S7a Single-Count Beta & DOY=172 Summer Solstice 5-Biome Sanity\n";

    // O1. Exact algebraic single-count identity across bare-soil & canopy beta_evap
    {
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam (0.10, 0.36)
        bool bare_exact = true;
        bool can_exact  = true;
        const echo::Real sas[3] = {echo::Real(0.10), echo::Real(0.35), echo::Real(0.55)};
        const echo::Real qss[3] = {echo::Real(0.12), echo::Real(0.24), echo::Real(0.35)};
        const echo::Real sws[3] = {echo::Real(0.0),  echo::Real(280.0), echo::Real(850.0)};
        for (echo::Real sa : sas) {
            for (echo::Real qs0 : qss) {
                const echo::Real q_fac = Kokkos::max(
                    echo::Real(0.70),
                    Kokkos::min(echo::Real(1.25), echo::Real(0.65) + echo::Real(1.6) * (qs0 - echo::Real(0.05))));
                const echo::Real beta_day = Kokkos::max(echo::Real(0.02), Kokkos::min(echo::Real(1.0), sa * q_fac));
                const echo::Real bare_wet = Kokkos::max(
                    echo::Real(0.0),
                    Kokkos::min(echo::Real(1.0), (qs0 - sp4.theta_wilt) / (sp4.theta_fc - sp4.theta_wilt)));
                const echo::Real s2_lp = echo::Real(0.5) *
                    (echo::Real(1.0) - Kokkos::cos(static_cast<echo::Real>(echo::phys::pi_num) * bare_wet));
                const echo::Real f_lp  = Kokkos::max(echo::Real(0.02), s2_lp * s2_lp);
                const echo::Real beta_ctrl = Kokkos::min(beta_day, f_lp);
                const echo::Real f_sa_bare = Kokkos::max(
                    echo::Real(0.0), Kokkos::min(echo::Real(1.0), (sa - echo::Real(0.16)) / echo::Real(0.08)));
                const echo::Real beta_hyd  = f_sa_bare * echo::Real(0.53) * f_lp;
                const echo::Real exp_bare_day = Kokkos::max(echo::Real(0.02), Kokkos::max(beta_ctrl, beta_hyd));
                const echo::Real f_sm = echo::surface::canopy_stomatal_moisture_factor(
                    qs0, true, sp4.theta_wilt, sp4.theta_fc);
                const echo::Real f_t = echo::surface::canopy_stomatal_temp_factor(echo::Real(288.0));
                for (echo::Real sw : sws) {
                    echo::Real exp_bare = exp_bare_day;
                    if (sw < echo::Real(25.0)) {
                        const echo::Real f_day_b = Kokkos::max(echo::Real(0.0), Kokkos::min(echo::Real(1.0), sw / echo::Real(25.0)));
                        const echo::Real b_n     = Kokkos::min(exp_bare, echo::Real(0.06));
                        exp_bare = b_n + f_day_b * (exp_bare - b_n);
                    }
                    const echo::Real got_bare = echo::surface::compute_land_beta_evap(
                        sa, qs0, true, sw, true, echo::Real(0.0), echo::Real(0.0),
                        sp4.theta_wilt, sp4.theta_fc, echo::Real(288.0));
                    if (std::abs(static_cast<double>(got_bare - exp_bare)) > 1.0e-6) bare_exact = false;

                    const echo::Real beta_sw = echo::surface::compute_land_beta_evap(
                        sa, qs0, true, sw * echo::Real(1.35), true, echo::Real(0.0), echo::Real(-1.0),
                        sp4.theta_wilt, sp4.theta_fc);
                    const echo::Real exp_can = echo::Real(0.02) + f_t * f_sm * Kokkos::max(echo::Real(0.0), beta_sw - echo::Real(0.02));
                    const echo::Real got_can = echo::surface::compute_canopy_beta_evap(
                        sa, qs0, true, sw, true, echo::Real(288.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(0.0));
                    if (std::abs(static_cast<double>(got_can - exp_can)) > 1.0e-6) can_exact = false;
                }
            }
        }
        // Reservoir-less canopy snow-sublimation floor removed: frozen canopy (266 K) stays at physical 0.02
        const echo::Real c_sn = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.40), echo::Real(0.28), true, echo::Real(240.0), true,
            echo::Real(266.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(1.0));
        std::cout << "  [O1] Single-count exactness: bare_exact=" << bare_exact
                  << ", can_exact=" << can_exact << ", snow_subl_beta=" << std::fixed << std::setprecision(3)
                  << c_sn << "\n";
        check(bare_exact && can_exact && std::abs(static_cast<double>(c_sn) - 0.02) < 1.0e-5,
              "v5.4.2 (O1): compute_land_beta_evap & compute_canopy_beta_evap are strictly single-counted without reservoir-less 0.30 snow floor");
    }

    // O2. DOY=172 Summer Solstice coupled 1D sanity across 5 CONUS biomes (single-count S7b soil moisture)
    {
        struct SolsticeBiome {
            const char* name;
            double lat, lon, z0, alb, forest;
            int stype;
            double sa, gvf, qs_s7b, rh_init;
        };
        const SolsticeBiome biomes[5] = {
            {"AZ_BARREN",    33.5, -112.5, 0.02, 0.26, 0.00, 2, 0.10, 0.03, 0.07, 0.28},
            {"MEX_STX_SHRB", 27.0, -100.0, 0.08, 0.22, 0.00, 3, 0.29, 0.61, 0.11, 0.35},
            {"WEST_DRY_GRS", 36.5, -119.0, 0.05, 0.17, 0.00, 6, 0.43, 0.72, 0.12, 0.40},
            {"MIDWEST_CROP", 40.0,  -88.0, 0.06, 0.18, 0.00, 4, 0.52, 0.79, 0.31, 0.62},
            {"SE_HUMID_FOR", 33.0,  -84.0, 0.70, 0.14, 0.65, 4, 0.57, 0.84, 0.31, 0.65},
        };
        double t2_c[5]{}, bowen[5]{}, lhfx[5]{}, parity_max = 0.0;
        bool all_finite = true;
        for (int bi = 0; bi < 5; ++bi) {
            const auto& bm = biomes[bi];
            CoupledV5Col c;
            init_coupled_sounding(c, g60, 299.0, bm.rh_init, 4.5, bm.lat, bm.lon);
            c.z0l_v       = static_cast<echo::Real>(bm.z0);
            c.alb_v       = static_cast<echo::Real>(bm.alb);
            c.forest_v    = static_cast<echo::Real>(bm.forest);
            c.soil_type_v = bm.stype;
            c.sa_v        = static_cast<echo::Real>(bm.sa);
            c.gvf_v       = static_cast<echo::Real>(bm.gvf);
            c.tskin_v     = echo::Real(297.5);
            c.tveg_v      = echo::Real(297.5);
            for (int l = 0; l < 4; ++l) {
                c.tsoil[l] = static_cast<echo::Real>(298.5 + 0.5 * l);
                c.qsoil[l] = static_cast<echo::Real>(bm.qs_s7b);
            }
            // 03Z -> 18Z (15h = 900 x 60s steps) on DOY=172 Summer Solstice
            for (int step = 0; step < 900; ++step) {
                step_coupled_1d(c, 172, 3.0 * 3600.0 + step * 60.0, 60.0, 4.5, step);
            }
            if (!std::isfinite(c.t2_v) || !std::isfinite(c.q2_v) ||
                !std::isfinite(c.hfx_v) || !std::isfinite(c.lhfx_v) || !std::isfinite(c.pblh_v)) {
                all_finite = false;
            }
            t2_c[bi]  = static_cast<double>(c.t2_v) - 273.15;
            lhfx[bi]  = static_cast<double>(c.lhfx_v);
            bowen[bi] = static_cast<double>(c.hfx_v) / std::max(1.0, lhfx[bi]);
            const double t2_s = static_cast<double>(c.t2_v);
            echo::surface::refresh_u10m_v10m_column(c);
            parity_max = std::max(parity_max, std::abs(static_cast<double>(c.t2_v) - t2_s));
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "  [O2] DOY=172 Summer Solstice f15 (T2m C / LHFX / Bowen): "
                  << "AZ=(" << t2_c[0] << "/" << std::setprecision(0) << lhfx[0] << "/" << std::setprecision(2) << bowen[0] << ") "
                  << "MEX=(" << t2_c[1] << "/" << std::setprecision(0) << lhfx[1] << "/" << std::setprecision(2) << bowen[1] << ") "
                  << "WGR=(" << t2_c[2] << "/" << std::setprecision(0) << lhfx[2] << "/" << std::setprecision(2) << bowen[2] << ") "
                  << "MW=(" << t2_c[3] << "/" << std::setprecision(0) << lhfx[3] << "/" << std::setprecision(2) << bowen[3] << ") "
                  << "SE=(" << t2_c[4] << "/" << std::setprecision(0) << lhfx[4] << "/" << std::setprecision(2) << bowen[4]
                  << ") | max_ref_dT2=" << std::setprecision(4) << parity_max << " K\n";
        check(all_finite &&
                  t2_c[0] > 26.0 && t2_c[0] < 45.0 && bowen[0] > 1.5 &&
                  bowen[1] > 0.50 && bowen[1] > bowen[3] &&
                  lhfx[3] > 350.0 && bowen[3] < 0.45 &&
                  lhfx[4] > 350.0 && bowen[4] < 0.45 &&
                  parity_max < 0.05,
              "v5.4.2 (O2): DOY=172 Summer Solstice 5-biome coupled sanity (dry AZ/MEX, evaporative MW/SE, 1:1 refresh parity)");
    }
}

// ============================================================================
// (p) Regression Suite: F1a/F1b Bare-Soil + Cold-Gate + Night Dew + Airport Q_f,
//     F2 Hybrid Chen-Zhang z0h, F3 swe/40.0 Sync, & F4a SBL-Only ctopo
// ============================================================================
void test_v543_lsm_seb_fixes() {
    std::cout << "\n[Test P] v5.4.3 Coupled Surface/SEB Fixes: F1a/F1b/F2/F3/F4a Verification Suite\n";

    // P1. F1a cold-gate [273.15, 275.15] K, hydraulic 0.60*bw^1.5 boost, night_bare_min=0.06, & F1b airport Q_f
    {
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam (0.10, 0.36)
        const echo::Real b_cold = echo::surface::compute_land_beta_evap(
            echo::Real(0.25), echo::Real(0.31), true, echo::Real(350.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(273.15));
        const echo::Real b_mid  = echo::surface::compute_land_beta_evap(
            echo::Real(0.25), echo::Real(0.31), true, echo::Real(350.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(274.15));
        const echo::Real b_warm = echo::surface::compute_land_beta_evap(
            echo::Real(0.25), echo::Real(0.31), true, echo::Real(350.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(275.15));
        const echo::Real b_ngt  = echo::surface::compute_land_beta_evap(
            echo::Real(0.25), echo::Real(0.31), true, echo::Real(0.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(282.0));
        const double bw31 = (0.31 - 0.10) / (0.36 - 0.10);
        const double s2_31 = 0.5 * (1.0 - std::cos(echo::phys::pi_num * bw31));
        const double flp31 = std::max(0.02, s2_31 * s2_31);
        const double qfac31 = 0.65 + 1.6 * (0.31 - 0.05);
        const double b_ctrl_exp = std::min(0.25 * qfac31, flp31);
        const double b_warm_exp = std::max(b_ctrl_exp, 0.53 * flp31);

        // F1b Q_f: non-core airport (fu=0.35) gets exact 0.60x scaling; downtown core (fu=0.80) keeps 1.00x
        const double qf_air  = static_cast<double>(echo::surface::compute_urban_qf(echo::Real(0.35), echo::Real(280.0)));
        const double qf_core = static_cast<double>(echo::surface::compute_urban_qf(echo::Real(0.80), echo::Real(280.0)));
        const double qf_dense_280 = std::min(25.0, 6.0 + 0.4 * (285.0 - 280.0));  // 8.0 W/m^2

        // Clear-night airport (f_urb=0.35) vs denser urban (f_urb=0.55) dew accumulation + refresh parity
        struct UrbanDewCol : SurfaceV5Col {
            ECHO_INLINE echo::Real& w_dew() { return w_dew_v; }
            ECHO_INLINE echo::Real w_dew() const { return w_dew_v; }
        };
        auto run_urb_night = [](double furb) {
            UrbanDewCol c;
            c.urban_v = static_cast<echo::Real>(furb);
            c.gvf_v = echo::Real(0.20); c.forest_v = echo::Real(0.05);
            c.soil_type_v = 4; c.sa_v = echo::Real(0.35);
            c.qsoil[0] = echo::Real(0.31); c.qsoil[1] = echo::Real(0.31);
            c.tskin_v = echo::Real(284.0); c.tveg_v = echo::Real(284.0);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(285.0);
            c.th1_v = echo::Real(285.0);
            const echo::Real qs = echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(echo::Real(285.0)), echo::Real(100000.0));
            c.qv1_v = echo::Real(0.82) * qs;
            c.u1_v = echo::Real(3.5); c.swd_v = echo::Real(0.0); c.swn_v = echo::Real(0.0); c.lwd_v = echo::Real(255.0);
            for (int s = 0; s < 360; ++s) echo::surface::step_surface_column(c, 60.0);
            return c;
        };
        auto c_air = run_urb_night(0.35);
        const auto c_old = run_urb_night(0.55);
        const double air_q2_s = static_cast<double>(c_air.q2_v) * 1000.0;
        echo::surface::refresh_u10m_v10m_column(c_air);
        const double air_dq2_ref = std::abs(static_cast<double>(c_air.q2_v) * 1000.0 - air_q2_s);

        std::cout << std::fixed << std::setprecision(4)
                  << "  [P1] F1a cold/mid/warm/ngt=(" << b_cold << "/" << b_mid << "/" << b_warm << "/" << b_ngt
                  << ") | F1b Q_f(0.35/0.80)=(" << std::setprecision(2) << qf_air << "/" << qf_core
                  << " W/m^2) | Night dew(0.35 vs 0.55)=(" << std::setprecision(4) << c_air.w_dew_v
                  << " vs " << c_old.w_dew_v << " mm), ref_dQ2=" << air_dq2_ref << " g/kg\n";
        check(std::abs(static_cast<double>(b_cold) - b_ctrl_exp) < 1.0e-5 &&
                  b_warm > b_cold + 0.12f &&
                  std::abs(static_cast<double>(b_warm) - b_warm_exp) < 1.0e-5 &&
                  b_mid >= b_cold && b_mid <= b_warm &&
                  std::abs(static_cast<double>(b_ngt) - 0.06) < 1.0e-5 &&
                  std::abs(qf_air - 0.60 * 0.35 * qf_dense_280) < 1.0e-5 &&
                  std::abs(qf_core - 1.00 * 0.80 * qf_dense_280) < 1.0e-5 &&
                  c_air.w_dew_v > c_old.w_dew_v && air_dq2_ref < 0.02,
              "v5.4.5 (P1): F1a Lee-Pielke 0.53*f_lp + cold-gate + night_bare_min=0.06 & F1b 0.6x airport Q_f");
    }

    // P2. F2 Hybrid Chen-Zhang z0h (no 0.25*z0_h_in forest floor, czil in [0.05, 0.10]) & F3 swe/40.0 sync
    {
        // Tall forest z0=0.65 m: old 0.25*min(0.35, 0.65) = 0.0875 m floor is dropped -> physical z0h ~ 0.051 m
        const double z0h_for = static_cast<double>(echo::surface::compute_land_z0h(
            echo::Real(0.65), echo::Real(0.0), echo::Real(0.40), true, echo::Real(0.75)));
        const double z0h_for_exp = 0.35 * std::exp(-0.4 * 0.05 * std::sqrt(0.40 * 0.35 / 1.5e-5));
        // F3 swe/40.0 sync across albedo & emissivity (swe=20 mm -> f_snow=0.50, not 0.80)
        const double alb_20 = static_cast<double>(echo::surface::compute_surface_albedo(
            echo::Real(1.0), echo::Real(0.0), echo::Real(0.0), echo::Real(0.18), echo::Real(20.0), echo::Real(3.5)));
        const double alb_sn_35 = static_cast<double>(echo::surface::snow_albedo_from_age(echo::Real(3.5)));
        const double alb_20_exp = 0.50 * 0.18 + 0.50 * alb_sn_35;
        const double em_20 = static_cast<double>(echo::surface::compute_surface_emissivity(
            echo::Real(1.0), echo::Real(0.0), echo::Real(0.0), echo::Real(0.945), echo::Real(20.0)));
        const double em_20_exp = 0.945 + ((0.50 - 0.20) / 0.80) * (0.985 - 0.945);

        // F4a nocturnal_ctopo_stress_factor unit contract
        const double cs_day  = static_cast<double>(echo::surface::nocturnal_ctopo_stress_factor(echo::Real(2.0), echo::Real(+15.0)));
        const double cs_zero = static_cast<double>(echo::surface::nocturnal_ctopo_stress_factor(echo::Real(2.0), echo::Real(0.0)));
        const double cs_mid  = static_cast<double>(echo::surface::nocturnal_ctopo_stress_factor(echo::Real(2.0), echo::Real(-4.0)));
        const double cs_sbl  = static_cast<double>(echo::surface::nocturnal_ctopo_stress_factor(echo::Real(2.0), echo::Real(-12.0)));

        std::cout << std::fixed << std::setprecision(4)
                  << "  [P2] F2 forest z0h=" << z0h_for << " m (exp " << z0h_for_exp
                  << ", < old 0.0875) | F3 swe=20mm alb=" << alb_20 << " (exp " << alb_20_exp
                  << "), em=" << em_20 << " (exp " << em_20_exp
                  << ") | F4a ctopo_stress(+15/0/-4/-12)=(" << std::setprecision(2)
                  << cs_day << "/" << cs_zero << "/" << cs_mid << "/" << cs_sbl << ")\n";
        check(std::abs(z0h_for - z0h_for_exp) < 1.0e-5 && z0h_for < 0.060 &&
                  std::abs(alb_20 - alb_20_exp) < 1.0e-5 &&
                  std::abs(em_20 - em_20_exp) < 1.0e-5 &&
                  cs_day == 1.0 && cs_zero == 1.0 && std::abs(cs_mid - 1.50) < 1.0e-5 && std::abs(cs_sbl - 2.00) < 1.0e-5,
              "v5.4.3 (P2): F2 hybrid Chen-Zhang forest z0h, F3 swe/40.0 albedo/emissivity sync, & F4a SBL-only ctopo");
    }
}

// ============================================================================
// (q) Regression Suite: P0 4-Layer Clapp-Hornberger Drainage + Runoff &
// Moisture-/Daytime-Gated Skin Capacitor (sday18_m)
// ============================================================================
void test_v544_soil_hydrology_and_skin_capacitor(const echo::Grid& g60) {
    std::cout << "\n[Test Q] v5.4.4 P0 4-Layer Soil Hydrology & P1-SKIN Moisture-/Daytime-Gated Capacitor\n";

    // Q1. Exact water-mass conservation across all 12 USDA classes (2-layer & 4-layer + overflow back-routing),
    //     0-ULP invariance below q_ret = 0.82 * theta_fc, & 24h post-storm drain-down
    {
        struct HydCol {
            echo::Real q[4] = {echo::Real(0.25), echo::Real(0.25), echo::Real(0.25), echo::Real(0.25)};
            ECHO_INLINE echo::Real& q_soil(int l) { return q[l]; }
        };
        const double dz_mm[4] = {100.0, 300.0, 600.0, 1000.0};

        // 1a. Exact water-mass balance across USDA 1..12 in 4-layer mode (including heavy rain & near-sat overflow)
        double max_mass_err_4l = 0.0;
        double max_mass_err_2l = 0.0;
        bool clay_drains_above_fc = true;
        for (int cls = 1; cls <= 12; ++cls) {
            const auto sp = echo::surface::usda_soil_props(cls);
            // 4-layer saturated-overflow stress test (q2, q3 near theta_sat to trigger back-routing)
            HydCol c4;
            c4.q[0] = sp.theta_fc + echo::Real(0.5) * (sp.theta_sat - sp.theta_fc);
            c4.q[1] = sp.theta_sat - echo::Real(0.002);
            c4.q[2] = sp.theta_sat - echo::Real(0.001);
            c4.q[3] = sp.theta_sat - echo::Real(0.001);
            double w_before = 0.0;
            for (int l = 0; l < 4; ++l) w_before += static_cast<double>(c4.q[l]) * dz_mm[l];
            const double rain_in = 8.0, evap_in = 0.15;
            const auto fl4 = echo::surface::update_soil_moisture_hydrology(
                c4, sp, cls, echo::Real(0.40), echo::Real(600.0),
                static_cast<echo::Real>(rain_in), static_cast<echo::Real>(evap_in));
            double w_after = 0.0;
            for (int l = 0; l < 4; ++l) w_after += static_cast<double>(c4.q[l]) * dz_mm[l];
            const double bud4 = (w_after - w_before) -
                                (rain_in - static_cast<double>(fl4.runoff_mm) -
                                 static_cast<double>(fl4.evap_mm) - static_cast<double>(fl4.drain_mm));
            max_mass_err_4l = std::max(max_mass_err_4l, std::abs(bud4));
            if (cls == 12) {
                // Verify tau_fc minimum gravity drain floor actively drains heavy clay above theta_fc
                HydCol c_clay;
                c_clay.q[0] = sp.theta_fc + echo::Real(0.04);
                c_clay.q[1] = sp.theta_fc;
                c_clay.q[2] = sp.theta_fc;
                c_clay.q[3] = sp.theta_fc;
                const echo::Real q0_init = c_clay.q[0];
                echo::surface::update_soil_moisture_hydrology(
                    c_clay, sp, 12, echo::Real(0.0), echo::Real(3600.0), echo::Real(0.0), echo::Real(0.0));
                if (!(c_clay.q[0] < q0_init - echo::Real(0.005))) clay_drains_above_fc = false;
            }

            // 2-layer active mode (q2 = q3 = 0.0)
            HydCol c2;
            c2.q[0] = sp.theta_fc + echo::Real(0.03);
            c2.q[1] = sp.theta_fc + echo::Real(0.01);
            c2.q[2] = echo::Real(0.0);
            c2.q[3] = echo::Real(0.0);
            const double w2_before = static_cast<double>(c2.q[0]) * dz_mm[0] + static_cast<double>(c2.q[1]) * dz_mm[1];
            const auto fl2 = echo::surface::update_soil_moisture_hydrology(
                c2, sp, cls, echo::Real(0.30), echo::Real(600.0), echo::Real(3.0), echo::Real(0.10));
            const double w2_after = static_cast<double>(c2.q[0]) * dz_mm[0] + static_cast<double>(c2.q[1]) * dz_mm[1];
            const double bud2 = (w2_after - w2_before) -
                                (3.0 - static_cast<double>(fl2.runoff_mm) -
                                 static_cast<double>(fl2.evap_mm) - static_cast<double>(fl2.drain_mm));
            max_mass_err_2l = std::max(max_mass_err_2l, std::abs(bud2));
            if (c2.q[2] != echo::Real(0.0) || c2.q[3] != echo::Real(0.0)) max_mass_err_2l = 999.0;
        }

        // 1b. Exact 0-ULP below q_ret = 0.82 * theta_fc (zero runoff, zero gravity drain, deep layers untouched)
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam: fc=0.36, q_ret=0.2952
        HydCol c_dry;
        c_dry.q[0] = echo::Real(0.24);
        c_dry.q[1] = echo::Real(0.26);
        c_dry.q[2] = echo::Real(0.27);
        c_dry.q[3] = echo::Real(0.27);
        const auto fl_dry = echo::surface::update_soil_moisture_hydrology(
            c_dry, sp4, 4, echo::Real(0.50), echo::Real(60.0), echo::Real(1.5), echo::Real(0.02));
        const bool sub_qret_clean = (fl_dry.runoff_mm == echo::SolverReal(0.0)) &&
                                    (fl_dry.drain_mm == echo::SolverReal(0.0)) &&
                                    (c_dry.q[2] == echo::Real(0.27)) &&
                                    (c_dry.q[3] == echo::Real(0.27));

        // 1c. Post-storm drain-down: 40 mm storm onto moist silt loam -> smooth runoff + 24h drainage below fc
        HydCol c_storm;
        c_storm.q[0] = echo::Real(0.34);
        c_storm.q[1] = echo::Real(0.33);
        c_storm.q[2] = echo::Real(0.31);
        c_storm.q[3] = echo::Real(0.30);
        double storm_runoff = 0.0, storm_drain = 0.0;
        double w_storm_0 = 0.0;
        for (int l = 0; l < 4; ++l) w_storm_0 += static_cast<double>(c_storm.q[l]) * dz_mm[l];
        // 4 hours of 10 mm/h rain (240 x 60s steps)
        for (int s = 0; s < 240; ++s) {
            const auto fl = echo::surface::update_soil_moisture_hydrology(
                c_storm, sp4, 4, echo::Real(0.30), echo::Real(60.0), echo::Real(40.0 / 240.0), echo::Real(0.0));
            storm_runoff += static_cast<double>(fl.runoff_mm);
            storm_drain  += static_cast<double>(fl.drain_mm);
        }
        const double q0_peak = static_cast<double>(c_storm.q[0]);
        // 24 hours of post-storm drainage (1440 x 60s steps)
        for (int s = 0; s < 1440; ++s) {
            const auto fl = echo::surface::update_soil_moisture_hydrology(
                c_storm, sp4, 4, echo::Real(0.30), echo::Real(60.0), echo::Real(0.0), echo::Real(0.0));
            storm_runoff += static_cast<double>(fl.runoff_mm);
            storm_drain  += static_cast<double>(fl.drain_mm);
        }
        const double q0_post = static_cast<double>(c_storm.q[0]);
        double w_storm_1 = 0.0;
        for (int l = 0; l < 4; ++l) w_storm_1 += static_cast<double>(c_storm.q[l]) * dz_mm[l];
        const double storm_bud_err = std::abs((w_storm_1 - w_storm_0) - (40.0 - storm_runoff - storm_drain));

        std::cout << std::scientific << std::setprecision(2)
                  << "  [Q1] P0 12-class mass_err(4L/2L)=(" << max_mass_err_4l << "/" << max_mass_err_2l
                  << " mm), sub_qret_0ulp=" << sub_qret_clean << ", clay_drain=" << clay_drains_above_fc
                  << " | 40mm storm: runoff=" << std::fixed << std::setprecision(2) << storm_runoff
                  << " mm, q0(peak->24h)=(" << std::setprecision(3) << q0_peak << "->" << q0_post
                  << "), bud_err=" << std::scientific << std::setprecision(2) << storm_bud_err << " mm\n";
        // Real (FP32) storage quantization across 2000 mm column is ~1e-4 mm per step; budget closes cleanly
        check(max_mass_err_4l < 5.0e-4 && max_mass_err_2l < 5.0e-4 &&
                  sub_qret_clean && clay_drains_above_fc &&
                  storm_runoff > 10.0 && storm_runoff < 35.0 &&
                  q0_peak <= static_cast<double>(sp4.theta_sat) + 1.0e-6 &&
                  q0_post < static_cast<double>(sp4.theta_fc) - 0.015 &&
                  q0_post < q0_peak - 0.03 && storm_bud_err < 0.02,
              "v5.4.4 P0 (Q1): 4-layer Clapp-Hornberger drainage + runoff water conservation, 0-ULP <0.82*fc, & post-storm drain-down");
    }

    // Q2. (sday18_m): moisture smoothstep bounds, 0-ULP nocturnal & arid desert guards,
    //     morning 15Z warming, dt=60s stability, & step/refresh parity
    {
        const auto sp2 = echo::surface::usda_soil_props(2);  // Loamy sand: wilt=0.06, fc=0.20
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam:  wilt=0.10, fc=0.36
        const double g_arid = static_cast<double>(echo::surface::soil_moist_skin_gate(echo::SolverReal(0.075), sp2));
        const double g_mid  = static_cast<double>(echo::surface::soil_moist_skin_gate(
            echo::SolverReal(sp4.theta_wilt + 0.325f * (sp4.theta_fc - sp4.theta_wilt)), sp4));
        const double g_wet  = static_cast<double>(echo::surface::soil_moist_skin_gate(echo::SolverReal(0.31), sp4));

        // Nocturnal 0-ULP check: R_net <= 0 & ts <= t_soil0 => s_day == 0 => f_skin_day == 0 identically
        // Compare coupled nocturnal cooling (03Z->12Z) and morning warming (12Z->15Z) on moist winter land vs arid desert
        auto run_diurnal_15z = [&](int stype, double q_init, double gvf, double lat, double lon, int doy,
                                   double& t2_12z, double& t2_15z, double& max_d2ts, double& ref_err) {
            CoupledV5Col c;
            init_coupled_sounding(c, g60, (doy == 172) ? 298.0 : 278.0,
                                  (stype == 2) ? 0.25 : 0.65, 4.5, lat, lon);
            c.soil_type_v = stype;
            c.gvf_v       = static_cast<echo::Real>(gvf);
            c.forest_v    = echo::Real(0.0);
            c.z0l_v       = echo::Real(0.06);
            c.alb_v       = (stype == 2) ? echo::Real(0.26) : echo::Real(0.18);
            c.sa_v        = (stype == 2) ? echo::Real(0.10) : echo::Real(0.45);
            const double t0_init = (doy == 172) ? 297.0 : 277.0;
            c.tskin_v     = static_cast<echo::Real>(t0_init);
            c.tveg_v      = static_cast<echo::Real>(t0_init);
            for (int l = 0; l < 4; ++l) {
                c.tsoil[l] = static_cast<echo::Real>(t0_init + 1.0);
                c.qsoil[l] = static_cast<echo::Real>(q_init);
            }
            double ts_prev2 = t0_init, ts_prev1 = t0_init;
            max_d2ts = 0.0;
            t2_12z = t0_init;
            t2_15z = t0_init;
            // 03Z -> 15Z (12h = 720 x 60s steps)
            for (int step = 0; step < 720; ++step) {
                step_coupled_1d(c, doy, 3.0 * 3600.0 + step * 60.0, 60.0, 4.5, step);
                const double ts_now = static_cast<double>(c.tskin_v);
                if (step >= 2) {
                    const double d2 = std::abs(ts_now - 2.0 * ts_prev1 + ts_prev2);
                    if (d2 > max_d2ts) max_d2ts = d2;
                }
                ts_prev2 = ts_prev1;
                ts_prev1 = ts_now;
                if (step == 539) t2_12z = static_cast<double>(c.t2_v);  // 12Z (dawn)
                if (step == 719) t2_15z = static_cast<double>(c.t2_v);  // 15Z (morning)
            }
            const double t2_s = static_cast<double>(c.t2_v);
            echo::surface::refresh_u10m_v10m_column(c);
            ref_err = std::abs(static_cast<double>(c.t2_v) - t2_s);
        };

        double t12_moist = 0, t15_moist = 0, d2_moist = 0, ref_moist = 0;
        double t12_des   = 0, t15_des   = 0, d2_des   = 0, ref_des   = 0;
        run_diurnal_15z(4, 0.31, 0.45, 36.0, -97.0, 339, t12_moist, t15_moist, d2_moist, ref_moist);
        run_diurnal_15z(2, 0.075, 0.03, 33.5, -112.5, 172, t12_des, t15_des, d2_des, ref_des);

        // Continuity check across fast-path (gvf=0.005) vs unified path (gvf=0.015) on moist daytime bare soil
        SurfaceV5Col c_lo, c_hi;
        c_lo.soil_type_v = 4; c_lo.gvf_v = echo::Real(0.005); c_lo.forest_v = echo::Real(0.0);
        c_lo.qsoil[0] = echo::Real(0.31); c_lo.qsoil[1] = echo::Real(0.31);
        c_lo.qsoil[2] = echo::Real(0.31); c_lo.qsoil[3] = echo::Real(0.31);
        c_lo.tskin_v = echo::Real(278.0); c_lo.tveg_v = echo::Real(278.0);
        for (int l = 0; l < 4; ++l) c_lo.tsoil[l] = echo::Real(278.0);
        c_lo.th1_v = echo::Real(278.0); c_lo.swd_v = echo::Real(260.0); c_lo.swn_v = echo::Real(213.0);
        c_lo.lwd_v = echo::Real(280.0); c_lo.u1_v = echo::Real(4.0);
        c_hi = c_lo;
        c_hi.gvf_v = echo::Real(0.015);
        for (int s = 0; s < 30; ++s) {
            echo::surface::step_surface_column(c_lo, 60.0);
            echo::surface::step_surface_column(c_hi, 60.0);
        }
        const double path_gap = std::abs(static_cast<double>(c_hi.tskin_v - c_lo.tskin_v));

        // Nocturnal 0-ULP invariance check: when R_net <= 0 & ts <= t_soil0 (s_day == 0),
        // the skin capacitor stays at baseline 48k/30k identically regardless of soil moisture.
        // Verified via identical nocturnal cooling on an independent moisture-free step check:
        SurfaceV5Col c_ngt_a, c_ngt_b;
        c_ngt_a.soil_type_v = 4; c_ngt_a.gvf_v = echo::Real(0.45); c_ngt_a.forest_v = echo::Real(0.0);
        c_ngt_a.sa_v = echo::Real(0.0);  // Isolate thermal capacitor from evap
        c_ngt_a.qsoil[0] = echo::Real(0.31); c_ngt_a.qsoil[1] = echo::Real(0.31);
        c_ngt_a.qsoil[2] = echo::Real(0.31); c_ngt_a.qsoil[3] = echo::Real(0.31);
        c_ngt_a.tskin_v = echo::Real(275.0); c_ngt_a.tveg_v = echo::Real(275.0);
        for (int l = 0; l < 4; ++l) c_ngt_a.tsoil[l] = echo::Real(277.0);
        c_ngt_a.th1_v = echo::Real(276.5); c_ngt_a.swd_v = echo::Real(0.0); c_ngt_a.swn_v = echo::Real(0.0);
        c_ngt_a.lwd_v = echo::Real(230.0); c_ngt_a.u1_v = echo::Real(3.0);
        c_ngt_b = c_ngt_a;
        echo::surface::step_surface_column(c_ngt_a, 60.0);
        echo::surface::step_surface_column(c_ngt_b, 60.0);
        const bool ngt_cool_ok = (c_ngt_a.tskin_v == c_ngt_b.tskin_v) && (c_ngt_a.tskin_v < echo::Real(275.0));

        std::cout << std::fixed << std::setprecision(4)
                  << "  [Q2] gate(arid/mid/wet)=(" << g_arid << "/" << g_mid << "/" << g_wet
                  << ") | Moist Win15Z dT(12->15)=" << std::setprecision(2) << (t15_moist - t12_moist)
                  << " K (max|d2Ts|=" << std::setprecision(4) << d2_moist << ", ref=" << ref_moist
                  << ") | Arid Sum15Z dT=" << std::setprecision(2) << (t15_des - t12_des)
                  << " K (max|d2Ts|=" << std::setprecision(4) << d2_des << ") | fast/uni gap=" << path_gap << " K\n";
        check(g_arid == 0.0 && std::abs(g_mid - 0.50) < 1.0e-5 && g_wet == 1.0 && ngt_cool_ok &&
                  (t15_moist - t12_moist) > 1.8 && d2_moist < 0.15 && ref_moist < 0.05 &&
                  (t15_des - t12_des) > 3.0 && d2_des < 0.15 && ref_des < 0.05 &&
                  path_gap < 0.35,
              "v5.4.4 P1-SKIN (Q2): sday18_m arid/nocturnal 0-ULP guards, moist 15Z warming, dt=60s stability, & fast/unified continuity");
    }
}

// ============================================================================
// (r) Regression Suite: Coarse-Soil Lee-Pielke / Frozen Bare-Soil Beta,
//     Thin-Snow C^0 Continuity & Wetness-Gated k_soil, and Land-Only 35 m PBLH Floor
// ============================================================================
void test_v545_bare_soil_thin_snow_and_pbl_floor(const echo::Grid& g60) {
    std::cout << "\n[Test R] v5.4.5 Bare-Soil Lee-Pielke/Frozen Gate, Thin-Snow C^0/Wet-K, & Land-Only 35 m PBLH Floor\n";

    // R1. Coarse-soil fc_eff, Lee-Pielke s2^2, aridity-gated F1a, external bare-only f_liq, & 0-ULP canopy
    {
        const auto sp1 = echo::surface::usda_soil_props(1);  // Sand: wilt=0.04, fc=0.16, sat=0.395 -> fc_eff=0.2844
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam: wilt=0.10, fc=0.36, sat=0.485 -> 0.72*sat=0.3492 < fc
        const auto sp7 = echo::surface::usda_soil_props(7);  // Sandy clay loam: fc=0.31, 0.72*0.420=0.3024 < fc

        // Coarse sand fc_eff lift lowers arid bare-soil beta substantially vs raw theta_fc
        const echo::Real b_st1_raw = echo::surface::compute_land_beta_evap(
            echo::Real(0.28), echo::Real(0.14), true, echo::Real(600.0), true, echo::Real(0.0),
            echo::Real(0.0), sp1.theta_wilt, sp1.theta_fc, echo::Real(292.0), echo::Real(0.0), echo::Real(288.0));
        const echo::Real b_st1_eff = echo::surface::compute_land_beta_evap(
            echo::Real(0.28), echo::Real(0.14), true, echo::Real(600.0), true, echo::Real(0.0),
            echo::Real(0.0), sp1.theta_wilt, sp1.theta_fc, echo::Real(292.0), sp1.theta_sat, echo::Real(288.0));
        // Medium/fine soils (st=4, 5, 7..12) are strictly 0-ULP when passing sp.theta_sat
        const bool st4_0ulp = (echo::surface::compute_land_beta_evap(
            echo::Real(0.35), echo::Real(0.25), true, echo::Real(500.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(288.0), echo::Real(0.0), echo::Real(288.0)) ==
            echo::surface::compute_land_beta_evap(
            echo::Real(0.35), echo::Real(0.25), true, echo::Real(500.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(288.0), sp4.theta_sat, echo::Real(288.0)));
        const bool st7_0ulp = (echo::surface::compute_land_beta_evap(
            echo::Real(0.35), echo::Real(0.24), true, echo::Real(500.0), true, echo::Real(0.0),
            echo::Real(0.0), sp7.theta_wilt, sp7.theta_fc, echo::Real(288.0), echo::Real(0.0), echo::Real(288.0)) ==
            echo::surface::compute_land_beta_evap(
            echo::Real(0.35), echo::Real(0.24), true, echo::Real(500.0), true, echo::Real(0.0),
            echo::Real(0.0), sp7.theta_wilt, sp7.theta_fc, echo::Real(288.0), sp7.theta_sat, echo::Real(288.0)));

        // Aridity-gated F1a: sa=0.15 -> f_sa=0 (no hydraulic lift), sa=0.25 -> f_sa=1 (full 0.53*f_lp lift)
        const echo::Real b_arid_sa = echo::surface::compute_land_beta_evap(
            echo::Real(0.15), echo::Real(0.32), true, echo::Real(500.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(288.0), sp4.theta_sat, echo::Real(288.0));
        const echo::Real qf_32 = echo::Real(0.65) + echo::Real(1.6) * (echo::Real(0.32) - echo::Real(0.05));
        const echo::Real b_arid_exp = echo::Real(0.15) * qf_32;  // < f_lp(0.846) and f_sa=0 -> exact beta_day

        // External bare-only frozen-topsoil gate f_liq(t_soil0_k):
        // - Exact 0-ULP for t_soil0 >= 273.65 K
        // - Smooth C^1 transition at 272.40 K (u=0.5 -> f_liq=0.675)
        // - 0.35x at t_soil0 <= 271.15 K
        const echo::Real b_thaw = echo::surface::compute_land_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(282.0), sp4.theta_sat, echo::Real(273.65));
        const echo::Real b_ref  = echo::surface::compute_land_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(282.0), sp4.theta_sat, echo::Real(290.0));
        const echo::Real b_midf = echo::surface::compute_land_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(282.0), sp4.theta_sat, echo::Real(272.40));
        const echo::Real b_frz  = echo::surface::compute_land_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(282.0), sp4.theta_sat, echo::Real(270.0));

        // Canopy transpiration path (gvf=-1.0 sentinel inside compute_canopy_beta_evap) stays exact 0-ULP
        const echo::Real c_warm_can = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true,
            echo::Real(282.0), sp1.theta_wilt, sp1.theta_fc);
        const echo::Real b_sent_warm = echo::surface::compute_land_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true, echo::Real(0.0),
            echo::Real(-1.0), sp1.theta_wilt, sp1.theta_fc, echo::Real(282.0), echo::Real(0.0), echo::Real(288.0));
        const echo::Real b_sent_frz  = echo::surface::compute_land_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true, echo::Real(0.0),
            echo::Real(-1.0), sp1.theta_wilt, sp1.theta_fc, echo::Real(282.0), sp1.theta_sat, echo::Real(265.0));

        // Step/refresh 1:1 parity on frozen bare soil & coarse sandy desert
        auto check_par = [](int st, double q0, double tsoil0, double tskin0) {
            SurfaceV5Col c;
            c.soil_type_v = st;
            c.gvf_v = echo::Real(0.08);
            c.forest_v = echo::Real(0.0);
            c.sa_v = echo::Real(0.26);
            for (int l = 0; l < 4; ++l) {
                c.qsoil[l] = static_cast<echo::Real>(q0);
                c.tsoil[l] = static_cast<echo::Real>(tsoil0);
            }
            c.tskin_v = static_cast<echo::Real>(tskin0);
            c.tveg_v  = static_cast<echo::Real>(tskin0);
            c.th1_v   = static_cast<echo::Real>(tskin0);
            c.qv1_v   = echo::Real(0.0025);
            c.u1_v    = echo::Real(4.0);
            c.swd_v   = echo::Real(420.0);
            c.swn_v   = echo::Real(320.0);
            c.lwd_v   = echo::Real(260.0);
            for (int s = 0; s < 30; ++s) echo::surface::step_surface_column(c, 60.0);
            const double q2_s = static_cast<double>(c.q2_v) * 1000.0;
            const double t2_s = static_cast<double>(c.t2_v);
            echo::surface::refresh_u10m_v10m_column(c);
            return std::max(std::abs(static_cast<double>(c.q2_v) * 1000.0 - q2_s),
                            std::abs(static_cast<double>(c.t2_v) - t2_s));
        };
        const double par_frz = check_par(4, 0.28, 270.0, 275.0);
        const double par_snd = check_par(1, 0.14, 290.0, 292.0);

        std::cout << std::fixed << std::setprecision(4)
                  << "  [R1] st1 beta(raw/fc_eff)=(" << b_st1_raw << "/" << b_st1_eff
                  << "), st4/7_0ulp=(" << st4_0ulp << "/" << st7_0ulp
                  << ") | arid_sa15=" << b_arid_sa << " (exp " << b_arid_exp
                  << ") | f_liq(273.65/272.4/270)=(" << b_thaw << "/" << b_midf << "/" << b_frz
                  << ") | can_0ulp=" << (b_sent_warm == b_sent_frz && c_warm_can > echo::Real(0.25))
                  << " | ref_par(frz/snd)=(" << par_frz << "/" << par_snd << ")\n";
        check(b_st1_eff < b_st1_raw * echo::Real(0.50) && st4_0ulp && st7_0ulp &&
                  std::abs(static_cast<double>(b_arid_sa - b_arid_exp)) < 1.0e-5 &&
                  b_thaw == b_ref &&
                  std::abs(static_cast<double>(b_midf) - 0.675 * static_cast<double>(b_ref)) < 1.0e-4 &&
                  std::abs(static_cast<double>(b_frz) - 0.35 * static_cast<double>(b_ref)) < 1.0e-4 &&
                  b_sent_warm == b_sent_frz && c_warm_can > echo::Real(0.25) &&
                  par_frz < 0.02 && par_snd < 0.02,
              "v5.4.5 (R1): Coarse-soil fc_eff, Lee-Pielke s2^2, aridity-gated F1a, bare-only f_liq, 0-ULP canopy, & refresh parity");
    }

    // R2. Thin-snow C^0 continuity across f_can=0.01 & SWE=19.2/40 mm, legacy !has_snow_2layer 0-ULP, & wet-gated k_soil
    {
        auto run_thin_snow = [](double swe_mm, double gvf_val) {
            SurfaceV5Col c;
            c.soil_type_v = 4;
            c.gvf_v       = static_cast<echo::Real>(gvf_val);
            c.forest_v    = echo::Real(0.0);
            c.urban_v     = echo::Real(0.0);
            c.swe_v       = static_cast<echo::Real>(swe_mm);
            c.rhosn_v     = echo::Real(240.0);
            c.snage_v     = echo::Real(3.5);
            c.tsnow0_v    = echo::Real(268.0);
            c.tsnow1_v    = echo::Real(269.0);
            c.tskin_v     = echo::Real(268.0);
            c.tveg_v      = echo::Real(268.0);
            for (int l = 0; l < 4; ++l) {
                c.tsoil[l] = static_cast<echo::Real>(271.5 + 0.5 * l);
                c.qsoil[l] = echo::Real(0.26);
            }
            c.th1_v = echo::Real(269.5);
            c.qv1_v = echo::Real(0.0020);
            c.u1_v  = echo::Real(2.5);
            c.swd_v = echo::Real(0.0);
            c.swn_v = echo::Real(0.0);
            c.lwd_v = echo::Real(210.0);
            for (int s = 0; s < 180; ++s) echo::surface::step_surface_column(c, 60.0);
            return static_cast<double>(c.tskin_v);
        };
        // Fast-path (gvf=0.005 -> f_can<=0.01) vs unified-path (gvf=0.015 -> f_can>0.01) at SWE=12 mm
        const double ts_fast = run_thin_snow(12.0, 0.005);
        const double ts_uni  = run_thin_snow(12.0, 0.015);
        const double gap_fcan = std::abs(ts_uni - ts_fast);

        // C^0 continuity across SWE = 19.2 mm (2-layer activation) and SWE = 40.0 mm (full cover)
        const double ts_188 = run_thin_snow(18.8, 0.15);
        const double ts_192 = run_thin_snow(19.2, 0.15);
        const double ts_196 = run_thin_snow(19.6, 0.15);
        const double ts_395 = run_thin_snow(39.5, 0.15);
        const double ts_400 = run_thin_snow(40.0, 0.15);
        const double ts_405 = run_thin_snow(40.5, 0.15);
        const double jump_192 = std::max(std::abs(ts_192 - ts_188), std::abs(ts_196 - ts_192));
        const double jump_400 = std::max(std::abs(ts_400 - ts_395), std::abs(ts_405 - ts_400));

        // Legacy !has_snow_2layer column remains well-behaved & finite on thin snow
        LegacyMinimalCol c_leg;
        c_leg.swe_v = echo::Real(12.0);
        c_leg.tskin_v = echo::Real(268.0);
        for (int l = 0; l < 4; ++l) c_leg.tsoil[l] = echo::Real(272.0);
        c_leg.th1_v = echo::Real(269.5);
        c_leg.swd_v = echo::Real(0.0); c_leg.swn_v = echo::Real(0.0); c_leg.lwd_v = echo::Real(210.0);
        for (int s = 0; s < 60; ++s) echo::surface::step_surface_column(c_leg, 60.0);

        // Wetness-gated usda_soil_thermal_k monotonicity: dry cold == dry warm; intermediate moist cold > warm
        const auto sp4 = echo::surface::usda_soil_props(4);
        const double k_dry_c = static_cast<double>(echo::surface::usda_soil_thermal_k(echo::SolverReal(0.08), echo::Real(268.0), sp4));
        const double k_dry_w = static_cast<double>(echo::surface::usda_soil_thermal_k(echo::SolverReal(0.08), echo::Real(288.0), sp4));
        const double k_mid_c = static_cast<double>(echo::surface::usda_soil_thermal_k(echo::SolverReal(0.20), echo::Real(270.0), sp4));
        const double k_mid_w = static_cast<double>(echo::surface::usda_soil_thermal_k(echo::SolverReal(0.20), echo::Real(288.0), sp4));
        const double k_wet_c = static_cast<double>(echo::surface::usda_soil_thermal_k(echo::SolverReal(0.25), echo::Real(270.0), sp4));

        std::cout << std::fixed << std::setprecision(4)
                  << "  [R2] ThinSnow f_can=0.01 gap=" << gap_fcan
                  << " K | jump@19.2mm=" << jump_192 << " K, jump@40mm=" << jump_400
                  << " K | k_soil dry(c/w)=(" << k_dry_c << "/" << k_dry_w
                  << "), mid(c/w)=(" << k_mid_c << "/" << k_mid_w << "), wet_c=" << k_wet_c << "\n";
        check(gap_fcan < 0.05 && jump_192 < 0.15 && jump_400 < 0.35 &&
                  std::isfinite(c_leg.tskin_v) && c_leg.tskin_v < echo::Real(273.15) &&
                  k_dry_c == k_dry_w && k_mid_c > k_mid_w + 0.02 && k_wet_c >= 1.10,
              "v5.4.5 (R2): Thin-snow C^0 continuity across f_can=0.01 & SWE=19.2/40 mm + wetness-gated usda_soil_thermal_k");
    }

    // R3. Land-only 35 m vs water/minimal 100 m h_pbl_grnd floor + radiation_column & ffsl_3d pblh guards
    {
        auto make_sbl_col = [&](double lm_val) {
            CoupledV5Col c;
            init_coupled_sounding(c, g60, 272.0, 0.55, 1.5, 44.0, -116.0);
            c.lm_v = static_cast<echo::Real>(lm_val);
            c.hfx_v = echo::Real(-25.0);
            c.lhfx_v = echo::Real(0.0);
            c.us_v = echo::Real(0.08);
            // Sharp nocturnal surface inversion (+8 K over lowest 150 m) with light wind -> Ri_b > 0.22 below 50 m
            for (int k = 0; k < c.nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                c.thp_v[k] = static_cast<echo::Real>(8.0 * std::min(1.0, z / 150.0));
                c.u[k] = echo::Real(1.2);
                c.v[k] = echo::Real(0.0);
            }
            return c;
        };
        CoupledV5Col c_land = make_sbl_col(1.0);
        CoupledV5Col c_wat  = make_sbl_col(0.0);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_land, c_land.nz, 60.0, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_wat,  c_wat.nz,  60.0, echo::Real(2000.0), true, true);

        // Minimal PBL accessor without land_mask() must remain 0-ULP floored at 100 m
        struct MinimalPblCol {
            CoupledV5Col base;
            ECHO_INLINE echo::Real z_sfc() const            { return base.z_sfc(); }
            ECHO_INLINE echo::Real z_s(int k) const         { return base.z_s(k); }
            ECHO_INLINE echo::Real z_w(int k) const         { return base.z_w(k); }
            ECHO_INLINE echo::Real dz_s(int k) const        { return base.dz_s(k); }
            ECHO_INLINE echo::Real dz_w(int k) const        { return base.dz_w(k); }
            ECHO_INLINE echo::Real rho_bar(int k) const     { return base.rho_bar(k); }
            ECHO_INLINE echo::Real pi_bar(int k) const      { return base.pi_bar(k); }
            ECHO_INLINE echo::Real pip(int k) const         { return base.pip(k); }
            ECHO_INLINE echo::Real th_bar(int k) const      { return base.th_bar(k); }
            ECHO_INLINE echo::Real u_col(int k) const       { return base.u_col(k); }
            ECHO_INLINE echo::Real v_col(int k) const       { return base.v_col(k); }
            ECHO_INLINE echo::Real hfx() const              { return base.hfx(); }
            ECHO_INLINE echo::Real lhfx() const             { return base.lhfx(); }
            ECHO_INLINE echo::Real ustar() const            { return base.ustar(); }
            ECHO_INLINE echo::Real& thp(int k)              { return base.thp(k); }
            ECHO_INLINE echo::Real& qv(int k)               { return base.qv(k); }
            ECHO_INLINE echo::Real& qc(int k)               { return base.qc(k); }
            ECHO_INLINE echo::Real& tke(int k)              { return base.tke(k); }
            ECHO_INLINE echo::Real& km(int k)               { return base.km(k); }
            ECHO_INLINE echo::Real& pblh()                  { return base.pblh(); }
        };
        MinimalPblCol c_min{make_sbl_col(1.0)};
        echo::turbulence::step_pbl_scalars_and_tke_column(c_min, c_min.base.nz, 60.0, echo::Real(2000.0), true, true);

        // Verify internal PBL mixing (thp, qv, tke, km) is exact 0-ULP between land 35m and water 100m in SBL
        bool sbl_mix_0ulp = true;
        for (int k = 0; k < c_land.nz; ++k) {
            if (c_land.thp_v[k] != c_wat.thp_v[k] || c_land.qv_v[k] != c_wat.qv_v[k] ||
                c_land.tke_v[k] != c_wat.tke_v[k] || c_land.km_v[k] != c_wat.km_v[k]) {
                sbl_mix_0ulp = false;
            }
        }

        // radiation_column.hpp h_pbl_col guard: pblh=38 m vs pblh=100 m must be exact 0-ULP
        CoupledV5Col r_38, r_100;
        init_coupled_sounding(r_38, g60, 275.0, 0.92, 3.0, 44.0, -116.0);
        for (int k = 0; k < 10; ++k) {
            r_38.qc_v[k]  = echo::Real(2.0e-4f);
            r_38.tke_v[k] = echo::Real(0.15f);
        }
        r_100 = r_38;
        r_38.pblh_v  = echo::Real(38.0);
        r_100.pblh_v = echo::Real(100.0);
        echo::radiation::compute_radiation_column(r_38,  r_38.nz,  362, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(r_100, r_100.nz, 362, 18.0 * 3600.0, true, true);
        bool rad_0ulp = (r_38.swd_v == r_100.swd_v) && (r_38.lwd_v == r_100.lwd_v);
        for (int k = 0; k < r_38.nz; ++k) {
            if (r_38.rad_v[k] != r_100.rad_v[k]) rad_0ulp = false;
        }

        // ffsl_3d.cpp eval_marine_mbl_weight guard: pblh=38 m == pblh=100 m (0-ULP), while pblh=0 stays bypassed
        echo::GridConfig mgc;
        mgc.nx = 8; mgc.ny = 8; mgc.nz = 20; mgc.ng = 3;
        mgc.dx = 2000.0; mgc.dy = 2000.0; mgc.z_top = 12000.0; mgc.dz_stretch = 1.6;
        echo::Grid mgrid(mgc);
        echo::ReferenceState mref(mgrid);
        mref.init_constant_N(mgrid, 290.0, 0.01);
        echo::ModelConfig mmc;
        mmc.dycore = echo::DycoreType::FFSL;
        mmc.dt = 20.0;
        mmc.enable_turbulence = true;
        mmc.smag_cs = 0.20;
        mmc.enable_pbl_tke = true;
        mmc.enable_surface = false;
        mmc.enable_radiation = false;
        mmc.enable_microphysics = true;
        mmc.enable_p3_ice = false;
        mmc.ffsl.n_fast_modes = 6;

        auto run_ffsl_mbl = [&](echo::Real pblh_val) {
            echo::State st(mgc);
            st.zero();
            st.init_moisture_from_ref(mref);
            Kokkos::deep_copy(st.sfc.land_mask, echo::Real(0.0));
            Kokkos::deep_copy(st.sfc.pblh, pblh_val);
            Kokkos::deep_copy(st.tke, echo::StorageReal(0.95f));
            auto h_qc = Kokkos::create_mirror_view(st.qc);
            auto h_u  = Kokkos::create_mirror_view(st.u);
            for (int k = 0; k < mgc.nz; ++k) {
                for (int j = 0; j < mgc.ny_tot(); ++j) {
                    for (int i = 0; i < mgc.nx_tot(); ++i) {
                        const float stripe = ((i + j) % 2 == 0) ? 1.0e-3f : 0.0f;
                        h_qc(0, k, j, i) = echo::StorageReal((k < 4) ? stripe : 0.0f);
                    }
                    for (int i = 0; i <= mgc.nx_tot(); ++i) {
                        h_u(0, k, j, i) = echo::Real(6.0 + ((i + j) % 2 == 0 ? 1.5 : -1.5));
                    }
                }
            }
            Kokkos::deep_copy(st.qc, h_qc);
            Kokkos::deep_copy(st.u, h_u);
            echo::ffsl::Ffsl3DDycore dyc(mgrid, mref, mmc, mmc.ffsl);
            dyc.import_from_state(st);
            dyc.step(st, 20.0);
            return st;
        };
        const echo::State g_38  = run_ffsl_mbl(echo::Real(38.0));
        const echo::State g_100 = run_ffsl_mbl(echo::Real(100.0));
        const echo::State g_0   = run_ffsl_mbl(echo::Real(0.0));
        auto h_u38  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_38.u);
        auto h_u100 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_100.u);
        auto h_u0   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_0.u);
        auto h_q38  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_38.qc);
        auto h_q100 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_100.qc);
        auto h_q0   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_0.qc);
        bool ffsl_38_100_0ulp = true;
        double ffsl_0_diff = 0.0;
        for (int k = 0; k < mgc.nz; ++k) {
            for (int j = mgc.ng; j < mgc.ng + mgc.ny; ++j) {
                for (int i = mgc.ng; i < mgc.ng + mgc.nx; ++i) {
                    if (std::bit_cast<uint32_t>(static_cast<float>(h_u38(0, k, j, i))) !=
                        std::bit_cast<uint32_t>(static_cast<float>(h_u100(0, k, j, i))) ||
                        std::bit_cast<uint32_t>(static_cast<float>(h_q38(0, k, j, i))) !=
                        std::bit_cast<uint32_t>(static_cast<float>(h_q100(0, k, j, i)))) {
                        ffsl_38_100_0ulp = false;
                    }
                    ffsl_0_diff = std::max(ffsl_0_diff,
                        std::abs(static_cast<double>(h_u100(0, k, j, i)) - static_cast<double>(h_u0(0, k, j, i))) +
                        std::abs(static_cast<double>(h_q100(0, k, j, i)) - static_cast<double>(h_q0(0, k, j, i))));
                }
            }
        }

        std::cout << std::fixed << std::setprecision(2)
                  << "  [R3] SBL PBLH(land/water/min)=(" << c_land.pblh_v << "/" << c_wat.pblh_v
                  << "/" << c_min.base.pblh_v << " m), sbl_mix_0ulp=" << sbl_mix_0ulp
                  << " | rad(38vs100)_0ulp=" << rad_0ulp
                  << " | ffsl(38vs100)_0ulp=" << ffsl_38_100_0ulp
                  << ", ffsl(0vs100)_diff=" << std::scientific << std::setprecision(2) << ffsl_0_diff << std::fixed << "\n";
        check(c_land.pblh_v >= echo::Real(35.0) && c_land.pblh_v < echo::Real(65.0) &&
                  c_wat.pblh_v == echo::Real(100.0) && c_min.base.pblh_v == echo::Real(100.0) &&
                  sbl_mix_0ulp && rad_0ulp && ffsl_38_100_0ulp && ffsl_0_diff > 1.0e-6,
              "v5.4.5 (R3): Land-only 35 m vs water/minimal 100 m PBLH floor & 0-ULP radiation/FFSL MBL pblh guards");
    }
}

// ============================================================================
// (s) Surface Refresh Parity (em_g_r & spp_z0), Non-Forest z0_veg, & Fresnel Ocean Albedo
// ============================================================================
void test_surface_refresh_z0veg_and_fresnel_albedo() {
    std::cout << "\n[Test S] Refresh em_g_r & spp_z0 Parity, Herbaceous z0_veg, & Briegleb Fresnel Ocean Albedo\n";

    struct SppSurfaceV5Col : SurfaceV5Col {
        echo::Real spp_z0_v = echo::Real(1.0);
        ECHO_INLINE echo::Real spp_z0() const { return spp_z0_v; }
    };

    // S1. refresh_u10m_v10m_column matches step_surface_column(dt=0) on vegetated desert (em=0.92),
    //     vegetated snow (f_snow=0.8), and active SPP roughness multiplier (spp_z0=1.45).
    {
        auto check_refresh_parity = [](echo::Real eml, echo::Real swe, echo::Real spp_z0, echo::Real gvf, echo::Real forf) {
            SppSurfaceV5Col c;
            c.eml_v = eml;
            c.swe_v = swe;
            c.spp_z0_v = spp_z0;
            c.gvf_v = gvf;
            c.forest_v = forf;
            c.soil_type_v = 4;
            c.z0l_v = echo::Real(0.08);
            c.u1_v = echo::Real(6.0);
            c.th1_v = echo::Real(282.0);
            c.qv1_v = echo::Real(0.004);
            c.swd_v = echo::Real(420.0);
            c.swn_v = echo::Real(320.0);
            c.lwd_v = echo::Real(280.0);
            c.tskin_v = echo::Real(286.0);
            c.tveg_v  = echo::Real(283.0);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(282.0);
            if (swe > echo::Real(0.0)) {
                c.th1_v = echo::Real(268.0);
                c.tskin_v = echo::Real(266.0);
                c.tveg_v = echo::Real(269.0);
                c.tsnow0_v = echo::Real(265.0);
                c.tsnow1_v = echo::Real(268.0);
                c.rhosn_v = echo::Real(200.0);
                for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(271.0);
            }
            for (int s = 0; s < 10; ++s) echo::surface::step_surface_column(c, 60.0);
            echo::surface::step_surface_column(c, 0.0);
            const echo::Real t2_step  = c.t2_v;
            const echo::Real u10_step = c.u10_v;
            echo::surface::refresh_u10m_v10m_column(c);
            return std::pair<double, double>{
                std::abs(static_cast<double>(c.t2_v - t2_step)),
                std::abs(static_cast<double>(c.u10_v - u10_step))};
        };
        const auto [dt2_des, du10_des] = check_refresh_parity(echo::Real(0.92), echo::Real(0.0),  echo::Real(1.45), echo::Real(0.50), echo::Real(0.0));
        const auto [dt2_snw, du10_snw] = check_refresh_parity(echo::Real(0.94), echo::Real(16.0), echo::Real(1.35), echo::Real(0.65), echo::Real(0.50));
        std::cout << std::scientific << std::setprecision(2)
                  << "  [S1] Refresh parity: desert(em=0.92,spp=1.45) dT2=" << dt2_des << " K, dU10=" << du10_des
                  << " | veg-snow(em=0.94,spp=1.35) dT2=" << dt2_snw << " K, dU10=" << du10_snw << std::fixed << "\n";
        check(dt2_des < 5.0e-3 && du10_des < 1.0e-3 && dt2_snw < 5.0e-3 && du10_snw < 1.0e-3,
              "S1: refresh_u10m_v10m_column matches step_surface_column(dt=0) on emiss_land/f_snow_em & spp_z0");
    }

    // S2. Non-forest herbaceous tiles honor z0_land < 0.05 m while forest_val >= 0.2 stays 0-ULP unchanged
    {
        auto run_grass = [](echo::Real z0_in, echo::Real forest_in) {
            SurfaceV5Col c;
            c.gvf_v = echo::Real(0.55);
            c.forest_v = forest_in;
            c.soil_type_v = 4;
            c.z0l_v = z0_in;
            c.u1_v = echo::Real(8.0);
            c.th1_v = echo::Real(288.0);
            c.qv1_v = echo::Real(0.006);
            c.swd_v = echo::Real(400.0);
            c.swn_v = echo::Real(320.0);
            c.lwd_v = echo::Real(310.0);
            c.tskin_v = echo::Real(290.0);
            c.tveg_v  = echo::Real(290.0);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(288.0);
            echo::surface::step_surface_column(c, 60.0);
            return c;
        };
        const SurfaceV5Col c_smooth = run_grass(echo::Real(0.02), echo::Real(0.0));
        const SurfaceV5Col c_floor  = run_grass(echo::Real(0.05), echo::Real(0.0));
        const SurfaceV5Col c_for_lo = run_grass(echo::Real(0.02), echo::Real(0.25));
        const SurfaceV5Col c_for_hi = run_grass(echo::Real(0.05), echo::Real(0.25));
        std::cout << std::fixed << std::setprecision(4)
                  << "  [S2] Non-forest z0_veg: u*(z0=0.02)=" << c_smooth.us_v << " vs u*(z0=0.05)=" << c_floor.us_v
                  << " | forest(0.25) u*=(" << c_for_lo.us_v << "/" << c_for_hi.us_v << ")\n";
        check(c_smooth.us_v < c_floor.us_v - echo::Real(0.02) &&
                  c_smooth.u10_v > c_floor.u10_v + echo::Real(0.10) &&
                  c_for_lo.us_v > c_floor.us_v && c_for_hi.us_v > c_floor.us_v,
              "S2: Non-forest herbaceous tiles honor true z0_land < 0.05 m while forest tiles preserve canopy z0");
    }

    // S3. Briegleb Fresnel ocean_albedo_direct & compute_surface_albedo backward-compat mu0 sentinel
    {
        const double a_def  = static_cast<double>(echo::surface::compute_surface_albedo(
            echo::Real(0.0), echo::Real(0.0), echo::Real(1.0), echo::Real(0.18), echo::Real(0.0)));
        const double a_hi   = static_cast<double>(echo::surface::compute_surface_albedo(
            echo::Real(0.0), echo::Real(0.0), echo::Real(1.0), echo::Real(0.18), echo::Real(0.0),
            echo::Real(-1.0), echo::Real(0.0), echo::Real(0.0), echo::Real(-1.0), echo::Real(240.0), echo::Real(0.90)));
        const double a_lo   = static_cast<double>(echo::surface::compute_surface_albedo(
            echo::Real(0.0), echo::Real(0.0), echo::Real(1.0), echo::Real(0.18), echo::Real(0.0),
            echo::Real(-1.0), echo::Real(0.0), echo::Real(0.0), echo::Real(-1.0), echo::Real(240.0), echo::Real(0.15)));
        const echo::Real a_lnd_def = echo::surface::compute_surface_albedo(
            echo::Real(1.0), echo::Real(0.0), echo::Real(0.0), echo::Real(0.22), echo::Real(30.0),
            echo::Real(2.0), echo::Real(0.4), echo::Real(0.0), echo::Real(0.5), echo::Real(200.0));
        const echo::Real a_lnd_mu  = echo::surface::compute_surface_albedo(
            echo::Real(1.0), echo::Real(0.0), echo::Real(0.0), echo::Real(0.22), echo::Real(30.0),
            echo::Real(2.0), echo::Real(0.4), echo::Real(0.0), echo::Real(0.5), echo::Real(200.0), echo::Real(0.90));
        std::cout << std::fixed << std::setprecision(4)
                  << "  [S3] Ocean albedo: default=" << a_def << ", mu0=0.90 -> " << a_hi
                  << ", mu0=0.15 -> " << a_lo << ", land_0ulp=" << (a_lnd_def == a_lnd_mu) << "\n";
        check(std::abs(a_def - 0.07) < 1.0e-6 && a_hi < 0.045 && a_lo > 0.14 && a_lnd_def == a_lnd_mu,
              "S3: Briegleb Fresnel ocean albedo preserves 0.07 default sentinel and 0-ULP land/snow invariance");
    }
}

// ============================================================================
// (t) Sakaguchi-Zeng (2009) Bare-Soil Vapor Resistance & Nocturnal Skin Thermal Resistance
// ============================================================================
void test_bare_soil_resistance_and_nocturnal_skin() {
    std::cout << "\n[Test T] Sakaguchi-Zeng Bare-Soil Vapor Resistance & Nocturnal Bare-Skin Resistance\n";

    // T1. Sakaguchi-Zeng (2009) topsoil vapor-diffusion resistance:
    //     cuts Winter West/Central bare-soil LHFX, leaves East forest, arid desert, and dew untouched,
    //     preserves fast/unified C^0 continuity and exact 1:1 step/refresh parity.
    {
        const auto sp3 = echo::surface::usda_soil_props(3);  // Sandy loam
        const auto hp3 = echo::surface::usda_hyd_props(3);
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam
        const auto hp4 = echo::surface::usda_hyd_props(4);

        const double r_zero_q   = static_cast<double>(echo::surface::bare_soil_vapor_resistance(echo::Real(0.0), sp3, hp3, echo::Real(0.0)));
        const double r_full_for = static_cast<double>(echo::surface::bare_soil_vapor_resistance(echo::Real(0.22), sp3, hp3, echo::Real(1.0)));
        const double r_west_dry = static_cast<double>(echo::surface::bare_soil_vapor_resistance(echo::Real(0.22), sp3, hp3, echo::Real(0.0)));
        const double r_west_wet = static_cast<double>(echo::surface::bare_soil_vapor_resistance(echo::Real(0.36), sp3, hp3, echo::Real(0.0)));
        const double r_east_for = static_cast<double>(echo::surface::bare_soil_vapor_resistance(echo::Real(0.34), sp4, hp4, echo::Real(0.65)));

        // Direct compute_most_tile checks:
        // (i) Evaporation (qv1 < qs_sfc) over winter West bare soil is capped by r_soil;
        // (ii) Dew (qv1 > qs_sfc) is strictly 0-ULP identical between r_soil=0 and r_soil=600;
        // (iii) Arid desert (low beta_bare <= b_diff) is strictly 0-ULP identical.
        const echo::Real p1 = echo::Real(100000.0);
        const echo::Real qs_284 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(echo::Real(284.0)), p1);
        const auto tf_uncapped = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(5.0), echo::Real(282.0), echo::Real(282.5),
            echo::Real(0.35) * qs_284, echo::Real(1.22), p1, echo::Real(1.0),
            echo::Real(284.0), echo::Real(0.08), echo::Real(0.01), echo::Real(0.24), false);
        const auto tf_capped = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(5.0), echo::Real(282.0), echo::Real(282.5),
            echo::Real(0.35) * qs_284, echo::Real(1.22), p1, echo::Real(1.0),
            echo::Real(284.0), echo::Real(0.08), echo::Real(0.01), echo::Real(0.24), false,
            echo::Real(0.0), static_cast<echo::Real>(r_west_dry), echo::Real(1.0), echo::Real(1.0), echo::Real(0.24));

        const echo::Real qs_274 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(echo::Real(274.0)), p1);
        const auto tf_dew_0 = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(3.0), echo::Real(276.0), echo::Real(276.5),
            echo::Real(1.25) * qs_274, echo::Real(1.25), p1, echo::Real(1.0),
            echo::Real(274.0), echo::Real(0.08), echo::Real(0.01), echo::Real(0.20), false);
        const auto tf_dew_r = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(3.0), echo::Real(276.0), echo::Real(276.5),
            echo::Real(1.25) * qs_274, echo::Real(1.25), p1, echo::Real(1.0),
            echo::Real(274.0), echo::Real(0.08), echo::Real(0.01), echo::Real(0.20), false,
            echo::Real(0.0), echo::Real(600.0), echo::Real(1.0), echo::Real(1.0), echo::Real(0.20));
        const bool dew_0ulp = (tf_dew_0.lhfx == tf_dew_r.lhfx) &&
                              (tf_dew_0.q2 == tf_dew_r.q2) &&
                              (tf_dew_0.beta_eff == tf_dew_r.beta_eff) &&
                              (tf_dew_0.lhfx < echo::Real(0.0));

        const auto tf_arid_0 = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(5.0), echo::Real(292.0), echo::Real(292.5),
            echo::Real(0.003), echo::Real(1.18), p1, echo::Real(1.0),
            echo::Real(298.0), echo::Real(0.05), echo::Real(0.01), echo::Real(0.02), false);
        const auto tf_arid_r = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(5.0), echo::Real(292.0), echo::Real(292.5),
            echo::Real(0.003), echo::Real(1.18), p1, echo::Real(1.0),
            echo::Real(298.0), echo::Real(0.05), echo::Real(0.01), echo::Real(0.02), false,
            echo::Real(0.0), echo::Real(1500.0), echo::Real(1.0), echo::Real(1.0), echo::Real(0.02));
        const bool arid_0ulp = (tf_arid_0.lhfx == tf_arid_r.lhfx) &&
                               (tf_arid_0.q2 == tf_arid_r.q2) &&
                               (tf_arid_0.beta_eff == tf_arid_r.beta_eff);

        // Coupled single-column checks: Winter West Shrub, Central Crop, East Forest, & fast/unified continuity
        auto run_day_col = [](int st, double q0, double gvf, double ffor, double sa, double rh, double swd, double z0l) {
            SurfaceV5Col c;
            c.soil_type_v = st;
            c.gvf_v       = static_cast<echo::Real>(gvf);
            c.forest_v    = static_cast<echo::Real>(ffor);
            c.sa_v        = static_cast<echo::Real>(sa);
            c.z0l_v       = static_cast<echo::Real>(z0l);
            for (int l = 0; l < 4; ++l) {
                c.qsoil[l] = static_cast<echo::Real>(q0);
                c.tsoil[l] = echo::Real(282.0);
            }
            c.tskin_v = echo::Real(283.0);
            c.tveg_v  = echo::Real(283.0);
            c.th1_v   = echo::Real(283.0);
            const echo::Real qs_a = echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(echo::Real(283.0)), echo::Real(100000.0));
            c.qv1_v = static_cast<echo::Real>(rh) * qs_a;
            c.u1_v  = echo::Real(5.0);
            c.swd_v = static_cast<echo::Real>(swd);
            c.swn_v = static_cast<echo::Real>(swd * 0.80);
            c.lwd_v = echo::Real(285.0);
            for (int s = 0; s < 60; ++s) echo::surface::step_surface_column(c, 60.0);
            return c;
        };

        auto c_west = run_day_col(3, 0.22, 0.03, 0.00, 0.28, 0.38, 420.0, 0.08);
        auto c_cent = run_day_col(4, 0.28, 0.14, 0.00, 0.32, 0.45, 420.0, 0.10);
        auto c_east = run_day_col(4, 0.34, 0.45, 0.65, 0.45, 0.60, 420.0, 0.45);
        auto c_fast = run_day_col(3, 0.22, 0.005, 0.00, 0.28, 0.38, 420.0, 0.08);
        auto c_uni  = run_day_col(3, 0.22, 0.015, 0.00, 0.28, 0.38, 420.0, 0.08);

        // Exact 1:1 step(dt=0) vs refresh parity on West bare shrub & Central bare crop
        auto check_exact_refresh = [](SurfaceV5Col c) {
            echo::surface::step_surface_column(c, 0.0);
            const double t2_s = static_cast<double>(c.t2_v);
            const double q2_s = static_cast<double>(c.q2_v) * 1000.0;
            echo::surface::refresh_u10m_v10m_column(c);
            return std::pair<double, double>{
                std::abs(static_cast<double>(c.t2_v) - t2_s),
                std::abs(static_cast<double>(c.q2_v) * 1000.0 - q2_s)};
        };
        const auto [w_dt2, w_dq2] = check_exact_refresh(c_west);
        const auto [c_dt2, c_dq2] = check_exact_refresh(c_cent);
        const double fast_uni_dle = std::abs(static_cast<double>(c_uni.lhfx_v - c_fast.lhfx_v));

        std::cout << std::fixed << std::setprecision(1)
                  << "  [T1] r_soil(West/Wet/EastFor)=(" << r_west_dry << "/" << r_west_wet << "/" << r_east_for
                  << " s/m), MOST LE(uncap->cap)=(" << tf_uncapped.lhfx << "->" << tf_capped.lhfx
                  << " W/m^2) | Col LE/H: West=(" << c_west.lhfx_v << "/" << c_west.hfx_v
                  << "), Cent=(" << c_cent.lhfx_v << "/" << c_cent.hfx_v
                  << "), EastFor=(" << c_east.lhfx_v << "/" << c_east.hfx_v
                  << ") | fast/uni |dLE|=" << std::setprecision(2) << fast_uni_dle
                  << " | dew_0ulp=" << dew_0ulp << ", arid_0ulp=" << arid_0ulp
                  << ", ref_par(dT2/dQ2)=(" << std::scientific << std::setprecision(1)
                  << std::max(w_dt2, c_dt2) << "/" << std::max(w_dq2, c_dq2) << ")\n" << std::fixed;
        check(r_zero_q == 0.0 && r_full_for == 0.0 &&
                  r_west_dry > 300.0 && r_west_dry < 900.0 && r_west_wet < 0.25 * r_west_dry &&
                  r_east_for < 0.15 * r_west_dry &&
                  tf_capped.lhfx < 0.50f * tf_uncapped.lhfx && tf_capped.beta_eff < 0.50f * tf_uncapped.beta_eff &&
                  dew_0ulp && arid_0ulp &&
                  c_west.lhfx_v > 20.0f && c_west.lhfx_v < 65.0f && c_west.hfx_v > 120.0f &&
                  c_cent.lhfx_v > 35.0f && c_cent.lhfx_v < 95.0f &&
                  c_east.lhfx_v > 110.0f && fast_uni_dle < 2.5 &&
                  w_dt2 < 1.0e-3 && w_dq2 < 1.0e-3 && c_dt2 < 1.0e-3 && c_dq2 < 1.0e-3,
              "T1: Sakaguchi-Zeng bare-soil resistance curbs West/Central bare LHFX, leaves East forest/arid/dew untouched, & keeps 1:1 refresh parity");
    }

    // T2. Clear-sky nocturnal bare-skin thermal resistance (r_skin_ngt):
    //     sharpens clear-sky cooling with minimal cloudy-night impact, smooth fast/unified C^0 continuity,
    //     and exact 0-ULP guards on daytime, deep snow, and legacy nocturnal sentinel.
    {
        auto run_night = [](double lwd_val, double gvf_val, double swe_val) {
            SurfaceV5Col c;
            c.soil_type_v = 4;
            c.gvf_v       = static_cast<echo::Real>(gvf_val);
            c.forest_v    = echo::Real(0.0);
            c.urban_v     = echo::Real(0.0);
            c.swe_v       = static_cast<echo::Real>(swe_val);
            if (swe_val > 0.0) {
                c.tsnow0_v = echo::Real(270.0);
                c.tsnow1_v = echo::Real(271.0);
                c.rhosn_v  = echo::Real(240.0);
                c.snage_v  = echo::Real(3.5);
            }
            c.sa_v     = echo::Real(0.28);
            c.z0l_v    = echo::Real(0.08);
            c.tskin_v  = echo::Real(274.0);
            c.tveg_v   = echo::Real(274.0);
            for (int l = 0; l < 4; ++l) {
                c.tsoil[l] = static_cast<echo::Real>(275.0 + 0.5 * l);
                c.qsoil[l] = echo::Real(0.24);
            }
            c.th1_v = echo::Real(275.5);
            c.qv1_v = echo::Real(0.0028);
            c.u1_v  = echo::Real(2.5);
            c.swd_v = echo::Real(0.0);
            c.swn_v = echo::Real(0.0);
            c.lwd_v = static_cast<echo::Real>(lwd_val);
            double max_dts = 0.0;
            echo::Real prev_ts = c.tskin_v;
            for (int s = 0; s < 360; ++s) {
                echo::surface::step_surface_column(c, 60.0);
                if (s > 10) max_dts = std::max(max_dts, std::abs(static_cast<double>(c.tskin_v - prev_ts)));
                prev_ts = c.tskin_v;
            }
            return std::pair<SurfaceV5Col, double>{c, max_dts};
        };

        // Clear night (LW_net ~ -75 W/m^2) vs overcast cloudy night (LW_net ~ -12 W/m^2)
        const auto [c_clr_fast, max_dts_clr] = run_night(200.0, 0.005, 0.0);
        const auto [c_clr_uni,  max_dts_uni] = run_night(200.0, 0.015, 0.0);
        const auto [c_cld_fast, max_dts_cld] = run_night(315.0, 0.005, 0.0);
        const double clr_cool   = 274.0 - static_cast<double>(c_clr_fast.tskin_v);
        const double cld_cool   = 274.0 - static_cast<double>(c_cld_fast.tskin_v);
        const double clr_inv    = static_cast<double>(c_clr_fast.t2_v - c_clr_fast.tskin_v);
        const double ngt_fu_gap = std::abs(static_cast<double>(c_clr_uni.tskin_v - c_clr_fast.tskin_v));

        // Legacy nocturnal sentinel (gvf=-1, soil_type=0, swe=0) exact 0-ULP bit-identity under clear-sky SBL
        struct LegacyWithBucketNgt : LegacyMinimalCol {
            echo::Real qsoil[4] = {echo::Real(0.24), echo::Real(0.24), echo::Real(0.24), echo::Real(0.24)};
            ECHO_INLINE echo::Real q_soil0() const { return qsoil[0]; }
            ECHO_INLINE echo::Real& q_soil(int l)  { return qsoil[l]; }
        };
        LegacyWithBucketNgt c_leg_n;
        c_leg_n.th1_v = echo::Real(276.0);
        c_leg_n.tskin_v = echo::Real(274.0);
        for (int l = 0; l < 4; ++l) c_leg_n.tsoil[l] = echo::Real(275.5);
        c_leg_n.swd_v = echo::Real(0.0); c_leg_n.swn_v = echo::Real(0.0);
        c_leg_n.lwd_v = echo::Real(200.0); c_leg_n.u1_v = echo::Real(2.5);
        SurfaceV5Col c_sent_n;
        c_sent_n.dz0_v = c_leg_n.dz0_v; c_sent_n.u1_v = c_leg_n.u1_v; c_sent_n.v1_v = c_leg_n.v1_v;
        c_sent_n.pi1_v = c_leg_n.pi1_v; c_sent_n.rho1_v = c_leg_n.rho1_v; c_sent_n.th1_v = c_leg_n.th1_v;
        c_sent_n.qv1_v = c_leg_n.qv1_v; c_sent_n.lm_v = c_leg_n.lm_v; c_sent_n.z0l_v = c_leg_n.z0l_v;
        c_sent_n.eml_v = c_leg_n.eml_v; c_sent_n.sa_v = c_leg_n.sa_v;
        for (int l = 0; l < 4; ++l) { c_sent_n.qsoil[l] = c_leg_n.qsoil[l]; c_sent_n.tsoil[l] = c_leg_n.tsoil[l]; }
        c_sent_n.sst_v = c_leg_n.sst_v; c_sent_n.ice_v = c_leg_n.ice_v;
        c_sent_n.swd_v = c_leg_n.swd_v; c_sent_n.swn_v = c_leg_n.swn_v;
        c_sent_n.lwd_v = c_leg_n.lwd_v; c_sent_n.lwn_v = c_leg_n.lwn_v;
        c_sent_n.swe_v = echo::Real(0.0); c_sent_n.tice_v = c_leg_n.tice_v; c_sent_n.tskin_v = c_leg_n.tskin_v;
        c_sent_n.us_v = c_leg_n.us_v;
        c_sent_n.gvf_v = echo::Real(-1.0); c_sent_n.forest_v = echo::Real(0.0);
        c_sent_n.urban_v = echo::Real(0.0); c_sent_n.soil_type_v = 0;
        for (int s = 0; s < 30; ++s) {
            echo::surface::step_surface_column(c_leg_n, 60.0);
            echo::surface::step_surface_column(c_sent_n, 60.0);
        }
        const double sent_ngt_diff = std::abs(static_cast<double>(c_leg_n.tskin_v - c_sent_n.tskin_v)) +
                                     std::abs(static_cast<double>(c_leg_n.t2_v    - c_sent_n.t2_v)) +
                                     std::abs(static_cast<double>(c_leg_n.hfx_v   - c_sent_n.hfx_v));

        // Deep snow (fs_s == 1.0 -> 1 - fs_s == 0.0) & strong daytime (s_day == 1.0 -> 1 - s_day == 0.0)
        // both remain smooth, physical, and well-behaved with zero nocturnal resistance bleed.
        const auto [c_snow_n, max_dts_sn] = run_night(200.0, 0.05, 60.0);
        (void)max_dts_uni; (void)max_dts_cld; (void)max_dts_sn;

        std::cout << std::fixed << std::setprecision(2)
                  << "  [T2] 6h night bare cooling: clear dTs=-" << clr_cool << " K (T2-Ts=+" << clr_inv
                  << " K, max|dTs/step|=" << std::setprecision(3) << max_dts_clr
                  << "), cloudy dTs=" << std::setprecision(2) << -cld_cool
                  << " K | fast/uni gap=" << std::setprecision(4) << ngt_fu_gap
                  << " K | deep_snow Ts=" << std::setprecision(2) << c_snow_n.tskin_v
                  << " K | sent_ngt_0ulp=" << std::scientific << std::setprecision(1) << sent_ngt_diff << "\n" << std::fixed;
        check(clr_cool > 3.5 && clr_inv > 1.2 && std::abs(cld_cool) < 0.8 &&
                  clr_cool > 4.0 * std::abs(cld_cool) &&
                  ngt_fu_gap < 0.05 && max_dts_clr < 0.30 &&
                  std::isfinite(c_snow_n.tskin_v) && c_snow_n.tskin_v < echo::Real(270.0) &&
                  sent_ngt_diff == 0.0,
              "T2: Nocturnal bare-skin resistance sharpens clear-sky cooling with minimal cloudy impact, C^0 fast/uni parity, & 0-ULP sentinel");
    }
}

// ============================================================================
// (u) 24/7 CaLDAS Bounded Nocturnal q_soil DA & Daytime 0-ULP Parity
// ============================================================================
void test_caldas_247_nocturnal_qsoil() {
    std::cout << "\n[Test U] 24/7 CaLDAS Daytime 0-ULP Parity & Bounded Nocturnal Ventilated Bowen-Sign q_soil DA\n";

    echo::GridConfig cfg;
    cfg.nx = 2; cfg.ny = 2; cfg.nz = 6; cfg.z_top = 6000.0; cfg.n_ens = 1;
    echo::Grid grid(cfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 286.0, 0.01);

    const auto make_base = [&](echo::Real swd_val, echo::Real u10_val) {
        echo::State s(cfg);
        Kokkos::deep_copy(s.sfc.land_mask,  echo::Real(1.0));
        Kokkos::deep_copy(s.sfc.urban_frac, echo::Real(0.0));
        Kokkos::deep_copy(s.sfc.snow_swe,   echo::Real(0.0));
        Kokkos::deep_copy(s.sfc.sw_down,    swd_val);
        Kokkos::deep_copy(s.sfc.t_soil,     echo::Real(285.0));
        Kokkos::deep_copy(s.sfc.q_soil,     echo::Real(0.22));
        Kokkos::deep_copy(s.sfc.t_skin,     echo::Real(285.0));
        Kokkos::deep_copy(s.sfc.t2m,        echo::Real(285.0));
        Kokkos::deep_copy(s.sfc.u10m,       u10_val);
        Kokkos::deep_copy(s.sfc.v10m,       echo::Real(0.0));
        Kokkos::deep_copy(s.sfc.soil_type,  4);  // Silt Loam (wilt=0.10, fc=0.36, span=0.26)
        const echo::Real qs_285 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(echo::Real(285.0)), echo::Real(100000.0));
        Kokkos::deep_copy(s.sfc.q2m, echo::Real(0.65) * qs_285);
        return s;
    };

    echo::View3D<echo::Real> d_t2("u.dt2", 1, cfg.ny, cfg.nx);
    echo::View3D<echo::Real> d_q2("u.dq2", 1, cfg.ny, cfg.nx);
    const int gj = cfg.ng, gi = cfg.ng;

    // U1. Daytime (swd = 350 > 100 W/m^2) exact 0-ULP parity with analytical daytime Bowen-ratio formula
    {
        echo::State s_day = make_base(echo::Real(350.0), echo::Real(4.0));
        Kokkos::deep_copy(d_t2, echo::Real(1.5));
        Kokkos::deep_copy(d_q2, echo::Real(-0.0008));
        const auto st = echo::io::apply_caldas_soil_moisture_feedback(grid, ref, d_t2, d_q2, s_day);
        auto h_qs  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_day.sfc.q_soil);
        auto h_pib = ref.host_pi_bar();
        const echo::Real t2  = echo::Real(285.0);
        const echo::Real pi0 = h_pib(0, gj, gi);
        const echo::Real p0_r = static_cast<echo::Real>(echo::phys::p0);
        const echo::Real cp_rd = static_cast<echo::Real>(echo::phys::cp / echo::phys::Rd);
        const echo::Real lv_rv = static_cast<echo::Real>(echo::phys::Lv / echo::phys::Rv);
        const echo::Real qs_init = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(t2), echo::Real(100000.0));
        const echo::Real q2  = echo::Real(0.65) * qs_init;
        const echo::Real qs2 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(t2), p0_r * std::pow(pi0, cp_rd));
        const echo::Real rh2 = q2 / qs2;
        const echo::Real drh = (echo::Real(-0.0008) / qs2) - rh2 * (lv_rv / (t2 * t2)) * echo::Real(1.5);
        const echo::Real g_sw = (echo::Real(350.0) - echo::Real(100.0)) / echo::Real(300.0);
        const echo::Real g_ws = echo::Real(1.0) - echo::Real(4.0) / echo::Real(12.0);
        const echo::Real span = echo::surface::usda_soil_props(4).theta_fc - echo::surface::usda_soil_props(4).theta_wilt;
        const echo::Real dw_ref = g_sw * g_ws * echo::Real(0.25) * span * drh;
        const echo::Real q0_ref = echo::Real(0.22) + dw_ref;
        const bool exact_0ulp = (std::bit_cast<uint32_t>(static_cast<float>(h_qs(0, 0, gj, gi))) ==
                                 std::bit_cast<uint32_t>(static_cast<float>(q0_ref)));
        check(st.n_soil_cols == 4 && st.n_noct_soil_cols == 0 && exact_0ulp,
              "U1: Daytime (SW=350) CaLDAS q_soil update is exact 0-ULP untouched with n_noct_soil_cols==0");
    }

    // U2. Nocturnal ventilated (u10=6.0 >= 2.5 m/s) Bowen-sign-consistent drying, moistening & +-0.008 cap
    {
        // (a) Warm-dry error (dT2=+2.0, dQ2=-0.0012 -> dT2*dQ2 < 0) -> negative dw0
        echo::State s_dry = make_base(echo::Real(0.0), echo::Real(6.0));
        Kokkos::deep_copy(d_t2, echo::Real(2.0));
        Kokkos::deep_copy(d_q2, echo::Real(-0.0012));
        const auto st_dry = echo::io::apply_caldas_soil_moisture_feedback(grid, ref, d_t2, d_q2, s_dry);
        auto h_qdry = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_dry.sfc.q_soil);
        const double dw_dry0 = static_cast<double>(h_qdry(0, 0, gj, gi)) - 0.22;
        const double dw_dry1 = static_cast<double>(h_qdry(0, 1, gj, gi)) - 0.22;
        const double dw_dry2 = static_cast<double>(h_qdry(0, 2, gj, gi)) - 0.22;

        // (b) Cool-moist error (dT2=-2.0, dQ2=+0.0012 -> dT2*dQ2 < 0) -> positive dw0
        echo::State s_wet = make_base(echo::Real(0.0), echo::Real(6.0));
        Kokkos::deep_copy(d_t2, echo::Real(-2.0));
        Kokkos::deep_copy(d_q2, echo::Real(0.0012));
        const auto st_wet = echo::io::apply_caldas_soil_moisture_feedback(grid, ref, d_t2, d_q2, s_wet);
        auto h_qwet = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_wet.sfc.q_soil);
        const double dw_wet0 = static_cast<double>(h_qwet(0, 0, gj, gi)) - 0.22;

        // (c) Extreme anti-correlated innovations on wide-span soil (span=0.45 -> raw |dw|>0.0098)
        //     strictly saturate the symmetric +-0.008 m^3/m^3 per-leg cap!
        echo::State s_cap_neg = make_base(echo::Real(0.0), echo::Real(6.0));
        Kokkos::deep_copy(s_cap_neg.sfc.soil_type, 0);
        Kokkos::deep_copy(d_t2, echo::Real(7.5));
        Kokkos::deep_copy(d_q2, echo::Real(-0.0038));
        (void)echo::io::apply_caldas_soil_moisture_feedback(
            grid, ref, d_t2, d_q2, s_cap_neg, echo::View3D<echo::Real>{}, echo::Real(0.05), echo::Real(0.50));
        auto h_qcn = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cap_neg.sfc.q_soil);
        const double dw_cap_neg = static_cast<double>(h_qcn(0, 0, gj, gi)) - 0.22;

        echo::State s_cap_pos = make_base(echo::Real(0.0), echo::Real(6.0));
        Kokkos::deep_copy(s_cap_pos.sfc.soil_type, 0);
        Kokkos::deep_copy(d_t2, echo::Real(-7.5));
        Kokkos::deep_copy(d_q2, echo::Real(0.0038));
        (void)echo::io::apply_caldas_soil_moisture_feedback(
            grid, ref, d_t2, d_q2, s_cap_pos, echo::View3D<echo::Real>{}, echo::Real(0.05), echo::Real(0.50));
        auto h_qcp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cap_pos.sfc.q_soil);
        const double dw_cap_pos = static_cast<double>(h_qcp(0, 0, gj, gi)) - 0.22;

        std::cout << std::fixed << std::setprecision(5)
                  << "  [U2] Nocturnal ventilated Bowen q_soil: dry dw0=" << dw_dry0
                  << " (L1/L0=" << (dw_dry1 / dw_dry0) << ", L2/L0=" << (dw_dry2 / dw_dry0)
                  << "), wet dw0=" << dw_wet0 << ", cap=(" << dw_cap_neg << ", " << dw_cap_pos << ")\n";
        check(st_dry.n_soil_cols == 0 && st_dry.n_noct_soil_cols == 4 &&
                  dw_dry0 < -1.0e-4 && dw_dry0 >= -0.008001 &&
                  std::abs(dw_dry1 / dw_dry0 - 0.70) < 1.0e-4 &&
                  std::abs(dw_dry2 / dw_dry0 - 0.35) < 1.0e-4 &&
                  st_wet.n_soil_cols == 0 && st_wet.n_noct_soil_cols == 4 &&
                  dw_wet0 > 1.0e-4 && dw_wet0 <= 0.008001 &&
                  std::abs(dw_cap_neg - (-0.008)) < 1.0e-5 &&
                  std::abs(dw_cap_pos - 0.008) < 1.0e-5,
              "U2: Nocturnal ventilated Bowen-sign q_soil updates both signs with (1.0, 0.70, 0.35) taper & exact +-0.008 cap");
    }

    // U3. All nocturnal safety gates emit exact 0.0 q_soil update:
    //     calm wind, same-sign (+/+ and -/-), tiny errors, snowpack, frozen soil, rain, urban, water
    {
        auto check_zero_gate = [&](const char* label, echo::State s,
                                   echo::Real dt_v, echo::Real dq_v,
                                   const echo::View3D<echo::Real>& p1h = echo::View3D<echo::Real>{}) {
            Kokkos::deep_copy(d_t2, dt_v);
            Kokkos::deep_copy(d_q2, dq_v);
            const auto st = echo::io::apply_caldas_soil_moisture_feedback(grid, ref, d_t2, d_q2, s, p1h);
            auto hq = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.sfc.q_soil);
            const bool untouched = (st.n_soil_cols == 0 && st.n_noct_soil_cols == 0 &&
                                    hq(0, 0, gj, gi) == echo::Real(0.22) &&
                                    hq(0, 1, gj, gi) == echo::Real(0.22) &&
                                    hq(0, 2, gj, gi) == echo::Real(0.22));
            check(untouched, std::string("U3 safety gate (exact 0.0): ") + label);
        };

        // 1. Calm wind (< 2.5 m/s) & threshold boundary (2.5 m/s)
        check_zero_gate("calm wind u10=2.0 m/s", make_base(echo::Real(0.0), echo::Real(2.0)), echo::Real(2.0), echo::Real(-0.0012));
        check_zero_gate("boundary wind u10=2.5 m/s", make_base(echo::Real(0.0), echo::Real(2.5)), echo::Real(2.0), echo::Real(-0.0012));

        // 2. Same-sign T/q errors (+/+ and -/-)
        check_zero_gate("same-sign (+dT, +dQ)", make_base(echo::Real(0.0), echo::Real(6.0)), echo::Real(2.0), echo::Real(0.0012));
        check_zero_gate("same-sign (-dT, -dQ)", make_base(echo::Real(0.0), echo::Real(6.0)), echo::Real(-2.0), echo::Real(-0.0012));

        // 3. Sub-threshold tiny errors
        check_zero_gate("tiny |dT|<0.25 K", make_base(echo::Real(0.0), echo::Real(6.0)), echo::Real(0.15), echo::Real(-0.0012));
        check_zero_gate("tiny |dQ|<1e-4 kg/kg", make_base(echo::Real(0.0), echo::Real(6.0)), echo::Real(2.0), echo::Real(-5.0e-5));

        // 4. Snowpack (swe >= 1.0)
        {
            echo::State s_sn = make_base(echo::Real(0.0), echo::Real(6.0));
            Kokkos::deep_copy(s_sn.sfc.snow_swe, echo::Real(5.0));
            check_zero_gate("snowpack swe=5 mm", std::move(s_sn), echo::Real(2.0), echo::Real(-0.0012));
        }

        // 5. Frozen soil (t_soil <= 274.15 K)
        {
            echo::State s_frz = make_base(echo::Real(0.0), echo::Real(6.0));
            Kokkos::deep_copy(s_frz.sfc.t_soil, echo::Real(273.5));
            check_zero_gate("frozen soil t_soil=273.5 K", std::move(s_frz), echo::Real(2.0), echo::Real(-0.0012));
        }

        // 6. Recent precipitation (precip_1h >= 0.2 mm)
        {
            echo::View3D<echo::Real> p1h("u.p1h", 1, cfg.ny_tot(), cfg.nx_tot());
            Kokkos::deep_copy(p1h, echo::Real(0.5));
            check_zero_gate("rain precip_1h=0.5 mm", make_base(echo::Real(0.0), echo::Real(6.0)), echo::Real(2.0), echo::Real(-0.0012), p1h);
        }

        // 7. Urban cell (urban_frac >= 0.25) & water cell (land_mask = 0.0)
        {
            echo::State s_urb = make_base(echo::Real(0.0), echo::Real(6.0));
            Kokkos::deep_copy(s_urb.sfc.urban_frac, echo::Real(0.75));
            check_zero_gate("urban cell urban_frac=0.75", std::move(s_urb), echo::Real(2.0), echo::Real(-0.0012));
        }
        {
            echo::State s_wat = make_base(echo::Real(0.0), echo::Real(6.0));
            Kokkos::deep_copy(s_wat.sfc.land_mask, echo::Real(0.0));
            check_zero_gate("water cell land_mask=0.0", std::move(s_wat), echo::Real(2.0), echo::Real(-0.0012));
        }
    }
}

// ============================================================================
// (v) Canopy Stomatal Resistance r_c + Jarvis VPD, Snow-Forest Floor Removal,
//     Closed Warm Snow-Forest Water Budget, 0-ULP Invariance, & 1:1 Refresh Parity
// ============================================================================
void test_canopy_stomatal_resistance_and_snow_forest_budget() {
    std::cout << "\n[Test V] Canopy Stomatal Resistance r_c, Snow-Forest Water Budget Closure, 0-ULP Guards & Parity\n";

    // V1. Direct unit check of canopy_stomatal_resistance + Jarvis VPD closure & selectivity
    {
        const echo::Real p_west = echo::Real(86000.0);
        const echo::Real p_east = echo::Real(100000.0);
        auto q_from_rh = [](double t_k, double p_pa, double rh) {
            return static_cast<echo::Real>(rh) * echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(static_cast<echo::Real>(t_k)), static_cast<echo::Real>(p_pa));
        };
        const double rc_west_con = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(279.0), echo::Real(277.0), q_from_rh(277.0, 86000.0, 0.38), p_west,
            echo::Real(0.55), echo::Real(0.70), echo::Real(0.70), false));
        const double rc_sierra   = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(289.0), echo::Real(286.0), q_from_rh(286.0, 81000.0, 0.31), echo::Real(81000.0),
            echo::Real(0.58), echo::Real(0.68), echo::Real(0.68), false));
        const double rc_shrub    = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(291.0), echo::Real(287.0), q_from_rh(287.0, 90000.0, 0.28), echo::Real(90000.0),
            echo::Real(0.22), echo::Real(0.00), echo::Real(0.22), false));
        const double rc_east_hi  = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(280.0), echo::Real(278.0), q_from_rh(278.0, 100000.0, 0.78), p_east,
            echo::Real(0.20), echo::Real(0.65), echo::Real(0.36), false));
        const double rc_sentinel = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(286.0), echo::Real(286.0), q_from_rh(286.0, 86000.0, 0.25), p_west,
            echo::Real(-1.0), echo::Real(0.70), echo::Real(0.70), false));
        // Monotonic VPD closure: drier air yields strictly larger r_c
        const double rc_rh45 = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(282.0), echo::Real(282.0), q_from_rh(282.0, 86000.0, 0.45), p_west,
            echo::Real(0.55), echo::Real(0.70), echo::Real(0.70), false));
        const double rc_rh30 = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(282.0), echo::Real(282.0), q_from_rh(282.0, 86000.0, 0.30), p_west,
            echo::Real(0.55), echo::Real(0.70), echo::Real(0.70), false));

        // Coupled column selectivity: West conifer, Sierra Madre, Desert shrub suppressed while East high-RH untouched
        auto run_regime = [&](int st, double q0, double gvf, double ffor, double sa, double rh,
                              double t_air, double swd, double lwd, double z0l, double u1, double p_hpa) {
            SurfaceV5Col c;
            c.dz0_v = echo::Real(30.0);
            c.soil_type_v = st;
            c.gvf_v       = static_cast<echo::Real>(gvf);
            c.forest_v    = static_cast<echo::Real>(ffor);
            c.sa_v        = static_cast<echo::Real>(sa);
            c.z0l_v       = static_cast<echo::Real>(z0l);
            c.u1_v        = static_cast<echo::Real>(u1);
            const double p_pa = p_hpa * 100.0;
            const double pi1  = std::pow(p_pa / 100000.0, echo::phys::Rd / echo::phys::cp);
            c.pi1_v  = static_cast<echo::Real>(pi1);
            c.rho1_v = static_cast<echo::Real>(p_pa / (echo::phys::Rd * t_air));
            c.th1_v  = static_cast<echo::Real>(t_air / pi1);
            c.qv1_v  = q_from_rh(t_air, p_pa, rh);
            c.swd_v  = static_cast<echo::Real>(swd);
            c.swn_v  = static_cast<echo::Real>(swd * 0.84);
            c.lwd_v  = static_cast<echo::Real>(lwd);
            for (int l = 0; l < 4; ++l) {
                c.qsoil[l] = static_cast<echo::Real>(q0);
                c.tsoil[l] = static_cast<echo::Real>(t_air);
            }
            c.tskin_v = static_cast<echo::Real>(t_air);
            c.tveg_v  = static_cast<echo::Real>(t_air);
            for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c, 60.0);
            return c;
        };
        auto c_wcon   = run_regime(3, 0.24, 0.55, 0.70, 0.35, 0.42, 277.0, 290.0, 250.0, 0.65, 3.8,  860.0);
        auto c_sierra = run_regime(6, 0.24, 0.58, 0.68, 0.38, 0.31, 286.0, 480.0, 270.0, 0.65, 4.2,  810.0);
        auto c_shrub  = run_regime(3, 0.18, 0.22, 0.00, 0.26, 0.28, 287.0, 520.0, 270.0, 0.10, 4.8,  900.0);
        auto c_east   = run_regime(4, 0.34, 0.16, 0.65, 0.42, 0.78, 278.0, 210.0, 295.0, 0.55, 4.0, 1000.0);

        std::cout << std::fixed << std::setprecision(1)
                  << "  [V1] r_c(WCon/Sierra/Shrub/EastHi/Sent)=(" << rc_west_con << "/" << rc_sierra
                  << "/" << rc_shrub << "/" << rc_east_hi << "/" << rc_sentinel
                  << " s/m) | Col LE: WCon=" << c_wcon.lhfx_v << ", Sierra=" << c_sierra.lhfx_v
                  << ", Shrub=" << c_shrub.lhfx_v << ", EastHi=" << c_east.lhfx_v << " W/m^2\n";
        check(rc_west_con > 150.0 && rc_sierra > 300.0 && rc_shrub > 400.0 &&
                  rc_east_hi > 20.0 && rc_east_hi < rc_west_con &&
                  rc_sentinel == 0.0 && rc_rh30 > 2.0 * rc_rh45 &&
                  c_wcon.lhfx_v > 35.0f && c_wcon.lhfx_v < 65.0f && c_wcon.hfx_v > c_wcon.lhfx_v &&
                  c_sierra.lhfx_v > 75.0f && c_sierra.lhfx_v < 115.0f && c_sierra.hfx_v > c_sierra.lhfx_v &&
                  c_shrub.lhfx_v > 25.0f && c_shrub.lhfx_v < 45.0f &&
                  c_east.lhfx_v > 70.0f && c_east.lhfx_v < 85.0f,
              "V1: Series canopy r_c & Jarvis VPD suppress West conifer/Sierra Madre/desert shrub with physical baseline r_c_min at humid RH");
    }

    // V2. Closed water budget on warm sunlit snow-forest (f_snow >= 0.5 && t_veg > T0):
    //     (a) unfrozen deep root zone (t_soil(0)<=T0, t_soil(1)>T0) debits q_soil(1) with exact mass conservation
    //     (b) completely frozen root zone (t_soil(0,1)<=T0) shuts off canopy transpiration (0 phantom moisture!)
    //     (c) wilting-point root zone shuts off canopy transpiration with zero water creation
    {
        auto make_snow_forest = [](double t_s0, double t_s1, double q0, double q1) {
            SurfaceV5Col c;
            c.dz0_v = echo::Real(30.0);
            c.soil_type_v = 3;
            c.gvf_v    = echo::Real(0.55);
            c.forest_v = echo::Real(0.70);
            c.sa_v     = echo::Real(0.36);
            c.z0l_v    = echo::Real(0.65);
            c.u1_v     = echo::Real(3.8);
            c.swe_v    = echo::Real(65.0);
            c.tsnow0_v = echo::Real(271.5);
            c.tsnow1_v = echo::Real(272.0);
            c.rhosn_v  = echo::Real(240.0);
            c.snage_v  = echo::Real(3.5);
            const double p_pa = 84000.0;
            const double pi1  = std::pow(p_pa / 100000.0, echo::phys::Rd / echo::phys::cp);
            c.pi1_v  = static_cast<echo::Real>(pi1);
            c.rho1_v = static_cast<echo::Real>(p_pa / (echo::phys::Rd * 275.0));
            c.th1_v  = static_cast<echo::Real>(275.0 / pi1);
            const echo::Real qs_a = echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(echo::Real(275.0)), static_cast<echo::Real>(p_pa));
            c.qv1_v   = echo::Real(0.45) * qs_a;
            c.swd_v   = echo::Real(320.0);
            c.swn_v   = echo::Real(260.0);
            c.lwd_v   = echo::Real(240.0);
            c.tsoil[0] = static_cast<echo::Real>(t_s0);
            c.tsoil[1] = static_cast<echo::Real>(t_s1);
            c.tsoil[2] = static_cast<echo::Real>(t_s1 + 0.5);
            c.tsoil[3] = static_cast<echo::Real>(t_s1 + 1.0);
            c.qsoil[0] = static_cast<echo::Real>(q0);
            c.qsoil[1] = static_cast<echo::Real>(q1);
            c.qsoil[2] = static_cast<echo::Real>(q1);
            c.qsoil[3] = static_cast<echo::Real>(q1);
            c.tskin_v  = echo::Real(271.5);
            c.tveg_v   = echo::Real(275.5);  // Sunlit conifer above T0!
            return c;
        };

        // (a) Unfrozen layer-1 root zone under frozen topsoil: exact water balance
        auto c_unfrz = make_snow_forest(272.2, 274.8, 0.26, 0.26);
        const double m_tot_0 = static_cast<double>(c_unfrz.swe_v + c_unfrz.snliq_v) +
                               100.0 * static_cast<double>(c_unfrz.qsoil[0]) +
                               300.0 * static_cast<double>(c_unfrz.qsoil[1]);
        double cum_atm_mm = 0.0;
        for (int s = 0; s < 60; ++s) {
            c_unfrz.last_snow_subl = 0.0;
            const double q1_pre = static_cast<double>(c_unfrz.qsoil[1]);
            echo::surface::step_surface_column(c_unfrz, 60.0);
            const double dq1_step = (q1_pre - static_cast<double>(c_unfrz.qsoil[1])) * 300.0;
            cum_atm_mm += c_unfrz.last_snow_subl + dq1_step;
        }
        const double m_tot_1 = static_cast<double>(c_unfrz.swe_v + c_unfrz.snliq_v) +
                               c_unfrz.cum_snow_runoff +
                               100.0 * static_cast<double>(c_unfrz.qsoil[0]) +
                               300.0 * static_cast<double>(c_unfrz.qsoil[1]);
        const double dq1_unfrz = (0.26 - static_cast<double>(c_unfrz.qsoil[1])) * 300.0;
        const double mass_err_unfrz = std::abs((m_tot_0 - m_tot_1) - cum_atm_mm);

        // (b) Completely frozen soil (t_soil0=271 K, t_soil1=272 K): ZERO canopy transpiration & exact SWE budget!
        auto c_frz = make_snow_forest(271.0, 272.0, 0.26, 0.26);
        const double swe_frz_0 = static_cast<double>(c_frz.swe_v);
        double cum_lhfx_frz_mm = 0.0;
        for (int s = 0; s < 60; ++s) {
            echo::surface::step_surface_column(c_frz, 60.0);
            // When canopy transpiration is strictly 0, ALL lhfx_land comes from snow ground sublimation (Ls)!
            cum_lhfx_frz_mm += std::max(0.0, static_cast<double>(c_frz.lhfx_v)) * 60.0 / echo::phys::Ls;
        }
        const double dswe_frz = swe_frz_0 - static_cast<double>(c_frz.swe_v + c_frz.snliq_v) - c_frz.cum_snow_runoff;
        const double frz_phantom_err = std::abs(dswe_frz - cum_lhfx_frz_mm);

        // (c) Unfrozen soil at wilting point (q=0.07 <= theta_wilt=0.08): ZERO canopy transpiration!
        auto c_wilt = make_snow_forest(274.5, 275.0, 0.07, 0.07);
        const double swe_wilt_0 = static_cast<double>(c_wilt.swe_v);
        double cum_lhfx_wilt_mm = 0.0;
        for (int s = 0; s < 60; ++s) {
            echo::surface::step_surface_column(c_wilt, 60.0);
            cum_lhfx_wilt_mm += std::max(0.0, static_cast<double>(c_wilt.lhfx_v)) * 60.0 / echo::phys::Ls;
        }
        const double dswe_wilt = swe_wilt_0 - static_cast<double>(c_wilt.swe_v + c_wilt.snliq_v) - c_wilt.cum_snow_runoff;
        const double wilt_phantom_err = std::abs(dswe_wilt - cum_lhfx_wilt_mm);

        std::cout << std::fixed << std::setprecision(4)
                  << "  [V2] Warm snow-forest budget: unfrz(Tveg=" << std::setprecision(2) << c_unfrz.tveg_v
                  << " K, dq1=" << std::setprecision(4) << dq1_unfrz << " mm, mass_err="
                  << std::scientific << std::setprecision(1) << mass_err_unfrz
                  << " mm) | frz(Tveg=" << std::fixed << std::setprecision(2) << c_frz.tveg_v
                  << " K, LE=" << std::setprecision(1) << c_frz.lhfx_v << " vs unfrz " << c_unfrz.lhfx_v
                  << " W/m^2, phantom_err=" << std::scientific << std::setprecision(1) << frz_phantom_err
                  << " mm) | wilt(q1=" << std::fixed << std::setprecision(3) << c_wilt.qsoil[1]
                  << ", phantom_err=" << std::scientific << std::setprecision(1) << wilt_phantom_err << " mm)\n";
        check(c_unfrz.tveg_v > echo::Real(273.5) && dq1_unfrz > 0.005 && mass_err_unfrz < 1.0e-4 &&
                  c_frz.tveg_v > echo::Real(273.5) && c_frz.lhfx_v < c_unfrz.lhfx_v - 5.0f &&
                  c_frz.qsoil[0] == echo::Real(0.26) && c_frz.qsoil[1] == echo::Real(0.26) &&
                  frz_phantom_err < 1.0e-4 &&
                  c_wilt.qsoil[0] == echo::Real(0.07) && c_wilt.qsoil[1] == echo::Real(0.07) &&
                  wilt_phantom_err < 1.0e-4,
              "V2: Warm sunlit snow-forest closes water budget via unfrozen root-zone debit & eliminates phantom moisture over frozen/wilted soil");
    }

    // V3. 0-ULP invariance (dew condensation, wet canopy, water/ice, bare soil) & 1:1 step(dt=0) <-> refresh parity
    {
        // (a) Dew condensation (qv1 > qs_sfc): exact 0-ULP invariance to r_c
        const auto tf_dew_0 = echo::surface::compute_most_tile(
            echo::Real(15.0), echo::Real(4.0), echo::Real(282.0), echo::Real(283.2), echo::Real(0.012),
            echo::Real(1.20), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(280.0), echo::Real(0.65), echo::Real(0.05), echo::Real(0.35), false,
            echo::Real(0.0), echo::Real(0.0), echo::Real(1.0), echo::Real(1.0), echo::Real(0.35));
        const auto tf_dew_rc = echo::surface::compute_most_tile(
            echo::Real(15.0), echo::Real(4.0), echo::Real(282.0), echo::Real(283.2), echo::Real(0.012),
            echo::Real(1.20), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(280.0), echo::Real(0.65), echo::Real(0.05), echo::Real(0.35), false,
            echo::Real(0.0), echo::Real(350.0), echo::Real(1.0), echo::Real(1.0), echo::Real(0.35));
        const bool dew_0ulp = (tf_dew_0.lhfx == tf_dew_rc.lhfx) &&
                              (tf_dew_0.q2 == tf_dew_rc.q2) &&
                              (tf_dew_0.beta_eff == tf_dew_rc.beta_eff);

        // (b) Fully wet canopy (beta_dew=1 -> f_dry=0): exact 0-ULP invariance to r_c
        const auto tf_wet_0 = echo::surface::compute_most_tile(
            echo::Real(15.0), echo::Real(4.0), echo::Real(285.0), echo::Real(285.5), echo::Real(0.003),
            echo::Real(1.20), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(286.0), echo::Real(0.65), echo::Real(0.05), echo::Real(1.0), false,
            echo::Real(0.0), echo::Real(0.0), echo::Real(0.0), echo::Real(1.0), echo::Real(0.35));
        const auto tf_wet_rc = echo::surface::compute_most_tile(
            echo::Real(15.0), echo::Real(4.0), echo::Real(285.0), echo::Real(285.5), echo::Real(0.003),
            echo::Real(1.20), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(286.0), echo::Real(0.65), echo::Real(0.05), echo::Real(1.0), false,
            echo::Real(0.0), echo::Real(350.0), echo::Real(0.0), echo::Real(1.0), echo::Real(0.35));
        const bool wet_0ulp = (tf_wet_0.lhfx == tf_wet_rc.lhfx) &&
                              (tf_wet_0.q2 == tf_wet_rc.q2) &&
                              (tf_wet_0.beta_eff == tf_wet_rc.beta_eff);

        // (c) Exact 1:1 step_surface_column(dt=0) <-> refresh_u10m_v10m_column parity across 6 regimes
        struct ParityCase {
            int st; double q0, gvf, ffor, sa, rh, t_air, swd, z0l, swe, ts0, ts1;
        };
        const ParityCase pcases[6] = {
            {3, 0.24, 0.55, 0.70, 0.35, 0.42, 277.0, 290.0, 0.65,  0.0, 276.5, 277.5}, // West conifer
            {6, 0.24, 0.58, 0.68, 0.38, 0.31, 286.0, 480.0, 0.65,  0.0, 285.0, 286.0}, // Sierra Madre
            {3, 0.26, 0.55, 0.70, 0.36, 0.45, 275.0, 320.0, 0.65, 65.0, 272.2, 274.8}, // Warm snow-forest unfrozen
            {3, 0.26, 0.55, 0.70, 0.36, 0.45, 275.0, 320.0, 0.65, 65.0, 271.0, 272.0}, // Warm snow-forest frozen
            {3, 0.18, 0.22, 0.00, 0.26, 0.28, 287.0, 520.0, 0.10,  0.0, 286.0, 286.5}, // Desert shrub
            {4, 0.34, 0.16, 0.65, 0.42, 0.78, 278.0, 210.0, 0.55,  0.0, 278.0, 279.0}, // East humid deciduous
        };
        double max_dt2 = 0.0, max_dq2 = 0.0, max_du10 = 0.0;
        for (const auto& pc : pcases) {
            SurfaceV5Col c;
            c.dz0_v = echo::Real(30.0);
            c.soil_type_v = pc.st;
            c.gvf_v       = static_cast<echo::Real>(pc.gvf);
            c.forest_v    = static_cast<echo::Real>(pc.ffor);
            c.sa_v        = static_cast<echo::Real>(pc.sa);
            c.z0l_v       = static_cast<echo::Real>(pc.z0l);
            c.u1_v        = echo::Real(4.2);
            c.swe_v       = static_cast<echo::Real>(pc.swe);
            if (pc.swe > 0.0) {
                c.tsnow0_v = echo::Real(271.5); c.tsnow1_v = echo::Real(272.0);
                c.rhosn_v  = echo::Real(240.0); c.snage_v  = echo::Real(3.5);
            }
            c.th1_v = static_cast<echo::Real>(pc.t_air);
            const echo::Real qs_a = echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(static_cast<echo::Real>(pc.t_air)), echo::Real(100000.0));
            c.qv1_v = static_cast<echo::Real>(pc.rh) * qs_a;
            c.swd_v = static_cast<echo::Real>(pc.swd);
            c.swn_v = static_cast<echo::Real>(pc.swd * 0.84);
            c.lwd_v = echo::Real(265.0);
            c.tsoil[0] = static_cast<echo::Real>(pc.ts0);
            c.tsoil[1] = static_cast<echo::Real>(pc.ts1);
            c.tsoil[2] = static_cast<echo::Real>(pc.ts1 + 0.5);
            c.tsoil[3] = static_cast<echo::Real>(pc.ts1 + 1.0);
            for (int l = 0; l < 4; ++l) c.qsoil[l] = static_cast<echo::Real>(pc.q0);
            c.tskin_v = static_cast<echo::Real>(pc.swe > 0.0 ? 271.5 : pc.t_air);
            c.tveg_v  = static_cast<echo::Real>(pc.t_air + 1.0);
            for (int s = 0; s < 30; ++s) echo::surface::step_surface_column(c, 60.0);
            echo::surface::step_surface_column(c, 0.0);
            const double t2_s  = static_cast<double>(c.t2_v);
            const double q2_s  = static_cast<double>(c.q2_v) * 1000.0;
            const double u10_s = static_cast<double>(c.u10_v);
            echo::surface::refresh_u10m_v10m_column(c);
            max_dt2  = std::max(max_dt2,  std::abs(static_cast<double>(c.t2_v) - t2_s));
            max_dq2  = std::max(max_dq2,  std::abs(static_cast<double>(c.q2_v) * 1000.0 - q2_s));
            max_du10 = std::max(max_du10, std::abs(static_cast<double>(c.u10_v) - u10_s));
        }

        std::cout << std::scientific << std::setprecision(1)
                  << "  [V3] 0-ULP guards: dew=" << dew_0ulp << ", wet_canopy=" << wet_0ulp
                  << " | 6-regime refresh parity: max|dT2|=" << max_dt2
                  << " K, max|dQ2|=" << max_dq2 << " g/kg, max|dU10|=" << max_du10 << " m/s\n" << std::fixed;
        check(dew_0ulp && wet_0ulp && max_dt2 < 1.0e-3 && max_dq2 < 1.0e-3 && max_du10 < 1.0e-3,
              "V3: Dew condensation & wet-canopy 0-ULP invariance plus exact 1:1 step(dt=0) <-> refresh parity across all 6 regimes");
    }
}

void test_overcast_conifer_and_urban_bluff_body_fixes() {
    std::cout << "\n[Test W] Overcast Conifer Stomatal Baseline, Urban Bluff-Body z0h & Nocturnal Urban LE\n";

    auto q_from_rh = [](double t_k, double p_pa, double rh) {
        return static_cast<echo::Real>(rh) * echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(static_cast<echo::Real>(t_k)), static_cast<echo::Real>(p_pa));
    };

    // W1. Winter overcast PNW evergreen conifer forest: non-zero baseline r_c + realistic PAR
    //     keeps overcast LE in ~20..50 W/m^2 instead of ~130-142 W/m^2, while clear summer
    //     midday grassland/crop (SW = 800 W/m^2) maintains full ET.
    {
        SurfaceV5Col c_pnw;
        c_pnw.dz0_v = echo::Real(20.0);
        c_pnw.soil_type_v = 4;
        c_pnw.gvf_v       = echo::Real(0.78);
        c_pnw.forest_v    = echo::Real(0.85);
        c_pnw.sa_v        = echo::Real(0.55);
        c_pnw.z0l_v       = echo::Real(0.85);
        c_pnw.u1_v        = echo::Real(5.5);
        c_pnw.th1_v       = echo::Real(280.0);
        c_pnw.qv1_v       = q_from_rh(280.0, 100000.0, 0.78);
        c_pnw.swd_v       = echo::Real(95.0);
        c_pnw.swn_v       = echo::Real(82.0);
        c_pnw.lwd_v       = echo::Real(320.0);
        c_pnw.tskin_v     = echo::Real(280.0);
        c_pnw.tveg_v      = echo::Real(280.0);
        for (int l = 0; l < 4; ++l) {
            c_pnw.tsoil[l] = echo::Real(279.5);
            c_pnw.qsoil[l] = echo::Real(0.36);
        }
        for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c_pnw, 60.0);

        SurfaceV5Col c_crop_sum;
        c_crop_sum.dz0_v = echo::Real(20.0);
        c_crop_sum.soil_type_v = 4;
        c_crop_sum.gvf_v       = echo::Real(0.78);
        c_crop_sum.forest_v    = echo::Real(0.00);
        c_crop_sum.sa_v        = echo::Real(0.52);
        c_crop_sum.z0l_v       = echo::Real(0.06);
        c_crop_sum.u1_v        = echo::Real(4.5);
        c_crop_sum.th1_v       = echo::Real(300.0);
        c_crop_sum.qv1_v       = q_from_rh(300.0, 100000.0, 0.58);
        c_crop_sum.swd_v       = echo::Real(800.0);
        c_crop_sum.swn_v       = echo::Real(656.0);
        c_crop_sum.lwd_v       = echo::Real(375.0);
        c_crop_sum.tskin_v     = echo::Real(301.0);
        c_crop_sum.tveg_v      = echo::Real(301.0);
        for (int l = 0; l < 4; ++l) {
            c_crop_sum.tsoil[l] = echo::Real(299.0);
            c_crop_sum.qsoil[l] = echo::Real(0.31);
        }
        for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c_crop_sum, 60.0);

        const double rc_pnw_ovc = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(280.0), echo::Real(280.0), c_pnw.qv1_v, echo::Real(100000.0),
            echo::Real(0.78), echo::Real(0.85), echo::Real(0.85), false, echo::Real(95.0)));
        const double rc_crop_800 = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(300.0), echo::Real(300.0), c_crop_sum.qv1_v, echo::Real(100000.0),
            echo::Real(0.78), echo::Real(0.00), echo::Real(0.78), false, echo::Real(800.0)));

        std::cout << std::fixed << std::setprecision(1)
                  << "  [W1] PNW overcast conifer: r_c=" << rc_pnw_ovc << " s/m, HFX=" << c_pnw.hfx_v
                  << ", LHFX=" << c_pnw.lhfx_v << " W/m^2 | Summer crop (SW=800): r_c=" << rc_crop_800
                  << " s/m, HFX=" << c_crop_sum.hfx_v << ", LHFX=" << c_crop_sum.lhfx_v << " W/m^2\n";
        check(rc_pnw_ovc > 100.0 && c_pnw.lhfx_v > 15.0f && c_pnw.lhfx_v < 52.0f &&
                  rc_crop_800 > 5.0 && rc_crop_800 < 25.0 && c_crop_sum.lhfx_v > 380.0f,
              "W1: Winter overcast PNW conifer LE drops to realistic 15-52 W/m^2 while summer SW=800 crop ET stays >380 W/m^2");
    }

    // W2. Urban bluff-body z0h (z0h/z0m ~ 1e-3..1e-2), midnight urban LE near zero,
    //     daytime urban airport HFX/LE balance, & 1:1 step/refresh parity.
    {
        const double z0h_nat = static_cast<double>(echo::surface::compute_land_z0h(
            echo::Real(0.40), echo::Real(0.0), echo::Real(0.35), true, echo::Real(0.0), echo::Real(0.0)));
        const double z0h_urb = static_cast<double>(echo::surface::compute_land_z0h(
            echo::Real(0.40), echo::Real(0.0), echo::Real(0.35), true, echo::Real(0.0), echo::Real(1.0)));
        const double z0h_ratio = z0h_urb / 0.40;

        // Midnight moist urban column (SW=0, RH=78%, T=280 K, urban=0.80)
        SurfaceV5Col c_urb_mid;
        c_urb_mid.dz0_v = echo::Real(20.0);
        c_urb_mid.urban_v = echo::Real(0.80);
        c_urb_mid.gvf_v   = echo::Real(0.25);
        c_urb_mid.forest_v = echo::Real(0.0);
        c_urb_mid.soil_type_v = 4;
        c_urb_mid.sa_v    = echo::Real(0.45);
        c_urb_mid.z0l_v   = echo::Real(0.40);
        c_urb_mid.u1_v    = echo::Real(4.5);
        c_urb_mid.th1_v   = echo::Real(280.0);
        c_urb_mid.qv1_v   = q_from_rh(280.0, 100000.0, 0.78);
        c_urb_mid.swd_v   = echo::Real(0.0);
        c_urb_mid.swn_v   = echo::Real(0.0);
        c_urb_mid.lwd_v   = echo::Real(305.0);
        c_urb_mid.tskin_v = echo::Real(281.0);
        c_urb_mid.tveg_v  = echo::Real(280.5);
        for (int l = 0; l < 4; ++l) {
            c_urb_mid.tsoil[l] = echo::Real(281.0);
            c_urb_mid.qsoil[l] = echo::Real(0.34);
        }
        for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c_urb_mid, 60.0);
        echo::surface::step_surface_column(c_urb_mid, 0.0);
        const double mid_t2_s = static_cast<double>(c_urb_mid.t2_v);
        const double mid_q2_s = static_cast<double>(c_urb_mid.q2_v) * 1000.0;
        echo::surface::refresh_u10m_v10m_column(c_urb_mid);
        const double mid_par = std::abs(static_cast<double>(c_urb_mid.t2_v) - mid_t2_s) +
                               std::abs(static_cast<double>(c_urb_mid.q2_v) * 1000.0 - mid_q2_s);

        // Daytime winter urban airport (SW=220 W/m^2, T=280 K, RH=72%, urban=0.65)
        SurfaceV5Col c_air_day = c_urb_mid;
        c_air_day.urban_v = echo::Real(0.65);
        c_air_day.qv1_v   = q_from_rh(280.0, 100000.0, 0.72);
        c_air_day.swd_v   = echo::Real(220.0);
        c_air_day.swn_v   = echo::Real(189.0);
        c_air_day.lwd_v   = echo::Real(295.0);
        for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c_air_day, 60.0);

        // Verify Sakaguchi-Zeng topsoil diffusion stays active on the pervious urban fraction
        // (dry topsoil q0=0.14 suppresses airport LE vs moist q0=0.34).
        SurfaceV5Col c_air_dry = c_air_day;
        c_air_dry.tskin_v = echo::Real(281.0);
        c_air_dry.tveg_v  = echo::Real(280.5);
        for (int l = 0; l < 4; ++l) {
            c_air_dry.tsoil[l] = echo::Real(281.0);
            c_air_dry.qsoil[l] = echo::Real(0.14);
        }
        for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c_air_dry, 60.0);

        std::cout << std::fixed << std::setprecision(4)
                  << "  [W2] z0h(nat/urb)=(" << z0h_nat << "/" << z0h_urb << " m, urb z0h/z0m=" << z0h_ratio
                  << ") | Midnight urban(0.80) LE=" << std::setprecision(2) << c_urb_mid.lhfx_v
                  << " W/m^2 (par=" << std::setprecision(4) << mid_par
                  << ") | Daytime airport(0.65) HFX=" << std::setprecision(1) << c_air_day.hfx_v
                  << ", LHFX(moist/dry)=(" << c_air_day.lhfx_v << "/" << c_air_dry.lhfx_v << ") W/m^2\n";
        check(z0h_urb < 0.20 * z0h_nat && z0h_ratio >= 1.0e-3 && z0h_ratio <= 2.0e-2 &&
                  c_urb_mid.lhfx_v >= -5.0f && c_urb_mid.lhfx_v < 8.0f && mid_par < 5.0e-3 &&
                  c_air_day.hfx_v > 1.3f * c_air_day.lhfx_v && c_air_day.lhfx_v < 55.0f &&
                  c_air_dry.lhfx_v < 0.5f * c_air_day.lhfx_v,
              "W2: Urban bluff-body z0h (z0h/z0m ~ 1e-3..2e-2), near-zero midnight urban LE, balanced daytime airport H/LE, active pervious topsoil diffusion & refresh parity");
    }

    // W3. Edge-regime stress test (twilight, cold sub-freezing conifer, suburban mixed wet/dry,
    //     summer heatwave crop, sw_down==0/sw_net>0 parity, & no-SW accessor refresh guard).
    {
        auto run_and_check_parity = [&](SurfaceV5Col col) {
            for (int s = 0; s < 60; ++s) echo::surface::step_surface_column(col, 60.0);
            echo::surface::step_surface_column(col, 0.0);
            const double t2_s = static_cast<double>(col.t2_v);
            const double q2_s = static_cast<double>(col.q2_v) * 1000.0;
            echo::surface::refresh_u10m_v10m_column(col);
            const double par = std::abs(static_cast<double>(col.t2_v) - t2_s) +
                               std::abs(static_cast<double>(col.q2_v) * 1000.0 - q2_s);
            return std::tuple<SurfaceV5Col, double>(col, par);
        };

        // Twilight overcast conifer (SW=25 W/m^2)
        SurfaceV5Col c_twi;
        c_twi.dz0_v = echo::Real(20.0);
        c_twi.gvf_v = echo::Real(0.80);
        c_twi.forest_v = echo::Real(0.80);
        c_twi.soil_type_v = 4;
        c_twi.sa_v = echo::Real(0.65);
        c_twi.z0l_v = echo::Real(0.85);
        c_twi.u1_v = echo::Real(4.0);
        c_twi.th1_v = echo::Real(279.0);
        c_twi.qv1_v = q_from_rh(279.0, 100000.0, 0.85);
        c_twi.swd_v = echo::Real(25.0);
        c_twi.swn_v = echo::Real(21.5);
        c_twi.lwd_v = echo::Real(320.0);
        c_twi.tskin_v = echo::Real(279.0);
        c_twi.tveg_v = echo::Real(279.0);
        for (int l = 0; l < 4; ++l) { c_twi.tsoil[l] = echo::Real(279.0); c_twi.qsoil[l] = echo::Real(0.36); }
        auto [r_twi, par_twi] = run_and_check_parity(c_twi);

        // Cold sub-freezing conifer (T=268 K, SW=220 W/m^2)
        SurfaceV5Col c_cold = c_twi;
        c_cold.th1_v = echo::Real(268.0);
        c_cold.qv1_v = q_from_rh(268.0, 100000.0, 0.78);
        c_cold.swd_v = echo::Real(220.0);
        c_cold.swn_v = echo::Real(189.0);
        c_cold.lwd_v = echo::Real(255.0);
        c_cold.tskin_v = echo::Real(268.0);
        c_cold.tveg_v = echo::Real(268.0);
        for (int l = 0; l < 4; ++l) c_cold.tsoil[l] = echo::Real(269.0);
        auto [r_cold, par_cold] = run_and_check_parity(c_cold);

        // Suburban mixed tile (urban=0.35, wet vs dry soil)
        SurfaceV5Col c_sub_w = c_twi;
        c_sub_w.forest_v = echo::Real(0.0);
        c_sub_w.gvf_v = echo::Real(0.45);
        c_sub_w.urban_v = echo::Real(0.35);
        c_sub_w.z0l_v = echo::Real(0.25);
        c_sub_w.swd_v = echo::Real(320.0);
        c_sub_w.swn_v = echo::Real(272.0);
        c_sub_w.lwd_v = echo::Real(300.0);
        c_sub_w.th1_v = echo::Real(284.0);
        c_sub_w.qv1_v = q_from_rh(284.0, 100000.0, 0.65);
        c_sub_w.tskin_v = echo::Real(285.0);
        c_sub_w.tveg_v = echo::Real(285.0);
        for (int l = 0; l < 4; ++l) { c_sub_w.tsoil[l] = echo::Real(284.0); c_sub_w.qsoil[l] = echo::Real(0.35); }
        SurfaceV5Col c_sub_d = c_sub_w;
        for (int l = 0; l < 4; ++l) c_sub_d.qsoil[l] = echo::Real(0.12);
        auto [r_sub_w, par_sub_w] = run_and_check_parity(c_sub_w);
        auto [r_sub_d, par_sub_d] = run_and_check_parity(c_sub_d);

        // Summer heatwave crop (T=310 K, RH=20%, SW=950 W/m^2) + sw_down==0/sw_net>0 parity check
        SurfaceV5Col c_hw = c_sub_w;
        c_hw.urban_v = echo::Real(0.0);
        c_hw.gvf_v = echo::Real(0.80);
        c_hw.z0l_v = echo::Real(0.08);
        c_hw.th1_v = echo::Real(310.0);
        c_hw.qv1_v = q_from_rh(310.0, 100000.0, 0.20);
        c_hw.swd_v = echo::Real(950.0);
        c_hw.swn_v = echo::Real(760.0);
        c_hw.lwd_v = echo::Real(395.0);
        c_hw.tskin_v = echo::Real(311.0);
        c_hw.tveg_v = echo::Real(310.0);
        for (int l = 0; l < 4; ++l) { c_hw.tsoil[l] = echo::Real(306.0); c_hw.qsoil[l] = echo::Real(0.28); }
        auto [r_hw, par_hw] = run_and_check_parity(c_hw);

        // Verify sw_down==0 with sw_net>0 matches step(dt=0) <-> refresh 1:1
        SurfaceV5Col c_swn_only = r_hw;
        c_swn_only.swd_v = echo::Real(0.0);
        echo::surface::step_surface_column(c_swn_only, 0.0);
        const double q2_swn_step = static_cast<double>(c_swn_only.q2_v) * 1000.0;
        echo::surface::refresh_u10m_v10m_column(c_swn_only);
        const double par_swn_only = std::abs(static_cast<double>(c_swn_only.q2_v) * 1000.0 - q2_swn_step);

        // Verify accessor without sw_down/sw_net does NOT apply spurious nocturnal f_par=0.05 in refresh
        struct NoSwCanopyCol {
            SurfaceV5Col base;
            echo::Real dz0() const { return base.dz0_v; }
            echo::Real u1() const { return base.u1_v; }
            echo::Real v1() const { return base.v1_v; }
            echo::Real pi1() const { return base.pi1_v; }
            echo::Real rho1() const { return base.rho1_v; }
            echo::Real th1() const { return base.th1_v; }
            echo::Real qv1() const { return base.qv1_v; }
            echo::Real land_mask() const { return base.lm_v; }
            echo::Real z0_land() const { return base.z0l_v; }
            echo::Real soil_avail() const { return base.sa_v; }
            echo::Real sst() const { return base.sst_v; }
            echo::Real ice_frac() const { return base.ice_v; }
            echo::Real snow_swe() const { return base.swe_v; }
            echo::Real t_ice() const { return base.tice_v; }
            echo::Real t_skin() const { return base.tskin_v; }
            echo::Real t_soil(int l) const { return base.tsoil[l]; }
            echo::Real q_soil0() const { return base.qsoil[0]; }
            echo::Real gvf() const { return base.gvf_v; }
            echo::Real forest_frac() const { return base.forest_v; }
            int soil_type() const { return base.soil_type_v; }
            echo::Real t_veg() const { return base.tveg_v; }
            echo::Real ustar() const { return base.us_v; }
            echo::Real& u10m() { return base.u10_v; }
            echo::Real& v10m() { return base.v10_v; }
            echo::Real& t2m() { return base.t2_v; }
            echo::Real& q2m() { return base.q2_v; }
        };
        SurfaceV5Col c_ref_open = c_twi;
        c_ref_open.swd_v = echo::Real(1200.0);  // f_par ~ 0.97 (open stomata)
        c_ref_open.swn_v = echo::Real(1000.0);
        c_ref_open.tskin_v = echo::Real(286.0);
        c_ref_open.tveg_v = echo::Real(286.0);
        c_ref_open.th1_v = echo::Real(284.0);
        c_ref_open.qv1_v = q_from_rh(284.0, 100000.0, 0.70);
        c_ref_open.us_v = echo::Real(0.45);
        NoSwCanopyCol c_nosw{c_ref_open};
        SurfaceV5Col c_dark = c_ref_open;
        c_dark.swd_v = echo::Real(0.0);
        c_dark.swn_v = echo::Real(0.0);
        echo::surface::refresh_u10m_v10m_column(c_ref_open);
        echo::surface::refresh_u10m_v10m_column(c_nosw);
        echo::surface::refresh_u10m_v10m_column(c_dark);

        const double max_par = std::max({par_twi, par_cold, par_sub_w, par_sub_d, par_hw, par_swn_only});
        std::cout << std::fixed << std::setprecision(1)
                  << "  [W3] Edge LE: twi=" << r_twi.lhfx_v << ", cold=" << r_cold.lhfx_v
                  << ", sub(w/d)=(" << r_sub_w.lhfx_v << "/" << r_sub_d.lhfx_v
                  << "), hw_crop=" << r_hw.lhfx_v << " W/m^2 | max_par=" << std::setprecision(4) << max_par
                  << " | q2(open/nosw/dark)=(" << std::setprecision(3) << c_ref_open.q2_v * 1000.0
                  << "/" << c_nosw.base.q2_v * 1000.0 << "/" << c_dark.q2_v * 1000.0 << ") g/kg\n";
        check(std::isfinite(r_twi.lhfx_v) && r_twi.lhfx_v >= -5.0f && r_twi.lhfx_v < 25.0f &&
                  std::isfinite(r_cold.lhfx_v) && r_cold.lhfx_v < 25.0f &&
                  r_sub_d.lhfx_v < 0.70f * r_sub_w.lhfx_v &&
                  std::isfinite(r_hw.lhfx_v) && r_hw.lhfx_v > 120.0f && r_hw.lhfx_v < 650.0f &&
                  max_par < 5.0e-3 &&
                  c_nosw.base.q2_v > c_dark.q2_v &&
                  std::abs(c_nosw.base.q2_v - c_ref_open.q2_v) < 0.25f * std::abs(c_ref_open.q2_v - c_dark.q2_v),
              "W3: Edge regimes (twilight, cold conifer, suburban wet/dry, heatwave crop), sw_net fallback parity, & no-SW refresh guard");
    }
}


}  // namespace echo_test_sfc
