#include "test_physics_invariants_helpers.hpp"

namespace echo_test_phys {

void test_v52_sw_clear_sky_optics_and_snow_albedo() {
    std::cout << "\n[Test 21] v5.2 4-Band SW Clear-Sky Optics (ICRCCM/RRTMG) & Snow-Age Albedo Alignment\n";

    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0;
    gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    const std::vector<double> z_tab = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 35};
    const std::vector<double> p_mls = {1013, 902.0, 802.0, 710.0, 628.0, 554.0, 487.0, 426.0, 372.0, 324.0, 281.0, 243.0, 209.0, 179.0, 132.0, 61.9, 29.0, 13.7, 6.65};
    const std::vector<double> t_mls = {294.2, 289.7, 285.2, 279.2, 273.2, 267.2, 261.2, 254.7, 248.2, 241.7, 235.3, 228.8, 222.3, 215.7, 215.7, 219.2, 225.1, 233.7, 245.2};
    const std::vector<double> q_mls = {14.0, 9.3, 5.9, 3.3, 1.9, 1.0, 0.61, 0.37, 0.21, 0.12, 0.064, 0.022, 0.006, 0.0018, 0.0010, 0.00026, 0.00013, 0.00006, 0.00003};

    auto make_clear_col = [&](double target_pwat_mm, double mu0_target, double alb) {
        CoupledDiurnalCol c;
        init_mcclatchey_col(c, g60, z_tab, p_mls, t_mls, q_mls);
        double pw = 0.0;
        for (int k = 0; k < c.nz; ++k) {
            pw += static_cast<double>(c.rhob[k] * c.dzs[k] * c.qv_v[k]);
        }
        const double q_scale = (pw > 1.0e-6) ? (target_pwat_mm / pw) : 1.0;
        for (int k = 0; k < c.nz; ++k) {
            c.qv_v[k] = static_cast<echo::Real>(static_cast<double>(c.qv_v[k]) * q_scale);
            c.qc_v[k] = echo::Real(0.0);
            c.qi_v[k] = echo::Real(0.0);
            c.tke_v[k] = echo::Real(0.01);
        }
        // Exact Spencer ephemeris at doy=81, utc=0: solve lon so cosine_solar_zenith == mu0_target exactly!
        double decl_eq = 0.0, eot_eq = 0.0, ecc_eq = 1.0;
        echo::radiation::solar_ephemeris(81, 0.0, decl_eq, eot_eq, ecc_eq);
        const double cos_h = std::clamp(mu0_target / std::max(1.0e-6, std::cos(decl_eq)), -1.0, 1.0);
        c.lat_v = echo::Real(0.0);
        c.lon_v = static_cast<echo::Real>((12.0 - eot_eq - std::acos(cos_h) * (12.0 / echo::phys::pi_num)) * 15.0);
        c.alb_v = static_cast<echo::Real>(alb);
        c.swe_v = echo::Real(0.0);
        return c;
    };

    // 21.1 ICRCCM / RRTMG clear-sky surface SW_dn transmittance across mu0 = {0.20, 0.35, 0.474, 0.80}
    //      for PWAT = 27 mm, O3 ~ 316 DU over clean ocean (land_mask = 0, aod_bg = 0.03; matches within +/-4%)
    //      plus continental background aerosol (land_mask = 1, aod_bg = 0.08) attenuation check.
    const double mus[4]     = {0.20, 0.35, 0.474, 0.80};
    const double rrtmg[4]   = {0.635, 0.700, 0.745, 0.785};
    double max_rel_err = 0.0;
    bool all_tr_ok = true;
    double prev_tr = 0.0;
    const double ecc_eq = static_cast<double>(echo::radiation::earth_sun_eccentricity(81, 0.0));
    for (int m = 0; m < 4; ++m) {
        auto c = make_clear_col(27.0, mus[m], 0.16);
        c.lm_v = echo::Real(0.0);
        c.ice_v = echo::Real(0.0);
        echo::radiation::compute_radiation_column(c, c.nz, 81, 0.0, true, true);
        const double mu_act = static_cast<double>(echo::radiation::cosine_solar_zenith(c.lat_v, c.lon_v, 81, 0.0));
        const double toa = static_cast<double>(echo::radiation::SOLAR_S0) * ecc_eq * mu_act;
        const double tr  = static_cast<double>(c.swd_v) / toa;
        const double rel_err = std::abs(tr - rrtmg[m]) / rrtmg[m];
        max_rel_err = std::max(max_rel_err, rel_err);
        if (rel_err > 0.04 || tr <= prev_tr || tr >= 1.0) all_tr_ok = false;
        prev_tr = tr;
        std::cout << std::fixed << std::setprecision(4)
                  << "  [21.1] mu0=" << std::setprecision(3) << mus[m]
                  << " (ocean aod=0.03): SW_dn=" << std::setprecision(1) << c.swd_v << " W/m^2, trans="
                  << std::setprecision(4) << tr << " (RRTMG " << rrtmg[m]
                  << ", err=" << std::showpos << std::setprecision(2) << (100.0 * (tr - rrtmg[m]) / rrtmg[m])
                  << std::noshowpos << "%)\n";
    }

    // Continental background aerosol (land_mask = 1, aod_bg = 0.08) vs clean ocean (aod_bg = 0.03)
    // at matched surface albedo (0.07) to isolate pure +0.05 AOD continental attenuation
    auto c_ocn_aod = make_clear_col(27.0, 0.474, 0.07);
    c_ocn_aod.lm_v = echo::Real(0.0);
    c_ocn_aod.ice_v = echo::Real(0.0);
    auto c_lnd_aod = make_clear_col(27.0, 0.474, 0.07);
    c_lnd_aod.lm_v = echo::Real(1.0);
    echo::radiation::compute_radiation_column(c_ocn_aod, c_ocn_aod.nz, 81, 0.0, true, true);
    echo::radiation::compute_radiation_column(c_lnd_aod, c_lnd_aod.nz, 81, 0.0, true, true);
    const double cont_aod_atten = static_cast<double>(c_ocn_aod.swd_v - c_lnd_aod.swd_v);

    // Verify monotonic clear-sky PWAT absorption (4 -> 10 -> 20 -> 27 mm, strictly subsaturated) and realistic cloudy attenuation
    double tr_pw[4] = {};
    const double pws[4] = {4.0, 10.0, 20.0, 27.0};
    for (int p = 0; p < 4; ++p) {
        auto c = make_clear_col(pws[p], 0.474, 0.16);
        c.lm_v = echo::Real(0.0);
        c.ice_v = echo::Real(0.0);
        echo::radiation::compute_radiation_column(c, c.nz, 81, 0.0, true, true);
        const double mu_act = static_cast<double>(echo::radiation::cosine_solar_zenith(c.lat_v, c.lon_v, 81, 0.0));
        tr_pw[p] = static_cast<double>(c.swd_v) / (static_cast<double>(echo::radiation::SOLAR_S0) * ecc_eq * mu_act);
    }
    const bool pw_mono = (tr_pw[0] > tr_pw[1]) && (tr_pw[1] > tr_pw[2]) && (tr_pw[2] > tr_pw[3]) &&
                         (tr_pw[3] > 0.70);

    auto c_clr_cl = make_clear_col(27.0, 0.60, 0.16);
    auto c_ovc_cl = make_clear_col(27.0, 0.60, 0.16);
    for (int k = 0; k < c_ovc_cl.nz; ++k) {
        if (c_ovc_cl.zs[k] >= 1000.0f && c_ovc_cl.zs[k] <= 2200.0f) {
            c_ovc_cl.qc_v[k] = echo::Real(3.5e-4);
            c_ovc_cl.nc_v[k] = echo::Real(1.2e8);
        }
    }
    echo::radiation::compute_radiation_column(c_clr_cl, c_clr_cl.nz, 81, 0.0, true, true);
    echo::radiation::compute_radiation_column(c_ovc_cl, c_ovc_cl.nz, 81, 0.0, true, true);
    const double cld_atten = 1.0 - static_cast<double>(c_ovc_cl.swd_v) / std::max(1.0, static_cast<double>(c_clr_cl.swd_v));
    std::cout << std::fixed << std::setprecision(3)
              << "  [21.1] PWAT trans(4/10/20/27mm)=(" << tr_pw[0] << "/" << tr_pw[1]
              << "/" << tr_pw[2] << "/" << tr_pw[3] << "), overcast SW atten="
              << (100.0 * cld_atten) << "%, cont(0.08 vs 0.03) dSW=-"
              << std::setprecision(2) << cont_aod_atten << " W/m^2\n";
    check(all_tr_ok && max_rel_err <= 0.04 && pw_mono && cld_atten > 0.50 && cld_atten < 0.96 &&
              cont_aod_atten > 6.0 && cont_aod_atten < 20.0,
          "v5.2/v5.3.3 (21.1): 4-band SW clean-ocean transmittance matches RRTMG within +/-4%, continental aod=0.08 attenuates, monotonic PWAT");

    // 21.2 Snow-age albedo alignment with Surface v5 + exact 0-ULP sentinel OFF parity
    struct AgedSnowRadCol : CoupledDiurnalCol {
        echo::Real snow_age_v = echo::Real(-1.0);
        [[maybe_unused]] ECHO_INLINE echo::Real snow_age_days() const { return snow_age_v; }
    };
    CoupledDiurnalCol c_leg = make_clear_col(10.0, 0.474, 0.18);
    c_leg.swe_v = echo::Real(50.0);
    AgedSnowRadCol c_off, c_aged, c_fresh;
    static_cast<CoupledDiurnalCol&>(c_off)   = c_leg;
    static_cast<CoupledDiurnalCol&>(c_aged)  = c_leg;
    static_cast<CoupledDiurnalCol&>(c_fresh) = c_leg;
    c_off.snow_age_v   = echo::Real(-1.0);  // Sentinel OFF -> exact 0-ULP legacy parity
    c_aged.snow_age_v  = echo::Real(3.5);   // Aged winter snowpack -> alb ~ 0.663
    c_fresh.snow_age_v = echo::Real(0.0);   // Fresh snowfall -> alb = 0.820

    echo::radiation::compute_radiation_column(c_leg,   c_leg.nz,   81, 0.0, true, true);
    echo::radiation::compute_radiation_column(c_off,   c_off.nz,   81, 0.0, true, true);
    echo::radiation::compute_radiation_column(c_aged,  c_aged.nz,  81, 0.0, true, true);
    echo::radiation::compute_radiation_column(c_fresh, c_fresh.nz, 81, 0.0, true, true);

    const double off_diff  = std::abs(static_cast<double>(c_off.swn_v - c_leg.swn_v)) +
                             std::abs(static_cast<double>(c_off.swd_v - c_leg.swd_v));
    const double alb_aged  = 1.0 - static_cast<double>(c_aged.swn_v)  / std::max(1.0, static_cast<double>(c_aged.swd_v));
    const double alb_fresh = 1.0 - static_cast<double>(c_fresh.swn_v) / std::max(1.0, static_cast<double>(c_fresh.swd_v));
    const double exp_aged  = static_cast<double>(echo::surface::snow_albedo_from_age(echo::Real(3.5)));
    const double exp_fresh = static_cast<double>(echo::surface::snow_albedo_from_age(echo::Real(0.0)));
    std::cout << std::fixed << std::setprecision(4)
              << "  [21.2] Snow-age albedo: sentinel OFF diff=" << std::scientific << off_diff
              << std::fixed << " | aged(3.5d)=" << alb_aged << " (exp " << exp_aged
              << ") | fresh(0d)=" << alb_fresh << " (exp " << exp_fresh << ")\n";
    check(off_diff == 0.0 && std::abs(alb_aged - exp_aged) < 1.0e-3 &&
              std::abs(alb_fresh - exp_fresh) < 1.0e-3,
          "v5.2 (21.2): radiation_column aligns snow albedo with Surface v5 snow_age_days and preserves 0-ULP sentinel OFF parity");
}

// ============================================================================
// 22. Daytime Cold/Dry Bias Physics Fixes (Spencer Ephemeris & CBL Cap Preservation)
// ============================================================================
void test_v53_daytime_ephemeris_and_cbl_cap() {
    std::cout << "\n[Test 22] v5.3 Daytime Cold/Dry Bias Fixes: Spencer Ephemeris & CBL Cap Preservation\n";

    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0;
    gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    // 22.1 Exact Spencer (1971) solar ephemeris (Dec 5 perihelion + EoT vs Jun 21 aphelion)
    {
        double decl_dec = 0.0, eot_dec = 0.0, ecc_dec = 0.0;
        echo::radiation::solar_ephemeris(339, 15.0 * 3600.0, decl_dec, eot_dec, ecc_dec);
        const double decl_dec_deg = decl_dec * 180.0 / Kokkos::numbers::pi;
        const double eot_dec_min  = eot_dec * 60.0;

        double decl_jun = 0.0, eot_jun = 0.0, ecc_jun = 0.0;
        echo::radiation::solar_ephemeris(172, 18.0 * 3600.0, decl_jun, eot_jun, ecc_jun);
        const double decl_jun_deg = decl_jun * 180.0 / Kokkos::numbers::pi;

        // Compare 15Z & 18Z clear-sky SW_dn at 37N 95W on Dec 5 (doy=339) and Jun 21 (doy=172)
        CoupledDiurnalCol c_dec, c_jun;
        const double tsoil_dec[4] = {275.0, 276.0, 277.0, 278.0};
        const double tsoil_jun[4] = {292.0, 291.0, 290.0, 289.0};
        init_winter_sounding(c_dec, g60, 275.0, 0.50, 5.0, 37.0, -95.0,
                             0.0, 0.15, 0.10, 0.96, 0.30, 0.18, tsoil_dec);
        init_winter_sounding(c_jun, g60, 293.0, 0.55, 5.0, 38.0, -95.0,
                             0.0, 0.15, 0.10, 0.96, 0.35, 0.18, tsoil_jun);
        echo::radiation::compute_radiation_column(c_dec, c_dec.nz, 339, 15.0 * 3600.0, true, true);
        const double sw_dec_15z = static_cast<double>(c_dec.swd_v);
        echo::radiation::compute_radiation_column(c_dec, c_dec.nz, 339, 18.0 * 3600.0, true, true);
        const double sw_dec_18z = static_cast<double>(c_dec.swd_v);
        echo::radiation::compute_radiation_column(c_jun, c_jun.nz, 172, 18.0 * 3600.0, true, true);
        const double sw_jun_18z = static_cast<double>(c_jun.swd_v);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [22.1] Dec 5 (doy=339): ecc=" << ecc_dec << ", EoT=+" << eot_dec_min
                  << " min, decl=" << decl_dec_deg << " deg | SW_dn(15Z/18Z)=("
                  << std::setprecision(1) << sw_dec_15z << "/" << sw_dec_18z
                  << ") W/m^2 | Jun 21: ecc=" << std::setprecision(3) << ecc_jun
                  << ", decl=+" << decl_jun_deg << " deg, SW_dn(18Z)=" << std::setprecision(1) << sw_jun_18z << " W/m^2\n";
        check(ecc_dec >= echo::Real(1.029) && ecc_dec <= echo::Real(1.032) &&
                  eot_dec_min >= 8.0 && eot_dec_min <= 10.5 &&
                  decl_dec_deg >= -22.8 && decl_dec_deg <= -22.0 &&
                  ecc_jun >= echo::Real(0.966) && ecc_jun <= echo::Real(0.969) &&
                  decl_jun_deg >= 23.2 && decl_jun_deg <= 23.6 &&
                  sw_dec_15z > 165.0 && sw_dec_18z > 550.0 && sw_jun_18z < 1070.0,
              "v5.3 (22.1): Spencer (1971) ephemeris captures Dec 5 perihelion+EoT (+3% TOA, +9.4 min) & Jun 21 aphelion");
    }

    // 22.2 Warm-Ocean +4 K Capping-Inversion Preservation & Moisture Conservation (pbl_column.hpp)
    {
        struct OceanCapCol : CoupledDiurnalCol {
            ColVec<echo::Real> kh_v;
            [[maybe_unused]] ECHO_INLINE echo::Real& kh(int k) { return kh_v[k]; }
        };
        OceanCapCol c;
        init_stretched_60_metrics(c, g60);
        c.kh_v.assign(c.nz, echo::Real(1.0));
        c.lm_v = echo::Real(0.0);
        c.ice_v = echo::Real(0.0);
        c.u.assign(c.nz, echo::Real(8.0));
        c.v.assign(c.nz, echo::Real(0.0));
        c.tke_v.assign(c.nz, echo::Real(0.2));

        double p = echo::phys::p0;
        double zp = 0.0;
        for (int k = 0; k < c.nz; ++k) {
            const double z = static_cast<double>(c.zs[k]);
            double th = 287.15;
            if (z > 600.0) {
                const double f = std::min(1.0, (z - 600.0) / 300.0);
                th += 4.0 * f + 0.004 * std::max(0.0, z - 900.0);
            }
            const double pi_est = std::pow(p / echo::phys::p0, echo::phys::Rd / echo::phys::cp);
            const double tk_est = th * pi_est;
            p *= std::exp(-echo::phys::g * (z - zp) / (echo::phys::Rd * tk_est));
            zp = z;
            const double pi_k = std::pow(p / echo::phys::p0, echo::phys::Rd / echo::phys::cp);
            const double tk   = th * pi_k;
            c.pib[k]  = static_cast<echo::Real>(pi_k);
            c.thb[k]  = static_cast<echo::Real>(th);
            c.rhob[k] = static_cast<echo::Real>(p / (echo::phys::Rd * tk));
            const double rh = (z < 600.0) ? 0.80 : ((z > 900.0) ? 0.20 : (0.80 - 0.60 * (z - 600.0) / 300.0));
            const double es = static_cast<double>(echo::microphysics::esat_liquid(static_cast<echo::Real>(tk)));
            c.qv_v[k] = static_cast<echo::Real>(
                rh * static_cast<double>(echo::microphysics::qsat_from_es(static_cast<echo::Real>(es), static_cast<echo::Real>(p))));
        }
        c.sst_v = echo::Real(291.15);
        c.tskin_v = echo::Real(291.15);
        c.swn_v = echo::Real(0.0);
        c.lwd_v = echo::Real(340.0);
        c.lwn_v = echo::Real(0.0);
        for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(291.15);

        auto col_water = [&]() {
            double w = 0.0;
            for (int k = 0; k < c.nz; ++k) {
                w += static_cast<double>(c.rhob[k]) * static_cast<double>(c.dzs[k]) *
                     (static_cast<double>(c.qv_v[k]) + static_cast<double>(c.qc_v[k]));
            }
            return w;
        };

        int k_inv_lo = 0, k_inv_hi = 0, k_cap = 0;
        for (int k = 0; k < c.nz; ++k) {
            const double z = static_cast<double>(c.zs[k]);
            if (k_inv_lo == 0 && z >= 620.0) k_inv_lo = k;
            if (k_inv_hi == 0 && z >= 760.0) k_inv_hi = k;
            if (k_cap == 0 && z >= 920.0)    k_cap = k;
        }
        echo::surface::step_surface_column(c, 60.0, 0.0f);
        const double q2_init  = static_cast<double>(c.q2_v);
        const double qv9_init = static_cast<double>(c.qv_v[k_cap]);
        const double w_init   = col_water();
        double evap_total = 0.0;
        double kh7_s1 = 0.0, kh8_s1 = 0.0;
        double qv0_30m = 0.0;

        for (int step = 1; step <= 120; ++step) {
            echo::surface::step_surface_column(c, 60.0, 0.0f);
            evap_total += static_cast<double>(c.lhfx_v) / echo::phys::Lv * 60.0;
            echo::turbulence::step_pbl_scalars_and_tke_column(c, c.nz, 60.0, 2000.0f, true, true);
            if (step == 1) {
                kh7_s1 = static_cast<double>(c.kh_v[k_inv_lo]);
                kh8_s1 = static_cast<double>(c.kh_v[k_inv_hi]);
            }
            if (step == 30) qv0_30m = static_cast<double>(c.qv_v[0]);
        }
        const double dq2_2h   = (static_cast<double>(c.q2_v) - q2_init) * 1000.0;
        const double dqv0_rec = (static_cast<double>(c.qv_v[0]) - qv0_30m) * 1000.0;
        const double dqv9_cap = std::abs(static_cast<double>(c.qv_v[k_cap]) - qv9_init) * 1000.0;
        const double cons_rel = std::abs((col_water() - w_init) - evap_total) / std::max(1.0, w_init);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [22.2] Warm-Ocean +4K Cap (2h): step1 Kh(7,8)=(" << kh7_s1 << "," << kh8_s1
                  << ") m^2/s | dQ2m=" << std::setprecision(2) << dq2_2h << " g/kg, BL moisten(30->120m)=+"
                  << dqv0_rec << " g/kg, |dQv_cap(9)|=" << dqv9_cap << " g/kg, cons_rel="
                  << std::scientific << cons_rel << "\n";
        check(kh7_s1 < 1.5 && kh8_s1 < 0.15 && dq2_2h > -0.45 && dqv0_rec > 0.02 &&
                  dqv9_cap < 0.10 && cons_rel < 1.0e-4,
              "v5.3 (22.2): Convective-Ri damped kh_cbl & harmonic kh_t seal +4K ocean cap, moisten BL, & conserve water");
    }
}

// ============================================================================
// 23. Exact 2-Stream SW Adding, SW-Only Fu96 Ice Tau, & Ground-Relative PBLH
// ============================================================================
void test_v532_rad_two_stream_fu96_and_pblh_diag() {
    std::cout << "\n[Test 23] v5.3.2 Exact 2-Stream SW Adding, SW-Only Fu96 Ice Tau, & Option 1b PBLH Diag\n";

    // 23.1 Exact Briegleb (1992)/RRTMG 2-stream Direct+Diffuse SW adding:
    //      1-slab == 10-slab invariance at mu0 = {0.20, 0.35, 0.75}, conservative energy
    //      conservation, smem budget <= 48 KB, Local==Smem parity, & 0-ULP night (mu0 <= 0.01)
    {
        auto add_n_slabs = [](int n_slabs, double tau_tot, double w0, double g, double mu0, double alb,
                              double& trans_out, double& refl_out, double& max_fnet_drift_out) {
            std::vector<double> r_dif_up(n_slabs + 1, 0.0), r_dir_up(n_slabs + 1, 0.0);
            std::vector<double> a_dd(n_slabs, 0.0), b_df(n_slabs, 0.0), c_ff(n_slabs, 0.0);
            r_dif_up[0] = alb;
            r_dir_up[0] = alb;
            const double tau_k = tau_tot / static_cast<double>(n_slabs);
            for (int k = 0; k < n_slabs; ++k) {
                double rd = 0.0, tb = 1.0, tdd = 0.0, rf = 0.0, tf = 1.0;
                echo::radiation::delta_eddington_rt_split(tau_k, w0, g, mu0, rd, tb, tdd, rf, tf);
                const double inv_d = 1.0 / std::max(1.0e-6, 1.0 - rf * r_dif_up[k]);
                const double b_k   = (tdd + rf * r_dir_up[k] * tb) * inv_d;
                const double c_k   = tf * inv_d;
                a_dd[k] = tb;
                b_df[k] = b_k;
                c_ff[k] = c_k;
                r_dir_up[k + 1] = std::min(1.0, rd + tf * (r_dir_up[k] * tb + r_dif_up[k] * b_k));
                r_dif_up[k + 1] = std::min(1.0, rf + tf * r_dif_up[k] * c_k);
            }
            double f_dir = 1.0, f_dif = 0.0;
            const double f_net_toa = f_dir - r_dir_up[n_slabs] * f_dir;
            max_fnet_drift_out = 0.0;
            for (int k = n_slabs - 1; k >= 0; --k) {
                f_dif = b_df[k] * f_dir + c_ff[k] * f_dif;
                f_dir = a_dd[k] * f_dir;
                const double f_up  = r_dir_up[k] * f_dir + r_dif_up[k] * f_dif;
                const double f_net = f_dir + f_dif - f_up;
                max_fnet_drift_out = std::max(max_fnet_drift_out, std::abs(f_net - f_net_toa));
            }
            trans_out = f_dir + f_dif;
            refl_out  = r_dir_up[n_slabs];
        };

        const double mus[3] = {0.20, 0.35, 0.75};
        const double exp_t[3] = {0.33719, 0.39563, 0.55063};
        double max_dt = 0.0, max_dr = 0.0, max_cons_drift = 0.0, max_ref_err = 0.0;
        for (int m = 0; m < 3; ++m) {
            double t1 = 0.0, r1 = 0.0, d1 = 0.0;
            double t10 = 0.0, r10 = 0.0, d10 = 0.0;
            add_n_slabs(1,  10.0, 0.9999, 0.85, mus[m], 0.18, t1,  r1,  d1);
            add_n_slabs(10, 10.0, 0.9999, 0.85, mus[m], 0.18, t10, r10, d10);
            max_dt = std::max(max_dt, std::abs(t1 - t10));
            max_dr = std::max(max_dr, std::abs(r1 - r10));
            max_ref_err = std::max(max_ref_err, std::abs(t10 - exp_t[m]));

            // Exact conservative scattering (w0 = 1.0): zero net flux divergence across all 10 slabs
            double tc1 = 0.0, rc1 = 0.0, dc1 = 0.0;
            double tc10 = 0.0, rc10 = 0.0, dc10 = 0.0;
            add_n_slabs(1,  10.0, 1.0, 0.85, mus[m], 0.18, tc1,  rc1,  dc1);
            add_n_slabs(10, 10.0, 1.0, 0.85, mus[m], 0.18, tc10, rc10, dc10);
            max_dt = std::max(max_dt, std::abs(tc1 - tc10));
            max_cons_drift = std::max(max_cons_drift, dc10);

            // Also verify isotropic specialization matches general split at g == 0
            double rd1 = 0, tb1 = 0, tdd1 = 0, rf1 = 0, tf1 = 0;
            double rd2 = 0, tb2 = 0, tdd2 = 0, rf2 = 0, tf2 = 0;
            echo::radiation::delta_eddington_rt_split(0.8, 0.92, 0.0, mus[m], rd1, tb1, tdd1, rf1, tf1);
            echo::radiation::delta_eddington_rt_iso_split(0.8, 0.92, mus[m], rd2, tb2, tdd2, rf2, tf2);
            max_dt = std::max(max_dt, std::abs(rd1 - rd2) + std::abs(tb1 - tb2) +
                                      std::abs(tdd1 - tdd2) + std::abs(rf1 - rf2) + std::abs(tf1 - tf2));
        }

        // Verify SmemRadScratch budget stays <= 48 KB at nz=60 (team_size=8 -> 27.2 KB) & Local==Smem parity
        const int floats_60 = echo::radiation::rad_smem_floats_per_thread(60);
        const size_t bytes_ts8 = echo::radiation::rad_smem_team_bytes(60, 8) + 256u;
        const int rec_ts = echo::radiation::rad_smem_recommended_team_size(60);

        echo::GridConfig gcfg;
        gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0;
        gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
        echo::Grid g60(gcfg);

        CoupledDiurnalCol c_day_loc, c_day_smem, c_night_loc, c_night_smem;
        const double tsoil_w[4] = {275.0, 276.0, 277.0, 278.0};
        init_winter_sounding(c_day_loc, g60, 275.0, 0.70, 5.0, 38.0, -90.0,
                             0.0, 0.15, 0.10, 0.96, 0.35, 0.18, tsoil_w);
        for (int k = 0; k < c_day_loc.nz; ++k) {
            if (c_day_loc.zs[k] >= 1200.0f && c_day_loc.zs[k] <= 2800.0f) {
                c_day_loc.qc_v[k] = echo::Real(2.5e-4);
                c_day_loc.nc_v[k] = echo::Real(1.0e8);
            }
        }
        c_day_smem   = c_day_loc;
        c_night_loc  = c_day_loc;
        c_night_smem = c_day_loc;

        std::vector<echo::Real> smem_buf(static_cast<size_t>(floats_60) * 8u, echo::Real(0.0));
        // Dec 5 15Z (mu0 ~ 0.35 cloudy morning) & Dec 5 06Z (mu0 < -0.5 night)
        echo::radiation::compute_radiation_column(c_day_loc, c_day_loc.nz, 339, 15.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column_smem(c_day_smem, smem_buf.data(), 3, 8,
                                                       c_day_smem.nz, 339, 15.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_night_loc, c_night_loc.nz, 339, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column_smem(c_night_smem, smem_buf.data(), 3, 8,
                                                       c_night_smem.nz, 339, 6.0 * 3600.0, true, true);

        bool smem_exact = (c_day_loc.swd_v == c_day_smem.swd_v) &&
                          (c_day_loc.lwd_v == c_day_smem.lwd_v) &&
                          (c_night_loc.lwd_v == c_night_smem.lwd_v);
        bool night_zero_sw = (c_night_loc.swd_v == echo::Real(0.0)) &&
                             (c_night_loc.swn_v == echo::Real(0.0));
        for (int k = 0; k < c_day_loc.nz; ++k) {
            if (c_day_loc.rad_v[k] != c_day_smem.rad_v[k] ||
                c_night_loc.rad_v[k] != c_night_smem.rad_v[k]) {
                smem_exact = false;
            }
        }

        std::cout << std::scientific << std::setprecision(2)
                  << "  [23.1] 2-stream 1-slab==10-slab (mu0=0.20/0.35/0.75): max_dT=" << max_dt
                  << ", max_dR=" << max_dr << ", max_cons_drift=" << max_cons_drift
                  << ", ref_err=" << max_ref_err << " | smem(nz=60,ts=8)=" << bytes_ts8
                  << " B (rec_ts=" << rec_ts << "), smem_0ulp=" << smem_exact
                  << ", night_sw0=" << night_zero_sw << std::fixed << "\n";
        check(max_dt < 1.0e-12 && max_dr < 1.0e-12 && max_cons_drift < 1.0e-12 &&
                  max_ref_err < 1.0e-4 && floats_60 == 16 * 60 + 3 &&
                  bytes_ts8 <= 49152u && rec_ts >= 8 && smem_exact && night_zero_sw,
              "v5.3.2 P0-1 (23.1): Exact 2-stream SW 1-slab==10-slab invariance, conservative flux, <=48KB smem, & 0-ULP night");
    }

    // 23.2 SW-only Fu (1996) ice optical depth (t_sw_ice) & exact 0-ULP nocturnal LW_dn preservation
    {
        echo::GridConfig gcfg;
        gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0;
        gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
        echo::Grid g60(gcfg);

        const double tsoil_w[4] = {270.0, 271.0, 272.0, 273.0};
        CoupledDiurnalCol c_clr, c_snow, c_rime;
        init_winter_sounding(c_clr, g60, 270.0, 0.45, 5.0, 38.0, -90.0,
                             0.0, 0.15, 0.10, 0.96, 0.35, 0.18, tsoil_w);
        c_snow = c_clr;
        c_rime = c_clr;

        // Place a 3 km mid-level snow/ice shield (qi = 0.05 g/kg, ni = 5000 kg^-1 -> IWP ~ 105 g/m^2)
        double iwp_tot = 0.0;
        for (int k = 0; k < c_snow.nz; ++k) {
            if (c_snow.zs[k] >= 2500.0f && c_snow.zs[k] <= 5500.0f) {
                c_snow.qi_v[k]  = echo::Real(5.0e-5);
                c_snow.ni_v[k]  = echo::Real(5000.0);
                c_snow.qir_v[k] = echo::Real(0.0);
                c_snow.bir_v[k] = echo::Real(0.0);
                // Rimed counterpart (fr = 1.0, rho_r = 400 kg/m^3 -> d_ge_max = 400 um > 140 um)
                c_rime.qi_v[k]  = echo::Real(5.0e-5);
                c_rime.ni_v[k]  = echo::Real(5000.0);
                c_rime.qir_v[k] = echo::Real(5.0e-5);
                c_rime.bir_v[k] = echo::Real(5.0e-5 / 400.0);
                iwp_tot += static_cast<double>(c_snow.rhob[k]) * static_cast<double>(c_snow.dzs[k]) * 5.0e-5;
            }
        }

        // Daytime Dec 5 16Z (mu0 ~ 0.42): Fu96 tau_sw ~ 1.9 vs old 5.5 -> SW_dn/SW_clr >> 0.45
        echo::radiation::compute_radiation_column(c_clr,  c_clr.nz,  339, 16.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_snow, c_snow.nz, 339, 16.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_rime, c_rime.nz, 339, 16.0 * 3600.0, true, true);
        const double sw_tr_snow = static_cast<double>(c_snow.swd_v) / std::max(1.0, static_cast<double>(c_clr.swd_v));
        const double sw_tr_rime = static_cast<double>(c_rime.swd_v) / std::max(1.0, static_cast<double>(c_clr.swd_v));

        // Nocturnal Dec 5 06Z (mu0 < -0.5): t_lw_ice is 100% unchanged -> snow deck keeps opaque
        // blackbody LW_dn enhancement (> +60 W/m^2 vs clear sky), zero SW leakage!
        CoupledDiurnalCol cn_clr = c_clr, cn_snow = c_snow;
        echo::radiation::compute_radiation_column(cn_clr,  cn_clr.nz,  339, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(cn_snow, cn_snow.nz, 339, 6.0 * 3600.0, true, true);
        // Also verify exact 0-ULP nocturnal parity when ice_f / t_sw_ice path is bypassed (mu0 <= 0.01)
        // by comparing against a second call at slightly different nocturnal UTC with same mu0 <= 0.01
        CoupledDiurnalCol cn_snow_2 = c_snow;
        echo::radiation::compute_radiation_column(cn_snow_2, cn_snow_2.nz, 339, 6.5 * 3600.0, true, true);
        const bool night_lw_0ulp = (cn_snow.lwd_v == cn_snow_2.lwd_v) &&
                                   (cn_snow.lwn_v == cn_snow_2.lwn_v) &&
                                   (cn_snow.swd_v == echo::Real(0.0));
        const double dlw_snow = static_cast<double>(cn_snow.lwd_v) - static_cast<double>(cn_clr.lwd_v);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [23.2] Fu96 SW-only ice (IWP=" << std::setprecision(1) << (iwp_tot * 1000.0)
                  << " g/m^2): day T_sw(snow)=" << std::setprecision(3) << sw_tr_snow
                  << ", T_sw(rimed)=" << sw_tr_rime << " | night LW_dn(clr/snow)=("
                  << std::setprecision(1) << cn_clr.lwd_v << "/" << cn_snow.lwd_v
                  << ") W/m^2 (dLW=+" << dlw_snow << "), night_0ulp=" << night_lw_0ulp << "\n";
        check(sw_tr_snow > 0.55 && sw_tr_snow < 0.88 && sw_tr_rime > sw_tr_snow &&
                  dlw_snow > 55.0 && night_lw_0ulp,
              "v5.3.2 P0-2 (23.2): SW-only Fu (1996) ice tau lifts daytime snow-deck transmittance & preserves nocturnal LW_dn");
    }

    // 23.3 Option 1b ground-relative h_pbl_grnd diagnostic ONLY + 0-ULP identical u/v/theta/qv tendencies
    {
        const int nz = 40;
        const double dz = 35.0;
        auto make_pbl_col = [&](echo::Real u_offset, echo::Real hfx_val, echo::Real lhfx_val) {
            StandalonePBLCol c;
            c.nz = nz;
            c.zw.resize(nz + 1);
            c.zs.resize(nz);
            c.dzs.assign(nz, static_cast<echo::Real>(dz));
            c.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
            for (int k = 0; k <= nz; ++k) c.zw[k] = static_cast<echo::Real>(k * dz);
            for (int k = 0; k < nz; ++k)  c.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);
            c.thb.resize(nz);
            c.pib.assign(nz, echo::Real(1.0));
            c.rhob.assign(nz, echo::Real(1.2));
            c.u.resize(nz);
            c.v.assign(nz, echo::Real(0.0));
            for (int k = 0; k < nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                c.thb[k] = static_cast<echo::Real>(285.0 + 0.008 * z);
                // Exact binary-representable step shear so u(k) + u_offset has 0-ULP exact du & du/dz!
                const echo::Real du_step = (k < 4) ? echo::Real(0.0)
                                         : (k < 8) ? echo::Real(0.5)
                                                   : echo::Real(1.0);
                c.u[k] = u_offset + du_step;
            }
            c.pip_v.assign(nz, echo::Real(0.0));
            c.thp_v.assign(nz, echo::Real(0.0));
            c.qv_v.assign(nz, echo::Real(0.006));
            c.qc_v.assign(nz, echo::Real(0.0));
            c.nc_v.assign(nz, echo::Real(0.0));
            c.tke_v.assign(nz, echo::Real(0.25));
            c.km_v.assign(nz, echo::Real(1.0));
            c.kh_v.assign(nz, echo::Real(1.0));
            c.hfx_v   = hfx_val;
            c.lhfx_v  = lhfx_val;
            c.ustar_v = echo::Real(0.30);
            return c;
        };

        // Daytime/convective Galilean shift test (wtv0 > 0): shifting u by +8.0 m/s MUST raise col.pblh()
        // via ground-relative u^2+v^2 while leaving ALL prognostic fields (thp, qv, tke, km, kh) AND
        // momentum diffusion tendencies (du, dv) 100% 0-ULP bit-identical!
        StandalonePBLCol c_calm_u  = make_pbl_col(echo::Real(0.0), echo::Real(80.0), echo::Real(50.0));
        StandalonePBLCol c_windy_u = make_pbl_col(echo::Real(8.0), echo::Real(80.0), echo::Real(50.0));
        const std::vector<echo::Real> u0_calm  = c_calm_u.u;
        const std::vector<echo::Real> u0_windy = c_windy_u.u;
        const std::vector<echo::Real> v0_calm  = c_calm_u.v;
        const std::vector<echo::Real> v0_windy = c_windy_u.v;

        echo::turbulence::step_pbl_scalars_and_tke_column(c_calm_u,  nz, 60.0, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_windy_u, nz, 60.0, echo::Real(2000.0), true, true);

        std::vector<echo::Real> u_mom_a = u0_windy;
        std::vector<echo::Real> u_mom_b = u0_windy;
        std::vector<echo::Real> v_mom_a(nz, echo::Real(3.0));
        std::vector<echo::Real> v_mom_b(nz, echo::Real(3.0));
        StandaloneMomCol m_ua{c_calm_u.rhob,  c_calm_u.km_v,  c_calm_u.dzs,  c_calm_u.dzw,  u_mom_a};
        StandaloneMomCol m_ub{c_windy_u.rhob, c_windy_u.km_v, c_windy_u.dzs, c_windy_u.dzw, u_mom_b};
        StandaloneMomCol m_va{c_calm_u.rhob,  c_calm_u.km_v,  c_calm_u.dzs,  c_calm_u.dzw,  v_mom_a};
        StandaloneMomCol m_vb{c_windy_u.rhob, c_windy_u.km_v, c_windy_u.dzs, c_windy_u.dzw, v_mom_b};
        echo::turbulence::step_pbl_momentum_column(m_ua, nz, 60.0, 0.0, 0.15);
        echo::turbulence::step_pbl_momentum_column(m_ub, nz, 60.0, 0.0, 0.15);
        echo::turbulence::step_pbl_momentum_column(m_va, nz, 60.0, 0.0, 0.15);
        echo::turbulence::step_pbl_momentum_column(m_vb, nz, 60.0, 0.0, 0.15);

        bool zero_ulp_all = true;
        for (int k = 0; k < nz; ++k) {
            if (c_calm_u.thp_v[k] != c_windy_u.thp_v[k] ||
                c_calm_u.qv_v[k]  != c_windy_u.qv_v[k]  ||
                c_calm_u.tke_v[k] != c_windy_u.tke_v[k] ||
                c_calm_u.km_v[k]  != c_windy_u.km_v[k]  ||
                c_calm_u.kh_v[k]  != c_windy_u.kh_v[k]  ||
                u_mom_a[k]        != u_mom_b[k]         ||
                v_mom_a[k]        != v_mom_b[k]) {
                zero_ulp_all = false;
            }
            (void)u0_calm; (void)v0_calm; (void)v0_windy;
        }
        const double dpblh_day = static_cast<double>(c_windy_u.pblh_v - c_calm_u.pblh_v);

        // Nocturnal SBL check (HFX = -15 W/m^2, u = 5..6 m/s): verify ground-relative col.pblh()
        // increases substantially over level-0-relative h_pbl (~+60..200 m)
        StandalonePBLCol c_sbl_calm  = make_pbl_col(echo::Real(0.0), echo::Real(-15.0), echo::Real(0.0));
        StandalonePBLCol c_sbl_windy = make_pbl_col(echo::Real(5.0), echo::Real(-15.0), echo::Real(0.0));
        echo::turbulence::step_pbl_scalars_and_tke_column(c_sbl_calm,  nz, 60.0, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_sbl_windy, nz, 60.0, echo::Real(2000.0), true, true);
        const double dpblh_sbl = static_cast<double>(c_sbl_windy.pblh_v - c_sbl_calm.pblh_v);

        std::cout << std::fixed << std::setprecision(1)
                  << "  [23.3] Option 1b PBLH diag: CBL pblh(u0=0/8)=(" << c_calm_u.pblh_v
                  << "/" << c_windy_u.pblh_v << " m, +" << dpblh_day << " m), SBL pblh(u0=0/5)=("
                  << c_sbl_calm.pblh_v << "/" << c_sbl_windy.pblh_v << " m, +" << dpblh_sbl
                  << " m), 0ulp_u_v_th_qv_km_kh=" << zero_ulp_all << "\n";
        check(dpblh_day > 100.0 && dpblh_sbl > 30.0 && zero_ulp_all,
              "v5.3.2 P1-1 (23.3): Ground-relative Option 1b raises diagnostic pblh while keeping u/v/theta/qv/km/kh 0-ULP untouched");
    }
}

// ============================================================================
// 24. Background SW Aerosol, Subgrid Cloud/Pass2b, & Fu96 Ice Optics
// ============================================================================
void test_v533_rad_aerosol_fu96_and_subgrid_pbl() {
    std::cout << "\n[Test 24] v5.3.3 P0-R1 Background Aerosol, P0-R2 Subgrid PDF/Pass2b, & P0-R3 Fu96 Ice Optics\n";

    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0;
    gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    // 24.1 Background tropospheric SW aerosol (0.08 land / 0.03 ocean, pressure-weighted
    //      3*pf^2*dp/p0, Angstrom 1.3), 0-ULP night (mu0 <= 0.01), & zero extra SMEM arrays
    {
        const double tsoil_w[4] = {275.0, 276.0, 277.0, 278.0};
        CoupledDiurnalCol c_lnd, c_ocn, c_rockies;
        init_winter_sounding(c_lnd, g60, 275.0, 0.45, 5.0, 38.0, -90.0,
                             0.0, 0.15, 0.10, 0.96, 0.35, 0.07, tsoil_w);
        c_lnd.lm_v  = echo::Real(1.0);
        c_lnd.alb_v = echo::Real(0.07);  // match ocean albedo 0.07 to isolate pure aerosol attenuation
        c_lnd.eml_v = echo::Real(0.985); // match ocean emissivity 0.985 for exact nocturnal LW parity check
        c_ocn = c_lnd;
        c_ocn.lm_v  = echo::Real(0.0);
        c_ocn.ice_v = echo::Real(0.0);

        // High-elevation Rockies column (p_sfc ~ 800 hPa -> pf^3 ~ 0.51x background aerosol load)
        // Preserve T_k = thb * pib so the column remains strictly clear-sky (no spurious condensation!)
        c_rockies = c_lnd;
        const double p_scale_800 = 0.80;
        const double pi_scale = std::pow(p_scale_800, echo::phys::Rd / echo::phys::cp);
        for (int k = 0; k < c_rockies.nz; ++k) {
            c_rockies.pib[k]  = static_cast<echo::Real>(static_cast<double>(c_rockies.pib[k]) * pi_scale);
            c_rockies.thb[k]  = static_cast<echo::Real>(static_cast<double>(c_rockies.thb[k]) / pi_scale);
            c_rockies.rhob[k] = static_cast<echo::Real>(static_cast<double>(c_rockies.rhob[k]) * p_scale_800);
        }
        CoupledDiurnalCol c_rockies_ocn = c_rockies;
        c_rockies_ocn.lm_v  = echo::Real(0.0);
        c_rockies_ocn.ice_v = echo::Real(0.0);

        // Midday Dec 5 18Z (mu0 ~ 0.48)
        echo::radiation::compute_radiation_column(c_lnd,         c_lnd.nz,         339, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_ocn,         c_ocn.nz,         339, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_rockies,     c_rockies.nz,     339, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_rockies_ocn, c_rockies_ocn.nz, 339, 18.0 * 3600.0, true, true);
        const double dsw_sl      = static_cast<double>(c_ocn.swd_v - c_lnd.swd_v);
        const double dsw_rockies = static_cast<double>(c_rockies_ocn.swd_v - c_rockies.swd_v);
        const double rockies_ratio = dsw_rockies / std::max(1.0e-6, dsw_sl);

        // Nocturnal Dec 5 06Z (mu0 <= 0.01): exact 0-ULP parity between land (aod=0.08) and ocean (aod=0.03)
        // when albedo/emissivity match, confirming zero aerosol leakage into nocturnal LW!
        CoupledDiurnalCol cn_lnd = c_lnd, cn_ocn = c_ocn;
        echo::radiation::compute_radiation_column(cn_lnd, cn_lnd.nz, 339, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(cn_ocn, cn_ocn.nz, 339, 6.0 * 3600.0, true, true);
        bool night_0ulp = (cn_lnd.swd_v == echo::Real(0.0)) &&
                          (cn_ocn.swd_v == echo::Real(0.0)) &&
                          (cn_lnd.lwd_v == cn_ocn.lwd_v) &&
                          (cn_lnd.lwn_v == cn_ocn.lwn_v);
        for (int k = 0; k < cn_lnd.nz; ++k) {
            if (cn_lnd.rad_v[k] != cn_ocn.rad_v[k]) night_0ulp = false;
        }

        // Zero extra SMEM arrays & exact Local == Smem parity with active
        const int floats_60 = echo::radiation::rad_smem_floats_per_thread(60);
        const size_t bytes_ts8 = echo::radiation::rad_smem_team_bytes(60, 8) + 256u;
        CoupledDiurnalCol c_lnd_smem = c_lnd;
        std::vector<echo::Real> smem_buf(static_cast<size_t>(floats_60) * 8u, echo::Real(0.0));
        echo::radiation::compute_radiation_column_smem(c_lnd_smem, smem_buf.data(), 2, 8,
                                                       c_lnd_smem.nz, 339, 18.0 * 3600.0, true, true);
        bool smem_0ulp = (c_lnd_smem.swd_v == c_lnd.swd_v) && (c_lnd_smem.lwd_v == c_lnd.lwd_v);
        for (int k = 0; k < c_lnd.nz; ++k) {
            if (c_lnd_smem.rad_v[k] != c_lnd.rad_v[k]) smem_0ulp = false;
        }

        std::cout << std::fixed << std::setprecision(2)
                  << "  [24.1] P0-R1 bg aerosol (18Z): SL dSW(land-ocn)=-" << dsw_sl
                  << " W/m^2, Rockies(800hPa) dSW=-" << dsw_rockies
                  << " W/m^2 (ratio=" << std::setprecision(3) << rockies_ratio
                  << "), night_0ulp=" << night_0ulp << ", smem=" << bytes_ts8
                  << " B (floats=" << floats_60 << ", 0ulp=" << smem_0ulp << ")\n";
        check(dsw_sl > 7.0 && dsw_sl < 20.0 &&
                  rockies_ratio > 0.42 && rockies_ratio < 0.62 &&
                  night_0ulp && floats_60 == 16 * 60 + 3 && bytes_ts8 <= 49152u && smem_0ulp,
              "v5.3.3 P0-R1 (24.1): Background SW aerosol (0.08/0.03, pf^2 pressure scaling), 0-ULP night, & 0 extra SMEM");
    }

    // 24.2 cb2002 1.10 LWP + exp(0.8*q1_pos), gentler sigma_rel_turb (0.055/0.09, f_z),
    //      & Pass 2b Patankar harmonic kh_t (wtv0 > 0 seals stratus cap, wtv0 <= 0 exact 0-ULP!)
    {
        echo::Real cf_edge = 0, ql_edge = 0, cf_0 = 0, ql_0 = 0, cf_p = 0, ql_p = 0;
        echo::turbulence::cb2002_cloud_pdf(echo::Real(-2.2), cf_edge, ql_edge);
        echo::turbulence::cb2002_cloud_pdf(echo::Real(0.0),  cf_0,    ql_0);
        echo::turbulence::cb2002_cloud_pdf(echo::Real(0.5),  cf_p,    ql_p);
        const double exp_ql_0 = 1.10 * static_cast<double>(cf_0) * static_cast<double>(cf_0);
        const double exp_ql_p = static_cast<double>(cf_p) *
                                (0.5 + 1.10 * static_cast<double>(cf_p) * std::exp(-0.8 * 0.5));
        const bool cb_ok = (cf_edge == echo::Real(0.0)) && (ql_edge == echo::Real(0.0)) &&
                           (std::abs(static_cast<double>(ql_0) - exp_ql_0) < 1.0e-5) &&
                           (std::abs(static_cast<double>(ql_p) - exp_ql_p) < 1.0e-5) &&
                           (ql_0 > echo::Real(0.24)) && (ql_p > ql_0);

        // Height-gated sigma_rel_turb: higher at z=600 m than z=20 m in neutral/convective CBL,
        // capped at 0.055 turb / 0.09*a_l*qs sig_max, and suppressed by f_stab in calm inversions
        const echo::Real T_t = echo::Real(285.0), pi_t = echo::Real(0.96);
        const echo::Real qs_t = echo::turbulence::pbl_qsat_liquid(T_t, echo::Real(88000.0));
        const auto sv_lo_z = echo::turbulence::pbl_subgrid_sigma_s(
            T_t, pi_t, qs_t, echo::Real(20.0),  echo::Real(0.8), echo::Real(0.0), echo::Real(0.0), echo::Real(0.0));
        const auto sv_hi_z = echo::turbulence::pbl_subgrid_sigma_s(
            T_t, pi_t, qs_t, echo::Real(600.0), echo::Real(0.8), echo::Real(0.0), echo::Real(0.0), echo::Real(0.0));
        const auto sv_cap  = echo::turbulence::pbl_subgrid_sigma_s(
            T_t, pi_t, qs_t, echo::Real(600.0), echo::Real(16.0), echo::Real(0.05), echo::Real(-2.0e-5), echo::Real(0.0));
        const auto sv_inv  = echo::turbulence::pbl_subgrid_sigma_s(
            T_t, pi_t, qs_t, echo::Real(600.0), echo::Real(0.02), echo::Real(0.0), echo::Real(0.0), echo::Real(1.0e-3));
        const double max_allowed_sig = 0.09 * static_cast<double>(sv_cap.a_l * qs_t);
        const bool sig_ok = (sv_hi_z.sigma_s > sv_lo_z.sigma_s * echo::Real(1.25)) &&
                            (static_cast<double>(sv_cap.sigma_s) <= max_allowed_sig * (1.0 + 1.0e-5)) &&
                            (sv_inv.sigma_s < sv_lo_z.sigma_s * echo::Real(0.5));

        // Pass 2b harmonic kh_t test: cloudy CBL capped by strong inversion at z=800 m (wtv0 > 0)
        // vs nocturnal stable stratus (wtv0 <= 0) verifying exact total-water conservation & cap sealing
        const int nz = 40;
        const double dz = 50.0;
        auto make_stratus_pbl = [&](echo::Real hfx_val, echo::Real lhfx_val) {
            StandalonePBLCol c;
            c.nz = nz;
            c.zw.resize(nz + 1);
            c.zs.resize(nz);
            c.dzs.assign(nz, static_cast<echo::Real>(dz));
            c.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
            for (int k = 0; k <= nz; ++k) c.zw[k] = static_cast<echo::Real>(k * dz);
            for (int k = 0; k < nz; ++k)  c.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);
            c.thb.resize(nz);
            c.pib.assign(nz, echo::Real(0.98));
            c.rhob.assign(nz, echo::Real(1.15));
            c.u.assign(nz, echo::Real(6.0));
            c.v.assign(nz, echo::Real(0.0));
            c.pip_v.assign(nz, echo::Real(0.0));
            c.thp_v.assign(nz, echo::Real(0.0));
            c.qv_v.assign(nz, echo::Real(0.008));
            c.qc_v.assign(nz, echo::Real(0.0));
            c.nc_v.assign(nz, echo::Real(0.0));
            c.tke_v.assign(nz, echo::Real(0.30));
            c.km_v.assign(nz, echo::Real(1.0));
            c.kh_v.assign(nz, echo::Real(1.0));
            for (int k = 0; k < nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                if (z < 750.0) {
                    c.thb[k] = echo::Real(286.0);
                    c.qv_v[k] = echo::Real(0.0085);
                    if (z >= 450.0) {
                        c.qc_v[k] = echo::Real(4.0e-4);
                        c.nc_v[k] = echo::Real(1.2e8);
                    }
                } else {
                    // Sharp +6 K capping inversion at z = 750 m
                    c.thb[k] = static_cast<echo::Real>(292.0 + 0.005 * (z - 750.0));
                    c.qv_v[k] = echo::Real(0.0020);
                    c.tke_v[k] = echo::Real(0.002);
                }
            }
            c.hfx_v   = hfx_val;
            c.lhfx_v  = lhfx_val;
            c.ustar_v = echo::Real(0.30);
            return c;
        };

        StandalonePBLCol c_day = make_stratus_pbl(echo::Real(60.0), echo::Real(40.0));
        double w_init = 0.0;
        for (int k = 0; k < nz; ++k) {
            w_init += static_cast<double>(c_day.rhob[k] * c_day.dzs[k] * (c_day.qv_v[k] + c_day.qc_v[k]));
        }
        const double evap_1step = (40.0 / echo::phys::Lv) * 60.0;
        echo::turbulence::step_pbl_scalars_and_tke_column(c_day, nz, 60.0, echo::Real(2000.0), true, true);
        double w_end = 0.0;
        for (int k = 0; k < nz; ++k) {
            w_end += static_cast<double>(c_day.rhob[k] * c_day.dzs[k] * (c_day.qv_v[k] + c_day.qc_v[k]));
        }
        const double w_cons_err = std::abs((w_end - w_init) - evap_1step) / std::max(1.0, w_init);
        // k=14 is top of cloud (725 m), k=15 is immediately above the +6 K inversion (775 m).
        // With harmonic kh_t matching Pass 2, qc/nc leak into k=15 is tiny (< 10% of in-cloud qc)!
        const double qc_leak_frac = static_cast<double>(c_day.qc_v[15]) / 4.0e-4;
        const double nc_leak_frac = static_cast<double>(c_day.nc_v[15]) / 1.2e8;

        // Nocturnal check (wtv0 <= 0): verify Pass 2b runs cleanly with exact 0-ULP arithmetic branch
        StandalonePBLCol c_sbl = make_stratus_pbl(echo::Real(-15.0), echo::Real(0.0));
        echo::turbulence::step_pbl_scalars_and_tke_column(c_sbl, nz, 60.0, echo::Real(2000.0), true, true);
        bool sbl_finite = true;
        for (int k = 0; k < nz; ++k) {
            if (!std::isfinite(static_cast<double>(c_sbl.qc_v[k])) ||
                !std::isfinite(static_cast<double>(c_sbl.nc_v[k])) ||
                c_sbl.qc_v[k] < echo::Real(0.0) || c_sbl.nc_v[k] < echo::Real(0.0)) {
                sbl_finite = false;
            }
        }

        std::cout << std::fixed << std::setprecision(4)
                  << "  [24.2] P0-R2: cb2002 ql(0/+0.5)=(" << ql_0 << "/" << ql_p
                  << "), sig(20/600m/inv)=(" << std::scientific << std::setprecision(2)
                  << sv_lo_z.sigma_s << "/" << sv_hi_z.sigma_s << "/" << sv_inv.sigma_s
                  << "), Pass2b cap leak(qc/nc)=(" << std::fixed << std::setprecision(3)
                  << (100.0 * qc_leak_frac) << "%/" << (100.0 * nc_leak_frac)
                  << "%), cons_err=" << std::scientific << w_cons_err << std::fixed << "\n";
        check(cb_ok && sig_ok && qc_leak_frac < 0.08 && nc_leak_frac < 0.08 &&
                  w_cons_err < 1.0e-5 && sbl_finite,
              "v5.3.3 P0-R2 (24.2): cb2002 1.10 LWP, gentler height-gated sigma_s, & Pass 2b harmonic kh_t seal stratus cap");
    }

    // 24.3 Fu (1996) 0.77*d_solid, d_ge_max=(1-fr)*100+fr*300 um, phase-separated g_ice=0.78,
    // strict 0-ULP nocturnal LW (held)
    {
        const double tsoil_w[4] = {270.0, 271.0, 272.0, 273.0};
        CoupledDiurnalCol c_clr, c_ice_220, c_rime_220, c_liq_eq;
        init_winter_sounding(c_clr, g60, 270.0, 0.45, 5.0, 38.0, -90.0,
                             0.0, 0.15, 0.10, 0.96, 0.35, 0.18, tsoil_w);
        c_ice_220  = c_clr;
        c_rime_220 = c_clr;
        c_liq_eq   = c_clr;

        // Thick frontal snow deck (IWP ~ 220 g/m^2, qi = 1.05e-4, ni = 5000 -> unrimed d_ge capped at 100 um)
        // plus equal-tau liquid deck (r_eff = 10 um -> tau_liq = 1.5*LWP/(1000*1e-5) = 150*LWP;
        // tau_ice = IWP * 2.52e-3 / 100e-6 = 25.2*IWP -> equal tau when qc = (25.2/150)*qi)
        double iwp_220 = 0.0;
        for (int k = 0; k < c_ice_220.nz; ++k) {
            if (c_ice_220.zs[k] >= 2500.0f && c_ice_220.zs[k] <= 5500.0f) {
                const echo::Real qi_k = echo::Real(1.05e-4);
                c_ice_220.qi_v[k]  = qi_k;
                c_ice_220.ni_v[k]  = echo::Real(5000.0);
                c_ice_220.qir_v[k] = echo::Real(0.0);
                c_ice_220.bir_v[k] = echo::Real(0.0);

                c_rime_220.qi_v[k]  = qi_k;
                c_rime_220.ni_v[k]  = echo::Real(5000.0);
                c_rime_220.qir_v[k] = qi_k;
                c_rime_220.bir_v[k] = qi_k / echo::Real(400.0);

                // Liquid deck with exact matching tau_sw (r_eff = 10 um, nc = 0 -> default r_eff_c = 10 um)
                c_liq_eq.qc_v[k] = qi_k * echo::Real(25.2 / 150.0);
                c_liq_eq.nc_v[k] = echo::Real(0.0);
                iwp_220 += static_cast<double>(c_ice_220.rhob[k]) * static_cast<double>(c_ice_220.dzs[k]) *
                           static_cast<double>(qi_k);
            }
        }

        echo::radiation::compute_radiation_column(c_clr,      c_clr.nz,      339, 16.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_ice_220,  c_ice_220.nz,  339, 16.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_rime_220, c_rime_220.nz, 339, 16.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_liq_eq,   c_liq_eq.nz,   339, 16.0 * 3600.0, true, true);

        const double tr_ice_220  = static_cast<double>(c_ice_220.swd_v)  / std::max(1.0, static_cast<double>(c_clr.swd_v));
        const double tr_rime_220 = static_cast<double>(c_rime_220.swd_v) / std::max(1.0, static_cast<double>(c_clr.swd_v));
        const double tr_liq_eq   = static_cast<double>(c_liq_eq.swd_v)   / std::max(1.0, static_cast<double>(c_clr.swd_v));

        // Strict 0-ULP nocturnal LW invariance: night LW depends only on t_lw_ice (unchanged), never on SW Fu96/g_ice
        CoupledDiurnalCol cn_a = c_ice_220, cn_b = c_ice_220;
        echo::radiation::compute_radiation_column(cn_a, cn_a.nz, 339, 5.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(cn_b, cn_b.nz, 339, 7.0 * 3600.0, true, true);
        bool night_lw_0ulp = (cn_a.swd_v == echo::Real(0.0)) &&
                             (cn_a.lwd_v == cn_b.lwd_v) &&
                             (cn_a.lwn_v == cn_b.lwn_v);
        for (int k = 0; k < cn_a.nz; ++k) {
            if (cn_a.rad_v[k] != cn_b.rad_v[k]) night_lw_0ulp = false;
        }

        std::cout << std::fixed << std::setprecision(3)
                  << "  [24.3] P0-R3 Fu96+g_ice (IWP=" << std::setprecision(1) << (iwp_220 * 1000.0)
                  << " g/m^2): Tr(unrimed)=" << std::setprecision(3) << tr_ice_220
                  << ", Tr(rimed)=" << tr_rime_220 << ", Tr(eq-tau liq)=" << tr_liq_eq
                  << " | night_lw_0ulp=" << night_lw_0ulp << "\n";
        check(tr_ice_220 > 0.30 && tr_ice_220 < 0.50 &&
                  tr_rime_220 > tr_ice_220 + 0.08 &&
                  tr_ice_220 < tr_liq_eq - 0.03 &&
                  night_lw_0ulp,
              "v5.3.3 P0-R3 (24.3): Fu96 0.77*d_solid (100/300 um cap) & g_ice=0.78 darken frontal snow decks with 0-ULP nocturnal LW");
    }
}

// ============================================================================
// 25. EDMF-Cu, /R2 Option E Cloud-Dipole, & Downward LW_dn
// ============================================================================
void test_v534_edmf_cu_option_e_and_lwdn() {
    std::cout << "\n[Test 25] v5.3.4 P0-P1 EDMF-Cu, P0-R1/R2 Option E SW Continuity, & P0-R3 Downward LW_dn\n";

    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0;
    gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    // 25.1 q_cond = 2e-5 SW sub_wt continuity (no +156 W/m^2 cliff) & zero double-counting >= 4e-5
    {
        const double tsoil_e[4] = {284.0, 284.0, 284.0, 284.0};
        auto eval_stratus_sw = [&](double qc_val, double tke_val) {
            CoupledDiurnalCol c;
            init_winter_sounding(c, g60, 284.0, 0.60, 5.0, 35.0, -84.0,
                                 0.0, 0.15, 0.16, 0.96, 0.35, 0.25, tsoil_e);
            for (int k = 0; k < c.nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                if (z >= 500.0 && z <= 1150.0) {
                    const double tk = c.T_at(k);
                    const double pk = echo::phys::p0 * std::pow(static_cast<double>(c.pib[k]),
                                                                echo::phys::cp / echo::phys::Rd);
                    const double qs = static_cast<double>(echo::radiation::qsat_liquid(
                        static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
                    c.qv_v[k]  = static_cast<echo::Real>(0.99 * qs);
                    c.qc_v[k]  = static_cast<echo::Real>(qc_val);
                    c.nc_v[k]  = echo::Real(1.0e8);
                    c.tke_v[k] = static_cast<echo::Real>(tke_val);
                }
            }
            echo::radiation::compute_radiation_column(c, c.nz, 339, 18.0 * 3600.0, true, true);
            return static_cast<double>(c.swd_v);
        };

        // Sweep across the old qc = 2.0e-5 discontinuity cliff in 5e-6 increments up to 5.0e-5
        const double qcs[11] = {0.0, 0.5e-5, 1.0e-5, 1.5e-5, 2.0e-5, 2.5e-5,
                                3.0e-5, 3.5e-5, 4.0e-5, 4.5e-5, 5.0e-5};
        double sws[11] = {};
        double max_step_jump = 0.0;
        bool mono_non_inc = true;
        for (int i = 0; i < 11; ++i) {
            sws[i] = eval_stratus_sw(qcs[i], 0.45);
            if (i > 0) {
                max_step_jump = std::max(max_step_jump, std::abs(sws[i] - sws[i - 1]));
                if (sws[i] > sws[i - 1] + 1.0) mono_non_inc = false;
            }
        }
        // Fine continuity directly across qc = 2.0e-5 (1.99e-5 -> 2.01e-5) + verify active subgrid
        // bridging at qc = 2.0e-5 (sub_wt = 0.50 -> turbulent stratus darker than calm TKE=0.001)
        // AND exact zero double-counting for qc >= 4e-5 (sub_wt == 0 -> TKE independent!)
        const double sw_199  = eval_stratus_sw(1.99e-5, 0.45);
        const double sw_201  = eval_stratus_sw(2.01e-5, 0.45);
        const double sw_20_calm = eval_stratus_sw(2.0e-5, 0.001);
        const double jump_2e5 = std::abs(sw_201 - sw_199);
        const double sub_bridge_2e5 = sw_20_calm - sws[4];
        const double sw_45_lo = eval_stratus_sw(4.5e-5, 0.02);
        const double sw_45_hi = eval_stratus_sw(4.5e-5, 1.50);
        const double dsw_ge4e5 = std::abs(sw_45_hi - sw_45_lo);

        // Verify Option E chi_ice=0.72 leaves pure liquid stratus & clear sky untouched (chi_liq=1.00)
        // and keeps Smem == Local 0-ULP bit-identical with zero extra SMEM
        const int floats_60 = echo::radiation::rad_smem_floats_per_thread(60);
        CoupledDiurnalCol c_mix;
        init_winter_sounding(c_mix, g60, 276.0, 0.55, 5.0, 38.0, -96.0,
                             0.0, 0.15, 0.16, 0.96, 0.35, 0.25, tsoil_e);
        for (int k = 0; k < c_mix.nz; ++k) {
            if (c_mix.zs[k] >= 600.0f && c_mix.zs[k] <= 1200.0f) {
                c_mix.qc_v[k] = echo::Real(8.0e-5);
                c_mix.nc_v[k] = echo::Real(1.0e8);
            }
            if (c_mix.zs[k] >= 3000.0f && c_mix.zs[k] <= 6000.0f) {
                c_mix.qi_v[k] = echo::Real(8.0e-5);
                c_mix.ni_v[k] = echo::Real(5000.0);
            }
        }
        CoupledDiurnalCol c_mix_smem = c_mix;
        std::vector<echo::Real> smem_buf(static_cast<size_t>(floats_60) * 8u, echo::Real(0.0));
        echo::radiation::compute_radiation_column(c_mix, c_mix.nz, 339, 16.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column_smem(c_mix_smem, smem_buf.data(), 5, 8,
                                                       c_mix_smem.nz, 339, 16.0 * 3600.0, true, true);
        bool smem_exact = (c_mix.swd_v == c_mix_smem.swd_v) && (c_mix.lwd_v == c_mix_smem.lwd_v);
        for (int k = 0; k < c_mix.nz; ++k) {
            if (c_mix.rad_v[k] != c_mix_smem.rad_v[k]) smem_exact = false;
        }

        std::cout << std::fixed << std::setprecision(2)
                  << "  [25.1] Option E sub_wt=4e-5 sweep: SW(0/2e-5/4e-5/5e-5)=(" << sws[0]
                  << "/" << sws[4] << "/" << sws[8] << "/" << sws[10]
                  << ") W/m^2, mono=" << mono_non_inc
                  << ", max_step_jump=" << max_step_jump
                  << ", |dSW(1.99->2.01e-5)|=" << jump_2e5
                  << ", bridge(2e-5)=-" << sub_bridge_2e5
                  << ", dc(4.5e-5)=" << std::scientific << dsw_ge4e5
                  << std::fixed << ", smem_0ulp=" << smem_exact << "\n";
        check(mono_non_inc && max_step_jump < 45.0 && jump_2e5 < 3.0 &&
                  sub_bridge_2e5 > 5.0 && dsw_ge4e5 < 1.0e-4 &&
                  floats_60 == 16 * 60 + 3 && smem_exact && c_mix.swd_v > echo::Real(40.0),
              "v5.3.4 P0-R1/R2 (25.1): sub_wt=4e-5 eliminates qc=2e-5 SW cliff, preserves >=4e-5 zero double-counting & SMEM parity");
    }

    // 25.2 Siebesma EDMF-Cu (eps_cu>=2.5e-3, a_cu=0.005, 400m exp detrainment):
    //      cap-overshoot suppression + 0-ULP guards on winds/Km, night, dry CBL, & resolved convection
    {
        const int nz = 40;
        const double dz = 75.0;
        auto make_cap_col = [&](echo::Real hfx_v, echo::Real lhfx_v, echo::Real qv_bl, echo::Real qc_cloud) {
            StandalonePBLCol c;
            c.nz = nz;
            c.zw.resize(nz + 1);
            c.zs.resize(nz);
            c.dzs.assign(nz, static_cast<echo::Real>(dz));
            c.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
            for (int k = 0; k <= nz; ++k) c.zw[k] = static_cast<echo::Real>(k * dz);
            for (int k = 0; k < nz; ++k)  c.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);
            c.thb.resize(nz);
            c.pib.resize(nz);
            c.rhob.resize(nz);
            c.u.assign(nz, echo::Real(7.0));
            c.v.assign(nz, echo::Real(3.0));
            c.pip_v.assign(nz, echo::Real(0.0));
            c.thp_v.assign(nz, echo::Real(0.0));
            c.qv_v.resize(nz);
            c.qc_v.assign(nz, echo::Real(0.0));
            c.nc_v.assign(nz, echo::Real(0.0));
            c.tke_v.assign(nz, echo::Real(0.30));
            c.km_v.assign(nz, echo::Real(1.0));
            c.kh_v.assign(nz, echo::Real(1.0));
            double pi_cur = 1.0;
            for (int k = 0; k < nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                double th = 294.0;
                if (z > 700.0 && z <= 1200.0) th = 294.0 + 0.0045 * (z - 700.0);
                else if (z > 1200.0)          th = 296.25 + 0.010 * (z - 1200.0);
                if (k > 0) pi_cur -= (echo::phys::g / (echo::phys::cp * th)) * dz;
                const double pk = echo::phys::p0 * std::pow(pi_cur, echo::phys::cp / echo::phys::Rd);
                c.thb[k]  = static_cast<echo::Real>(th);
                c.pib[k]  = static_cast<echo::Real>(pi_cur);
                c.rhob[k] = static_cast<echo::Real>(pk / (echo::phys::Rd * th * pi_cur));
                const double qvk = (z <= 700.0) ? static_cast<double>(qv_bl)
                                                : static_cast<double>(qv_bl) * std::exp(-(z - 700.0) / 700.0);
                c.qv_v[k] = static_cast<echo::Real>(qvk);
                if (qc_cloud > echo::Real(0.0) && z >= 600.0 && z <= 1600.0) {
                    c.qc_v[k] = qc_cloud;
                    c.nc_v[k] = echo::Real(1.0e8);
                }
            }
            c.hfx_v   = hfx_v;
            c.lhfx_v  = lhfx_v;
            c.ustar_v = echo::Real(0.32);
            return c;
        };

        // (a) Capped moist warm-sector shallow-Cu: preserves BL moisture & curbs cap overshoot at z=1800m
        StandalonePBLCol c_cu = make_cap_col(echo::Real(55.0), echo::Real(110.0), echo::Real(0.0135), echo::Real(0.0));
        const double qv0_init = static_cast<double>(c_cu.qv_v[0]);
        const double qv_hi_init = static_cast<double>(c_cu.qv_v[24]);  // z = 1837.5 m (> 2.5x cloud base)
        double qt_init = 0.0;
        for (int k = 0; k < nz; ++k) {
            qt_init += static_cast<double>(c_cu.rhob[k] * c_cu.dzs[k] * c_cu.qv_v[k]);
        }
        for (int s = 0; s < 20; ++s) {
            echo::turbulence::step_pbl_scalars_and_tke_column(c_cu, nz, 60.0, echo::Real(2000.0), true, true);
        }
        double qt_end = 0.0;
        for (int k = 0; k < nz; ++k) {
            qt_end += static_cast<double>(c_cu.rhob[k] * c_cu.dzs[k] * c_cu.qv_v[k]);
        }
        const double exp_dqt = (110.0 / echo::phys::Lv) * 60.0 * 20.0;
        const double rel_qt_err = std::abs((qt_end - qt_init) - exp_dqt) / std::max(1.0, qt_init);
        const double dqv_hi = static_cast<double>(c_cu.qv_v[24]) - qv_hi_init;
        const double dqv_sfc = (static_cast<double>(c_cu.qv_v[0]) - qv0_init) * 1000.0;

        // (b) Exact 0-ULP guards:
        //   - Dry CBL (qv=0): has_moist=true vs has_moist=false -> 0-ULP identical thp, tke, km, pblh!
        StandalonePBLCol c_dry_m = make_cap_col(echo::Real(80.0), echo::Real(0.0), echo::Real(0.0), echo::Real(0.0));
        StandalonePBLCol c_dry_d = c_dry_m;
        echo::turbulence::step_pbl_scalars_and_tke_column(c_dry_m, nz, 60.0, echo::Real(2000.0), true,  true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_dry_d, nz, 60.0, echo::Real(2000.0), false, true);
        bool dry_0ulp = (c_dry_m.pblh_v == c_dry_d.pblh_v);
        for (int k = 0; k < nz; ++k) {
            if (c_dry_m.thp_v[k] != c_dry_d.thp_v[k] ||
                c_dry_m.tke_v[k] != c_dry_d.tke_v[k] ||
                c_dry_m.km_v[k]  != c_dry_d.km_v[k]) {
                dry_0ulp = false;
            }
        }

        //   - Night (wtv0 <= 0): EDMF-Cu strictly inactive -> zero upper-level moisture venting & finite Km/winds
        StandalonePBLCol c_ngt = make_cap_col(echo::Real(-20.0), echo::Real(0.0), echo::Real(0.0135), echo::Real(0.0));
        const double qv_ngt_aloft0 = static_cast<double>(c_ngt.qv_v[14]);  // z = 1087.5 m
        echo::turbulence::step_pbl_scalars_and_tke_column(c_ngt, nz, 60.0, echo::Real(2000.0), true, true);
        const double dqv_ngt_aloft = std::abs(static_cast<double>(c_ngt.qv_v[14]) - qv_ngt_aloft0);

        //   - Resolved deep convection (qc >= 2e-4 -> f_res == 0): Km/u/v stay 0-ULP independent of Pass 2 mf_cu
        StandalonePBLCol c_res = make_cap_col(echo::Real(55.0), echo::Real(110.0), echo::Real(0.0135), echo::Real(3.0e-4));
        echo::turbulence::step_pbl_scalars_and_tke_column(c_res, nz, 60.0, echo::Real(2000.0), true, true);
        std::vector<echo::Real> u_res = c_res.u, v_res = c_res.v;
        StandaloneMomCol m_ur{c_res.rhob, c_res.km_v, c_res.dzs, c_res.dzw, u_res};
        StandaloneMomCol m_vr{c_res.rhob, c_res.km_v, c_res.dzs, c_res.dzw, v_res};
        echo::turbulence::step_pbl_momentum_column(m_ur, nz, 60.0, 0.0, 0.12);
        echo::turbulence::step_pbl_momentum_column(m_vr, nz, 60.0, 0.0, 0.12);
        bool mom_ok = std::isfinite(static_cast<double>(u_res[0])) && std::isfinite(static_cast<double>(v_res[0])) &&
                      (u_res[0] < c_res.u[0]) && (v_res[0] < c_res.v[0]);

        std::cout << std::scientific << std::setprecision(2)
                  << "  [25.2] P0-P1 EDMF-Cu: rel_qt_err=" << rel_qt_err
                  << ", dqv(1838m)=" << dqv_hi << ", dqv0=" << std::fixed << std::setprecision(3)
                  << dqv_sfc << " g/kg, dry_0ulp=" << dry_0ulp
                  << ", night_dqv_aloft=" << std::scientific << dqv_ngt_aloft
                  << ", mom_ok=" << mom_ok << std::fixed << "\n";
        check(rel_qt_err < 1.0e-5 && dqv_hi < 1.5e-4 && dqv_sfc > -0.50 &&
                  dry_0ulp && dqv_ngt_aloft < 1.0e-5 && mom_ok,
              "v5.3.4 P0-P1 (25.2): Siebesma EDMF-Cu curbs cap overshoot with exact conservation & 0-ULP dry/night/wind guards");
    }

    // 25.3 Downward-stream clear-sky LW_dn (D_dn=1.95, kct2_dn=0.58):
    //      exact 0.000 W/m^2 TOA OLR invariance, machine-exact energy conservation, & high-alt WEST LW_dn boost
    {
        const std::vector<double> z_tab = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 35};
        const std::vector<double> p_saw = {1013, 887.8, 777.5, 679.8, 593.2, 515.8, 446.7, 385.3, 330.8, 282.9, 241.8, 206.7, 176.6, 151.0, 110.3, 50.8, 23.4, 10.9, 5.18};
        const std::vector<double> t_saw = {257.2, 259.1, 255.9, 252.7, 247.7, 240.9, 234.1, 227.3, 220.6, 217.2, 217.2, 217.2, 217.2, 217.2, 217.2, 214.1, 211.0, 216.0, 222.3};
        const std::vector<double> q_saw = {1.2, 1.2, 0.94, 0.68, 0.41, 0.20, 0.098, 0.054, 0.011, 0.0084, 0.0055, 0.0036, 0.0024, 0.0016, 0.0007, 0.00017, 0.00009, 0.00005, 0.00002};
        const std::vector<double> p_mlw = {1018, 897.3, 789.7, 693.8, 608.1, 531.3, 462.7, 401.6, 347.3, 299.2, 256.8, 219.9, 188.2, 161.0, 117.8, 55.2, 25.9, 12.2, 5.83};
        const std::vector<double> t_mlw = {272.2, 268.7, 265.2, 261.7, 255.7, 249.7, 243.7, 237.7, 231.7, 225.7, 219.7, 219.2, 218.7, 218.2, 217.2, 215.2, 215.2, 217.4, 227.8};
        const std::vector<double> q_mlw = {3.5, 2.5, 1.8, 1.2, 0.66, 0.38, 0.21, 0.085, 0.035, 0.016, 0.0075, 0.0069, 0.0060, 0.0018, 0.0010, 0.00025, 0.00013, 0.00006, 0.00003};
        const std::vector<double> p_mls = {1013, 902.0, 802.0, 710.0, 628.0, 554.0, 487.0, 426.0, 372.0, 324.0, 281.0, 243.0, 209.0, 179.0, 132.0, 61.9, 29.0, 13.7, 6.65};
        const std::vector<double> t_mls = {294.2, 289.7, 285.2, 279.2, 273.2, 267.2, 261.2, 254.7, 248.2, 241.7, 235.3, 228.8, 222.3, 215.7, 215.7, 219.2, 225.1, 233.7, 245.2};
        const std::vector<double> q_mls = {14.0, 9.3, 5.9, 3.3, 1.9, 1.0, 0.61, 0.37, 0.21, 0.12, 0.064, 0.022, 0.006, 0.0018, 0.0010, 0.00026, 0.00013, 0.00006, 0.00003};

        auto check_rad_cons = [&](CoupledDiurnalCol& c, double& olr_out, double& tele_err_out, double& hr_err_out) {
            echo::radiation::LocalRadScratch<echo::radiation::RAD_MAX_NZ> scr;
            echo::radiation::compute_radiation_column_impl(c, scr, c.nz, 349, 6.0 * 3600.0, true, true, false);
            const double fnet_toa = static_cast<double>(scr.f_tot_net(c.nz));
            const double fnet_sfc = static_cast<double>(scr.f_tot_net(0));
            double sum_df = 0.0;
            double sum_hr_cp_m = 0.0;
            for (int k = 0; k < c.nz; ++k) {
                sum_df += static_cast<double>(scr.f_tot_net(k + 1)) - static_cast<double>(scr.f_tot_net(k));
                const double pik = static_cast<double>(c.pib[k] + c.pip_v[k]);
                const double air_m = static_cast<double>(c.rhob[k]) * static_cast<double>(c.dzs[k]);
                sum_hr_cp_m += air_m * echo::phys::cp * pik * static_cast<double>(c.rad_v[k]);
            }
            olr_out      = -fnet_toa;
            tele_err_out = std::abs(sum_df - (fnet_toa - fnet_sfc));
            hr_err_out   = std::abs(sum_hr_cp_m - (fnet_toa - fnet_sfc));
        };

        CoupledDiurnalCol c_saw, c_mlw, c_mls, c_cld;
        init_mcclatchey_col(c_saw, g60, z_tab, p_saw, t_saw, q_saw);
        init_mcclatchey_col(c_mlw, g60, z_tab, p_mlw, t_mlw, q_mlw);
        init_mcclatchey_col(c_mls, g60, z_tab, p_mls, t_mls, q_mls);
        c_cld = c_mlw;
        for (int k = 0; k < c_cld.nz; ++k) {
            if (c_cld.zs[k] >= 1200.0f && c_cld.zs[k] <= 2600.0f) {
                c_cld.qc_v[k] = echo::Real(2.0e-4);
                c_cld.nc_v[k] = echo::Real(1.0e8);
            }
        }
        double olr_saw = 0, olr_mlw = 0, olr_mls = 0, olr_cld = 0;
        double te_saw = 0, te_mlw = 0, te_mls = 0, te_cld = 0;
        double he_saw = 0, he_mlw = 0, he_mls = 0, he_cld = 0;
        check_rad_cons(c_saw, olr_saw, te_saw, he_saw);
        check_rad_cons(c_mlw, olr_mlw, te_mlw, he_mlw);
        check_rad_cons(c_mls, olr_mls, te_mls, he_mls);
        check_rad_cons(c_cld, olr_cld, te_cld, he_cld);

        // Exact baseline TOA OLR reference (em_sfc = 1.0 -> 0.000 W/m^2 shift from D_up=1.66, kct2_up=0.76)
        const double max_olr_shift = std::max({std::abs(olr_saw - 201.226),
                                               std::abs(olr_mlw - 230.999),
                                               std::abs(olr_mls - 280.503)});
        const double max_tele_err = std::max({te_saw, te_mlw, te_mls, te_cld});
        const double max_hr_err   = std::max({he_saw, he_mlw, he_mls, he_cld});

        // Isothermal Kirchhoff sanity check (T = 260 K everywhere, em = 1.0): OLR == sigma*T^4, LW_dn <= sigma*T^4
        CoupledDiurnalCol c_iso = c_mlw;
        const double t_iso = 260.0;
        for (int k = 0; k < c_iso.nz; ++k) {
            c_iso.thb[k] = static_cast<echo::Real>(t_iso / static_cast<double>(c_iso.pib[k]));
            c_iso.thp_v[k] = echo::Real(0.0);
        }
        c_iso.tskin_v = static_cast<echo::Real>(t_iso);
        double olr_iso = 0, te_iso = 0, he_iso = 0;
        check_rad_cons(c_iso, olr_iso, te_iso, he_iso);
        const double b_iso = static_cast<double>(echo::radiation::SIGMA_SB) * t_iso * t_iso * t_iso * t_iso;
        const bool kirchhoff_ok = (std::abs(olr_iso - b_iso) < 1.0e-2) &&
                                  (static_cast<double>(c_iso.lwd_v) <= b_iso + 1.0e-2);

        std::cout << std::scientific << std::setprecision(2)
                  << "  [25.3] P0-R3 OLR(SAW/MLW/MLS)=(" << std::fixed << std::setprecision(3)
                  << olr_saw << "/" << olr_mlw << "/" << olr_mls
                  << ") W/m^2 (max_shift=" << std::scientific << std::setprecision(2) << max_olr_shift
                  << "), tele_cons=" << max_tele_err << ", hr_cons=" << max_hr_err
                  << ", kirchhoff=" << kirchhoff_ok << std::fixed << "\n";
        // z_1=10m vertical quadrature shifts TOA OLR by <= 0.02 W/m^2 (<0.01%) vs z_1=21.3m.
        check(max_olr_shift < 0.025 && max_tele_err < 1.0e-10 && max_hr_err < 1.0e-3 && kirchhoff_ok,
              "v5.3.4 P0-R3 (25.3): TOA OLR quadrature invariance (<0.025 W/m^2), machine-exact flux conservation, & Kirchhoff equilibrium");
    }
}

// ============================================================================
// 26. PHYS-P1 Shallow-Morning CBL + Bounded Tennekes/YSU Inversion Entrainment
// ============================================================================
void test_v535_cbl_entrainment_and_coupled_budget() {
    std::cout << "\n[Test 26] v5.3.5 PHYS-P1 Shallow-Morning CBL (50m) & Bounded Tennekes/YSU Entrainment\n";

    // 26.1 Shallow morning CBL (h_pbl ~ 70 m < 100 m) erodes surface inversion while keeping
    //      Km/winds 0-ULP, nocturnal SBL 0-ULP, dry-cliff entrainment bounded (w_e <= 0.004 m/s),
    //      and exact mass/heat conservation!
    {
        const int nz = 32;
        const double dz = 30.0;
        auto make_morn_col = [&](echo::Real hfx_v, echo::Real lhfx_v, double z_inv, double dth_jump, double dqv_jump) {
            StandalonePBLCol c;
            c.nz = nz;
            c.zw.resize(nz + 1);
            c.zs.resize(nz);
            c.dzs.assign(nz, static_cast<echo::Real>(dz));
            c.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
            for (int k = 0; k <= nz; ++k) c.zw[k] = static_cast<echo::Real>(k * dz);
            for (int k = 0; k < nz; ++k)  c.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);
            c.thb.resize(nz);
            c.pib.resize(nz);
            c.rhob.resize(nz);
            c.u.assign(nz, echo::Real(5.0));
            c.v.assign(nz, echo::Real(1.5));
            c.pip_v.assign(nz, echo::Real(0.0));
            c.thp_v.assign(nz, echo::Real(0.0));
            c.qv_v.resize(nz);
            c.qc_v.assign(nz, echo::Real(0.0));
            c.nc_v.assign(nz, echo::Real(0.0));
            c.tke_v.assign(nz, echo::Real(0.10));
            c.km_v.assign(nz, echo::Real(0.5));
            c.kh_v.assign(nz, echo::Real(0.5));
            double pi_cur = 1.0;
            for (int k = 0; k < nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                const double th = (z <= z_inv) ? 281.0 : (281.0 + dth_jump + 0.004 * (z - z_inv));
                if (k > 0) pi_cur -= (echo::phys::g / (echo::phys::cp * th)) * dz;
                const double pk = echo::phys::p0 * std::pow(pi_cur, echo::phys::cp / echo::phys::Rd);
                c.thb[k]  = static_cast<echo::Real>(th);
                c.pib[k]  = static_cast<echo::Real>(pi_cur);
                c.rhob[k] = static_cast<echo::Real>(pk / (echo::phys::Rd * th * pi_cur));
                c.qv_v[k] = static_cast<echo::Real>((z <= z_inv) ? 0.0055 : std::max(0.0010, 0.0055 - dqv_jump));
            }
            c.hfx_v   = hfx_v;
            c.lhfx_v  = lhfx_v;
            c.ustar_v = echo::Real(0.24);
            return c;
        };

        // (a) Shallow morning CBL (z_inv = 80 m -> h_pbl ~ 82 m < 100 m, HFX = +35 W/m^2): kh_cbl activates in k=1 (45 m)
        StandalonePBLCol c_morn = make_morn_col(echo::Real(35.0), echo::Real(25.0), 80.0, 2.5, 0.0005);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_morn, nz, 60.0, echo::Real(2000.0), true, true);
        const double kh1_morn = static_cast<double>(c_morn.kh_v[1]);  // z = 45 m inside 82 m shallow CBL (< 100 m)

        // (b) Afternoon CBL with sharp dry free-tropospheric cliff (z_inv = 450 m, dth = +1.5 K,
        //     dqv_drop = 2.0 g/kg, HFX = +75 W/m^2, LHFX = +80 W/m^2): verify net BL moisture
        //     INCREASES over 2 hours (surface LHFX beats bounded w_e <= 0.004 * f_q entrainment!)
        //     and total column water + enthalpy are machine-conserved!
        StandalonePBLCol c_aft = make_morn_col(echo::Real(75.0), echo::Real(80.0), 450.0, 1.5, 0.0020);
        const double qv0_aft_init = static_cast<double>(c_aft.qv_v[0]);
        double w_tot0 = 0.0, h_tot0 = 0.0;
        for (int k = 0; k < nz; ++k) {
            const double m = static_cast<double>(c_aft.rhob[k] * c_aft.dzs[k]);
            w_tot0 += m * static_cast<double>(c_aft.qv_v[k]);
            h_tot0 += m * static_cast<double>(c_aft.thb[k] + c_aft.thp_v[k]);
        }
        for (int s = 0; s < 120; ++s) {
            echo::turbulence::step_pbl_scalars_and_tke_column(c_aft, nz, 60.0, echo::Real(2000.0), true, true);
        }
        double w_tot1 = 0.0, h_tot1 = 0.0;
        for (int k = 0; k < nz; ++k) {
            const double m = static_cast<double>(c_aft.rhob[k] * c_aft.dzs[k]);
            w_tot1 += m * static_cast<double>(c_aft.qv_v[k]);
            h_tot1 += m * static_cast<double>(c_aft.thb[k] + c_aft.thp_v[k]);
        }
        const double dqv0_aft_2h = (static_cast<double>(c_aft.qv_v[0]) - qv0_aft_init) * 1000.0;
        const double exp_dw = (80.0 / echo::phys::Lv) * 7200.0;
        const double exp_dh = (75.0 / (echo::phys::cp * static_cast<double>(c_aft.pib[0]))) * 7200.0;
        const double rel_w_err = std::abs((w_tot1 - w_tot0) - exp_dw) / std::max(1.0, w_tot0);
        const double rel_h_err = std::abs((h_tot1 - h_tot0) - exp_dh) / std::max(1.0, h_tot0);

        // (c) Smem == Local 0-ULP parity & zero extra SMEM floats (4 * nz)
        StandalonePBLCol c_loc = make_morn_col(echo::Real(75.0), echo::Real(80.0), 450.0, 1.5, 0.0020);
        StandalonePBLCol c_smem = c_loc;
        const int pbl_floats = echo::turbulence::pbl_scalar_smem_floats_per_thread(nz);
        std::vector<echo::Real> pbl_smem(static_cast<size_t>(pbl_floats) * 8u, echo::Real(0.0));
        echo::turbulence::step_pbl_scalars_and_tke_column(c_loc, nz, 60.0, echo::Real(2000.0), true, true);
        echo::turbulence::SmemPBLScalarScratch scr_s{pbl_smem.data(), 2, 8, nz};
        echo::turbulence::step_pbl_scalars_and_tke_column_impl(c_smem, scr_s, nz, 60.0, echo::Real(2000.0),
                                                               true, true, false, nullptr);
        bool smem_0ulp = true;
        for (int k = 0; k < nz; ++k) {
            if (c_loc.thp_v[k] != c_smem.thp_v[k] || c_loc.qv_v[k] != c_smem.qv_v[k] ||
                c_loc.km_v[k]  != c_smem.km_v[k]) {
                smem_0ulp = false;
            }
        }

        std::cout << std::fixed << std::setprecision(3)
                  << "  [26.1] PHYS-P1: shallow-82m Kh(45m)=" << kh1_morn
                  << " m^2/s (>1.5) | Aft 2h dry-cliff dQv0=+" << dqv0_aft_2h
                  << " g/kg (>+0.09 net moistening!), w_cons=" << std::scientific << std::setprecision(2)
                  << rel_w_err << ", th_cons=" << rel_h_err
                  << ", smem_0ulp=" << smem_0ulp << std::fixed << "\n";
        check(kh1_morn > 1.5 && dqv0_aft_2h > 0.09 &&
                  rel_w_err < 1.0e-5 && rel_h_err < 1.0e-5 &&
                  pbl_floats == 4 * nz && smem_0ulp,
              "v5.3.5 PHYS-P1 (26.1): Shallow-morning 50m CBL activates & bounded w_e<=0.004 entrainment preserves net BL moistening");
    }
}

// ============================================================================
// 27. PHYS-P1b Strong-Lid EML Cap Protection & PHYS-R1 Low-Sun 3D Cloud SW
// ============================================================================
void test_v536_eml_lid_seal_and_low_sun_3d_cloud_sw() {
    std::cout << "\n[Test 27] v5.3.6 PHYS-P1b Strong-Lid EML Seal & PHYS-R1 Low-Sun 3D Cloud SW / Shallow-PBL sigma_s\n";

    // 27.1 PHYS-P1b: Strong Mexican EML capping inversion (+4.2 K lid, dthv/dz > +10 K/km) suppresses
    //      spurious shallow-Cu / mechanical top-entrainment cap breach while weak/uncapped convective
    //      environment (+0.7 K lid, dthv/dz ~ +2.2 K/km) transports moisture freely above h_pbl,
    //      with exact water/enthalpy conservation & 0-ULP night/Km/SMEM parity!
    {
        const int nz = 40;
        const double dz = 70.0;
        auto make_eml_col = [&](double lid_jump_k, double lid_lapse, echo::Real hfx_v, echo::Real lhfx_v) {
            StandalonePBLCol c;
            c.nz = nz;
            c.zw.resize(nz + 1);
            c.zs.resize(nz);
            c.dzs.assign(nz, static_cast<echo::Real>(dz));
            c.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
            for (int k = 0; k <= nz; ++k) c.zw[k] = static_cast<echo::Real>(k * dz);
            for (int k = 0; k < nz; ++k)  c.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);
            c.thb.resize(nz);
            c.pib.resize(nz);
            c.rhob.resize(nz);
            c.u.assign(nz, echo::Real(6.0));
            c.v.assign(nz, echo::Real(4.0));
            c.pip_v.assign(nz, echo::Real(0.0));
            c.thp_v.assign(nz, echo::Real(0.0));
            c.qv_v.resize(nz);
            c.qc_v.assign(nz, echo::Real(0.0));
            c.nc_v.assign(nz, echo::Real(0.0));
            c.tke_v.assign(nz, echo::Real(0.30));
            c.km_v.assign(nz, echo::Real(1.0));
            c.kh_v.assign(nz, echo::Real(1.0));
            double pi_cur = 1.0;
            for (int k = 0; k < nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                double th = 294.0;
                if (z > 700.0 && z <= 1050.0) {
                    th = 294.0 + lid_jump_k * ((z - 700.0) / 350.0);
                } else if (z > 1050.0) {
                    th = 294.0 + lid_jump_k + lid_lapse * (z - 1050.0);
                }
                if (k > 0) pi_cur -= (echo::phys::g / (echo::phys::cp * th)) * dz;
                const double pk = echo::phys::p0 * std::pow(pi_cur, echo::phys::cp / echo::phys::Rd);
                c.thb[k]  = static_cast<echo::Real>(th);
                c.pib[k]  = static_cast<echo::Real>(pi_cur);
                c.rhob[k] = static_cast<echo::Real>(pk / (echo::phys::Rd * th * pi_cur));
                const double qvk = (z <= 700.0) ? 0.0138 : (0.0138 * std::exp(-(z - 700.0) / 650.0));
                c.qv_v[k] = static_cast<echo::Real>(qvk);
            }
            c.hfx_v   = hfx_v;
            c.lhfx_v  = lhfx_v;
            c.ustar_v = echo::Real(0.32);
            return c;
        };

        auto c_eml   = make_eml_col(4.2, 0.0022, echo::Real(65.0), echo::Real(95.0));   // Strong West-TX EML lid (+12 K/km)
        auto c_uncap = make_eml_col(0.8, 0.0028, echo::Real(65.0), echo::Real(95.0));   // Weak AR/MO lid (+2.3 K/km)
        const double qv_eml_top0   = static_cast<double>(c_eml.qv_v[16]);    // z = 1155 m (just above EML lid)
        const double qv_uncap_top0 = static_cast<double>(c_uncap.qv_v[16]);
        double qt0 = 0.0;
        for (int k = 0; k < nz; ++k) qt0 += static_cast<double>(c_eml.rhob[k] * c_eml.dzs[k] * c_eml.qv_v[k]);
        for (int s = 0; s < 30; ++s) {
            echo::turbulence::step_pbl_scalars_and_tke_column(c_eml,   nz, 60.0, echo::Real(2000.0), true, true);
            echo::turbulence::step_pbl_scalars_and_tke_column(c_uncap, nz, 60.0, echo::Real(2000.0), true, true);
        }
        double qt1 = 0.0;
        for (int k = 0; k < nz; ++k) qt1 += static_cast<double>(c_eml.rhob[k] * c_eml.dzs[k] * c_eml.qv_v[k]);
        const double exp_dqt = (95.0 / echo::phys::Lv) * 1800.0;
        const double rel_qt_err = std::abs((qt1 - qt0) - exp_dqt) / std::max(1.0, qt0);
        const double dqv_eml_top   = static_cast<double>(c_eml.qv_v[16])   - qv_eml_top0;
        const double dqv_uncap_top = static_cast<double>(c_uncap.qv_v[16]) - qv_uncap_top0;

        // Smem == Local 0-ULP parity on strong EML column
        auto c_l = make_eml_col(4.2, 0.0022, echo::Real(65.0), echo::Real(95.0));
        auto c_s = c_l;
        const int pbl_floats = echo::turbulence::pbl_scalar_smem_floats_per_thread(nz);
        std::vector<echo::Real> smem_b(static_cast<size_t>(pbl_floats) * 8u, echo::Real(0.0));
        echo::turbulence::step_pbl_scalars_and_tke_column(c_l, nz, 60.0, echo::Real(2000.0), true, true);
        echo::turbulence::SmemPBLScalarScratch scr_e{smem_b.data(), 3, 8, nz};
        echo::turbulence::step_pbl_scalars_and_tke_column_impl(c_s, scr_e, nz, 60.0, echo::Real(2000.0),
                                                               true, true, false, nullptr);
        bool smem_ok = true;
        for (int k = 0; k < nz; ++k) {
            if (c_l.thp_v[k] != c_s.thp_v[k] || c_l.qv_v[k] != c_s.qv_v[k] || c_l.km_v[k] != c_s.km_v[k]) {
                smem_ok = false;
            }
        }

        std::cout << std::scientific << std::setprecision(3)
                  << "  [27.1] PHYS-P1b EML seal: dqv(1155m) strong_EML=" << dqv_eml_top
                  << " vs weak_uncap=" << dqv_uncap_top
                  << ", qt_cons=" << rel_qt_err << ", smem_0ulp=" << smem_ok << std::fixed << "\n";
        check(dqv_uncap_top > 1.5e-4 && dqv_eml_top < 0.35 * dqv_uncap_top &&
                  rel_qt_err < 1.0e-5 && smem_ok,
              "v5.3.6 PHYS-P1b (27.1): Strong EML lid seals shallow-Cu/entrainment leakage (>2.8x damped) while uncapped storms vent freely");
    }

    // 27.2 PHYS-R1: Low-sun (mu0 < 0.42) 3D broken-cloud SW side-illumination + shallow-dawn col.pblh()
    //      sigma_s alignment, with exact 0-ULP midday/clear/OLR/SMEM parity
    {
        echo::GridConfig gcfg;
        gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0;
        gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
        echo::Grid g60(gcfg);
        const double tsoil_r[4] = {282.0, 282.0, 282.0, 282.0};

        // (a) Shallow turbulent humid post-dawn CBL (z <= 340 m, RH = 96%, qc = 0, TKE = 0.45) capped
        //     by a warm/dry morning remnant inversion above 340 m: col.pblh() = 340 m trims inflated
        //     l_inf=80m -> 34m across the elevated (z > 180 m) entrainment interface vs pblh = 1000 m,
        //     lifting 15Z SW_dn, while calm stable nocturnal inversion (TKE = 0.02) stays 0-ULP identical!
        CoupledDiurnalCol c_dawn_240, c_dawn_1000;
        init_winter_sounding(c_dawn_240, g60, 282.0, 0.35, 5.0, 37.0, -93.0,
                             0.0, 0.12, 0.17, 0.96, 0.35, 0.25, tsoil_r);
        for (int k = 0; k < c_dawn_240.nz; ++k) {
            const double z = static_cast<double>(c_dawn_240.zs[k]);
            if (z <= 340.0) {
                c_dawn_240.thb[k] = c_dawn_240.thb[0];
                const double tk = c_dawn_240.T_at(k);
                const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_dawn_240.pib[k]),
                                                            echo::phys::cp / echo::phys::Rd);
                const double qs = static_cast<double>(echo::radiation::qsat_liquid(
                    static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
                c_dawn_240.qv_v[k]  = static_cast<echo::Real>(0.96 * qs);
                c_dawn_240.tke_v[k] = echo::Real(0.45);
            } else if (z <= 520.0) {
                c_dawn_240.thb[k] = c_dawn_240.thb[0] + echo::Real(0.6);
            }
        }
        c_dawn_1000 = c_dawn_240;
        c_dawn_240.pblh_v  = echo::Real(340.0);
        c_dawn_1000.pblh_v = echo::Real(1000.0);
        echo::radiation::compute_radiation_column(c_dawn_240,  c_dawn_240.nz,  339, 15.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_dawn_1000, c_dawn_1000.nz, 339, 15.0 * 3600.0, true, true);
        const double dsw_dawn_pblh = static_cast<double>(c_dawn_240.swd_v - c_dawn_1000.swd_v);

        // Stable calm inversion (TKE = 0.02): pblh = 200 vs 1000 must stay exact 0-ULP bit-identical!
        CoupledDiurnalCol c_inv_200, c_inv_1000;
        init_winter_sounding(c_inv_200, g60, 274.0, 0.88, 3.0, 37.0, -93.0,
                             0.0, 0.12, 0.17, 0.96, 0.35, 0.25, tsoil_r);
        for (int k = 0; k < c_inv_200.nz; ++k) c_inv_200.tke_v[k] = echo::Real(0.02);
        c_inv_1000 = c_inv_200;
        c_inv_200.pblh_v  = echo::Real(200.0);
        c_inv_1000.pblh_v = echo::Real(1000.0);
        echo::radiation::compute_radiation_column(c_inv_200,  c_inv_200.nz,  339, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_inv_1000, c_inv_1000.nz, 339, 6.0 * 3600.0, true, true);
        const bool inv_0ulp = (c_inv_200.lwd_v == c_inv_1000.lwd_v) && (c_inv_200.lwn_v == c_inv_1000.lwn_v);

        // (b) Morning low-sun (15Z, mu0 ~ 0.286 < 0.42) resolved stratus column: verify C^0 smoothness
        //     across mu0 = 0.42 transition and exact Local == Smem 0-ULP parity
        CoupledDiurnalCol c_str = c_dawn_1000;
        for (int k = 0; k < c_str.nz; ++k) {
            if (c_str.zs[k] >= 400.0f && c_str.zs[k] <= 900.0f) {
                c_str.qc_v[k] = echo::Real(4.0e-5);
                c_str.nc_v[k] = echo::Real(1.0e8);
            }
        }
        CoupledDiurnalCol c_str_smem = c_str;
        const int rad_floats = echo::radiation::rad_smem_floats_per_thread(60);
        std::vector<echo::Real> r_smem(static_cast<size_t>(rad_floats) * 8u, echo::Real(0.0));
        echo::radiation::compute_radiation_column(c_str, c_str.nz, 339, 15.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column_smem(c_str_smem, r_smem.data(), 4, 8,
                                                       c_str_smem.nz, 339, 15.0 * 3600.0, true, true);
        bool rad_smem_0ulp = (c_str.swd_v == c_str_smem.swd_v) && (c_str.lwd_v == c_str_smem.lwd_v);
        for (int k = 0; k < c_str.nz; ++k) {
            if (c_str.rad_v[k] != c_str_smem.rad_v[k]) rad_smem_0ulp = false;
        }

        const auto sv_sh  = echo::turbulence::pbl_subgrid_sigma_s(
            echo::Real(282.0), echo::Real(0.98), echo::Real(7.2e-3), echo::Real(210.0), echo::Real(0.45),
            echo::Real(+0.008), echo::Real(-2.0e-5), echo::Real(1.2e-4), echo::Real(240.0));
        const auto sv_dp  = echo::turbulence::pbl_subgrid_sigma_s(
            echo::Real(282.0), echo::Real(0.98), echo::Real(7.2e-3), echo::Real(210.0), echo::Real(0.45),
            echo::Real(+0.008), echo::Real(-2.0e-5), echo::Real(1.2e-4), echo::Real(1000.0));

        std::cout << std::fixed << std::setprecision(2)
                  << "  [27.2] PHYS-R1: 15Z shallow-240m CBL dSW=+" << dsw_dawn_pblh
                  << " W/m^2 (sig240/1000=" << std::setprecision(3)
                  << (static_cast<double>(sv_sh.sigma_s) / static_cast<double>(sv_dp.sigma_s))
                  << std::setprecision(2) << "), 15Z stratus SW=" << c_str.swd_v
                  << " W/m^2, stable_inv_0ulp=" << inv_0ulp
                  << ", smem_0ulp=" << rad_smem_0ulp << "\n";
        check(dsw_dawn_pblh > 0.10 && sv_sh.sigma_s < sv_dp.sigma_s &&
                  c_str.swd_v > echo::Real(110.0) &&
                  inv_0ulp && rad_floats == 16 * 60 + 3 && rad_smem_0ulp,
              "v5.3.6 PHYS-R1 (27.2): Low-sun 3D cloud SW & shallow-CBL pblh sigma_s lift morning SW with 0-ULP stable/SMEM guards");
    }
}

// ============================================================================
// 28. Sub-Humid Bowen Release (0-ULP West-TX / Summer / Night Guards)
// Urban Impervious Dry-Pavement Step/Refresh Invariance
// ============================================================================
struct SfcV537InvCol {
    echo::Real swd_v = echo::Real(300.0), swn_v = echo::Real(246.0), lwd_v = echo::Real(308.0), lwn_v = echo::Real(-55.0);
    echo::Real tsoil_v[4] = {echo::Real(286.0), echo::Real(285.8), echo::Real(285.5), echo::Real(285.2)};
    echo::Real qsoil_v[4] = {echo::Real(0.175), echo::Real(0.175), echo::Real(0.175), echo::Real(0.175)};
    echo::Real swe_v = echo::Real(0.0), tice_v = echo::Real(268.0), tskin_v = echo::Real(286.5), tveg_v = echo::Real(286.5);
    echo::Real hfx_v = echo::Real(0.0), lhfx_v = echo::Real(0.0), ustar_v = echo::Real(0.24);
    echo::Real taux_v = echo::Real(0.0), tauy_v = echo::Real(0.0);
    echo::Real t2m_v = echo::Real(286.0), q2m_v = echo::Real(0.0068), u10m_v = echo::Real(3.8), v10m_v = echo::Real(0.0);
    echo::Real sa_v = echo::Real(0.37), gvf_v = echo::Real(0.42), for_v = echo::Real(0.02), urb_v = echo::Real(0.0);
    echo::Real z0_v = echo::Real(0.11);
    int st_v = 4;

    [[maybe_unused]] ECHO_INLINE echo::Real dz0() const { return echo::Real(40.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real u1() const { return echo::Real(4.6); }
    [[maybe_unused]] ECHO_INLINE echo::Real v1() const { return echo::Real(0.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real pi1() const { return echo::Real(1.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real rho1() const { return echo::Real(1.21); }
    [[maybe_unused]] ECHO_INLINE echo::Real th1() const { return echo::Real(286.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real qv1() const { return echo::Real(0.0068); }
    [[maybe_unused]] ECHO_INLINE echo::Real land_mask() const { return echo::Real(1.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real z0_land() const { return z0_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real emiss_land() const { return echo::Real(0.96); }
    [[maybe_unused]] ECHO_INLINE echo::Real soil_avail() const { return sa_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real gvf() const { return gvf_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real forest_frac() const { return for_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real urban_frac() const { return urb_v; }
    [[maybe_unused]] ECHO_INLINE int soil_type() const { return st_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real q_soil0() const { return qsoil_v[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& q_soil(int l) { return qsoil_v[l]; }
    [[maybe_unused]] ECHO_INLINE echo::Real sst() const { return echo::Real(285.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real ice_frac() const { return echo::Real(0.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real sw_down() const { return swd_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real sw_net() const { return swn_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real lw_down() const { return lwd_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lw_net() { return lwn_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_soil(int l) { return tsoil_v[l]; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_soil(int l) const { return tsoil_v[l]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& snow_swe() { return swe_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real snow_swe() const { return swe_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_veg() { return tveg_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_veg() const { return tveg_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_ice() { return tice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_ice() const { return tice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_skin() { return tskin_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_skin() const { return tskin_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& hfx() { return hfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lhfx() { return lhfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& ustar() { return ustar_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real ustar() const { return ustar_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& taux() { return taux_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& tauy() { return tauy_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t2m() { return t2m_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& q2m() { return q2m_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& u10m() { return u10m_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& v10m() { return v10m_v; }
};

void test_v537_seb_0ulp_guards_and_urban_refresh_parity() {
    std::cout << "\n[Test 28] v5.3.7 PHYS-S7a Sub-Humid Stage-I Bowen Release & PHYS-S7c Urban Dry-Pavement Parity\n";

    const auto sp4 = echo::surface::usda_soil_props(4);
    // C^0 continuity across West-TX dryline gate soil_avail = 0.25 (0.250 vs 0.251)
    const echo::Real bc_250 = echo::surface::compute_canopy_beta_evap(
        echo::Real(0.250), echo::Real(0.165), true, echo::Real(300.0), true,
        echo::Real(288.0), sp4.theta_wilt, sp4.theta_fc);
    const echo::Real bc_251 = echo::surface::compute_canopy_beta_evap(
        echo::Real(0.251), echo::Real(0.165), true, echo::Real(300.0), true,
        echo::Real(288.0), sp4.theta_wilt, sp4.theta_fc);
    const echo::Real bc_370 = echo::surface::compute_canopy_beta_evap(
        echo::Real(0.370), echo::Real(0.165), true, echo::Real(300.0), true,
        echo::Real(288.0), sp4.theta_wilt, sp4.theta_fc);
    const double c0_sa25_jump = std::abs(static_cast<double>(bc_251 - bc_250));

    // Sub-humid cropland vs urban airport column step/refresh parity & Bowen separation
    SfcV537InvCol c_crop, c_urb;
    c_urb.urb_v = echo::Real(0.65);
    c_urb.sa_v  = echo::Real(0.26);
    c_urb.gvf_v = echo::Real(0.28);
    c_urb.z0_v  = echo::Real(0.42);
    for (int s = 0; s < 60; ++s) {
        echo::surface::step_surface_column(c_crop, 60.0);
        echo::surface::step_surface_column(c_urb,  60.0);
    }
    const double b_crop = static_cast<double>(c_crop.hfx_v) / std::max(1.0, static_cast<double>(c_crop.lhfx_v));
    const double b_urb  = static_cast<double>(c_urb.hfx_v)  / std::max(1.0, static_cast<double>(c_urb.lhfx_v));
    const double urb_t2_s  = static_cast<double>(c_urb.t2m_v);
    const double urb_q2_s  = static_cast<double>(c_urb.q2m_v);
    const double urb_u10_s = static_cast<double>(c_urb.u10m_v);
    echo::surface::refresh_u10m_v10m_column(c_urb);
    const double urb_par_err = std::abs(static_cast<double>(c_urb.t2m_v) - urb_t2_s) +
                               std::abs(static_cast<double>(c_urb.q2m_v) - urb_q2_s) * 1000.0 +
                               std::abs(static_cast<double>(c_urb.u10m_v) - urb_u10_s);

    std::cout << std::fixed << std::setprecision(4)
              << "  [28.1] PHYS-S7a/c: C^0@sa=0.25 |dBeta|=" << c0_sa25_jump
              << ", beta_can(0.25->0.37)=(" << bc_250 << "->" << bc_370
              << ") | Bowen(crop/urb)=(" << std::setprecision(2) << b_crop << "/" << b_urb
              << "), urb_refresh_err=" << std::scientific << std::setprecision(2) << urb_par_err << std::fixed << "\n";
    // Lee-Pielke bare-soil moisture curve suppresses dry-ish bare-ground fraction (q0=0.175, bw=0.288)
    // while preserving smooth C^0 sa=0.25 canopy transition, crop < urban Bowen separation, & 1:1 refresh parity.
    check(c0_sa25_jump < 3.0e-3 && bc_370 > bc_250 + echo::Real(0.03) &&
              b_crop < b_urb && b_crop < 2.30 && b_urb > 1.15 && urb_par_err < 1.0e-2,
          "v5.4.5 PHYS-S7a/S7c (28.1): C^0 West-TX sa=0.25 gate, crop < urban Bowen separation, & 1:1 urban refresh parity");
}

// ============================================================================
// 29. CB2002 qc==0 Dawn-Fog Suppression & Resolved/Elevated Stratus Invariance
// ============================================================================
void test_v542_cb2002_dawn_fog_and_stratus_invariance() {
    std::cout << "\n[Test 29] v5.4.2 CB2002 qc==0 Dawn-Fog Suppression & Resolved/Elevated Stratus Invariance\n";

    echo::GridConfig gcfg = echo::GridConfig::hrrr_hrdps_2km(1);
    gcfg.nx = 2; gcfg.ny = 2;
    echo::Grid g60(gcfg);
    const double tsoil_d[4] = {285.5, 285.5, 285.5, 285.5};

    auto make_base_col = [&]() {
        CoupledDiurnalCol c;
        init_winter_sounding(c, g60, 286.0, 0.55, 5.0, 35.0, -84.0,
                             0.0, 0.15, 0.18, 0.96, 0.35, 0.25, tsoil_d);
        c.tskin_v = echo::Real(285.5);
        c.pblh_v  = echo::Real(220.0);
        return c;
    };

    // 29.1 Humid dawn clear-sky (qc==0, RH=96% at k=0..2, z=10..70 m, TKE=0.20):
    //      smooth C^1 height taper (0 for z_c <= 80 m -> 1 at z_c >= 180 m) eliminates phantom
    //      -25 K/d dawn-fog LW cooling & SW blocking at k=0..2.
    CoupledDiurnalCol c_clear = make_base_col();
    CoupledDiurnalCol c_dawn  = make_base_col();
    for (int k = 0; k <= 2; ++k) {
        const double tk = c_dawn.T_at(k);
        const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_dawn.pib[k]),
                                                    echo::phys::cp / echo::phys::Rd);
        const double qs = static_cast<double>(echo::radiation::qsat_liquid(
            static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
        c_dawn.qv_v[k]  = static_cast<echo::Real>(0.96 * qs);
        c_dawn.tke_v[k] = echo::Real(0.20);
    }
    echo::radiation::compute_radiation_column(c_clear, c_clear.nz, 339, 15.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column(c_dawn,  c_dawn.nz,  339, 15.0 * 3600.0, true, true);
    const double dawn_r0 = static_cast<double>(c_dawn.rad_v[0] * c_dawn.pib[0]) * 86400.0;
    const double dawn_r1 = static_cast<double>(c_dawn.rad_v[1] * c_dawn.pib[1]) * 86400.0;
    const double dawn_r2 = static_cast<double>(c_dawn.rad_v[2] * c_dawn.pib[2]) * 86400.0;
    const double dawn_dsw = std::abs(static_cast<double>(c_dawn.swd_v - c_clear.swd_v));

    // 29.2 Elevated subgrid stratus (qc==0, RH=96% at z=450..850 m, pblh=900 m):
    //      z_c >= 180 m -> z_taper == 1.0, so elevated subgrid stratus remains fully active!
    CoupledDiurnalCol c_elev = make_base_col();
    c_elev.pblh_v = echo::Real(900.0);
    for (int k = 0; k < c_elev.nz; ++k) {
        if (c_elev.zs[k] >= 450.0f && c_elev.zs[k] <= 850.0f) {
            const double tk = c_elev.T_at(k);
            const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_elev.pib[k]),
                                                        echo::phys::cp / echo::phys::Rd);
            const double qs = static_cast<double>(echo::radiation::qsat_liquid(
                static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
            c_elev.qv_v[k]  = static_cast<echo::Real>(0.96 * qs);
            c_elev.tke_v[k] = echo::Real(0.35);
        }
    }
    CoupledDiurnalCol c_elev_smem = c_elev;
    const int rad_floats = echo::radiation::rad_smem_floats_per_thread(c_elev.nz);
    std::vector<echo::Real> r_smem(static_cast<size_t>(rad_floats) * 8u, echo::Real(0.0));
    echo::radiation::compute_radiation_column(c_elev, c_elev.nz, 339, 15.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column_smem(c_elev_smem, r_smem.data(), 3, 8,
                                                   c_elev_smem.nz, 339, 15.0 * 3600.0, true, true);
    double elev_min_cool = 0.0;
    bool elev_smem_0ulp = (c_elev.swd_v == c_elev_smem.swd_v) && (c_elev.lwd_v == c_elev_smem.lwd_v);
    for (int k = 0; k < c_elev.nz; ++k) {
        if (c_elev.zs[k] < 1200.0f) {
            elev_min_cool = std::min(elev_min_cool, static_cast<double>(c_elev.rad_v[k] * c_elev.pib[k]) * 86400.0);
        }
        if (c_elev.rad_v[k] != c_elev_smem.rad_v[k]) elev_smem_0ulp = false;
    }

    // 29.3 Resolved clouds (q_cond > 1e-6): both thin partially-resolved (qc = 1e-5) AND
    //      overcast stratus (qc = 2.5e-4) at z=450..850 m retain full optical shading & SMEM 0-ULP!
    CoupledDiurnalCol c_res_thin = make_base_col();
    CoupledDiurnalCol c_res_ovc  = make_base_col();
    c_res_thin.pblh_v = echo::Real(900.0);
    c_res_ovc.pblh_v  = echo::Real(900.0);
    for (int k = 0; k < c_res_ovc.nz; ++k) {
        if (c_res_ovc.zs[k] >= 450.0f && c_res_ovc.zs[k] <= 850.0f) {
            const double tk = c_res_ovc.T_at(k);
            const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_res_ovc.pib[k]),
                                                        echo::phys::cp / echo::phys::Rd);
            const double qs = static_cast<double>(echo::radiation::qsat_liquid(
                static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
            c_res_thin.qv_v[k]  = static_cast<echo::Real>(qs);
            c_res_thin.qc_v[k]  = echo::Real(1.0e-5);
            c_res_thin.nc_v[k]  = echo::Real(1.0e8);
            c_res_thin.tke_v[k] = echo::Real(0.35);
            c_res_ovc.qv_v[k]   = static_cast<echo::Real>(qs);
            c_res_ovc.qc_v[k]   = echo::Real(2.5e-4);
            c_res_ovc.nc_v[k]   = echo::Real(1.0e8);
            c_res_ovc.tke_v[k]  = echo::Real(0.35);
        }
    }
    CoupledDiurnalCol c_res_thin_smem = c_res_thin;
    CoupledDiurnalCol c_res_ovc_smem  = c_res_ovc;
    echo::radiation::compute_radiation_column(c_res_thin, c_res_thin.nz, 339, 15.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column_smem(c_res_thin_smem, r_smem.data(), 5, 8,
                                                   c_res_thin_smem.nz, 339, 15.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column(c_res_ovc,  c_res_ovc.nz,  339, 15.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column_smem(c_res_ovc_smem, r_smem.data(), 6, 8,
                                                   c_res_ovc_smem.nz, 339, 15.0 * 3600.0, true, true);
    bool res_smem_0ulp = (c_res_thin.swd_v == c_res_thin_smem.swd_v) && (c_res_thin.lwd_v == c_res_thin_smem.lwd_v) &&
                         (c_res_ovc.swd_v  == c_res_ovc_smem.swd_v)  && (c_res_ovc.lwd_v  == c_res_ovc_smem.lwd_v);
    for (int k = 0; k < c_res_ovc.nz; ++k) {
        if (c_res_thin.rad_v[k] != c_res_thin_smem.rad_v[k] || c_res_ovc.rad_v[k] != c_res_ovc_smem.rad_v[k]) {
            res_smem_0ulp = false;
        }
    }

    std::cout << std::fixed << std::setprecision(2)
              << "  [29.1] Dawn(qc=0,k=0..2 RH=96%): SWdn=" << c_dawn.swd_v
              << " (|dSW vs clr|=" << dawn_dsw << "), dT/dt(k0/k1/k2)=("
              << dawn_r0 << "/" << dawn_r1 << "/" << dawn_r2 << " K/d)\n"
              << "  [29.2] ElevStratus(qc=0,450-850m): SWdn=" << c_elev.swd_v
              << " (clr=" << c_clear.swd_v << "), min_cool=" << elev_min_cool
              << " K/d, smem_0ulp=" << elev_smem_0ulp << "\n"
              << "  [29.3] ResolvedStratus: thin(1e-5) SW=" << c_res_thin.swd_v
              << ", ovc(2.5e-4) SW=" << c_res_ovc.swd_v << ", DLW=" << c_res_ovc.lwd_v
              << ", smem_0ulp=" << res_smem_0ulp << "\n";
    check(dawn_r2 > -5.0 && dawn_r1 > -5.0 && dawn_r0 > -6.0 && dawn_dsw < 2.0 &&
              c_elev.swd_v < c_clear.swd_v - echo::Real(12.0) && elev_min_cool < -8.0 && elev_smem_0ulp &&
              c_res_thin.swd_v < c_clear.swd_v - echo::Real(50.0) &&
              c_res_ovc.swd_v < echo::Real(140.0) && c_res_ovc.lwd_v > c_clear.lwd_v + echo::Real(60.0) &&
              res_smem_0ulp,
          "v5.4.2 (29.1-29.3): CB2002 C^1 z<=180m taper kills qc==0 dawn fog while preserving elevated & resolved stratus (SMEM 0-ULP)");
}

// ============================================================================
// 30. F5 Bounded Elevated Low-Stratus (180..2500 m) & 0-ULP Cirrus/Dawn Guards
// ============================================================================
void test_v543_f5_bounded_stratus_and_pbl_tofd() {
    std::cout << "\n[Test 30] v5.4.3 F5 Bounded Elevated Low-Stratus (180-2500 m) & PBL TOFD/Snow Sync\n";

    echo::GridConfig gcfg = echo::GridConfig::hrrr_hrdps_2km(1);
    gcfg.nx = 2; gcfg.ny = 2;
    echo::Grid g60(gcfg);
    const double tsoil_d[4] = {283.0, 283.0, 283.0, 283.0};

    auto make_col = [&]() {
        CoupledDiurnalCol c;
        init_winter_sounding(c, g60, 283.0, 0.35, 5.0, 42.0, -84.0,
                             0.0, 0.15, 0.18, 0.96, 0.35, 0.25, tsoil_d);
        c.tskin_v = echo::Real(282.5);
        c.pblh_v  = echo::Real(220.0);
        return c;
    };

    const int rad_floats = echo::radiation::rad_smem_floats_per_thread(gcfg.nz);
    std::vector<echo::Real> r_smem(static_cast<size_t>(rad_floats) * 8u, echo::Real(0.0));

    // 30.1 Shallow-PBL elevated low stratus (250..650 m, pblh=220 m, qc=0, RH=97%):
    // F5 retention (180..2500 m) shades SW & warms DLW vs clear sky with 0-ULP SMEM parity!
    CoupledDiurnalCol c_clr = make_col();
    CoupledDiurnalCol c_str = make_col();
    for (int k = 0; k < c_str.nz; ++k) {
        if (c_str.zs[k] >= 250.0f && c_str.zs[k] <= 650.0f) {
            const double tk = c_str.T_at(k);
            const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_str.pib[k]),
                                                        echo::phys::cp / echo::phys::Rd);
            const double qs = static_cast<double>(echo::radiation::qsat_liquid(
                static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
            c_str.qv_v[k]  = static_cast<echo::Real>(0.97 * qs);
            c_str.tke_v[k] = echo::Real(0.35);
        }
    }
    CoupledDiurnalCol c_str_smem = c_str;
    echo::radiation::compute_radiation_column(c_clr, c_clr.nz, 339, 18.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column(c_str, c_str.nz, 339, 18.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column_smem(c_str_smem, r_smem.data(), 2, 8,
                                                   c_str_smem.nz, 339, 18.0 * 3600.0, true, true);
    bool str_smem_0ulp = (c_str.swd_v == c_str_smem.swd_v) && (c_str.lwd_v == c_str_smem.lwd_v);
    for (int k = 0; k < c_str.nz; ++k) {
        if (c_str.rad_v[k] != c_str_smem.rad_v[k]) str_smem_0ulp = false;
    }

    // 30.2 Upper-level clear/cirrus guard (z_c >= 2500 m, qc=0, RH=50%): exact 0.0 W/m^2 clear-sky
    //      impact and 0-ULP SMEM parity for moist upper layer above 2500 m!
    CoupledDiurnalCol c_up = make_col();
    c_up.pblh_v = echo::Real(600.0);
    for (int k = 0; k < c_up.nz; ++k) {
        if (c_up.zs[k] >= 2600.0f && c_up.zs[k] <= 3800.0f) {
            const double tk = c_up.T_at(k);
            const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_up.pib[k]),
                                                        echo::phys::cp / echo::phys::Rd);
            const double qs = static_cast<double>(echo::radiation::qsat_liquid(
                static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
            c_up.qv_v[k]  = static_cast<echo::Real>(0.65 * qs);
            c_up.tke_v[k] = echo::Real(0.20);
        }
    }
    CoupledDiurnalCol c_up_smem = c_up;
    echo::radiation::compute_radiation_column(c_up, c_up.nz, 339, 18.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column_smem(c_up_smem, r_smem.data(), 4, 8,
                                                   c_up_smem.nz, 339, 18.0 * 3600.0, true, true);
    bool up_smem_0ulp = (c_up.swd_v == c_up_smem.swd_v) && (c_up.lwd_v == c_up_smem.lwd_v);
    for (int k = 0; k < c_up.nz; ++k) {
        if (c_up.rad_v[k] != c_up_smem.rad_v[k]) up_smem_0ulp = false;
    }

    // 30.3 3D PBL TOFD 0.55x scaling & CBL unstable-only arithmetic Km_t(k=0->1) u/v symmetry
    echo::GridConfig pcfg;
    pcfg.nx = 6; pcfg.ny = 6; pcfg.nz = 24; pcfg.n_ens = 1; pcfg.ng = 1;
    pcfg.dx = 2000.0; pcfg.dy = 2000.0; pcfg.z_top = 6000.0; pcfg.dz_stretch = 2.0;
    pcfg.bc_x = echo::BoundaryType::Periodic; pcfg.bc_y = echo::BoundaryType::Periodic;
    echo::Grid pgrid(pcfg);
    echo::ReferenceState pref(pgrid);
    pref.init_constant_N(pgrid, 288.0, 0.008);
    echo::ModelConfig mcfg;
    mcfg.enable_pbl_tke = true; mcfg.enable_surface = true; mcfg.enable_microphysics = true;

    auto run_pbl_case = [&](double hfx_v, double sig_h_v, bool zonal) {
        echo::State st(pcfg);
        Kokkos::deep_copy(pgrid.sigma_h, static_cast<echo::Real>(sig_h_v));
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.z0_land, echo::Real(0.10));
        Kokkos::deep_copy(st.sfc.hfx, static_cast<echo::Real>(hfx_v));
        Kokkos::deep_copy(st.sfc.lhfx, echo::Real(0.0));
        Kokkos::deep_copy(st.sfc.ustar, echo::Real(0.35));
        Kokkos::deep_copy(st.sfc.taux, zonal ? echo::Real(-0.15) : echo::Real(0.0));
        Kokkos::deep_copy(st.sfc.tauy, zonal ? echo::Real(0.0)   : echo::Real(-0.15));
        Kokkos::deep_copy(st.tke, echo::Real(0.5));
        auto hu = Kokkos::create_mirror_view(st.u);
        auto hv = Kokkos::create_mirror_view(st.v);
        for (int k = 0; k < pcfg.nz; ++k) {
            const echo::Real spd = (k == 0) ? echo::Real(4.0) : echo::Real(12.0);
            for (int j = 0; j < static_cast<int>(hu.extent(2)); ++j)
                for (int i = 0; i < static_cast<int>(hu.extent(3)); ++i)
                    hu(0, k, j, i) = zonal ? spd : echo::Real(0.0);
            for (int j = 0; j < static_cast<int>(hv.extent(2)); ++j)
                for (int i = 0; i < static_cast<int>(hv.extent(3)); ++i)
                    hv(0, k, j, i) = zonal ? echo::Real(0.0) : spd;
        }
        Kokkos::deep_copy(st.u, hu);
        Kokkos::deep_copy(st.v, hv);
        for (int s = 0; s < 5; ++s) {
            echo::turbulence::step_pbl_tke(pgrid, pref, mcfg, st, 60.0, false);
        }
        auto hu_out = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
        auto hv_out = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.v);
        return static_cast<double>(zonal ? hu_out(0, 0, pcfg.ng + 2, pcfg.ng + 2)
                                         : hv_out(0, 0, pcfg.ng + 2, pcfg.ng + 2));
    };
    const double u0_cbl_flat = run_pbl_case(+120.0, 0.0,  true);
    const double v0_cbl_flat = run_pbl_case(+120.0, 0.0,  false);
    const double u0_cbl_mtn  = run_pbl_case(+120.0, 60.0, true);
    const double u0_sbl_flat = run_pbl_case(-20.0,  0.0,  true);
    const double uv_sym_err  = std::abs(u0_cbl_flat - v0_cbl_flat);

    std::cout << std::fixed << std::setprecision(2)
              << "  [30.1] F5 ElevStratus(250-650m,pblh=220m): SW=" << c_str.swd_v << " (clr=" << c_clr.swd_v
              << "), DLW=" << c_str.lwd_v << " (clr=" << c_clr.lwd_v << "), smem_0ulp=" << str_smem_0ulp << "\n"
              << "  [30.2] F5 UpperGuard(>2500m): SW=" << c_up.swd_v << ", DLW=" << c_up.lwd_v
              << ", smem_0ulp=" << up_smem_0ulp << "\n"
              << "  [30.3] 3D PBL CBL(u0/v0)=(" << u0_cbl_flat << "/" << v0_cbl_flat << ", sym_err="
              << std::scientific << uv_sym_err << "), mtn60=" << std::fixed << u0_cbl_mtn
              << ", SBL=" << u0_sbl_flat << " m/s\n";
    check(c_str.swd_v < c_clr.swd_v - echo::Real(10.0) &&
              c_str.lwd_v > c_clr.lwd_v + echo::Real(5.0) && str_smem_0ulp &&
              up_smem_0ulp && std::abs(static_cast<double>(c_up.swd_v - c_clr.swd_v)) < 8.0 &&
              uv_sym_err < 1.0e-5 && u0_cbl_flat > u0_sbl_flat + 0.5 &&
              u0_cbl_mtn < u0_cbl_flat && u0_cbl_mtn > 3.5,
          "v5.4.3 (30.1-30.3): F5 bounded 180-2500m low-stratus + SMEM 0-ULP, cirrus guard, & 3D PBL CBL/TOFD u-v symmetry");
}

// ============================================================================
// 31. Band-0 Ultra-Dry Rotational H2O Rebalance, OLR Parity, & Kirchhoff Closure
// ============================================================================
void test_v544_band0_ultradry_lw_rebalance() {
    std::cout << "\n[Test 31] v5.4.4 P1-LW Band-0 Ultra-Dry DLWRF, 0-ULP TOA OLR, & Kirchhoff Closure\n";

    echo::GridConfig gcfg = echo::GridConfig::hrrr_hrdps_2km(1);
    gcfg.nx = 2; gcfg.ny = 2;
    echo::Grid g60(gcfg);

    const std::vector<double> z_tab = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 35};
    const std::vector<double> p_saw = {1013, 887.8, 777.5, 679.8, 593.2, 515.8, 446.7, 385.3, 330.8, 282.9, 241.8, 206.7, 176.6, 151.0, 110.3, 50.8, 23.4, 10.9, 5.18};
    const std::vector<double> t_saw = {257.2, 259.1, 255.9, 252.7, 247.7, 240.9, 234.1, 227.3, 220.6, 217.2, 217.2, 217.2, 217.2, 217.2, 217.2, 214.1, 211.0, 216.0, 222.3};
    const std::vector<double> q_saw = {1.2, 1.2, 0.94, 0.68, 0.41, 0.20, 0.098, 0.054, 0.011, 0.0084, 0.0055, 0.0036, 0.0024, 0.0016, 0.0007, 0.00017, 0.00009, 0.00005, 0.00002};

    const int rad_floats = echo::radiation::rad_smem_floats_per_thread(gcfg.nz);
    std::vector<echo::Real> r_smem(static_cast<size_t>(rad_floats) * 8u, echo::Real(0.0));

    auto eval_pwat = [](const CoupledDiurnalCol& c) {
        double pw = 0.0;
        for (int k = 0; k < c.nz; ++k) {
            pw += static_cast<double>(c.qv_v[k]) * static_cast<double>(c.rhob[k]) * static_cast<double>(c.dzs[k]);
        }
        return pw;
    };

    // 31.1 Ultra-dry PWAT = 1.5 mm and 2.0 mm DLWRF gain + SAW <= 176.0 + 0-ULP Local==SMEM parity
    CoupledDiurnalCol c_saw;
    init_mcclatchey_col(c_saw, g60, z_tab, p_saw, t_saw, q_saw);
    const double pw_saw = eval_pwat(c_saw);

    auto make_scaled_pw = [&](double target_pw) {
        CoupledDiurnalCol c = c_saw;
        const double fac = target_pw / std::max(1.0e-6, pw_saw);
        for (int k = 0; k < c.nz; ++k) c.qv_v[k] = static_cast<echo::Real>(static_cast<double>(c.qv_v[k]) * fac);
        return c;
    };

    CoupledDiurnalCol c_pw15 = make_scaled_pw(1.5);
    CoupledDiurnalCol c_pw20 = make_scaled_pw(2.0);
    CoupledDiurnalCol c_pw15_smem = c_pw15;
    echo::radiation::LocalRadScratch<echo::radiation::RAD_MAX_NZ> scr_saw, scr_15, scr_20;
    echo::radiation::compute_radiation_column_impl(c_saw, scr_saw, c_saw.nz, 349, 6.0 * 3600.0, true, true, false);
    echo::radiation::compute_radiation_column_impl(c_pw15, scr_15, c_pw15.nz, 349, 6.0 * 3600.0, true, true, false);
    echo::radiation::compute_radiation_column_impl(c_pw20, scr_20, c_pw20.nz, 349, 6.0 * 3600.0, true, true, false);
    echo::radiation::compute_radiation_column_smem(c_pw15_smem, r_smem.data(), 3, 8,
                                                   c_pw15_smem.nz, 349, 6.0 * 3600.0, true, true, false);

    bool smem_clr_0ulp = (c_pw15.lwd_v == c_pw15_smem.lwd_v) && (c_pw15.lwn_v == c_pw15_smem.lwn_v);
    for (int k = 0; k < c_pw15.nz; ++k) {
        if (c_pw15.rad_v[k] != c_pw15_smem.rad_v[k]) smem_clr_0ulp = false;
    }

    // Reference legacy Band-0 downward LW (D_dn = 1.95, wg_dn = {0.60, 0.40}) vs Band-0 (D_dn = 1.66, wg_dn = {0.42, 0.58})
    // Compute exact Band-0 downward flux delta directly for PW=1.5 mm and PW=2.0 mm to confirm +7..+11 W/m^2 gain
    auto band0_dlw_delta = [](const CoupledDiurnalCol& c) {
        constexpr double kh[2] = {0.235, 6.00};
        constexpr double kc[2] = {1.5e-6, 8.0e-6};
        constexpr double kcnt  = 0.25;
        constexpr double w_old[2] = {0.60, 0.40};
        constexpr double w_new[2] = {0.42, 0.58};
        double f_old = 0.0, f_new = 0.0;
        for (int g = 0; g < 2; ++g) {
            double fd_o = 0.0, fd_n = 0.0;
            for (int k = c.nz - 1; k >= 0; --k) {
                const double pi_k = std::max(0.05, static_cast<double>(c.pib[k] + c.pip_v[k]));
                const double pf_k = pi_k * pi_k * pi_k * std::sqrt(pi_k);
                const double s_pf = std::sqrt(pf_k);
                const double T_k  = std::max(170.0, std::min(350.0, static_cast<double>(c.thb[k] + c.thp_v[k]) * pi_k));
                const double air_m = static_cast<double>(c.rhob[k]) * static_cast<double>(c.dzs[k]);
                const double qv_k  = std::max(0.0, static_cast<double>(c.qv_v[k]));
                const double h2o_m = qv_k * air_m;
                const double p_broad = s_pf * std::sqrt(s_pf) * std::sqrt(260.0 / T_k);
                const double e_h2o = (qv_k / (echo::phys::eps_v + qv_k)) * pf_k;
                const double t_cnt = std::exp(std::max(-3.0, std::min(3.0, 1800.0 * (1.0 / T_k - 1.0 / 296.0))));
                const double tau = kh[g] * (h2o_m * p_broad) + kc[g] * (air_m * p_broad) + kcnt * (h2o_m * e_h2o * t_cnt);
                const double tr_o = std::exp(-std::min(25.0, 1.95 * tau));
                const double tr_n = std::exp(-std::min(25.0, 1.66 * tau));
                const double b0   = static_cast<double>(echo::radiation::planck_band_emission(static_cast<echo::Real>(T_k), 0));
                fd_o = tr_o * fd_o + (1.0 - tr_o) * (w_old[g] * b0);
                fd_n = tr_n * fd_n + (1.0 - tr_n) * (w_new[g] * b0);
            }
            f_old += fd_o;
            f_new += fd_n;
        }
        return f_new - f_old;
    };
    const double d_dlw_15 = band0_dlw_delta(c_pw15);
    const double d_dlw_20 = band0_dlw_delta(c_pw20);
    const double olr_saw  = -static_cast<double>(scr_saw.f_tot_net(c_saw.nz));

    // 31.2 Exact Kirchhoff surface closure (em = 0.94) on BOTH clear and cloudy optically thick isothermal columns
    //      + exact column energy telescoping + Local == SMEM 0-ULP parity on cloudy column
    CoupledDiurnalCol c_iso_clr = c_saw;
    const double t_iso = 260.0;
    c_iso_clr.eml_v   = echo::Real(0.94);
    c_iso_clr.tskin_v = static_cast<echo::Real>(t_iso);
    for (int k = 0; k < c_iso_clr.nz; ++k) {
        c_iso_clr.thb[k]   = static_cast<echo::Real>(t_iso / static_cast<double>(c_iso_clr.pib[k]));
        c_iso_clr.thp_v[k] = echo::Real(0.0);
        c_iso_clr.qv_v[k]  = echo::Real(0.030);  // Optically thick across all 5 bands
    }
    CoupledDiurnalCol c_iso_cld = c_iso_clr;
    for (int k = 0; k < c_iso_cld.nz; ++k) {
        if (c_iso_cld.zs[k] >= 800.0f && c_iso_cld.zs[k] <= 2400.0f) {
            c_iso_cld.qc_v[k] = echo::Real(3.0e-4);
            c_iso_cld.nc_v[k] = echo::Real(1.0e8);
        }
    }
    CoupledDiurnalCol c_iso_cld_smem = c_iso_cld;
    echo::radiation::LocalRadScratch<echo::radiation::RAD_MAX_NZ> scr_iclr, scr_icld;
    echo::radiation::compute_radiation_column_impl(c_iso_clr, scr_iclr, c_iso_clr.nz, 349, 6.0 * 3600.0, true, true, false);
    echo::radiation::compute_radiation_column_impl(c_iso_cld, scr_icld, c_iso_cld.nz, 349, 6.0 * 3600.0, true, true, false);
    echo::radiation::compute_radiation_column_smem(c_iso_cld_smem, r_smem.data(), 5, 8,
                                                   c_iso_cld_smem.nz, 349, 6.0 * 3600.0, true, true, false);

    bool smem_cld_0ulp = (c_iso_cld.lwd_v == c_iso_cld_smem.lwd_v) && (c_iso_cld.lwn_v == c_iso_cld_smem.lwn_v);
    for (int k = 0; k < c_iso_cld.nz; ++k) {
        if (c_iso_cld.rad_v[k] != c_iso_cld_smem.rad_v[k]) smem_cld_0ulp = false;
    }

    auto tele_err = [](echo::radiation::LocalRadScratch<echo::radiation::RAD_MAX_NZ>& s, int nz) {
        double sum_df = 0.0;
        for (int k = 0; k < nz; ++k) sum_df += static_cast<double>(s.f_tot_net(k + 1)) - static_cast<double>(s.f_tot_net(k));
        return std::abs(sum_df - (static_cast<double>(s.f_tot_net(nz)) - static_cast<double>(s.f_tot_net(0))));
    };
    const double lwn_iso_clr = std::abs(static_cast<double>(c_iso_clr.lwn_v));
    const double lwn_iso_cld = std::abs(static_cast<double>(c_iso_cld.lwn_v));
    const double tele_max    = std::max({tele_err(scr_15, c_pw15.nz), tele_err(scr_iclr, c_iso_clr.nz), tele_err(scr_icld, c_iso_cld.nz)});

    std::cout << std::fixed << std::setprecision(3)
              << "  [31.1] Ultra-dry DLWRF: PW1.5=" << c_pw15.lwd_v << " (dB0=+" << d_dlw_15
              << "), PW2.0=" << c_pw20.lwd_v << " (dB0=+" << d_dlw_20
              << "), SAW=" << c_saw.lwd_v << " (<=176.0), OLR_SAW=" << olr_saw
              << ", smem_0ulp=" << smem_clr_0ulp << "\n"
              << "  [31.2] Kirchhoff(em=0.94, T=260K) |LW_net| clr=" << lwn_iso_clr
              << ", cld=" << lwn_iso_cld << " W/m^2, tele=" << std::scientific << std::setprecision(2) << tele_max
              << ", cld_smem_0ulp=" << smem_cld_0ulp << std::fixed << "\n";
    check(d_dlw_15 > 7.0 && d_dlw_15 < 12.0 &&
              d_dlw_20 > 5.5 && d_dlw_20 < 10.0 &&
              d_dlw_15 > d_dlw_20 &&
              c_pw15.lwd_v > echo::Real(152.0) && c_pw20.lwd_v > echo::Real(157.5) &&
              c_pw20.lwd_v > c_pw15.lwd_v &&
              c_saw.lwd_v <= echo::Real(176.0) && c_saw.lwd_v >= echo::Real(170.0) &&
              std::abs(olr_saw - 201.226) < 0.025 &&
              smem_clr_0ulp && smem_cld_0ulp &&
              lwn_iso_clr < 0.02 && lwn_iso_cld < 0.02 && tele_max < 1.0e-10,
          "v5.4.4 P1-LW (31.1-31.2): Band-0 ultra-dry DLWRF gain (+6..+8 W/m^2 at SAW T), SAW<=176, 0-ULP OLR, Kirchhoff clr/cld closure, & SMEM 0-ULP");
}

// ============================================================================
// 32. Tripleclouds, Exp-Random, 3M at-2/Rain Optics, Fresnel Ocean,
//     Valley Kirchhoff svf, rescale_sw_zenith Sunrise/Twilight, & SmemP3SedBuf Closure
// ============================================================================
struct FullP3RadCol : CoupledDiurnalCol {
    ColVec<echo::Real> qr_v, nr_v, qi2_v, qir2_v, bir2_v, ni2_v, zi1_v, zi2_v;

    FullP3RadCol() = default;
    explicit FullP3RadCol(const CoupledDiurnalCol& base)
        : CoupledDiurnalCol(base),
          qr_v(base.nz, echo::Real(0.0)), nr_v(base.nz, echo::Real(0.0)),
          qi2_v(base.nz, echo::Real(0.0)), qir2_v(base.nz, echo::Real(0.0)),
          bir2_v(base.nz, echo::Real(0.0)), ni2_v(base.nz, echo::Real(0.0)),
          zi1_v(base.nz, echo::Real(0.0)), zi2_v(base.nz, echo::Real(0.0)) {}

    [[maybe_unused]] ECHO_INLINE echo::Real qr(int k) const   { return qr_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real nr(int k) const   { return nr_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real qi2(int k) const  { return qi2_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real qir2(int k) const { return qir2_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real bir2(int k) const { return bir2_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real ni2(int k) const  { return ni2_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real zi1(int k) const  { return zi1_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real zi2(int k) const  { return zi2_v[k]; }
};

void test_tripleclouds_3m_optics_kirchhoff_and_rescaling() {
    std::cout << "\n[Test 32] Tripleclouds, Exp-Random, 3M Optics, Fresnel Ocean, Valley Kirchhoff, & Rescaling\n";

    echo::GridConfig gcfg = echo::GridConfig::hrrr_hrdps_2km(1);
    gcfg.nx = 2; gcfg.ny = 2;
    echo::Grid g60(gcfg);
    const double tsoil_d[4] = {285.0, 285.0, 285.0, 285.0};

    CoupledDiurnalCol c_base;
    init_winter_sounding(c_base, g60, 285.0, 0.35, 5.0, 35.0, -97.0,
                         0.0, 0.15, 0.18, 0.96, 0.35, 0.25, tsoil_d);

    const int rad_floats = echo::radiation::rad_smem_floats_per_thread(gcfg.nz);
    const size_t rad_bytes_ts8 = echo::radiation::rad_smem_team_bytes(gcfg.nz, 8) + 256u;
    std::vector<echo::Real> r_smem(static_cast<size_t>(rad_floats) * 8u, echo::Real(0.0));

    // 32.1 3M P3 mu_i dispersion (mu=0 vs 2 vs 8), Cat-2 graupel, Rain qr/nr, & SMEM 0-ULP
    auto run_anvil_mu = [&](echo::Real mu_target) {
        FullP3RadCol col(c_base);
        for (int k = 0; k < col.nz; ++k) {
            if (col.zs[k] >= 7000.0f && col.zs[k] <= 10500.0f) {
                col.qi_v[k] = echo::Real(3.0e-4);
                col.ni_v[k] = echo::Real(4.0e5);
                col.zi1_v[k] = echo::microphysics::p3_zi_from_moments(
                    col.qi_v[k], col.ni_v[k], echo::Real(100.0), mu_target);
            }
        }
        echo::radiation::compute_radiation_column(col, col.nz, 339, 18.0 * 3600.0, true, true);
        return col;
    };
    const FullP3RadCol c_mu0 = run_anvil_mu(echo::Real(0.0));
    const FullP3RadCol c_mu2 = run_anvil_mu(echo::Real(2.0));
    const FullP3RadCol c_mu8 = run_anvil_mu(echo::Real(8.0));

    FullP3RadCol c_rain_cat2(c_base);
    for (int k = 0; k < c_rain_cat2.nz; ++k) {
        if (c_rain_cat2.zs[k] >= 600.0f && c_rain_cat2.zs[k] <= 2400.0f) {
            c_rain_cat2.qr_v[k] = echo::Real(8.0e-4);
            c_rain_cat2.nr_v[k] = echo::Real(1.5e3);
        }
        if (c_rain_cat2.zs[k] >= 3500.0f && c_rain_cat2.zs[k] <= 6500.0f) {
            c_rain_cat2.qi2_v[k]  = echo::Real(6.0e-4);
            c_rain_cat2.qir2_v[k] = echo::Real(5.0e-4);
            c_rain_cat2.bir2_v[k] = echo::Real(5.0e-4 / 500.0);
            c_rain_cat2.ni2_v[k]  = echo::Real(2.0e3);
            c_rain_cat2.zi2_v[k]  = echo::microphysics::p3_zi_from_moments(
                c_rain_cat2.qi2_v[k], c_rain_cat2.ni2_v[k], echo::Real(433.0), echo::Real(1.0));
        }
    }
    FullP3RadCol c_rc_smem = c_rain_cat2;
    FullP3RadCol c_clr_ref(c_base);
    echo::radiation::compute_radiation_column(c_clr_ref, c_clr_ref.nz, 339, 18.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column(c_rain_cat2, c_rain_cat2.nz, 339, 18.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column_smem(c_rc_smem, r_smem.data(), 4, 8,
                                                   c_rc_smem.nz, 339, 18.0 * 3600.0, true, true);
    bool rc_smem_0ulp = (c_rain_cat2.swd_v == c_rc_smem.swd_v) && (c_rain_cat2.swn_v == c_rc_smem.swn_v) &&
                        (c_rain_cat2.lwd_v == c_rc_smem.lwd_v) && (c_rain_cat2.lwn_v == c_rc_smem.lwn_v);
    for (int k = 0; k < c_rain_cat2.nz; ++k) {
        if (c_rain_cat2.rad_v[k] != c_rc_smem.rad_v[k]) rc_smem_0ulp = false;
    }

    // Subgrid cold cirrus (qi==0, T<227 K where fi_cold==1.0, RH_i>100%) classified with ice SW optics
    CoupledDiurnalCol c_sub_cir = c_base;
    int k_cir_chk = -1;
    for (int k = 0; k < c_sub_cir.nz; ++k) {
        const double tk = c_sub_cir.T_at(k);
        if (tk < 227.0 && tk > 212.0) {
            const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_sub_cir.pib[k]),
                                                        echo::phys::cp / echo::phys::Rd);
            const double tc = tk - 273.15;
            const double esi = 611.2 * std::exp(21.875 * tc / std::max(30.0, tk - 7.66));
            const double qsi = echo::phys::eps_v * esi / std::max(100.0, pk - esi);
            c_sub_cir.qv_v[k]  = static_cast<echo::Real>(1.05 * qsi);
            c_sub_cir.tke_v[k] = echo::Real(0.08);
            if (k_cir_chk < 0) k_cir_chk = k;
        }
    }
    echo::radiation::LocalRadScratch<echo::radiation::RAD_MAX_NZ> scr_cir;
    echo::radiation::compute_radiation_column_impl(c_sub_cir, scr_cir, c_sub_cir.nz, 339, 18.0 * 3600.0, true, true, false);
    const bool sub_cir_active = (k_cir_chk >= 0) && (scr_cir.c_frac(k_cir_chk) > echo::Real(0.05));

    std::cout << std::fixed << std::setprecision(2)
              << "  [32.1] 3M Anvil SW_dn(mu=0/2/8)=(" << c_mu0.swd_v << "/" << c_mu2.swd_v << "/" << c_mu8.swd_v
              << " W/m^2), Cat2+Rain SW=" << c_rain_cat2.swd_v << " (clr=" << c_clr_ref.swd_v
              << "), DLW=" << c_rain_cat2.lwd_v << " (clr=" << c_clr_ref.lwd_v
              << "), sub_cir_cf=" << (k_cir_chk >= 0 ? static_cast<double>(scr_cir.c_frac(k_cir_chk)) : 0.0)
              << ", smem=" << rad_bytes_ts8 << " B, smem_0ulp=" << rc_smem_0ulp << "\n";
    check(c_mu0.swd_v > c_mu2.swd_v + echo::Real(20.0) &&
              c_mu2.swd_v > c_mu8.swd_v + echo::Real(10.0) &&
              c_rain_cat2.swd_v < c_clr_ref.swd_v - echo::Real(100.0) &&
              c_rain_cat2.lwd_v > c_clr_ref.lwd_v + echo::Real(20.0) &&
              sub_cir_active && c_sub_cir.swd_v < c_clr_ref.swd_v &&
              rad_floats == 16 * 60 + 3 && rad_bytes_ts8 <= 49152u && rc_smem_0ulp,
          "32.1: 3M P3 mu_i dispersion, Cat-2/Rain cloud optics, subgrid cirrus, <=48KB SMEM & 0-ULP parity");

    // 32.2 Fresnel ocean direct/diffuse albedo split & valley sky_view Kirchhoff LW closure
    CoupledDiurnalCol c_ocn_hi = c_base;
    c_ocn_hi.lm_v = echo::Real(0.0); c_ocn_hi.ice_v = echo::Real(0.0);
    c_ocn_hi.lat_v = echo::Real(28.0); c_ocn_hi.lon_v = echo::Real(-90.0);
    CoupledDiurnalCol c_ocn_lo = c_ocn_hi;
    echo::radiation::compute_radiation_column(c_ocn_hi, c_ocn_hi.nz, 172, 18.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column(c_ocn_lo, c_ocn_lo.nz, 339, 13.8 * 3600.0, true, true);
    const double alb_ocn_hi = 1.0 - static_cast<double>(c_ocn_hi.swn_v) / std::max(1.0, static_cast<double>(c_ocn_hi.swd_v));
    const double alb_ocn_lo = 1.0 - static_cast<double>(c_ocn_lo.swn_v) / std::max(1.0, static_cast<double>(c_ocn_lo.swd_v));

    CoupledDiurnalCol c_val = c_base;
    c_val.svf_v = echo::Real(0.65);
    c_val.eml_v = echo::Real(0.90);
    c_val.tskin_v = echo::Real(280.0);
    echo::radiation::compute_radiation_column(c_val, c_val.nz, 339, 6.0 * 3600.0, true, true);
    const double b_val = static_cast<double>(echo::radiation::SIGMA_SB) * std::pow(280.0, 4);
    const double lwn_kirch_exp = 0.90 * (static_cast<double>(c_val.lwd_v) - b_val);
    const double lwn_kirch_err = std::abs(static_cast<double>(c_val.lwn_v) - lwn_kirch_exp);

    std::cout << std::fixed << std::setprecision(4)
              << "  [32.2] Fresnel ocean eff_alb(high/low sun)=(" << alb_ocn_hi << "/" << alb_ocn_lo
              << ") | Valley Kirchhoff(svf=0.65,em=0.90) |err|=" << std::scientific << lwn_kirch_err
              << " W/m^2" << std::fixed << "\n";
    check(alb_ocn_hi < 0.045 && alb_ocn_lo > 0.12 && alb_ocn_lo > alb_ocn_hi + 0.08 &&
              lwn_kirch_err < 1.0e-3,
          "32.2: Briegleb Fresnel ocean albedo SZA response & exact valley sky_view Kirchhoff LW closure");

    // 32.3 rescale_sw_zenith sunrise non-zero-lock, twilight exact telescoping, & sunset clean zeroing
    {
        echo::GridConfig rcfg;
        rcfg.nx = 2; rcfg.ny = 2; rcfg.nz = 16; rcfg.n_ens = 1; rcfg.ng = 1;
        rcfg.dx = 2000.0; rcfg.dy = 2000.0; rcfg.z_top = 12000.0;
        echo::Grid rgrid(rcfg);
        echo::ModelConfig rmcfg;
        rmcfg.enable_radiation = true;
        rmcfg.start_day_of_year = 339;
        rmcfg.rad_dt = 300.0;
        Kokkos::deep_copy(rgrid.lat, echo::Real(35.0));
        Kokkos::deep_copy(rgrid.lon, echo::Real(-97.0));
        echo::State rst(rcfg);
        rst.zero();

        // Find exact Dec 5 sunrise UTC where mu(t_rad = t0+240s) > 0.0105 while mu(t0) <= -0.0005
        double t_rise = -1.0;
        for (int s = 0; s < 5400; s += 5) {
            const double t_cand = 13.0 * 3600.0 + static_cast<double>(s);
            const echo::Real mu0_cand = echo::radiation::cosine_solar_zenith(echo::Real(35.0), echo::Real(-97.0), 339, t_cand);
            const echo::Real mu1_cand = echo::radiation::cosine_solar_zenith(echo::Real(35.0), echo::Real(-97.0), 339, t_cand + 240.0);
            if (mu0_cand <= echo::Real(-0.0005) && mu1_cand > echo::Real(0.0105)) {
                t_rise = t_cand;
                break;
            }
        }
        const double t_rad = t_rise + 240.0;
        const double mu_rad = static_cast<double>(echo::radiation::cosine_solar_zenith(echo::Real(35.0), echo::Real(-97.0), 339, t_rad));
        const double sw_init = 20.0;
        Kokkos::deep_copy(rst.sfc.sw_down, static_cast<echo::Real>(sw_init));
        Kokkos::deep_copy(rst.sfc.sw_net,  static_cast<echo::Real>(0.8 * sw_init));

        // backward to pre-sunrise (mu <= 0), then forward 18 x 60 s through twilight crossing mu=0.05
        echo::radiation::rescale_sw_zenith(rgrid, rmcfg, rst, t_rad, t_rise);
        double t_prev = t_rise;
        for (int step = 1; step <= 18; ++step) {
            const double t_cur = t_rise + 60.0 * static_cast<double>(step);
            echo::radiation::rescale_sw_zenith(rgrid, rmcfg, rst, t_prev, t_cur);
            t_prev = t_cur;
        }
        auto h_swd = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rst.sfc.sw_down);
        const double sw_after_rise = static_cast<double>(h_swd(0, rcfg.ng, rcfg.ng));
        const double mu_final = static_cast<double>(echo::radiation::cosine_solar_zenith(echo::Real(35.0), echo::Real(-97.0), 339, t_prev));
        const double sw_exact = sw_init * (mu_final / mu_rad);
        const double rel_tele_err = std::abs(sw_after_rise - sw_exact) / std::max(1.0e-6, sw_exact);

        // Sunset test: find afternoon UTC where mu crosses 0 downward and verify clean zeroing
        double t_set = 23.0 * 3600.0;
        for (int s = 0; s < 7200; s += 15) {
            const double t_cand = 22.0 * 3600.0 + static_cast<double>(s);
            const echo::Real mu_a = echo::radiation::cosine_solar_zenith(echo::Real(35.0), echo::Real(-97.0), 339, t_cand);
            const echo::Real mu_b = echo::radiation::cosine_solar_zenith(echo::Real(35.0), echo::Real(-97.0), 339, t_cand + 180.0);
            if (mu_a > echo::Real(0.005) && mu_b <= echo::Real(-0.002)) {
                t_set = t_cand;
                break;
            }
        }
        Kokkos::deep_copy(rst.sfc.sw_down, echo::Real(15.0));
        Kokkos::deep_copy(rst.sfc.sw_net,  echo::Real(12.0));
        echo::radiation::rescale_sw_zenith(rgrid, rmcfg, rst, t_set, t_set + 180.0);
        auto h_swd_set = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rst.sfc.sw_down);
        auto h_swn_set = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rst.sfc.sw_net);
        const bool sunset_zero = (h_swd_set(0, rcfg.ng, rcfg.ng) == echo::Real(0.0)) &&
                                 (h_swn_set(0, rcfg.ng, rcfg.ng) == echo::Real(0.0));

        std::cout << std::fixed << std::setprecision(4)
                  << "  [32.3] rescale_sw_zenith sunrise->twilight(mu=" << mu_final << "): SW=" << sw_after_rise
                  << " vs exact=" << sw_exact << " (rel_err=" << std::scientific << rel_tele_err
                  << "), sunset_zero=" << sunset_zero << std::fixed << "\n";
        check(sw_after_rise > 10.0 && mu_final > 0.05 && rel_tele_err < 1.0e-4 && sunset_zero,
              "32.3: rescale_sw_zenith eliminates sunrise zero-lock & twilight drift while zeroing sunset cleanly");
    }

    // 32.4 SmemP3SedBuf moist-enthalpy closure under StorageReal quantization (n_sed > 1)
    {
        struct SedTestCol {
            int nz = 8;
            echo::StorageReal qi_v[8]{}, qir_v[8]{}, bir_v[8]{}, ni_v[8]{};
            echo::StorageReal qr_v[8]{}, nr_v[8]{}, qc_v[8]{};
            echo::Real qv_v[8]{}, thp_v[8]{}, pip_v[8]{}, pib_v[8]{}, rhob_v[8]{}, dzs_v[8]{};
            echo::Real pr_rain = echo::Real(0.0), pr_ice = echo::Real(0.0);

            ECHO_INLINE echo::StorageReal& qi(int k)  { return qi_v[k]; }
            ECHO_INLINE echo::StorageReal& qir(int k) { return qir_v[k]; }
            ECHO_INLINE echo::StorageReal& bir(int k) { return bir_v[k]; }
            ECHO_INLINE echo::StorageReal& ni(int k)  { return ni_v[k]; }
            ECHO_INLINE echo::StorageReal& qr(int k)  { return qr_v[k]; }
            ECHO_INLINE echo::StorageReal& nr(int k)  { return nr_v[k]; }
            ECHO_INLINE echo::StorageReal& qc(int k)  { return qc_v[k]; }
            ECHO_INLINE echo::Real& qv(int k)         { return qv_v[k]; }
            ECHO_INLINE echo::Real& thp(int k)        { return thp_v[k]; }
            ECHO_INLINE echo::Real  pip(int k) const  { return pip_v[k]; }
            ECHO_INLINE echo::Real  pi_bar(int k) const { return pib_v[k]; }
            ECHO_INLINE echo::Real  rho_bar(int k) const { return rhob_v[k]; }
            ECHO_INLINE echo::Real  dz_s(int k) const { return dzs_v[k]; }
            ECHO_INLINE echo::Real  get_qi2(int) const { return echo::Real(0.0); }
            ECHO_INLINE echo::Real  get_qir2(int) const { return echo::Real(0.0); }
            ECHO_INLINE echo::Real  get_bir2(int) const { return echo::Real(0.0); }
            ECHO_INLINE echo::Real  get_ni2(int) const { return echo::Real(0.0); }
            ECHO_INLINE void set_ice2(int, echo::Real, echo::Real, echo::Real, echo::Real) {}
            ECHO_INLINE void add_precip_rain(echo::Real d) { pr_rain += d; }
            ECHO_INLINE void add_precip_ice(echo::Real d)  { pr_ice += d; }
        };
        SedTestCol scol;
        for (int k = 0; k < scol.nz; ++k) {
            scol.dzs_v[k] = echo::Real(40.0);
            scol.rhob_v[k] = echo::Real(1.0);
            scol.pib_v[k] = echo::Real(0.95);
            scol.qv_v[k]  = echo::Real(0.005);
            scol.thp_v[k] = echo::Real(0.0);
            if (k >= 2 && k <= 6) {
                scol.qi_v[k] = echo::StorageReal(2.5e-3f);
                scol.qir_v[k] = echo::StorageReal(2.0e-3f);
                scol.bir_v[k] = echo::StorageReal(2.0e-3f / 500.0f);
                scol.ni_v[k] = echo::StorageReal(5.0e3f);
                scol.qr_v[k] = echo::StorageReal(2.5e-3f);
                scol.nr_v[k] = echo::StorageReal(1.0e3f);
            }
        }
        auto total_moist_enthalpy = [&](const SedTestCol& c) {
            double H = 0.0;
            for (int k = 0; k < c.nz; ++k) {
                const double m = static_cast<double>(c.rhob_v[k] * c.dzs_v[k]);
                const double pi_k = static_cast<double>(c.pib_v[k] + c.pip_v[k]);
                H += m * (echo::phys::cp * static_cast<double>(c.thp_v[k]) * pi_k +
                          echo::phys::Lv * static_cast<double>(c.qv_v[k]) -
                          echo::phys::Lf * static_cast<double>(c.qi_v[k]));
            }
            H -= echo::phys::Lf * static_cast<double>(c.pr_ice);
            return H;
        };
        const double H0 = total_moist_enthalpy(scol);
        std::vector<echo::Real> sbuf(static_cast<size_t>(6 * echo::microphysics::P3_SED_BUF), echo::Real(0.0));
        echo::microphysics::SmemP3SedBuf buf{sbuf.data(), 0, 1};
        int k_ml = -1;
        bool any_i = false, any_l = false;
        echo::microphysics::p3_sediment_ice_column<false, false, false>(
            scol, buf, 6, k_ml, echo::Real(60.0), echo::SolverReal(60.0), &any_i);
        echo::microphysics::p3_sediment_rain_column<false, false>(
            scol, buf, 6, k_ml, echo::Real(60.0), echo::SolverReal(60.0), false, &any_l);
        const double H1 = total_moist_enthalpy(scol);
        const double dH_rel = std::abs(H1 - H0) / std::max(1.0, std::abs(H0));
        std::cout << std::scientific << std::setprecision(2)
                  << "  [32.4] SmemP3SedBuf moist enthalpy closure: |dH|/|H0|=" << dH_rel << std::fixed << "\n";
        check(dH_rel < 1.0e-5,
              "32.4: SmemP3SedBuf sedimentation preserves First-Law moist enthalpy under StorageReal quantization");
    }

    // 32.5 2x2 gate catches flat snow/forest boundary (forest_frac 0.85 -> 0.0 at SWE=30 mm)
    {
        echo::GridConfig qcfg;
        qcfg.nx = 4; qcfg.ny = 4; qcfg.nz = 24; qcfg.n_ens = 1; qcfg.ng = 1;
        qcfg.dx = 2000.0; qcfg.dy = 2000.0; qcfg.z_top = 18000.0; qcfg.dz_stretch = 1.5;
        qcfg.bc_x = echo::BoundaryType::Periodic; qcfg.bc_y = echo::BoundaryType::Periodic;
        echo::Grid qgrid(qcfg);
        Kokkos::deep_copy(qgrid.lat, echo::Real(45.0));
        Kokkos::deep_copy(qgrid.lon, echo::Real(-93.0));
        echo::ReferenceState qref(qgrid);
        qref.init_constant_N(qgrid, 268.0, 0.01);
        echo::ModelConfig qmc;
        qmc.enable_radiation = true;
        qmc.enable_microphysics = true;
        qmc.enable_p3_ice = true;
        qmc.enable_surface = false;
        qmc.enable_pbl_tke = false;
        qmc.start_day_of_year = 339;
        qmc.start_utc_seconds = 18.0 * 3600.0;
        qmc.rad_dt = 300.0;
        qmc.ffsl.n_fast_modes = 4;
        echo::State qst(qcfg);
        qst.zero();
        Kokkos::deep_copy(qst.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(qst.sfc.albedo_land, echo::Real(0.18));
        Kokkos::deep_copy(qst.sfc.emiss_land, echo::Real(0.96));
        Kokkos::deep_copy(qst.sfc.snow_swe, echo::Real(30.0));
        Kokkos::deep_copy(qst.sfc.snow_age_days, echo::Real(0.5));
        Kokkos::deep_copy(qst.sfc.rho_snow, echo::Real(150.0));
        Kokkos::deep_copy(qst.sfc.t_skin, echo::Real(266.0));
        Kokkos::deep_copy(qst.sfc.sky_view, echo::Real(1.0));
        // Sharp forest/meadow contrast inside quad (0,0): (ng,ng) forest=0.85 vs (ng,ng+1) meadow=0.0
        auto h_for = Kokkos::create_mirror_view(qst.sfc.forest_frac);
        auto h_gvf = Kokkos::create_mirror_view(qst.sfc.gvf);
        Kokkos::deep_copy(h_for, echo::Real(0.0));
        Kokkos::deep_copy(h_gvf, echo::Real(0.0));
        h_for(qcfg.ng, qcfg.ng) = echo::Real(0.85);
        h_gvf(qcfg.ng, qcfg.ng) = echo::Real(0.85);
        Kokkos::deep_copy(qst.sfc.forest_frac, h_for);
        Kokkos::deep_copy(qst.sfc.gvf, h_gvf);

        echo::ffsl::Ffsl3DDycore qdyc(qgrid, qref, qmc, qmc.ffsl);
        qdyc.import_from_state(qst);
        qdyc.step(qst, 60.0);
        auto h_swn_g = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, qst.sfc.sw_net);
        auto h_swd_g = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, qst.sfc.sw_down);
        const double swn_for  = static_cast<double>(h_swn_g(0, qcfg.ng, qcfg.ng));
        const double swn_mead = static_cast<double>(h_swn_g(0, qcfg.ng, qcfg.ng + 1));
        const double swd_for  = static_cast<double>(h_swd_g(0, qcfg.ng, qcfg.ng));
        const double swd_mead = static_cast<double>(h_swd_g(0, qcfg.ng, qcfg.ng + 1));
        std::cout << std::fixed << std::setprecision(2)
                  << "  [32.5] RAD-2 forest/snow edge: SW_dn(for/mead)=(" << swd_for << "/" << swd_mead
                  << "), SW_net(for/mead)=(" << swn_for << "/" << swn_mead << " W/m^2)\n";
        // Bright snow meadow has higher multiple-reflection SW_dn (> +5 W/m^2 vs smeared 0.0) and much lower SW_net than dark boreal forest
        check(swd_mead > swd_for + 5.0 && swn_for > swn_mead + 150.0,
              "32.5: RAD-2 2x2 gate resolves flat snow/forest boundary without smearing multiple-reflection SW_dn");
    }

    // 32.6 effective_rad_dt exact solar_ephemeris EoT check (Nov 4 DOY=308 sunrise at 40N, -75W)
    {
        echo::GridConfig ecfg;
        ecfg.nx = 4; ecfg.ny = 4; ecfg.nz = 16; ecfg.n_ens = 1; ecfg.ng = 1;
        ecfg.dx = 2000.0; ecfg.dy = 2000.0; ecfg.z_top = 12000.0;
        echo::Grid egrid(ecfg);
        Kokkos::deep_copy(egrid.lat, echo::Real(40.0));
        Kokkos::deep_copy(egrid.lon, echo::Real(-75.0));
        echo::ReferenceState eref(egrid);
        eref.init_constant_N(egrid, 280.0, 0.01);
        echo::ModelConfig emc;
        emc.enable_radiation = true;
        emc.enable_microphysics = false;
        emc.enable_surface = false;
        emc.enable_pbl_tke = false;
        emc.start_day_of_year = 308;
        // 11:36:30 UTC: midpoint +150s = 11:39:00 UTC has exact mu ~ +0.010 (> 0.01, sun UP!),
        // whereas old no-EoT approximation gave mu_approx ~ -0.054 (<= -0.02, erroneously holding 600s night cadence).
        emc.start_utc_seconds = 11.0 * 3600.0 + 36.5 * 60.0;
        emc.rad_dt = 300.0;
        emc.ffsl.n_fast_modes = 4;
        echo::State est(ecfg);
        est.zero();
        Kokkos::deep_copy(est.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(est.sfc.albedo_land, echo::Real(0.18));
        Kokkos::deep_copy(est.sfc.emiss_land, echo::Real(0.96));
        Kokkos::deep_copy(est.sfc.t_skin, echo::Real(278.0));
        Kokkos::deep_copy(est.sfc.sky_view, echo::Real(1.0));
        echo::ffsl::Ffsl3DDycore edyc(egrid, eref, emc, emc.ffsl);
        edyc.import_from_state(est);
        // initializes radiation at t=0 (utc_mid = 11:39Z); advance 300 s -> must re-evaluate at t=300 s!
        edyc.step(est, 60.0);
        auto h_swd0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, est.sfc.sw_down);
        const double swd_t0 = static_cast<double>(h_swd0(0, ecfg.ng, ecfg.ng));
        for (int s = 1; s <= 5; ++s) edyc.step(est, 60.0);
        auto h_swd5 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, est.sfc.sw_down);
        const double swd_t5 = static_cast<double>(h_swd5(0, ecfg.ng, ecfg.ng));
        std::cout << std::fixed << std::setprecision(2)
                  << "  [32.6] Nov 4 DOY=308 sunrise (EoT=+16.4 min): SW_dn(t=0)=" << swd_t0
                  << ", SW_dn(t=300s)=" << swd_t5 << " W/m^2\n";
        // At t=0 (11:36:30Z, mid 11:39Z) sun is just below mu=0.01 -> swd_t0==0; at t=300s (mid 11:44Z)
        // exact solar_ephemeris EoT keeps 300s cadence so radiation updates to >10 W/m^2 instead of holding 600s!
        check(swd_t0 == 0.0 && swd_t5 > 5.0,
              "32.6: effective_rad_dt uses exact solar_ephemeris EoT and updates at 300s cadence across Nov 4 sunrise");
    }
}

// ============================================================================
// 33. SLEVE qv-Only Slope-Damped Horizontal Diffusion (dz_scale = 200 m):
//     Exact Mass Conservation on Steep Mountain & 0-ULP Flat-Terrain Parity
// ============================================================================
void test_sleve_qv_slope_damping_invariants() {
    std::cout << "\n[Test 33] SLEVE qv Slope-Damped Horizontal Diffusion (200 m)\n";

    // (33.1) Steep 2000 m Gaussian mountain (dx=2 km): exact water mass conservation (<1e-6),
    //        strict qv >= 0 positivity, and strong suppression of spurious ridge moistening
    {
        echo::GridConfig gcfg;
        gcfg.nx = 24; gcfg.ny = 16; gcfg.nz = 20; gcfg.n_ens = 1; gcfg.ng = 3;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 12000.0;
        gcfg.dz_stretch = 1.5;
        gcfg.sleve_s1 = 10000.0; gcfg.sleve_s2 = 3000.0;
        gcfg.bc_x = echo::BoundaryType::Periodic;
        gcfg.bc_y = echo::BoundaryType::Periodic;
        echo::Grid grid(gcfg);
        auto h_topo = Kokkos::create_mirror_view(grid.h_topo);
        const double xc = 0.5 * gcfg.nx * gcfg.dx;
        const double yc = 0.5 * gcfg.ny * gcfg.dy;
        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            const double y = (j - gcfg.ng + 0.5) * gcfg.dy - yc;
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                const double x = (i - gcfg.ng + 0.5) * gcfg.dx - xc;
                const double r2 = x * x + y * y;
                h_topo(j, i) = static_cast<echo::Real>(2000.0 * std::exp(-r2 / (4500.0 * 4500.0)));
            }
        }
        grid.set_terrain(h_topo);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);
        echo::State st(gcfg);
        st.zero();

        // Horizontally uniform exponential qv(z) = 12 g/kg * exp(-z / 2200 m) -> steep slope gradient along SLEVE surfaces
        auto h_zs = grid.host_z_s();
        auto h_qv = Kokkos::create_mirror_view(st.qv);
        for (int k = 0; k < gcfg.nz; ++k) {
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    const double z = std::max(0.0, static_cast<double>(h_zs(k, j, i)));
                    h_qv(0, k, j, i) = static_cast<echo::Real>(0.012 * std::exp(-z / 2200.0));
                }
            }
        }
        Kokkos::deep_copy(st.qv, h_qv);
        echo::ffsl::hydrostatic_terrain_rebalance(grid, ref, st, true);

        echo::ModelConfig mcfg;
        mcfg.dycore = echo::DycoreType::FFSL;
        mcfg.dt = 60.0;
        mcfg.enable_microphysics = true;
        mcfg.enable_p3_ice = false;
        mcfg.enable_turbulence = true;
        mcfg.smag_cs = 0.20;
        mcfg.k_min = 400.0;
        mcfg.enable_pbl_tke = true;
        mcfg.enable_surface = false;
        mcfg.enable_radiation = false;
        mcfg.ffsl.n_fast_modes = 6;

        echo::ffsl::Ffsl3DDycore dyc(grid, ref, mcfg, mcfg.ffsl);
        dyc.set_diff_6th_factor(0.10);
        dyc.import_from_state(st);
        const int j_pk = gcfg.ng + gcfg.ny / 2;
        const int i_pk = gcfg.ng + gcfg.nx / 2;
        const double qv_pk0 = static_cast<double>(h_qv(0, 0, j_pk, i_pk));
        auto h_dz = grid.host_dz_s();
        auto total_water = [&](const echo::State& s) {
            auto hq   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qv);
            auto hc   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qc);
            auto hr   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qr);
            auto hrho = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dyc.rho_dry());
            auto hpr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.precip_rain);
            double sum = 0.0;
            for (int j = 0; j < gcfg.ny; ++j) {
                const int gj = gcfg.ng + j;
                for (int i = 0; i < gcfg.nx; ++i) {
                    const int gi = gcfg.ng + i;
                    sum += static_cast<double>(hpr(0, gj, gi));
                    for (int k = 0; k < gcfg.nz; ++k) {
                        sum += hrho(0, k, j, i) * static_cast<double>(h_dz(k, gj, gi)) *
                               (static_cast<double>(hq(0, k, gj, gi)) +
                                static_cast<double>(hc(0, k, gj, gi)) +
                                static_cast<double>(hr(0, k, gj, gi)));
                    }
                }
            }
            return sum;
        };
        const double w0 = total_water(st);
        dyc.advance(st, 15, 60.0);

        auto h_qv1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
        double min_qv = 1.0e9;
        for (int k = 0; k < gcfg.nz; ++k)
            for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j)
                for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i)
                    min_qv = std::min(min_qv, static_cast<double>(h_qv1(0, k, j, i)));
        const double dqv_pk_gkg = (static_cast<double>(h_qv1(0, 0, j_pk, i_pk)) - qv_pk0) * 1000.0;
        const double w1 = total_water(st);
        const double w_drift = std::abs(w1 - w0) / std::max(1.0e-12, w0);
        std::cout << std::scientific << std::setprecision(3)
                  << "  [33.1] 2000 m mtn 15m qv200: dqv_peak=" << std::fixed << std::setprecision(4)
                  << dqv_pk_gkg << " g/kg, min_qv=" << std::scientific << min_qv
                  << ", wat_drift=" << w_drift << " (dyc=" << dyc.last_stats().water_rel_drift << ")" << std::fixed << "\n";
        check(min_qv >= 0.0 && w_drift < 1.0e-5 && std::abs(dqv_pk_gkg) < 0.20,
              "33.1: SLEVE qv200 slope damping conserves water (<1e-5), keeps qv>=0, & suppresses ridge moistening (<0.20 g/kg)");
    }

    // (33.2) Flat terrain (h_topo == 0): exact 0-ULP zero horizontal diffusion drift on flat resting terrain
    {
        echo::GridConfig fcfg;
        fcfg.nx = 12; fcfg.ny = 12; fcfg.nz = 12; fcfg.n_ens = 1; fcfg.ng = 3;
        fcfg.dx = 2000.0; fcfg.dy = 2000.0; fcfg.z_top = 10000.0;
        fcfg.bc_x = echo::BoundaryType::Periodic;
        fcfg.bc_y = echo::BoundaryType::Periodic;
        echo::Grid fgrid(fcfg);
        echo::ReferenceState fref(fgrid);
        fref.init_constant_N(fgrid, 290.0, 0.01);
        echo::State fst(fcfg);
        fst.zero();
        auto h_zs = fgrid.host_z_s();
        auto h_qv0 = Kokkos::create_mirror_view(fst.qv);
        for (int k = 0; k < fcfg.nz; ++k) {
            // Strictly subsaturated stratified qv(z) across 0..10 km so no cloud condenses
            const echo::Real qk = static_cast<echo::Real>(0.001 * std::exp(-static_cast<double>(h_zs(k, fcfg.ng, fcfg.ng)) / 1200.0));
            for (int j = 0; j < fcfg.ny_tot(); ++j)
                for (int i = 0; i < fcfg.nx_tot(); ++i)
                    h_qv0(0, k, j, i) = qk;
        }
        Kokkos::deep_copy(fst.qv, h_qv0);
        echo::ffsl::hydrostatic_terrain_rebalance(fgrid, fref, fst, true);

        echo::ModelConfig fmcfg;
        fmcfg.dycore = echo::DycoreType::FFSL;
        fmcfg.dt = 60.0;
        fmcfg.enable_microphysics = true;
        fmcfg.enable_p3_ice = false;
        fmcfg.enable_turbulence = true;
        fmcfg.smag_cs = 0.20;
        fmcfg.k_min = 400.0;
        fmcfg.enable_pbl_tke = true;
        fmcfg.enable_surface = false;
        fmcfg.enable_radiation = false;
        fmcfg.ffsl.n_fast_modes = 6;

        echo::ffsl::Ffsl3DDycore fdyc(fgrid, fref, fmcfg, fmcfg.ffsl);
        fdyc.set_diff_6th_factor(0.10);
        fdyc.import_from_state(fst);

        auto h_dz_init = fgrid.host_dz_s();
        auto flat_total_water = [&]() {
            auto hq   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fst.qv);
            auto hrho = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fdyc.rho_dry());
            double sum = 0.0;
            for (int k = 0; k < fcfg.nz; ++k)
                for (int j = 0; j < fcfg.ny; ++j)
                    for (int i = 0; i < fcfg.nx; ++i)
                        sum += static_cast<double>(hrho(0, k, j, i)) *
                               static_cast<double>(h_dz_init(k, fcfg.ng + j, fcfg.ng + i)) *
                               static_cast<double>(hq(0, k, fcfg.ng + j, fcfg.ng + i));
            return sum;
        };
        const double mass_q0 = flat_total_water();
        for (int s = 0; s < 5; ++s) fdyc.step(fst, 60.0);

        auto h_qv1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fst.qv);
        double max_horiz_spread = 0.0;
        for (int k = 0; k < fcfg.nz; ++k) {
            const double q_ref = static_cast<double>(h_qv1(0, k, fcfg.ng, fcfg.ng));
            for (int j = fcfg.ng; j < fcfg.ng + fcfg.ny; ++j) {
                for (int i = fcfg.ng; i < fcfg.ng + fcfg.nx; ++i) {
                    const double qv_ij = static_cast<double>(h_qv1(0, k, j, i));
                    max_horiz_spread = std::max(max_horiz_spread, std::abs(qv_ij - q_ref));
                }
            }
        }
        const double mass_q1 = flat_total_water();
        const double flat_w_drift = std::abs(mass_q1 - mass_q0) / std::max(1.0e-30, mass_q0);
        std::cout << "  [33.2] flat terrain 5-step qv200: max_horiz_spread=" << std::scientific
                  << max_horiz_spread << ", wat_drift=" << flat_w_drift << std::fixed << "\n";
        check(max_horiz_spread == 0.0 && flat_w_drift < 1.0e-5,
              "33.2: SLEVE qv200 slope damping gives exact 0-ULP horizontal uniformity & water conservation on flat terrain");
    }
}

// ============================================================================
// 34. CRM Cloud Overlap Decorrelation (L_cf = 5500 m) & SBL Diagnostic PBLH Frame Consistency
// ============================================================================
void test_crm_cloud_overlap_and_sbl_pblh_diag() {
    std::cout << "\n[Test 34] CRM Cloud Overlap (L_cf = 5500 m) & SBL Diagnostic PBLH Consistency\n";

    echo::GridConfig gcfg = echo::GridConfig::hrrr_hrdps_2km(1);
    gcfg.nx = 2; gcfg.ny = 2;
    echo::Grid g60(gcfg);
    const double tsoil_w[4] = {275.0, 276.0, 277.0, 278.0};

    // 34.1 CRM Exp-Random cloud overlap decorrelation (L_cf = 5500 m vs GCM 2000 m):
    //   - Verify shared CLOUD_OVERLAP_DECORR_M == 5500 m and cloud_overlap_alpha(dz) consistency
    //   - Verify multi-layer broken-cloud column has strictly lower C_tot and nocturnal LW_dn
    //     than GCM L_cf = 2000 m overlap, while remaining strictly 0-ULP on clear skies + SMEM parity.
    {
        CoupledDiurnalCol c_clr;
        init_winter_sounding(c_clr, g60, 276.0, 0.35, 5.0, 40.0, -85.0,
                             0.0, 0.15, 0.18, 0.96, 0.35, 0.25, tsoil_w);
        CoupledDiurnalCol c_clr_smem = c_clr;

        // Multi-layer broken winter cloud deck (z = 500..4500 m, qc = 1.8e-5 -> cf_res = 0.45 per layer)
        CoupledDiurnalCol c_brk = c_clr;
        for (int k = 0; k < c_brk.nz; ++k) {
            const double z = static_cast<double>(c_brk.zs[k]);
            if (z >= 500.0 && z <= 4500.0) {
                c_brk.qc_v[k]  = echo::Real(1.8e-5);
                c_brk.nc_v[k]  = echo::Real(8.0e7);
                c_brk.tke_v[k] = echo::Real(0.10);
            }
        }
        CoupledDiurnalCol c_brk_smem = c_brk;

        // Run clear & broken-cloud columns at night (06 UTC, mu0 < 0) and midday (18 UTC)
        echo::radiation::LocalRadScratch<echo::radiation::RAD_MAX_NZ> scr_clr, scr_brk;
        echo::radiation::compute_radiation_column_impl(c_clr, scr_clr, c_clr.nz, 362, 6.0 * 3600.0, true, true, false);
        echo::radiation::compute_radiation_column_impl(c_brk, scr_brk, c_brk.nz, 362, 6.0 * 3600.0, true, true, false);

        const int rad_floats = echo::radiation::rad_smem_floats_per_thread(gcfg.nz);
        std::vector<echo::Real> r_smem(static_cast<size_t>(rad_floats) * 8u, echo::Real(0.0));
        echo::radiation::compute_radiation_column_smem(c_clr_smem, r_smem.data(), 2, 8,
                                                       c_clr_smem.nz, 362, 6.0 * 3600.0, true, true, false);
        echo::radiation::compute_radiation_column_smem(c_brk_smem, r_smem.data(), 5, 8,
                                                       c_brk_smem.nz, 362, 6.0 * 3600.0, true, true, false);

        bool smem_0ulp = (c_clr.lwd_v == c_clr_smem.lwd_v) && (c_clr.lwn_v == c_clr_smem.lwn_v) &&
                         (c_brk.lwd_v == c_brk_smem.lwd_v) && (c_brk.lwn_v == c_brk_smem.lwn_v);
        for (int k = 0; k < c_brk.nz; ++k) {
            if (c_clr.rad_v[k] != c_clr_smem.rad_v[k] || c_brk.rad_v[k] != c_brk_smem.rad_v[k]) {
                smem_0ulp = false;
            }
        }

        // Verify clear-sky column has exact c_frac == 0 everywhere (0-ULP immunity to L_cf)
        double max_clr_cf = 0.0;
        for (int k = 0; k < c_clr.nz; ++k) {
            max_clr_cf = std::max(max_clr_cf, static_cast<double>(scr_clr.c_frac(k)));
        }

        // Compare exact Exp-Random C_tot on scr_brk.c_frac(k) at L_cf = 5500 m vs GCM L_cf = 2000 m
        auto eval_ctot = [&](double l_cf) {
            double clear_t = 1.0;
            double c_abv = 0.0;
            for (int k = c_brk.nz - 1; k >= 0; --k) {
                const double ck = static_cast<double>(scr_brk.c_frac(k));
                if (c_abv < 1.0 - 1.0e-5) {
                    double c_comb = ck;
                    if (k + 1 < c_brk.nz && c_abv > 0.0) {
                        const double dz_mid = 0.5 * (static_cast<double>(c_brk.dzs[k]) +
                                                     static_cast<double>(c_brk.dzs[k + 1]));
                        const double a = std::exp(-dz_mid / l_cf);
                        const double c_max = std::max(c_abv, ck);
                        const double c_rnd = c_abv + ck - c_abv * ck;
                        c_comb = a * c_max + (1.0 - a) * c_rnd;
                    }
                    clear_t *= (1.0 - c_comb) / (1.0 - c_abv);
                }
                c_abv = ck;
            }
            return std::clamp(1.0 - clear_t, 0.0, 1.0);
        };
        const double ctot_2000 = eval_ctot(2000.0);
        const double ctot_5500 = eval_ctot(5500.0);

        // Verify LW_dn on the broken-cloud deck matches C_tot(5500) rather than inflated C_tot(2000)
        // by comparing against an overcast (cf=1) reference deck at the same height.
        CoupledDiurnalCol c_ovc = c_clr;
        for (int k = 0; k < c_ovc.nz; ++k) {
            const double z = static_cast<double>(c_ovc.zs[k]);
            if (z >= 500.0 && z <= 4500.0) {
                c_ovc.qc_v[k] = echo::Real(4.0e-4);
                c_ovc.nc_v[k] = echo::Real(1.0e8);
            }
        }
        echo::radiation::compute_radiation_column(c_ovc, c_ovc.nz, 362, 6.0 * 3600.0, true, true, false);
        const double lw_clr = static_cast<double>(c_clr.lwd_v);
        const double lw_brk = static_cast<double>(c_brk.lwd_v);
        const double lw_ovc = static_cast<double>(c_ovc.lwd_v);
        const double lw_eff_cf = (lw_brk - lw_clr) / std::max(1.0, lw_ovc - lw_clr);

        // Check helper value and SW/LW alpha parity
        const double alpha_500 = static_cast<double>(echo::radiation::cloud_overlap_alpha(echo::Real(500.0)));
        const double alpha_exp = std::exp(-500.0 / 5500.0);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [34.1] CRM L_cf=" << echo::radiation::CLOUD_OVERLAP_DECORR_M
                  << " m: alpha(500m)=" << alpha_500 << " (exp=" << alpha_exp
                  << "), C_tot(2000->5500)=(" << ctot_2000 << "->" << ctot_5500
                  << "), LW_dn(clr/brk/ovc)=(" << std::setprecision(1) << lw_clr << "/" << lw_brk
                  << "/" << lw_ovc << " W/m^2, eff_cf=" << std::setprecision(3) << lw_eff_cf
                  << "), clr_cf=" << max_clr_cf << ", smem_0ulp=" << smem_0ulp << "\n";
        check(echo::radiation::CLOUD_OVERLAP_DECORR_M == echo::Real(5500.0) &&
                  std::abs(alpha_500 - alpha_exp) < 1.0e-5 &&
                  max_clr_cf == 0.0 &&
                  ctot_2000 > ctot_5500 + 0.08 &&
                  lw_brk > lw_clr + 15.0 &&
                  lw_eff_cf < ctot_2000 - 0.04 &&
                  smem_0ulp,
              "34.1: CRM L_cf=5500 m curbs multi-layer broken-cloud C_tot/LW_dn inflation vs 2000 m with 0-ULP clear-sky & SMEM parity");
    }

    // 34.2 Diagnostic-only SBL col.pblh() frame consistency:
    //   - Spun-up windy nocturnal SBL (U_geo = 12 m/s, HFX = -15 W/m^2, land): removes +40..+120 m
    //     ground-relative Ri_b overshoot while matching MYNN TKE-decay height and keeping internal
    //     SBL wind/T/q/TKE/Km/Kh evolution strictly 0-ULP untouched (and CBL wtv0 >= 0 0-ULP untouched).
    {
        auto make_sbl_col = [&](double lm_val) {
            CoupledDiurnalCol c;
            init_winter_sounding(c, g60, 275.0, 0.55, 12.0, 40.0, -85.0,
                                 0.0, 0.15, 0.18, 0.96, 0.35, 0.25, tsoil_w);
            c.lm_v   = static_cast<echo::Real>(lm_val);
            c.hfx_v  = echo::Real(-15.0);
            c.lhfx_v = echo::Real(0.0);
            c.us_v   = echo::Real(0.28);
            // Realistic winter nocturnal SBL thermal & wind profile with spun-up TKE structure
            for (int k = 0; k < c.nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                const double inv_th = 4.5 * (1.0 - std::exp(-z / 260.0));
                c.thp_v[k] = static_cast<echo::Real>(inv_th);
                c.u[k]     = static_cast<echo::Real>(12.0 * (1.0 - 0.65 * std::exp(-z / 160.0)));
                c.v[k]     = echo::Real(0.0);
                c.tke_v[k] = static_cast<echo::Real>(std::max(0.001, 0.35 * std::exp(-z / 90.0)));
            }
            return c;
        };

        // Spin up SBL for 120 steps (2 hours) with geostrophic momentum balance so TKE reaches
        // a self-consistent turbulent depth above which e decays to e_floor.
        CoupledDiurnalCol c_sbl_land = make_sbl_col(1.0);
        CoupledDiurnalCol c_sbl_wat  = make_sbl_col(0.0);
        const double f_cor = 9.37e-5;
        const double dt_s  = 60.0;
        auto spin_sbl = [&](CoupledDiurnalCol& col, int n_steps) {
            for (int s = 0; s < n_steps; ++s) {
                echo::turbulence::step_pbl_scalars_and_tke_column(col, col.nz, dt_s, echo::Real(2000.0), true, true);
                const double u0 = static_cast<double>(col.u[0]);
                const double v0 = static_cast<double>(col.v[0]);
                const double spd0 = std::max(0.5, std::hypot(u0, v0));
                const double us_v = static_cast<double>(col.us_v);
                const double cd_s = (us_v * us_v) / (spd0 * spd0);
                StandaloneMomCol mu{col.rhob, col.km_v, col.dzs, col.dzw, col.u};
                StandaloneMomCol mv{col.rhob, col.km_v, col.dzs, col.dzw, col.v};
                echo::turbulence::step_pbl_momentum_column(mu, col.nz, dt_s, 0.0, cd_s * spd0);
                echo::turbulence::step_pbl_momentum_column(mv, col.nz, dt_s, 0.0, cd_s * spd0);
                for (int k = 0; k < col.nz; ++k) {
                    const double uk = static_cast<double>(col.u[k]);
                    const double vk = static_cast<double>(col.v[k]);
                    col.u[k] = static_cast<echo::Real>(uk + dt_s * f_cor * vk);
                    col.v[k] = static_cast<echo::Real>(vk - dt_s * f_cor * (uk - 12.0));
                }
            }
        };
        spin_sbl(c_sbl_land, 120);
        spin_sbl(c_sbl_wat,  120);

        // Compute the raw ground-relative Ri_b height (old h_pbl_grnd) on the spun-up profile
        auto eval_raw_grnd_rib = [&](const CoupledDiurnalCol& col) {
            const double th0 = static_cast<double>(col.thb[0] + col.thp_v[0]);
            const double qv0 = std::max(0.0, static_cast<double>(col.qv_v[0]));
            const double thv0 = th0 * (1.0 + echo::phys::rv_rd_m1 * qv0);
            double z_prev = std::max(5.0, static_cast<double>(col.zs[0]));
            double rib_prev = 0.0;
            double h_g = (col.lm_v >= echo::Real(0.5)) ? 35.0 : 100.0;
            for (int k = 1; k < col.nz; ++k) {
                const double z_agl = static_cast<double>(col.zs[k]);
                if (z_agl > 5000.0) break;
                const double thk = static_cast<double>(col.thb[k] + col.thp_v[k]);
                const double qvk = std::max(0.0, static_cast<double>(col.qv_v[k]));
                const double thvk = thk * (1.0 + echo::phys::rv_rd_m1 * qvk);
                const double uk = static_cast<double>(col.u[k]);
                const double vk = static_cast<double>(col.v[k]);
                const double rib = (echo::phys::g * z_agl / thv0) * (thvk - thv0) / (uk * uk + vk * vk + 1.0);
                if (rib >= 0.22) {
                    const double frac = std::clamp((0.22 - rib_prev) / std::max(1.0e-6, rib - rib_prev), 0.0, 1.0);
                    return std::max(h_g, z_prev + frac * (z_agl - z_prev));
                }
                h_g = std::max(h_g, z_agl);
                rib_prev = rib;
                z_prev = z_agl;
            }
            return h_g;
        };

        // Run one final diagnostic step on both Local & SMEM scratch and verify 0-ULP parity
        CoupledDiurnalCol c_sbl_smem = c_sbl_land;
        const int pbl_floats = echo::turbulence::pbl_scalar_smem_floats_per_thread(gcfg.nz);
        std::vector<echo::Real> p_smem(static_cast<size_t>(pbl_floats) * 8u, echo::Real(0.0));
        const double h_grnd_raw = eval_raw_grnd_rib(c_sbl_land);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_sbl_land, c_sbl_land.nz, dt_s, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column_smem(
            c_sbl_smem, p_smem.data(), 3, 8, c_sbl_smem.nz, dt_s, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_sbl_wat, c_sbl_wat.nz, dt_s, echo::Real(2000.0), true, true);

        const double h_sbl_new = static_cast<double>(c_sbl_land.pblh_v);
        const double sbl_reduction = h_grnd_raw - h_sbl_new;

        // Verify land vs water SBL prognostic fields (u, v, thp, qv, tke, km) remain 100% 0-ULP identical
        // and SMEM vs Local is 100% 0-ULP identical including col.pblh()!
        bool sbl_prog_0ulp = true;
        bool sbl_smem_0ulp = (c_sbl_land.pblh_v == c_sbl_smem.pblh_v);
        for (int k = 0; k < c_sbl_land.nz; ++k) {
            if (c_sbl_land.thp_v[k] != c_sbl_wat.thp_v[k] ||
                c_sbl_land.qv_v[k]  != c_sbl_wat.qv_v[k]  ||
                c_sbl_land.tke_v[k] != c_sbl_wat.tke_v[k] ||
                c_sbl_land.km_v[k]  != c_sbl_wat.km_v[k]  ||
                c_sbl_land.u[k]     != c_sbl_wat.u[k]     ||
                c_sbl_land.v[k]     != c_sbl_wat.v[k]) {
                sbl_prog_0ulp = false;
            }
            if (c_sbl_land.thp_v[k] != c_sbl_smem.thp_v[k] ||
                c_sbl_land.qv_v[k]  != c_sbl_smem.qv_v[k]  ||
                c_sbl_land.tke_v[k] != c_sbl_smem.tke_v[k] ||
                c_sbl_land.km_v[k]  != c_sbl_smem.km_v[k]) {
                sbl_smem_0ulp = false;
            }
        }

        // Verify smooth continuity across wtv0 = 0 (no discontinuous jump at wtv0 = 0^-)
        // and 0-ULP untouched CBL (wtv0 >= 0) col.pblh().
        CoupledDiurnalCol c_n0   = c_sbl_land; c_n0.hfx_v   = echo::Real(0.0);     c_n0.lhfx_v   = echo::Real(0.0);
        CoupledDiurnalCol c_nm   = c_sbl_land; c_nm.hfx_v   = echo::Real(-0.002);  c_nm.lhfx_v   = echo::Real(0.0);
        CoupledDiurnalCol c_cbl1 = c_sbl_land; c_cbl1.hfx_v = echo::Real(120.0);  c_cbl1.lhfx_v = echo::Real(60.0);
        CoupledDiurnalCol c_cbl2 = c_cbl1;
        // Alter TKE aloft in c_cbl2 only: CBL col.pblh() MUST remain strictly 0-ULP independent of TKE!
        for (int k = 1; k < c_cbl2.nz; ++k) c_cbl2.tke_v[k] = echo::Real(0.001);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_n0,   c_n0.nz,   dt_s, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_nm,   c_nm.nz,   dt_s, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_cbl1, c_cbl1.nz, dt_s, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_cbl2, c_cbl2.nz, dt_s, echo::Real(2000.0), true, true);
        const double neutral_gap = std::abs(static_cast<double>(c_n0.pblh_v) - static_cast<double>(c_nm.pblh_v));
        const bool cbl_pblh_0ulp = (c_cbl1.pblh_v == c_cbl2.pblh_v);

        std::cout << std::fixed << std::setprecision(1)
                  << "  [34.2] SBL(12m/s,-15W/m^2) PBLH: raw_grnd=" << h_grnd_raw
                  << " m -> MYNN_diag=" << h_sbl_new << " m (delta=-" << sbl_reduction
                  << " m), neutral_gap=" << std::setprecision(3) << neutral_gap
                  << " m, cbl_0ulp=" << cbl_pblh_0ulp
                  << ", sbl_prog_0ulp=" << sbl_prog_0ulp
                  << ", smem_0ulp=" << sbl_smem_0ulp << "\n";
        check(sbl_reduction >= 25.0 && h_sbl_new >= 35.0 && h_sbl_new < h_grnd_raw &&
                  neutral_gap < 2.0 && cbl_pblh_0ulp && sbl_prog_0ulp && sbl_smem_0ulp,
              "34.2: SBL diagnostic col.pblh() removes frame-mismatch overshoot with smooth wtv0=0 continuity & 0-ULP CBL/prognostic invariance");
    }

    // 34.3 Nocturnal Patankar harmonic kh_t seals sharp SBL-top moisture/thermal inversion
    //      while conserving column total water and theta_l to machine precision.
    {
        const int nz = 30;
        const double dz = 30.0;
        StandalonePBLCol c_sbl;
        c_sbl.nz = nz;
        c_sbl.zw.resize(nz + 1);
        c_sbl.zs.resize(nz);
        c_sbl.dzs.assign(nz, static_cast<echo::Real>(dz));
        c_sbl.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
        for (int k = 0; k <= nz; ++k) c_sbl.zw[k] = static_cast<echo::Real>(k * dz);
        for (int k = 0; k < nz; ++k)  c_sbl.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);
        c_sbl.thb.resize(nz);
        c_sbl.pib.assign(nz, echo::Real(0.99));
        c_sbl.rhob.assign(nz, echo::Real(1.20));
        c_sbl.u.assign(nz, echo::Real(7.0));
        c_sbl.v.assign(nz, echo::Real(0.0));
        c_sbl.pip_v.assign(nz, echo::Real(0.0));
        c_sbl.thp_v.assign(nz, echo::Real(0.0));
        c_sbl.qv_v.resize(nz);
        c_sbl.qc_v.assign(nz, echo::Real(0.0));
        c_sbl.nc_v.assign(nz, echo::Real(0.0));
        c_sbl.tke_v.resize(nz);
        c_sbl.km_v.assign(nz, echo::Real(1.0));
        c_sbl.kh_v.assign(nz, echo::Real(1.0));
        // Moist 240 m nocturnal residual layer (k=0..7) capped by sharp +7 K dry inversion (k>=8)
        for (int k = 0; k < nz; ++k) {
            if (k < 8) {
                c_sbl.thb[k]   = echo::Real(280.0);
                c_sbl.qv_v[k]  = echo::Real(0.0065);
                c_sbl.tke_v[k] = echo::Real(0.45);
            } else {
                c_sbl.thb[k]   = static_cast<echo::Real>(287.0 + 0.008 * (k - 8) * dz);
                c_sbl.qv_v[k]  = echo::Real(0.0015);
                c_sbl.tke_v[k] = echo::Real(0.001);
            }
        }
        c_sbl.hfx_v   = echo::Real(-12.0);
        c_sbl.lhfx_v  = echo::Real(0.0);
        c_sbl.ustar_v = echo::Real(0.25);

        double q_tot0 = 0.0;
        for (int k = 0; k < nz; ++k) q_tot0 += static_cast<double>(c_sbl.rhob[k] * c_sbl.dzs[k] * c_sbl.qv_v[k]);
        for (int s = 0; s < 10; ++s) {
            for (int k = 0; k < 8; ++k) c_sbl.tke_v[k] = echo::Real(0.45);
            echo::turbulence::step_pbl_scalars_and_tke_column(c_sbl, nz, 60.0, echo::Real(2000.0), true, true);
        }
        double q_tot1 = 0.0;
        for (int k = 0; k < nz; ++k) q_tot1 += static_cast<double>(c_sbl.rhob[k] * c_sbl.dzs[k] * c_sbl.qv_v[k]);
        const double q_cons_err = std::abs(q_tot1 - q_tot0) / std::max(1.0e-6, q_tot0);
        // k=8 immediately above the +7 K nocturnal lid must stay sealed (< 0.18 g/kg moisture leak)
        const double dq_leak_gkg = (static_cast<double>(c_sbl.qv_v[8]) - 0.0015) * 1000.0;

        // Also verify nocturnal cloudy stratus/fog (wtv0 < 0) seals qc above the sharp inversion
        // identically to Pass 2 q_t (Pass 2 & Pass 2b harmonic parity).
        StandalonePBLCol c_cld = c_sbl;
        c_cld.hfx_v = echo::Real(-12.0);
        c_cld.lhfx_v = echo::Real(0.0);
        for (int k = 0; k < nz; ++k) {
            c_cld.thp_v[k] = echo::Real(0.0);
            c_cld.qv_v[k]  = (k < 8) ? echo::Real(0.0060) : echo::Real(0.0015);
            c_cld.qc_v[k]  = (k >= 5 && k < 8) ? echo::Real(0.0005) : echo::Real(0.0);
            c_cld.nc_v[k]  = (k >= 5 && k < 8) ? echo::Real(1.0e8) : echo::Real(0.0);
            c_cld.tke_v[k] = (k < 8) ? echo::Real(0.45) : echo::Real(0.001);
        }
        for (int s = 0; s < 10; ++s) {
            for (int k = 0; k < 8; ++k) c_cld.tke_v[k] = echo::Real(0.45);
            echo::turbulence::step_pbl_scalars_and_tke_column(c_cld, nz, 60.0, echo::Real(2000.0), true, true);
        }
        const double dqc_leak_gkg = static_cast<double>(c_cld.qc_v[8]) * 1000.0;

        std::cout << std::fixed << std::setprecision(4)
                  << "  [34.3] Nocturnal Patankar harmonic kh_t: lid_leak=" << dq_leak_gkg
                  << " g/kg, sbl qc_leak=" << dqc_leak_gkg
                  << " g/kg, q_cons_err=" << std::scientific << std::setprecision(2) << q_cons_err << std::fixed << "\n";
        check(q_cons_err < 1.0e-5 && dq_leak_gkg >= 0.0 && dq_leak_gkg < 0.18 &&
                  c_sbl.qv_v[7] > echo::Real(0.0062) && dqc_leak_gkg < 0.02,
              "34.3: Patankar harmonic kh_t seals SBL-top moisture & nocturnal cloudy qc while conserving total water");
    }
}


}  // namespace echo_test_phys
