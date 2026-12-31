#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "physics/microphysics/p3.hpp"
#include "physics/microphysics/p3_column.hpp"
#include "physics/radiation/radiation_column.hpp"
#include "physics/surface/surface_column.hpp"
#include "physics/surface/surface_layer.hpp"
#include "physics/turbulence/pbl_column.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_law(bool ok, const std::string& label, const std::string& detail = "") {
    if (ok) {
        ++g_pass;
        std::cout << "  [PASS] " << label;
        if (!detail.empty()) std::cout << " (" << detail << ")";
        std::cout << "\n";
    } else {
        ++g_fail;
        std::cerr << "  [FAIL] " << label;
        if (!detail.empty()) std::cerr << " (" << detail << ")";
        std::cerr << "\n";
    }
}

std::string fmt_sci(double v) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(3) << v;
    return oss.str();
}

std::string fmt_fix(double v, int prec = 4) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

// ============================================================================
// Standalone Mock Column Accessors (Zero VRAM, 1D CPU-fast)
// ============================================================================
struct LawRadCol {
    int nz = 30;
    std::vector<echo::Real> dz_m, pi_v, rho_v, thb_v, thp_v, pip_v;
    std::vector<echo::Real> qv_v, qc_v, nc_v, qi_v, qir_v, bir_v, ni_v, qsmk_v, rth_v;
    echo::Real lat_v = echo::Real(40.0), lon_v = echo::Real(-95.0);
    echo::Real t_skin_v = echo::Real(285.0);
    echo::Real alb_v    = echo::Real(0.20);
    echo::Real em_v     = echo::Real(0.96);
    echo::Real lm_v     = echo::Real(1.0);
    echo::Real ice_v    = echo::Real(0.0);
    echo::Real swe_v    = echo::Real(0.0);
    echo::Real snage_v  = echo::Real(0.0);
    echo::Real for_v    = echo::Real(0.0);
    echo::Real urb_v    = echo::Real(0.0);
    echo::Real gvf_v    = echo::Real(-1.0);
    echo::Real rhosn_v  = echo::Real(240.0);
    echo::Real pblh_v   = echo::Real(800.0);
    echo::Real swd_v = echo::Real(0.0), swn_v = echo::Real(0.0);
    echo::Real lwd_v = echo::Real(0.0), lwn_v = echo::Real(0.0);

    LawRadCol(int n, echo::Real T_iso)
        : nz(n), dz_m(n), pi_v(n), rho_v(n), thb_v(n), thp_v(n, echo::Real(0.0)),
          pip_v(n, echo::Real(0.0)), qv_v(n, echo::Real(0.005)),
          qc_v(n, echo::Real(0.0)), nc_v(n, echo::Real(2.0e8)),
          qi_v(n, echo::Real(0.0)), qir_v(n, echo::Real(0.0)),
          bir_v(n, echo::Real(0.0)), ni_v(n, echo::Real(0.0)),
          qsmk_v(n, echo::Real(0.0)), rth_v(n, echo::Real(0.0)),
          t_skin_v(T_iso) {
        double p_curr = 101325.0;
        const double dz_const = 500.0;
        for (int k = 0; k < n; ++k) {
            dz_m[k] = static_cast<echo::Real>(dz_const);
            const double pi_k = std::pow(p_curr / echo::phys::p0, echo::phys::Rd / echo::phys::cp);
            pi_v[k]  = static_cast<echo::Real>(pi_k);
            thb_v[k] = static_cast<echo::Real>(static_cast<double>(T_iso) / pi_k);
            rho_v[k] = static_cast<echo::Real>(p_curr / (echo::phys::Rd * static_cast<double>(T_iso)));
            p_curr  *= std::exp(-echo::phys::g * dz_const / (echo::phys::Rd * static_cast<double>(T_iso)));
        }
    }

    ECHO_INLINE echo::Real lat_deg() const        { return lat_v; }
    ECHO_INLINE echo::Real lon_deg() const        { return lon_v; }
    ECHO_INLINE echo::Real t_skin() const         { return t_skin_v; }
    ECHO_INLINE echo::Real land_mask() const      { return lm_v; }
    ECHO_INLINE echo::Real ice_frac() const       { return ice_v; }
    ECHO_INLINE echo::Real albedo_land() const    { return alb_v; }
    ECHO_INLINE echo::Real emiss_land() const     { return em_v; }
    ECHO_INLINE echo::Real snow_swe() const       { return swe_v; }
    ECHO_INLINE echo::Real snow_age_days() const  { return snage_v; }
    ECHO_INLINE echo::Real forest_frac() const    { return for_v; }
    ECHO_INLINE echo::Real urban_frac() const     { return urb_v; }
    ECHO_INLINE echo::Real gvf() const            { return gvf_v; }
    ECHO_INLINE echo::Real rho_snow() const       { return rhosn_v; }
    ECHO_INLINE echo::Real pblh() const           { return pblh_v; }
    ECHO_INLINE echo::Real th_bar(int k) const    { return thb_v[k]; }
    ECHO_INLINE echo::Real pi_bar(int k) const    { return pi_v[k]; }
    ECHO_INLINE echo::Real rho_bar(int k) const   { return rho_v[k]; }
    ECHO_INLINE echo::Real dz_s(int k) const      { return dz_m[k]; }
    ECHO_INLINE echo::Real thp(int k) const       { return thp_v[k]; }
    ECHO_INLINE echo::Real pip(int k) const       { return pip_v[k]; }
    ECHO_INLINE echo::Real qv(int k) const        { return qv_v[k]; }
    ECHO_INLINE echo::Real qc(int k) const        { return qc_v[k]; }
    ECHO_INLINE echo::Real nc(int k) const        { return nc_v[k]; }
    ECHO_INLINE echo::Real qi(int k) const        { return qi_v[k]; }
    ECHO_INLINE echo::Real qir(int k) const       { return qir_v[k]; }
    ECHO_INLINE echo::Real bir(int k) const       { return bir_v[k]; }
    ECHO_INLINE echo::Real ni(int k) const        { return ni_v[k]; }
    ECHO_INLINE echo::Real q_smoke(int k) const   { return qsmk_v[k]; }
    ECHO_INLINE void set_sfc_fluxes(echo::Real swd, echo::Real swn, echo::Real lwd, echo::Real lwn) {
        swd_v = swd; swn_v = swn; lwd_v = lwd; lwn_v = lwn;
    }
    ECHO_INLINE void set_rad_tend(int k, echo::Real v) { rth_v[k] = v; }
};

struct LawSfcCol {
    echo::Real dz0_v = echo::Real(40.0), u1_v = echo::Real(5.0), v1_v = echo::Real(0.0);
    echo::Real pi1_v = echo::Real(1.0), rho1_v = echo::Real(1.22), th1_v = echo::Real(270.0), qv1_v = echo::Real(0.002);
    echo::Real lm_v = echo::Real(1.0), z0l_v = echo::Real(0.10), alb_v = echo::Real(0.18), eml_v = echo::Real(0.96);
    echo::Real sa_v = echo::Real(0.45), gvf_v = echo::Real(0.5);
    echo::Real forest_v = echo::Real(0.0), urban_v = echo::Real(0.0), lake_d_v = echo::Real(0.0);
    int soil_type_v = 4;
    echo::Real sst_v = echo::Real(275.0), ice_v = echo::Real(0.0);
    echo::Real swd_v = echo::Real(0.0), swn_v = echo::Real(0.0), lwd_v = echo::Real(260.0), lwn_v = echo::Real(-50.0);
    echo::Real tsoil[4] = {echo::Real(272.0), echo::Real(273.0), echo::Real(274.0), echo::Real(275.0)};
    echo::Real qsoil[4] = {echo::Real(0.28), echo::Real(0.28), echo::Real(0.28), echo::Real(0.28)};
    echo::Real swe_v = echo::Real(0.0), tsnow0_v = echo::Real(-1.0), tsnow1_v = echo::Real(-1.0);
    echo::Real rhosn_v = echo::Real(100.0), snliq_v = echo::Real(0.0), snage_v = echo::Real(0.0);
    echo::Real tveg_v = echo::Real(-1.0);
    echo::Real lake_tml_v = echo::Real(-1.0), lake_hml_v = echo::Real(-1.0);
    echo::Real lake_tbot_v = echo::Real(-1.0), lake_hice_v = echo::Real(0.0);
    echo::Real tice_v = echo::Real(268.0), tskin_v = echo::Real(272.0);
    echo::Real hfx_v = echo::Real(0.0), lhfx_v = echo::Real(0.0), us_v = echo::Real(0.20);
    echo::Real tx_v = echo::Real(0.0), ty_v = echo::Real(0.0);
    echo::Real t2_v = echo::Real(272.0), q2_v = echo::Real(0.002), u10_v = echo::Real(4.0), v10_v = echo::Real(0.0);
    double cum_snow_runoff = 0.0, cum_snow_subl = 0.0, cum_urb_runoff = 0.0;
    echo::SolverReal last_flux_imp = echo::SolverReal(0.0);

    ECHO_INLINE echo::Real dz0() const         { return dz0_v; }
    ECHO_INLINE echo::Real u1() const          { return u1_v; }
    ECHO_INLINE echo::Real v1() const          { return v1_v; }
    ECHO_INLINE echo::Real pi1() const         { return pi1_v; }
    ECHO_INLINE echo::Real rho1() const        { return rho1_v; }
    ECHO_INLINE echo::Real th1() const         { return th1_v; }
    ECHO_INLINE echo::Real qv1() const         { return qv1_v; }
    ECHO_INLINE echo::Real land_mask() const   { return lm_v; }
    ECHO_INLINE echo::Real z0_land() const     { return z0l_v; }
    ECHO_INLINE echo::Real albedo_land() const { return alb_v; }
    ECHO_INLINE echo::Real emiss_land() const  { return eml_v; }
    ECHO_INLINE echo::Real soil_avail() const  { return sa_v; }
    ECHO_INLINE echo::Real gvf() const         { return gvf_v; }
    ECHO_INLINE echo::Real forest_frac() const { return forest_v; }
    ECHO_INLINE echo::Real urban_frac() const  { return urban_v; }
    ECHO_INLINE echo::Real lake_depth() const  { return lake_d_v; }
    ECHO_INLINE int        soil_type() const   { return soil_type_v; }
    ECHO_INLINE echo::Real q_soil0() const     { return qsoil[0]; }
    ECHO_INLINE echo::Real& q_soil(int l)      { return qsoil[l]; }
    ECHO_INLINE echo::Real sst() const         { return sst_v; }
    ECHO_INLINE echo::Real ice_frac() const    { return ice_v; }
    ECHO_INLINE echo::Real sw_down() const     { return swd_v; }
    ECHO_INLINE echo::Real sw_net() const      { return swn_v; }
    ECHO_INLINE echo::Real lw_down() const     { return lwd_v; }
    ECHO_INLINE echo::Real& lw_net()           { return lwn_v; }
    ECHO_INLINE echo::Real& t_soil(int l)      { return tsoil[l]; }
    ECHO_INLINE echo::Real& snow_swe()         { return swe_v; }
    ECHO_INLINE echo::Real& t_snow0()          { return tsnow0_v; }
    ECHO_INLINE echo::Real& t_snow1()          { return tsnow1_v; }
    ECHO_INLINE echo::Real& rho_snow()         { return rhosn_v; }
    ECHO_INLINE echo::Real& snow_liq()         { return snliq_v; }
    ECHO_INLINE echo::Real& snow_age_days()    { return snage_v; }
    ECHO_INLINE echo::Real& t_veg()            { return tveg_v; }
    ECHO_INLINE echo::Real& lake_t_ml()        { return lake_tml_v; }
    ECHO_INLINE echo::Real& lake_h_ml()        { return lake_hml_v; }
    ECHO_INLINE echo::Real& lake_t_bot()       { return lake_tbot_v; }
    ECHO_INLINE echo::Real& lake_h_ice()       { return lake_hice_v; }
    ECHO_INLINE echo::Real& t_ice()            { return tice_v; }
    ECHO_INLINE echo::Real& t_skin()           { return tskin_v; }
    ECHO_INLINE echo::Real& hfx()              { return hfx_v; }
    ECHO_INLINE echo::Real& lhfx()             { return lhfx_v; }
    ECHO_INLINE echo::Real& ustar()            { return us_v; }
    ECHO_INLINE echo::Real& taux()             { return tx_v; }
    ECHO_INLINE echo::Real& tauy()             { return ty_v; }
    ECHO_INLINE echo::Real& t2m()              { return t2_v; }
    ECHO_INLINE echo::Real& q2m()              { return q2_v; }
    ECHO_INLINE echo::Real& u10m()             { return u10_v; }
    ECHO_INLINE echo::Real& v10m()             { return v10_v; }
    ECHO_INLINE void add_snow_runoff(echo::Real d)  { cum_snow_runoff += static_cast<double>(d); }
    ECHO_INLINE void add_snow_subl(echo::Real d)    { cum_snow_subl   += static_cast<double>(d); }
    ECHO_INLINE void add_urban_runoff(echo::Real d) { cum_urb_runoff  += static_cast<double>(d); }
    ECHO_INLINE void set_sfc_flux_imp(echo::SolverReal f) { last_flux_imp = f; }
};

struct LawPBLCol {
    int nz = 24;
    std::vector<echo::Real> zs_m, zw_m, dzs_m, dzw_m;
    std::vector<echo::Real> thb_v, pib_v, rhob_v, pip_v, thp_v, qv_v, qc_v, u_v, v_v, tke_v, km_v, kh_v, qsmk_v;
    echo::Real hfx_v = echo::Real(120.0), lhfx_v = echo::Real(60.0), us_v = echo::Real(0.35);
    echo::Real pblh_v = echo::Real(600.0);
    echo::Real lm_v = echo::Real(1.0), z0l_v = echo::Real(0.10);
    bool smoke_on = false;

    LawPBLCol(int n, echo::Real lm, echo::Real z0l, bool enable_smoke = false)
        : nz(n), zs_m(n), zw_m(n + 1), dzs_m(n), dzw_m(n + 1),
          thb_v(n), pib_v(n), rhob_v(n), pip_v(n, echo::Real(0.0)),
          thp_v(n, echo::Real(0.0)), qv_v(n, echo::Real(0.008)), qc_v(n, echo::Real(0.0)),
          u_v(n, echo::Real(8.0)), v_v(n, echo::Real(2.0)),
          tke_v(n, echo::Real(0.5)), km_v(n, echo::Real(1.0)), kh_v(n, echo::Real(1.0)),
          qsmk_v(n, echo::Real(0.0)), lm_v(lm), z0l_v(z0l), smoke_on(enable_smoke) {
        double z_cur = 0.0;
        zw_m[0] = echo::Real(0.0);
        for (int k = 0; k < n; ++k) {
            const double dzk = 50.0 + 15.0 * k;
            dzs_m[k]  = static_cast<echo::Real>(dzk);
            zs_m[k]   = static_cast<echo::Real>(z_cur + 0.5 * dzk);
            z_cur    += dzk;
            zw_m[k + 1] = static_cast<echo::Real>(z_cur);
            pib_v[k]  = static_cast<echo::Real>(std::pow(1.0 - 0.0065 * zs_m[k] / 300.0, 1.0));
            rhob_v[k] = static_cast<echo::Real>(1.20 * std::exp(-zs_m[k] / 8500.0));
            thb_v[k]  = static_cast<echo::Real>(295.0 + 0.003 * zs_m[k]);
        }
        dzw_m[0] = zs_m[0];
        for (int k = 1; k < n; ++k) dzw_m[k] = zs_m[k] - zs_m[k - 1];
        dzw_m[n] = zw_m[n] - zs_m[n - 1];
    }

    ECHO_INLINE echo::Real z_sfc() const       { return echo::Real(0.0); }
    ECHO_INLINE echo::Real z_s(int k) const    { return zs_m[k]; }
    ECHO_INLINE echo::Real z_w(int kh) const   { return zw_m[kh]; }
    ECHO_INLINE echo::Real dz_s(int k) const   { return dzs_m[k]; }
    ECHO_INLINE echo::Real dz_w(int kh) const  { return dzw_m[kh]; }
    ECHO_INLINE echo::Real th_bar(int k) const { return thb_v[k]; }
    ECHO_INLINE echo::Real pi_bar(int k) const { return pib_v[k]; }
    ECHO_INLINE echo::Real rho_bar(int k) const{ return rhob_v[k]; }
    ECHO_INLINE echo::Real u_col(int k) const  { return u_v[k]; }
    ECHO_INLINE echo::Real v_col(int k) const  { return v_v[k]; }
    ECHO_INLINE echo::Real pip(int k) const    { return pip_v[k]; }
    ECHO_INLINE echo::Real& thp(int k)         { return thp_v[k]; }
    ECHO_INLINE echo::Real& qv(int k)          { return qv_v[k]; }
    ECHO_INLINE echo::Real& qc(int k)          { return qc_v[k]; }
    ECHO_INLINE echo::Real& tke(int k)         { return tke_v[k]; }
    ECHO_INLINE echo::Real& km(int k)          { return km_v[k]; }
    ECHO_INLINE echo::Real& kh(int k)          { return kh_v[k]; }
    ECHO_INLINE echo::Real& q_smoke(int k)     { return qsmk_v[k]; }
    ECHO_INLINE bool has_smoke() const         { return smoke_on; }
    ECHO_INLINE echo::Real hfx() const         { return hfx_v; }
    ECHO_INLINE echo::Real lhfx() const        { return lhfx_v; }
    ECHO_INLINE echo::Real ustar() const       { return us_v; }
    ECHO_INLINE echo::Real land_mask() const   { return lm_v; }
    ECHO_INLINE echo::Real z0_land() const     { return z0l_v; }
    ECHO_INLINE echo::Real& pblh()             { return pblh_v; }
};

// ============================================================================
// 1. Kirchhoff Isothermal LW Equilibrium & Unified Surface/Radiation Albedo
// ============================================================================
void test_kirchhoff_and_unified_albedo() {
    std::cout << "[Law 1] Kirchhoff Isothermal lw_net==0 & Unified rad_albedo==sfc_albedo\n";
    const echo::Real T_iso = echo::Real(285.0);
    LawRadCol col(30, T_iso);
    // Optically thick isothermal cloud layer so atmospheric emissivity -> 1.0 (night: utc=06Z at -95W)
    for (int k = 0; k < 20; ++k) {
        col.qc_v[k] = echo::Real(0.002);
        col.qv_v[k] = echo::Real(0.008);
    }
    echo::radiation::compute_radiation_column(col, col.nz, 172, 6.0 * 3600.0, true, false);
    const double sigma_T4 = static_cast<double>(echo::radiation::SIGMA_SB) * std::pow(static_cast<double>(T_iso), 4);
    const double lw_dn = static_cast<double>(col.lwd_v);
    const double lw_net = static_cast<double>(col.lwn_v);
    check_law(std::abs(lw_net) < 1.5 && std::abs(lw_dn - sigma_T4) < 2.0,
              "Kirchhoff isothermal optically thick atmosphere: lw_net ~ 0 & lw_dn ~ sigma*T^4",
              "lw_net=" + fmt_fix(lw_net, 3) + ", lw_dn-sT4=" + fmt_fix(lw_dn - sigma_T4, 3));

    // Unified surface/radiation albedo check across bare soil, snow, sea-ice, forest, urban
    struct Regime { const char* name; echo::Real lm, ice, swe, snage, forf, urbf, alb; };
    const Regime regimes[] = {
        {"bare_land",  1.0f, 0.0f,   0.0f, 0.0f, 0.0f, 0.0f, 0.22f},
        {"fresh_snow", 1.0f, 0.0f, 150.0f, 0.5f, 0.0f, 0.0f, 0.20f},
        {"forest_snw", 1.0f, 0.0f, 150.0f, 1.0f, 0.8f, 0.0f, 0.16f},
        {"urban",      1.0f, 0.0f,   0.0f, 0.0f, 0.0f, 0.7f, 0.18f},
        {"sea_ice",    0.0f, 0.9f,   0.0f, 0.0f, 0.0f, 0.0f, 0.18f},
    };
    double max_alb_diff = 0.0;
    for (const auto& r : regimes) {
        LawRadCol rc(20, echo::Real(270.0));
        rc.qv_v.assign(rc.nz, echo::Real(0.0005));  // Sub-saturated clear sky at 270 K
        rc.lm_v = r.lm; rc.ice_v = r.ice; rc.swe_v = r.swe;
        rc.snage_v = r.snage; rc.for_v = r.forf; rc.urb_v = r.urbf; rc.alb_v = r.alb;
        // Solar noon at -95W -> 18:20 UTC
        echo::radiation::compute_radiation_column(rc, rc.nz, 172, 18.33 * 3600.0, true, false);
        const double rad_alb = 1.0 - static_cast<double>(rc.swn_v) / std::max(1.0, static_cast<double>(rc.swd_v));
        const echo::Real f_land = r.lm;
        const echo::Real f_ice  = (echo::Real(1.0) - f_land) * r.ice;
        const echo::Real f_wat  = std::max(echo::Real(0.0), echo::Real(1.0) - f_land - f_ice);
        const echo::Real mu0_l = echo::radiation::cosine_solar_zenith(rc.lat_deg(), rc.lon_deg(), 172, 18.33 * 3600.0);
        const double sfc_alb = static_cast<double>(echo::surface::compute_surface_albedo(
            f_land, f_ice, f_wat, r.alb, r.swe, r.snage, r.forf, r.urbf,
            echo::Real(-1.0), echo::Real(240.0), mu0_l));
        max_alb_diff = std::max(max_alb_diff, std::abs(rad_alb - sfc_alb));
    }
    check_law(max_alb_diff < 1.0e-3,
              "Unified NCH-R4 rad_albedo == sfc_albedo across 5 surface regimes",
              "max|diff|=" + fmt_sci(max_alb_diff));
}

// ============================================================================
// 2. Clausius-Clapeyron Phase-Safe esat_phase(T > T0) == esat_liquid
// ============================================================================
void test_clausius_clapeyron_esat_phase() {
    std::cout << "[Law 2] Clausius-Clapeyron esat_phase(T>T0)==esat_liquid & continuity\n";
    bool warm_exact = true;
    double max_warm_err = 0.0;
    for (double T = 273.16; T <= 310.0; T += 2.5) {
        const double es_p = static_cast<double>(echo::surface::esat_phase(static_cast<echo::Real>(T), true));
        const double es_l = static_cast<double>(echo::microphysics::esat_liquid(static_cast<echo::Real>(T)));
        const double err = std::abs(es_p - es_l);
        max_warm_err = std::max(max_warm_err, err);
        if (err > 1.0e-4 * es_l) warm_exact = false;
    }
    const double es_cold_p = static_cast<double>(echo::surface::esat_phase(echo::Real(260.0), true));
    const double es_cold_i = static_cast<double>(echo::microphysics::esat_ice(echo::Real(260.0)));
    const double cold_err = std::abs(es_cold_p - es_cold_i);
    const double es_m = static_cast<double>(echo::surface::esat_phase(echo::Real(273.149), true));
    const double es_p = static_cast<double>(echo::surface::esat_phase(echo::Real(273.151), true));
    const double jump_rel = std::abs(es_p - es_m) / es_p;

    check_law(warm_exact && cold_err <= 1.0e-4 * es_cold_i && jump_rel < 1.0e-3,
              "esat_phase(T>T0)==esat_liquid, esat_phase(T<T0)==esat_ice, C0 at 273.15 K",
              "warm_err=" + fmt_sci(max_warm_err) + ", jump_rel=" + fmt_sci(jump_rel));
}

// ============================================================================
// 3. P3 -> Surface Precip Conservation (NCH-S4 Handshake)
// ============================================================================
void test_p3_to_surface_precip_conservation() {
    std::cout << "[Law 3] P3->Surface step_precip_rain/ice Conservation & Reset\n";
    echo::GridConfig gcfg;
    gcfg.nx = 4; gcfg.ny = 4; gcfg.nz = 16; gcfg.n_ens = 1; gcfg.ng = 1;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 8000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);
    echo::State state(gcfg);

    auto h_qi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qi);
    auto h_ni  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.ni);
    auto h_th  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.theta_p);
    auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qv);
    auto h_lm  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.land_mask);
    auto h_swe = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.snow_swe);
    auto h_ts  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_skin);
    auto h_tso = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_soil);
    auto h_qso = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.q_soil);

    const int ny_tot = gcfg.ny_tot();
    const int nx_tot = gcfg.nx_tot();
    for (int j = 0; j < ny_tot; ++j) {
        for (int i = 0; i < nx_tot; ++i) {
            h_lm(j, i) = echo::Real(1.0);
            h_swe(0, j, i) = echo::Real(30.0);
            h_ts(0, j, i) = echo::Real(266.0);
            for (int l = 0; l < 4; ++l) {
                h_tso(0, l, j, i) = echo::Real(268.0);
                h_qso(0, l, j, i) = echo::Real(0.25);
            }
            for (int k = 0; k < gcfg.nz; ++k) {
                h_th(0, k, j, i) = echo::Real(-25.0);
                h_qv(0, k, j, i) = echo::Real(0.0015);
                if (k < 4) {
                    h_qi(0, k, j, i) = echo::StorageReal(0.0040f);
                    h_ni(0, k, j, i) = echo::StorageReal(1.0e3f);
                }
            }
        }
    }
    Kokkos::deep_copy(state.qi, h_qi);
    Kokkos::deep_copy(state.ni, h_ni);
    Kokkos::deep_copy(state.theta_p, h_th);
    Kokkos::deep_copy(state.qv, h_qv);
    Kokkos::deep_copy(state.sfc.land_mask, h_lm);
    Kokkos::deep_copy(state.sfc.snow_swe, h_swe);
    Kokkos::deep_copy(state.sfc.t_skin, h_ts);
    Kokkos::deep_copy(state.sfc.t_soil, h_tso);
    Kokkos::deep_copy(state.sfc.q_soil, h_qso);

    echo::ModelConfig mcfg;
    mcfg.enable_surface = true;
    echo::microphysics::step_p3(grid, ref, mcfg, state, 60.0);

    auto h_spi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.step_precip_ice);
    auto h_pi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.precip_ice);
    auto h_swe_mid = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.snow_swe);
    const int jc = gcfg.ng + 1, ic = gcfg.ng + 1;
    const double step_ice = static_cast<double>(h_spi(0, jc, ic));
    const double cum_ice  = static_cast<double>(h_pi(0, jc, ic));
    const double swe_before_sfc = static_cast<double>(h_swe_mid(0, jc, ic));

    echo::surface::step_surface(grid, ref, mcfg, state, 60.0);
    auto h_spi_after = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.step_precip_ice);
    auto h_swe_after = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.snow_swe);
    const double step_ice_after = static_cast<double>(h_spi_after(0, jc, ic));
    const double swe_after_sfc  = static_cast<double>(h_swe_after(0, jc, ic));

    check_law(step_ice > 0.0 && std::abs(step_ice - cum_ice) < 1.0e-5 &&
              std::abs(swe_before_sfc - 30.0) < 1.0e-5 &&
              step_ice_after == 0.0 &&
              swe_after_sfc > 30.0,
              "NCH-S4 P3->step_precip_ice->surface_layer handoff without double-counting",
              "step_ice=" + fmt_sci(step_ice) + ", after=" + fmt_sci(step_ice_after) +
                  ", dSWE=" + fmt_sci(swe_after_sfc - 30.0));
}

// ============================================================================
// 4. Canopy Snow Sublimation & C1 4L Soil Freeze-Thaw Conservation (P2-SFC2)
// ============================================================================
void test_canopy_subl_and_soil_freeze_thaw() {
    std::cout << "[Law 4] Canopy Snow Sublimation & C1 4L Soil Freeze-Thaw Conservation\n";
    LawSfcCol c;
    c.forest_v = echo::Real(0.85);
    c.swe_v = echo::Real(80.0);
    c.tsnow0_v = echo::Real(266.0);
    c.tsnow1_v = echo::Real(267.0);
    c.tveg_v = echo::Real(266.0);
    c.tskin_v = echo::Real(266.0);
    c.th1_v = echo::Real(266.0);
    c.qv1_v = echo::Real(0.0005);
    c.u1_v = echo::Real(6.0);
    c.swd_v = echo::Real(220.0);
    c.swn_v = echo::Real(160.0);
    c.lwd_v = echo::Real(220.0);
    for (int step = 0; step < 30; ++step) {
        echo::surface::step_surface_column(c, echo::Real(60.0));
    }
    const double d_swe = 80.0 - static_cast<double>(c.swe_v);
    const double subl_err = std::abs(d_swe - c.cum_snow_subl);
    check_law(c.cum_snow_subl > 1.0e-4 && d_swe > 1.0e-4 && subl_err < 1.0e-3,
              "Canopy snow sublimation conserves SWE (dSWE == cum_snow_subl)",
              "dSWE=" + fmt_sci(d_swe) + ", subl=" + fmt_sci(c.cum_snow_subl));

    LawSfcCol s_warm, s_mid, s_cold;
    for (auto* p : {&s_warm, &s_mid, &s_cold}) {
        p->swe_v = echo::Real(0.0);
        p->forest_v = echo::Real(0.0);
        p->qsoil[0] = echo::Real(0.35);
        p->qsoil[1] = echo::Real(0.35);
        p->swd_v = echo::Real(0.0);
        p->swn_v = echo::Real(0.0);
        p->lwd_v = echo::Real(220.0);
        p->th1_v = echo::Real(265.0);
    }
    s_warm.tsoil[0] = echo::Real(273.5); s_warm.tskin_v = echo::Real(273.5);
    s_mid.tsoil[0]  = echo::Real(272.15); s_mid.tskin_v  = echo::Real(272.15);
    s_cold.tsoil[0] = echo::Real(270.5); s_cold.tskin_v = echo::Real(270.5);

    echo::surface::step_surface_column(s_warm, echo::Real(60.0));
    echo::surface::step_surface_column(s_mid,  echo::Real(60.0));
    echo::surface::step_surface_column(s_cold, echo::Real(60.0));

    const double dT_warm = std::abs(static_cast<double>(s_warm.tsoil[0]) - 273.5);
    const double dT_mid  = std::abs(static_cast<double>(s_mid.tsoil[0])  - 272.15);
    const double dT_cold = std::abs(static_cast<double>(s_cold.tsoil[0]) - 270.5);
    check_law(dT_mid < 0.35 * dT_warm && dT_mid < 0.35 * dT_cold && std::isfinite(dT_mid),
              "C1 4L soil freeze-thaw latent curtain buffers T_soil at 272.15 K",
              "dT_warm=" + fmt_sci(dT_warm) + ", dT_mid=" + fmt_sci(dT_mid) + ", dT_cold=" + fmt_sci(dT_cold));
}

// ============================================================================
// 5. Anderson Snow Compaction g-Scaling (P8-SFC1)
// ============================================================================
void test_anderson_snow_compaction() {
    std::cout << "[Law 5] Anderson (1976) Snow Compaction g-Scaling (14-day 120mm pack)\n";
    LawSfcCol c;
    c.swe_v = echo::Real(120.0);
    c.rhosn_v = echo::Real(100.0);
    c.tsnow0_v = echo::Real(265.0);
    c.tsnow1_v = echo::Real(267.0);
    c.tskin_v = echo::Real(265.0);
    c.th1_v = echo::Real(265.0);
    c.qv1_v = echo::Real(0.0018);
    c.swd_v = echo::Real(0.0);
    c.swn_v = echo::Real(0.0);
    c.lwd_v = echo::Real(240.0);
    c.tsoil[0] = echo::Real(271.0);
    for (int s = 0; s < 672; ++s) {
        echo::surface::step_surface_column(c, echo::Real(1800.0));
    }
    const double rho_14d = static_cast<double>(c.rhosn_v);
    check_law(rho_14d >= 180.0 && rho_14d <= 350.0,
              "14-day 120mm cold snowpack compacts to physical density [180, 350] kg/m^3",
              "rho_14d=" + fmt_fix(rho_14d, 2) + " kg/m^3");
}

// ============================================================================
// 6. BF16 / P3 Mass & Enthalpy Closure (NCH-M3)
// ============================================================================
void test_p3_enthalpy_closure() {
    std::cout << "[Law 6] P3 Column Mass & Moist Enthalpy Closure (NCH-M3)\n";
    echo::GridConfig gcfg;
    gcfg.nx = 3; gcfg.ny = 3; gcfg.nz = 20; gcfg.n_ens = 1; gcfg.ng = 1;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 10000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);
    echo::State state(gcfg);

    auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qv);
    auto h_qc  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qc);
    auto h_nc  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.nc);
    auto h_qi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qi);
    auto h_ni  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.ni);
    auto h_rho = ref.host_rho_bar();
    auto h_pi  = ref.host_pi_bar();
    auto h_thb = ref.host_theta_bar();
    auto h_dz  = grid.host_dz_s();

    const int jc = gcfg.ng + 1, ic = gcfg.ng + 1;
    for (int k = 4; k < 12; ++k) {
        h_qv(0, k, jc, ic) = echo::Real(0.008);
        h_qc(0, k, jc, ic) = echo::StorageReal(0.0005f);
        h_nc(0, k, jc, ic) = echo::StorageReal(1.0e8f);
        h_qi(0, k, jc, ic) = echo::StorageReal(0.0002f);
        h_ni(0, k, jc, ic) = echo::StorageReal(1.0e4f);
    }
    Kokkos::deep_copy(state.qv, h_qv);
    Kokkos::deep_copy(state.qc, h_qc);
    Kokkos::deep_copy(state.nc, h_nc);
    Kokkos::deep_copy(state.qi, h_qi);
    Kokkos::deep_copy(state.ni, h_ni);

    auto calc_budget = [&](double& water_col, double& mse_col) {
        auto qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qv);
        auto qc  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qc);
        auto qr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qr);
        auto qi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qi);
        const bool has_qi2 = (state.qi2.size() > 0);
        auto qi2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, has_qi2 ? state.qi2 : state.qi);
        auto thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.theta_p);
        auto pr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.precip_rain);
        auto pi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.precip_ice);
        water_col = static_cast<double>(pr(0, jc, ic)) + static_cast<double>(pi(0, jc, ic));
        mse_col = -echo::phys::Lf * static_cast<double>(pi(0, jc, ic));
        for (int k = 0; k < gcfg.nz; ++k) {
            const double dm = static_cast<double>(h_rho(k, jc, ic)) * static_cast<double>(h_dz(k, jc, ic));
            const double q_v = static_cast<double>(qv(0, k, jc, ic));
            const double q_c = static_cast<double>(qc(0, k, jc, ic));
            const double q_r = static_cast<double>(qr(0, k, jc, ic));
            const double q_i = static_cast<double>(qi(0, k, jc, ic)) +
                               (has_qi2 ? static_cast<double>(qi2(0, k, jc, ic)) : 0.0);
            const double T_k = (static_cast<double>(h_thb(k, jc, ic)) + static_cast<double>(thp(0, k, jc, ic))) *
                               static_cast<double>(h_pi(k, jc, ic));
            water_col += dm * (q_v + q_c + q_r + q_i);
            mse_col   += dm * (echo::phys::cp * T_k + echo::phys::Lv * q_v - echo::phys::Lf * q_i);
        }
    };

    double w0 = 0.0, e0 = 0.0, w1 = 0.0, e1 = 0.0;
    calc_budget(w0, e0);
    echo::ModelConfig mcfg;
    mcfg.enable_surface = false;
    echo::microphysics::step_p3(grid, ref, mcfg, state, 10.0);
    calc_budget(w1, e1);

    const double w_rel = std::abs(w1 - w0) / std::max(1.0e-6, w0);
    const double e_rel = std::abs(e1 - e0) / std::max(1.0, std::abs(e0));
    check_law(w_rel < 1.0e-3 && e_rel < 1.0e-3,
              "P3 10s step conserves column total water & moist enthalpy",
              "w_rel=" + fmt_sci(w_rel) + ", e_rel=" + fmt_sci(e_rel));
}

// ============================================================================
// 7. Frozen-Lake h_ice Preservation (P7-SFC1)
// ============================================================================
void test_frozen_lake_hice_preservation() {
    std::cout << "[Law 7] Frozen-Lake h_ice Preservation from ice_frac (P7-SFC1)\n";
    LawSfcCol c;
    c.lm_v = echo::Real(0.0);
    c.lake_d_v = echo::Real(25.0);
    c.ice_v = echo::Real(0.85);
    c.lake_hice_v = echo::Real(0.0);
    c.sst_v = echo::Real(273.15);
    c.th1_v = echo::Real(260.0);
    c.tskin_v = echo::Real(262.0);
    c.lwd_v = echo::Real(210.0);
    echo::surface::step_surface_column(c, echo::Real(60.0));
    check_law(static_cast<double>(c.lake_hice_v) > 0.05 && static_cast<double>(c.tskin_v) < 273.0,
              "Frozen inland lake with ice_frac=0.85 preserves/initializes h_ice > 0.05 m",
              "h_ice=" + fmt_fix(static_cast<double>(c.lake_hice_v), 3) + " m, T_skin=" +
                  fmt_fix(static_cast<double>(c.tskin_v), 2) + " K");
}

// ============================================================================
// 8. Alpine z0_snow Slope Independence (P6-SFC1)
// ============================================================================
void test_alpine_z0_snow_independence() {
    std::cout << "[Law 8] Open Alpine Deep-Snow z0_snow Independence from Bare z0_land (P6-SFC1)\n";
    LawSfcCol c_smooth, c_rough;
    for (auto* p : {&c_smooth, &c_rough}) {
        p->lm_v = echo::Real(1.0);
        p->swe_v = echo::Real(200.0);
        p->forest_v = echo::Real(0.0);
        p->urban_v = echo::Real(0.0);
        p->tsnow0_v = echo::Real(266.0);
        p->tsnow1_v = echo::Real(267.0);
        p->tskin_v = echo::Real(266.0);
        p->th1_v = echo::Real(266.0);
        p->u1_v = echo::Real(10.0);
    }
    c_smooth.z0l_v = echo::Real(0.05);
    c_rough.z0l_v  = echo::Real(0.50);
    echo::surface::step_surface_column(c_smooth, echo::Real(60.0));
    echo::surface::step_surface_column(c_rough,  echo::Real(60.0));
    const double du10 = std::abs(static_cast<double>(c_smooth.u10_v) - static_cast<double>(c_rough.u10_v));
    const double dus  = std::abs(static_cast<double>(c_smooth.us_v)  - static_cast<double>(c_rough.us_v));
    check_law(du10 < 1.0e-5 && dus < 1.0e-5,
              "Open deep snow u10m & ustar independent of bare-ground z0_land",
              "du10=" + fmt_sci(du10) + ", dus=" + fmt_sci(dus));
}

// ============================================================================
// 9. PBL Kh Smoke Vertical Mixing & Conservation (P12-PHYS1)
// ============================================================================
void test_pbl_smoke_mixing() {
    std::cout << "[Law 9] PBL Kh Smoke Vertical Mixing & Mass Conservation (P12-PHYS1)\n";
    LawPBLCol col(24, echo::Real(1.0), echo::Real(0.10), true);
    col.qsmk_v[0] = echo::Real(1.0e-4);
    double m0 = 0.0;
    for (int k = 0; k < col.nz; ++k) {
        m0 += static_cast<double>(col.rhob_v[k]) * static_cast<double>(col.dzs_m[k]) * static_cast<double>(col.qsmk_v[k]);
    }
    for (int s = 0; s < 5; ++s) {
        echo::turbulence::step_pbl_scalars_and_tke_column(col, col.nz, 30.0, echo::Real(2000.0), true, true);
    }
    double m1 = 0.0;
    bool nonneg = true;
    for (int k = 0; k < col.nz; ++k) {
        const double qk = static_cast<double>(col.qsmk_v[k]);
        if (qk < -1.0e-12) nonneg = false;
        m1 += static_cast<double>(col.rhob_v[k]) * static_cast<double>(col.dzs_m[k]) * qk;
    }
    const double rel_err = std::abs(m1 - m0) / std::max(1.0e-12, m0);
    check_law(nonneg && rel_err < 1.0e-4 && static_cast<double>(col.qsmk_v[1]) > 1.0e-6,
              "PBL Kh vertically mixes q_smoke, preserves positivity & column mass",
              "qsmk[1]=" + fmt_sci(static_cast<double>(col.qsmk_v[1])) + ", mass_rel=" + fmt_sci(rel_err));
}

// ============================================================================
// 10. Galilean-Invariant f_rough 0-ULP Water Invariance (WIND-PBL1)
// ============================================================================
void test_galilean_f_rough_water_invariance() {
    std::cout << "[Law 10] Galilean f_rough 0-ULP Water Invariance (WIND-PBL1)\n";
    LawPBLCol w1(24, echo::Real(0.0), echo::Real(0.001), false);
    LawPBLCol w2(24, echo::Real(0.0), echo::Real(0.800), false);
    for (int k = 0; k < 24; ++k) {
        w1.u_v[k] = echo::Real(6.0) + echo::Real(0.25) * static_cast<echo::Real>(k);
        w2.u_v[k] = w1.u_v[k];
    }
    echo::turbulence::step_pbl_scalars_and_tke_column(w1, w1.nz, 30.0, echo::Real(2000.0), true, true);
    echo::turbulence::step_pbl_scalars_and_tke_column(w2, w2.nz, 30.0, echo::Real(2000.0), true, true);

    bool exact_0ulp = (std::memcmp(&w1.pblh_v, &w2.pblh_v, sizeof(echo::Real)) == 0);
    for (int k = 0; k < 24; ++k) {
        if (std::memcmp(&w1.km_v[k], &w2.km_v[k], sizeof(echo::Real)) != 0 ||
            std::memcmp(&w1.kh_v[k], &w2.kh_v[k], sizeof(echo::Real)) != 0 ||
            std::memcmp(&w1.thp_v[k], &w2.thp_v[k], sizeof(echo::Real)) != 0) {
            exact_0ulp = false;
            break;
        }
    }
    check_law(exact_0ulp,
              "Over open water (land_mask==0), PBL km/kh/thp/pblh are 0-ULP Galilean & z0_land invariant");
}

// ============================================================================
// 11. v5.4.0 Nocturnal SBL LLJ Coupling & Warm-Front Un-Stalling
// ============================================================================
void test_v540_sbl_llj_coupling_and_taper() {
    std::cout << "[Law 11] v5.4.0 Nocturnal SBL LLJ Coupling & Warm-Front Un-Stalling\n";

    // 11a. v5.4.3 F4b: Unstable-only (wtv0 > 0) arithmetic Km_t(k=0->1) boosts daytime CBL momentum
    //      mixing while keeping nocturnal SBL & neutral (wtv0 <= 0) exact 0-ULP Patankar harmonic!
    struct LawMomCol {
        std::vector<echo::Real> rho_v, km_v, dzs_v, dzw_v, vel_v;
        echo::Real wtv0_val;
        ECHO_INLINE echo::SolverReal rho(int k) const  { return static_cast<echo::SolverReal>(rho_v[k]); }
        ECHO_INLINE echo::SolverReal km(int k) const   { return static_cast<echo::SolverReal>(km_v[k]); }
        ECHO_INLINE echo::SolverReal dz_s(int k) const { return static_cast<echo::SolverReal>(dzs_v[k]); }
        ECHO_INLINE echo::SolverReal dz_w(int kh) const { return static_cast<echo::SolverReal>(dzw_v[kh]); }
        ECHO_INLINE echo::Real& vel(int k)             { return vel_v[k]; }
        ECHO_INLINE echo::Real wtv0() const            { return wtv0_val; }
    };
    const int nz = 12;
    auto make_llj = [&](echo::Real wtv0_v, bool uniform_calm) {
        LawMomCol m;
        m.rho_v.assign(nz, echo::Real(1.2));
        m.dzs_v.assign(nz, echo::Real(40.0));
        m.dzw_v.assign(nz + 1, echo::Real(40.0));
        m.km_v.assign(nz, uniform_calm ? echo::Real(0.02) : echo::Real(3.5));
        m.km_v[0] = uniform_calm ? echo::Real(0.02) : echo::Real(0.08);
        m.vel_v.assign(nz, echo::Real(12.0));
        m.vel_v[0] = echo::Real(2.0);
        m.wtv0_val = wtv0_v;
        return m;
    };
    auto m_sbl  = make_llj(echo::Real(-0.02), false);
    auto m_neut = make_llj(echo::Real(0.00),  false);
    auto m_cbl  = make_llj(echo::Real(+0.02), false);
    auto m_cbl_smem = m_cbl;
    const int mom_floats = echo::turbulence::pbl_mom_smem_floats_per_thread(nz);
    std::vector<echo::Real> m_smem(static_cast<size_t>(mom_floats) * 4u, echo::Real(0.0));
    echo::turbulence::step_pbl_momentum_column(m_sbl,  nz, 60.0, echo::SolverReal(0.0), echo::SolverReal(0.02));
    echo::turbulence::step_pbl_momentum_column(m_neut, nz, 60.0, echo::SolverReal(0.0), echo::SolverReal(0.02));
    echo::turbulence::step_pbl_momentum_column(m_cbl,  nz, 60.0, echo::SolverReal(0.0), echo::SolverReal(0.02));
    echo::turbulence::step_pbl_momentum_column_smem(m_cbl_smem, m_smem.data(), 1, 4, nz, 60.0, echo::SolverReal(0.0), echo::SolverReal(0.02));

    auto m_calm_sbl = make_llj(echo::Real(-0.02), true);
    auto m_calm_cbl = make_llj(echo::Real(+0.02), true);
    echo::turbulence::step_pbl_momentum_column(m_calm_sbl, nz, 60.0, echo::SolverReal(0.0), echo::SolverReal(0.02));
    echo::turbulence::step_pbl_momentum_column(m_calm_cbl, nz, 60.0, echo::SolverReal(0.0), echo::SolverReal(0.02));
    const bool sbl_neut_0ulp = (std::memcmp(&m_sbl.vel_v[0], &m_neut.vel_v[0], sizeof(echo::Real)) == 0);
    const bool calm_0ulp     = (std::memcmp(&m_calm_sbl.vel_v[0], &m_calm_cbl.vel_v[0], sizeof(echo::Real)) == 0);
    const bool smem_0ulp     = (std::memcmp(&m_cbl.vel_v[0], &m_cbl_smem.vel_v[0], sizeof(echo::Real)) == 0);

    check_law(sbl_neut_0ulp && calm_0ulp && smem_0ulp &&
                  m_sbl.vel_v[0] < echo::Real(2.15) &&
                  m_cbl.vel_v[0] > m_sbl.vel_v[0] + echo::Real(0.40),
              "v5.4.3 F4b unstable-only k=0->1 arithmetic Km_t boosts CBL while keeping SBL/neutral 0-ULP harmonic (+SMEM 0-ULP)",
              "u0_sbl=" + fmt_fix(static_cast<double>(m_sbl.vel_v[0]), 3) +
                  " vs u0_cbl=" + fmt_fix(static_cast<double>(m_cbl.vel_v[0]), 3));

    // 11b. WIND-SBL2 n2_sfc taper under strong shear (u* > 0.25) lifts k=0 Km vs calm night
    LawPBLCol calm_sbl(24, echo::Real(1.0), echo::Real(0.10), false);
    calm_sbl.hfx_v  = echo::Real(-25.0);
    calm_sbl.lhfx_v = echo::Real(0.0);
    calm_sbl.us_v   = echo::Real(0.12);
    for (int k = 0; k < 24; ++k) {
        calm_sbl.thb_v[k] = echo::Real(285.0) + echo::Real(0.004) * calm_sbl.zs_m[k];
        calm_sbl.u_v[k]   = echo::Real(2.0) + echo::Real(0.3) * static_cast<echo::Real>(k);
        calm_sbl.tke_v[k] = echo::Real(0.25);
    }
    LawPBLCol windy_sbl = calm_sbl;
    windy_sbl.us_v = echo::Real(0.50);
    for (int k = 0; k < 24; ++k) windy_sbl.u_v[k] = echo::Real(6.0) + echo::Real(0.6) * static_cast<echo::Real>(k);
    echo::turbulence::step_pbl_scalars_and_tke_column(calm_sbl, calm_sbl.nz, 60.0, echo::Real(2000.0), true, true);
    echo::turbulence::step_pbl_scalars_and_tke_column(windy_sbl, windy_sbl.nz, 60.0, echo::Real(2000.0), true, true);
    check_law(windy_sbl.km_v[0] > echo::Real(3.0) * calm_sbl.km_v[0] && calm_sbl.km_v[0] < echo::Real(0.4),
              "WIND-SBL2 n2_sfc taper releases strong-shear SBL Km(0) while preserving calm-night decoupling",
              "km0_calm=" + fmt_fix(static_cast<double>(calm_sbl.km_v[0]), 3) +
                  ", km0_windy=" + fmt_fix(static_cast<double>(windy_sbl.km_v[0]), 3));

    // 11c. v5.4.1 SBL k=0 calibration for z_1 = 10 m: keeps Kh(0) >= 0.06 m^2/s when z_1 < 16 m
    //      so nocturnal clear-sky cooling is not trapped in a 20 m slab.
    LawPBLCol z10_sbl = calm_sbl;
    z10_sbl.zs_m[0] = echo::Real(10.0);
    z10_sbl.zw_m[1] = echo::Real(20.0);
    z10_sbl.dzs_m[0] = echo::Real(20.0);
    z10_sbl.dzw_m[0] = echo::Real(10.0);
    z10_sbl.dzw_m[1] = z10_sbl.zs_m[1] - z10_sbl.zs_m[0];
    z10_sbl.tke_v[0] = echo::Real(0.005);
    echo::turbulence::step_pbl_scalars_and_tke_column(z10_sbl, z10_sbl.nz, 60.0, echo::Real(2000.0), true, true);
    check_law(z10_sbl.kh_v[0] >= echo::Real(0.0599),
              "v5.4.1 SBL k=0 calibration floors Kh(0) >= 0.06 m^2/s for z_1=10m",
              "kh0_z10=" + fmt_fix(static_cast<double>(z10_sbl.kh_v[0]), 4));
}

// ============================================================================
// 12. v5.4.0 Low-Cloud Protection, Sunrise Entrainment & Daytime CBL Momentum
// ============================================================================
void test_v540_low_cloud_and_cbl_momentum() {
    std::cout << "[Law 12] v5.4.0 Low-Cloud Protection, Sunrise Entrainment & Daytime CBL Momentum\n";

    // 12a. v5.4.2 cb2002_cloud_pdf ceiling: reverted to 0.85 for subgrid-only layers (q_cond <= 1e-6,
    //      default allow_overcast_lift=false) while preserving 0.85 -> 0.95 lift for resolved clouds (q_cond > 1e-6)
    echo::Real cf_05 = 0, ql_05 = 0, cf_20_sub = 0, ql_20_sub = 0, cf_20_res = 0, ql_20_res = 0;
    echo::Real cf_edge = 0, ql_edge = 0;
    echo::turbulence::cb2002_cloud_pdf(echo::Real(-2.2), cf_edge,   ql_edge);
    echo::turbulence::cb2002_cloud_pdf(echo::Real(0.5),  cf_05,     ql_05);
    echo::turbulence::cb2002_cloud_pdf(echo::Real(2.0),  cf_20_sub, ql_20_sub);
    echo::turbulence::cb2002_cloud_pdf(echo::Real(2.0),  cf_20_res, ql_20_res, true);
    check_law(cf_edge == echo::Real(0.0) && cf_05 <= echo::Real(0.85) &&
                  cf_20_sub <= echo::Real(0.8501) && cf_20_sub >= echo::Real(0.849) &&
                  cf_20_res > echo::Real(0.94) && cf_20_res <= echo::Real(0.9501),
              "v5.4.2 cb2002_cloud_pdf caps subgrid-only cf at 0.85 while keeping 0.95 lift for resolved q_cond>1e-6",
              "cf(0.5)=" + fmt_fix(static_cast<double>(cf_05), 3) +
                  ", cf_sub(2.0)=" + fmt_fix(static_cast<double>(cf_20_sub), 3) +
                  ", cf_res(2.0)=" + fmt_fix(static_cast<double>(cf_20_res), 3));

    // 12b. PBL-1 capping-inversion dry entrainment: gated OFF for RH>88%/qc>1e-6 & zero sunrise shock (+1 W/m^2)
    auto make_cap_col = [&](echo::Real hfx_val, echo::Real rh_bl, echo::Real qc_bl) {
        LawPBLCol c(24, echo::Real(1.0), echo::Real(0.03), false);
        c.hfx_v  = hfx_val;
        c.lhfx_v = echo::Real(10.0);
        c.us_v   = echo::Real(0.35);
        for (int k = 0; k < 24; ++k) {
            const double z = static_cast<double>(c.zs_m[k]);
            c.thb_v[k] = (z < 600.0) ? echo::Real(288.0) : static_cast<echo::Real>(292.0 + 0.005 * (z - 600.0));
            const double T_k = static_cast<double>(c.thb_v[k] * c.pib_v[k]);
            const double p_k = echo::phys::p0 * std::pow(static_cast<double>(c.pib_v[k]), echo::phys::cp / echo::phys::Rd);
            const double qs  = static_cast<double>(echo::turbulence::pbl_qsat_liquid(
                static_cast<echo::Real>(T_k), static_cast<echo::Real>(p_k)));
            c.qv_v[k]  = (z < 600.0) ? static_cast<echo::Real>(static_cast<double>(rh_bl) * qs)
                                     : static_cast<echo::Real>(0.20 * qs);
            c.qc_v[k]  = (z < 600.0) ? qc_bl : echo::Real(0.0);
            c.tke_v[k] = echo::Real(0.35);
            c.u_v[k]   = echo::Real(8.0);
        }
        return c;
    };
    auto c_sunrise = make_cap_col(echo::Real(1.0), echo::Real(0.75), echo::Real(0.0));
    const double qv_sun_0 = static_cast<double>(c_sunrise.qv_v[0]);
    echo::turbulence::step_pbl_scalars_and_tke_column(c_sunrise, c_sunrise.nz, 60.0, echo::Real(2000.0), true, true);
    const double dqv_sunrise = std::abs(static_cast<double>(c_sunrise.qv_v[0]) - qv_sun_0);
    check_law(dqv_sunrise < 1.0e-4,
              "PBL-1 smooth convective-onset shear_ent prevents sunrise (+1 W/m^2) drying shock",
              "|dqv0|=" + fmt_sci(dqv_sunrise));

    // 12c. WIND-PBL1 daytime smooth-plains CBL momentum mixing (z0=0.03 m, land_mask=1):
    //      physical Km/Kh coupling (> 0.45) on land vs 0-ULP open-water invariance.
    LawPBLCol c_plains(24, echo::Real(1.0), echo::Real(0.03), false);
    c_plains.hfx_v  = echo::Real(150.0);
    c_plains.lhfx_v = echo::Real(60.0);
    c_plains.us_v   = echo::Real(0.40);
    for (int k = 0; k < 24; ++k) {
        const double z = static_cast<double>(c_plains.zs_m[k]);
        c_plains.thb_v[k] = (z < 1000.0) ? echo::Real(295.0) : static_cast<echo::Real>(300.0 + 0.005 * (z - 1000.0));
        c_plains.u_v[k]   = echo::Real(6.0) + echo::Real(0.3) * static_cast<echo::Real>(k);
        c_plains.tke_v[k] = echo::Real(0.50);
    }
    echo::turbulence::step_pbl_scalars_and_tke_column(c_plains, c_plains.nz, 60.0, echo::Real(2000.0), true, true);
    const double km_kh_ratio = static_cast<double>(c_plains.km_v[3]) / std::max(1.0e-6, static_cast<double>(c_plains.kh_v[3]));
    check_law(km_kh_ratio > 0.45 && km_kh_ratio < 1.25,
              "WIND-PBL1 couples smooth-plains daytime CBL Km to Kh (physical Pr_t)",
              "Km[3]=" + fmt_fix(static_cast<double>(c_plains.km_v[3]), 2) +
                  ", Kh[3]=" + fmt_fix(static_cast<double>(c_plains.kh_v[3]), 2) +
                  ", Km/Kh=" + fmt_fix(km_kh_ratio, 3));

    // 12d. Radiation cloud-topped BL h_pbl_eff >= 600 m floor preserves shallow stratus SW attenuation
    struct LawRadTkeCol : LawRadCol {
        std::vector<echo::Real> tke_v;
        LawRadTkeCol(int n, echo::Real T_iso) : LawRadCol(n, T_iso), tke_v(n, echo::Real(0.35)) {}
        ECHO_INLINE echo::Real tke(int k) const { return tke_v[k]; }
    };
    LawRadTkeCol r_380(20, echo::Real(282.0));
    for (int k = 0; k < 20; ++k) {
        r_380.dz_m[k] = echo::Real(120.0);
        const double p_k = echo::phys::p0 * std::pow(static_cast<double>(r_380.pi_v[k]), echo::phys::cp / echo::phys::Rd);
        const double qs  = static_cast<double>(echo::radiation::qsat_liquid(echo::Real(282.0), static_cast<echo::Real>(p_k)));
        r_380.qv_v[k] = (k < 4) ? static_cast<echo::Real>(0.97 * qs) : static_cast<echo::Real>(0.25 * qs);
        r_380.qc_v[k] = (k == 2 || k == 3) ? echo::Real(5.0e-6) : echo::Real(0.0);
    }
    LawRadTkeCol r_600 = r_380;
    r_380.pblh_v = echo::Real(380.0);
    r_600.pblh_v = echo::Real(600.0);
    echo::radiation::compute_radiation_column(r_380, r_380.nz, 339, 15.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column(r_600, r_600.nz, 339, 15.0 * 3600.0, true, true);
    const double dsw_floor = std::abs(static_cast<double>(r_380.swd_v - r_600.swd_v));
    check_law(dsw_floor < 1.0 && r_380.swd_v > echo::Real(0.0),
              "Cloud-topped BL h_pbl_eff >= 600 m floor prevents shallow-stratus SW optical collapse",
              "SW(380m)=" + fmt_fix(static_cast<double>(r_380.swd_v), 2) +
                  ", SW(600m)=" + fmt_fix(static_cast<double>(r_600.swd_v), 2));
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::initialize(argc, argv);
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::cout << "=== ECHO Layer-2 Universal Physics Laws ===\n";
        test_kirchhoff_and_unified_albedo();
        test_clausius_clapeyron_esat_phase();
        test_p3_to_surface_precip_conservation();
        test_canopy_subl_and_soil_freeze_thaw();
        test_anderson_snow_compaction();
        test_p3_enthalpy_closure();
        test_frozen_lake_hice_preservation();
        test_alpine_z0_snow_independence();
        test_pbl_smoke_mixing();
        test_galilean_f_rough_water_invariance();
        test_v540_sbl_llj_coupling_and_taper();
        test_v540_low_cloud_and_cbl_momentum();
    }
    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "=== Summary: " << g_pass << " PASS, " << g_fail << " FAIL ("
              << fmt_fix(elapsed_s, 3) << " s) ===\n";
    Kokkos::finalize();
    return (g_fail == 0) ? 0 : 1;
}
