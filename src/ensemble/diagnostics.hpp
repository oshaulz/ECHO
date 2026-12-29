#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"

namespace echo::ensemble {

// Bourgouin (2000) physical precipitation type codes
enum class PrecipType : int {
    None         = 0,
    Rain         = 1,
    FreezingRain = 2,
    IcePellets   = 3,
    Snow         = 4
};

// On-GPU severe-weather, winter-hazard, convective-environment, and swept-swath diagnostics
struct EnsembleDiagnostics {
    // Core instantaneous radar, rotation, instability & winter fields (n_ens, ny_tot, nx_tot)
    View3D<Real> dbz_comp;       // Composite radar reflectivity [dBZ]
    View3D<Real> dbz_1km;        // Lowest-altitude (~1 km AGL) reflectivity [dBZ]
    View3D<Real> uh_2_5;         // Mid-level 2-5 km Updraft Helicity [m^2 s^-2]
    View3D<Real> uh_0_3;         // Low-level 0-3 km Updraft Helicity [m^2 s^-2]
    View3D<Real> cape;           // Surface-Based CAPE (SBCAPE) [J kg^-1]
    View3D<Real> sbcin;          // Surface-Based CIN [J kg^-1] (<= 0)
    View3D<Real> mlcape;         // Mixed-Layer CAPE (lowest 1 km parcel) [J kg^-1]
    View3D<Real> lcl_m;          // Surface-parcel LCL height [m AGL]
    View3D<Real> pwat_mm;        // Column precipitable water [mm]
    View3D<Real> srh_0_1;        // 0-1 km Bunkers Storm-Relative Helicity [m^2 s^-2]
    View3D<Real> srh_0_3;        // 0-3 km Bunkers Storm-Relative Helicity [m^2 s^-2]
    View3D<Real> shear_0_6;      // 0-6 km Bulk Wind Shear magnitude [m s^-1]
    View3D<Real> stp;            // Fixed-layer Significant Tornado Parameter [dimensionless]
    View3D<Real> gust_10m;       // Diagnostic 10m wind gust envelope (PBL + downdraft) [m s^-1]
    View3D<Real> hail_diam_mm;   // P3 prognostic surface hail diameter [mm]
    View3D<Real> hail_ke;        // Oblique hail kinetic energy flux [J m^-2]
    View3D<Real> lightning_rate; // McCaul et al. (2009) flash-rate density [flashes km^-2 (5min)^-1]
    View3D<Real> slr;            // P3-informed Snow-to-Liquid Ratio [dimensionless]
    View3D<Real> ptype;          // Bourgouin (2000) precipitation type code (0..4)

    // Continuous swept-maximum severe swaths & cumulative winter hazard totals (n_ens, ny_tot, nx_tot)
    View3D<Real> swath_uh_2_5;     // Swept max 2-5 km UH [m^2 s^-2]
    View3D<Real> swath_uh_0_3;     // Swept max 0-3 km UH [m^2 s^-2]
    View3D<Real> swath_w_up;       // Swept max updraft vertical velocity [m s^-1]
    View3D<Real> swath_w_dn;       // Swept max downdraft magnitude (-w) [m s^-1]
    View3D<Real> swath_gust_10m;   // Swept max 10m wind gust [m s^-1]
    View3D<Real> swath_dbz;        // Swept max composite reflectivity [dBZ]
    View3D<Real> swath_hail_mm;    // Swept max P3 hail diameter [mm]
    View3D<Real> swath_lightning;  // Swept max lightning flash rate [flashes km^-2 (5min)^-1]
    View3D<Real> fzra_accum_mm;    // Cumulative freezing-rain ice accretion [mm]
    View3D<Real> snow_accum_cm;    // Cumulative P3 snowfall depth (using live P3 SLR) [cm]

    // Internal previous precip snapshots for exact incremental FZRA / P3 snowfall accumulation
    View3D<Real> prev_precip_rain;
    View3D<Real> prev_precip_ice;

    // Ensemble-mean 500 hPa grid-relative winds (ny_tot, nx_tot) [m s^-1], -999.0f where p_sfc < 500 hPa
    View2D<Real> u500_mean;
    View2D<Real> v500_mean;

    EnsembleDiagnostics() = default;

    explicit EnsembleDiagnostics(const GridConfig& cfg) {
        const int ne = cfg.n_ens;
        const int ny = cfg.ny_tot();
        const int nx = cfg.nx_tot();
        dbz_comp       = View3D<Real>("diag.dbz_comp", ne, ny, nx);
        dbz_1km        = View3D<Real>("diag.dbz_1km", ne, ny, nx);
        uh_2_5         = View3D<Real>("diag.uh_2_5", ne, ny, nx);
        uh_0_3         = View3D<Real>("diag.uh_0_3", ne, ny, nx);
        cape           = View3D<Real>("diag.cape", ne, ny, nx);
        sbcin          = View3D<Real>("diag.sbcin", ne, ny, nx);
        mlcape         = View3D<Real>("diag.mlcape", ne, ny, nx);
        lcl_m          = View3D<Real>("diag.lcl_m", ne, ny, nx);
        pwat_mm        = View3D<Real>("diag.pwat_mm", ne, ny, nx);
        srh_0_1        = View3D<Real>("diag.srh_0_1", ne, ny, nx);
        srh_0_3        = View3D<Real>("diag.srh_0_3", ne, ny, nx);
        shear_0_6      = View3D<Real>("diag.shear_0_6", ne, ny, nx);
        stp            = View3D<Real>("diag.stp", ne, ny, nx);
        gust_10m       = View3D<Real>("diag.gust_10m", ne, ny, nx);
        hail_diam_mm   = View3D<Real>("diag.hail_diam_mm", ne, ny, nx);
        hail_ke        = View3D<Real>("diag.hail_ke", ne, ny, nx);
        lightning_rate = View3D<Real>("diag.lightning_rate", ne, ny, nx);
        slr            = View3D<Real>("diag.slr", ne, ny, nx);
        ptype          = View3D<Real>("diag.ptype", ne, ny, nx);

        swath_uh_2_5     = View3D<Real>("diag.swath_uh_2_5", ne, ny, nx);
        swath_uh_0_3     = View3D<Real>("diag.swath_uh_0_3", ne, ny, nx);
        swath_w_up       = View3D<Real>("diag.swath_w_up", ne, ny, nx);
        swath_w_dn       = View3D<Real>("diag.swath_w_dn", ne, ny, nx);
        swath_gust_10m   = View3D<Real>("diag.swath_gust_10m", ne, ny, nx);
        swath_dbz        = View3D<Real>("diag.swath_dbz", ne, ny, nx);
        swath_hail_mm    = View3D<Real>("diag.swath_hail_mm", ne, ny, nx);
        swath_lightning  = View3D<Real>("diag.swath_lightning", ne, ny, nx);
        fzra_accum_mm    = View3D<Real>("diag.fzra_accum_mm", ne, ny, nx);
        snow_accum_cm    = View3D<Real>("diag.snow_accum_cm", ne, ny, nx);
        prev_precip_rain = View3D<Real>("diag.prev_pr_rain", ne, ny, nx);
        prev_precip_ice  = View3D<Real>("diag.prev_pr_ice", ne, ny, nx);
        u500_mean        = View2D<Real>("diag.u500_mean", ny, nx);
        v500_mean        = View2D<Real>("diag.v500_mean", ny, nx);

        reset_swaths();
        Kokkos::deep_copy(fzra_accum_mm, Real(0.0));
        Kokkos::deep_copy(snow_accum_cm, Real(0.0));
        Kokkos::deep_copy(prev_precip_rain, Real(0.0));
        Kokkos::deep_copy(prev_precip_ice, Real(0.0));
        Kokkos::deep_copy(u500_mean, Real(-999.0));
        Kokkos::deep_copy(v500_mean, Real(-999.0));
    }

    // Reset swept-maximum swaths (e.g. at forecast start or hourly swath window reset)
    void reset_swaths() {
        Kokkos::deep_copy(swath_uh_2_5, Real(0.0));
        Kokkos::deep_copy(swath_uh_0_3, Real(0.0));
        Kokkos::deep_copy(swath_w_up, Real(0.0));
        Kokkos::deep_copy(swath_w_dn, Real(0.0));
        Kokkos::deep_copy(swath_gust_10m, Real(0.0));
        Kokkos::deep_copy(swath_dbz, Real(-30.0));
        Kokkos::deep_copy(swath_hail_mm, Real(0.0));
        Kokkos::deep_copy(swath_lightning, Real(0.0));
    }
};

// Blahak (2007) / Thompson (2008) smooth wet-growth & melting-layer ice dielectric factor:
// blends dry-ice dielectric (0.208*(0.8 + 0.5*(rho_eff/900))) smoothly toward liquid-coat (0.96)
// via f_wet in [0, 1] when melting (T_k > 271.15 K) or wet-growth riming
// (fr > 0.70, rho_r > 600, T_k > 263.15 K, q_liq = qc+qr > 0.5 g/kg).
// Exact 0.0 dB shift (f_wet == 0) for default T_k = 263.15 K, q_liq = 0.0 and dry snow.
ECHO_INLINE double compute_p3_ice_rime_boost(double fr, double rho_r, double rho_eff,
                                             double T_k = 263.15, double q_liq = 0.0) {
    const double rime_boost_dry = 0.208 * (0.8 + 0.5 * (rho_eff / 900.0));
    const double tm     = Kokkos::max(0.0, Kokkos::min(1.0, (T_k - 271.15) / 4.0));
    const double s_melt = tm * tm * (3.0 - 2.0 * tm);
    const double f_melt = (0.5 + 0.5 * fr) * s_melt;

    const double w_fr  = Kokkos::max(0.0, Kokkos::min(1.0, (fr - 0.70) / 0.25));
    const double w_rho = Kokkos::max(0.0, Kokkos::min(1.0, (rho_r - 600.0) / 250.0));
    const double w_T   = Kokkos::max(0.0, Kokkos::min(1.0, (T_k - 263.15) / 8.0));
    const double w_q   = Kokkos::max(0.0, Kokkos::min(1.0, (q_liq - 5.0e-4) / 2.0e-3));
    const double f_wg  = w_fr * w_rho * w_T * w_q;

    const double f_wet = Kokkos::max(f_melt, f_wg);
    constexpr double k_wet = 0.96;
    return (1.0 - f_wet) * rime_boost_dry + f_wet * k_wet;
}

// Device-inline linear Rayleigh reflectivity factor Ze [mm^6 m^-3] for one P3 ice category
ECHO_INLINE double compute_p3_ice_ze_mm6_m3(Real rho, Real qi, Real qir, Real bir, Real ni,
                                            Real T_k = Real(263.15), Real q_liq = Real(0.0)) {
    constexpr Real q_tiny = Real(1.0e-10);
    if (qi <= q_tiny) return 0.0;
    double ni_eff = Kokkos::max(1.0, static_cast<double>(ni));
    double fr = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(qir) / static_cast<double>(qi)));
    double rho_r = (bir > Real(1.0e-15) && qir > q_tiny)
                       ? Kokkos::max(50.0, Kokkos::min(900.0, static_cast<double>(qir) / static_cast<double>(bir)))
                       : 300.0;
    double rho_eff = (1.0 - fr) * 100.0 + fr * rho_r;
    double m_i = static_cast<double>(qi) / ni_eff;
    double d_eq_w = Kokkos::cbrt(6.0 * m_i / (phys::pi_num * phys::rho_w));
    // Smith (1984) / Field et al. (2005) / Thompson-P3 calibrated melted-equivalent diameter cap
    // conserving qi: prevents wispy 0.02-0.10 g/kg snow/virga with low aggregated ni from painting
    // false 18-28 dBZ fringes (gives ~8.5 dBZ at 0.05 g/kg, ~18.5 dBZ at 0.2 g/kg, ~30 dBZ at 1.0 g/kg),
    // while smoothly opening to 11 mm & exponential PSD (psd_fac -> 18) for dense rimed graupel/hail!
    double iwc_g = Kokkos::max(1.0e-6, static_cast<double>(rho) * static_cast<double>(qi) * 1000.0);
    // Field et al. (2005) / Thompson (2008) cold-anvil temperature taper anchored at T_ref = -10 C:
    // exact 0.0 dB change for all winter snow (T >= -10 C) & 7-arg radar-inverse callers,
    // while trimming cold -35..-50 C cirrus/anvil reflectivity inflation by -8..-13 dB.
    double dT_anvil = Kokkos::max(-40.0, Kokkos::min(0.0, static_cast<double>(T_k) - 263.15));
    double t_anvil_fac = Kokkos::exp(0.025 * dT_anvil);
    double d_snow_cap = Kokkos::max(0.10e-3, Kokkos::min(0.95e-3, 0.72e-3 * Kokkos::pow(iwc_g, 0.22) * t_anvil_fac));
    double d_eq_cap = d_snow_cap + 10.0e-3 * (fr * fr) * Kokkos::max(0.0, (rho_eff - 200.0) / 700.0);
    if (d_eq_w > d_eq_cap) {
        d_eq_w = d_eq_cap;
        ni_eff = static_cast<double>(qi) / ((phys::pi_num / 6.0) * phys::rho_w * (d_eq_w * d_eq_w * d_eq_w));
    }
    double n_vol = static_cast<double>(rho) * ni_eff;
    double rime_boost = compute_p3_ice_rime_boost(
        fr, rho_r, rho_eff, static_cast<double>(T_k), static_cast<double>(q_liq));
    double psd_fac = 6.0 + 12.0 * fr;  // Gamma mu~1.5 snow aggregates (6) -> exponential graupel/hail (18)
    double d_i2 = d_eq_w * d_eq_w;
    return psd_fac * rime_boost * n_vol * (d_i2 * d_i2 * d_i2) * 1.0e18;
}

// Device-inline linear Rayleigh reflectivity factor Ze [mm^6 m^-3] for P3 rain
ECHO_INLINE double compute_p3_rain_ze_mm6_m3(Real rho, Real qr, Real nr) {
    constexpr Real q_tiny = Real(1.0e-10);
    if (qr <= q_tiny) return 0.0;
    double nr_eff = Kokkos::max(1.0, static_cast<double>(nr));
    double m_r = static_cast<double>(qr) / nr_eff;
    double d_r = Kokkos::cbrt(6.0 * m_r / (phys::pi_num * phys::rho_w));
    // v5.4.3 (#367): Cap mean-volume raindrop diameter at 2.5 mm (collisional breakup limit) conserving qr
    if (d_r > 2.5e-3) {
        d_r = 2.5e-3;
        nr_eff = static_cast<double>(qr) / ((phys::pi_num / 6.0) * phys::rho_w * (d_r * d_r * d_r));
    }
    double n_vol = static_cast<double>(rho) * nr_eff;
    double d_r2 = d_r * d_r;
    return 20.0 * n_vol * (d_r2 * d_r2 * d_r2) * 1.0e18;
}

// Device-inline 3D Rayleigh radar reflectivity [dBZ] from P3 rain & rimed/unrimed ice moments
// Optional T_k [K] (default 263.15 K = -10 C -> exact 0.0 dB shift for winter snow & 7-arg callers)
// and q_liq = qc + qr [kg/kg] (default 0.0) apply cold-anvil taper & Blahak/Thompson wet-hail dielectric.
ECHO_INLINE Real compute_p3_reflectivity_dbz(Real rho, Real qr, Real nr,
                                             Real qi, Real qir, Real bir, Real ni,
                                             Real T_k = Real(263.15), Real q_liq = Real(0.0)) {
    const double ze_mm6_m3 = compute_p3_rain_ze_mm6_m3(rho, qr, nr) +
                             compute_p3_ice_ze_mm6_m3(rho, qi, qir, bir, ni, T_k, q_liq);
    if (ze_mm6_m3 <= 1.0e-3) return Real(-30.0);
    return static_cast<Real>(10.0 * Kokkos::log10(ze_mm6_m3));
}

// 2-category P3 overload adding Cat-2 Rayleigh/Mie Ze linearly (Z_tot = Z_rain + Z_ice1 + Z_ice2)
ECHO_INLINE Real compute_p3_reflectivity_dbz(Real rho, Real qr, Real nr,
                                             Real qi, Real qir, Real bir, Real ni,
                                             Real qi2, Real qir2, Real bir2, Real ni2,
                                             Real T_k = Real(263.15), Real q_liq = Real(0.0)) {
    const double ze_mm6_m3 = compute_p3_rain_ze_mm6_m3(rho, qr, nr) +
                             compute_p3_ice_ze_mm6_m3(rho, qi, qir, bir, ni, T_k, q_liq) +
                             compute_p3_ice_ze_mm6_m3(rho, qi2, qir2, bir2, ni2, T_k, q_liq);
    if (ze_mm6_m3 <= 1.0e-3) return Real(-30.0);
    return static_cast<Real>(10.0 * Kokkos::log10(ze_mm6_m3));
}

// Compute all instantaneous convective, severe-weather, and winter-hazard diagnostics on GPU
void compute_convective_diagnostics(const Grid& grid, const ReferenceState& ref,
                                    const State& state, EnsembleDiagnostics& out);

// Lightweight 0-stack swath-only diagnostics (dbz, uh, gust, hail, lightning, slr, ptype):
// skips parcel-lift CAPE/MLCAPE/CIN, Bunkers SRH/STP, PWAT, and 500 hPa jet on non-output swath steps.
void compute_swath_only_diagnostics(const Grid& grid, const ReferenceState& ref,
                                    const State& state, EnsembleDiagnostics& out);

// Lightweight continuous swath tracker (call periodically between outputs so storms never
// slip between snapshots): updates swept max UH/w/gust/dBZ/hail/lightning & FZRA/snowfall totals.
void update_hazard_swaths(const Grid& grid, const ReferenceState& ref,
                          const State& state, EnsembleDiagnostics& out);

// Reset all swept-maximum severe-weather hazard swaths (e.g. for hourly or post-boost swath
// windows) without altering cumulative winter precipitation totals (fzra_accum_mm, snow_accum_cm).
void reset_hazard_swaths(EnsembleDiagnostics& diag);

// Compute ensemble mean, spread (std dev), and probability of exceeding threshold directly on GPU
void compute_ensemble_stats(const GridConfig& cfg, const View3D<Real>& field3d, Real threshold,
                            View2D<Real>& mean2d, View2D<Real>& spread2d, View2D<Real>& prob2d);

// Probabilistic ensemble verification metrics on interior domain [ng, ng+ny) x [ng, ng+nx)
struct EnsembleProbabilisticMetrics {
    size_t n_valid            = 0;
    double fair_crps          = 0.0;  // Unbiased finite-ensemble Fair CRPS (Ferro 2014)
    double rmse               = 0.0;  // Ensemble-mean RMSE
    double bias               = 0.0;  // Ensemble-mean bias
    double spread_raw         = 0.0;  // Unbiased sample RMS spread
    double spread_corrected   = 0.0;  // Fortin (2014) finite-M corrected RMS spread
    double spread_skill_ratio = 0.0;  // spread_corrected / rmse (ideal == 1.0)
};

// Compute Fair CRPS and Spread-Skill metrics comparing a 3D ensemble field (n_ens, ny_tot, nx_tot)
// against a 2D verifying truth field (ny_tot, nx_tot) over the interior domain.
EnsembleProbabilisticMetrics compute_ensemble_prob_metrics(const GridConfig& cfg,
                                                           const View3D<Real>& field3d,
                                                           const View2D<Real>& truth2d);

// Compute Brier Score & Brier Skill Score (BSS = 1 - BS / BS_ref) for 2D forecast probability
// view (ny_tot, nx_tot) vs 2D truth view (ny_tot, nx_tot) at exceedance threshold.
double compute_brier_skill_score(const GridConfig& cfg,
                                 const View2D<Real>& prob2d,
                                 const View2D<Real>& truth2d,
                                 Real threshold,
                                 double* out_bs = nullptr,
                                 double* out_bs_ref = nullptr,
                                 double climo_rate = -1.0);

}  // namespace echo::ensemble
