#pragma once

// Lean Operational Land/Soil DA (CaLDAS/HRRR) + Cloud/Ceilometer/GOES-IR Analysis.
// 0 B extra 3D VRAM, 100% n_ens == 1 & n_ens >= 2 parity, strictly CUDA-clean.

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "dynamics/boundary.hpp"
#include "ensemble/letkf.hpp"
#include "io/radar_p3_inverse.hpp"
#include "physics/microphysics/p3.hpp"
#include "physics/radiation/radiation_column.hpp"
#include "physics/surface/surface_column.hpp"
#include <cmath>
#include <cstdint>
#include <vector>

namespace echo::io {

namespace detail {

using Policy2DRight = Kokkos::MDRangePolicy<
    ExecSpace,
    Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;

inline Policy2DRight make_cloud_soil_policy_2d(int ny, int nx) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    return Policy2DRight({0, 0}, {ny, nx}, {4, 32});
#else
    return Policy2DRight({0, 0}, {ny, nx});
#endif
}

struct CeilObsDev {
    float x_m, y_m, h_topo_m, ceil_m;
    int is_clear; // 1 = ClrSky (SKC/CLR/FEW), 0 = Ceil (BKN/OVC)
    ECHO_INLINE CeilObsDev() : x_m(0.0f), y_m(0.0f), h_topo_m(0.0f), ceil_m(0.0f), is_clear(0) {}
    KOKKOS_DEFAULTED_FUNCTION CeilObsDev(const CeilObsDev&) = default;
    KOKKOS_DEFAULTED_FUNCTION CeilObsDev& operator=(const CeilObsDev&) = default;
};

struct SoilStatsAccum {
    int n_soil_cols;
    int n_noct_soil_cols;
    int n_thermal_cols;
    double sum_abs_dw;
    ECHO_INLINE SoilStatsAccum() : n_soil_cols(0), n_noct_soil_cols(0), n_thermal_cols(0), sum_abs_dw(0.0) {}
    KOKKOS_DEFAULTED_FUNCTION SoilStatsAccum(const SoilStatsAccum&) = default;
    KOKKOS_DEFAULTED_FUNCTION SoilStatsAccum& operator=(const SoilStatsAccum&) = default;
    ECHO_INLINE void operator+=(const SoilStatsAccum& o) {
        n_soil_cols      += o.n_soil_cols;
        n_noct_soil_cols += o.n_noct_soil_cols;
        n_thermal_cols   += o.n_thermal_cols;
        sum_abs_dw       += o.sum_abs_dw;
    }
};

struct CloudStatsAccum {
    int n_goes_cleared, n_metar_cleared, n_stratus_built;
    ECHO_INLINE CloudStatsAccum() : n_goes_cleared(0), n_metar_cleared(0), n_stratus_built(0) {}
    KOKKOS_DEFAULTED_FUNCTION CloudStatsAccum(const CloudStatsAccum&) = default;
    KOKKOS_DEFAULTED_FUNCTION CloudStatsAccum& operator=(const CloudStatsAccum&) = default;
    ECHO_INLINE void operator+=(const CloudStatsAccum& o) {
        n_goes_cleared  += o.n_goes_cleared;
        n_metar_cleared += o.n_metar_cleared;
        n_stratus_built += o.n_stratus_built;
    }
};

ECHO_INLINE Real cloud_qsat_at(Real T_k, Real pi_k, Real p0_r, Real cp_rd) {
    const Real p_k  = p0_r * Kokkos::pow(pi_k, cp_rd);
    const Real es_k = (T_k >= Real(263.15)) ? microphysics::esat_liquid(T_k) : microphysics::esat_ice(T_k);
    return microphysics::qsat_from_es(es_k, p_k);
}

ECHO_INLINE float smoothstep01(float lo, float hi, float x) {
    const float t = Kokkos::max(0.0f, Kokkos::min(1.0f, (x - lo) / Kokkos::max(1.0e-6f, hi - lo)));
    return t * t * (3.0f - 2.0f * t);
}

// Compact-support 5th-order Gaspari & Cohn (1999) radial correlation function (exact 1 at r=0, C^2 decay to exact 0 at r >= 2c).
ECHO_INLINE float gaspari_cohn_5th(float r, float c) {
    if (c <= 0.0f) return 0.0f;
    const float q = Kokkos::max(0.0f, r / c);
    if (q >= 2.0f) return 0.0f;
    const float q2 = q * q;
    const float q3 = q2 * q;
    if (q <= 1.0f) {
        return Kokkos::max(0.0f, 1.0f - (5.0f / 3.0f) * q2 + (5.0f / 8.0f) * q3 + 0.5f * q2 * q2 - 0.25f * q3 * q2);
    }
    return Kokkos::max(
        0.0f,
        4.0f - 5.0f * q + (5.0f / 3.0f) * q2 + (5.0f / 8.0f) * q3 - 0.5f * q2 * q2 + (1.0f / 12.0f) * q3 * q2 -
            (2.0f / (3.0f * q)));
}

template <typename V4S>
ECHO_INLINE void scale_p3_moment_cell(const V4S& view, int e, int k, int gj, int gi, float keep) {
    if (keep <= 0.0f) {
        view(e, k, gj, gi) = StorageReal(0.0f);
        return;
    }
    const float cur = static_cast<float>(view(e, k, gj, gi));
    const float nxt = keep * cur;
    view(e, k, gj, gi) = StorageReal((Kokkos::isfinite(nxt) && nxt > 1.0e-35f) ? nxt : 0.0f);
}

// Moment-preserving proportional condensate & moisture attenuation: scales mass, number, rime,
// and 3M 6th-moment Zi identically by (1 - alpha_clr) so mean particle mass q/n, rime density qir/bir,
// and Gamma shape mu_i are invariant (P3-DA1).
template <typename V4, typename V4S>
ECHO_INLINE bool atten_cloud_cell(int e, int k, int gj, int gi, Real alpha_clr, Real qcap,
                                  bool cap_qv, bool clear_rain, bool has_2cat,
                                  bool has_3mom, bool has_3mom_cat2,
                                  const V4& qv, const V4S& qc, const V4S& nc, const V4S& qr, const V4S& nr,
                                  const V4S& qi, const V4S& qir, const V4S& bir, const V4S& ni,
                                  const V4S& qi2, const V4S& qir2, const V4S& bir2, const V4S& ni2,
                                  const V4S& zi1, const V4S& zi2) {
    const float a_f = Kokkos::max(0.0f, Kokkos::min(1.0f, static_cast<float>(alpha_clr)));
    if (a_f <= 1.0e-5f) return false;
    const float keep = (a_f >= 0.99999f) ? 0.0f : (1.0f - a_f);
    const bool hit = (static_cast<Real>(qc(e, k, gj, gi)) > Real(1.0e-7) ||
                      static_cast<Real>(qi(e, k, gj, gi)) > Real(1.0e-7) ||
                      (has_2cat && static_cast<Real>(qi2(e, k, gj, gi)) > Real(1.0e-7)) ||
                      (clear_rain && static_cast<Real>(qr(e, k, gj, gi)) > Real(1.0e-7)) ||
                      (cap_qv && qv(e, k, gj, gi) > qcap));
    scale_p3_moment_cell(qc,  e, k, gj, gi, keep);
    scale_p3_moment_cell(nc,  e, k, gj, gi, keep);
    scale_p3_moment_cell(qi,  e, k, gj, gi, keep);
    scale_p3_moment_cell(qir, e, k, gj, gi, keep);
    scale_p3_moment_cell(bir, e, k, gj, gi, keep);
    scale_p3_moment_cell(ni,  e, k, gj, gi, keep);
    if (has_3mom) {
        scale_p3_moment_cell(zi1, e, k, gj, gi, keep);
    }
    if (has_2cat) {
        scale_p3_moment_cell(qi2,  e, k, gj, gi, keep);
        scale_p3_moment_cell(qir2, e, k, gj, gi, keep);
        scale_p3_moment_cell(bir2, e, k, gj, gi, keep);
        scale_p3_moment_cell(ni2,  e, k, gj, gi, keep);
        if (has_3mom_cat2) {
            scale_p3_moment_cell(zi2, e, k, gj, gi, keep);
        }
    }
    if (clear_rain) {
        scale_p3_moment_cell(qr, e, k, gj, gi, keep);
        scale_p3_moment_cell(nr, e, k, gj, gi, keep);
    }
    if (cap_qv && qv(e, k, gj, gi) > qcap) {
        const Real a_r = static_cast<Real>(a_f);
        qv(e, k, gj, gi) = (a_f >= 0.99999f) ? qcap : (qv(e, k, gj, gi) - a_r * (qv(e, k, gj, gi) - qcap));
    }
    return hit;
}

template <typename V4, typename V4S>
ECHO_INLINE bool clear_cloud_cell(int e, int k, int gj, int gi, Real qcap, bool cap_qv, bool clear_rain,
                                  bool has_2cat, bool has_3mom, bool has_3mom_cat2,
                                  const V4& qv, const V4S& qc, const V4S& nc, const V4S& qr, const V4S& nr,
                                  const V4S& qi, const V4S& qir, const V4S& bir, const V4S& ni,
                                  const V4S& qi2, const V4S& qir2, const V4S& bir2, const V4S& ni2,
                                  const V4S& zi1, const V4S& zi2) {
    const bool hit = (static_cast<Real>(qc(e, k, gj, gi)) > Real(1.0e-7) ||
                      static_cast<Real>(qi(e, k, gj, gi)) > Real(1.0e-7) ||
                      (has_2cat && static_cast<Real>(qi2(e, k, gj, gi)) > Real(1.0e-7)) ||
                      (cap_qv && qv(e, k, gj, gi) > qcap));
    qc(e, k, gj, gi)  = StorageReal(0.0f); nc(e, k, gj, gi)  = StorageReal(0.0f);
    qi(e, k, gj, gi)  = StorageReal(0.0f); qir(e, k, gj, gi) = StorageReal(0.0f);
    bir(e, k, gj, gi) = StorageReal(0.0f); ni(e, k, gj, gi)  = StorageReal(0.0f);
    if (has_3mom) {
        zi1(e, k, gj, gi) = StorageReal(0.0f);
    }
    if (has_2cat) {
        qi2(e, k, gj, gi)  = StorageReal(0.0f); qir2(e, k, gj, gi) = StorageReal(0.0f);
        bir2(e, k, gj, gi) = StorageReal(0.0f); ni2(e, k, gj, gi)  = StorageReal(0.0f);
        if (has_3mom_cat2) {
            zi2(e, k, gj, gi) = StorageReal(0.0f);
        }
    }
    if (clear_rain) { qr(e, k, gj, gi) = StorageReal(0.0f); nr(e, k, gj, gi) = StorageReal(0.0f); }
    if (cap_qv && qv(e, k, gj, gi) > qcap) qv(e, k, gj, gi) = qcap;
    return hit;
}

}  // namespace detail

struct CaldasSoilStats {
    int n_soil_cols = 0;
    int n_noct_soil_cols = 0;
    int n_thermal_cols = 0;
    double mean_abs_dw = 0.0;
};
struct CloudAnalysisStats { int n_goes_cleared_cols = 0, n_metar_cleared_cols = 0, n_stratus_built_cols = 0; };

// 1. CaLDAS / HRRR Screen-Level (dT2m, dQ2m) -> (q_soil, t_soil, t_skin) Feedback
//    d_t2m_in / d_q2m_in: (ne_inc, ny, nx) interior 2m increments (ne_inc == 1 broadcast or == n_ens).
template <typename IncView3D>
inline CaldasSoilStats apply_caldas_soil_moisture_feedback_impl(
    const Grid& grid, const ReferenceState& ref,
    const IncView3D& d_t2m_in, const IncView3D& d_q2m_in, State& state,
    const View3D<Real>& precip_1h_mm, Real theta_wilt, Real theta_fc,
    int day_of_year = -1, double utc_hour = -1.0) {

    CaldasSoilStats out;
    const int ne = grid.cfg.n_ens, nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne_inc = static_cast<int>(d_t2m_in.extent(0));
    if (ne <= 0 || nz <= 0 || ny <= 0 || nx <= 0 || (ne_inc != 1 && ne_inc != ne) ||
        static_cast<int>(d_t2m_in.extent(1)) != ny || static_cast<int>(d_t2m_in.extent(2)) != nx) {
        return out;
    }
    const bool has_q = (static_cast<int>(d_q2m_in.extent(0)) == ne_inc &&
                        static_cast<int>(d_q2m_in.extent(1)) == ny && static_cast<int>(d_q2m_in.extent(2)) == nx);
    const bool has_p1h = (precip_1h_mm.size() > 0 && static_cast<int>(precip_1h_mm.extent(0)) >= ne &&
                          static_cast<int>(precip_1h_mm.extent(1)) >= ny + 2 * ng &&
                          static_cast<int>(precip_1h_mm.extent(2)) >= nx + 2 * ng);

    const Real wilt_r = Kokkos::max(Real(0.02), Kokkos::min(Real(0.35), theta_wilt));
    const Real fc_r   = Kokkos::max(wilt_r + Real(0.05), Kokkos::min(Real(0.55), theta_fc));
    const Real t0_r   = static_cast<Real>(phys::T0), p0_r = static_cast<Real>(phys::p0);
    const Real cp_rd  = static_cast<Real>(phys::cp / phys::Rd), lv_rv = static_cast<Real>(phys::Lv / phys::Rv);
    const bool has_2cat = state.has_p3_2cat();
    const bool has_solar_fallback = (day_of_year >= 1 && utc_hour >= 0.0);

    auto lm = state.sfc.land_mask; auto swe_v = state.sfc.snow_swe; auto sw_dn = state.sfc.sw_down;
    auto stype = state.sfc.soil_type;
    auto urban_f = state.sfc.urban_frac;
    const bool has_urban = (urban_f.size() > 0 && static_cast<int>(urban_f.extent(0)) >= ny + 2 * ng &&
                            static_cast<int>(urban_f.extent(1)) >= nx + 2 * ng);
    auto t2m_v = state.sfc.t2m;    auto q2m_v = state.sfc.q2m;      auto u10_v = state.sfc.u10m;
    auto v10_v = state.sfc.v10m;   auto tskin = state.sfc.t_skin;   auto tsoil = state.sfc.t_soil;
    auto tveg  = state.sfc.t_veg;  auto tsnow0 = state.sfc.t_snow0; auto tsnow1 = state.sfc.t_snow1;
    auto qsoil = state.sfc.q_soil; auto pip = state.pi_p;           auto qc = state.qc; auto qi = state.qi;
    auto qi2 = state.qi2;
    auto pibar = ref.pi_bar;       auto rhobar = ref.rho_bar;       auto dz_s = grid.dz_s;
    auto lat_v = grid.lat;         auto lon_v  = grid.lon;

    detail::SoilStatsAccum acc;
    Kokkos::parallel_reduce(
        "da.caldas_soil_feedback", detail::make_cloud_soil_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i, detail::SoilStatsAccum& lacc) {
            const int gj = ng + j, gi = ng + i;
            const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), lm(gj, gi)));
            if (f_land <= Real(0.01)) return;

            const int st = stype(gj, gi);
            Real wilt_loc = wilt_r, fc_loc = fc_r;
            if (st >= 1 && st <= 12) {
                const surface::UsdaSoilProps sp = surface::usda_soil_props(st);
                wilt_loc = sp.theta_wilt;
                fc_loc   = sp.theta_fc;
            }
            const Real span_loc = Kokkos::max(Real(0.05), fc_loc - wilt_loc);

            for (int e = 0; e < ne; ++e) {
                const int ei = (ne_inc == 1) ? 0 : e;
                const Real dt2 = Kokkos::max(Real(-8.0), Kokkos::min(Real(8.0), d_t2m_in(ei, j, i)));
                const Real dq2 = has_q ? Kokkos::max(Real(-4.0e-3), Kokkos::min(Real(4.0e-3), d_q2m_in(ei, j, i))) : Real(0.0);
                if (Kokkos::abs(dt2) < Real(1.0e-7) && Kokkos::abs(dq2) < Real(1.0e-9)) continue;

                const Real swe = swe_v(e, gj, gi), t0_old = tsoil(e, 0, gj, gi);
                Real swd = sw_dn(e, gj, gi);
                if ((!Kokkos::isfinite(swd) || swd <= Real(1.0e-6)) && has_solar_fallback) {
                    // Exact Spencer (1971) / WMO solar ephemeris clear-sky SW_dn fallback at cold-start t=0
                    // (matches radiation_column.hpp:solar_ephemeris including equation of time & eccentricity).
                    const double utc_sec = utc_hour * 3600.0;
                    double decl = 0.0, eot_hr = 0.0, ecc = 1.0;
                    radiation::solar_ephemeris(day_of_year, utc_sec, decl, eot_hr, ecc);
                    const double mu0 = static_cast<double>(
                        radiation::cosine_solar_zenith(lat_v(gj, gi), lon_v(gj, gi), day_of_year, utc_sec));
                    if (mu0 > 0.0) {
                        const double trans = Kokkos::min(0.82, 0.78 * Kokkos::exp(-0.14 / Kokkos::max(0.10, mu0)));
                        swd = static_cast<Real>(1361.0 * ecc * mu0 * trans);
                    } else {
                        swd = Real(0.0);
                    }
                }

                // Multi-layer T_soil(0..2), 2-layer snowpack (t_snow0, t_snow1),
                // exact coastal f_land-scaled t_skin, and uncapped protruding canopy t_veg.
                // v5.3.5 DA-R4: Preserve 0.95 skin/snowpack coupling (<= 273.15 K melting cap) & full soil
                // weights over snow (has_snow), while restoring 0.75 skin/veg coupling on snow-free land
                // and damping nocturnal (swd <= 50 W/m^2) snow-free soil accumulation across cycled legs.
                if (Kokkos::abs(dt2) >= Real(1.0e-7)) {
                    const bool has_snow = (swe > Real(1.0));
                    const bool is_daytime = (Kokkos::isfinite(swd) && swd > Real(50.0));
                    // SNOW-1 (NCH-A2): Fractional-snow melting cap matching load_init_netcdf:2015
                    // so thin marginal snowpacks do not freeze warm bare-soil fractions to 273.15 K.
                    const Real f_sn = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), swe / Real(25.0)));
                    const Real t_snow_cap = (f_sn >= Real(0.999)) ? t0_r : (t0_r + (Real(1.0) - f_sn) * Real(66.85));
                    const Real t_soil_cap = has_snow ? t_snow_cap : Real(340.0);
                    const Real t_skin_cap = (f_land > Real(0.99)) ? t_soil_cap : Real(340.0);
                    const Real noct_inv_damp = (!has_snow && !is_daytime && dt2 < Real(0.0)) ? Real(0.5) : Real(1.0);
                    const Real w_s0 = (has_snow || is_daytime) ? Real(0.75) : (Real(0.45) * noct_inv_damp);
                    const Real w_s1 = (has_snow || is_daytime) ? Real(0.40) : (Real(0.20) * noct_inv_damp);
                    const Real w_s2 = (has_snow || is_daytime) ? Real(0.15) : (Real(0.05) * noct_inv_damp);
                    const Real t0_new = Kokkos::max(Real(200.0), Kokkos::min(t_soil_cap, t0_old + w_s0 * dt2));
                    tsoil(e, 0, gj, gi) = t0_new;
                    tsoil(e, 1, gj, gi) = Kokkos::max(Real(200.0), Kokkos::min(Real(340.0), tsoil(e, 1, gj, gi) + w_s1 * dt2));
                    tsoil(e, 2, gj, gi) = Kokkos::max(Real(200.0), Kokkos::min(Real(340.0), tsoil(e, 2, gj, gi) + w_s2 * dt2));
                    const Real d_ts_l = (has_snow ? Real(0.95) : Real(0.75)) * dt2;
                    tskin(e, gj, gi)  = Kokkos::max(Real(200.0), Kokkos::min(t_skin_cap, tskin(e, gj, gi) + f_land * d_ts_l));
                    if (has_snow) {
                        if (tsnow0(e, gj, gi) > Real(150.0)) {
                            tsnow0(e, gj, gi) = Kokkos::max(Real(200.0), Kokkos::min(t0_r, tsnow0(e, gj, gi) + d_ts_l));
                        }
                        if (tsnow1(e, gj, gi) > Real(150.0)) {
                            tsnow1(e, gj, gi) = Kokkos::max(Real(200.0), Kokkos::min(t0_r, tsnow1(e, gj, gi) + Real(0.5) * d_ts_l));
                        }
                    }
                    if (tveg(e, gj, gi) > Real(150.0)) {
                        tveg(e, gj, gi) = Kokkos::max(Real(200.0), Kokkos::min(Real(340.0), tveg(e, gj, gi) + d_ts_l));
                    }
                    if (e == 0) lacc.n_thermal_cols += 1;
                }

                // Physical soil moisture gate G_soil in [0, 1]:
                // Daytime Bowen-ratio mode (swd > 100 W/m^2, untouched) + bounded wind-ventilated
                // Bowen-sign-consistent nocturnal mode (swd <= 100 W/m^2).
                if (swe >= Real(1.0) || t0_old <= Real(274.15)) continue;
                if (has_p1h && precip_1h_mm(e, gj, gi) >= Real(0.2)) continue;
                if (!Kokkos::isfinite(swd)) continue;

                // Clausius-Clapeyron Bowen-ratio dRH2
                const Real t2  = Kokkos::max(Real(200.0), Kokkos::min(Real(340.0), t2m_v(e, gj, gi)));
                const Real q2  = Kokkos::max(Real(0.0), q2m_v(e, gj, gi));
                const Real pi0 = Kokkos::max(Real(0.2), pibar(0, gj, gi) + pip(e, 0, gj, gi));
                const Real qs2 = Kokkos::max(Real(1.0e-5), microphysics::qsat_from_es(microphysics::esat_liquid(t2), p0_r * Kokkos::pow(pi0, cp_rd)));
                const Real rh2 = Kokkos::max(Real(0.0), Kokkos::min(Real(1.2), q2 / qs2));
                const Real drh = Kokkos::max(Real(-0.25), Kokkos::min(Real(0.25), (dq2 / qs2) - rh2 * (lv_rv / (t2 * t2)) * dt2));

                if (swd > Real(100.0)) {
                    const Real g_sw = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (swd - Real(100.0)) / Real(300.0)));
                    if (g_sw <= Real(1.0e-6)) continue;

                    Real lwp = Real(0.0);
                    for (int k = 0; k < nz; ++k) {
                        const Real qcond = Kokkos::max(Real(0.0), static_cast<Real>(qc(e, k, gj, gi))) +
                                           Kokkos::max(Real(0.0), static_cast<Real>(qi(e, k, gj, gi))) +
                                           (has_2cat ? Kokkos::max(Real(0.0), static_cast<Real>(qi2(e, k, gj, gi))) : Real(0.0));
                        if (qcond > Real(1.0e-8)) lwp += rhobar(k, gj, gi) * dz_s(k, gj, gi) * qcond;
                    }
                    const Real g_cld = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), Real(1.0) - lwp / Real(0.10)));
                    if (g_cld <= Real(1.0e-5)) continue;

                    const Real u10 = u10_v(e, gj, gi), v10 = v10_v(e, gj, gi);
                    const Real g_ws = Kokkos::max(Real(0.2), Kokkos::min(Real(1.0), Real(1.0) - Kokkos::sqrt(u10 * u10 + v10 * v10) / Real(12.0)));
                    const Real g_soil = f_land * g_sw * g_cld * g_ws;
                    if (g_soil <= Real(1.0e-6)) continue;

                    // Bounded root-zone q_soil(0..2) update in [wilt, fc]
                    const Real dw0 = Kokkos::max(Real(-0.025), Kokkos::min(Real(0.025), g_soil * Real(0.25) * span_loc * drh));
                    if (Kokkos::abs(dw0) <= Real(1.0e-8)) continue;

                    const Real q0_o = qsoil(e, 0, gj, gi), q1_o = qsoil(e, 1, gj, gi), q2_o = qsoil(e, 2, gj, gi);
                    qsoil(e, 0, gj, gi) = Kokkos::max(Kokkos::min(q0_o, wilt_loc), Kokkos::min(Kokkos::max(q0_o, fc_loc), q0_o + dw0));
                    qsoil(e, 1, gj, gi) = Kokkos::max(Kokkos::min(q1_o, wilt_loc), Kokkos::min(Kokkos::max(q1_o, fc_loc), q1_o + Real(0.70) * dw0));
                    qsoil(e, 2, gj, gi) = Kokkos::max(Kokkos::min(q2_o, wilt_loc), Kokkos::min(Kokkos::max(q2_o, fc_loc), q2_o + Real(0.35) * dw0));
                    if (e == 0) { lacc.n_soil_cols += 1; lacc.sum_abs_dw += static_cast<double>(Kokkos::abs(dw0)); }
                } else {
                    // Bounded wind-ventilated Bowen-sign-consistent nocturnal q_soil update:
                    // strictly 0.0 on urban/impervious cells, calm winds (< 2.5 m/s),
                    // same-sign (dT2 * dQ2 >= 0) or tiny innovations, snowpack, frozen soil, or rain.
                    const Real f_urb = (has_urban && Kokkos::isfinite(urban_f(gj, gi)))
                                           ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), urban_f(gj, gi)))
                                           : Real(0.0);
                    if (f_urb >= Real(0.25)) continue;

                    if (!(dt2 * dq2 < Real(0.0)) ||
                        Kokkos::abs(dt2) < Real(0.25) ||
                        Kokkos::abs(dq2) < Real(1.0e-4)) {
                        continue;
                    }

                    const Real u10 = u10_v(e, gj, gi), v10 = v10_v(e, gj, gi);
                    const Real wspd10 = Kokkos::sqrt(u10 * u10 + v10 * v10);
                    if (!Kokkos::isfinite(wspd10) || wspd10 < Real(2.5)) continue;
                    const Real g_vent = static_cast<Real>(detail::smoothstep01(2.5f, 5.0f, static_cast<float>(wspd10)));
                    if (g_vent <= Real(1.0e-6)) continue;
                    const Real g_ws_hi = Kokkos::max(
                        Real(0.2),
                        Kokkos::min(Real(1.0), Real(1.0) - Kokkos::max(Real(0.0), wspd10 - Real(8.0)) / Real(8.0)));

                    Real lwp = Real(0.0);
                    for (int k = 0; k < nz; ++k) {
                        const Real qcond = Kokkos::max(Real(0.0), static_cast<Real>(qc(e, k, gj, gi))) +
                                           Kokkos::max(Real(0.0), static_cast<Real>(qi(e, k, gj, gi))) +
                                           (has_2cat ? Kokkos::max(Real(0.0), static_cast<Real>(qi2(e, k, gj, gi))) : Real(0.0));
                        if (qcond > Real(1.0e-8)) lwp += rhobar(k, gj, gi) * dz_s(k, gj, gi) * qcond;
                    }
                    const Real g_cld = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), Real(1.0) - lwp / Real(0.10)));
                    if (g_cld <= Real(1.0e-5)) continue;

                    const Real g_noct = f_land * (Real(1.0) - f_urb) * g_vent * g_ws_hi * g_cld * Real(0.35);
                    if (g_noct <= Real(1.0e-6)) continue;

                    const Real dw0 = Kokkos::max(Real(-0.008), Kokkos::min(Real(0.008), g_noct * Real(0.25) * span_loc * drh));
                    if (Kokkos::abs(dw0) <= Real(1.0e-8)) continue;

                    const Real q0_o = qsoil(e, 0, gj, gi), q1_o = qsoil(e, 1, gj, gi), q2_o = qsoil(e, 2, gj, gi);
                    qsoil(e, 0, gj, gi) = Kokkos::max(Kokkos::min(q0_o, wilt_loc), Kokkos::min(Kokkos::max(q0_o, fc_loc), q0_o + dw0));
                    qsoil(e, 1, gj, gi) = Kokkos::max(Kokkos::min(q1_o, wilt_loc), Kokkos::min(Kokkos::max(q1_o, fc_loc), q1_o + Real(0.70) * dw0));
                    qsoil(e, 2, gj, gi) = Kokkos::max(Kokkos::min(q2_o, wilt_loc), Kokkos::min(Kokkos::max(q2_o, fc_loc), q2_o + Real(0.35) * dw0));
                    if (e == 0) { lacc.n_noct_soil_cols += 1; lacc.sum_abs_dw += static_cast<double>(Kokkos::abs(dw0)); }
                }
            }
        },
        acc);

    const int n_tot_soil = acc.n_soil_cols + acc.n_noct_soil_cols;
    out.n_soil_cols      = acc.n_soil_cols;
    out.n_noct_soil_cols = acc.n_noct_soil_cols;
    out.n_thermal_cols   = acc.n_thermal_cols;
    out.mean_abs_dw      = (n_tot_soil > 0) ? (acc.sum_abs_dw / static_cast<double>(n_tot_soil)) : 0.0;
    return out;
}

inline CaldasSoilStats apply_caldas_soil_moisture_feedback(
    const Grid& grid, const ReferenceState& ref,
    const View3D<Real>& d_t2m_in, const View3D<Real>& d_q2m_in, State& state,
    const View3D<Real>& precip_1h_mm = View3D<Real>{}, Real theta_wilt = Real(0.10), Real theta_fc = Real(0.36),
    int day_of_year = -1, double utc_hour = -1.0) {
    return apply_caldas_soil_moisture_feedback_impl(
        grid, ref, d_t2m_in, d_q2m_in, state, precip_1h_mm, theta_wilt, theta_fc, day_of_year, utc_hour);
}

inline CaldasSoilStats apply_caldas_soil_moisture_feedback(
    const Grid& grid, const ReferenceState& ref,
    const View2D<Real>& d_t2m_2d, const View2D<Real>& d_q2m_2d, State& state,
    const View3D<Real>& precip_1h_mm = View3D<Real>{}, Real theta_wilt = Real(0.10), Real theta_fc = Real(0.36),
    int day_of_year = -1, double utc_hour = -1.0) {
    using Unmanaged3D = Kokkos::View<Real***, Layout, MemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const int ny = static_cast<int>(d_t2m_2d.extent(0)), nx = static_cast<int>(d_t2m_2d.extent(1));
    const bool has_q = (static_cast<int>(d_q2m_2d.extent(0)) == ny && static_cast<int>(d_q2m_2d.extent(1)) == nx);
    Unmanaged3D dt3(d_t2m_2d.data(), 1, ny, nx);
    Unmanaged3D dq3(has_q ? d_q2m_2d.data() : nullptr, has_q ? 1 : 0, has_q ? ny : 0, has_q ? nx : 0);
    return apply_caldas_soil_moisture_feedback_impl(
        grid, ref, dt3, dq3, state, precip_1h_mm, theta_wilt, theta_fc, day_of_year, utc_hour);
}

// 2. GSD Cloud Analysis (based on NOAA/GSD HRRR; Benjamin et al., 2016) — All-NA GOES-IR + METAR Ceilometer Clearing & Stratus Building
//    Step 1: GOES-IR above-top & inversion-safe full clearing (ensemble-mean T_skin, zero MRMS-cov handcuff).
//    Step 2: METAR Ceil (14) / ClrSky (15) clearing below min(3658 m, z_ceil) EVEN under high cirrus +
//            non-precipitating stratus building at exact 1.00 * qsat (TRAP-DA-3); protects radar echoes & theta_p.
inline CloudAnalysisStats apply_hrrr_cloud_analysis(
    const Grid& grid, const ReferenceState& ref, State& state,
    const View2D<float>& goes_ir_bt = View2D<float>{},
    const View2D<uint8_t>& radar_echo_mask = View2D<uint8_t>{},
    const std::vector<da::Observation>& obs = {}) {

    CloudAnalysisStats out;
    const int ne = grid.cfg.n_ens, nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    if (ne <= 0 || nz <= 0 || ny <= 0 || nx <= 0) return out;

    const bool has_goes = (goes_ir_bt.size() > 0 && static_cast<int>(goes_ir_bt.extent(0)) == ny &&
                           static_cast<int>(goes_ir_bt.extent(1)) == nx);
    const bool has_echo = (radar_echo_mask.size() > 0 && static_cast<int>(radar_echo_mask.extent(0)) == ny &&
                           static_cast<int>(radar_echo_mask.extent(1)) == nx);

    constexpr int kObsTypeCeil = 14, kObsTypeClrSky = 15;
    std::vector<detail::CeilObsDev> h_ceil_vec;
    if (!obs.empty()) {
        auto h_topo = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.h_topo);
        const double inv_dx = 1.0 / grid.cfg.dx, inv_dy = 1.0 / grid.cfg.dy;
        for (const auto& ob : obs) {
            if (ob.type != kObsTypeCeil && ob.type != kObsTypeClrSky) continue;
            if (!std::isfinite(static_cast<double>(ob.x_m)) || !std::isfinite(static_cast<double>(ob.y_m))) continue;
            if (ob.type == kObsTypeCeil && (!std::isfinite(static_cast<double>(ob.value)) || ob.value < Real(0.0))) continue;
            const int io = std::max(0, std::min(nx - 1, static_cast<int>(std::floor(static_cast<double>(ob.x_m) * inv_dx))));
            const int jo = std::max(0, std::min(ny - 1, static_cast<int>(std::floor(static_cast<double>(ob.y_m) * inv_dy))));
            detail::CeilObsDev c;
            c.x_m = static_cast<float>(ob.x_m); c.y_m = static_cast<float>(ob.y_m);
            c.h_topo_m = static_cast<float>(h_topo(ng + jo, ng + io));
            c.ceil_m   = (ob.type == kObsTypeCeil) ? static_cast<float>(ob.value) : -1.0f;
            c.is_clear = (ob.type == kObsTypeClrSky) ? 1 : 0;
            h_ceil_vec.push_back(c);
        }
    }
    const int n_ceil = static_cast<int>(h_ceil_vec.size());
    if (!has_goes && n_ceil == 0) return out;

    View1D<detail::CeilObsDev> d_ceil("da.cloud_ceil_obs", std::max(1, n_ceil));
    if (n_ceil > 0) {
        auto h_d = Kokkos::create_mirror_view(d_ceil);
        for (int m = 0; m < n_ceil; ++m) h_d(m) = h_ceil_vec[static_cast<size_t>(m)];
        Kokkos::deep_copy(d_ceil, h_d);
    }

    const Real inv_ne = Real(1.0) / static_cast<Real>(ne);
    const Real p0_r = static_cast<Real>(phys::p0), cp_rd = static_cast<Real>(phys::cp / phys::Rd);
    const bool has_2cat = state.has_p3_2cat();
    const bool has_3mom = state.has_p3_3mom();
    const bool has_3mom_cat2 = state.has_p3_3mom_cat2();
    auto z_s = grid.z_s; auto z_w = grid.z_w; auto x_s = grid.x_s; auto x_u = grid.x_u;
    auto y_s = grid.y_s; auto y_v = grid.y_v; auto htopo = grid.h_topo;
    auto thbar = ref.theta_bar; auto pibar = ref.pi_bar;
    auto tskin = state.sfc.t_skin; auto pblh = state.sfc.pblh;
    auto thp = state.theta_p; auto pip = state.pi_p;
    auto qv = state.qv; auto qc = state.qc; auto nc = state.nc; auto qr = state.qr; auto nr = state.nr;
    auto qi = state.qi; auto qir = state.qir; auto bir = state.bir; auto ni = state.ni;
    auto qi2 = state.qi2; auto qir2 = state.qir2; auto bir2 = state.bir2; auto ni2 = state.ni2;
    auto zi1 = state.zi1; auto zi2 = state.zi2;

    detail::CloudStatsAccum acc;
    Kokkos::parallel_reduce(
        "da.hrrr_cloud_analysis", detail::make_cloud_soil_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i, detail::CloudStatsAccum& lacc) {
            if (has_echo && radar_echo_mask(j, i) != 0) return;
            const int gj = ng + j, gi = ng + i;
            const Real z_sfc = z_w(0, gj, gi);

            // 0. METAR Ceil/ClrSky horizontal analysis
            //    Rule B2 clearing uses compact-support 5th-order Gaspari-Cohn (c = 40.0 km, exact 0 at r >= 80 km)
            //    with 400 m terrain barrier (smooth C^2 mesoscale clearing between sparse METAR stations without hard cutoffs!);
            //    Rule B3 shallow-stratus building uses compact-support 5th-order Gaspari-Cohn (c = 25.0 km, exact 0 at r >= 50 km).
            float w_tot = 0.0f, w_ovc = 0.0f, w_cb_sum = 0.0f;
            float w_tot_gc = 0.0f, w_clr_gc = 0.0f, w_ovc_gc = 0.0f, w_cb_gc = 0.0f;
            float w_peak_clr = 0.0f, w_peak_ovc = 0.0f;
            float w_tot_b3 = 0.0f, w_ovc_b3 = 0.0f, w_cb_b3 = 0.0f, w_peak_b3 = 0.0f;
            if (n_ceil > 0) {
                const float x_g = static_cast<float>(x_s(gi) - x_u(ng));
                const float y_g = static_cast<float>(y_s(gj) - y_v(ng));
                const float h_g = static_cast<float>(htopo(gj, gi));
                constexpr float r_cut = 112500.0f, r_cut2 = r_cut * r_cut;
                constexpr float c_gc_b2 = 40000.0f, r_cut_b2 = 2.0f * c_gc_b2, r_cut_b2_2 = r_cut_b2 * r_cut_b2;
                constexpr float c_gc_b3 = 25000.0f, r_cut_b3 = 2.0f * c_gc_b3, r_cut_b3_2 = r_cut_b3 * r_cut_b3;
                constexpr float inv_2r2 = 1.0f / (2.0f * 45000.0f * 45000.0f);
                constexpr float inv_2dh2 = 1.0f / (2.0f * 400.0f * 400.0f);
                for (int m = 0; m < n_ceil; ++m) {
                    const detail::CeilObsDev ob = d_ceil(m);
                    const float dxm = x_g - ob.x_m; if (Kokkos::abs(dxm) > r_cut) continue;
                    const float dym = y_g - ob.y_m; if (Kokkos::abs(dym) > r_cut) continue;
                    const float r2 = dxm * dxm + dym * dym; if (r2 > r_cut2) continue;
                    const float dh = h_g - ob.h_topo_m;
                    const float dh_pen = dh * dh * inv_2dh2;
                    const float r_dist = Kokkos::sqrt(r2);
                    const float e_topo = Kokkos::exp(-dh_pen);
                    const float wm = Kokkos::exp(-r2 * inv_2r2) * e_topo;
                    w_tot += wm;
                    if (ob.is_clear == 0 && ob.ceil_m >= 0.0f) { w_ovc += wm; w_cb_sum += wm * ob.ceil_m; }
                    if (r2 <= r_cut_b2_2) {
                        const float wm_gc = detail::gaspari_cohn_5th(r_dist, c_gc_b2) * e_topo;
                        if (wm_gc > 0.0f) {
                            w_tot_gc += wm_gc;
                            if (ob.is_clear != 0) {
                                w_clr_gc += wm_gc;
                                if (wm_gc > w_peak_clr) w_peak_clr = wm_gc;
                            } else if (ob.ceil_m >= 0.0f) {
                                w_ovc_gc += wm_gc;
                                w_cb_gc  += wm_gc * ob.ceil_m;
                                if (wm_gc > w_peak_ovc) w_peak_ovc = wm_gc;
                            }
                        }
                    }
                    if (r2 <= r_cut_b3_2) {
                        const float wb3 = detail::gaspari_cohn_5th(r_dist, c_gc_b3) * e_topo;
                        if (wb3 > 0.0f) {
                            w_tot_b3 += wb3;
                            if (ob.is_clear == 0 && ob.ceil_m >= 0.0f) {
                                w_ovc_b3 += wb3;
                                w_cb_b3  += wb3 * ob.ceil_m;
                                if (wb3 > w_peak_b3) w_peak_b3 = wb3;
                            }
                        }
                    }
                }
            }
            // v5.3.6: Continuous low-cloud OVC shield weight in [0, 1] (eliminates binary ~40 km cookie-cutter
            // dark holes around isolated CLR stations like KRUE/KPAH inside regional OVC stratus decks).
            const float ovc_wt   = (w_tot > 1.0e-5f) ? (w_ovc / w_tot) : 0.0f;
            const Real  z_cb_obs = (w_ovc > 1.0e-4f) ? static_cast<Real>(w_cb_sum / w_ovc) : Real(-1.0);
            const float w_cov_s  = detail::smoothstep01(0.02f, 0.35f, w_tot);
            const float w_ovc_s  = detail::smoothstep01(0.02f, 0.75f, ovc_wt);
            const float w_zcb_s  = (z_cb_obs >= Real(30.0))
                                       ? (1.0f - detail::smoothstep01(3200.0f, 4000.0f, static_cast<float>(z_cb_obs)))
                                       : 0.0f;
            const float alpha_ovc_shield = w_cov_s * w_ovc_s * w_zcb_s;
            const Real  z_shield_top     = (z_cb_obs >= Real(30.0)) ? (z_cb_obs + Real(1500.0)) : Real(300.0);

            const float clr_wt_gc = (w_tot_gc > 1.0e-5f) ? (w_clr_gc / w_tot_gc) : 0.0f;
            const float ovc_wt_gc = (w_tot_gc > 1.0e-5f) ? (w_ovc_gc / w_tot_gc) : 0.0f;
            const Real  z_cb_gc   = (w_ovc_gc > 1.0e-5f) ? static_cast<Real>(w_cb_gc / w_ovc_gc) : Real(-1.0);
            const float s_clr_b2  = detail::smoothstep01(0.20f, 0.85f, clr_wt_gc);
            const float s_ovc_b2  = detail::smoothstep01(0.20f, 0.85f, ovc_wt_gc);
            const float alpha_h_clr = (w_peak_clr * w_peak_clr) * (s_clr_b2 * s_clr_b2);
            const float alpha_h_ovc = (z_cb_gc > Real(100.0)) ? (w_peak_ovc * (s_ovc_b2 * s_ovc_b2)) : 0.0f;

            const float ovc_wt_b3 = (w_tot_b3 > 1.0e-5f) ? (w_ovc_b3 / w_tot_b3) : 0.0f;
            const Real  z_cb_b3   = (w_ovc_b3 > 1.0e-5f) ? static_cast<Real>(w_cb_b3 / w_ovc_b3) : Real(-1.0);
            const float w_zcb_b3  = (z_cb_b3 >= Real(30.0))
                                        ? (1.0f - detail::smoothstep01(1050.0f, 1350.0f, static_cast<float>(z_cb_b3)))
                                        : 0.0f;
            const float s_ovc_b3  = detail::smoothstep01(0.20f, 0.80f, ovc_wt_b3);
            const float alpha_b3  = (w_peak_b3 * w_peak_b3 * w_peak_b3) * (s_ovc_b3 * s_ovc_b3 * s_ovc_b3) * w_zcb_b3;
            const bool  metar_ovc_b3 = (alpha_b3 > 1.0e-4f);
            const bool  has_metar_any = (alpha_h_clr > 1.0e-4f) || (alpha_h_ovc > 1.0e-4f) || metar_ovc_b3;

            // 1. All-NA GOES-IR clearing (ensemble-mean T_skin, inversion-safe, thin-cirrus guarded)
            //    qv drying floor strictly >= 1500 m AGL at 0.90*qsat (only clear qc/qi below 1500 m);
            //    !full_clear above-top clearing disabled for warm broken cumulus (bt > 265 K).
            const float bt_f = has_goes ? goes_ir_bt(j, i) : -9999.0f;
            const bool goes_valid = has_goes && Kokkos::isfinite(bt_f) && (bt_f > 150.0f) && (bt_f < 340.0f);
            const Real bt = static_cast<Real>(bt_f);

            Real ts_mean = Real(0.0), pbl_mean = Real(0.0);
            for (int e = 0; e < ne; ++e) { ts_mean += tskin(e, gj, gi); pbl_mean += pblh(e, gj, gi); }
            ts_mean *= inv_ne; pbl_mean *= inv_ne;

            Real z_top_ir_tol = Real(-1.0), z_top_ir_blk = Real(-1.0);
            Real t_max_low = Real(0.0);
            bool goes_cleared = false;
            if (goes_valid) {
                int k_trop = -1, k_hi16 = -1;
                Real t_trop_min = Real(1.0e9);
                for (int k = 0; k < nz; ++k) {
                    const Real z_agl = Kokkos::max(Real(0.0), z_s(k, gj, gi) - z_sfc);
                    if (z_agl > Real(16000.0)) break;
                    k_hi16 = k;
                    Real tk_mean = Real(0.0);
                    for (int e = 0; e < ne; ++e)
                        tk_mean += (thbar(k, gj, gi) + thp(e, k, gj, gi)) * Kokkos::max(Real(0.2), pibar(k, gj, gi) + pip(e, k, gj, gi));
                    tk_mean *= inv_ne;
                    if (z_agl <= Real(1500.0) && tk_mean > t_max_low) t_max_low = tk_mean;
                    if (z_agl >= Real(4000.0) && tk_mean < t_trop_min) { t_trop_min = tk_mean; k_trop = k; }
                }
                const int k_scan_top = (k_trop >= 0) ? k_trop : k_hi16;
                for (int k = k_scan_top; k >= 0; --k) {
                    const Real z_agl = Kokkos::max(Real(0.0), z_s(k, gj, gi) - z_sfc);
                    Real tk_mean = Real(0.0);
                    for (int e = 0; e < ne; ++e)
                        tk_mean += (thbar(k, gj, gi) + thp(e, k, gj, gi)) * Kokkos::max(Real(0.2), pibar(k, gj, gi) + pip(e, k, gj, gi));
                    tk_mean *= inv_ne;
                    if (z_top_ir_tol < Real(0.0) && tk_mean >= bt - Real(4.0)) z_top_ir_tol = z_agl;
                    if (z_top_ir_blk < Real(0.0) && tk_mean >= bt)             z_top_ir_blk = z_agl;
                    if (z_top_ir_tol >= Real(0.0) && z_top_ir_blk >= Real(0.0)) break;
                }
                const bool full_clear = Kokkos::isfinite(ts_mean) && (ts_mean > Real(180.0)) &&
                                        (bt >= ts_mean - Real(6.0)) && (ts_mean >= t_max_low - Real(2.0));
                for (int k = 0; k < nz; ++k) {
                    const Real z_agl = Kokkos::max(Real(0.0), z_s(k, gj, gi) - z_sfc);
                    if (z_agl > Real(16000.0)) break;
                    Real tk_mean = Real(0.0);
                    for (int e = 0; e < ne; ++e)
                        tk_mean += (thbar(k, gj, gi) + thp(e, k, gj, gi)) * Kokkos::max(Real(0.2), pibar(k, gj, gi) + pip(e, k, gj, gi));
                    tk_mean *= inv_ne;
                    float alpha_goes_k = 0.0f;
                    if (full_clear && z_agl >= Real(300.0)) {
                        const float shield_v = (alpha_ovc_shield > 1.0e-4f && z_agl < z_shield_top + Real(500.0))
                                                   ? (alpha_ovc_shield *
                                                      (1.0f - detail::smoothstep01(
                                                                  0.0f, 500.0f,
                                                                  static_cast<float>(z_agl - z_shield_top))))
                                                   : 0.0f;
                        // Quadratic condensate-retention ramp (keep = shield_v^2) smooths optical-depth
                        // transition across optically thick liquid stratus decks (tau >> 1 -> <1.0 K/2km cell).
                        alpha_goes_k = Kokkos::max(0.0f, 1.0f - shield_v * shield_v);
                    } else if (!full_clear && bt <= Real(265.0) && z_top_ir_tol >= Real(0.0) &&
                               z_agl > z_top_ir_tol + Real(1000.0) && tk_mean < bt - Real(6.0)) {
                        alpha_goes_k = 1.0f;
                    }
                    if (alpha_goes_k <= 1.0e-4f) continue;
                    const bool cap_qv_k = (z_agl >= Real(1500.0));
                    for (int e = 0; e < ne; ++e) {
                        const Real pi_k = Kokkos::max(Real(0.2), pibar(k, gj, gi) + pip(e, k, gj, gi));
                        const Real qcap = Real(0.90) * detail::cloud_qsat_at((thbar(k, gj, gi) + thp(e, k, gj, gi)) * pi_k, pi_k, p0_r, cp_rd);
                        if (detail::atten_cloud_cell(e, k, gj, gi, static_cast<Real>(alpha_goes_k), qcap, cap_qv_k, true,
                                                     has_2cat, has_3mom, has_3mom_cat2,
                                                     qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2))
                            goes_cleared = true;
                    }
                }
            }
            if (goes_cleared) lacc.n_goes_cleared += 1;
            if (!has_metar_any) return;

            // 2a. Rule B2: Smooth Gaspari-Cohn radial taper + moment-preserving proportional clearing of false
            //     low clouds below z_cap EVEN under high cirrus, with WV-continuum- & nocturnal-inversion-safe
            //     GOES-IR ceiling guard (cold anvil bt < 245 K, plus 245-275 K low/mid stratus bt < t_ref_ir - 8.5 K)
            //     so 12,000 ft-limited ASOS CLR reports never erode cold mid/upper or 03Z nocturnal feeder cloud decks.
            //     Strictly preserve PBL qv below 1500 m AGL (only attenuate condensate below 1500 m; blend qv >= 1500 m toward 0.90 RH).
            bool metar_cleared = false;
            if (alpha_h_clr > 1.0e-4f || alpha_h_ovc > 1.0e-4f) {
                const bool is_clr = (alpha_h_clr >= alpha_h_ovc);
                const float alpha_h = is_clr ? alpha_h_clr : alpha_h_ovc;
                const Real t_ref_ir = (t_max_low > Real(180.0)) ? Kokkos::min(ts_mean, t_max_low) : ts_mean;
                Real z_cap_clr = Real(3658.0);
                if (goes_valid && bt < Real(245.0)) {
                    z_cap_clr = Kokkos::min(Real(2200.0),
                                            (z_top_ir_tol >= Real(0.0))
                                                ? Kokkos::max(Real(0.0), z_top_ir_tol - Real(1500.0))
                                                : Real(2200.0));
                } else if (goes_valid && t_ref_ir > Real(180.0) && bt < t_ref_ir - Real(7.5)) {
                    const Real z_ir_ref = (z_top_ir_blk >= Real(0.0))
                                              ? z_top_ir_blk
                                              : Kokkos::max(Real(0.0), z_top_ir_tol - Real(600.0));
                    if (z_ir_ref >= Real(550.0)) {
                        z_cap_clr = Kokkos::min(Real(3658.0), Kokkos::max(Real(500.0), z_ir_ref - Real(550.0)));
                    }
                }
                const Real z_cap  = is_clr ? z_cap_clr : Kokkos::min(Real(3658.0), Real(0.80) * z_cb_gc);
                const Real rh_cap = is_clr ? Real(0.90) : Real(0.92);
                for (int k = 0; k < nz; ++k) {
                    const Real z_agl = Kokkos::max(Real(0.0), z_s(k, gj, gi) - z_sfc);
                    if (z_agl >= z_cap) break;
                    const float alpha_v = detail::smoothstep01(0.0f, 600.0f, static_cast<float>(z_cap - z_agl));
                    const Real alpha_clr = static_cast<Real>(alpha_h * alpha_v);
                    if (alpha_clr <= Real(1.0e-4)) continue;
                    const bool cap_qv_k = (z_agl >= Real(1500.0));
                    for (int e = 0; e < ne; ++e) {
                        const Real pi_k = Kokkos::max(Real(0.2), pibar(k, gj, gi) + pip(e, k, gj, gi));
                        const Real qcap = rh_cap * detail::cloud_qsat_at((thbar(k, gj, gi) + thp(e, k, gj, gi)) * pi_k, pi_k, p0_r, cp_rd);
                        if (detail::atten_cloud_cell(e, k, gj, gi, alpha_clr, qcap, cap_qv_k, is_clr,
                                                     has_2cat, has_3mom, has_3mom_cat2,
                                                     qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2))
                            metar_cleared = true;
                    }
                }
            }
            if (metar_cleared) lacc.n_metar_cleared += 1;

            // 2b. Rule B3: Capped shallow non-precipitating stratus building
            //     Strictly limited to z_cb_obs <= 1200 m, thickness <= 400 m, r_cut <= 40 km, RH = 0.95,
            //     and DISABLED on convectively unstable / well-mixed warm-sector columns
            //     (CAPE > 200 J/kg or theta(1.5 km) - theta(sfc) < 3 K).
            if (metar_ovc_b3) {
                Real dth_1500 = Real(10.0);
                Real cape_est = Real(0.0);
                {
                    Real th_0 = Real(0.0), pi_0 = Real(0.0), qv_0 = Real(0.0);
                    for (int e = 0; e < ne; ++e) {
                        th_0 += thbar(0, gj, gi) + thp(e, 0, gj, gi);
                        pi_0 += Kokkos::max(Real(0.2), pibar(0, gj, gi) + pip(e, 0, gj, gi));
                        qv_0 += Kokkos::max(Real(0.0), qv(e, 0, gj, gi));
                    }
                    th_0 *= inv_ne; pi_0 *= inv_ne; qv_0 *= inv_ne;
                    Real T_p = th_0 * pi_0;
                    Real q_p = qv_0;
                    Real z_prev = Kokkos::max(Real(0.0), z_s(0, gj, gi) - z_sfc);
                    const Real z_target_1500 = z_prev + Real(1500.0);
                    Real th_prev = th_0;
                    bool found_1500 = false;
                    const Real g_cp_r = static_cast<Real>(phys::g / phys::cp);
                    const Real lv_cp_r = static_cast<Real>(phys::Lv / phys::cp);
                    const Real lv2_cprv_r = static_cast<Real>((phys::Lv * phys::Lv) / (phys::cp * phys::Rv));
                    const Real g_r = static_cast<Real>(phys::g);
                    const Real rv_m1_r = static_cast<Real>(phys::rv_rd_m1);
                    for (int k = 1; k < nz; ++k) {
                        const Real z_k = Kokkos::max(Real(0.0), z_s(k, gj, gi) - z_sfc);
                        if (z_k > Real(14000.0)) break;
                        const Real dz_k = Kokkos::max(Real(1.0), z_k - z_prev);
                        Real th_k = Real(0.0), pi_k = Real(0.0), qv_k = Real(0.0);
                        for (int e = 0; e < ne; ++e) {
                            th_k += thbar(k, gj, gi) + thp(e, k, gj, gi);
                            pi_k += Kokkos::max(Real(0.2), pibar(k, gj, gi) + pip(e, k, gj, gi));
                            qv_k += Kokkos::max(Real(0.0), qv(e, k, gj, gi));
                        }
                        th_k *= inv_ne; pi_k *= inv_ne; qv_k *= inv_ne;
                        if (!found_1500 && z_k >= z_target_1500) {
                            const Real frac = (z_k > z_prev + Real(1.0e-3))
                                                  ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (z_target_1500 - z_prev) / (z_k - z_prev)))
                                                  : Real(1.0);
                            dth_1500 = (th_prev + frac * (th_k - th_prev)) - th_0;
                            found_1500 = true;
                        }
                        T_p -= g_cp_r * dz_k;
                        const Real p_k = p0_r * Kokkos::pow(pi_k, cp_rd);
                        for (int it = 0; it < 2; ++it) {
                            const Real qs_p = microphysics::qsat_from_es(
                                microphysics::esat_liquid(Kokkos::max(Real(180.0), T_p)), p_k);
                            if (q_p > qs_p) {
                                const Real dq_c = (q_p - qs_p) /
                                                  (Real(1.0) + lv2_cprv_r * qs_p / Kokkos::max(Real(32400.0), T_p * T_p));
                                T_p += lv_cp_r * dq_c;
                                q_p = Kokkos::max(Real(0.0), q_p - dq_c);
                            }
                        }
                        const Real T_env = th_k * pi_k;
                        const Real Tv_p   = T_p * (Real(1.0) + rv_m1_r * q_p);
                        const Real Tv_env = T_env * (Real(1.0) + rv_m1_r * qv_k);
                        if (Tv_p > Tv_env) {
                            cape_est += g_r * ((Tv_p - Tv_env) / Kokkos::max(Real(150.0), Tv_env)) * dz_k;
                        }
                        z_prev = z_k;
                        th_prev = th_k;
                    }
                }
                const float w_cape_b3 = 1.0f - detail::smoothstep01(120.0f, 200.0f, static_cast<float>(cape_est));
                const float w_dth_b3  = detail::smoothstep01(3.0f, 3.8f, static_cast<float>(dth_1500));
                const float alpha_b3_eff = alpha_b3 * w_cape_b3 * w_dth_b3;
                if (alpha_b3_eff > 1.0e-4f) {
                    Real z_ct = z_cb_b3 + Kokkos::max(Real(150.0), Kokkos::min(Real(400.0), pbl_mean - z_cb_b3));
                    if (goes_valid && z_top_ir_blk >= z_cb_b3 + Real(100.0) && z_top_ir_blk <= z_cb_b3 + Real(400.0))
                        z_ct = Kokkos::max(z_cb_b3 + Real(150.0), Kokkos::min(z_cb_b3 + Real(400.0), z_top_ir_blk));

                    const Real z_mid = Real(0.5) * (z_cb_b3 + z_ct);
                    int k_near = -1; Real d_near = Real(1.0e9); bool any_in_band = false;
                    for (int k = 0; k < nz; ++k) {
                        const Real z_agl = Kokkos::max(Real(0.0), z_s(k, gj, gi) - z_sfc);
                        if (z_agl >= z_cb_b3 && z_agl <= z_ct) any_in_band = true;
                        const Real dm = Kokkos::abs(z_agl - z_mid);
                        if (dm < d_near) { d_near = dm; k_near = k; }
                    }
                    const Real a_b3 = static_cast<Real>(alpha_b3_eff);
                    bool built = false;
                    for (int k = 0; k < nz; ++k) {
                        const Real z_agl = Kokkos::max(Real(0.0), z_s(k, gj, gi) - z_sfc);
                        if (!(any_in_band ? (z_agl >= z_cb_b3 && z_agl <= z_ct) : (k == k_near))) continue;
                        for (int e = 0; e < ne; ++e) {
                            const Real pi_k   = Kokkos::max(Real(0.2), pibar(k, gj, gi) + pip(e, k, gj, gi));
                            const Real T_k    = (thbar(k, gj, gi) + thp(e, k, gj, gi)) * pi_k;
                            const Real qs_k   = detail::cloud_qsat_at(T_k, pi_k, p0_r, cp_rd);
                            // NCH-A1: Exact 1.00 * qsat equilibrium so Step-1 P3 does not evaporate built stratus.
                            const Real q_tgt  = Real(1.00) * qs_k;
                            if (qv(e, k, gj, gi) < q_tgt) {
                                qv(e, k, gj, gi) = qv(e, k, gj, gi) + a_b3 * (q_tgt - qv(e, k, gj, gi));
                            }
                            if (T_k >= Real(263.15)) {
                                const Real qc_tgt = Real(1.5e-4) * a_b3;
                                const Real nc_tgt = Real(1.5e8)  * a_b3;
                                if (static_cast<Real>(qc(e, k, gj, gi)) < qc_tgt) {
                                    qc(e, k, gj, gi) = StorageReal(qc_tgt);
                                    nc(e, k, gj, gi) = StorageReal(Kokkos::max(static_cast<Real>(nc(e, k, gj, gi)), nc_tgt));
                                    built = true;
                                }
                            } else {
                                const Real qi_tgt = Real(1.0e-4) * a_b3;
                                const Real ni_tgt = Real(1.0e4)  * a_b3;
                                if (static_cast<Real>(qi(e, k, gj, gi)) < qi_tgt) {
                                    const Real ni_new = Kokkos::max(static_cast<Real>(ni(e, k, gj, gi)), ni_tgt);
                                    qi(e, k, gj, gi) = StorageReal(qi_tgt);
                                    ni(e, k, gj, gi) = StorageReal(ni_new);
                                    if (has_3mom) {
                                        zi1(e, k, gj, gi) = StorageReal(radar_p3::diagnose_p3_zi(
                                            static_cast<double>(qi_tgt), 0.0, 0.0, static_cast<double>(ni_new), 0.0));
                                    }
                                    built = true;
                                }
                            }
                        }
                    }
                    if (built) lacc.n_stratus_built += 1;
                }
            }
        },
        acc);

    bc::fill_moisture_halos(state, grid.cfg);
    out.n_goes_cleared_cols  = acc.n_goes_cleared;
    out.n_metar_cleared_cols = acc.n_metar_cleared;
    out.n_stratus_built_cols = acc.n_stratus_built;
    return out;
}

}  // namespace echo::io
