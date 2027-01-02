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
// and Gamma shape mu_i are invariant.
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
CaldasSoilStats apply_caldas_soil_moisture_feedback(
    const Grid& grid, const ReferenceState& ref,
    const View3D<Real>& d_t2m_in, const View3D<Real>& d_q2m_in, State& state,
    const View3D<Real>& precip_1h_mm = View3D<Real>{}, Real theta_wilt = Real(0.10), Real theta_fc = Real(0.36),
    int day_of_year = -1, double utc_hour = -1.0);

CaldasSoilStats apply_caldas_soil_moisture_feedback(
    const Grid& grid, const ReferenceState& ref,
    const View2D<Real>& d_t2m_2d, const View2D<Real>& d_q2m_2d, State& state,
    const View3D<Real>& precip_1h_mm = View3D<Real>{}, Real theta_wilt = Real(0.10), Real theta_fc = Real(0.36),
    int day_of_year = -1, double utc_hour = -1.0);

// 2. GSD Cloud Analysis (based on NOAA/GSD HRRR; Benjamin et al., 2016)
CloudAnalysisStats apply_hrrr_cloud_analysis(
    const Grid& grid, const ReferenceState& ref, State& state,
    const View2D<float>& goes_ir_bt = View2D<float>{},
    const View2D<uint8_t>& radar_echo_mask = View2D<uint8_t>{},
    const std::vector<da::Observation>& obs = {});

}  // namespace echo::io
