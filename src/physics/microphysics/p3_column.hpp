#pragma once

#include <concepts>

#include "core/types.hpp"
#include "physics/microphysics/p3.hpp"

namespace echo::microphysics {

// Fast hardware powf/expf on CUDA/HIP (<=2 ULP accuracy, 5-10x faster than IEEE libm; exact Kokkos math on CPU)
ECHO_INLINE Real fast_pow_pos(Real x, Real e) {
    Real xs = Kokkos::max(Real(1.0e-30), x);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(Real) == sizeof(float)) {
        return __powf(static_cast<float>(xs), static_cast<float>(e));
    }
#endif
    return Kokkos::pow(xs, e);
}

ECHO_INLINE Real p3_fast_exp(Real x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(Real) == sizeof(float)) {
        return __expf(static_cast<float>(x));
    }
#endif
    return Kokkos::exp(x);
}

ECHO_INLINE Real p3_esat_liquid(Real T) {
    Real Tc = Kokkos::max(Real(-80.0), Kokkos::min(Real(60.0), T - static_cast<Real>(phys::T0)));
    return Real(611.2) * p3_fast_exp(Real(17.67) * Tc / (Tc + Real(243.5)));
}

ECHO_INLINE Real p3_esat_ice(Real T) {
    Real Tc = Kokkos::max(Real(-100.0), Kokkos::min(Real(0.0), T - static_cast<Real>(phys::T0)));
    return Real(611.2) * p3_fast_exp(Real(21.8745584) * Tc / (Tc + Real(265.49)));
}

// Smooth C^1 Heymsfield-Westbrook (2010) small-crystal fallspeed transition for unrimed snow/cirrus:
// uses rationalized Re(X*) = 16 * (y / (sqrt(1 + y) + 1))^2 (zero FP32 cancellation) with
// Ar = 0.65, C0 = 0.35, d0 = 8, eta = 1.50e-5, blended into vt_sn via quadratic smooth-min of width
// h = 0.25 * vt_sn. Returns exact 0-ULP vt_sn for d_mean >= 950 um, d_sol >= 350 um, or v_hw >= 1.25 * vt_sn.
ECHO_INLINE Real p3_vt_snow_hw10(Real d_mean, Real rho_eff, Real rho_air, Real rho_fac) {
    const Real vt_sn  = Real(11.72) * fast_pow_pos(d_mean, Real(0.41)) * rho_fac;
    const Real d_sol3 = d_mean * d_mean * d_mean * (rho_eff * Real(1.0 / 917.0));
    if (d_mean >= Real(9.5e-4) || d_sol3 >= Real(4.2875e-11)) {
        return vt_sn;
    }
    const Real rho_s = Kokkos::max(Real(0.05), rho_air);
    const Real xstar = Real(6.6112e13) * rho_s * d_sol3;
    const Real y     = Real(0.10564428) * Kokkos::sqrt(Kokkos::max(Real(0.0), xstar));
    const Real s     = y / (Kokkos::sqrt(Real(1.0) + y) + Real(1.0));
    const Real d_sol = Kokkos::max(Real(1.0e-6), Kokkos::cbrt(Kokkos::max(Real(0.0), d_sol3)));
    const Real v_hw  = Real(1.2901e-5) * Real(16.0) * (s * s) / (rho_s * d_sol);
    const Real h     = Real(0.25) * vt_sn;
    if (h <= Real(0.0)) return Kokkos::min(v_hw, vt_sn);
    if (v_hw >= vt_sn + h) return vt_sn;
    if (v_hw <= vt_sn - h) return v_hw;
    const Real gap = h - Kokkos::abs(v_hw - vt_sn);
    return Kokkos::min(v_hw, vt_sn) - (gap * gap) / (Real(4.0) * h);
}

// Exact BFloat16-representable stochastic rounding (QSR) for non-negative values:
// returns a float whose low 16 bits are zero (0-ULP StorageReal store) with E[q] == x.
ECHO_INLINE Real p3_bf16_qsr_float(Real x, uint32_t r16) {
    if (x <= Real(0.0)) return Real(0.0);
    const uint32_t u = Kokkos::bit_cast<uint32_t>(static_cast<float>(x));
    if ((u & 0x7F800000u) >= 0x7F000000u) return x;
    const uint32_t q = (u + (r16 & 0xFFFFu)) & 0xFFFF0000u;
    return static_cast<Real>(Kokkos::bit_cast<float>(q));
}

// Exact BFloat16 round-toward-zero truncation (guarantees result <= x for x >= 0, 0-ULP StorageReal store).
ECHO_INLINE Real p3_bf16_trunc_float(Real x) {
    if (x <= Real(0.0)) return Real(0.0);
    const uint32_t u = Kokkos::bit_cast<uint32_t>(static_cast<float>(x));
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    return static_cast<Real>(Kokkos::bit_cast<float>(u & 0xFFFF0000u));
}

// Deterministic golden-ratio Weyl low-discrepancy 16-bit QSR sequence per (column, level, step).
ECHO_INLINE uint32_t p3_qsr_r16(uint32_t col_hash, int k, uint32_t step_idx) {
    const uint32_t h = (col_hash ^ (static_cast<uint32_t>(k) * 0x7FEB352Du)) +
                       step_idx * 0x9E3779B9u;
    return h >> 16;
}

// Well-mixed deterministic column hash from (e, j, i) coordinates (zero spatial striping).
ECHO_INLINE uint32_t p3_hash_col_coords(int e, int j, int i) {
    uint32_t h = (static_cast<uint32_t>(i) * 0x9E3779B1u) ^
                 (static_cast<uint32_t>(j) * 0x85EBCA77u) ^
                 (static_cast<uint32_t>(e) * 0xC2B2AE3Du);
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    return h;
}

// Continuous P3 ice bulk properties derived from (qi, qir, bir, ni)
struct IceProps {
    Real fr;       // Rime mass fraction qir / qi in [0, 1]
    Real rho_r;    // Effective rime density [kg m^-3] in [50, 900]
    Real rho_eff;  // Effective bulk particle density [kg m^-3]
    Real d_mean;   // Characteristic ice particle diameter [m]
    Real vt_mass;  // Mass-weighted terminal fall speed [m s^-1]
    Real vt_num;   // Number-weighted terminal fall speed [m s^-1]
};

// W3.3A: 3-Moment P3 ice bulk properties derived from (qi, qir, bir, ni, zi)
// (Milbrandt et al. 2021, JAS): dynamic Gamma shape parameter mu_i in [0, 12]
// and exact analytical moment-weighted fall speeds vt_z >= vt_mass >= vt_num.
struct IceProps3M {
    IceProps base; // fr, rho_r, rho_eff, d_mean, vt_mass, vt_num (dynamic mu_i!)
    Real mu_i;     // Diagnosed Gamma PSD shape parameter in [0, 12]
    Real vt_z;     // 6th-moment (reflectivity-weighted) terminal fall speed [m s^-1]
    Real G_mu;     // Dimensionless moment ratio G(mu_i) = M6*M0/M3^2 in [G(12), 20]
};

// Exact Gamma PSD 6th-moment dispersion ratio G(mu) = (mu+6)(mu+5)(mu+4) / ((mu+3)(mu+2)(mu+1))
// Strictly monotonically decreasing from G(0) = 20.0 (exponential) to G(12) = 4896/2730 (~1.7934).
ECHO_INLINE Real p3_gamma_G(Real mu) {
    Real m = Kokkos::max(Real(0.0), Kokkos::min(Real(12.0), mu));
    return ((m + Real(6.0)) * (m + Real(5.0)) * (m + Real(4.0))) /
           ((m + Real(3.0)) * (m + Real(2.0)) * (m + Real(1.0)));
}

// Device-inline exact inversion of G(mu_i) = G_obs for mu_i in [0, 12] via safeguarded
// Newton-bisection on P(mu) = (mu+6)(mu+5)(mu+4) - G_obs*(mu+3)(mu+2)(mu+1) = 0
// (zero transcendental calls, converges to ~1e-5 (< 1e-4) in 4 iterations across all [0, 12]).
ECHO_INLINE Real p3_invert_mu_from_G(Real G_obs) {
    constexpr Real G_min = Real(4896.0 / 2730.0);  // G(12)
    constexpr Real G_max = Real(20.0);             // G(0)
    if (G_obs >= G_max) return Real(0.0);
    if (G_obs <= G_min) return Real(12.0);

    // Accurate quadratic initial guess from G(mu) ~ 1 + 9/(mu+1.5) + 27/(mu+1.5)^2
    Real gm1 = Kokkos::max(Real(1.0e-4), G_obs - Real(1.0));
    Real y0  = (Real(9.0) + Kokkos::sqrt(Real(81.0) + Real(108.0) * gm1)) / (Real(2.0) * gm1);
    Real mu  = Kokkos::max(Real(0.0), Kokkos::min(Real(12.0), y0 - Real(1.5)));

    Real lo = Real(0.0);
    Real hi = Real(12.0);
    for (int it = 0; it < 4; ++it) {
        Real a  = (mu + Real(6.0)) * (mu + Real(5.0)) * (mu + Real(4.0));
        Real b  = (mu + Real(3.0)) * (mu + Real(2.0)) * (mu + Real(1.0));
        Real p  = a - G_obs * b;
        if (Kokkos::abs(p) <= Real(1.0e-7) * a) break;
        if (p > Real(0.0)) {
            lo = mu;
        } else {
            hi = mu;
        }
        Real da = Real(3.0) * mu * mu + Real(30.0) * mu + Real(74.0);
        Real db = Real(3.0) * mu * mu + Real(12.0) * mu + Real(11.0);
        Real dp = da - G_obs * db;
        Real mu_next = Real(0.5) * (lo + hi);
        if (dp < Real(-1.0e-12)) {
            Real cand = mu - p / dp;
            if (cand > lo && cand < hi) mu_next = cand;
        }
        mu = mu_next;
    }
    return Kokkos::max(Real(0.0), Kokkos::min(Real(12.0), mu));
}

// Helper: exact n_i * D_m^6 = M_3^2 / M_0 [m^6 kg^-1] in FP64 to avoid FP32 underflow at trace qi
ECHO_INLINE double p3_ice_n_d6(Real qi, Real ni, Real rho_eff) {
    if (qi <= Real(1.0e-12)) return 0.0;
    const double ni_s = Kokkos::max(1.0e-12, static_cast<double>(ni));
    const double c_m  = (phys::pi_num / 6.0) * Kokkos::max(50.0, static_cast<double>(rho_eff));
    double d_m = Kokkos::cbrt((static_cast<double>(qi) / ni_s) / c_m);
    d_m = Kokkos::max(2.0e-5, Kokkos::min(0.03, d_m));
    const double d_m3 = d_m * d_m * d_m;
    return ni_s * d_m3 * d_m3;
}

// Helper: construct physical 6th-moment reflectivity Zi [m^6 kg^-1] from (qi, ni, rho_eff, mu_i)
ECHO_INLINE Real p3_zi_from_moments(Real qi, Real ni, Real rho_eff, Real mu_i) {
    if (qi <= Real(1.0e-12)) return Real(0.0);
    return static_cast<Real>(static_cast<double>(p3_gamma_G(mu_i)) * p3_ice_n_d6(qi, ni, rho_eff));
}

// Helper: effective bulk ice density rho_eff [kg m^-3] from (qi, qir, bir)
ECHO_INLINE Real p3_ice_rho_eff(Real qi, Real qir, Real bir, Real& fr_out, Real& rho_r_out) {
    constexpr Real q_tiny = Real(1.0e-12);
    if (qi <= q_tiny) {
        fr_out = Real(0.0);
        rho_r_out = Real(300.0);
        return Real(100.0);
    }
    fr_out = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), qir / qi));
    rho_r_out = (bir > Real(1.0e-15) && qir > q_tiny)
                    ? Kokkos::max(Real(50.0), Kokkos::min(Real(900.0), qir / bir))
                    : Real(300.0);
    return Kokkos::max(Real(50.0), Kokkos::min(Real(917.0), (Real(1.0) - fr_out) * Real(100.0) + fr_out * rho_r_out));
}

ECHO_INLINE IceProps compute_p3_ice_props(Real qi, Real qir, Real bir, Real ni, Real rho_air) {
    IceProps p{};
    constexpr Real q_tiny = Real(1.0e-12);
    if (qi <= q_tiny) {
        return p;
    }

    Real ni_safe = Kokkos::max(Real(1.0), ni);
    Real fr = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), qir / qi));
    Real rho_r = (bir > Real(1.0e-15) && qir > q_tiny)
                     ? Kokkos::max(Real(50.0), Kokkos::min(Real(900.0), qir / bir))
                     : Real(300.0);

    // Smooth blend of unrimed snow/dendrite density (~100 kg/m^3) and rimed density rho_r
    Real rho_unrimed = Real(100.0);
    Real rho_eff = (Real(1.0) - fr) * rho_unrimed + fr * rho_r;
    rho_eff = Kokkos::max(Real(50.0), Kokkos::min(Real(917.0), rho_eff));

    // Characteristic volume-equivalent diameter D = (6 * m_mean / (pi * rho_eff))^(1/3)
    Real m_mean = qi / ni_safe;
    Real d_mean = Kokkos::cbrt(Real(6.0) * m_mean / (static_cast<Real>(phys::pi_num) * rho_eff));
    d_mean = Kokkos::max(Real(2.0e-5), Kokkos::min(Real(0.03), d_mean));

    // Density air-drag correction (rho0 / rho)^0.54
    Real rho_fac = fast_pow_pos(Real(1.225) / Kokkos::max(Real(0.05), rho_air), Real(0.54));

    // Continuous fallspeed law spanning cirrus/small crystals (HW10) -> snow -> rimed graupel -> hail
    Real vt_snow = p3_vt_snow_hw10(d_mean, rho_eff, rho_air, rho_fac);
    Real cd_rime = Real(0.6) + Real(0.6) * (Real(1.0) - fr);
    Real vt_rime = Kokkos::sqrt(Real(4.0 / 3.0) * static_cast<Real>(phys::g) * rho_eff * d_mean /
                                (Kokkos::max(Real(0.05), rho_air) * cd_rime));

    Real vt_m = ((Real(1.0) - fr) * vt_snow + fr * vt_rime);
    vt_m = Kokkos::max(Real(0.005), Kokkos::min(Real(25.0), vt_m));

    p.fr = fr;
    p.rho_r = rho_r;
    p.rho_eff = rho_eff;
    p.d_mean = d_mean;
    p.vt_mass = vt_m;
    // Bound ice number fallspeed (0.85 * vt_m) to prevent excessive gravitational
    // size-sorting collapse of ni/qi at falling graupel/snow leading edges.
    p.vt_num = Real(0.85) * vt_m;
    return p;
}

// W3.3A: 3-Moment P3 ice bulk properties with dynamic mu_i inverted from (qi, ni, zi) and
// exact analytical Gamma moment-weighted fall speeds (Milbrandt et al. 2021, JAS):
//   vt_n / vt_m = (mu+3)(mu+2)(mu+1) / ((mu+3+bv)(mu+2+bv)(mu+1+bv))  < 1
//   vt_z / vt_m = (mu+6+bv)(mu+5+bv)(mu+4+bv) / ((mu+6)(mu+5)(mu+4))  > 1
// Guarantees vt_z >= vt_mass >= vt_num > 0 and self-regulating gravitational size sorting
// (vt_z * vt_n / vt_m^2 < 1 automatically narrows mu_i at falling leading edges!).
// Hot-path optimized: single scaled FP32 cbrtf (d_mm in [0.02, 30] mm -> zero FP64 instructions
// for all physical ice; FP64 fallback only for extreme out-of-range exponents).
ECHO_INLINE IceProps3M compute_p3_ice_props_3m(Real qi, Real qir, Real bir, Real ni, Real zi, Real rho_air) {
    IceProps3M out{};
    constexpr Real q_tiny = Real(1.0e-12);
    if (qi <= q_tiny) return out;

    Real fr = Real(0.0), rho_r = Real(300.0);
    Real rho_eff = p3_ice_rho_eff(qi, qir, bir, fr, rho_r);

    // Use unclipped ni_safe down to 1e-12 so tenuous leading-edge hail shafts keep exact M6*M0/M3^2
    Real ni_safe = Kokkos::max(Real(1.0e-12), ni);
    Real m_mean  = qi / ni_safe;
    // Scale to mm (10^9 * m^3) so single hardware FP32 cbrtf stays well inside normal FP32 range
    Real d_mm   = Kokkos::cbrt((Real(6.0e9) * m_mean) / (static_cast<Real>(phys::pi_num) * rho_eff));
    d_mm        = Kokkos::max(Real(0.02), Kokkos::min(Real(30.0), d_mm));
    Real d_mean = d_mm * Real(1.0e-3);

    Real mu_i = Real(2.0) * (Real(1.0) - fr);
    if (zi > Real(0.0)) {
        Real G_obs_r = Real(0.0);
        if (zi >= Real(1.0e-35) && zi <= Real(1.0e15) &&
            ni_safe >= Real(1.0e-12) && ni_safe <= Real(1.0e18)) {
            const Real d_mm3 = d_mm * d_mm * d_mm;
            const Real denom = ni_safe * (d_mm3 * d_mm3);
            if (denom > Real(0.0)) {
                G_obs_r = (zi * Real(1.0e18)) / denom;
            }
        } else {
            const double n_d6 = p3_ice_n_d6(qi, ni, rho_eff);
            if (n_d6 > 0.0) G_obs_r = static_cast<Real>(static_cast<double>(zi) / n_d6);
        }
        if (G_obs_r > Real(0.0)) {
            mu_i = p3_invert_mu_from_G(G_obs_r);
        }
    }
    Real G_mu = p3_gamma_G(mu_i);

    Real rho_fac = fast_pow_pos(Real(1.225) / Kokkos::max(Real(0.05), rho_air), Real(0.54));
    Real vt_snow = p3_vt_snow_hw10(d_mean, rho_eff, rho_air, rho_fac);
    Real cd_rime = Real(0.6) + Real(0.6) * (Real(1.0) - fr);
    Real vt_rime = Kokkos::sqrt(Real(4.0 / 3.0) * static_cast<Real>(phys::g) * rho_eff * d_mean /
                                (Kokkos::max(Real(0.05), rho_air) * cd_rime));
    Real vt_m = (Real(1.0) - fr) * vt_snow + fr * vt_rime;
    vt_m = Kokkos::max(Real(0.005), Kokkos::min(Real(25.0), vt_m));

    // Exact power-law exponent b_v blended continuously from snow (0.41) to graupel/hail (0.50)
    Real b_v = (Real(1.0) - fr) * Real(0.41) + fr * Real(0.50);
    Real r_vn = ((mu_i + Real(3.0)) * (mu_i + Real(2.0)) * (mu_i + Real(1.0))) /
                ((mu_i + Real(3.0) + b_v) * (mu_i + Real(2.0) + b_v) * (mu_i + Real(1.0) + b_v));
    Real r_vz = ((mu_i + Real(6.0) + b_v) * (mu_i + Real(5.0) + b_v) * (mu_i + Real(4.0) + b_v)) /
                ((mu_i + Real(6.0)) * (mu_i + Real(5.0)) * (mu_i + Real(4.0)));

    Real vt_n = Kokkos::min(vt_m, Kokkos::max(Real(0.001), vt_m * r_vn));
    Real vt_z = Kokkos::max(vt_m, Kokkos::min(Real(34.0), vt_m * r_vz));

    out.base.fr      = fr;
    out.base.rho_r   = rho_r;
    out.base.rho_eff = rho_eff;
    out.base.d_mean  = d_mean;
    out.base.vt_mass = vt_m;
    out.base.vt_num  = vt_n;
    out.mu_i         = mu_i;
    out.vt_z         = vt_z;
    out.G_mu         = G_mu;
    return out;
}

// Layer-1 compile-time C++20 seam contract for production P3 column accessors
// (applied via static_assert on State4DP3Column & Gale3DP3Column; standalone unit-test mocks stay unbroken).
template <typename Col>
concept P3ColumnAccessor = requires(Col& c, const Col& cc, int k, Real r) {
    { c.thp(k) } -> std::convertible_to<Real&>;
    { cc.pip(k) } -> std::convertible_to<Real>;
    { cc.w_half(k) } -> std::convertible_to<Real>;
    { c.qv(k) } -> std::convertible_to<Real&>;
    { c.qc(k) } -> std::convertible_to<StorageReal&>;
    { c.nc(k) } -> std::convertible_to<StorageReal&>;
    { c.qr(k) } -> std::convertible_to<StorageReal&>;
    { c.nr(k) } -> std::convertible_to<StorageReal&>;
    { c.qi(k) } -> std::convertible_to<StorageReal&>;
    { c.qir(k) } -> std::convertible_to<StorageReal&>;
    { c.bir(k) } -> std::convertible_to<StorageReal&>;
    { c.ni(k) } -> std::convertible_to<StorageReal&>;
    { cc.th_bar(k) } -> std::convertible_to<Real>;
    { cc.pi_bar(k) } -> std::convertible_to<Real>;
    { cc.rho_bar(k) } -> std::convertible_to<Real>;
    { cc.dz_s(k) } -> std::convertible_to<Real>;
    { cc.land_frac() } -> std::convertible_to<Real>;
    { c.add_precip_rain(r) };
    { c.add_precip_ice(r) };
};

// Blahak (2007) / Thompson (2008) smooth wet-growth & melting-layer ice dielectric factor
// (bit-identical to echo::ensemble::compute_p3_ice_rime_boost in diagnostics.hpp & radar_p3_inverse.hpp).
ECHO_INLINE double p3_ice_rime_boost(double fr, double rho_r, double rho_eff,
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

// W3.3A: 3-Moment Rayleigh radar reflectivity factor Ze_ice [mm^6 m^-3] using prognostic Zi [m^6 kg^-1]
// and dynamic mu_i (Milbrandt et al. 2021). Matches diagnostics.hpp wet-hail dielectric rime_boost.
ECHO_INLINE double compute_p3_ice_ze_3mom_mm6_m3(Real rho, Real qi, Real qir, Real bir,
                                                 Real ni, Real zi,
                                                 Real T_k = Real(263.15),
                                                 Real q_liq = Real(0.0)) {
    constexpr Real q_tiny = Real(1.0e-10);
    if (qi <= q_tiny) return 0.0;
    IceProps3M ip3 = compute_p3_ice_props_3m(qi, qir, bir, ni, zi, rho);
    const double fr = static_cast<double>(ip3.base.fr);
    const double rho_r = static_cast<double>(ip3.base.rho_r);
    const double rho_eff = static_cast<double>(ip3.base.rho_eff);
    const double n_d6 = p3_ice_n_d6(qi, ni, ip3.base.rho_eff);
    double zi_use = (zi > Real(0.0))
                        ? Kokkos::max((4896.0 / 2730.0) * n_d6, Kokkos::min(20.0 * n_d6, static_cast<double>(zi)))
                        : (static_cast<double>(ip3.G_mu) * n_d6);
    // v5.4.0: Apply (1 - fr)-weighted melted-equivalent d_snow_cap conserving qi (matching 2M
    // diagnostics.hpp:171-172 for unrimed snow while leaving convective graupel/hail fr -> 1 untouched).
    const double iwc_g = Kokkos::max(1.0e-6, static_cast<double>(rho) * static_cast<double>(qi) * 1000.0);
    const double d_snow_cap = Kokkos::max(0.10e-3, Kokkos::min(0.95e-3, 0.72e-3 * Kokkos::pow(iwc_g, 0.22)));
    const double d_eq_cap = d_snow_cap + 10.0e-3 * (fr * fr) * Kokkos::max(0.0, (rho_eff - 200.0) / 700.0);
    const double ni_eff_cap = Kokkos::max(1.0, static_cast<double>(ni));
    const double d_eq_w = Kokkos::cbrt(6.0 * (static_cast<double>(qi) / ni_eff_cap) / (phys::pi_num * phys::rho_w));
    if (d_eq_w > d_eq_cap && d_eq_w > 1.0e-9) {
        const double r_cap = d_eq_cap / d_eq_w;
        zi_use *= (r_cap * r_cap * r_cap);
    }
    const double dT_anvil = Kokkos::max(-40.0, Kokkos::min(0.0, static_cast<double>(T_k) - 263.15));
    const double t_fac = (1.0 - fr) * Kokkos::exp(0.15 * dT_anvil) + fr;
    const double rho_ratio = rho_eff / phys::rho_w;
    const double rime_boost = p3_ice_rime_boost(
        fr, rho_r, rho_eff, static_cast<double>(T_k), static_cast<double>(q_liq));
    return rime_boost * t_fac * static_cast<double>(rho) * zi_use * (rho_ratio * rho_ratio) * 1.0e18;
}

// W3.3A: 3-Moment maximum hail diameter diagnosis d_hail_max [mm] using dynamic Gamma (mu_i, lam_i)
// inverted from prognostic Zi (Milbrandt & Yau 2006 / Milbrandt et al. 2021):
// Upper-tail diameter where cumulative hail concentration N(D >= d_max) = N_crit (1e-3 m^-3).
ECHO_INLINE Real compute_p3_hail_diam_3mom_mm(Real rho, Real qi, Real qir, Real bir, Real ni, Real zi) {
    if (qi <= Real(1.0e-7) || qir <= Real(1.0e-4)) return Real(0.0);
    IceProps3M ip3 = compute_p3_ice_props_3m(qi, qir, bir, ni, zi, rho);
    if (ip3.base.rho_r <= Real(400.0)) return Real(0.0);

    const Real mu = ip3.mu_i;
    const Real dm = Kokkos::max(Real(1.0e-4), ip3.base.d_mean);
    const Real lam = Kokkos::cbrt((mu + Real(3.0)) * (mu + Real(2.0)) * (mu + Real(1.0))) / dm;

    const Real n_vol = Kokkos::max(Real(2.0e-3), rho * Kokkos::max(Real(1.0e-6), ni));
    const Real p_tail = Kokkos::max(Real(1.0e-7), Kokkos::min(Real(0.5), Real(1.0e-3) / n_vol));
    // Abramowitz & Stegun (26.2.23) device-safe standard normal upper quantile z_p
    const Real t_p = Kokkos::sqrt(Real(-2.0) * Kokkos::log(p_tail));
    const Real z_p = t_p - (Real(2.515517) + Real(0.802853) * t_p + Real(0.010328) * t_p * t_p) /
                           (Real(1.0) + Real(1.432788) * t_p + Real(0.189269) * t_p * t_p +
                            Real(0.001308) * t_p * t_p * t_p);

    // Wilson-Hilferty exact Gamma(mu+1) upper quantile x_p -> d_max = x_p / lam
    const Real k_sh = mu + Real(1.0);
    const Real wh   = Real(1.0) - Real(1.0) / (Real(9.0) * k_sh) + z_p / (Real(3.0) * Kokkos::sqrt(k_sh));
    const Real x_p  = k_sh * wh * wh * wh;
    const Real d_m  = x_p / Kokkos::max(Real(10.0), lam);
    const Real d_mm = Real(1000.0) * d_m * Kokkos::sqrt(ip3.base.rho_r / Real(900.0));
    return Kokkos::max(Real(0.0), Kokkos::min(Real(120.0), d_mm));
}

// W3.3B: Decoupled, concave hard-capped Twomey wildfire smoke CCN concentration [kg^-1]:
//   n_ccn_eff = min(1.5e9, nc0 + alpha * q_smoke^beta),  alpha = 2.0e12, beta = 0.5
// Strictly returns nc0 bit-identically when q_smoke <= 0; hard-capped at 1.5e9 kg^-1 to prevent
// runaway droplet locking in dense wildfire plumes.
ECHO_INLINE Real compute_smoke_ccn_eff(Real nc0, Real q_smoke) {
    constexpr Real ccn_cap   = Real(1.5e9);
    constexpr Real ccn_alpha = Real(2.0e12);
    if (q_smoke <= Real(0.0)) return nc0;
    const Real boost = ccn_alpha * Kokkos::sqrt(q_smoke);
    return Kokkos::min(ccn_cap, nc0 + boost);
}

// Physical lower bound on ice number concentration ni [kg^-1] matching max mean diameter
// (d_i <= 8 mm for Cat 1 snow/ice; d_i <= 25 mm for Cat 2 severe hail; prevents unbounded
// gravitational size-sorting collapse of ni/qi at falling leading edges).
template <bool IsCat2 = false>
ECHO_INLINE Real p3_ice_ni_min(Real qi, Real qir, Real bir) {
    constexpr Real q_tiny = Real(1.0e-12);
    if (qi <= q_tiny) return Real(0.0);
    Real fr = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), qir / qi));
    Real rho_r = (bir > Real(1.0e-15) && qir > q_tiny)
                     ? Kokkos::max(Real(50.0), Kokkos::min(Real(900.0), qir / bir))
                     : Real(300.0);
    Real rho_eff = Kokkos::max(Real(50.0), Kokkos::min(Real(917.0), (Real(1.0) - fr) * Real(100.0) + fr * rho_r));
    // Cat 1: m_max(8 mm) = (pi/6)*(8e-3)^3 * rho_eff; Cat 2: m_max(25 mm) = (pi/6)*(25e-3)^3 * rho_eff
    Real m_max = (IsCat2 ? Real(8.1812309e-6) : Real(2.68082573e-7)) * rho_eff;
    return qi / m_max;
}

template <bool IsCat2 = false>
ECHO_INLINE void p3_ice_sanitize(Real& qi_k, Real& qir_k, Real& bir_k, Real& ni_k) {
    constexpr Real q_tiny = Real(1.0e-12);
    if (qi_k <= q_tiny) {
        qi_k = qir_k = bir_k = ni_k = Real(0.0);
    } else {
        qir_k = Kokkos::min(qi_k, Kokkos::max(Real(0.0), qir_k));
        bir_k = Kokkos::max(qir_k / Real(900.0), Kokkos::min(qir_k / Real(50.0), bir_k));
        ni_k  = Kokkos::max(ni_k, p3_ice_ni_min<IsCat2>(qi_k, qir_k, bir_k));
    }
}

// W3.3A: 3-Moment ice sanitization enforcing Gamma PSD realizability mu_i in [0, 12]
// (G(12) * M3^2/M0 <= Zi <= G(0) * M3^2/M0) and initializing Zi cleanly if cold-started at 0.
// Uses scaled FP32 cbrtf fast path (FP64 fallback only for extreme trace exponents).
template <bool IsCat2 = false>
ECHO_INLINE void p3_ice_sanitize_3m(Real& qi_k, Real& qir_k, Real& bir_k, Real& ni_k, Real& zi_k) {
    constexpr Real q_tiny = Real(1.0e-12);
    p3_ice_sanitize<IsCat2>(qi_k, qir_k, bir_k, ni_k);
    if (qi_k <= q_tiny) {
        zi_k = Real(0.0);
        return;
    }
    Real fr = Real(0.0), rho_r = Real(300.0);
    Real rho_eff = p3_ice_rho_eff(qi_k, qir_k, bir_k, fr, rho_r);
    const Real ni_s = Kokkos::max(Real(1.0e-12), ni_k);
    const Real d_mm = Kokkos::max(
        Real(0.02),
        Kokkos::min(Real(30.0),
                    Kokkos::cbrt((Real(6.0e9) * (qi_k / ni_s)) / (static_cast<Real>(phys::pi_num) * rho_eff))));
    const Real d_mm3 = d_mm * d_mm * d_mm;
    const Real n_d6_mm6 = ni_s * (d_mm3 * d_mm3);
    if (n_d6_mm6 >= Real(1.0e-18) && n_d6_mm6 <= Real(1.0e35)) {
        const Real n_d6_f = n_d6_mm6 * Real(1.0e-18);
        constexpr Real G_min_r = Real(4896.0 / 2730.0);
        constexpr Real G_max_r = Real(20.0);
        if (zi_k <= Real(0.0)) {
            Real mu_def = Real(2.0) * (Real(1.0) - fr);
            zi_k = p3_gamma_G(mu_def) * n_d6_f;
        } else {
            zi_k = Kokkos::max(G_min_r * n_d6_f, Kokkos::min(G_max_r * n_d6_f, zi_k));
        }
        return;
    }
    const double n_d6 = p3_ice_n_d6(qi_k, ni_k, rho_eff);
    constexpr double G_min_d = 4896.0 / 2730.0;
    constexpr double G_max_d = 20.0;
    if (zi_k <= Real(0.0)) {
        Real mu_def = Real(2.0) * (Real(1.0) - fr);
        zi_k = static_cast<Real>(static_cast<double>(p3_gamma_G(mu_def)) * n_d6);
    } else {
        double zi_d = Kokkos::max(G_min_d * n_d6, Kokkos::min(G_max_d * n_d6, static_cast<double>(zi_k)));
        zi_k = static_cast<Real>(zi_d);
    }
}

// Stage-A bimodal ni-dilution guard (Milbrandt & Morrison 2016, JAS Part III):
// active ONLY once genuine rimed graupel/hail mass occupies the single ice category
// (qir > 0.1 g/kg, smooth ramp to 0.5 g/kg), so initial storm glaciation, winter snow,
// and stratiform clouds (fr ~ 0 or qir <= 0.1 g/kg) stay 100% untouched while mature
// hail cores are protected from 10^5..10^8 kg^-1 small-crystal ni collapse.
ECHO_INLINE Real p3_bimodal_nuc_weight(Real qi, Real qir, Real& fr_out) {
    constexpr Real q_tiny = Real(1.0e-12);
    if (qi <= q_tiny) {
        fr_out = Real(0.0);
        return Real(1.0);
    }
    fr_out = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), qir / qi));
    Real f_core = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (qir - Real(1.0e-4)) * Real(2500.0)));
    Real om = Real(1.0) - fr_out * f_core;
    return om * om;
}

// Cat-1 rimed-core ni-dilution protection weight (1-cat: bit-identical to p3_bimodal_nuc_weight;
// 2-cat: keeps unrimed/lightly-rimed snow fr <= 0.60 or qir <= 0.1 g/kg 100% free to nucleate while
// protecting already-rimed Cat-1 graupel/hail cores qir > 0.1 g/kg, fr > 0.60 from Cooper/Bigg-qc/HM
// crystal ni explosion prior to full Cat-1 -> Cat-2 separation).
template <bool Enable2Cat>
ECHO_INLINE Real p3_cat1_nuc_weight(Real qi, Real qir, Real& fr_out) {
    Real w = p3_bimodal_nuc_weight(qi, qir, fr_out);
    if constexpr (Enable2Cat) {
        if (fr_out <= Real(0.6) || qir <= Real(1.0e-4)) return Real(1.0);
        Real f_fr = Kokkos::min(Real(1.0), (fr_out - Real(0.6)) * Real(10.0));
        return Real(1.0) - f_fr * (Real(1.0) - w);
    } else {
        return w;
    }
}

// Raindrop mean diameter and analytical exponential-PSD mass/number-weighted fall speeds
// (Morrison & Milbrandt 2015 / Atlas-Ulbrich integrated over N(D) = N0 * exp(-lambda * D))
ECHO_INLINE void compute_rain_fallspeed(Real qr, Real nr, Real rho_air,
                                        Real& d_rain, Real& vt_m, Real& vt_n) {
    constexpr Real q_tiny = Real(1.0e-12);
    if (qr <= q_tiny) {
        d_rain = Real(0.0);
        vt_m = Real(0.0);
        vt_n = Real(0.0);
        return;
    }
    Real nr_safe = Kokkos::max(Real(1.0), nr);
    Real m_r = qr / nr_safe;
    d_rain = Kokkos::cbrt(Real(6.0) * m_r / (static_cast<Real>(phys::pi_num) * static_cast<Real>(phys::rho_w)));
    d_rain = Kokkos::max(Real(8.0e-5), Kokkos::min(Real(5.0e-3), d_rain));

    // Exponential PSD slope parameter lambda = (pi * rho_w * Nr / qr)^(1/3) = 6^(1/3) / d_rain [m^-1]
    constexpr Real cbrt6 = Real(1.8171205928321397);
    Real lam      = cbrt6 / d_rain;
    Real inv_fac  = Real(1.0) / (Real(1.0) + Real(600.0) / lam);
    Real inv_fac2 = inv_fac * inv_fac;
    Real inv_fac4 = inv_fac2 * inv_fac2;

    Real rho_fac = Kokkos::sqrt(Real(1.225) / Kokkos::max(Real(0.05), rho_air));
    Real vtm_raw = (Real(9.65) - Real(10.3) * inv_fac4) * rho_fac;
    Real vtn_raw = (Real(9.65) - Real(10.3) * inv_fac)  * rho_fac;
    vt_m = Kokkos::max(Real(0.0), Kokkos::min(Real(12.0), vtm_raw));
    // Bound rain number fallspeed (vt_n >= 0.80 * vt_m, matching narrowed Gamma mu_r > 0
    // PSD in Morrison & Milbrandt 2015 P3) to prevent unphysical 2M exponential size-sorting
    // collapse of nr at rain-shaft leading edges (restores sub-cloud cold-pool evaporation
    // and eliminates +14 dB big-drop reflectivity inflation).
    vt_n = Kokkos::max(Real(0.80) * vt_m, Kokkos::min(vt_m, vtn_raw));
}

// Fast exact Exner->pressure approximation p = p0 * pi^(cp/Rd) using pi^3.5 = pi^3 * sqrt(pi)
ECHO_INLINE Real fast_p_from_pi(Real pi_tot, Real p0_r) {
    return p0_r * (pi_tot * pi_tot * pi_tot * Kokkos::sqrt(pi_tot));
}

// Warp-strided shared-memory or zero-stack sedimentation buffer accessors for
// step_p3_column_impl (P3-1: default path uses a unified inline buffer-free direct-column
// sedimentation sweep -> 0 B local sed arrays AND 100% SROA on ColumnAccessor!).
constexpr int P3_SED_BUF = 64;
constexpr int P3_SED_SMEM_FLOATS_PER_THREAD = 6 * P3_SED_BUF;

struct NoLocalSedBuf {
    static constexpr bool use_external_buf = false;
    static constexpr bool has_smoke_flux   = false;
};

struct LocalP3SmokeFluxBuf {
    static constexpr bool use_external_buf = false;
    static constexpr bool has_smoke_flux   = true;

    Real fr_flux_b[P3_SED_BUF]; // Time-averaged downward rain mass flux [kg m^-2 s^-1] for smoke washout
    Real fi_flux_b[P3_SED_BUF]; // Time-averaged downward ice/snow mass flux [kg m^-2 s^-1] for smoke washout

    ECHO_INLINE Real& fr_flux(int k) { return fr_flux_b[k]; }
    ECHO_INLINE Real& fi_flux(int k) { return fi_flux_b[k]; }
};

struct SmemP3SedBuf {
    static constexpr bool use_external_buf = true;
    static constexpr bool has_smoke_flux   = false;

    Real* base;
    int tid;
    int stride;

    ECHO_INLINE Real& slot(int s, int k) { return base[(s * P3_SED_BUF + k) * stride + tid]; }
    ECHO_INLINE Real& rho(int k)  { return slot(0, k); }
    ECHO_INLINE Real& mass(int k) { return slot(1, k); }
    ECHO_INLINE Real& s0(int k)   { return slot(2, k); }
    ECHO_INLINE Real& s1(int k)   { return slot(3, k); }
    ECHO_INLINE Real& s2(int k)   { return slot(4, k); }
    ECHO_INLINE Real& s3(int k)   { return slot(5, k); }
};

// Shared sub-zero (T < T0) P3 ice microphysics step for Cat 1 (IsCat2=false) or Cat 2 (IsCat2=true):
// vapor deposition/porosity-sublimation, Macklin+Schumann-Ludlam qc riming + Hallett-Mossop
// (C1-TRAP-2: Cat-2 HM splinters split dq_hm directly from newly-rimed qc -> Cat 1),
// qr collection, and (Cat 1 only) aggregation + (1-cat only) MP-2.2 cirrus sweep.
// When Enable3Mom == true, prognostically evolves 6th-moment zi_k (and zi1_hm for Cat-2 HM splinters).
template <bool Enable2Cat, bool IsCat2, bool Enable3Mom>
ECHO_INLINE void p3_ice_subzero_step_impl(Real& T, Real& th_tot, Real pi_tot, Real p_tot, Real rho, Real dt_r,
                                          Real& qv_k, Real& qc_k, Real& nc_k, Real& qr_k, Real& nr_k,
                                          Real& qi_k, Real& qir_k, Real& bir_k, Real& ni_k,
                                          Real& qi1_hm, Real& ni1_hm,
                                          Real& zi_k, Real& zi1_hm,
                                          Real spp_rime_mult = Real(1.0)) {
    constexpr Real q_tiny = Real(1.0e-12);
    constexpr Real cp_r   = static_cast<Real>(phys::cp);
    constexpr Real lf_r   = static_cast<Real>(phys::Lf);
    constexpr Real ls_r   = static_cast<Real>(phys::Ls);
    constexpr Real rv_r   = static_cast<Real>(phys::Rv);
    constexpr Real t0_r   = static_cast<Real>(phys::T0);
    constexpr Real p0_r   = static_cast<Real>(phys::p0);

    if constexpr (!(Enable2Cat && IsCat2)) {
        (void)qi1_hm;
        (void)ni1_hm;
        (void)zi1_hm;
    }
    if constexpr (!Enable3Mom) {
        (void)zi_k;
        (void)zi1_hm;
    }
    if (qi_k <= q_tiny) return;
    IceProps ip{};
    Real mu_cur = Real(2.0);
    if constexpr (Enable3Mom) {
        IceProps3M ip3 = compute_p3_ice_props_3m(qi_k, qir_k, bir_k, ni_k, zi_k, rho);
        ip = ip3.base;
        mu_cur = ip3.mu_i;
    } else {
        ip = compute_p3_ice_props(qi_k, qir_k, bir_k, ni_k, rho);
    }

    Real es_i = p3_esat_ice(T);
    Real qs_i = qsat_from_es(es_i, p_tot);
    Real dv = Real(2.11e-5) * fast_pow_pos(T / t0_r, Real(1.94)) * (p0_r / p_tot);
    Real ka = Real(2.43e-2) * (T / t0_r);
    Real ab_i = Kokkos::max(Real(1.0),
                            (ls_r * ls_r) / (ka * rv_r * T * T) +
                            (rv_r * T) / (dv * Kokkos::max(Real(1.0), es_i)));
    Real re_i = rho * ip.vt_mass * ip.d_mean / Real(1.7e-5);
    Real f_vent = Real(0.78) + Real(0.31) * Kokkos::sqrt(Kokkos::max(Real(0.0), re_i));
    Real s_i = (qv_k - qs_i) / Kokkos::max(Real(1.0e-8), qs_i);
    Real dep_rate = Real(0.0);
    if (s_i >= Real(0.0)) {
        dep_rate = Real(2.0) * static_cast<Real>(phys::pi_num) * ni_k *
                   ip.d_mean * f_vent * s_i / ab_i;
    } else {
        // Porosity-weighted snow & rimed-outflow sublimation in subsaturated air:
        // smoothly taper aggregate porosity enhancement to 0 for compact pristine cirrus
        // (d_sol <= 100 um) while staying exact 0-ULP unchanged for snow aggregates (>= 250 um).
        Real d_sol_sub = ip.d_mean * Kokkos::cbrt(ip.rho_eff * Real(1.0 / 917.0));
        Real u_por     = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0),
                                     (d_sol_sub - Real(1.0e-4)) * Real(1.0 / 1.5e-4)));
        Real f_agg_por = u_por * u_por * (Real(3.0) - Real(2.0) * u_por);
        Real por = f_agg_por * Kokkos::max(Real(0.0),
                                           Kokkos::min(Real(1.0),
                                                       Real(1.0) - (ip.rho_eff - Real(100.0)) * Real(1.0 / 800.0)));
        Real ni_sub = Kokkos::max(ni_k, por * Kokkos::min(Real(2.0e4), qi_k / Real(1.8e-7)));
        Real d_sub  = (ni_sub > ni_k)
                          ? Kokkos::max(Real(2.0e-5),
                                        Kokkos::min(Real(0.03),
                                                    Kokkos::cbrt(Real(6.0) * (qi_k / Kokkos::max(Real(1.0), ni_sub)) /
                                                                 (static_cast<Real>(phys::pi_num) * ip.rho_eff))))
                          : ip.d_mean;
        Real psd_sub = Real(1.0) + Real(0.8) * por;
        dep_rate = Real(2.0) * static_cast<Real>(phys::pi_num) * psd_sub * ni_sub *
                   d_sub * f_vent * s_i / ab_i;
    }

    Real dq_dep = dep_rate * dt_r;
    if (dq_dep > Real(0.0)) {
        Real max_dep = Kokkos::max(Real(0.0), (qv_k - qs_i) /
                       (Real(1.0) + (ls_r * ls_r * qs_i) / (cp_r * rv_r * T * T)));
        dq_dep = Kokkos::min(dq_dep, max_dep);
    } else {
        Real max_sub = Kokkos::min(qi_k, Kokkos::max(Real(0.0), (qs_i - qv_k) /
                       (Real(1.0) + (ls_r * ls_r * qs_i) / (cp_r * rv_r * T * T))));
        dq_dep = -Kokkos::min(-dq_dep, max_sub);
    }
    qv_k -= dq_dep;
    const Real qi_pre_dep = qi_k;
    if (dq_dep < Real(0.0) && qi_k > q_tiny) {
        Real frac_rem = Kokkos::max(Real(0.0), (qi_k + dq_dep) / qi_k);
        qir_k *= frac_rem;
        bir_k *= frac_rem;
        ni_k  *= frac_rem;
        if constexpr (Enable3Mom) {
            zi_k *= frac_rem;
        }
    }
    qi_k = Kokkos::max(Real(0.0), qi_k + dq_dep);
    if constexpr (Enable3Mom) {
        if (dq_dep > Real(0.0) && qi_pre_dep > q_tiny) {
            // Diffusional growth narrows PSD: exact analytical alpha_dep = 2*(mu+3)/(mu+6)
            Real alpha_dep = Real(2.0) * (mu_cur + Real(3.0)) / (mu_cur + Real(6.0));
            zi_k *= fast_pow_pos(qi_k / qi_pre_dep, alpha_dep);
        }
    }
    th_tot += (ls_r / (cp_r * pi_tot)) * dq_dep;
    T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));

    // Riming of cloud water qc onto ice (Macklin 1962 + Schumann-Ludlam wet-growth density)
    if (qc_k > q_tiny && qi_k > q_tiny) {
        Real area_i = static_cast<Real>(phys::pi_num * 0.25) * ip.d_mean * ip.d_mean;
        Real e_ci = Real(0.5);
        if (spp_rime_mult != Real(1.0)) e_ci *= spp_rime_mult;
        Real rime_rate = e_ci * rho * ni_k * area_i * ip.vt_mass * qc_k;
        Real dq_rim = Kokkos::min(qc_k, rime_rate * dt_r);

        Real nc_rim_safe = Kokkos::max(Real(1.0e5), nc_k);
        Real r_v_drop    = Kokkos::cbrt(Real(2.38732415e-4) * (qc_k / nc_rim_safe));
        Real r_eff_um    = Kokkos::max(Real(6.0), Kokkos::min(Real(25.0), Real(1.25e6) * r_v_drop));
        Real dT_s        = (lf_r * e_ci * rho * qc_k * ip.d_mean * ip.vt_mass) /
                           Kokkos::max(Real(1.0e-6), Real(8.0) * ka * f_vent);
        Real tc_surf     = Kokkos::max(Real(0.5), (t0_r - T) - dT_s);
        Real ri_param    = r_eff_um * ip.vt_mass / tc_surf;
        Real rho_rim_new = Kokkos::max(Real(100.0),
                           Kokkos::min(Real(900.0),
                                       Real(110.0) * fast_pow_pos(Kokkos::max(Real(0.1), ri_param), Real(0.76))));

        Real frac_rim = dq_rim / Kokkos::max(q_tiny, qc_k);
        qc_k  -= dq_rim;
        nc_k  *= Kokkos::max(Real(0.0), Real(1.0) - frac_rim);
        th_tot += (lf_r / (cp_r * pi_tot)) * dq_rim;
        T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));

        Real qi_pre_rim = qi_k;
        Real rho_pre_rim = ip.rho_eff;
        if constexpr (Enable3Mom) {
            Real fr_tmp = Real(0.0), rr_tmp = Real(300.0);
            rho_pre_rim = p3_ice_rho_eff(qi_k, qir_k, bir_k, fr_tmp, rr_tmp);
        }

        if constexpr (Enable2Cat && IsCat2) {
            // C1-TRAP-2 / GUARD C1-2: split Hallett-Mossop secondary-ice seed mass directly from
            // newly-rimed qc (dq_hm -> Cat 1; dq_rim - dq_hm -> Cat 2) so qir2 <= qi2, bir2 bounds,
            // and Delta(qc + qi1 + qi2) == 0 hold by construction.
            Real dq_hm = Real(0.0);
            Real dn_hm = Real(0.0);
            if (T >= Real(265.15) && T <= Real(269.15)) {
                Real hm_fac = (T < Real(267.15))
                                  ? (T - Real(265.15)) * Real(0.5)
                                  : (Real(269.15) - T) * Real(0.5);
                dn_hm = Real(3.5e8) * hm_fac * dq_rim;
                dq_hm = Kokkos::min(Real(0.01) * dq_rim, dn_hm * Real(1.0e-12));
                if (dq_hm <= q_tiny) {
                    dq_hm = Real(0.0);
                    dn_hm = Real(0.0);
                }
            }
            Real dq_to_cat2 = dq_rim - dq_hm;
            qi_k  += dq_to_cat2;
            qir_k += dq_to_cat2;
            bir_k += dq_to_cat2 / rho_rim_new;
            if (dq_hm > Real(0.0)) {
                qi1_hm += dq_hm;
                ni1_hm += dn_hm;
                if constexpr (Enable3Mom) {
                    zi1_hm += p3_zi_from_moments(dq_hm, dn_hm, Real(100.0), Real(4.0));
                }
            }
        } else {
            qi_k  += dq_rim;
            qir_k += dq_rim;
            bir_k += dq_rim / rho_rim_new;
            if (T >= Real(265.15) && T <= Real(269.15)) {
                Real fr_hm = Real(0.0);
                Real nuc_w_hm = p3_cat1_nuc_weight<Enable2Cat>(qi_k, qir_k, fr_hm);
                Real hm_fac = (T < Real(267.15))
                                  ? (T - Real(265.15)) * Real(0.5)
                                  : (Real(269.15) - T) * Real(0.5);
                ni_k += nuc_w_hm * Real(3.5e8) * hm_fac * dq_rim;
            }
        }

        if constexpr (Enable3Mom) {
            if (qi_pre_rim > q_tiny && dq_rim > Real(0.0)) {
                Real fr_post = Real(0.0), rr_post = Real(300.0);
                Real rho_post = p3_ice_rho_eff(qi_k, qir_k, bir_k, fr_post, rr_post);
                Real vol_ratio = Kokkos::max(Real(0.5),
                                             (qi_k / rho_post) / Kokkos::max(Real(1.0e-18), qi_pre_rim / rho_pre_rim));
                Real b_v = (Real(1.0) - fr_post) * Real(0.41) + fr_post * Real(0.50);
                Real alpha_rim = Real(2.0) * ((mu_cur + Real(5.0) + b_v) * (mu_cur + Real(4.0) + b_v) * (mu_cur + Real(3.0) + b_v)) /
                                 ((mu_cur + Real(6.0)) * (mu_cur + Real(5.0)) * (mu_cur + Real(4.0)));
                // Milbrandt et al. (2021) riming moment closure floor: prevents alpha_rim ~ 1.44
                // from collapsing mu_i -> 12 (monodisperse) under sustained riming growth.
                alpha_rim = Kokkos::max(Real(1.92), alpha_rim);
                zi_k *= fast_pow_pos(vol_ratio, alpha_rim);
            }
        } else {
            (void)qi_pre_rim;
            (void)rho_pre_rim;
        }
    }

    // Rain-ice collection
    if (qr_k > q_tiny && qi_k > q_tiny) {
        Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
        compute_rain_fallspeed(qr_k, nr_k, rho, d_r, vtr_m, vtr_n);
        Real dv_ri = Kokkos::abs(vtr_m - ip.vt_mass) + Real(0.5);
        Real cross = static_cast<Real>(phys::pi_num * 0.25) *
                     (ip.d_mean + d_r) * (ip.d_mean + d_r);
        Real coll_rate = Real(0.8) * rho * ni_k * cross * dv_ri * qr_k;
        Real dq_ri = Kokkos::min(qr_k, coll_rate * dt_r);
        Real frac_r = dq_ri / Kokkos::max(q_tiny, qr_k);
        Real qi_pre_ri = qi_k;
        Real rho_pre_ri = ip.rho_eff;
        if constexpr (Enable3Mom) {
            Real fr_tmp = Real(0.0), rr_tmp = Real(300.0);
            rho_pre_ri = p3_ice_rho_eff(qi_k, qir_k, bir_k, fr_tmp, rr_tmp);
        }
        qr_k  -= dq_ri;
        nr_k  *= (Real(1.0) - frac_r);
        qi_k  += dq_ri;
        qir_k += dq_ri;
        bir_k += dq_ri / Real(900.0);
        if constexpr (Enable3Mom) {
            if (qi_pre_ri > q_tiny && dq_ri > Real(0.0)) {
                Real fr_post = Real(0.0), rr_post = Real(300.0);
                Real rho_post = p3_ice_rho_eff(qi_k, qir_k, bir_k, fr_post, rr_post);
                Real vol_ratio = Kokkos::max(Real(0.5),
                                             (qi_k / rho_post) / Kokkos::max(Real(1.0e-18), qi_pre_ri / rho_pre_ri));
                Real b_v = (Real(1.0) - fr_post) * Real(0.41) + fr_post * Real(0.50);
                Real alpha_rim = Real(2.0) * ((mu_cur + Real(5.0) + b_v) * (mu_cur + Real(4.0) + b_v) * (mu_cur + Real(3.0) + b_v)) /
                                 ((mu_cur + Real(6.0)) * (mu_cur + Real(5.0)) * (mu_cur + Real(4.0)));
                alpha_rim = Kokkos::max(Real(1.92), alpha_rim);
                zi_k *= fast_pow_pos(vol_ratio, alpha_rim);
            }
        } else {
            (void)qi_pre_ri;
            (void)rho_pre_ri;
        }
        th_tot += (lf_r / (cp_r * pi_tot)) * dq_ri;
        T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
    }

    // Ice self-collection (aggregation): Cat 1 unrimed/partially-rimed snow only
    if constexpr (!IsCat2) {
        if (qi_k > q_tiny && qv_k >= Real(0.95) * qs_i && ip.fr < Real(0.99)) {
            Real ni_floor = Real(10.0) + (Real(1.0) - ip.fr) * Kokkos::min(Real(2.0e4), qi_k / Real(1.8e-7));
            if (ni_k > ni_floor) {
                Real ni_pre_agg = ni_k;
                // Anchor steeper cold-crystal sticking-efficiency rolloff at T < -20 C (253.15 K)
                // so wet snow and DGZ (T >= -20 C) remain exact 0-ULP unchanged.
                Real dT_cold = Kokkos::min(Real(0.0), T - Real(253.15));
                Real e_agg = (Real(1.0) - ip.fr) *
                             Kokkos::min(Real(0.5),
                                         Real(0.1) * p3_fast_exp(Real(0.03) * (T - t0_r) + Real(0.08) * dT_cold));
                Real agg_c = e_agg * rho * static_cast<Real>(phys::pi_num * 0.25) *
                             ip.d_mean * ip.d_mean * Real(0.2) * ip.vt_mass;
                ni_k = Kokkos::max(ni_floor, ni_k / (Real(1.0) + agg_c * ni_k * dt_r));
                if constexpr (Enable3Mom) {
                    // v5.4.0: Conserve Gamma shape parameter mu_i under snow aggregation (exponent 1.15 -> 1.00)
                    // so self-collection does not spuriously broaden PSD toward mu -> 0 (+5.2 dB Ze blowup).
                    if (ni_k > Real(0.0) && ni_pre_agg > ni_k) {
                        zi_k *= (ni_pre_agg / ni_k);
                    }
                } else {
                    (void)ni_pre_agg;
                }
            }
        }
    }

    // MP-2.2: Single-category rimed-core cirrus sweep (1-cat mode ONLY; 2-cat separates categories physically)
    if constexpr (!Enable2Cat && !IsCat2) {
        if (qir_k > Real(2.0e-4) && ip.fr > Real(0.70) && ip.rho_r >= Real(400.0) &&
            ni_k > Real(3000.0)) {
            Real ni_pre_sw = ni_k;
            Real n_g = Real(3000.0);
            Real d_g = Kokkos::cbrt(Real(6.0) * (qir_k / n_g) /
                                    (static_cast<Real>(phys::pi_num) * ip.rho_r));
            d_g = Kokkos::max(Real(5.0e-4), Kokkos::min(Real(0.015), d_g));
            Real vt_g = Kokkos::sqrt(Real(4.0 / 3.0) * static_cast<Real>(phys::g) * ip.rho_r * d_g /
                                     (Kokkos::max(Real(0.05), rho) * Real(0.6)));
            Real dv_sweep = Kokkos::max(Real(1.0), Kokkos::min(Real(20.0), vt_g) - Real(1.0));
            Real area_g = static_cast<Real>(phys::pi_num * 0.25) * d_g * d_g;
            Real sweep_rate = Real(0.50) * rho * n_g * area_g * dv_sweep;
            ni_k = n_g + (ni_k - n_g) / (Real(1.0) + sweep_rate * dt_r);
            if constexpr (Enable3Mom) {
                if (ni_k > Real(0.0) && ni_pre_sw > ni_k) {
                    zi_k *= (ni_pre_sw / ni_k);
                }
            } else {
                (void)ni_pre_sw;
            }
        }
    }
}

// Backward-compatible 2M wrapper (exact original signature)
template <bool Enable2Cat, bool IsCat2>
ECHO_INLINE void p3_ice_subzero_step(Real& T, Real& th_tot, Real pi_tot, Real p_tot, Real rho, Real dt_r,
                                     Real& qv_k, Real& qc_k, Real& nc_k, Real& qr_k, Real& nr_k,
                                     Real& qi_k, Real& qir_k, Real& bir_k, Real& ni_k,
                                     Real& qi1_hm, Real& ni1_hm) {
    Real dummy_z1 = Real(0.0), dummy_z2 = Real(0.0);
    p3_ice_subzero_step_impl<Enable2Cat, IsCat2, false>(
        T, th_tot, pi_tot, p_tot, rho, dt_r,
        qv_k, qc_k, nc_k, qr_k, nr_k,
        qi_k, qir_k, bir_k, ni_k, qi1_hm, ni1_hm, dummy_z1, dummy_z2);
}

// Shared above-0 C (T >= T0) exact First-Law conservative wet-bulb melting & warm-rain
// collection melting heat (conserves d(qv + qr + qi) == 0 and cp*dT + Lv*dqv - Lf*dqi == 0).
template <bool IsCat2 = false, bool Enable3Mom = false>
ECHO_INLINE void p3_ice_melt_wetbulb_impl(Real& T, Real& th_tot, Real pi_tot, Real p_tot, Real rho, Real dt_r,
                                          Real& qv_k, Real& qr_k, Real& nr_k,
                                          Real& qi_k, Real& qir_k, Real& bir_k, Real& ni_k, Real& zi_k) {
    constexpr Real q_tiny = Real(1.0e-12);
    constexpr Real cp_r   = static_cast<Real>(phys::cp);
    constexpr Real lv_r   = static_cast<Real>(phys::Lv);
    constexpr Real lf_r   = static_cast<Real>(phys::Lf);
    constexpr Real ls_r   = static_cast<Real>(phys::Ls);
    constexpr Real rv_r   = static_cast<Real>(phys::Rv);
    constexpr Real t0_r   = static_cast<Real>(phys::T0);
    constexpr Real p0_r   = static_cast<Real>(phys::p0);

    if constexpr (!Enable3Mom) {
        (void)zi_k;
    }
    if (qi_k <= q_tiny) return;
    IceProps ip{};
    if constexpr (Enable3Mom) {
        ip = compute_p3_ice_props_3m(qi_k, qir_k, bir_k, ni_k, zi_k, rho).base;
    } else {
        ip = compute_p3_ice_props(qi_k, qir_k, bir_k, ni_k, rho);
    }
    ni_k = Kokkos::max(ni_k, p3_ice_ni_min<IsCat2>(qi_k, qir_k, bir_k));

    Real ka = Real(2.43e-2) * (T / t0_r);
    Real dv = Real(2.11e-5) * fast_pow_pos(T / t0_r, Real(1.94)) * (p0_r / p_tot);
    Real qs0 = qsat_from_es(Real(611.2), p_tot);
    Real re_i = rho * ip.vt_mass * ip.d_mean / Real(1.7e-5);
    Real f_vent = Real(0.78) + Real(0.31) * Kokkos::sqrt(Kokkos::max(Real(0.0), re_i));
    Real g_vent = Real(2.0) * static_cast<Real>(phys::pi_num) * ni_k * ip.d_mean * f_vent;

    Real q_cond_j = g_vent * ka * (T - t0_r) * dt_r;
    Real q_rain_j = Real(0.0);
    if (qr_k > q_tiny && T > t0_r) {
        Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
        compute_rain_fallspeed(qr_k, nr_k, rho, d_r, vtr_m, vtr_n);
        Real dv_ri = Kokkos::abs(vtr_m - ip.vt_mass) + Real(0.5);
        Real cross = static_cast<Real>(phys::pi_num * 0.25) *
                     (ip.d_mean + d_r) * (ip.d_mean + d_r);
        Real dq_ri_warm = Kokkos::min(qr_k, Real(0.8) * rho * ni_k * cross * dv_ri * qr_k * dt_r);
        q_rain_j = Real(4186.0) * (T - t0_r) * dq_ri_warm;
    }
    Real q_sens_j = q_cond_j + q_rain_j;
    Real dq_vap_raw = g_vent * rho * dv * (qv_k - qs0) * dt_r;

    Real dq_ice_lost = Real(0.0);
    Real dq_rain_add = Real(0.0);
    Real dq_qv_add   = Real(0.0);
    if (dq_vap_raw >= Real(0.0)) {
        Real q_net_j = q_sens_j + lv_r * dq_vap_raw;
        Real dq_m_raw = q_net_j / lf_r;
        Real f_s = Real(1.0);
        if (dq_m_raw > qi_k && dq_m_raw > q_tiny) {
            f_s = Kokkos::min(f_s, qi_k / dq_m_raw);
        }
        Real qv_ex = Kokkos::max(Real(0.0), qv_k - qs0);
        if (dq_vap_raw > qv_ex && dq_vap_raw > q_tiny) {
            f_s = Kokkos::min(f_s, qv_ex / dq_vap_raw);
        }
        Real max_sens_j = Kokkos::max(Real(0.0), cp_r * (T - t0_r));
        if (q_sens_j > max_sens_j && q_sens_j > Real(1.0e-12)) {
            f_s = Kokkos::min(f_s, max_sens_j / q_sens_j);
        }
        f_s = Kokkos::max(Real(0.0), f_s);
        dq_ice_lost = f_s * dq_m_raw;
        Real dq_c   = f_s * dq_vap_raw;
        dq_rain_add = dq_ice_lost + dq_c;
        dq_qv_add   = -dq_c;
    } else {
        Real dq_ev_raw = -dq_vap_raw;
        Real q_melt_rem = q_sens_j - ls_r * dq_ev_raw;
        if (q_melt_rem > Real(0.0)) {
            Real dq_r_raw = q_melt_rem / lf_r;
            Real dq_i_raw = dq_r_raw + dq_ev_raw;
            Real f_s = Real(1.0);
            if (dq_i_raw > qi_k && dq_i_raw > q_tiny) {
                f_s = Kokkos::min(f_s, qi_k / dq_i_raw);
            }
            Real qv_def = Kokkos::max(Real(0.0), qs0 - qv_k);
            if (dq_ev_raw > qv_def && dq_ev_raw > q_tiny) {
                f_s = Kokkos::min(f_s, qv_def / dq_ev_raw);
            }
            Real max_sens_j = Kokkos::max(Real(0.0), cp_r * (T - t0_r));
            if (q_sens_j > max_sens_j && q_sens_j > Real(1.0e-12)) {
                f_s = Kokkos::min(f_s, max_sens_j / q_sens_j);
            }
            f_s = Kokkos::max(Real(0.0), f_s);
            dq_rain_add = f_s * dq_r_raw;
            dq_qv_add   = f_s * dq_ev_raw;
            dq_ice_lost = dq_rain_add + dq_qv_add;
        } else {
            Real es_l = p3_esat_liquid(T);
            Real qs_l = qsat_from_es(es_l, p_tot);
            Real ab_s = Kokkos::max(Real(1.0),
                                    (ls_r * ls_r) / (ka * rv_r * T * T) +
                                    (rv_r * T) / (dv * Kokkos::max(Real(1.0), es_l)));
            Real sub_s = Kokkos::max(Real(0.0), (qs_l - qv_k) / Kokkos::max(Real(1.0e-8), qs_l));
            Real dq_sub_raw = g_vent * sub_s * dt_r / ab_s;
            Real max_sub = Kokkos::min(
                qi_k,
                Kokkos::max(Real(0.0), (qs_l - qv_k) /
                                       (Real(1.0) + (ls_r * lv_r * qs_l) / (cp_r * rv_r * T * T))));
            dq_qv_add   = Kokkos::min(dq_sub_raw, max_sub);
            dq_ice_lost = dq_qv_add;
            dq_rain_add = Real(0.0);
        }
    }

    Real frac_m = dq_ice_lost / Kokkos::max(q_tiny, qi_k);
    frac_m = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), frac_m));
    Real dn_melt = ni_k * frac_m;

    qi_k  = Kokkos::max(Real(0.0), qi_k - dq_ice_lost);
    qir_k = Kokkos::min(qi_k, qir_k * (Real(1.0) - frac_m));
    bir_k *= (Real(1.0) - frac_m);
    ni_k  = Kokkos::max(Real(0.0), ni_k - dn_melt);
    if constexpr (Enable3Mom) {
        zi_k *= (Real(1.0) - frac_m);
    }

    qv_k = Kokkos::max(Real(0.0), qv_k + dq_qv_add);
    if (dq_rain_add > Real(0.0)) {
        qr_k += dq_rain_add;
        Real dn_to_rain = (dq_ice_lost > q_tiny)
                              ? (dn_melt * Kokkos::min(Real(1.0), dq_rain_add / dq_ice_lost))
                              : Real(0.0);
        // Shed-drop floor D_shed = 1.45 mm (1.59626e-6 kg)
        nr_k += Kokkos::max(dn_to_rain, dq_rain_add / Real(1.59626e-6));
    }
    th_tot -= (lv_r * dq_qv_add + lf_r * dq_ice_lost) / (cp_r * pi_tot);
    T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
}

// Backward-compatible 2M wrapper (exact original signature)
template <bool IsCat2 = false>
ECHO_INLINE void p3_ice_melt_wetbulb(Real& T, Real& th_tot, Real pi_tot, Real p_tot, Real rho, Real dt_r,
                                     Real& qv_k, Real& qr_k, Real& nr_k,
                                     Real& qi_k, Real& qir_k, Real& bir_k, Real& ni_k) {
    Real dummy_z = Real(0.0);
    p3_ice_melt_wetbulb_impl<IsCat2, false>(T, th_tot, pi_tot, p_tot, rho, dt_r,
                                            qv_k, qr_k, nr_k, qi_k, qir_k, bir_k, ni_k, dummy_z);
}

// Exact zero-heat, mass/rime/volume-conserving Cat-1 -> Cat-2 rimed-core promotion
// (C1-TRAP-1 size gate + GUARD C1-3 dt-invariant exponential rate, tau = 60 s).
// Thresholds (d_mean >= 1.2 mm, fr1 >= 0.70, rho_r1 >= 400 kg/m^3) ensure Cat-2 represents
// true dense rimed graupel/hail rather than inheriting 10^4 kg^-1 small-crystal ni1;
// called BEFORE Cooper/Bigg-qc nucleation in step_p3_column_impl so rimed cores separate cleanly.
template <bool Enable3Mom = false>
ECHO_INLINE void p3_ice_promote_cat1_to_cat2_impl(Real rho, Real dt_r,
                                                  Real& qi1, Real& qir1, Real& bir1, Real& ni1,
                                                  Real& qi2, Real& qir2, Real& bir2, Real& ni2,
                                                  Real& zi1, Real& zi2) {
    if constexpr (!Enable3Mom) {
        (void)zi1;
        (void)zi2;
    }
    if (qi1 <= Real(1.0e-6)) return;
    IceProps ip1 = compute_p3_ice_props(qi1, qir1, bir1, ni1, rho);
    if (ip1.fr >= Real(0.70) && ip1.rho_r >= Real(400.0) && ip1.d_mean >= Real(1.2e-3)) {
        bool size_ok = true;
        if (qi2 > Real(1.0e-4)) {
            IceProps ip2 = compute_p3_ice_props(qi2, qir2, bir2, ni2, rho);
            size_ok = (ip1.d_mean >= Real(0.35) * ip2.d_mean);
        }
        if (size_ok) {
            Real f_raw = Kokkos::min(Real(1.0), (ip1.fr - Real(0.70)) * Real(5.0)) *
                         Kokkos::min(Real(1.0), (ip1.rho_r - Real(400.0)) / Real(150.0));
            Real f_tr = Real(1.0) - p3_fast_exp(-f_raw * dt_r / Real(60.0));
            Real dq_t  = qi1 * f_tr;
            Real dqr_t = qir1 * f_tr;
            Real dbr_t = bir1 * f_tr;
            Real dn_t  = ni1 * f_tr;
            qi1  -= dq_t;  qir1 -= dqr_t;  bir1 -= dbr_t;  ni1 -= dn_t;
            qi2  += dq_t;  qir2 += dqr_t;  bir2 += dbr_t;  ni2 += dn_t;
            if constexpr (Enable3Mom) {
                Real dz_t = zi1 * f_tr;
                zi1 -= dz_t;
                zi2 += dz_t;
            }
        }
    }
}

// Exact zero-heat, mass/rime/volume-conserving Stage-B inter-category transfers
// (Milbrandt & Morrison 2016, JAS Part III, §2c-d) with C1-TRAP-1 anti-dilution & GUARD C1-3 dt invariance.
template <bool Enable3Mom = false, bool RunPromotion = true>
ECHO_INLINE void p3_ice_intercategory_transfers_impl(Real T, Real rho, Real dt_r,
                                                     Real& qi1, Real& qir1, Real& bir1, Real& ni1,
                                                     Real& qi2, Real& qir2, Real& bir2, Real& ni2,
                                                     Real& zi1, Real& zi2) {
    constexpr Real q_tiny = Real(1.0e-12);
    constexpr Real t0_r   = static_cast<Real>(phys::T0);
    if constexpr (!Enable3Mom) {
        (void)zi1;
        (void)zi2;
    }

    // 1. Cat-2 collection of Cat-1 (T < T0, vt2 > vt1): hail sweeps crystals without diluting ni2
    if (T < t0_r && qi1 > q_tiny && qi2 > q_tiny) {
        IceProps ip1{}, ip2{};
        Real mu2 = Real(0.0);
        if constexpr (Enable3Mom) {
            ip1 = compute_p3_ice_props_3m(qi1, qir1, bir1, ni1, zi1, rho).base;
            IceProps3M ip32 = compute_p3_ice_props_3m(qi2, qir2, bir2, ni2, zi2, rho);
            ip2 = ip32.base;
            mu2 = ip32.mu_i;
        } else {
            ip1 = compute_p3_ice_props(qi1, qir1, bir1, ni1, rho);
            ip2 = compute_p3_ice_props(qi2, qir2, bir2, ni2, rho);
        }
        if (ip2.vt_mass > ip1.vt_mass) {
            Real e_12 = Kokkos::min(Real(0.5), Real(0.1) * p3_fast_exp(Real(0.03) * (T - t0_r)));
            Real dv_12 = ip2.vt_mass - ip1.vt_mass;
            Real cross_12 = static_cast<Real>(phys::pi_num * 0.25) *
                            (ip2.d_mean + ip1.d_mean) * (ip2.d_mean + ip1.d_mean);
            Real coll_rate = e_12 * rho * ni2 * cross_12 * dv_12;
            Real frac_12 = Real(1.0) - p3_fast_exp(-coll_rate * dt_r);
            Real dq_12  = qi1 * frac_12;
            Real dqr_12 = qir1 * frac_12;
            Real dbr_12 = bir1 * frac_12;
            Real dn_12  = ni1 * frac_12;
            Real qi2_pre = qi2;
            Real rho2_pre = ip2.rho_eff;
            qi1  -= dq_12;
            qir1 -= dqr_12;
            bir1 -= dbr_12;
            ni1  -= dn_12;
            qi2  += dq_12;
            qir2 += dqr_12;
            bir2 += dbr_12;
            if constexpr (Enable3Mom) {
                zi1 *= (Real(1.0) - frac_12);
                if (qi2_pre > q_tiny && dq_12 > Real(0.0)) {
                    Real fr2_p = Real(0.0), rr2_p = Real(300.0);
                    Real rho2_post = p3_ice_rho_eff(qi2, qir2, bir2, fr2_p, rr2_p);
                    Real vol_ratio = Kokkos::max(Real(0.5),
                                                 (qi2 / rho2_post) / Kokkos::max(Real(1.0e-18), qi2_pre / rho2_pre));
                    Real b_v = (Real(1.0) - fr2_p) * Real(0.41) + fr2_p * Real(0.50);
                    Real alpha_c = Real(2.0) * ((mu2 + Real(5.0) + b_v) * (mu2 + Real(4.0) + b_v) * (mu2 + Real(3.0) + b_v)) /
                                   ((mu2 + Real(6.0)) * (mu2 + Real(5.0)) * (mu2 + Real(4.0)));
                    alpha_c = Kokkos::max(Real(1.92), alpha_c);
                    zi2 *= fast_pow_pos(vol_ratio, alpha_c);
                }
            } else {
                (void)qi2_pre;
                (void)rho2_pre;
                (void)mu2;
            }
        }
    }

    // 2. Cat-1 -> Cat-2 rimed-core promotion (standalone callers; step_p3_column_impl runs pre-nucleation)
    if constexpr (RunPromotion) {
        p3_ice_promote_cat1_to_cat2_impl<Enable3Mom>(
            rho, dt_r, qi1, qir1, bir1, ni1, qi2, qir2, bir2, ni2, zi1, zi2);
    }

    // 3. Decayed Cat-2 -> Cat-1 return (fr2 < 0.25 hysteresis gap + GUARD C1-3 dt-invariant rate)
    if (qi2 > q_tiny) {
        Real fr2 = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), qir2 / qi2));
        if (fr2 < Real(0.25)) {
            Real f_raw = Kokkos::min(Real(1.0), (Real(0.25) - fr2) / Real(0.15));
            Real f_ret = Real(1.0) - p3_fast_exp(-f_raw * dt_r / Real(120.0));
            Real dq_r  = qi2 * f_ret;
            Real dqr_r = qir2 * f_ret;
            Real dbr_r = bir2 * f_ret;
            Real dn_r  = ni2 * f_ret;
            qi2  -= dq_r;  qir2 -= dqr_r;  bir2 -= dbr_r;  ni2 -= dn_r;
            qi1  += dq_r;  qir1 += dqr_r;  bir1 += dbr_r;  ni1 += dn_r;
            if constexpr (Enable3Mom) {
                Real dz_r = zi2 * f_ret;
                zi2 -= dz_r;
                zi1 += dz_r;
            }
        }
    }
}

// Backward-compatible 2M wrapper (exact original signature)
ECHO_INLINE void p3_ice_intercategory_transfers(Real T, Real rho, Real dt_r,
                                                Real& qi1, Real& qir1, Real& bir1, Real& ni1,
                                                Real& qi2, Real& qir2, Real& bir2, Real& ni2) {
    Real dummy_z1 = Real(0.0), dummy_z2 = Real(0.0);
    p3_ice_intercategory_transfers_impl<false>(T, rho, dt_r,
                                               qi1, qir1, bir1, ni1,
                                               qi2, qir2, bir2, ni2,
                                               dummy_z1, dummy_z2);
}

// Shared single-cell implicit sedimentation update for Cat 1 (IsCat2=false) or Cat 2 (IsCat2=true).
// When Enable3Mom == true, evolves prognostic 6th-moment Zi with exact analytical fallspeed v_tz
// and dynamic Gamma shape parameter mu_i (replacing fixed vt_n = 0.85*vt_m).
template <bool IsCat2, bool Enable3Mom = false>
ECHO_INLINE void p3_sediment_ice_cell(Real qi_k, Real qir_k, Real bir_k, Real ni_k, Real zi_k,
                                      Real rho_f, SolverReal mass_k, SolverReal dt_sed_i,
                                      SolverReal& flux_qi, SolverReal& flux_qir,
                                      SolverReal& flux_bir, SolverReal& flux_ni, SolverReal& flux_zi,
                                      Real& qi_out, Real& qir_out, Real& bir_out, Real& ni_out, Real& zi_out) {
    const SolverReal rho_k   = static_cast<SolverReal>(rho_f);
    const SolverReal qi_est  = static_cast<SolverReal>(qi_k)  + dt_sed_i * flux_qi  / mass_k;
    const SolverReal qir_est = static_cast<SolverReal>(qir_k) + dt_sed_i * flux_qir / mass_k;
    const SolverReal bir_est = static_cast<SolverReal>(bir_k) + dt_sed_i * flux_bir / mass_k;
    const SolverReal ni_est  = static_cast<SolverReal>(ni_k)  + dt_sed_i * flux_ni  / mass_k;

    SolverReal vti_m = SolverReal(0.0);
    SolverReal vti_n = SolverReal(0.0);
    SolverReal vti_z = SolverReal(0.0);
    if constexpr (Enable3Mom) {
        const SolverReal zi_est = static_cast<SolverReal>(zi_k) + dt_sed_i * flux_zi / mass_k;
        IceProps3M ip3 = compute_p3_ice_props_3m(static_cast<Real>(qi_est), static_cast<Real>(qir_est),
                                                 static_cast<Real>(bir_est), static_cast<Real>(ni_est),
                                                 static_cast<Real>(zi_est), rho_f);
        vti_m = static_cast<SolverReal>(ip3.base.vt_mass);
        vti_n = static_cast<SolverReal>(ip3.base.vt_num);
        vti_z = static_cast<SolverReal>(ip3.vt_z);
    } else {
        (void)zi_k;
        (void)flux_zi;
        (void)zi_out;
        IceProps ip = compute_p3_ice_props(static_cast<Real>(qi_est), static_cast<Real>(qir_est),
                                           static_cast<Real>(bir_est), static_cast<Real>(ni_est),
                                           rho_f);
        vti_m = static_cast<SolverReal>(ip.vt_mass);
        vti_n = static_cast<SolverReal>(ip.vt_num);
    }

    const SolverReal denom_im = mass_k + dt_sed_i * rho_k * vti_m;
    const SolverReal denom_in = mass_k + dt_sed_i * rho_k * vti_n;

    const SolverReal qi_new  = (mass_k * static_cast<SolverReal>(qi_k)  + dt_sed_i * flux_qi)  / denom_im;
    SolverReal qir_new       = (mass_k * static_cast<SolverReal>(qir_k) + dt_sed_i * flux_qir) / denom_im;
    const SolverReal bir_new = (mass_k * static_cast<SolverReal>(bir_k) + dt_sed_i * flux_bir) / denom_im;
    const SolverReal ni_new  = (mass_k * static_cast<SolverReal>(ni_k)  + dt_sed_i * flux_ni)  / denom_in;

    flux_qi  = rho_k * vti_m * qi_new;
    flux_qir = rho_k * vti_m * qir_new;
    flux_bir = rho_k * vti_m * bir_new;
    flux_ni  = rho_k * vti_n * ni_new;

    SolverReal zi_new = SolverReal(0.0);
    if constexpr (Enable3Mom) {
        const SolverReal denom_iz = mass_k + dt_sed_i * rho_k * vti_z;
        zi_new  = (mass_k * static_cast<SolverReal>(zi_k) + dt_sed_i * flux_zi) / denom_iz;
        flux_zi = rho_k * vti_z * zi_new;
    } else {
        (void)vti_z;
    }

    if (qi_new > SolverReal(1.0e-12)) {
        qir_new = (qir_new > qi_new) ? qi_new : qir_new;
        Real qi_r  = static_cast<Real>(qi_new);
        Real qir_r = static_cast<Real>(qir_new);
        Real bir_r = Kokkos::max(qir_r / Real(900.0),
                                 Kokkos::min(qir_r / Real(50.0), static_cast<Real>(bir_new)));
        Real ni_r  = Kokkos::max(static_cast<Real>(ni_new),
                                 p3_ice_ni_min<IsCat2>(qi_r, qir_r, bir_r));
        if constexpr (Enable3Mom) {
            Real zi_r = static_cast<Real>(zi_new);
            p3_ice_sanitize_3m<IsCat2>(qi_r, qir_r, bir_r, ni_r, zi_r);
            zi_out = zi_r;
        }
        qi_out  = qi_r;
        qir_out = qir_r;
        bir_out = bir_r;
        ni_out  = ni_r;
    } else {
        qi_out  = Real(0.0);
        qir_out = Real(0.0);
        bir_out = Real(0.0);
        ni_out  = Real(0.0);
        if constexpr (Enable3Mom) {
            zi_out = Real(0.0);
        }
    }
}

// Shared column-local implicit ice sedimentation sweep (P3-1: unified inline buffer-free
// direct-column sweep keeps 0 B of local sed buffers AND 100% SROA on ColumnAccessor,
// while preserving SmemP3SedBuf support for step_p3_column_smem).
template <bool IsCat2, bool Enable3Mom = false, bool EnableSmoke = false,
          typename ColumnAccessor, typename SedBufAccessor>
ECHO_INLINE void p3_sediment_ice_column(ColumnAccessor& col, SedBufAccessor& buf,
                                        int k_top_ice, int& k_metric_loaded,
                                        Real dt_r, SolverReal dt_s,
                                        bool* out_any_qi_gt = nullptr,
                                        uint32_t sed_step = 0u) {
    constexpr Real q_tiny = Real(1.0e-12);
    constexpr bool is_bf16_col = (sizeof(col.qi(0)) < sizeof(Real));
    uint32_t col_hash = 0u;
    if constexpr (is_bf16_col) {
        constexpr bool has_sed_hash = requires(const ColumnAccessor& c) { c.sed_col_hash(); };
        if constexpr (has_sed_hash) {
            col_hash = static_cast<uint32_t>(col.sed_col_hash());
        } else {
            col_hash = 0x9E3779B9u;
        }
    } else {
        (void)sed_step;
        (void)col_hash;
    }
    if constexpr (!SedBufAccessor::use_external_buf && !SedBufAccessor::has_smoke_flux) {
        (void)buf;
    }
    if constexpr (!SedBufAccessor::use_external_buf) {
        (void)k_metric_loaded;
    }
    SolverReal precip_ice_acc = SolverReal(0.0);
    Real cfl_i = Real(0.0);
    Real dz_prev = Real(1.0);
    for (int k = 0; k <= k_top_ice; ++k) {
        const Real dz_k  = Kokkos::max(Real(1.0), col.dz_s(k));
        Real rho_k = Real(0.0);
        if constexpr (SedBufAccessor::use_external_buf) {
            rho_k = (k < P3_SED_BUF && k <= k_metric_loaded)
                        ? buf.rho(k)
                        : Kokkos::max(Real(1.0e-5), col.rho_bar(k));
            if (k < P3_SED_BUF && k > k_metric_loaded) {
                buf.rho(k)  = rho_k;
                buf.mass(k) = rho_k * dz_k;
            }
        } else {
            rho_k = Kokkos::max(Real(1.0e-5), col.rho_bar(k));
        }
        Real qi_k = Real(0.0), qir_k = Real(0.0), bir_k = Real(0.0), ni_k = Real(0.0), zi_k = Real(0.0);
        if constexpr (IsCat2) {
            qi_k = col.get_qi2(k);
            if (qi_k > q_tiny) {
                qir_k = col.get_qir2(k); bir_k = col.get_bir2(k); ni_k = col.get_ni2(k);
                if constexpr (Enable3Mom) zi_k = col.get_zi2(k);
            }
        } else {
            qi_k = static_cast<Real>(col.qi(k));
            if (qi_k > q_tiny) {
                qir_k = static_cast<Real>(col.qir(k));
                bir_k = static_cast<Real>(col.bir(k));
                ni_k  = static_cast<Real>(col.ni(k));
                if constexpr (Enable3Mom) zi_k = col.get_zi1(k);
            }
        }
        if (qi_k > q_tiny) {
            const Real dz_cfl = (k > 0) ? Kokkos::min(dz_k, dz_prev) : dz_k;
            if constexpr (Enable3Mom) {
                IceProps3M ip3 = compute_p3_ice_props_3m(qi_k, qir_k, bir_k, ni_k, zi_k, rho_k);
                cfl_i = Kokkos::max(cfl_i, ip3.vt_z * dt_r / dz_cfl);
            } else {
                (void)zi_k;
                IceProps ip = compute_p3_ice_props(qi_k, qir_k, bir_k, ni_k, rho_k);
                cfl_i = Kokkos::max(cfl_i, ip.vt_mass * dt_r / dz_cfl);
            }
        }
        dz_prev = dz_k;
    }
    if constexpr (SedBufAccessor::use_external_buf) {
        if (k_top_ice < P3_SED_BUF && k_top_ice > k_metric_loaded) k_metric_loaded = k_top_ice;
    }

    const int n_sed_i = Kokkos::max(1, Kokkos::min(16, static_cast<int>(Kokkos::ceil(cfl_i))));
    const SolverReal dt_sed_i = dt_s / static_cast<SolverReal>(n_sed_i);
    const Real inv_nsed_i = Real(1.0) / static_cast<Real>(n_sed_i);

    if constexpr (SedBufAccessor::use_external_buf) {
        if (n_sed_i > 1 && k_top_ice < P3_SED_BUF) {
            for (int k = 0; k <= k_top_ice; ++k) {
                if constexpr (IsCat2) {
                    buf.s0(k) = col.get_qi2(k); buf.s1(k) = col.get_qir2(k);
                    buf.s2(k) = col.get_bir2(k); buf.s3(k) = col.get_ni2(k);
                } else {
                    buf.s0(k) = static_cast<Real>(col.qi(k)); buf.s1(k) = static_cast<Real>(col.qir(k));
                    buf.s2(k) = static_cast<Real>(col.bir(k)); buf.s3(k) = static_cast<Real>(col.ni(k));
                }
            }
            for (int sed = 0; sed < n_sed_i; ++sed) {
                SolverReal flux_qi = SolverReal(0.0), flux_qir = SolverReal(0.0),
                           flux_bir = SolverReal(0.0), flux_ni = SolverReal(0.0), flux_zi = SolverReal(0.0);
                for (int k = k_top_ice; k >= 0; --k) {
                    const Real qi_k = buf.s0(k);
                    if (qi_k <= q_tiny && flux_qi <= SolverReal(0.0)) continue;
                    Real qi_o = Real(0.0), qir_o = Real(0.0), bir_o = Real(0.0), ni_o = Real(0.0), zi_o = Real(0.0);
                    p3_sediment_ice_cell<IsCat2, false>(
                        qi_k, buf.s1(k), buf.s2(k), buf.s3(k), Real(0.0),
                        buf.rho(k), static_cast<SolverReal>(buf.mass(k)), dt_sed_i,
                        flux_qi, flux_qir, flux_bir, flux_ni, flux_zi, qi_o, qir_o, bir_o, ni_o, zi_o);
                    buf.s0(k) = qi_o; buf.s1(k) = qir_o; buf.s2(k) = bir_o; buf.s3(k) = ni_o;
                }
                precip_ice_acc += dt_sed_i * flux_qi;
            }
            for (int k = 0; k <= k_top_ice; ++k) {
                const Real qi_o = buf.s0(k);
                Real qi_w = qi_o, qir_w = buf.s1(k), bir_w = buf.s2(k), ni_w = buf.s3(k);
                if constexpr (is_bf16_col) {
                    const uint32_t r16 = p3_qsr_r16(col_hash, k, sed_step);
                    qi_w = p3_bf16_qsr_float(qi_o, r16);
                    if (qi_w <= q_tiny) qi_w = Real(0.0);
                    if (col.qv(k) + (qi_o - qi_w) < Real(0.0)) {
                        qi_w = p3_bf16_trunc_float(qi_o);
                        if (qi_w <= q_tiny) qi_w = Real(0.0);
                    }
                    if (qi_w > q_tiny) {
                        qir_w = Kokkos::min(qi_w, p3_bf16_qsr_float(qir_w, r16));
                        bir_w = Kokkos::max(qir_w / Real(900.0),
                                            Kokkos::min(qir_w / Real(50.0), p3_bf16_qsr_float(bir_w, r16)));
                        ni_w  = Kokkos::max(p3_bf16_qsr_float(ni_w, r16),
                                            p3_ice_ni_min<IsCat2>(qi_w, qir_w, bir_w));
                    } else {
                        qi_w = qir_w = bir_w = ni_w = Real(0.0);
                    }
                }
                Real qi_st = qi_w;
                if constexpr (IsCat2) {
                    col.set_ice2(k, qi_w, qir_w, bir_w, ni_w);
                    qi_st = col.get_qi2(k);
                } else {
                    col.qi(k) = qi_w; col.qir(k) = qir_w;
                    col.bir(k) = bir_w; col.ni(k) = ni_w;
                    qi_st = static_cast<Real>(col.qi(k));
                }
                if (out_any_qi_gt != nullptr && qi_st > Real(1.0e-10)) {
                    *out_any_qi_gt = true;
                }
                const Real dq_i = qi_o - qi_st;
                if (dq_i != Real(0.0)) {
                    if (col.qv(k) + dq_i >= Real(0.0)) {
                        col.qv(k) += dq_i;
                        const Real pi_k = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
                        col.thp(k) -= (static_cast<Real>(phys::Ls) / (static_cast<Real>(phys::cp) * pi_k)) * dq_i;
                    } else {
                        const SolverReal dm_i = static_cast<SolverReal>(buf.mass(k)) * static_cast<SolverReal>(dq_i);
                        if (precip_ice_acc + dm_i >= SolverReal(0.0)) precip_ice_acc += dm_i;
                    }
                }
            }
            if constexpr (!EnableSmoke) {
                (void)inv_nsed_i;
            }
            col.add_precip_ice(static_cast<Real>(precip_ice_acc));
            return;
        }
    }

    // Unified buffer-free direct-column sweep (0 B stack arrays, 100% ColumnAccessor SROA,
    // hybrid deterministic QSR BF16 slow-CFL guard + exact water/enthalpy closure; 0-ULP compiled out in FP32).
    for (int sed = 0; sed < n_sed_i; ++sed) {
        const bool last_sed = (sed == n_sed_i - 1);
        const uint32_t sub_step = sed_step * static_cast<uint32_t>(n_sed_i) + static_cast<uint32_t>(sed);
        if constexpr (!is_bf16_col) {
            (void)sub_step;
        }
        SolverReal flux_qi = SolverReal(0.0), flux_qir = SolverReal(0.0),
                   flux_bir = SolverReal(0.0), flux_ni = SolverReal(0.0), flux_zi = SolverReal(0.0);
        for (int k = k_top_ice; k >= 0; --k) {
            Real qi_k = Real(0.0), qir_k = Real(0.0), bir_k = Real(0.0), ni_k = Real(0.0), zi_k = Real(0.0);
            if constexpr (IsCat2) {
                qi_k = col.get_qi2(k);
                if (qi_k <= q_tiny && flux_qi <= SolverReal(0.0)) continue;
                qir_k = col.get_qir2(k); bir_k = col.get_bir2(k); ni_k = col.get_ni2(k);
                if constexpr (Enable3Mom) zi_k = col.get_zi2(k);
            } else {
                qi_k = static_cast<Real>(col.qi(k));
                if (qi_k <= q_tiny && flux_qi <= SolverReal(0.0)) continue;
                qir_k = static_cast<Real>(col.qir(k));
                bir_k = static_cast<Real>(col.bir(k));
                ni_k  = static_cast<Real>(col.ni(k));
                if constexpr (Enable3Mom) zi_k = col.get_zi1(k);
            }
            Real rho_f = Real(0.0);
            SolverReal mass_k = SolverReal(0.0);
            if constexpr (SedBufAccessor::use_external_buf) {
                rho_f = (k < P3_SED_BUF) ? buf.rho(k) : Kokkos::max(Real(1.0e-5), col.rho_bar(k));
                mass_k = (k < P3_SED_BUF)
                             ? static_cast<SolverReal>(buf.mass(k))
                             : (static_cast<SolverReal>(rho_f) *
                                static_cast<SolverReal>(Kokkos::max(Real(1.0), col.dz_s(k))));
            } else {
                const Real dz_k = Kokkos::max(Real(1.0), col.dz_s(k));
                rho_f = Kokkos::max(Real(1.0e-5), col.rho_bar(k));
                mass_k = (k < P3_SED_BUF)
                             ? static_cast<SolverReal>(rho_f * dz_k)
                             : (static_cast<SolverReal>(rho_f) * static_cast<SolverReal>(dz_k));
            }
            Real qi_o = Real(0.0), qir_o = Real(0.0), bir_o = Real(0.0), ni_o = Real(0.0), zi_o = Real(0.0);
            const SolverReal flux_qi_in  = flux_qi;
            const SolverReal flux_qir_in = flux_qir;
            const SolverReal flux_bir_in = flux_bir;
            const SolverReal flux_ni_in  = flux_ni;
            const SolverReal flux_zi_in  = flux_zi;
            p3_sediment_ice_cell<IsCat2, Enable3Mom>(
                qi_k, qir_k, bir_k, ni_k, zi_k, rho_f, mass_k, dt_sed_i,
                flux_qi, flux_qir, flux_bir, flux_ni, flux_zi, qi_o, qir_o, bir_o, ni_o, zi_o);

            if constexpr (is_bf16_col) {
                const uint32_t r16 = p3_qsr_r16(col_hash, k, sub_step);
                const bool slow_cfl = (dt_sed_i * flux_qi < SolverReal(0.02) * mass_k * static_cast<SolverReal>(qi_o));
                Real qi_q = p3_bf16_qsr_float(qi_o, r16);
                if (qi_q <= q_tiny) qi_q = Real(0.0);
                const Real dq_q = qi_o - qi_q;
                Real qir_q = Real(0.0), bir_q = Real(0.0), ni_q = Real(0.0), zi_q = Real(0.0);

                if (slow_cfl && (col.qv(k) + dq_q >= Real(0.0))) {
                    // Slow-CFL regime: preserve exact FP32 fluxes, QSR all moments, close qv & thp symmetrically
                    if (qi_q > q_tiny) {
                        qir_q = Kokkos::min(qi_q, p3_bf16_qsr_float(qir_o, r16));
                        bir_q = Kokkos::max(qir_q / Real(900.0),
                                            Kokkos::min(qir_q / Real(50.0), p3_bf16_qsr_float(bir_o, r16)));
                        ni_q  = Kokkos::max(p3_bf16_qsr_float(ni_o, r16),
                                            p3_ice_ni_min<IsCat2>(qi_q, qir_q, bir_q));
                        if constexpr (Enable3Mom) {
                            zi_q = p3_bf16_qsr_float(zi_o, r16);
                            p3_ice_sanitize_3m<IsCat2>(qi_q, qir_q, bir_q, ni_q, zi_q);
                        }
                    }
                    Real qi_st = qi_q;
                    if constexpr (IsCat2) {
                        col.set_ice2(k, qi_q, qir_q, bir_q, ni_q);
                        if constexpr (Enable3Mom) col.set_zi2(k, zi_q);
                        qi_st = col.get_qi2(k);
                    } else {
                        col.qi(k) = qi_q; col.qir(k) = qir_q; col.bir(k) = bir_q; col.ni(k) = ni_q;
                        if constexpr (Enable3Mom) col.set_zi1(k, zi_q);
                        qi_st = static_cast<Real>(col.qi(k));
                    }
                    if (last_sed && out_any_qi_gt != nullptr && qi_st > Real(1.0e-10)) {
                        *out_any_qi_gt = true;
                    }
                    const Real dq_act = qi_o - qi_st;
                    if (dq_act != Real(0.0) && col.qv(k) + dq_act >= Real(0.0)) {
                        col.qv(k) += dq_act;
                        const Real pi_k = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
                        col.thp(k) -= (static_cast<Real>(phys::Ls) / (static_cast<Real>(phys::cp) * pi_k)) * dq_act;
                    }
                } else {
                    // Moderate/fast-CFL (or dry-cell fallback): exact mass flux + synchronized moment fluxes
                    const SolverReal flux_qi_id = flux_qi;
                    SolverReal f_exact = flux_qi_in + mass_k * (static_cast<SolverReal>(qi_k) - static_cast<SolverReal>(qi_q)) / dt_sed_i;
                    if (f_exact < SolverReal(0.0)) {
                        const Real dq_rem = static_cast<Real>((f_exact * dt_sed_i) / mass_k);
                        if (col.qv(k) + dq_rem < Real(0.0)) {
                            qi_q = p3_bf16_trunc_float(qi_o);
                            if (qi_q <= q_tiny) qi_q = Real(0.0);
                            f_exact = flux_qi_in + mass_k * (static_cast<SolverReal>(qi_k) - static_cast<SolverReal>(qi_q)) / dt_sed_i;
                        } else {
                            f_exact = SolverReal(0.0);
                            col.qv(k) += dq_rem;
                            const Real pi_k = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
                            col.thp(k) -= (static_cast<Real>(phys::Ls) / (static_cast<Real>(phys::cp) * pi_k)) * dq_rem;
                        }
                    }
                    const SolverReal flux_qi_out = Kokkos::max(SolverReal(0.0), f_exact);
                    const SolverReal f_scale = (flux_qi_id > SolverReal(1.0e-30))
                                                   ? (flux_qi_out / flux_qi_id)
                                                   : SolverReal(0.0);
                    flux_qi  = flux_qi_out;
                    flux_qir = Kokkos::min(flux_qir_in + mass_k * static_cast<SolverReal>(qir_k) / dt_sed_i, flux_qir * f_scale);
                    flux_bir = Kokkos::min(flux_bir_in + mass_k * static_cast<SolverReal>(bir_k) / dt_sed_i, flux_bir * f_scale);
                    flux_ni  = Kokkos::min(flux_ni_in  + mass_k * static_cast<SolverReal>(ni_k)  / dt_sed_i, flux_ni  * f_scale);
                    if constexpr (Enable3Mom) {
                        flux_zi = Kokkos::min(flux_zi_in + mass_k * static_cast<SolverReal>(zi_k) / dt_sed_i, flux_zi * f_scale);
                    }
                    if (qi_q > q_tiny) {
                        const uint32_t r16_m = r16 ^ 0xA5A5u;
                        const Real qir_c = static_cast<Real>(Kokkos::max(
                            SolverReal(0.0), static_cast<SolverReal>(qir_k) + dt_sed_i * (flux_qir_in - flux_qir) / mass_k));
                        const Real bir_c = static_cast<Real>(Kokkos::max(
                            SolverReal(0.0), static_cast<SolverReal>(bir_k) + dt_sed_i * (flux_bir_in - flux_bir) / mass_k));
                        const Real ni_c  = static_cast<Real>(Kokkos::max(
                            SolverReal(0.0), static_cast<SolverReal>(ni_k)  + dt_sed_i * (flux_ni_in  - flux_ni)  / mass_k));
                        qir_q = Kokkos::min(qi_q, p3_bf16_qsr_float(qir_c, r16));
                        bir_q = Kokkos::max(qir_q / Real(900.0),
                                            Kokkos::min(qir_q / Real(50.0), p3_bf16_qsr_float(bir_c, r16_m)));
                        ni_q  = Kokkos::max(p3_bf16_qsr_float(ni_c, r16_m),
                                            p3_ice_ni_min<IsCat2>(qi_q, qir_q, bir_q));
                        if constexpr (Enable3Mom) {
                            const Real zi_c = static_cast<Real>(Kokkos::max(
                                SolverReal(0.0), static_cast<SolverReal>(zi_k) + dt_sed_i * (flux_zi_in - flux_zi) / mass_k));
                            zi_q = p3_bf16_qsr_float(zi_c, r16_m);
                            p3_ice_sanitize_3m<IsCat2>(qi_q, qir_q, bir_q, ni_q, zi_q);
                        }
                    }
                    Real qi_st = qi_q;
                    if constexpr (IsCat2) {
                        col.set_ice2(k, qi_q, qir_q, bir_q, ni_q);
                        if constexpr (Enable3Mom) col.set_zi2(k, zi_q);
                        qi_st = col.get_qi2(k);
                    } else {
                        col.qi(k) = qi_q; col.qir(k) = qir_q; col.bir(k) = bir_q; col.ni(k) = ni_q;
                        if constexpr (Enable3Mom) col.set_zi1(k, zi_q);
                        qi_st = static_cast<Real>(col.qi(k));
                    }
                    if (last_sed && out_any_qi_gt != nullptr && qi_st > Real(1.0e-10)) {
                        *out_any_qi_gt = true;
                    }
                }
                if constexpr (EnableSmoke && SedBufAccessor::has_smoke_flux) {
                    if (k < P3_SED_BUF) buf.fi_flux(k) += static_cast<Real>(flux_qi) * inv_nsed_i;
                }
            } else {
                (void)flux_qir_in;
                (void)flux_bir_in;
                (void)flux_ni_in;
                (void)flux_zi_in;
                if constexpr (EnableSmoke && SedBufAccessor::has_smoke_flux) {
                    if (k < P3_SED_BUF) buf.fi_flux(k) += static_cast<Real>(flux_qi) * inv_nsed_i;
                }
                Real qi_st = qi_o;
                if constexpr (IsCat2) {
                    col.set_ice2(k, qi_o, qir_o, bir_o, ni_o);
                    if constexpr (Enable3Mom) col.set_zi2(k, zi_o);
                    qi_st = col.get_qi2(k);
                } else {
                    col.qi(k) = qi_o; col.qir(k) = qir_o; col.bir(k) = bir_o; col.ni(k) = ni_o;
                    if constexpr (Enable3Mom) col.set_zi1(k, zi_o);
                    qi_st = static_cast<Real>(col.qi(k));
                }
                if (last_sed && out_any_qi_gt != nullptr && qi_st > Real(1.0e-10)) {
                    *out_any_qi_gt = true;
                }
                if (qi_st != qi_o) {
                    const SolverReal f_exact = flux_qi_in + mass_k * (static_cast<SolverReal>(qi_k) - static_cast<SolverReal>(qi_st)) / dt_sed_i;
                    if (f_exact >= SolverReal(0.0)) {
                        flux_qi = f_exact;
                    } else {
                        flux_qi = SolverReal(0.0);
                        const Real dq_rem = static_cast<Real>((f_exact * dt_sed_i) / mass_k);
                        if (col.qv(k) + dq_rem >= Real(0.0)) {
                            col.qv(k) += dq_rem;
                            const Real pi_k = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
                            col.thp(k) -= (static_cast<Real>(phys::Ls) / (static_cast<Real>(phys::cp) * pi_k)) * dq_rem;
                        }
                    }
                }
            }
        }
        precip_ice_acc += dt_sed_i * flux_qi;
    }
    if constexpr (!EnableSmoke) {
        (void)inv_nsed_i;
    }
    col.add_precip_ice(static_cast<Real>(precip_ice_acc));
}

// Shared column-local implicit rain sedimentation sweep (P3-1: unified inline buffer-free
// direct-column sweep keeps 0 B of local sed buffers AND 100% SROA on ColumnAccessor,
// while preserving SmemP3SedBuf support for step_p3_column_smem).
template <bool Enable3Mom = false, bool EnableSmoke = false,
          typename ColumnAccessor, typename SedBufAccessor>
ECHO_INLINE void p3_sediment_rain_column(ColumnAccessor& col, SedBufAccessor& buf,
                                         int k_top_rain, int& k_metric_loaded,
                                         Real dt_r, SolverReal dt_s,
                                         bool any_qc_pos,
                                         bool* out_any_liq_gt = nullptr,
                                         uint32_t sed_step = 0u) {
    constexpr Real q_tiny = Real(1.0e-12);
    constexpr Real cp_r   = static_cast<Real>(phys::cp);
    constexpr Real lv_r   = static_cast<Real>(phys::Lv);
    constexpr bool is_bf16_col = (sizeof(col.qr(0)) < sizeof(Real));
    uint32_t col_hash = 0u;
    if constexpr (is_bf16_col) {
        constexpr bool has_sed_hash = requires(const ColumnAccessor& c) { c.sed_col_hash(); };
        if constexpr (has_sed_hash) {
            col_hash = static_cast<uint32_t>(col.sed_col_hash());
        } else {
            col_hash = 0x9E3779B9u;
        }
    } else {
        (void)sed_step;
        (void)col_hash;
    }
    if constexpr (!SedBufAccessor::use_external_buf && !SedBufAccessor::has_smoke_flux) {
        (void)buf;
    }
    if constexpr (!SedBufAccessor::use_external_buf) {
        (void)k_metric_loaded;
    }
    if constexpr (!Enable3Mom) {
        (void)cp_r;
        (void)lv_r;
    }

    SolverReal precip_rain_acc = SolverReal(0.0);
    Real cfl_r = Real(0.0);
    Real dz_prev = Real(1.0);
    for (int k = 0; k <= k_top_rain; ++k) {
        const Real dz_k  = Kokkos::max(Real(1.0), col.dz_s(k));
        const Real rho_k = Kokkos::max(Real(1.0e-5), col.rho_bar(k));
        if constexpr (SedBufAccessor::use_external_buf) {
            if (k < P3_SED_BUF && k > k_metric_loaded) {
                buf.rho(k)  = rho_k;
                buf.mass(k) = rho_k * dz_k;
            }
        }
        const Real qr_k = static_cast<Real>(col.qr(k));
        if (qr_k > q_tiny) {
            const Real dz_cfl = (k > 0) ? Kokkos::min(dz_k, dz_prev) : dz_k;
            Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
            compute_rain_fallspeed(qr_k, static_cast<Real>(col.nr(k)), rho_k, d_r, vtr_m, vtr_n);
            cfl_r = Kokkos::max(cfl_r, vtr_m * dt_r / dz_cfl);
        }
        dz_prev = dz_k;
    }
    if constexpr (SedBufAccessor::use_external_buf) {
        if (k_top_rain < P3_SED_BUF && k_top_rain > k_metric_loaded) k_metric_loaded = k_top_rain;
    }

    const int n_sed_r = Kokkos::max(1, Kokkos::min(16, static_cast<int>(Kokkos::ceil(cfl_r))));
    const SolverReal dt_sed_r = dt_s / static_cast<SolverReal>(n_sed_r);
    const Real inv_nsed_r = Real(1.0) / static_cast<Real>(n_sed_r);

    if constexpr (SedBufAccessor::use_external_buf) {
        if (n_sed_r > 1 && k_top_rain < P3_SED_BUF) {
            for (int k = 0; k <= k_top_rain; ++k) {
                buf.s0(k) = static_cast<Real>(col.qr(k));
                buf.s1(k) = static_cast<Real>(col.nr(k));
            }
            for (int sed = 0; sed < n_sed_r; ++sed) {
                SolverReal flux_qr = SolverReal(0.0);
                SolverReal flux_nr = SolverReal(0.0);
                for (int k = k_top_rain; k >= 0; --k) {
                    const Real qr_k = buf.s0(k);
                    if (qr_k <= q_tiny && flux_qr <= SolverReal(0.0)) continue;
                    const Real nr_k = buf.s1(k);
                    const Real rho_f = buf.rho(k);
                    const SolverReal rho_k  = static_cast<SolverReal>(rho_f);
                    const SolverReal mass_k = static_cast<SolverReal>(buf.mass(k));
                    const SolverReal qr_est = static_cast<SolverReal>(qr_k) + dt_sed_r * flux_qr / mass_k;
                    const SolverReal nr_est = static_cast<SolverReal>(nr_k) + dt_sed_r * flux_nr / mass_k;
                    Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
                    compute_rain_fallspeed(static_cast<Real>(qr_est), static_cast<Real>(nr_est),
                                           rho_f, d_r, vtr_m, vtr_n);

                    const SolverReal denom_qr = mass_k + dt_sed_r * rho_k * static_cast<SolverReal>(vtr_m);
                    const SolverReal qr_new   = (mass_k * static_cast<SolverReal>(qr_k) + dt_sed_r * flux_qr) / denom_qr;
                    flux_qr = rho_k * static_cast<SolverReal>(vtr_m) * qr_new;

                    const SolverReal denom_nr = mass_k + dt_sed_r * rho_k * static_cast<SolverReal>(vtr_n);
                    const SolverReal nr_new   = (mass_k * static_cast<SolverReal>(nr_k) + dt_sed_r * flux_nr) / denom_nr;
                    flux_nr = rho_k * static_cast<SolverReal>(vtr_n) * nr_new;

                    buf.s0(k) = static_cast<Real>(qr_new);
                    buf.s1(k) = (qr_new > SolverReal(1.0e-12)) ? static_cast<Real>(nr_new) : Real(0.0);
                }
                precip_rain_acc += dt_sed_r * flux_qr;
            }
            for (int k = 0; k <= k_top_rain; ++k) {
                const Real qr_o = buf.s0(k);
                Real qr_w = qr_o, nr_w = buf.s1(k);
                if constexpr (is_bf16_col) {
                    const uint32_t r16 = p3_qsr_r16(col_hash, k, sed_step);
                    qr_w = p3_bf16_qsr_float(qr_o, r16);
                    if (qr_w <= q_tiny) qr_w = Real(0.0);
                    if (col.qv(k) + (qr_o - qr_w) < Real(0.0)) {
                        qr_w = p3_bf16_trunc_float(qr_o);
                        if (qr_w <= q_tiny) qr_w = Real(0.0);
                    }
                    nr_w = (qr_w > q_tiny) ? p3_bf16_qsr_float(nr_w, r16) : Real(0.0);
                }
                col.qr(k) = qr_w;
                col.nr(k) = nr_w;
                const Real qr_st = static_cast<Real>(col.qr(k));
                if (out_any_liq_gt != nullptr && !(*out_any_liq_gt)) {
                    if (qr_st > Real(1.0e-10) ||
                        (any_qc_pos && (static_cast<Real>(col.qc(k)) + qr_st) > Real(1.0e-10))) {
                        *out_any_liq_gt = true;
                    }
                }
                const Real dq_r = qr_o - qr_st;
                if (dq_r != Real(0.0)) {
                    if (col.qv(k) + dq_r >= Real(0.0)) {
                        col.qv(k) += dq_r;
                        const Real pi_k = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
                        col.thp(k) -= (lv_r / (cp_r * pi_k)) * dq_r;
                    } else {
                        const SolverReal dm_r = static_cast<SolverReal>(buf.mass(k)) * static_cast<SolverReal>(dq_r);
                        if (precip_rain_acc + dm_r >= SolverReal(0.0)) precip_rain_acc += dm_r;
                    }
                }
            }
            if constexpr (!EnableSmoke) {
                (void)inv_nsed_r;
            }
            col.add_precip_rain(static_cast<Real>(precip_rain_acc));
            return;
        }
    }

    // Unified buffer-free direct-column sweep (0 B stack arrays, 100% ColumnAccessor SROA,
    // hybrid deterministic QSR BF16 slow-CFL guard + exact water/enthalpy closure; 0-ULP compiled out in FP32).
    for (int sed = 0; sed < n_sed_r; ++sed) {
        const bool last_sed = (sed == n_sed_r - 1);
        const uint32_t sub_step = sed_step * static_cast<uint32_t>(n_sed_r) + static_cast<uint32_t>(sed);
        if constexpr (!is_bf16_col) {
            (void)sub_step;
        }
        SolverReal flux_qr = SolverReal(0.0);
        SolverReal flux_nr = SolverReal(0.0);
        for (int k = k_top_rain; k >= 0; --k) {
            const Real qr_k = static_cast<Real>(col.qr(k));
            if (qr_k <= q_tiny && flux_qr <= SolverReal(0.0)) {
                if (last_sed && out_any_liq_gt != nullptr && !(*out_any_liq_gt) && any_qc_pos) {
                    if (static_cast<Real>(col.qc(k)) + qr_k > Real(1.0e-10)) {
                        *out_any_liq_gt = true;
                    }
                }
                continue;
            }
            const Real nr_k = static_cast<Real>(col.nr(k));
            Real rho_f = Real(0.0);
            SolverReal mass_k = SolverReal(0.0);
            if constexpr (SedBufAccessor::use_external_buf) {
                rho_f = (k < P3_SED_BUF) ? buf.rho(k) : Kokkos::max(Real(1.0e-5), col.rho_bar(k));
                mass_k = (k < P3_SED_BUF)
                             ? static_cast<SolverReal>(buf.mass(k))
                             : (static_cast<SolverReal>(rho_f) *
                                static_cast<SolverReal>(Kokkos::max(Real(1.0), col.dz_s(k))));
            } else {
                const Real dz_k = Kokkos::max(Real(1.0), col.dz_s(k));
                rho_f = Kokkos::max(Real(1.0e-5), col.rho_bar(k));
                mass_k = (k < P3_SED_BUF)
                             ? static_cast<SolverReal>(rho_f * dz_k)
                             : (static_cast<SolverReal>(rho_f) * static_cast<SolverReal>(dz_k));
            }
            const SolverReal rho_k  = static_cast<SolverReal>(rho_f);
            const SolverReal qr_est = static_cast<SolverReal>(qr_k) + dt_sed_r * flux_qr / mass_k;
            const SolverReal nr_est = static_cast<SolverReal>(nr_k) + dt_sed_r * flux_nr / mass_k;
            Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
            compute_rain_fallspeed(static_cast<Real>(qr_est), static_cast<Real>(nr_est),
                                   rho_f, d_r, vtr_m, vtr_n);
            const SolverReal flux_qr_in = flux_qr;
            const SolverReal flux_nr_in = flux_nr;
            const SolverReal denom_qr = mass_k + dt_sed_r * rho_k * static_cast<SolverReal>(vtr_m);
            const SolverReal qr_new   = (mass_k * static_cast<SolverReal>(qr_k) + dt_sed_r * flux_qr) / denom_qr;
            flux_qr = rho_k * static_cast<SolverReal>(vtr_m) * qr_new;
            const SolverReal denom_nr = mass_k + dt_sed_r * rho_k * static_cast<SolverReal>(vtr_n);
            const SolverReal nr_new   = (mass_k * static_cast<SolverReal>(nr_k) + dt_sed_r * flux_nr) / denom_nr;
            flux_nr = rho_k * static_cast<SolverReal>(vtr_n) * nr_new;

            if constexpr (is_bf16_col) {
                const uint32_t r16 = p3_qsr_r16(col_hash, k, sub_step);
                const Real qr_o = (qr_new > SolverReal(1.0e-12)) ? static_cast<Real>(qr_new) : Real(0.0);
                const Real nr_o = (qr_new > SolverReal(1.0e-12)) ? static_cast<Real>(nr_new) : Real(0.0);
                const bool slow_cfl = (dt_sed_r * flux_qr < SolverReal(0.02) * mass_k * static_cast<SolverReal>(qr_o));
                Real qr_q = p3_bf16_qsr_float(qr_o, r16);
                if (qr_q <= q_tiny) qr_q = Real(0.0);
                const Real dq_q = qr_o - qr_q;

                if (slow_cfl && (col.qv(k) + dq_q >= Real(0.0))) {
                    const Real nr_q = (qr_q > q_tiny) ? p3_bf16_qsr_float(nr_o, r16) : Real(0.0);
                    col.qr(k) = qr_q;
                    col.nr(k) = nr_q;
                    const Real qr_st = static_cast<Real>(col.qr(k));
                    if (last_sed && out_any_liq_gt != nullptr && !(*out_any_liq_gt)) {
                        if (qr_st > Real(1.0e-10) ||
                            (any_qc_pos && (static_cast<Real>(col.qc(k)) + qr_st) > Real(1.0e-10))) {
                            *out_any_liq_gt = true;
                        }
                    }
                    const Real dq_act = qr_o - qr_st;
                    if (dq_act != Real(0.0) && col.qv(k) + dq_act >= Real(0.0)) {
                        col.qv(k) += dq_act;
                        const Real pi_k = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
                        col.thp(k) -= (lv_r / (cp_r * pi_k)) * dq_act;
                    }
                } else {
                    const SolverReal flux_qr_id = flux_qr;
                    SolverReal f_exact = flux_qr_in + mass_k * (static_cast<SolverReal>(qr_k) - static_cast<SolverReal>(qr_q)) / dt_sed_r;
                    if (f_exact < SolverReal(0.0)) {
                        const Real dq_rem = static_cast<Real>((f_exact * dt_sed_r) / mass_k);
                        if (col.qv(k) + dq_rem < Real(0.0)) {
                            qr_q = p3_bf16_trunc_float(qr_o);
                            if (qr_q <= q_tiny) qr_q = Real(0.0);
                            f_exact = flux_qr_in + mass_k * (static_cast<SolverReal>(qr_k) - static_cast<SolverReal>(qr_q)) / dt_sed_r;
                        } else {
                            f_exact = SolverReal(0.0);
                            col.qv(k) += dq_rem;
                            const Real pi_k = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
                            col.thp(k) -= (lv_r / (cp_r * pi_k)) * dq_rem;
                        }
                    }
                    const SolverReal flux_qr_out = Kokkos::max(SolverReal(0.0), f_exact);
                    const SolverReal f_scale = (flux_qr_id > SolverReal(1.0e-30))
                                                   ? (flux_qr_out / flux_qr_id)
                                                   : SolverReal(0.0);
                    flux_qr = flux_qr_out;
                    flux_nr = Kokkos::min(flux_nr_in + mass_k * static_cast<SolverReal>(nr_k) / dt_sed_r, flux_nr * f_scale);
                    const Real nr_c = static_cast<Real>(Kokkos::max(
                        SolverReal(0.0), static_cast<SolverReal>(nr_k) + dt_sed_r * (flux_nr_in - flux_nr) / mass_k));
                    const Real nr_q = (qr_q > q_tiny) ? p3_bf16_qsr_float(nr_c, r16 ^ 0xA5A5u) : Real(0.0);
                    col.qr(k) = qr_q;
                    col.nr(k) = nr_q;
                    const Real qr_st = static_cast<Real>(col.qr(k));
                    if (last_sed && out_any_liq_gt != nullptr && !(*out_any_liq_gt)) {
                        if (qr_st > Real(1.0e-10) ||
                            (any_qc_pos && (static_cast<Real>(col.qc(k)) + qr_st) > Real(1.0e-10))) {
                            *out_any_liq_gt = true;
                        }
                    }
                }
                if constexpr (EnableSmoke && SedBufAccessor::has_smoke_flux) {
                    if (k < P3_SED_BUF) buf.fr_flux(k) += static_cast<Real>(flux_qr) * inv_nsed_r;
                }
            } else {
                (void)flux_nr_in;
                if constexpr (EnableSmoke && SedBufAccessor::has_smoke_flux) {
                    if (k < P3_SED_BUF) buf.fr_flux(k) += static_cast<Real>(flux_qr) * inv_nsed_r;
                }
                const Real qr_new_r = static_cast<Real>(qr_new);
                col.qr(k) = qr_new_r;
                col.nr(k) = (qr_new > SolverReal(1.0e-12)) ? static_cast<Real>(nr_new) : Real(0.0);
                const Real qr_st = static_cast<Real>(col.qr(k));
                if (last_sed && out_any_liq_gt != nullptr && !(*out_any_liq_gt)) {
                    if (qr_st > Real(1.0e-10) ||
                        (any_qc_pos && (static_cast<Real>(col.qc(k)) + qr_st) > Real(1.0e-10))) {
                        *out_any_liq_gt = true;
                    }
                }
                if (qr_st != qr_new_r) {
                    const SolverReal f_exact = flux_qr_in + mass_k * (static_cast<SolverReal>(qr_k) - static_cast<SolverReal>(qr_st)) / dt_sed_r;
                    if (f_exact >= SolverReal(0.0)) {
                        flux_qr = f_exact;
                    } else {
                        flux_qr = SolverReal(0.0);
                        const Real dq_rem = static_cast<Real>((f_exact * dt_sed_r) / mass_k);
                        if (col.qv(k) + dq_rem >= Real(0.0)) {
                            col.qv(k) += dq_rem;
                            const Real pi_k = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
                            col.thp(k) -= (lv_r / (cp_r * pi_k)) * dq_rem;
                        }
                    }
                }
            }
        }
        precip_rain_acc += dt_sed_r * flux_qr;
    }
    if constexpr (!EnableSmoke) {
        (void)inv_nsed_r;
    }
    col.add_precip_rain(static_cast<Real>(precip_rain_acc));
}

// W3.3B: Physical wildfire smoke wet scavenging (in-cloud nucleation + below-cloud rain/snow
// collection washout proportional to precipitation rate) and surface dry deposition.
// Preserves strict non-negativity (q_smoke >= 0) and exact column smoke mass balance
// (air_new + wet_dep + dry_dep == air_old) in both FP32 and BFloat16 storage.
template <bool Enable2Cat, bool HasPrecipFlux, typename ColumnAccessor, typename SedBufAccessor>
ECHO_INLINE void p3_smoke_scav_and_dry_dep(ColumnAccessor& col, SedBufAccessor& buf,
                                           int nz, Real dt_r, Real f_land,
                                           bool enable_ice,
                                           bool* out_any_smoke_gt = nullptr) {
    constexpr Real q_tiny       = Real(1.0e-12);
    constexpr Real q_smoke_tiny = Real(1.0e-20);
    if constexpr (!HasPrecipFlux) {
        (void)buf;
        (void)enable_ice;
        (void)q_tiny;
    }
    // Surface dry deposition velocity v_d [m s^-1]: 3.0 mm/s over vegetated land, 1.0 mm/s over water
    const Real v_dry = f_land * Real(0.003) + (Real(1.0) - f_land) * Real(0.001);

    SolverReal wet_dep_acc = SolverReal(0.0);
    SolverReal dry_dep_acc = SolverReal(0.0);

    const int k_max = HasPrecipFlux ? (nz - 1) : 0;
    for (int k = 0; k <= k_max && k < nz; ++k) {
        const Real qs_old = Kokkos::max(Real(0.0), col.get_q_smoke(k));
        if (qs_old <= q_smoke_tiny) continue;

        Real lam_wet = Real(0.0);
        if constexpr (HasPrecipFlux) {
            Real f_r = Real(0.0);
            Real f_i = Real(0.0);
            if constexpr (SedBufAccessor::has_smoke_flux) {
                if (k < P3_SED_BUF) {
                    f_r = Kokkos::max(Real(0.0), buf.fr_flux(k));
                    f_i = Kokkos::max(Real(0.0), buf.fi_flux(k));
                }
            }
            if (!SedBufAccessor::has_smoke_flux || k >= P3_SED_BUF) {
                const Real rho_k = Kokkos::max(Real(1.0e-5), col.rho_bar(k));
                const Real qr_k  = static_cast<Real>(col.qr(k));
                if (qr_k > q_tiny) {
                    Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
                    compute_rain_fallspeed(qr_k, static_cast<Real>(col.nr(k)), rho_k, d_r, vtr_m, vtr_n);
                    f_r = rho_k * qr_k * vtr_m;
                }
                if (enable_ice) {
                    const Real qi_k = static_cast<Real>(col.qi(k));
                    if (qi_k > q_tiny) {
                        IceProps ip = compute_p3_ice_props(qi_k, static_cast<Real>(col.qir(k)),
                                                           static_cast<Real>(col.bir(k)),
                                                           static_cast<Real>(col.ni(k)), rho_k);
                        f_i += rho_k * qi_k * ip.vt_mass;
                    }
                    if constexpr (Enable2Cat) {
                        const Real qi2_k = col.get_qi2(k);
                        if (qi2_k > q_tiny) {
                            IceProps ip2 = compute_p3_ice_props(qi2_k, col.get_qir2(k),
                                                                col.get_bir2(k), col.get_ni2(k), rho_k);
                            f_i += rho_k * qi2_k * ip2.vt_mass;
                        }
                    }
                }
            }

            // Convert mass flux [kg m^-2 s^-1] to precipitation rate [mm h^-1]
            const Real r_mmh = Real(3600.0) * f_r;
            const Real s_mmh = Real(3600.0) * f_i;
            const Real p_mmh = r_mmh + s_mmh;

            if (p_mmh > Real(1.0e-6)) {
                // Below-cloud rain & snow collection washout (Slinn 1984 / WRF-Chem)
                Real lam_bc = Real(0.0);
                if (r_mmh > Real(1.0e-6)) lam_bc += Real(1.0e-4) * fast_pow_pos(r_mmh, Real(0.79));
                if (s_mmh > Real(1.0e-6)) lam_bc += Real(4.0e-5) * fast_pow_pos(s_mmh, Real(0.79));
                lam_bc = Kokkos::min(Real(2.0e-3), lam_bc);

                // In-cloud nucleation scavenging when cloud condensate coexists with active precip
                Real q_cld = static_cast<Real>(col.qc(k));
                if (enable_ice) {
                    q_cld += static_cast<Real>(col.qi(k));
                    if constexpr (Enable2Cat) q_cld += col.get_qi2(k);
                }
                Real lam_inc = Real(0.0);
                if (q_cld > Real(1.0e-5)) {
                    lam_inc = Kokkos::min(Real(5.0e-3), Real(5.0e-4) * fast_pow_pos(p_mmh, Real(0.75)));
                }
                lam_wet = lam_inc + lam_bc;
            }
        }

        const Real dz_k    = Kokkos::max(Real(1.0), col.dz_s(k));
        const Real lam_dry = (k == 0) ? (v_dry / dz_k) : Real(0.0);
        const Real lam_tot = lam_wet + lam_dry;
        if (lam_tot <= Real(0.0)) {
            if (out_any_smoke_gt != nullptr && qs_old > Real(1.0e-10)) {
                *out_any_smoke_gt = true;
            }
            continue;
        }

        const Real qs_new = qs_old * p3_fast_exp(-lam_tot * dt_r);
        col.set_q_smoke(k, qs_new);
        const Real qs_stored  = Kokkos::max(Real(0.0), col.get_q_smoke(k));
        if (out_any_smoke_gt != nullptr && qs_stored > Real(1.0e-10)) {
            *out_any_smoke_gt = true;
        }
        const Real dqs_actual = Kokkos::max(Real(0.0), qs_old - qs_stored);
        if (dqs_actual > Real(0.0)) {
            const SolverReal rho_k  = static_cast<SolverReal>(Kokkos::max(Real(1.0e-5), col.rho_bar(k)));
            const SolverReal mass_k = rho_k * static_cast<SolverReal>(dz_k);
            const SolverReal dm_tot = mass_k * static_cast<SolverReal>(dqs_actual);
            const SolverReal w_wet  = static_cast<SolverReal>(lam_wet) / static_cast<SolverReal>(lam_tot);
            const SolverReal dm_wet = dm_tot * w_wet;
            const SolverReal dm_dry = dm_tot - dm_wet;
            wet_dep_acc += dm_wet;
            dry_dep_acc += dm_dry;
        }
    }

    if constexpr (!HasPrecipFlux) {
        if (out_any_smoke_gt != nullptr && !(*out_any_smoke_gt)) {
            for (int k = 1; k < nz; ++k) {
                if (col.get_q_smoke(k) > Real(1.0e-10)) {
                    *out_any_smoke_gt = true;
                    break;
                }
            }
        }
    }

    if (wet_dep_acc > SolverReal(0.0)) col.add_smoke_wet_dep(wet_dep_acc);
    if (dry_dep_acc > SolverReal(0.0)) col.add_smoke_dry_dep(dry_dep_acc);
}

// Shared Phase-2 sedimentation driver (rain + Cat-1 ice + Cat-2 ice + optional smoke washout).
template <bool Enable2Cat, bool Enable3Mom, bool EnableSmoke,
          typename ColumnAccessor, typename SedBufAccessor>
ECHO_INLINE void p3_phase2_sedimentation(ColumnAccessor& col, SedBufAccessor& buf,
                                         int nz, int k_top_rain, int k_top_ice, int k_top_ice2,
                                         int& k_metric_loaded, Real dt_r, SolverReal dt_s,
                                         Real f_land, bool enable_ice, bool any_qc_pos,
                                         bool* out_any_liq_gt, bool* out_any_qi_gt,
                                         bool* out_any_qi2_gt, bool* out_any_smoke_gt,
                                         uint32_t sed_step = 0u) {
    if constexpr (!EnableSmoke) {
        (void)nz;
        (void)f_land;
        (void)enable_ice;
        (void)out_any_smoke_gt;
    }
    if constexpr (!Enable2Cat) {
        (void)k_top_ice2;
        (void)out_any_qi2_gt;
    }

    if constexpr (EnableSmoke && SedBufAccessor::has_smoke_flux) {
        const int k_clr = (nz < P3_SED_BUF) ? nz : P3_SED_BUF;
        for (int k = 0; k < k_clr; ++k) {
            buf.fr_flux(k) = Real(0.0);
            buf.fi_flux(k) = Real(0.0);
        }
    }

    // 2A. Rain Sedimentation [0 .. k_top_rain]
    if (k_top_rain >= 0) {
        p3_sediment_rain_column<Enable3Mom, EnableSmoke>(
            col, buf, k_top_rain, k_metric_loaded, dt_r, dt_s, any_qc_pos, out_any_liq_gt, sed_step);
    }

    // 2B. Cat-1 Ice Sedimentation [0 .. k_top_ice]
    if (k_top_ice >= 0) {
        p3_sediment_ice_column<false, Enable3Mom, EnableSmoke>(
            col, buf, k_top_ice, k_metric_loaded, dt_r, dt_s, out_any_qi_gt, sed_step);
    }

    // 2C. Cat-2 Graupel/Hail Sedimentation [0 .. k_top_ice2]
    if constexpr (Enable2Cat) {
        if (k_top_ice2 >= 0) {
            p3_sediment_ice_column<true, Enable3Mom, EnableSmoke>(
                col, buf, k_top_ice2, k_metric_loaded, dt_r, dt_s, out_any_qi2_gt, sed_step);
        }
    }

    // 2D. W3.3B Wildfire Smoke Wet Scavenging & Surface Dry Deposition
    if constexpr (EnableSmoke) {
        p3_smoke_scav_and_dry_dep<Enable2Cat, true>(
            col, buf, nz, dt_r, f_land, enable_ice, out_any_smoke_gt);
    }
}

// Shared column-local P3 microphysics kernel (Morrison & Milbrandt 2015 + 2M Twomey cloud):
// Called identically across ECHO's 4D RK3-HEVI engine and column-generic dynamical cores.
//
// Required ColumnAccessor methods:
//   Real& thp(int k);  Real pip(int k) const;  Real w_half(int k) const;
//   Real& qv(int k);   Real& qc(int k);   Real& nc(int k);
//   Real& qr(int k);   Real& nr(int k);
//   Real& qi(int k);   Real& qir(int k);  Real& bir(int k);  Real& ni(int k);
//   Real th_bar(int k) const; Real pi_bar(int k) const; Real rho_bar(int k) const; Real dz_s(int k) const;
//   Real land_frac() const;
//   void add_precip_rain(Real dmm);  void add_precip_ice(Real dmm);
// Optional Stage-B 2-cat ColumnAccessor methods (required ONLY when Enable2Cat == true):
//   Real get_qi2(int k) const;  Real get_qir2(int k) const;
//   Real get_bir2(int k) const; Real get_ni2(int k) const;
//   void set_ice2(int k, Real qi2_v, Real qir2_v, Real bir2_v, Real ni2_v);
// Optional W3.3A 3-moment ColumnAccessor methods (required ONLY when Enable3Mom == true):
//   Real get_zi1(int k) const;  void set_zi1(int k, Real zi1_v);
//   Real get_zi2(int k) const;  void set_zi2(int k, Real zi2_v);  // only if Enable2Cat && Enable3Mom
// Optional W3.3B wildfire smoke ColumnAccessor methods (required ONLY when EnableSmoke == true):
//   Real get_q_smoke(int k) const;  void set_q_smoke(int k, Real qs_v);
//   void add_smoke_wet_dep(SolverReal dkg_m2);  void add_smoke_dry_dep(SolverReal dkg_m2);
template <bool Enable2Cat = false, bool Enable3Mom = false, bool EnableSmoke = false,
          typename ColumnAccessor, typename SedBufAccessor>
ECHO_INLINE void step_p3_column_impl(ColumnAccessor& col, SedBufAccessor& buf,
                                     int nz, double dt, bool enable_ice,
                                     Real nc0, int n_substeps = 1,
                                     bool smoke_ccn_feedback = false,
                                     uint8_t* out_phase_bits = nullptr,
                                     uint32_t sed_step = 0u) {
    constexpr Real q_tiny = Real(1.0e-12);
    constexpr Real cp_r   = static_cast<Real>(phys::cp);
    constexpr Real lv_r   = static_cast<Real>(phys::Lv);
    constexpr Real lf_r   = static_cast<Real>(phys::Lf);
    constexpr Real ls_r   = static_cast<Real>(phys::Ls);
    constexpr Real rv_r   = static_cast<Real>(phys::Rv);
    constexpr Real t0_r   = static_cast<Real>(phys::T0);
    constexpr Real p0_r   = static_cast<Real>(phys::p0);
    if constexpr (!EnableSmoke) {
        (void)smoke_ccn_feedback;
    }
    constexpr bool has_spp_p3 = requires(const ColumnAccessor& c) {
        c.spp_p3_rime();
        c.spp_p3_auto();
    };
    Real spp_rime_m = Real(1.0);
    Real spp_auto_m = Real(1.0);
    if constexpr (has_spp_p3) {
        spp_rime_m = col.spp_p3_rime();
        spp_auto_m = col.spp_p3_auto();
    }

    // P3-C: Calm stratiform n_sub=1 fast path — keep full n_substeps (>=2) whenever convective
    // updrafts/downdrafts (|w| >= 1 m/s), heavy cloud water (qc >= 0.5 g/kg), or active
    // precipitation (qr + qi [+ qi2] > 0.1 g/kg) are present; calm stratiform/cirrus columns
    // run 1 Phase-1 pass while Phase-2 sedimentation still substeps via exact per-column CFL.
    int nsub = (n_substeps > 1) ? n_substeps : 1;
    if (nsub > 1) {
        bool need_substep = false;
        for (int k = 0; k < nz; ++k) {
            const Real qr_k = static_cast<Real>(col.qr(k));
            Real qi_tot_k = enable_ice ? static_cast<Real>(col.qi(k)) : Real(0.0);
            if constexpr (Enable2Cat) {
                if (enable_ice) qi_tot_k += col.get_qi2(k);
            }
            if (static_cast<Real>(col.qc(k)) >= Real(5.0e-4) ||
                (qr_k + qi_tot_k) > Real(1.0e-4) ||
                Kokkos::abs(col.w_half(k)) >= Real(1.0)) {
                need_substep = true;
                break;
            }
        }
        if (!need_substep) nsub = 1;
    }

    const double dt_sub = dt / static_cast<double>(nsub);
    const Real dt_r = static_cast<Real>(dt_sub);
    const SolverReal dt_s = static_cast<SolverReal>(dt_sub);

    const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.land_frac()));
    // Sublinear Twomey CCN scaling anchored at default p3_nc0 = 1.0e8 kg^-1 (condensational
    // supersaturation depletion limits Nc growth when aerosol loading nc0 increases).
    const Real ccn_scale = fast_pow_pos(Kokkos::max(Real(0.05), nc0 / Real(1.0e8)), Real(0.25));
    // Twomey CCN spectrum C [kg^-1 at 1% supersat]: continental/urban 2.2e8 vs clean lake/marine 1.0e8
    // (realistic ~3.8-4.1x land-vs-ocean warm-rain autoconversion contrast for prompt coastal rain).
    const Real c_ccn_base = f_land * Real(2.2e8) + (Real(1.0) - f_land) * Real(1.0e8);
    const Real c_ccn = ccn_scale * c_ccn_base;

    int k_metric_loaded = -1;
    bool pb_liq   = false;
    bool pb_qi    = false;
    bool pb_qi2   = false;
    bool pb_smoke = false;

    int k_scan_max = nz - 1;
    for (int sub = 0; sub < nsub; ++sub) {
        const bool record_pb = (out_phase_bits != nullptr) && (sub == nsub - 1);
        bool col_any_active = false;
        int  k_top_rain     = -1;
        int  k_top_ice      = -1;
        int  k_top_ice2     = -1;
        int  k_top_active   = -1;
        bool any_liq_phase1 = false;
        bool any_qc_gt      = false;
        bool any_qc_pos     = false;

        // Phase 1: Local thermodynamic & microphysical conversions across active levels [0, k_scan_max]
        for (int k = 0; k <= k_scan_max; ++k) {
            Real qv_k  = Kokkos::max(Real(0.0), col.qv(k));
            Real qc_k  = Kokkos::max(Real(0.0), static_cast<Real>(col.qc(k)));
            Real qr_k  = Kokkos::max(Real(0.0), static_cast<Real>(col.qr(k)));
            Real qi_k  = enable_ice ? Kokkos::max(Real(0.0), static_cast<Real>(col.qi(k))) : Real(0.0);
            Real qi2_k = Real(0.0);
            if constexpr (Enable2Cat) {
                qi2_k = enable_ice ? Kokkos::max(Real(0.0), col.get_qi2(k)) : Real(0.0);
            }

            // Ultra-fast dry-stratosphere skip BEFORE computing p_tot / T / esat_liquid / esat_ice
            // C1-TRAP-3: always include qi2_k so a pure falling Cat-2 hail shaft in dry air is never skipped!
            const bool any_cond = (qc_k > q_tiny) || (qr_k > q_tiny) || (qi_k > q_tiny) || (qi2_k > q_tiny);
            if (!any_cond && qv_k <= Real(1.0e-6)) {
                continue;
            }

            Real pi_tot = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
            Real p_tot  = Kokkos::max(Real(100.0), fast_p_from_pi(pi_tot, p0_r));
            Real th_tot = col.th_bar(k) + col.thp(k);
            Real T      = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));

            // Fast clear-sky skip
            Real es_l0 = p3_esat_liquid(T);
            Real qs_l0 = qsat_from_es(es_l0, p_tot);
            if (!any_cond && qv_k <= qs_l0) {
                if (!enable_ice || T >= Real(268.15)) {
                    continue;
                }
                Real es_i0 = p3_esat_ice(T);
                Real qs_i0 = qsat_from_es(es_i0, p_tot);
                if (qv_k <= Real(1.15) * qs_i0) {
                    continue;
                }
            }
            col_any_active = true;
            k_top_active   = k;

            Real rho   = Kokkos::max(Real(1.0e-4), col.rho_bar(k));
            Real nc_k  = Kokkos::max(Real(0.0), static_cast<Real>(col.nc(k)));
            Real nr_k  = Kokkos::max(Real(0.0), static_cast<Real>(col.nr(k)));
            Real qir_k = enable_ice ? Kokkos::min(qi_k, Kokkos::max(Real(0.0), static_cast<Real>(col.qir(k)))) : Real(0.0);
            Real bir_k = enable_ice ? Kokkos::max(Real(0.0), static_cast<Real>(col.bir(k))) : Real(0.0);
            Real ni_k  = enable_ice ? Kokkos::max(Real(0.0), static_cast<Real>(col.ni(k))) : Real(0.0);
            Real zi_k  = Real(0.0);
            if constexpr (Enable3Mom) {
                if (enable_ice) zi_k = Kokkos::max(Real(0.0), col.get_zi1(k));
            }
            Real qir2_k = Real(0.0), bir2_k = Real(0.0), ni2_k = Real(0.0), zi2_k = Real(0.0);
            if constexpr (Enable2Cat) {
                if (enable_ice) {
                    qir2_k = Kokkos::min(qi2_k, Kokkos::max(Real(0.0), col.get_qir2(k)));
                    bir2_k = Kokkos::max(Real(0.0), col.get_bir2(k));
                    ni2_k  = Kokkos::max(Real(0.0), col.get_ni2(k));
                    if constexpr (Enable3Mom) zi2_k = Kokkos::max(Real(0.0), col.get_zi2(k));
                }
            }
            if constexpr (!Enable3Mom) {
                (void)zi_k;
                (void)zi2_k;
            }

            // Twomey (1959) updraft CCN activation (0.25 m/s subgrid turbulent activation floor +
            // condensational supersaturation depletion cap at 0.45% so marine stratiform stays ~55-70 cm^-3,
            // continental stays ~125-175 cm^-3, and strong convective updrafts never over-suppress warm rain)
            Real w_up = Kokkos::max(Real(0.25), Real(0.5) * (col.w_half(k) + col.w_half(k + 1)));
            Real s_max_pct = Kokkos::min(Real(0.45), Real(0.36) * fast_pow_pos(w_up, Real(0.35)));
            Real c_ccn_eff = c_ccn;
            if constexpr (EnableSmoke) {
                if (smoke_ccn_feedback) {
                    const Real q_smk = Kokkos::max(Real(0.0), col.get_q_smoke(k));
                    if (q_smk > Real(0.0)) {
                        const Real nc_eff   = compute_smoke_ccn_eff(nc0, q_smk);
                        const Real ccn_sc_k = fast_pow_pos(Kokkos::max(Real(0.05), nc_eff / Real(1.0e8)), Real(0.25));
                        c_ccn_eff = ccn_sc_k * c_ccn_base;
                    }
                }
            }
            Real n_act_twomey = c_ccn_eff * Kokkos::sqrt(s_max_pct);

            if (qc_k > q_tiny && nc_k < Real(1.0)) {
                nc_k = n_act_twomey;
            }
            if (qr_k > q_tiny && nr_k < Real(1.0)) {
                nr_k = qr_k / (static_cast<Real>(phys::pi_num / 6.0) * Real(1000.0) * Real(1.0e-9));
            }
            if constexpr (Enable3Mom) {
                if (enable_ice && qi_k > q_tiny && ni_k <= Real(0.0)) {
                    ni_k = Kokkos::max(Real(100.0), qi_k / Real(1.0e-8));
                }
                if (enable_ice && qi_k > q_tiny && zi_k <= Real(0.0)) {
                    p3_ice_sanitize_3m<false>(qi_k, qir_k, bir_k, ni_k, zi_k);
                }
            } else {
                if (enable_ice && qi_k > q_tiny && ni_k < Real(1.0)) {
                    ni_k = Kokkos::max(Real(100.0), qi_k / Real(1.0e-8));
                }
            }
            if constexpr (Enable2Cat) {
                if constexpr (Enable3Mom) {
                    if (enable_ice && qi2_k > q_tiny && ni2_k <= Real(0.0)) {
                        ni2_k = Kokkos::max(Real(10.0), p3_ice_ni_min<true>(qi2_k, qir2_k, bir2_k));
                    }
                    if (enable_ice && qi2_k > q_tiny && zi2_k <= Real(0.0)) {
                        p3_ice_sanitize_3m<true>(qi2_k, qir2_k, bir2_k, ni2_k, zi2_k);
                    }
                } else {
                    if (enable_ice && qi2_k > q_tiny && ni2_k < Real(1.0)) {
                        ni2_k = Kokkos::max(Real(10.0), p3_ice_ni_min<true>(qi2_k, qir2_k, bir2_k));
                    }
                }
            }

            // 1A. Warm-Rain Processes (Khairoutdinov & Kogan 2000)
            if (qc_k > q_tiny) {
                Real nc_cm3 = Kokkos::max(Real(10.0), Kokkos::min(Real(2000.0), nc_k * rho * Real(1.0e-6)));
                // v5.4.1: Smooth C1 Hermite cloud-water autoconversion onset taper over
                // [0.5e-4, 2.0e-4] kg/kg (Berry/Kessler collision-coalescence threshold):
                // stops trace moist-PBL/stratus qc from precipitating into spurious warm rain
                // while keeping convective/deep clouds (qc >= 2e-4) 0-ULP identical to KK2000.
                Real dq_auto = Real(0.0);
                if (qc_k > Real(0.5e-4)) {
                    const Real t_ac = Kokkos::min(Real(1.0), (qc_k - Real(0.5e-4)) / Real(1.5e-4));
                    const Real f_ac = t_ac * t_ac * (Real(3.0) - Real(2.0) * t_ac);
                    Real auto_rate = f_ac * Real(1350.0) * fast_pow_pos(qc_k, Real(2.47)) *
                                     fast_pow_pos(nc_cm3, Real(-1.79));
                    if (spp_auto_m != Real(1.0)) auto_rate *= spp_auto_m;
                    dq_auto = Kokkos::min(qc_k, auto_rate * dt_r);
                }

                Real dq_accr = Real(0.0);
                if (qr_k > q_tiny) {
                    Real accr_rate = Real(67.0) * fast_pow_pos(qc_k * qr_k, Real(1.15));
                    dq_accr = Kokkos::min(qc_k - dq_auto, accr_rate * dt_r);
                }

                Real d_warm = dq_auto + dq_accr;
                Real frac_w = d_warm / Kokkos::max(q_tiny, qc_k);
                qc_k -= d_warm;
                nc_k *= Kokkos::max(Real(0.0), Real(1.0) - frac_w);
                qr_k += d_warm;
                nr_k += dq_auto / Real(6.545e-11);
            }

            // Rain self-collection & collisional breakup (unconditionally stable for any dt_r)
            if (qr_k > q_tiny) {
                Real d_r = Real(0.0), vtm = Real(0.0), vtn = Real(0.0);
                compute_rain_fallspeed(qr_k, nr_k, rho, d_r, vtm, vtn);
                // v5.4.3 (#367): Collisional breakup onset on mean-volume diameter Dv = 0.80 mm
                // (equilibrium Dv_eq = 0.80 + ln(2)/2300 = 1.101 mm, matching WRF-P3 / Morrison 2012 / Seifert 2008).
                Real ec = (d_r < Real(0.80e-3))
                              ? Real(1.0)
                              : Kokkos::max(Real(-5.0), Real(2.0) - p3_fast_exp(Real(2300.0) * (d_r - Real(0.80e-3))));
                Real rate_sc = Real(5.78) * ec * rho * qr_k * dt_r;
                Real nr_new = (rate_sc >= Real(0.0))
                                  ? (nr_k * p3_fast_exp(-rate_sc))
                                  : (nr_k * Kokkos::min(Real(4.0), Real(1.0) - rate_sc));
                nr_k = Kokkos::max(qr_k / Real(6.5e-5), Kokkos::min(qr_k / Real(2.0e-11), nr_new));
            }

            // 1B. P3 Cold / Mixed-Phase Ice & Rime Processes (1-cat bit-identical when Enable2Cat=false)
            if (enable_ice) {
                // Pre-nucleation Cat-1 -> Cat-2 rimed-core promotion so already-rimed graupel/hail
                // separates cleanly into Cat-2 BEFORE Cooper / Bigg-qc / homogeneous freezing can
                // flood Cat-1 ni1.
                if constexpr (Enable2Cat) {
                    p3_ice_promote_cat1_to_cat2_impl<Enable3Mom>(
                        rho, dt_r,
                        qi_k, qir_k, bir_k, ni_k,
                        qi2_k, qir2_k, bir2_k, ni2_k, zi_k, zi2_k);
                }

                // Homogeneous freezing below -40 C
                if (T < Real(233.15)) {
                    if (qc_k > q_tiny) {
                        Real dqf = qc_k;
                        qc_k = Real(0.0);
                        nc_k = Real(0.0);
                        Real fr_hom = Real(0.0);
                        Real nuc_w_hom = p3_cat1_nuc_weight<Enable2Cat>(qi_k, qir_k, fr_hom);
                        Real qi_pre_h = qi_k;
                        Real dq_accr_i = Real(0.0);
                        if (fr_hom > Real(0.5) && nuc_w_hom < Real(0.99)) {
                            dq_accr_i = (Real(1.0) - nuc_w_hom) * dqf;
                            Real rho_r_cur = (bir_k > Real(1.0e-15) && qir_k > q_tiny)
                                                 ? Kokkos::max(Real(100.0), Kokkos::min(Real(900.0), qir_k / bir_k))
                                                 : Real(500.0);
                            qir_k += dq_accr_i;
                            bir_k += dq_accr_i / rho_r_cur;
                        }
                        Real dn_f = nuc_w_hom * (dqf / Real(4.2e-12));
                        qi_k += dqf;
                        ni_k += dn_f;
                        if constexpr (Enable3Mom) {
                            if (qi_pre_h > q_tiny && dq_accr_i > Real(0.0)) {
                                Real ratio_h = (qi_pre_h + dq_accr_i) / qi_pre_h;
                                zi_k *= ratio_h * ratio_h;
                            }
                            Real dq_new_h = dqf - dq_accr_i;
                            if (dq_new_h > q_tiny && dn_f > Real(0.0)) {
                                zi_k += p3_zi_from_moments(dq_new_h, dn_f, Real(100.0), Real(4.0));
                            }
                        } else {
                            (void)qi_pre_h;
                            (void)dq_accr_i;
                        }
                        th_tot += (lf_r / (cp_r * pi_tot)) * dqf;
                        T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                    }
                    if (qr_k > q_tiny) {
                        Real dqf = qr_k;
                        if constexpr (Enable2Cat) {
                            qi2_k  += dqf;
                            qir2_k += dqf;
                            bir2_k += dqf / Real(900.0);
                            ni2_k  += nr_k;
                            if constexpr (Enable3Mom) {
                                zi2_k += p3_zi_from_moments(dqf, Kokkos::max(Real(1.0), nr_k), Real(900.0), Real(1.0));
                            }
                        } else {
                            qi_k  += dqf;
                            qir_k += dqf;
                            bir_k += dqf / Real(900.0);
                            ni_k  += nr_k;
                            if constexpr (Enable3Mom) {
                                zi_k += p3_zi_from_moments(dqf, Kokkos::max(Real(1.0), nr_k), Real(900.0), Real(1.0));
                            }
                        }
                        qr_k = Real(0.0);
                        nr_k = Real(0.0);
                        th_tot += (lf_r / (cp_r * pi_tot)) * dqf;
                        T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                    }
                }

                // Ice nucleation (Cooper 1986: requires liquid water OR >= 15% ice supersaturation [H3] + Bigg 1953)
                if (T < Real(268.15)) {
                    Real es_i = p3_esat_ice(T);
                    Real qs_i = qsat_from_es(es_i, p_tot);
                    Real super_i = qv_k - qs_i;
                    if ((qc_k > q_tiny || qv_k > Real(1.15) * qs_i) && super_i > Real(1.0e-7)) {
                        Real fr_nuc = Real(0.0);
                        Real nuc_w = p3_cat1_nuc_weight<Enable2Cat>(qi_k, qir_k, fr_nuc);
                        Real dT_nuc = Kokkos::max(Real(0.0), Kokkos::min(Real(45.0), t0_r - T));
                        Real n_cooper = Real(5.0) * p3_fast_exp(Real(0.304) * dT_nuc) / rho;
                        n_cooper = Kokkos::min(Real(5.0e5), n_cooper) * nuc_w;
                        if (ni_k < n_cooper) {
                            Real dn_nuc = n_cooper - ni_k;
                            Real dq_nuc = Kokkos::min(Real(0.5) * super_i, dn_nuc * Real(1.0e-12));
                            Real dn_add = dq_nuc / Real(1.0e-12);
                            qv_k -= dq_nuc;
                            qi_k += dq_nuc;
                            ni_k += dn_add;
                            if constexpr (Enable3Mom) {
                                if (dq_nuc > q_tiny) {
                                    zi_k += p3_zi_from_moments(dq_nuc, dn_add, Real(100.0), Real(4.0));
                                }
                            }
                            th_tot += (ls_r / (cp_r * pi_tot)) * dq_nuc;
                            T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                        }
                    }

                    // Bigg (1953) / Morrison & Milbrandt (2015) immersion freezing of cloud droplets & raindrops
                    if (qc_k > q_tiny && T < Real(269.15)) {
                        Real exp_b = p3_fast_exp(Real(0.66) * Kokkos::max(Real(0.0), Kokkos::min(Real(36.0), t0_r - T))) - Real(1.0);
                        Real nc_safe = Kokkos::max(Real(1.0e5), nc_k);
                        Real v_drop_c = qc_k / (static_cast<Real>(phys::rho_w) * nc_safe);
                        Real prob_frz = Real(1.0) - p3_fast_exp(-Real(100.0) * v_drop_c * exp_b * dt_r);
                        Real dq_imm = qc_k * prob_frz;
                        Real dn_imm = nc_k * prob_frz;
                        qc_k -= dq_imm;
                        nc_k = Kokkos::max(Real(0.0), nc_k - dn_imm);
                        Real fr_b = Real(0.0);
                        Real nuc_w_b = p3_cat1_nuc_weight<Enable2Cat>(qi_k, qir_k, fr_b);
                        Real qi_pre_b = qi_k;
                        Real dq_accr_i = Real(0.0);
                        if (fr_b > Real(0.5) && nuc_w_b < Real(0.99)) {
                            dq_accr_i = (Real(1.0) - nuc_w_b) * dq_imm;
                            Real rho_r_cur = (bir_k > Real(1.0e-15) && qir_k > q_tiny)
                                                 ? Kokkos::max(Real(100.0), Kokkos::min(Real(900.0), qir_k / bir_k))
                                                 : Real(500.0);
                            qir_k += dq_accr_i;
                            bir_k += dq_accr_i / rho_r_cur;
                        }
                        qi_k += dq_imm;
                        ni_k += nuc_w_b * dn_imm;
                        if constexpr (Enable3Mom) {
                            if (qi_pre_b > q_tiny && dq_accr_i > Real(0.0)) {
                                Real ratio_b = (qi_pre_b + dq_accr_i) / qi_pre_b;
                                zi_k *= ratio_b * ratio_b;
                            }
                            Real dq_new_b = dq_imm - dq_accr_i;
                            Real dn_new_b = nuc_w_b * dn_imm;
                            if (dq_new_b > q_tiny && dn_new_b > Real(0.0)) {
                                zi_k += p3_zi_from_moments(dq_new_b, dn_new_b, Real(100.0), Real(4.0));
                            }
                        } else {
                            (void)qi_pre_b;
                            (void)dq_accr_i;
                        }
                        th_tot += (lf_r / (cp_r * pi_tot)) * dq_imm;
                        T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                    }
                    if (qr_k > q_tiny && T < Real(269.15)) {
                        Real exp_b = p3_fast_exp(Real(0.66) * Kokkos::max(Real(0.0), Kokkos::min(Real(36.0), t0_r - T))) - Real(1.0);
                        Real nr_safe = Kokkos::max(Real(1.0), nr_k);
                        Real v_drop_r = qr_k / (static_cast<Real>(phys::rho_w) * nr_safe);
                        Real prob_r = Real(1.0) - p3_fast_exp(-Real(100.0) * v_drop_r * exp_b * dt_r);
                        Real dq_rfrz = qr_k * prob_r;
                        Real dn_rfrz = nr_k * prob_r;
                        qr_k -= dq_rfrz;
                        nr_k = Kokkos::max(Real(0.0), nr_k - dn_rfrz);
                        if constexpr (Enable2Cat) {
                            qi2_k  += dq_rfrz;
                            qir2_k += dq_rfrz;
                            bir2_k += dq_rfrz / Real(900.0);
                            ni2_k  += dn_rfrz;
                            if constexpr (Enable3Mom) {
                                if (dq_rfrz > q_tiny && dn_rfrz > Real(0.0)) {
                                    zi2_k += p3_zi_from_moments(dq_rfrz, dn_rfrz, Real(900.0), Real(1.0));
                                }
                            }
                        } else {
                            qi_k  += dq_rfrz;
                            qir_k += dq_rfrz;
                            bir_k += dq_rfrz / Real(900.0);
                            ni_k  += dn_rfrz;
                            if constexpr (Enable3Mom) {
                                if (dq_rfrz > q_tiny && dn_rfrz > Real(0.0)) {
                                    zi_k += p3_zi_from_moments(dq_rfrz, dn_rfrz, Real(900.0), Real(1.0));
                                }
                            }
                        }
                        th_tot += (lf_r / (cp_r * pi_tot)) * dq_rfrz;
                        T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                    }
                }

                // Active ice interactions (shared lean helpers; Cat 2 runs first when Enable2Cat=true)
                if constexpr (Enable2Cat) {
                    if (qi2_k > q_tiny) {
                        if (T < t0_r) {
                            p3_ice_subzero_step_impl<true, true, Enable3Mom>(
                                T, th_tot, pi_tot, p_tot, rho, dt_r,
                                qv_k, qc_k, nc_k, qr_k, nr_k,
                                qi2_k, qir2_k, bir2_k, ni2_k, qi_k, ni_k, zi2_k, zi_k, spp_rime_m);
                        } else {
                            p3_ice_melt_wetbulb_impl<true, Enable3Mom>(
                                T, th_tot, pi_tot, p_tot, rho, dt_r,
                                qv_k, qr_k, nr_k, qi2_k, qir2_k, bir2_k, ni2_k, zi2_k);
                        }
                    }
                    if (qi_k > q_tiny) {
                        if (T < t0_r) {
                            Real dummy_q = Real(0.0), dummy_n = Real(0.0), dummy_z = Real(0.0);
                            p3_ice_subzero_step_impl<true, false, Enable3Mom>(
                                T, th_tot, pi_tot, p_tot, rho, dt_r,
                                qv_k, qc_k, nc_k, qr_k, nr_k,
                                qi_k, qir_k, bir_k, ni_k, dummy_q, dummy_n, zi_k, dummy_z, spp_rime_m);
                        } else {
                            p3_ice_melt_wetbulb_impl<false, Enable3Mom>(
                                T, th_tot, pi_tot, p_tot, rho, dt_r,
                                qv_k, qr_k, nr_k, qi_k, qir_k, bir_k, ni_k, zi_k);
                        }
                    }
                    if constexpr (Enable3Mom) {
                        p3_ice_sanitize_3m<false>(qi_k, qir_k, bir_k, ni_k, zi_k);
                        p3_ice_sanitize_3m<true>(qi2_k, qir2_k, bir2_k, ni2_k, zi2_k);
                    } else {
                        p3_ice_sanitize<false>(qi_k, qir_k, bir_k, ni_k);
                        p3_ice_sanitize<true>(qi2_k, qir2_k, bir2_k, ni2_k);
                    }
                    p3_ice_intercategory_transfers_impl<Enable3Mom, false>(
                        T, rho, dt_r,
                        qi_k, qir_k, bir_k, ni_k,
                        qi2_k, qir2_k, bir2_k, ni2_k, zi_k, zi2_k);
                    if constexpr (Enable3Mom) {
                        p3_ice_sanitize_3m<false>(qi_k, qir_k, bir_k, ni_k, zi_k);
                        p3_ice_sanitize_3m<true>(qi2_k, qir2_k, bir2_k, ni2_k, zi2_k);
                    } else {
                        p3_ice_sanitize<false>(qi_k, qir_k, bir_k, ni_k);
                        p3_ice_sanitize<true>(qi2_k, qir2_k, bir2_k, ni2_k);
                    }
                } else {
                    if (qi_k > q_tiny) {
                        if (T < t0_r) {
                            Real dummy_q = Real(0.0), dummy_n = Real(0.0), dummy_z = Real(0.0);
                            p3_ice_subzero_step_impl<false, false, Enable3Mom>(
                                T, th_tot, pi_tot, p_tot, rho, dt_r,
                                qv_k, qc_k, nc_k, qr_k, nr_k,
                                qi_k, qir_k, bir_k, ni_k, dummy_q, dummy_n, zi_k, dummy_z, spp_rime_m);
                        } else {
                            p3_ice_melt_wetbulb_impl<false, Enable3Mom>(
                                T, th_tot, pi_tot, p_tot, rho, dt_r,
                                qv_k, qr_k, nr_k, qi_k, qir_k, bir_k, ni_k, zi_k);
                        }
                    }
                    if constexpr (Enable3Mom) {
                        p3_ice_sanitize_3m<false>(qi_k, qir_k, bir_k, ni_k, zi_k);
                    } else {
                        p3_ice_sanitize<false>(qi_k, qir_k, bir_k, ni_k);
                    }
                }
            }

            // 1C-pre. Quick subsaturated cloud evaporation BEFORE rain evaporation so trace qc
            //         never blocks cold-pool rain evaporation in subsaturated downdrafts!
            if (qc_k > q_tiny) {
                Real qc_pre = qc_k;
                for (int iter = 0; iter < 2; ++iter) {
                    Real es_l = p3_esat_liquid(T);
                    Real qs_l = qsat_from_es(es_l, p_tot);
                    if (qv_k >= qs_l || qc_k <= q_tiny) break;
                    Real dqs_dT = qs_l * lv_r / (rv_r * T * T);
                    Real dq_ev  = Kokkos::min(qc_k, (qs_l - qv_k) / (Real(1.0) + (lv_r / cp_r) * dqs_dT));
                    qv_k   += dq_ev;
                    qc_k    = Kokkos::max(Real(0.0), qc_k - dq_ev);
                    th_tot -= (lv_r / (cp_r * pi_tot)) * dq_ev;
                    T       = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                }
                if (qc_k <= q_tiny) {
                    qc_k = Real(0.0);
                    nc_k = Real(0.0);
                } else if (qc_k < qc_pre) {
                    nc_k *= Kokkos::sqrt(Kokkos::max(Real(0.0), qc_k / qc_pre));
                }
            }

            // 1C. Rain Evaporation in Sub-Saturated Air
            if (qr_k > q_tiny && qc_k <= q_tiny) {
                Real es_l = p3_esat_liquid(T);
                Real qs_l = qsat_from_es(es_l, p_tot);
                if (qv_k < qs_l) {
                    Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
                    compute_rain_fallspeed(qr_k, nr_k, rho, d_r, vtr_m, vtr_n);
                    (void)vtr_m;
                    (void)vtr_n;
                    Real dv = Real(2.11e-5) * fast_pow_pos(T / t0_r, Real(1.94)) * (p0_r / p_tot);
                    Real ka = Real(2.43e-2) * (T / t0_r);
                    Real ab_l = Kokkos::max(Real(1.0),
                                            (lv_r * lv_r) / (ka * rv_r * T * T) +
                                            (rv_r * T) / (dv * Kokkos::max(Real(1.0), es_l)));
                    // Exact exponential-PSD rain evaporation integral (d_bar = Dv / 6^(1/3),
                    // Atlas-Ulbrich v(2.5/lambda), Sc^(1/3), Gamma(2.5)/Gamma(2) ventilation closure)
                    Real d_bar = d_r * Real(0.5503212);
                    Real rho_fac_e = Kokkos::sqrt(Real(1.225) / Kokkos::max(Real(0.05), rho));
                    Real v_25 = Kokkos::max(Real(0.0), Kokkos::min(Real(12.0),
                                    (Real(9.65) - Real(10.3) * p3_fast_exp(Real(-1500.0) * d_bar)) * rho_fac_e));
                    Real sc13 = Kokkos::cbrt((Real(1.7e-5) / rho) / dv);
                    Real re_25 = rho * v_25 * d_bar / Real(1.7e-5);
                    Real f_vent = Real(0.78) + Real(0.308) * sc13 * Real(1.215) * Kokkos::sqrt(Kokkos::max(Real(0.0), re_25));
                    Real sub_sat = (qs_l - qv_k) / Kokkos::max(Real(1.0e-8), qs_l);
                    Real evap_rate = Real(2.0) * static_cast<Real>(phys::pi_num) * nr_k * d_bar * f_vent * sub_sat / ab_l;
                    Real max_evap = (qs_l - qv_k) /
                                    (Real(1.0) + (lv_r * lv_r * qs_l) / (cp_r * rv_r * T * T));
                    Real dq_evap = Kokkos::min(qr_k, Kokkos::min(max_evap, evap_rate * dt_r));
                    Real frac_e = dq_evap / Kokkos::max(q_tiny, qr_k);
                    qr_k = Kokkos::max(Real(0.0), qr_k - dq_evap);
                    nr_k *= (Real(1.0) - frac_e);
                    qv_k += dq_evap;
                    th_tot -= (lv_r / (cp_r * pi_tot)) * dq_evap;
                    T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                }
            }

            // 1D. Exact 2-Iteration Cloud Water Saturation Adjustment + Twomey Activation
            Real qc_before_sat = qc_k;
            for (int iter = 0; iter < 2; ++iter) {
                Real es_l = p3_esat_liquid(T);
                Real qs_l = qsat_from_es(es_l, p_tot);
                Real dqs_dT = qs_l * lv_r / (rv_r * T * T);
                Real dq = (qv_k - qs_l) / (Real(1.0) + (lv_r / cp_r) * dqs_dT);
                if (dq < Real(0.0)) {
                    dq = Kokkos::max(-qc_k, dq);
                } else {
                    dq = Kokkos::min(qv_k, dq);
                }
                qv_k -= dq;
                qc_k += dq;
                th_tot += (lv_r / (cp_r * pi_tot)) * dq;
                T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
            }

            if (qc_k > q_tiny) {
                if (qc_k > qc_before_sat + q_tiny) {
                    nc_k = Kokkos::max(nc_k, n_act_twomey);
                } else if (qc_k < qc_before_sat && qc_before_sat > q_tiny) {
                    nc_k *= Kokkos::sqrt(qc_k / qc_before_sat);
                }
                Real nc_min = qc_k / Real(1.796e-10);
                Real nc_max = qc_k / Real(1.131e-13);
                nc_k = Kokkos::max(nc_min, Kokkos::min(nc_max, nc_k));
            } else {
                nc_k = Real(0.0);
            }

            const Real qv_w = Kokkos::max(Real(0.0), qv_k);
            const Real qc_w = Kokkos::max(Real(0.0), qc_k);
            const Real qr_w = Kokkos::max(Real(0.0), qr_k);
            col.thp(k) = th_tot - col.th_bar(k);
            col.qc(k)  = qc_w;
            col.nc(k)  = (qc_k > q_tiny) ? Kokkos::max(Real(0.0), nc_k) : Real(0.0);
            col.qr(k)  = qr_w;
            col.nr(k)  = (qr_k > q_tiny) ? Kokkos::max(Real(0.0), nr_k) : Real(0.0);
            const Real qc_st = static_cast<Real>(col.qc(k));
            const Real qr_st = static_cast<Real>(col.qr(k));
            Real dq_liq_bf = (qc_w - qc_st) + (qr_w - qr_st);
            Real dq_ice_bf = Real(0.0);
            if (qr_k > q_tiny) k_top_rain = k;
            if (record_pb) {
                if (qc_st > Real(0.0)) any_qc_pos = true;
                if ((qc_st + qr_st) > Real(1.0e-10)) {
                    any_liq_phase1 = true;
                    if (qc_st > Real(1.0e-10) || qr_k <= q_tiny) {
                        any_qc_gt = true;
                    }
                }
            }
            if (enable_ice) {
                col.qi(k)  = qi_k;
                col.qir(k) = qir_k;
                col.bir(k) = bir_k;
                col.ni(k)  = (qi_k > q_tiny) ? ni_k : Real(0.0);
                if constexpr (Enable3Mom) {
                    col.set_zi1(k, (qi_k > q_tiny) ? zi_k : Real(0.0));
                }
                dq_ice_bf += (qi_k - static_cast<Real>(col.qi(k)));
                if (qi_k > q_tiny) k_top_ice = k;
                if constexpr (Enable2Cat) {
                    col.set_ice2(k, qi2_k, qir2_k, bir2_k, (qi2_k > q_tiny) ? ni2_k : Real(0.0));
                    if constexpr (Enable3Mom) {
                        col.set_zi2(k, (qi2_k > q_tiny) ? zi2_k : Real(0.0));
                    }
                    dq_ice_bf += (qi2_k - col.get_qi2(k));
                    if (qi2_k > q_tiny) k_top_ice2 = k;
                }
            }
            Real dq_bf = dq_liq_bf + dq_ice_bf;
            if constexpr (sizeof(col.qi(0)) < sizeof(Real)) {
                if (qv_w + dq_bf < Real(0.0)) {
                    // Cold-tropopause BF16 closure guard: truncate only rounded-up condensate
                    // species so qv_w + dq_bf >= 0 holds identically (exact water & enthalpy closure).
                    Real qc_s = qc_st;
                    Real qr_s = qr_st;
                    if (qc_s > qc_w) {
                        qc_s = p3_bf16_trunc_float(qc_w);
                        col.qc(k) = qc_s;
                    }
                    if (qr_s > qr_w) {
                        qr_s = p3_bf16_trunc_float(qr_w);
                        col.qr(k) = qr_s;
                    }
                    dq_liq_bf = (qc_w - qc_s) + (qr_w - qr_s);
                    dq_ice_bf = Real(0.0);
                    if (enable_ice) {
                        Real qi_s = static_cast<Real>(col.qi(k));
                        if (qi_s > qi_k) {
                            qi_s = p3_bf16_trunc_float(qi_k);
                            col.qi(k) = qi_s;
                            if (static_cast<Real>(col.qir(k)) > qi_s) {
                                col.qir(k) = qi_s;
                                col.bir(k) = Kokkos::max(qi_s / Real(900.0),
                                                         Kokkos::min(qi_s / Real(50.0), static_cast<Real>(col.bir(k))));
                            }
                        }
                        dq_ice_bf += (qi_k - qi_s);
                        if constexpr (Enable2Cat) {
                            Real qi2_s = col.get_qi2(k);
                            if (qi2_s > qi2_k) {
                                qi2_s = p3_bf16_trunc_float(qi2_k);
                                const Real qir2_s = Kokkos::min(qi2_s, qir2_k);
                                const Real bir2_s = Kokkos::max(qir2_s / Real(900.0),
                                                                Kokkos::min(qir2_s / Real(50.0), bir2_k));
                                const Real ni2_s  = (qi2_s > q_tiny)
                                                        ? Kokkos::max(ni2_k, p3_ice_ni_min<true>(qi2_s, qir2_s, bir2_s))
                                                        : Real(0.0);
                                col.set_ice2(k, qi2_s, qir2_s, bir2_s, ni2_s);
                                if constexpr (Enable3Mom) {
                                    if (qi2_s <= q_tiny) col.set_zi2(k, Real(0.0));
                                }
                            }
                            dq_ice_bf += (qi2_k - qi2_s);
                        }
                    }
                    dq_bf = dq_liq_bf + dq_ice_bf;
                }
            }
            if (dq_bf != Real(0.0) && qv_w + dq_bf >= Real(0.0)) {
                col.qv(k) = qv_w + dq_bf;
                // Exact First-Law moist enthalpy closure for BFloat16 storage quantization (2M & 3M)
                col.thp(k) -= (lv_r * dq_liq_bf + ls_r * dq_ice_bf) / (cp_r * pi_tot);
            } else {
                col.qv(k) = qv_w;
            }
        }

        // Exact clear-sky early exit: if no level was active and nothing can sediment,
        // subsequent substeps are mathematically identical no-ops!
        const bool col_has_rain = (k_top_rain >= 0);
        const bool col_has_ice  = (k_top_ice >= 0);
        const bool col_has_ice2 = (k_top_ice2 >= 0);
        if (!col_any_active && !col_has_rain && !col_has_ice && !col_has_ice2) {
            pb_liq = false;
            pb_qi  = false;
            pb_qi2 = false;
            if constexpr (EnableSmoke) {
                const Real dt_rem = dt_r * static_cast<Real>(nsub - sub);
                p3_smoke_scav_and_dry_dep<Enable2Cat, false>(
                    col, buf, nz, dt_rem, f_land, enable_ice,
                    (out_phase_bits != nullptr) ? &pb_smoke : nullptr);
            }
            break;
        }

        // Narrow subsequent substep scans to the highest active/sedimenting level
        // (sedimentation only moves condensate downward, so dry levels above stay inactive).
        int k_top_max = (k_top_rain > k_top_ice) ? k_top_rain : k_top_ice;
        if (k_top_ice2 > k_top_max) k_top_max = k_top_ice2;
        k_scan_max = (k_top_active > k_top_max) ? k_top_active : k_top_max;

        // Phase 2: Exactly Mass-Conserving Top-Down Implicit Sedimentation with
        //          Decoupled Split (n_sed_rain, n_sed_ice, n_sed_ice2) Courant Substepping &
        //          P3-1 Zero-Stack n_sed == 1 Fast Path (n_sed > 1 in ECHO_NOINLINE helpers)
        if (!col_has_rain && !col_has_ice && !col_has_ice2) {
            if (record_pb) {
                pb_liq = any_liq_phase1;
                pb_qi  = false;
                pb_qi2 = false;
            }
            if constexpr (EnableSmoke) {
                p3_smoke_scav_and_dry_dep<Enable2Cat, false>(
                    col, buf, nz, dt_r, f_land, enable_ice,
                    record_pb ? &pb_smoke : nullptr);
            }
            continue;
        }

        if (record_pb) {
            pb_liq   = col_has_rain ? any_qc_gt : any_liq_phase1;
            pb_qi    = false;
            pb_qi2   = false;
            pb_smoke = false;
        }
        bool* p_liq   = record_pb ? &pb_liq : nullptr;
        bool* p_qi    = record_pb ? &pb_qi : nullptr;
        bool* p_qi2   = record_pb ? &pb_qi2 : nullptr;
        bool* p_smoke = record_pb ? &pb_smoke : nullptr;

        const uint32_t sed_step_sub = sed_step * static_cast<uint32_t>(nsub) + static_cast<uint32_t>(sub);
        p3_phase2_sedimentation<Enable2Cat, Enable3Mom, EnableSmoke>(
            col, buf, nz, k_top_rain, k_top_ice, k_top_ice2, k_metric_loaded,
            dt_r, dt_s, f_land, enable_ice, any_qc_pos,
            p_liq, p_qi, p_qi2, p_smoke, sed_step_sub);
    }

    if (out_phase_bits != nullptr) {
        uint8_t pb = 0u;
        if (pb_liq) pb |= static_cast<uint8_t>(1u);
        if (pb_qi)  pb |= static_cast<uint8_t>(2u);
        if constexpr (Enable2Cat) {
            if (pb_qi2) pb |= static_cast<uint8_t>(4u);
        } else {
            (void)pb_qi2;
        }
        if constexpr (EnableSmoke) {
            if (pb_smoke) pb |= static_cast<uint8_t>(8u);
        } else {
            (void)pb_smoke;
        }
        *out_phase_bits = pb;
    }
}

// Backward-compatible default entry point (P3-1 zero-stack buffer-free sedimentation sweep ->
// 0 B local sed arrays and 100% ColumnAccessor SROA on SM90; lean 512 B smoke flux buffer
// allocated inline ONLY when EnableSmoke == true).
// Optional out_phase_bits records post-P3 active phases in registers:
//   bit 1u: qc + qr > 1e-10,  bit 2u: qi > 1e-10,  bit 4u: qi2 > 1e-10,  bit 8u: q_smoke > 1e-10.
template <bool Enable2Cat = false, bool Enable3Mom = false, bool EnableSmoke = false, typename ColumnAccessor>
ECHO_INLINE void step_p3_column(ColumnAccessor& col, int nz, double dt,
                                bool enable_ice, Real nc0, int n_substeps = 1,
                                bool smoke_ccn_feedback = false,
                                uint8_t* out_phase_bits = nullptr,
                                uint32_t sed_step = 0u) {
    if constexpr (EnableSmoke) {
        LocalP3SmokeFluxBuf buf;
        step_p3_column_impl<Enable2Cat, Enable3Mom, true>(
            col, buf, nz, dt, enable_ice, nc0, n_substeps, smoke_ccn_feedback, out_phase_bits, sed_step);
    } else {
        NoLocalSedBuf buf;
        step_p3_column_impl<Enable2Cat, Enable3Mom, false>(
            col, buf, nz, dt, enable_ice, nc0, n_substeps, false, out_phase_bits, sed_step);
    }
}

// TeamPolicy / GPU shared-memory entry point (0 B thread-local spill; caller provides
// stride * P3_SED_SMEM_FLOATS_PER_THREAD floats of warp-strided shared memory).
template <bool Enable2Cat = false, typename ColumnAccessor>
ECHO_INLINE void step_p3_column_smem(ColumnAccessor& col, Real* smem_base, int tid, int stride,
                                     int nz, double dt, bool enable_ice,
                                     Real nc0, int n_substeps = 1,
                                     uint8_t* out_phase_bits = nullptr,
                                     uint32_t sed_step = 0u) {
    SmemP3SedBuf buf{smem_base, tid, stride};
    step_p3_column_impl<Enable2Cat, false, false>(
        col, buf, nz, dt, enable_ice, nc0, n_substeps, false, out_phase_bits, sed_step);
}

}  // namespace echo::microphysics
