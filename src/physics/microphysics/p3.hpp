#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"

namespace echo::ensemble {
struct SPPFields;
}  // namespace echo::ensemble

namespace echo::microphysics {

// Saturation vapor pressure over liquid water [Pa] (Bolton 1980, accurate to <0.1% on [-40C, +40C])
ECHO_INLINE Real esat_liquid(Real T) {
    Real Tc = Kokkos::max(Real(-80.0), Kokkos::min(Real(60.0), T - static_cast<Real>(phys::T0)));
    return Real(611.2) * Kokkos::exp(Real(17.67) * Tc / (Tc + Real(243.5)));
}

// Saturation vapor pressure over ice [Pa] (Murray 1967 / Tetens ice formulation)
ECHO_INLINE Real esat_ice(Real T) {
    Real Tc = Kokkos::max(Real(-100.0), Kokkos::min(Real(0.0), T - static_cast<Real>(phys::T0)));
    return Real(611.2) * Kokkos::exp(Real(21.8745584) * Tc / (Tc + Real(265.49)));
}

// Saturation mixing ratio q_sat [kg kg^-1] given saturation vapor pressure es [Pa] and total p [Pa]
ECHO_INLINE Real qsat_from_es(Real es, Real p) {
    Real denom = Kokkos::max(Real(100.0), p - es);
    return static_cast<Real>(phys::eps_v) * es / denom;
}

// Custom GPU-native Morrison & Milbrandt (2015) / Milbrandt et al. (2021) P3 Microphysics kernel:
//  - Single or 2-category ice with 4 predicted moments (qi, qir, bir, ni) + optional W3.3A
//    3-moment 6th-moment reflectivity (zi1, zi2 [m^6 kg^-1]) predicting dynamic Gamma shape mu_i
//  - 2-moment rain (qr, nr) + 2-moment Twomey cloud water (qc, nc) + vapor (qv)
//  - Optional W3.3B wildfire smoke wet scavenging (in-cloud + below-cloud rain/snow washout),
//    surface dry deposition, and bounded concave Twomey CCN coupling (<= 1.5e9 kg^-1)
//  - Exact cloud saturation adjustment, Khairoutdinov-Kogan warm rain, Cooper/Bigg nucleation,
//    Wegener-Bergeron-Findeisen deposition, Cober-List riming, Hallett-Mossop rime splintering,
//    rain-ice collection, ice aggregation, melting, and unconditionally stable mass-conserving
//    implicit top-down sedimentation.
//  - Optional W4.2 SPP multipliers (spp_p3_rime, spp_p3_auto) apply with 0-ULP identity when spp == nullptr
void step_p3(const Grid& grid, const ReferenceState& ref,
             const ModelConfig& mcfg, State& state, double dt,
             const ensemble::SPPFields* spp = nullptr);

}  // namespace echo::microphysics
