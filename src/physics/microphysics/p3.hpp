#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"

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

// Custom GPU-native Morrison & Milbrandt (2015) P3 Microphysics kernel:
//  - Single ice category with 4 predicted moments: total ice mass (qi), rime mass (qir),
//    rime volume (bir), and total ice number (ni) -> continuous snow/rimed-snow/graupel/hail
//  - 2-moment rain (qr, nr) + 1-moment cloud water (qc) + vapor (qv)
//  - Exact cloud saturation adjustment, Khairoutdinov-Kogan warm rain, Cooper/Bigg nucleation,
//    Wegener-Bergeron-Findeisen deposition, Cober-List riming, Hallett-Mossop rime splintering,
//    rain-ice collection, ice aggregation, melting, and unconditionally stable mass-conserving
//    implicit top-down sedimentation.
void step_p3(const Grid& grid, const ReferenceState& ref,
             const ModelConfig& mcfg, State& state, double dt);

}  // namespace echo::microphysics
