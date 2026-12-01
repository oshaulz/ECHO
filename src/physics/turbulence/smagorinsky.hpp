#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"

namespace echo::turbulence {

// Knievel et al. (2007) / WRF diff_6th_opt=2 monotonic 5th-order face flux at face i+1/2.
// Strictly down-gradient: zeroed whenever up-gradient (flux * (q_{i+1} - q_i) <= 0),
// ensuring exact conservation and monotonicity without damping resolved >= 6*dx features.
ECHO_INLINE Real diff_6th_monotonic_flux(Real qm2, Real qm1, Real q0,
                                         Real qp1, Real qp2, Real qp3) {
    Real flux = (qp3 - qm2) - Real(5.0) * (qp2 - qm1) + Real(10.0) * (qp1 - q0);
    Real dq   = qp1 - q0;
    return (flux * dq > Real(0.0)) ? flux : Real(0.0);
}

// 1D 6th-order monotonic filter increment (Knievel et al. 2007):
//   q_new = q0 + diff_6th_monotonic(qm3, qm2, qm1, q0, qp1, qp2, qp3, factor)
// where factor in [0, 0.25] is the 2*dx damping fraction per step (e.g. WRF 0.12 -> 12% per step;
// 6*dx waves are damped by only factor / 64 = 0.19%!).
ECHO_INLINE Real diff_6th_monotonic(Real qm3, Real qm2, Real qm1, Real q0,
                                    Real qp1, Real qp2, Real qp3, Real factor) {
    Real fp = diff_6th_monotonic_flux(qm2, qm1, q0, qp1, qp2, qp3);
    Real fm = diff_6th_monotonic_flux(qm3, qm2, qm1, q0, qp1, qp2);
    return (factor * Real(1.0 / 64.0)) * (fp - fm);
}

// 2D 6th-order monotonic filter increment (sum of x and y conservative monotonic 6th-order fluxes;
// use factor <= 0.125 in 2D for strict monotonicity).
ECHO_INLINE Real diff_6th_monotonic(Real qxm3, Real qxm2, Real qxm1, Real q0,
                                    Real qxp1, Real qxp2, Real qxp3,
                                    Real qym3, Real qym2, Real qym1,
                                    Real qyp1, Real qyp2, Real qyp3, Real factor) {
    return diff_6th_monotonic(qxm3, qxm2, qxm1, q0, qxp1, qxp2, qxp3, factor) +
           diff_6th_monotonic(qym3, qym2, qym1, q0, qyp1, qyp2, qyp3, factor);
}

// Computes Smagorinsky-Lilly eddy viscosity Km and diffusivity Kh (recomputed only when
// recompute_eddy_visc == true, i.e., once per RK3 macro-step) and adds diffusive tendencies
// into DycoreWorkspace:
//   - Full 3D Smagorinsky-Lilly when PBL TKE is disabled (do_vert == true)
//   - Decoupled 2D horizontal Smagorinsky (WRF km_opt=4) when PBL TKE handles vertical (do_vert == false)
void add_smagorinsky_tendencies(const Grid& grid, const ReferenceState& ref,
                                const ModelConfig& mcfg, State& state, DycoreWorkspace& ws,
                                bool recompute_eddy_visc = true);

}  // namespace echo::turbulence
