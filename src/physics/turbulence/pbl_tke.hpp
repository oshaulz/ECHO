#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"

namespace echo::turbulence {

// Scale-aware 1.5-order prognostic TKE Planetary Boundary Layer (PBL) / LES closure:
//  - Diagnoses PBL height h_PBL via bulk Richardson / TKE criteria
//  - Evolves prognostic TKE (shear production, buoyancy production/dissipation, vertical diffusion)
//  - Nonlocal convective counter-gradient flux (Troen-Mahrt / Holtslag-Boville) for unstable PBLs
//  - Unconditionally stable per-column implicit tridiagonal vertical mixing of theta_p, qv, qc, u, v
//    directly coupled to SurfaceState fluxes (hfx, lhfx, taux, tauy)
void step_pbl_tke(const Grid& grid, const ReferenceState& ref,
                  const ModelConfig& mcfg, State& state, double dt);

}  // namespace echo::turbulence
