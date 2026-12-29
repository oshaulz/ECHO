#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"

namespace echo::ensemble {
struct SPPFields;
}  // namespace echo::ensemble

namespace echo::surface {

// Revised Monin-Obukhov Similarity Theory (Jimenez et al. 2012) + Fractional Water/Ice/Land Tiling
// + 4-layer implicit soil + 2-layer prognostic snowpack + 2-source vegetation canopy +
// FLake-lite 1D lake column + single-layer urban canopy + 2m/10m MOST diagnostics.
// Computes surface fluxes (hfx, lhfx, ustar, taux, tauy), updates soil/ice/snow/canopy/lake states,
// and diagnoses (t2m, q2m, u10m, v10m) for SWOB-ML & lake-buoy LETKF assimilation.
// Optional W4.2 SPP multipliers (spp_r_skin, spp_z0) apply with 0-ULP identity when spp == nullptr.
void step_surface(const Grid& grid, const ReferenceState& ref,
                  const ModelConfig& mcfg, State& state, double dt,
                  const ensemble::SPPFields* spp = nullptr);

// Refresh 2 m (t2m, q2m) and 10 m (u10m, v10m) MOST diagnostics from the current lowest-level
// atmosphere and skin/soil/ice state (after PBL, radiation, microphysics, and Davies LBC).
void refresh_surface_diagnostics(const Grid& grid, const ReferenceState& ref,
                                 const ModelConfig& mcfg, State& state);

}  // namespace echo::surface
