#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"

namespace echo::surface {

// Revised Monin-Obukhov Similarity Theory (Jimenez et al. 2012) + Fractional Water/Ice/Land Tiling
// + 4-layer implicit soil thermal column + 1-layer snowpack + 2m/10m MOST diagnostics.
// Computes surface fluxes (hfx, lhfx, ustar, taux, tauy), updates soil/ice/snow skin temperatures,
// and diagnoses (t2m, q2m, u10m, v10m) for SWOB-ML & lake-buoy LETKF assimilation.
void step_surface(const Grid& grid, const ReferenceState& ref,
                  const ModelConfig& mcfg, State& state, double dt);

}  // namespace echo::surface
