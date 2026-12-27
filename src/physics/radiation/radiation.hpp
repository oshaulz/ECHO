#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"

namespace echo::radiation {

// Custom GPU-native 2-stream multi-band Shortwave + Longwave Radiative Transfer solver:
//  - Exact solar zenith angle from (lat, lon, day_of_year, utc_seconds)
//  - 2-band Shortwave (UV/Vis + Near-IR) with Rayleigh scattering, O3/H2O absorption,
//    delta-Eddington cloud scattering, and tiled water/ice/snow/land surface albedo
//  - 3-band Longwave (Window, H2O, CO2) with diffusivity factor 1.66, pressure-broadened
//    gas optics, and P3 cloud liquid + predicted-size/density ice optical depths
//  - Updates state.rad_dth_dt [K s^-1] and surface fluxes (sw_down, sw_net, lw_down, lw_net)
void compute_radiation(const Grid& grid, const ReferenceState& ref,
                       const ModelConfig& mcfg, State& state, double sim_time_s,
                       const View4D<StorageReal>* q_smoke = nullptr,
                       bool enable_smoke_rad = false);

// Apply cached radiative heating tendency rad_dth_dt to state.theta_p over timestep dt
void apply_radiation_tendency(const Grid& grid, const ModelConfig& mcfg,
                              State& state, double dt);

// v5.3.8 NCH-R2: Stateless per-step solar cosine-zenith rescaling of cached surface sw_down/sw_net
// from prev_utc_s to cur_utc_s (zeros SW cleanly after sunset mu_cur <= 0; zero global static state).
void rescale_sw_zenith(const Grid& grid, const ModelConfig& mcfg,
                       State& state, double prev_utc_s, double cur_utc_s);

}  // namespace echo::radiation
