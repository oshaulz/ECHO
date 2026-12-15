#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include <string>

namespace echo::io {

struct Diagnostics {
    double max_abs_w = 0.0;
    double max_abs_u = 0.0;
    double min_theta_p = 0.0;
    double max_theta_p = 0.0;
    double max_qc = 0.0;
    double max_qr = 0.0;
    double max_qi = 0.0;
    double total_water_mass = 0.0;   // Integrated column + domain water mass [kg]
    double total_precip_mass = 0.0;  // Integrated surface accumulated precip [kg]
};

// Compute global diagnostics directly on device using Kokkos parallel_reduce (single member e)
Diagnostics compute_diagnostics(const Grid& grid, const ReferenceState& ref,
                                const State& state, int member = 0);

// Write a 3D snapshot (theta_p, w, u, qv, qc, qr, qi, precip) to NetCDF4 (if enabled)
bool write_netcdf_snapshot(const std::string& path, const Grid& grid,
                           const State& state, double sim_time_s, int member = 0);

}  // namespace echo::io
