#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_da.hpp"
#include "dynamics/ffsl/ffsl_helmholtz_3d.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"
#include "ensemble/stochastic.hpp"
#include "io/abi_radiance_op.hpp"
#include "io/cloud_soil_da.hpp"
#include "io/ensemble_products.hpp"
#include "io/radar_p3_inverse.hpp"
#include "io/real_case_io.hpp"
#include "io/satellite_ops.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/microphysics/p3.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
#include <netcdf.h>
#endif

namespace echo_test_io {

inline int g_fails = 0;

inline void check(bool cond, const std::string& msg) {
    if (cond) {
        std::cout << "[PASS] " << msg << "\n";
    } else {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_fails;
    }
}

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
void run_real_case_io_var3d_tests(const echo::GridConfig& cfg,
                                  const echo::Grid* grid,
                                  const std::string& radar_nc);
void run_real_case_io_radar_varbc_tests(const echo::GridConfig& cfg,
                                        const echo::Grid* grid);
void run_real_case_io_multiscale_tests();
#endif

}  // namespace echo_test_io
