#pragma once

#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_da.hpp"
#include "io/dual_res_envar.hpp"
#include "io/cloud_soil_da.hpp"
#include "io/real_case_io.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
#include <netcdf.h>
#endif

namespace echo_test_envar {


inline int g_pass = 0;
inline int g_fail = 0;

inline void check_cond(bool ok, const std::string& label, const std::string& detail = "") {
    if (ok) {
        ++g_pass;
        std::cout << "  [PASS] " << label;
        if (!detail.empty()) std::cout << " (" << detail << ")";
        std::cout << "\n";
    } else {
        ++g_fail;
        std::cerr << "  [FAIL] " << label;
        if (!detail.empty()) std::cerr << " (" << detail << ")";
        std::cerr << "\n";
    }
}

inline std::string fmt_sci(double x) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(3) << x;
    return oss.str();
}

inline std::string fmt_fix(double x, int prec = 3) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << x;
    return oss.str();
}

inline echo::View1D<double> make_z_levels(int nz, double z_top = 12000.0) {
    echo::View1D<double> z("test.z", nz);
    auto hz = Kokkos::create_mirror_view(z);
    for (int k = 0; k < nz; ++k) {
        const double frac = (nz > 1) ? (static_cast<double>(k) / static_cast<double>(nz - 1)) : 0.0;
        // Slightly stretched vertical grid (denser in PBL)
        hz(k) = z_top * (0.45 * frac + 0.55 * frac * frac);
    }
    Kokkos::deep_copy(z, hz);
    return z;
}

template <typename ViewT>
double view_dot(const ViewT& a, const ViewT& b) {
    auto ha = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, a);
    auto hb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b);
    const size_t n = ha.size();
    const auto* pa = ha.data();
    const auto* pb = hb.data();
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(pa[i]) * static_cast<double>(pb[i]);
    return s;
}

// Portable deterministic standard normal (Box-Muller over ISO std::mt19937_64)
// so libc++ (macOS) and libstdc++ (Linux/CUDA) generate identical ensembles.
struct PortableNormal {
    bool has_spare = false;
    double spare = 0.0;
    double operator()(std::mt19937_64& rng) {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        constexpr double kInv2p53 = 1.0 / 9007199254740992.0;  // 2^-53
        const double u1 = std::max(1.0e-15, (static_cast<double>(rng() >> 11) + 0.5) * kInv2p53);
        const double u2 = (static_cast<double>(rng() >> 11) + 0.5) * kInv2p53;
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double th = 2.0 * 3.14159265358979323846 * u2;
        spare = r * std::sin(th);
        has_spare = true;
        return r * std::cos(th);
    }
};

template <typename ViewT>
void fill_random_view(const ViewT& v, uint64_t seed) {
    auto h = Kokkos::create_mirror_view(v);
    std::mt19937_64 rng(seed);
    PortableNormal nd;
    const size_t n = h.size();
    auto* p = h.data();
    for (size_t i = 0; i < n; ++i) {
        p[i] = static_cast<typename ViewT::value_type>(nd(rng));
    }
    Kokkos::deep_copy(v, h);
}

// ============================================================================
// Test 1: Exact H100 VRAM Budget Verification
// ============================================================================

void test_v540_bucket3_da_fixes();
void test_v541_bucket1_da_fixes();
void test_da_balance_khyd_and_stepper_variance();
void test_da_speed_cache_batched_dualres_and_lmp_rpcg();
void test_4d_dualres_streaming_and_adjoint();
void test_nocturnal_hq_decoupling_and_pbl_qcap();

}  // namespace echo_test_envar
