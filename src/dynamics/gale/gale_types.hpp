#pragma once

#include "core/types.hpp"

#include <cstdint>
#include <cstring>

namespace echo::gale {

// Canonical ECHO-GALE tile, padded-shear, Chebyshev halo, and vertical slab constants
inline constexpr int TILE_N    = 16;   // Axis-aligned 16x16 physical FV square tile
inline constexpr int PAD_N     = 32;   // Padded 16x32 lossless integer-shear tile extent
inline constexpr int HALO_CHEB = 6;    // 6-cell halo for 6-sweep fused-SRAM local Chebyshev
inline constexpr int N_SLABS   = 3;    // 3 dynamically decoupled vertical slabs (PBL, trop, strat)
inline constexpr int MAX_NZ    = 128;  // Static register-buffer ceiling for on-the-fly column Cholesky
inline constexpr int FFSL_TRANS_TILE = 32;  // 32x32 SRAM transpose tile for dual-coalesced LayoutRight <-> GaleLayout
inline constexpr int FFSL_TRANS_PAD  = 33;  // +1 padding eliminates 32-way CUDA shared-memory bank conflicts

// Canonical runtime configuration (defined in core/types.hpp to avoid circular includes)
using ::echo::GaleSettings;

// Warp-coalesced 3D view layout for GALE's (ny, nx, nz) column arrays:
//   - On GPU (CUDA/HIP/SYCL): LayoutLeft places dim 0 (j) at stride-1 so adjacent threads in
//     (ny, nx) column/tridiagonal kernels & (ny, nx, nz) 3D kernels achieve 100% 128-byte
//     coalesced HBM3 access (vs strided LayoutRight across nz).
//   - On CPU (OpenMP/Serial): LayoutRight keeps dim 2 (k) at stride-1 in L1 cache.
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
using GaleLayout = Kokkos::LayoutLeft;
using GalePolicy2D = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>;
using GalePolicy3D = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>;
#else
using GaleLayout = Kokkos::LayoutRight;
using GalePolicy2D = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>;
using GalePolicy3D = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>>;
#endif

template <typename T = Real>
using GaleView3D = Kokkos::View<T***, GaleLayout, MemSpace>;

inline GalePolicy2D make_gale_policy_2d(int ny, int nx) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    return GalePolicy2D({0, 0}, {ny, nx}, {32, 4});
#else
    return GalePolicy2D({0, 0}, {ny, nx});
#endif
}

inline GalePolicy3D make_gale_policy_3d(int ny, int nx, int nz, int k0 = 0) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    return GalePolicy3D({0, 0, k0}, {ny, nx, nz}, {32, 4, 1});
#else
    return GalePolicy3D({0, 0, k0}, {ny, nx, nz});
#endif
}

inline GalePolicy3D make_gale_policy_3d_range(int j0, int j1, int i0, int i1, int k0, int k1) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    return GalePolicy3D({j0, i0, k0}, {j1, i1, k1}, {32, 4, 1});
#else
    return GalePolicy3D({j0, i0, k0}, {j1, i1, k1});
#endif
}

// Dual-coalesced {8, 16} policies for kernels touching BOTH i-stride-1 State/Grid/Ref/rho_dry
// views AND j-stride-1 GaleView3D views: every 8x16 block hits exact 32-byte HBM3 sectors
// in both directions simultaneously via H100's shared L1 cache!
using GaleMixedPolicy2D = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;
using GaleMixedPolicy3D = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;

inline GaleMixedPolicy2D make_gale_mixed_policy_2d(int ny, int nx) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    return GaleMixedPolicy2D({0, 0}, {ny, nx}, {8, 16});
#else
    return GaleMixedPolicy2D({0, 0}, {ny, nx});
#endif
}

inline GaleMixedPolicy3D make_gale_mixed_policy_3d(int ny, int nx, int nz, int k0 = 0) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    return GaleMixedPolicy3D({0, 0, k0}, {ny, nx, nz}, {8, 16, 1});
#else
    return GaleMixedPolicy3D({0, 0, k0}, {ny, nx, nz});
#endif
}

// TeamPolicy for bank-free 32x33 SRAM transpose kernels bridging i-stride-1 LayoutRight (State/rdry)
// and j-stride-1 GaleLayout views with 100% 128-byte coalesced HBM3 access in BOTH directions.
// Note: uses Kokkos::AUTO on CPU OpenMP/Serial even under ECHO_FORCE_GPU_LAYOUT!
inline Kokkos::TeamPolicy<ExecSpace> make_gale_trans_team_policy(int n_teams, size_t scratch_bytes) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    Kokkos::TeamPolicy<ExecSpace> policy(n_teams, 256);
#else
    Kokkos::TeamPolicy<ExecSpace> policy(n_teams, Kokkos::AUTO);
#endif
    if (scratch_bytes > 0) {
        policy.set_scratch_size(0, Kokkos::PerTeam(scratch_bytes + 512u));
    }
    return policy;
}

// Portable IEEE-754 binary16 (FP16: 1 sign, 5 exponent, 10 mantissa bits) for materialized
// per-mode scaled local Chebyshev RHS storage (0.74 GB on 491.5M-cell continental grid).
struct Float16 {
    uint16_t bits = 0;

    Float16() = default;

    ECHO_INLINE explicit Float16(float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        const uint32_t sign = (u >> 16) & 0x8000u;
        const uint32_t exp  = (u >> 23) & 0xffu;
        const uint32_t mant = u & 0x007fffffu;

        if (exp == 0xffu) {
            // NaN or Inf
            const uint16_t payload = (mant != 0u) ? static_cast<uint16_t>((mant >> 13) | 0x0200u) : 0u;
            bits = static_cast<uint16_t>(sign | 0x7c00u | payload);
            return;
        }

        const int exp_unbiased = static_cast<int>(exp) - 127;
        const int exp_half = exp_unbiased + 15;

        if (exp_half >= 31) {
            // Overflow -> max finite half (clamp to avoid Inf in scaled modal storage)
            bits = static_cast<uint16_t>(sign | 0x7bffu);
            return;
        }
        if (exp_half <= 0) {
            // Subnormal or underflow to zero
            if (exp_half < -10) {
                bits = static_cast<uint16_t>(sign);
                return;
            }
            const uint32_t m_full = mant | 0x00800000u;
            const int shift = 14 - exp_half;  // in [14, 24]
            const uint32_t half_lsb = (m_full >> shift) & 1u;
            const uint32_t round_bias = (1u << (shift - 1)) - 1u + half_lsb;
            const uint32_t m_half = (m_full + round_bias) >> shift;
            bits = static_cast<uint16_t>(sign | m_half);
            return;
        }

        // Normal IEEE-754 half with round-to-nearest-even
        const uint32_t lsb = (mant >> 13) & 1u;
        const uint32_t round_bias = 0x00000fffu + lsb;
        const uint32_t m_rounded = mant + round_bias;
        if (m_rounded & 0x00800000u) {
            const int exp_inc = exp_half + 1;
            if (exp_inc >= 31) {
                bits = static_cast<uint16_t>(sign | 0x7bffu);
            } else {
                bits = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp_inc) << 10));
            }
        } else {
            bits = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp_half) << 10) | (m_rounded >> 13));
        }
    }

    ECHO_INLINE explicit Float16(double d) : Float16(static_cast<float>(d)) {}

    ECHO_INLINE operator float() const {
        const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;
        const uint32_t exp  = (static_cast<uint32_t>(bits) >> 10) & 0x1fu;
        const uint32_t mant = static_cast<uint32_t>(bits) & 0x03ffu;

        uint32_t out = 0;
        if (exp == 0u) {
            if (mant == 0u) {
                out = sign;
            } else {
                // Subnormal -> normalize
                uint32_t m = mant;
                int e = -14;
                while ((m & 0x0400u) == 0u) {
                    m <<= 1;
                    --e;
                }
                m &= 0x03ffu;
                out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
            }
        } else if (exp == 31u) {
            out = sign | 0x7f800000u | (mant << 13);
        } else {
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }

        float f = 0.0f;
        std::memcpy(&f, &out, sizeof(f));
        return f;
    }
};
static_assert(sizeof(Float16) == 2, "echo::gale::Float16 must be exactly 2 bytes");

}  // namespace echo::gale
