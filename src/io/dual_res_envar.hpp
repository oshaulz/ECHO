#pragma once

// ============================================================================
// Wave 5.2 — Dual-Resolution Flow-Dependent Hybrid B_ens on a Single 80 GB H100
//
// Header-only pure C++20 / Kokkos GPU operator:
//   - Stores & localizes ensemble perturbations on a coarse nested grid
//     (stride S = 5 or 6, e.g. 10-12 km = 640x512x60 or 534x427x60, M = 24
//     members in StorageReal/BF16 -> < 3.7 GiB total VRAM for 5 control vars
//     T/theta, qv, u, v (3D) + Psfc (2D), leaving full headroom alongside a
//     ~73 GiB 2 km Continental NA deterministic state on a single 80 GB H100!).
//   - Exact zero-atomic gather-by-coarse-cell bilinear prolongation P and its
//     EXACT discrete adjoint restriction P^T (<P x_c, y_f> == <x_c, P^T y_f>
//     to < 1e-12), with optional coastline & topographic elevation-barrier awareness.
//   - Coarse-grid Schur Gaspari-Cohn-matched recursive filter L_c^{1/2} and
//     exact adjoint L_c^{1/2 T} (zero per-thread stack spill; precomputed
//     symmetric Thomas factors; 25x-36x fewer cells than 2 km).
//   - Full Dual-Res control transform:
//       U_e_dual(v_ens) = P( sum_{m=0}^{M-1} x'_m o (L_c^{1/2} v_m) )
//     where x'_m = infl * (x_m - mean(x)) / sqrt(M - 1), plus exact adjoint
//     U_e_dual^T(g_f) and ultra-low-VRAM member-streamed B_ens_dual = U_e_dual U_e_dual^T
//     that plugs directly into ECHO's Gratton-Tshimanga RPCG solver with ZERO
//     changes to the RPCG math!
//   - CoarseEnsembleStepper & GEPS NetCDF loader helper for in-process coarse
//     flow-dependent perturbation generation/advection or external GEPS ingest.
// ============================================================================

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "ensemble/letkf.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
#include <netcdf.h>
#endif

namespace echo::da {

// 3D control variable slot indices for DualResFieldSet / DualResEnVarOp
// (5th control variable is 2D surface pressure Psfc / surface Exner pi_sfc).
enum DualResVar3D : int {
    kVarT      = 0,  // Temperature T [K] or potential temperature theta_p [K]
    kVarQv     = 1,  // Water vapor mixing ratio qv [kg kg^-1]
    kVarU      = 2,  // Zonal wind u [m s^-1]
    kVarV      = 3,  // Meridional wind v [m s^-1]
    kNumVars3D = 4
};

namespace detail {

using DualResPolicy2D = Kokkos::MDRangePolicy<
    ExecSpace,
    Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;

inline DualResPolicy2D make_dualres_policy_2d(int n0, int n1) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int t0 = (n0 < 4) ? ((n0 > 0) ? n0 : 1) : 4;
    const int t1 = (n1 < 32) ? ((n1 > 0) ? n1 : 1) : 32;
    return DualResPolicy2D({0, 0}, {n0, n1}, {t0, t1});
#else
    return DualResPolicy2D({0, 0}, {n0, n1});
#endif
}

inline Policy3DRight make_dualres_policy_3d(int n0, int n1, int n2) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int t1 = (n1 < 4) ? ((n1 > 0) ? n1 : 1) : 4;
    const int t2 = (n2 < 32) ? ((n2 > 0) ? n2 : 1) : 32;
    return Policy3DRight({0, 0, 0}, {n0, n1, n2}, {1, t1, t2});
#else
    return Policy3DRight({0, 0, 0}, {n0, n1, n2});
#endif
}

// Deterministic SplitMix64 hash -> uniform (0, 1) & Box-Muller N(0, 1) on device
ECHO_INLINE uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

ECHO_INLINE double hash_randn(uint64_t seed, int m, int k, int j, int i, int salt) {
    const uint64_t h0 = splitmix64(
        seed ^ (static_cast<uint64_t>(m + 1) * 0x9e3779b97f4a7c15ULL) ^
        (static_cast<uint64_t>(k + 17) * 0xbf58476d1ce4e5b9ULL) ^
        (static_cast<uint64_t>(j + 31) * 0x94d049bb133111ebULL) ^
        (static_cast<uint64_t>(i + 53) * 0x2545f4914f6cdd1dULL) ^
        (static_cast<uint64_t>(salt + 97) * 0x517cc1b727220a95ULL));
    const uint64_t h1 = splitmix64(h0 ^ 0xd1b54a32d192ed03ULL);
    const double u1 = Kokkos::max(1.0e-12, static_cast<double>((h0 >> 11) + 1ULL) * (1.0 / 9007199254740993.0));
    const double u2 = static_cast<double>(h1 >> 11) * (1.0 / 9007199254740992.0);
    return Kokkos::sqrt(-2.0 * Kokkos::log(u1)) * Kokkos::cos(2.0 * phys::pi_num * u2);
}

// 1D fine-to-coarse bilinear index & weight mapping (monotone in idx_f!)
ECHO_INLINE void fine_to_coarse_1d(int idx_f, int n_f, int n_c,
                                   int& c0, int& c1, double& w) {
    if (n_c <= 1 || n_f <= 0) {
        c0 = 0;
        c1 = 0;
        w  = 0.0;
        return;
    }
    double pos = (static_cast<double>(idx_f) + 0.5) *
                 (static_cast<double>(n_c) / static_cast<double>(n_f)) - 0.5;
    pos = Kokkos::max(0.0, Kokkos::min(static_cast<double>(n_c - 1), pos));
    int i0 = static_cast<int>(Kokkos::floor(pos));
    if (i0 >= n_c - 1) i0 = n_c - 2;
    if (i0 < 0) i0 = 0;
    c0 = i0;
    c1 = i0 + 1;
    w  = Kokkos::max(0.0, Kokkos::min(1.0, pos - static_cast<double>(i0)));
}

struct ProlongStencil {
    int jc[4];
    int ic[4];
    double w[4];
};

// Device-inline 2D bilinear sampler for 4D View(comp_or_m, k, j, i)
template <typename View4DT>
ECHO_INLINE double sample_bilin_4d(const View4DT& f, int idx0, int k,
                                   int j0, int j1, int i0, int i1,
                                   double wy, double wx) {
    const double v00 = static_cast<double>(f(idx0, k, j0, i0));
    const double v01 = static_cast<double>(f(idx0, k, j0, i1));
    const double v10 = static_cast<double>(f(idx0, k, j1, i0));
    const double v11 = static_cast<double>(f(idx0, k, j1, i1));
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) +
           wy * ((1.0 - wx) * v10 + wx * v11);
}

// Shared device-inline prolongation stencil used by BOTH P and exact adjoint P^T!
template <typename MaskView, typename TopoView>
ECHO_INLINE ProlongStencil eval_prolong_stencil(
    int jf, int if_, int ny_f, int nx_f, int ny_c, int nx_c,
    bool use_coast, bool use_terrain, double inv_dh2,
    const MaskView& lm_f, const MaskView& lm_c,
    const TopoView& ht_f, const TopoView& ht_c) {

    int j0 = 0, j1 = 0, i0 = 0, i1 = 0;
    double wy = 0.0, wx = 0.0;
    fine_to_coarse_1d(jf, ny_f, ny_c, j0, j1, wy);
    fine_to_coarse_1d(if_, nx_f, nx_c, i0, i1, wx);

    ProlongStencil st;
    st.jc[0] = j0; st.ic[0] = i0; st.w[0] = (1.0 - wy) * (1.0 - wx);
    st.jc[1] = j0; st.ic[1] = i1; st.w[1] = (1.0 - wy) * wx;
    st.jc[2] = j1; st.ic[2] = i0; st.w[2] = wy * (1.0 - wx);
    st.jc[3] = j1; st.ic[3] = i1; st.w[3] = wy * wx;

    if (use_coast || use_terrain) {
        const bool lf  = use_coast ? (static_cast<double>(lm_f(jf, if_)) > 0.5) : false;
        const double hf = use_terrain ? static_cast<double>(ht_f(jf, if_)) : 0.0;
        double wm[4] = {0.0, 0.0, 0.0, 0.0};
        double wsum  = 0.0;
        for (int c = 0; c < 4; ++c) {
            double mod = 1.0;
            if (use_coast) {
                const bool lc = (static_cast<double>(lm_c(st.jc[c], st.ic[c])) > 0.5);
                if (lc != lf) mod = 0.0;
            }
            if (use_terrain && mod > 0.0) {
                const double dh = hf - static_cast<double>(ht_c(st.jc[c], st.ic[c]));
                mod *= Kokkos::exp(-dh * dh * inv_dh2);
            }
            wm[c] = st.w[c] * mod;
            wsum += wm[c];
        }
        if (wsum > 1.0e-12) {
            const double inv_sum = 1.0 / wsum;
            for (int c = 0; c < 4; ++c) st.w[c] = wm[c] * inv_sum;
        } else if (use_coast) {
            // Strict coastal isolation: when all 4 coarse corners have the opposite
            // land/water mask (e.g., fine 2 km island or narrow inland lake), emit
            // exact 0.0 weights so coarse increments NEVER leak across the coastline!
            for (int c = 0; c < 4; ++c) st.w[c] = 0.0;
        }
    }
    return st;
}

// Exact 1D discrete impulse variance normalization for P symmetric Thomas passes
inline double compute_1d_filter_norm(const std::vector<double>& w_edge, int n_passes) {
    const int n = static_cast<int>(w_edge.size()) + 1;
    if (n <= 1 || n_passes <= 0) return 1.0;
    std::vector<double> vec(static_cast<size_t>(n), 0.0);
    std::vector<double> cp(static_cast<size_t>(n), 0.0);
    const int mid = n / 2;
    vec[static_cast<size_t>(mid)] = 1.0;
    for (int p = 0; p < 2 * n_passes; ++p) {
        const double w0 = w_edge[0];
        const double a0 = 1.0 + w0;
        cp[0] = -w0 / a0;
        vec[0] /= a0;
        for (int i = 1; i < n; ++i) {
            const double wl = w_edge[static_cast<size_t>(i - 1)];
            const double wr = (i < n - 1) ? w_edge[static_cast<size_t>(i)] : 0.0;
            const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp[static_cast<size_t>(i - 1)]);
            cp[static_cast<size_t>(i)] = -wr * inv_d;
            vec[static_cast<size_t>(i)] = (vec[static_cast<size_t>(i)] + wl * vec[static_cast<size_t>(i - 1)]) * inv_d;
        }
        for (int i = n - 2; i >= 0; --i) {
            vec[static_cast<size_t>(i)] -= cp[static_cast<size_t>(i)] * vec[static_cast<size_t>(i + 1)];
        }
    }
    return 1.0 / std::sqrt(std::max(1.0e-12, vec[static_cast<size_t>(mid)]));
}

// Precompute 1D Thomas factors for a symmetric tridiagonal graph Laplacian (I + L_w)
inline void precompute_thomas_1d(const std::vector<double>& w_edge,
                                 View1D<double>& d_w,
                                 View1D<double>& d_cp,
                                 View1D<double>& d_id) {
    const int n = static_cast<int>(w_edge.size()) + 1;
    d_w  = View1D<double>("dualres.tw1d", std::max(1, n - 1));
    d_cp = View1D<double>("dualres.cp1d", std::max(1, n));
    d_id = View1D<double>("dualres.id1d", std::max(1, n));
    auto hw  = Kokkos::create_mirror_view(d_w);
    auto hcp = Kokkos::create_mirror_view(d_cp);
    auto hid = Kokkos::create_mirror_view(d_id);
    if (n <= 1) {
        hw(0) = 0.0; hcp(0) = 0.0; hid(0) = 1.0;
    } else {
        for (int i = 0; i < n - 1; ++i) hw(i) = w_edge[static_cast<size_t>(i)];
        const double w0 = w_edge[0];
        hid(0) = 1.0 / (1.0 + w0);
        hcp(0) = -w0 * hid(0);
        for (int i = 1; i < n; ++i) {
            const double wl = w_edge[static_cast<size_t>(i - 1)];
            const double wr = (i < n - 1) ? w_edge[static_cast<size_t>(i)] : 0.0;
            hid(i) = 1.0 / (1.0 + wl + wr + wl * hcp(i - 1));
            hcp(i) = -wr * hid(i);
        }
    }
    Kokkos::deep_copy(d_w, hw);
    Kokkos::deep_copy(d_cp, hcp);
    Kokkos::deep_copy(d_id, hid);
}

}  // namespace detail

// ============================================================================
// Gaspari-Cohn (1999) 5th-order piecewise rational localization helper
//   Compact support on [0, 2*c]; matches Gaussian exp(-r^2 / (2 L^2)) at small r
//   when L = sqrt(0.3) * c  <=>  c = L / sqrt(0.3) ~= 1.82574 * L.
// ============================================================================
ECHO_INLINE double gaspari_cohn_5th(double dist, double half_width_c) {
    if (half_width_c <= 0.0) return (dist == 0.0) ? 1.0 : 0.0;
    const double z = Kokkos::abs(dist) / half_width_c;
    if (z >= 2.0) return 0.0;
    const double z2 = z * z;
    const double z3 = z2 * z;
    const double z4 = z2 * z2;
    const double z5 = z4 * z;
    if (z <= 1.0) {
        return 1.0 - (5.0 / 3.0) * z2 + (5.0 / 8.0) * z3 + 0.5 * z4 - 0.25 * z5;
    }
    return 4.0 - 5.0 * z + (5.0 / 3.0) * z2 + (5.0 / 8.0) * z3 - 0.5 * z4 +
           (1.0 / 12.0) * z5 - (2.0 / 3.0) / z;
}

ECHO_INLINE double gc_cutoff_to_length_scale(double cutoff_2c) {
    // cutoff_2c = 2 * c; equivalent Gaussian length scale L = sqrt(0.3) * c
    return 0.5 * cutoff_2c * 0.5477225575051661;
}

ECHO_INLINE double length_scale_to_gc_cutoff(double length_scale_L) {
    return 2.0 * length_scale_L / 0.5477225575051661;
}

// ============================================================================
// Exact VRAM Budget Calculator for Dual-Resolution Coarse Ensemble
//   Accounts byte-for-byte for:
//     1) 4 x 3D coarse perturbations (T/theta, qv, u, v) in BF16 (2 B) or FP32 (4 B)
//     2) 1 x 2D coarse Psfc perturbation in BF16 (2 B) or FP32 (4 B)
//     3) 1-member streaming FP64 localization scratch slab alpha_1m (nz, ny_c, nx_c)
//     4) Precomputed coarse Thomas tables, 2D coastal/terrain weights & prolongation ranges
// ============================================================================
struct DualResVramBudget {
    uint64_t pert_3d_bytes     = 0;
    uint64_t pert_psfc_bytes   = 0;
    uint64_t loc_scratch_bytes = 0;
    uint64_t aux_tables_bytes  = 0;
    uint64_t total_bytes       = 0;

    double pert_gib() const {
        return static_cast<double>(pert_3d_bytes + pert_psfc_bytes) / (1024.0 * 1024.0 * 1024.0);
    }
    double total_gib() const {
        return static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0);
    }
};

inline DualResVramBudget compute_vram_budget_breakdown(
    int nx_c, int ny_c, int nz, int n_ens, bool bf16) {

    DualResVramBudget b{};
    if (nx_c <= 0 || ny_c <= 0 || nz <= 0 || n_ens <= 0) return b;

    const uint64_t elem_bytes = bf16 ? 2ULL : 4ULL;
    const uint64_t n2 = static_cast<uint64_t>(ny_c) * static_cast<uint64_t>(nx_c);
    const uint64_t n3 = n2 * static_cast<uint64_t>(nz);
    const uint64_t m  = static_cast<uint64_t>(n_ens);

    // 4 x 3D fields (T/theta, qv, u, v) + 1 x 2D field (Psfc)
    b.pert_3d_bytes   = static_cast<uint64_t>(kNumVars3D) * m * n3 * elem_bytes;
    b.pert_psfc_bytes = m * n2 * elem_bytes;

    // Single-member streaming FP64 localization slab alpha_1m(nz, ny_c, nx_c)
    b.loc_scratch_bytes = n3 * sizeof(double);

    // Precomputed 2D horizontal Thomas factors (cx, cy, cp_x, id_x, cp_y, id_y) +
    // 1D vertical Thomas factors (wz, cp_z, id_z) + 2D coarse mask/topo + range tables
    const uint64_t thomas_2d  = 6ULL * n2 * sizeof(double);
    const uint64_t thomas_1dz = 3ULL * static_cast<uint64_t>(nz) * sizeof(double);
    const uint64_t mask_topo  = 2ULL * n2 * sizeof(Real);
    const uint64_t rng_tables = 2ULL * (static_cast<uint64_t>(nx_c) + static_cast<uint64_t>(ny_c)) * sizeof(int);
    b.aux_tables_bytes = thomas_2d + thomas_1dz + mask_topo + rng_tables;

    b.total_bytes = b.pert_3d_bytes + b.pert_psfc_bytes + b.loc_scratch_bytes + b.aux_tables_bytes;
    return b;
}

inline uint64_t compute_vram_budget_bytes(
    int nx_c, int ny_c, int nz, int n_ens, bool bf16) {
    return compute_vram_budget_breakdown(nx_c, ny_c, nz, n_ens, bf16).total_bytes;
}

// ============================================================================
// Configuration & Container Structs
// ============================================================================
struct DualResConfig {
    int nx_f = 0;                 // Fine interior x-cells
    int ny_f = 0;                 // Fine interior y-cells
    int nz   = 0;                 // Vertical levels (shared coarse & fine)
    int nx_c = 0;                 // Coarse x-cells (if <= 0, ceil(nx_f / stride_x))
    int ny_c = 0;                 // Coarse y-cells (if <= 0, ceil(ny_f / stride_y))
    int stride_x = 5;             // Default 5x coarsening (2 km -> 10 km)
    int stride_y = 5;

    double dx_f = 2000.0;         // Fine horizontal spacing x [m]
    double dy_f = 2000.0;         // Fine horizontal spacing y [m]

    // Gaspari-Cohn-matched Schur localization scales on the coarse grid
    double horiz_loc_m   = 120000.0; // Gaussian-equivalent horizontal scale L_h [m]
    double vert_loc_m    = 3000.0;   // Vertical localization scale L_z [m]
    int    filter_passes = 2;        // Symmetric Thomas passes in L_c^{1/2} (L_c has 2*passes)
    double infl_factor   = 1.0;      // Multiplicative ensemble perturbation inflation

    // Optional terrain & coastline awareness for P/P^T and horizontal L_c^{1/2}
    bool   enable_coastal_mask    = false;
    bool   enable_terrain_weights = false;
    double elev_barrier_m         = 500.0;
};

// Packed 5-variable physical increment / gradient field set:
//   f3d:  (4, nz, ny, nx) -> [0=T/theta, 1=qv, 2=u, 3=v]
//   psfc: (ny, nx)        -> surface pressure Psfc [Pa] or surface Exner pi_sfc
struct DualResFieldSet {
    View4D<double> f3d;
    View2D<double> psfc;

    DualResFieldSet() = default;
    DualResFieldSet(const char* tag, int nz, int ny, int nx)
        : f3d(std::string(tag) + ".f3d", kNumVars3D, nz, ny, nx),
          psfc(std::string(tag) + ".psfc", ny, nx) {
        zero();
    }

    void zero() {
        if (f3d.size() > 0) Kokkos::deep_copy(f3d, 0.0);
        if (psfc.size() > 0) Kokkos::deep_copy(psfc, 0.0);
    }

    int nz() const { return f3d.extent_int(1); }
    int ny() const { return f3d.extent_int(2); }
    int nx() const { return f3d.extent_int(3); }
};

inline double dot_field_set(const DualResFieldSet& a, const DualResFieldSet& b) {
    const int nz = a.nz(), ny = a.ny(), nx = a.nx();
    auto af = a.f3d; auto bf = b.f3d;
    auto ap = a.psfc; auto bp = b.psfc;
    double s3 = 0.0, s2 = 0.0;
    Kokkos::parallel_reduce(
        "dualres.dot_f3d",
        make_policy_4d({0, 0, 0, 0}, {kNumVars3D, nz, ny, nx}),
        KOKKOS_LAMBDA(int c, int k, int j, int i, double& acc) {
            acc += af(c, k, j, i) * bf(c, k, j, i);
        },
        s3);
    Kokkos::parallel_reduce(
        "dualres.dot_psfc",
        detail::make_dualres_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i, double& acc) {
            acc += ap(j, i) * bp(j, i);
        },
        s2);
    return s3 + s2;
}

// Coarse-grid ensemble control vector v_ens(n_ens, nz, ny_c, nx_c)
struct DualResEnsCtrl {
    View4D<double> v;

    DualResEnsCtrl() = default;
    DualResEnsCtrl(const char* tag, int n_ens, int nz, int ny_c, int nx_c)
        : v(std::string(tag) + ".v", n_ens, nz, ny_c, nx_c) {
        zero();
    }

    void zero() {
        if (v.size() > 0) Kokkos::deep_copy(v, 0.0);
    }

    int n_ens() const { return v.extent_int(0); }
    int nz()    const { return v.extent_int(1); }
    int ny_c()  const { return v.extent_int(2); }
    int nx_c()  const { return v.extent_int(3); }
};

inline double dot_ens_ctrl(const DualResEnsCtrl& a, const DualResEnsCtrl& b) {
    auto av = a.v; auto bv = b.v;
    double s = 0.0;
    Kokkos::parallel_reduce(
        "dualres.dot_ctrl",
        make_policy_4d({0, 0, 0, 0}, {a.n_ens(), a.nz(), a.ny_c(), a.nx_c()}),
        KOKKOS_LAMBDA(int m, int k, int j, int i, double& acc) {
            acc += av(m, k, j, i) * bv(m, k, j, i);
        },
        s);
    return s;
}

// Raw coarse-grid ensemble member container (input to build_perturbations or stepper)
struct CoarseEnsembleMembers {
    View4D<Real> T;     // (n_ens, nz, ny_c, nx_c)
    View4D<Real> qv;    // (n_ens, nz, ny_c, nx_c)
    View4D<Real> u;     // (n_ens, nz, ny_c, nx_c)
    View4D<Real> v;     // (n_ens, nz, ny_c, nx_c)
    View3D<Real> psfc;  // (n_ens, ny_c, nx_c)

    CoarseEnsembleMembers() = default;
    CoarseEnsembleMembers(const char* tag, int n_ens, int nz, int ny_c, int nx_c)
        : T(std::string(tag) + ".T", n_ens, nz, ny_c, nx_c),
          qv(std::string(tag) + ".qv", n_ens, nz, ny_c, nx_c),
          u(std::string(tag) + ".u", n_ens, nz, ny_c, nx_c),
          v(std::string(tag) + ".v", n_ens, nz, ny_c, nx_c),
          psfc(std::string(tag) + ".psfc", n_ens, ny_c, nx_c) {}

    int n_ens() const { return T.extent_int(0); }
    int nz()    const { return T.extent_int(1); }
    int ny_c()  const { return T.extent_int(2); }
    int nx_c()  const { return T.extent_int(3); }
};

// Coarse-grid observation metadata for 4D-DualRes-EnVar observation-space operator
struct DualRes4DObsMeta {
    int type, jc0, jc1, ic0, ic1, k0, k1;
    double wxc, wyc, wz;
};

// ============================================================================
// DualResEnVarOp: GPU-Native Dual-Resolution Hybrid Ensemble Covariance Operator
// ============================================================================
class DualResEnVarOp {
public:
    DualResEnVarOp() = default;

    // Initialize geometry, prolongation/restriction support tables, and coarse L_c^{1/2}
    // z_levels_m: (nz) physical level heights [m] (monotonic increasing).
    // Optional land_mask_f / h_topo_f (ny_f, nx_f) and land_mask_c / h_topo_c (ny_c, nx_c).
    void initialize(const DualResConfig& cfg,
                    const View1D<double>& z_levels_m,
                    const View2D<Real>& land_mask_f = View2D<Real>{},
                    const View2D<Real>& h_topo_f    = View2D<Real>{},
                    const View2D<Real>& land_mask_c = View2D<Real>{},
                    const View2D<Real>& h_topo_c    = View2D<Real>{}) {
        cfg_ = cfg;
        nx_f_ = std::max(1, cfg.nx_f);
        ny_f_ = std::max(1, cfg.ny_f);
        nz_   = std::max(1, cfg.nz);
        const int sx = std::max(1, cfg.stride_x);
        const int sy = std::max(1, cfg.stride_y);
        nx_c_ = (cfg.nx_c > 0) ? cfg.nx_c : std::max(1, (nx_f_ + sx - 1) / sx);
        ny_c_ = (cfg.ny_c > 0) ? cfg.ny_c : std::max(1, (ny_f_ + sy - 1) / sy);
        dx_c_ = (static_cast<double>(nx_f_) * cfg.dx_f) / static_cast<double>(nx_c_);
        dy_c_ = (static_cast<double>(ny_f_) * cfg.dy_f) / static_cast<double>(ny_c_);
        n_passes_ = std::max(1, cfg.filter_passes);
        inv_dh2_  = 1.0 / std::max(1.0, cfg.elev_barrier_m * cfg.elev_barrier_m);

        // 1. Precompute exact 1D fine-index support intervals for atomic-free P^T gather
        fine_i_beg_ = View1D<int>("dualres.fi_beg", nx_c_);
        fine_i_end_ = View1D<int>("dualres.fi_end", nx_c_);
        fine_j_beg_ = View1D<int>("dualres.fj_beg", ny_c_);
        fine_j_end_ = View1D<int>("dualres.fj_end", ny_c_);
        build_support_ranges_1d_(nx_f_, nx_c_, fine_i_beg_, fine_i_end_);
        build_support_ranges_1d_(ny_f_, ny_c_, fine_j_beg_, fine_j_end_);

        // 2. Optional coastal mask & terrain height views (fine & coarse)
        const bool has_lm_f = (land_mask_f.size() > 0 &&
                               land_mask_f.extent_int(0) == ny_f_ &&
                               land_mask_f.extent_int(1) == nx_f_);
        const bool has_ht_f = (h_topo_f.size() > 0 &&
                               h_topo_f.extent_int(0) == ny_f_ &&
                               h_topo_f.extent_int(1) == nx_f_);
        use_coast_   = cfg.enable_coastal_mask && has_lm_f;
        use_terrain_ = cfg.enable_terrain_weights && has_ht_f;

        if (use_coast_) {
            land_mask_f_ = land_mask_f;
            if (land_mask_c.size() > 0 &&
                land_mask_c.extent_int(0) == ny_c_ &&
                land_mask_c.extent_int(1) == nx_c_) {
                land_mask_c_ = land_mask_c;
            } else {
                land_mask_c_ = View2D<Real>("dualres.lm_c", ny_c_, nx_c_);
                coarsen_2d_avg_(land_mask_f_, land_mask_c_, /*threshold_mask=*/true);
            }
        } else {
            land_mask_f_ = View2D<Real>("dualres.lm_f_dummy", 1, 1);
            land_mask_c_ = View2D<Real>("dualres.lm_c_dummy", 1, 1);
        }

        if (use_terrain_) {
            h_topo_f_ = h_topo_f;
            if (h_topo_c.size() > 0 &&
                h_topo_c.extent_int(0) == ny_c_ &&
                h_topo_c.extent_int(1) == nx_c_) {
                h_topo_c_ = h_topo_c;
            } else {
                h_topo_c_ = View2D<Real>("dualres.ht_c", ny_c_, nx_c_);
                coarsen_2d_avg_(h_topo_f_, h_topo_c_, /*threshold_mask=*/false);
            }
        } else {
            h_topo_f_ = View2D<Real>("dualres.ht_f_dummy", 1, 1);
            h_topo_c_ = View2D<Real>("dualres.ht_c_dummy", 1, 1);
        }

        // 3. Precompute coarse-grid Gaspari-Cohn-matched recursive filter L_c^{1/2}
        z_levels_ = View1D<double>("dualres.z_levels", nz_);
        if (z_levels_m.extent_int(0) >= nz_) {
            auto hz_src = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, z_levels_m);
            auto hz_dst = Kokkos::create_mirror_view(z_levels_);
            for (int k = 0; k < nz_; ++k) hz_dst(k) = hz_src(k);
            Kokkos::deep_copy(z_levels_, hz_dst);
        } else {
            auto hz_dst = Kokkos::create_mirror_view(z_levels_);
            for (int k = 0; k < nz_; ++k) hz_dst(k) = 500.0 * static_cast<double>(k);
            Kokkos::deep_copy(z_levels_, hz_dst);
        }
        build_coarse_localization_(z_levels_m);

        // 4. Allocate single-member streaming FP64 localization scratch slab & reset batch scratch
        alpha_1m_ = View3D<double>("dualres.alpha_1m", nz_, ny_c_, nx_c_);
        release_batch_scratch();
        xp_3d_seq_.clear();
        xp_psfc_seq_.clear();
        time_s_seq_.clear();
        xp_3d_t0_snap_ = View4D<StorageReal>{};
        xp_psfc_t0_snap_ = View3D<StorageReal>{};
        n_ens_t0_snap_ = 0;
        has_4d_window_ = false;
        initialized_ = true;
    }

    // Build centered, inflated coarse ensemble perturbations stored in StorageReal (BF16/FP32)
    //   x'_m = infl_factor * (x_m - mean(x)) / sqrt(M - 1)
    void build_perturbations(const CoarseEnsembleMembers& members) {
        const int ne = members.n_ens();
        n_ens_ = ne;
        if (ne < 2 || !initialized_) return;

        xp_3d_   = View4D<StorageReal>("dualres.xp_3d", ne * kNumVars3D, nz_, ny_c_, nx_c_);
        xp_psfc_ = View3D<StorageReal>("dualres.xp_psfc", ne, ny_c_, nx_c_);
        xp_3d_seq_.clear();
        xp_psfc_seq_.clear();
        time_s_seq_.clear();
        pert_scale_ = 1.0;

        const double inv_ne = 1.0 / static_cast<double>(ne);
        const double norm_p = std::max(0.0, cfg_.infl_factor) /
                              std::sqrt(static_cast<double>(ne - 1));
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_;

        auto mT  = members.T;
        auto mQv = members.qv;
        auto mU  = members.u;
        auto mV  = members.v;
        auto mPs = members.psfc;
        auto xp3 = xp_3d_;
        auto xpp = xp_psfc_;

        Kokkos::parallel_for(
            "dualres.build_xp_3d",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int jc, int ic) {
                double sT = 0.0, sQ = 0.0, sU = 0.0, sV = 0.0;
                for (int m = 0; m < ne; ++m) {
                    sT += static_cast<double>(mT(m, k, jc, ic));
                    sQ += static_cast<double>(mQv(m, k, jc, ic));
                    sU += static_cast<double>(mU(m, k, jc, ic));
                    sV += static_cast<double>(mV(m, k, jc, ic));
                }
                const double muT = sT * inv_ne;
                const double muQ = sQ * inv_ne;
                const double muU = sU * inv_ne;
                const double muV = sV * inv_ne;
                for (int m = 0; m < ne; ++m) {
                    const int b = m * kNumVars3D;
                    xp3(b + kVarT,  k, jc, ic) = StorageReal(static_cast<float>((static_cast<double>(mT(m, k, jc, ic))  - muT) * norm_p));
                    xp3(b + kVarQv, k, jc, ic) = StorageReal(static_cast<float>((static_cast<double>(mQv(m, k, jc, ic)) - muQ) * norm_p));
                    xp3(b + kVarU,  k, jc, ic) = StorageReal(static_cast<float>((static_cast<double>(mU(m, k, jc, ic))  - muU) * norm_p));
                    xp3(b + kVarV,  k, jc, ic) = StorageReal(static_cast<float>((static_cast<double>(mV(m, k, jc, ic))  - muV) * norm_p));
                }
            });

        Kokkos::parallel_for(
            "dualres.build_xp_psfc",
            detail::make_dualres_policy_2d(nyc, nxc),
            KOKKOS_LAMBDA(int jc, int ic) {
                double sP = 0.0;
                for (int m = 0; m < ne; ++m) {
                    sP += static_cast<double>(mPs(m, jc, ic));
                }
                const double muP = sP * inv_ne;
                for (int m = 0; m < ne; ++m) {
                    xpp(m, jc, ic) = StorageReal(static_cast<float>((static_cast<double>(mPs(m, jc, ic)) - muP) * norm_p));
                }
            });
    }

    // Zero-copy bind to pre-centered StorageReal perturbations (e.g., from CoarseEnsembleStepper)
    // Avoids allocating a duplicate 3.53 GiB BF16 buffer on 80 GB H100!
    // If apply_norm_and_infl is true, applies infl_factor / sqrt(n_ens - 1) on the fly in FP64.
    void bind_coarse_perturbations(const View4D<StorageReal>& pert_3d,
                                   const View3D<StorageReal>& pert_psfc,
                                   int n_ens,
                                   bool apply_norm_and_infl = true) {
        if (!initialized_ || n_ens < 2) return;
        if (pert_3d.extent_int(0) != n_ens * kNumVars3D ||
            pert_3d.extent_int(1) != nz_ ||
            pert_3d.extent_int(2) != ny_c_ ||
            pert_3d.extent_int(3) != nx_c_ ||
            pert_psfc.extent_int(0) != n_ens ||
            pert_psfc.extent_int(1) != ny_c_ ||
            pert_psfc.extent_int(2) != nx_c_) {
            return;
        }
        n_ens_      = n_ens;
        xp_3d_      = pert_3d;
        xp_psfc_    = pert_psfc;
        xp_3d_seq_.clear();
        xp_psfc_seq_.clear();
        time_s_seq_.clear();
        if (n_ens_t0_snap_ != n_ens) {
            xp_3d_t0_snap_   = View4D<StorageReal>{};
            xp_psfc_t0_snap_ = View3D<StorageReal>{};
            n_ens_t0_snap_   = 0;
        }
        pert_scale_ = apply_norm_and_infl
            ? (std::max(0.0, cfg_.infl_factor) / std::sqrt(static_cast<double>(n_ens - 1)))
            : 1.0;
    }

    // ------------------------------------------------------------------------
    // Streaming Multi-Time NetCDF-4 Coarse Ensemble Loader -> BF16/StorageReal
    //   Streams 1 member at a time (zero full FP32 CoarseEnsembleMembers alloc),
    //   auto-matches coarse (ny_c, nx_c), handles both 4D (ens,z,y,x) and 5D
    //   (time,ens,z,y,x), supports temp_var="T" (T -> theta = T / pi_bar),
    //   psfc [Pa] -> Exner pi, and wind_frame="earth" (Earth -> LCC rotation),
    //   validates all inputs finite, and centers in FP64 into StorageReal.
    // ------------------------------------------------------------------------
    bool load_ensemble_netcdf_streaming(const std::string& path,
                                        const Grid& grid,
                                        const ReferenceState& ref,
                                        int max_members,
                                        std::vector<double>& time_s_out) {
        time_s_out.clear();
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
        if (!initialized_) return false;
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) return false;
        auto close_nc = [&]() {
            if (ncid >= 0) {
                nc_close(ncid);
                ncid = -1;
            }
        };

        auto read_global_str_attr = [&](const char* attr_name) -> std::string {
            nc_type xtype = NC_NAT;
            size_t len = 0;
            if (nc_inq_att(ncid, NC_GLOBAL, attr_name, &xtype, &len) != NC_NOERR || len == 0) {
                return std::string{};
            }
            if (xtype == NC_CHAR) {
                std::string s(len, '\0');
                if (nc_get_att_text(ncid, NC_GLOBAL, attr_name, s.data()) != NC_NOERR) {
                    return std::string{};
                }
                while (!s.empty() && (s.back() == '\0' || s.back() == ' ')) s.pop_back();
                return s;
            }
            if (xtype == NC_STRING) {
                std::vector<char*> ptrs(len, nullptr);
                if (nc_get_att_string(ncid, NC_GLOBAL, attr_name, ptrs.data()) != NC_NOERR) {
                    return std::string{};
                }
                std::string res = (ptrs[0] != nullptr) ? std::string(ptrs[0]) : std::string{};
                nc_free_string(len, ptrs.data());
                return res;
            }
            return std::string{};
        };

        int vT = -1, vQ = -1, vU = -1, vV = -1, vP = -1;
        bool var_T_is_T = false;
        if (nc_inq_varid(ncid, "T", &vT) == NC_NOERR) {
            var_T_is_T = true;
        } else if (nc_inq_varid(ncid, "theta", &vT) != NC_NOERR) {
            close_nc();
            return false;
        }
        if (nc_inq_varid(ncid, "qv", &vQ) != NC_NOERR ||
            nc_inq_varid(ncid, "u",  &vU) != NC_NOERR ||
            nc_inq_varid(ncid, "v",  &vV) != NC_NOERR) {
            close_nc();
            return false;
        }
        if (nc_inq_varid(ncid, "psfc", &vP) != NC_NOERR &&
            nc_inq_varid(ncid, "Psfc", &vP) != NC_NOERR) {
            close_nc();
            return false;
        }

        int ndims_T = 0;
        int dimids_T[5] = {-1, -1, -1, -1, -1};
        if (nc_inq_varndims(ncid, vT, &ndims_T) != NC_NOERR ||
            (ndims_T != 4 && ndims_T != 5) ||
            nc_inq_vardimid(ncid, vT, dimids_T) != NC_NOERR) {
            close_nc();
            return false;
        }
        size_t dims_T[5] = {0, 0, 0, 0, 0};
        for (int d = 0; d < ndims_T; ++d) {
            if (nc_inq_dimlen(ncid, dimids_T[d], &dims_T[d]) != NC_NOERR) {
                close_nc();
                return false;
            }
        }
        const bool is_5d = (ndims_T == 5);
        const int nt      = is_5d ? static_cast<int>(dims_T[0]) : 1;
        const int ne_file = static_cast<int>(dims_T[is_5d ? 1 : 0]);
        const int nz_nc   = static_cast<int>(dims_T[is_5d ? 2 : 1]);
        const int ny_nc   = static_cast<int>(dims_T[is_5d ? 3 : 2]);
        const int nx_nc   = static_cast<int>(dims_T[is_5d ? 4 : 3]);
        const int ne      = (max_members > 0) ? std::min(ne_file, max_members) : ne_file;

        if (nt < 1 || ne < 2 || nz_nc != nz_ || nz_nc != grid.cfg.nz || ny_nc < 1 || nx_nc < 1) {
            close_nc();
            return false;
        }

        // Verify matching shapes for qv, u, v, and psfc
        auto check_var_dims = [&](int vid, int exp_ndims, const size_t* exp_dims) -> bool {
            int nd = 0;
            int dids[5] = {-1, -1, -1, -1, -1};
            if (nc_inq_varndims(ncid, vid, &nd) != NC_NOERR || nd != exp_ndims ||
                nc_inq_vardimid(ncid, vid, dids) != NC_NOERR) {
                return false;
            }
            for (int d = 0; d < nd; ++d) {
                size_t dl = 0;
                if (nc_inq_dimlen(ncid, dids[d], &dl) != NC_NOERR || dl != exp_dims[d]) return false;
            }
            return true;
        };
        const size_t exp_p_dims[4] = {
            is_5d ? static_cast<size_t>(nt) : static_cast<size_t>(ne_file),
            is_5d ? static_cast<size_t>(ne_file) : static_cast<size_t>(ny_nc),
            is_5d ? static_cast<size_t>(ny_nc) : static_cast<size_t>(nx_nc),
            is_5d ? static_cast<size_t>(nx_nc) : 0u
        };
        if (!check_var_dims(vQ, ndims_T, dims_T) ||
            !check_var_dims(vU, ndims_T, dims_T) ||
            !check_var_dims(vV, ndims_T, dims_T) ||
            !check_var_dims(vP, is_5d ? 4 : 3, exp_p_dims)) {
            close_nc();
            return false;
        }

        // Read optional time_s coordinate [s]
        std::vector<double> t_seq(static_cast<size_t>(nt), 0.0);
        int vTime = -1;
        if (nc_inq_varid(ncid, "time_s", &vTime) == NC_NOERR) {
            int ndt = 0;
            int didt[1] = {-1};
            size_t len_t = 0;
            if (nc_inq_varndims(ncid, vTime, &ndt) == NC_NOERR && ndt == 1 &&
                nc_inq_vardimid(ncid, vTime, didt) == NC_NOERR &&
                nc_inq_dimlen(ncid, didt[0], &len_t) == NC_NOERR &&
                static_cast<int>(len_t) == nt) {
                if (nc_get_var_double(ncid, vTime, t_seq.data()) != NC_NOERR) {
                    close_nc();
                    return false;
                }
                for (int t = 0; t < nt; ++t) {
                    if (!std::isfinite(t_seq[static_cast<size_t>(t)])) {
                        close_nc();
                        return false;
                    }
                }
            } else {
                for (int t = 0; t < nt; ++t) t_seq[static_cast<size_t>(t)] = static_cast<double>(t);
            }
        } else {
            for (int t = 0; t < nt; ++t) t_seq[static_cast<size_t>(t)] = static_cast<double>(t);
        }

        // Parse optional conversion metadata attributes
        const std::string temp_var_attr   = read_global_str_attr("temp_var");
        const std::string wind_frame_attr = read_global_str_attr("wind_frame");
        const bool convert_T_to_theta =
            (temp_var_attr == "T") || (temp_var_attr.empty() && var_T_is_T);
        const bool do_rot_lcc =
            grid.cfg.enable_map_factors && (wind_frame_attr != "grid");

        // Auto-match coarse (ny_c, nx_c) if file stride differs from initial DualResConfig
        if (ny_nc != ny_c_ || nx_nc != nx_c_) {
            DualResConfig new_cfg = cfg_;
            new_cfg.nx_c = nx_nc;
            new_cfg.ny_c = ny_nc;
            View1D<double> z_copy = z_levels_;
            View2D<Real> lm_copy = use_coast_ ? land_mask_f_ : View2D<Real>{};
            View2D<Real> ht_copy = use_terrain_ ? h_topo_f_ : View2D<Real>{};
            initialize(new_cfg, z_copy, lm_copy, ht_copy);
        }

        // Single-member host & device staging slabs (freed immediately on function exit!)
        const size_t n3_m = static_cast<size_t>(nz_nc) * static_cast<size_t>(ny_nc) * static_cast<size_t>(nx_nc);
        const size_t n2_m = static_cast<size_t>(ny_nc) * static_cast<size_t>(nx_nc);
        std::vector<float> h_buf3(n3_m, 0.0f);
        std::vector<float> h_buf2(n2_m, 0.0f);

        View4D<float>  d_slab3("dualres.nc_slab3", kNumVars3D, nz_nc, ny_nc, nx_nc);
        View2D<float>  d_slabp("dualres.nc_slabp", ny_nc, nx_nc);
        auto h_slab3 = Kokkos::create_mirror_view(d_slab3);
        auto h_slabp = Kokkos::create_mirror_view(d_slabp);

        View4D<double> d_ref3("dualres.nc_ref3", kNumVars3D, nz_nc, ny_nc, nx_nc);
        View2D<double> d_refp("dualres.nc_refp", ny_nc, nx_nc);
        View4D<double> d_sum3("dualres.nc_sum3", kNumVars3D, nz_nc, ny_nc, nx_nc);
        View2D<double> d_sump("dualres.nc_sump", ny_nc, nx_nc);

        std::vector<View4D<StorageReal>> seq_3d(static_cast<size_t>(nt));
        std::vector<View3D<StorageReal>> seq_psfc(static_cast<size_t>(nt));

        const double norm_p = std::max(0.0, cfg_.infl_factor) /
                              std::sqrt(static_cast<double>(ne - 1));
        const double inv_ne = 1.0 / static_cast<double>(ne);

        auto read_3d_member = [&](int vid, int t_idx, int m_idx, int comp) -> bool {
            size_t start[5] = {0, 0, 0, 0, 0};
            size_t count[5] = {0, 0, 0, 0, 0};
            if (is_5d) {
                start[0] = static_cast<size_t>(t_idx); count[0] = 1;
                start[1] = static_cast<size_t>(m_idx); count[1] = 1;
                start[2] = 0; count[2] = static_cast<size_t>(nz_nc);
                start[3] = 0; count[3] = static_cast<size_t>(ny_nc);
                start[4] = 0; count[4] = static_cast<size_t>(nx_nc);
            } else {
                start[0] = static_cast<size_t>(m_idx); count[0] = 1;
                start[1] = 0; count[1] = static_cast<size_t>(nz_nc);
                start[2] = 0; count[2] = static_cast<size_t>(ny_nc);
                start[3] = 0; count[3] = static_cast<size_t>(nx_nc);
            }
            if (nc_get_vara_float(ncid, vid, start, count, h_buf3.data()) != NC_NOERR) return false;
            size_t idx = 0;
            for (int k = 0; k < nz_nc; ++k) {
                for (int j = 0; j < ny_nc; ++j) {
                    for (int i = 0; i < nx_nc; ++i) {
                        const float val = h_buf3[idx++];
                        if (!std::isfinite(val)) return false;
                        h_slab3(comp, k, j, i) = val;
                    }
                }
            }
            return true;
        };

        auto read_2d_member = [&](int vid, int t_idx, int m_idx, float& max_val_out) -> bool {
            size_t start[4] = {0, 0, 0, 0};
            size_t count[4] = {0, 0, 0, 0};
            if (is_5d) {
                start[0] = static_cast<size_t>(t_idx); count[0] = 1;
                start[1] = static_cast<size_t>(m_idx); count[1] = 1;
                start[2] = 0; count[2] = static_cast<size_t>(ny_nc);
                start[3] = 0; count[3] = static_cast<size_t>(nx_nc);
            } else {
                start[0] = static_cast<size_t>(m_idx); count[0] = 1;
                start[1] = 0; count[1] = static_cast<size_t>(ny_nc);
                start[2] = 0; count[2] = static_cast<size_t>(nx_nc);
            }
            if (nc_get_vara_float(ncid, vid, start, count, h_buf2.data()) != NC_NOERR) return false;
            size_t idx = 0;
            float vmax = -1.0e30f;
            for (int j = 0; j < ny_nc; ++j) {
                for (int i = 0; i < nx_nc; ++i) {
                    const float val = h_buf2[idx++];
                    if (!std::isfinite(val)) return false;
                    if (val > vmax) vmax = val;
                    h_slabp(j, i) = val;
                }
            }
            max_val_out = vmax;
            return true;
        };

        for (int t = 0; t < nt; ++t) {
            const std::string tag3 = "dualres.xp3_t" + std::to_string(t);
            const std::string tagp = "dualres.xpp_t" + std::to_string(t);
            seq_3d[static_cast<size_t>(t)]   = View4D<StorageReal>(tag3, ne * kNumVars3D, nz_nc, ny_nc, nx_nc);
            seq_psfc[static_cast<size_t>(t)] = View3D<StorageReal>(tagp, ne, ny_nc, nx_nc);
            Kokkos::deep_copy(d_sum3, 0.0);
            Kokkos::deep_copy(d_sump, 0.0);

            bool convert_ps_to_pi = false;
            for (int m = 0; m < ne; ++m) {
                float max_ps_m = 0.0f;
                if (!read_3d_member(vT, t, m, kVarT) ||
                    !read_3d_member(vQ, t, m, kVarQv) ||
                    !read_3d_member(vU, t, m, kVarU) ||
                    !read_3d_member(vV, t, m, kVarV) ||
                    !read_2d_member(vP, t, m, max_ps_m)) {
                    close_nc();
                    return false;
                }
                if (m == 0) convert_ps_to_pi = (max_ps_m > 1000.0f);

                Kokkos::deep_copy(d_slab3, h_slab3);
                Kokkos::deep_copy(d_slabp, h_slabp);
                stream_ingest_member_gpu_(
                    grid, ref, m, convert_T_to_theta, convert_ps_to_pi, do_rot_lcc,
                    d_slab3, d_slabp, d_ref3, d_refp, d_sum3, d_sump,
                    seq_3d[static_cast<size_t>(t)], seq_psfc[static_cast<size_t>(t)]);
            }

            stream_finalize_center_gpu_(
                ne, inv_ne, norm_p, d_sum3, d_sump,
                seq_3d[static_cast<size_t>(t)], seq_psfc[static_cast<size_t>(t)]);
        }

        close_nc();

        // Commit loaded multi-time BF16 ensemble snapshots cleanly
        xp_3d_seq_       = std::move(seq_3d);
        xp_psfc_seq_     = std::move(seq_psfc);
        time_s_seq_      = t_seq;
        time_s_out       = t_seq;
        n_ens_           = ne;
        pert_scale_      = 1.0;
        xp_3d_           = xp_3d_seq_.back();
        xp_psfc_         = xp_psfc_seq_.back();
        xp_3d_t0_snap_   = View4D<StorageReal>{};
        xp_psfc_t0_snap_ = View3D<StorageReal>{};
        n_ens_t0_snap_   = 0;

        if (nt >= 2) {
            set_leg_4d_window(time_s_seq_.front(), time_s_seq_.back());
        } else {
            has_4d_window_ = false;
            t0_idx0_ = 0; t0_idx1_ = 0; t0_w0_ = 1.0; t0_w1_ = 0.0;
            t1_idx0_ = 0; t1_idx1_ = 0; t1_w0_ = 1.0; t1_w1_ = 0.0;
        }
        return true;
#else
        (void)path; (void)grid; (void)ref; (void)max_members;
        return false;
#endif
    }

    // Mode B helper: snapshot current perturbations as t_start endpoint before CoarseEnsembleStepper::step()
    void snapshot_start_endpoint() {
        if (!has_ensemble()) return;
        xp_3d_t0_snap_   = View4D<StorageReal>("dualres.xp3_t0_snap", xp_3d_.extent_int(0), nz_, ny_c_, nx_c_);
        xp_psfc_t0_snap_ = View3D<StorageReal>("dualres.xpp_t0_snap", n_ens_, ny_c_, nx_c_);
        Kokkos::deep_copy(xp_3d_t0_snap_, xp_3d_);
        Kokkos::deep_copy(xp_psfc_t0_snap_, xp_psfc_);
        n_ens_t0_snap_      = n_ens_;
        pert_scale_t0_snap_ = pert_scale_;
        has_4d_window_      = true;
    }

    // Configure 4D-DualRes-EnVar leg window [t_leg_start_s, t_leg_end_s] with 0 B extra GPU VRAM
    void set_leg_4d_window(double t_leg_start_s, double t_leg_end_s) {
        if (!initialized_ || n_ens_ < 2) {
            has_4d_window_ = false;
            return;
        }
        const int nt = static_cast<int>(time_s_seq_.size());
        if (nt >= 2 && static_cast<int>(xp_3d_seq_.size()) == nt) {
            auto compute_bracket = [&](double tq, int& i0, int& i1, double& w0, double& w1) {
                if (tq <= time_s_seq_.front()) {
                    i0 = 0; i1 = 0; w0 = 1.0; w1 = 0.0;
                    return;
                }
                if (tq >= time_s_seq_.back()) {
                    i0 = nt - 1; i1 = nt - 1; w0 = 1.0; w1 = 0.0;
                    return;
                }
                for (int s = 0; s < nt - 1; ++s) {
                    const double ta = time_s_seq_[static_cast<size_t>(s)];
                    const double tb = time_s_seq_[static_cast<size_t>(s + 1)];
                    if (tq <= tb || s == nt - 2) {
                        const double dt = tb - ta;
                        const double alpha = (dt > 1.0e-12)
                            ? std::max(0.0, std::min(1.0, (tq - ta) / dt))
                            : 0.0;
                        i0 = s;
                        i1 = s + 1;
                        w0 = 1.0 - alpha;
                        w1 = alpha;
                        return;
                    }
                }
                i0 = nt - 1; i1 = nt - 1; w0 = 1.0; w1 = 0.0;
            };
            compute_bracket(t_leg_start_s, t0_idx0_, t0_idx1_, t0_w0_, t0_w1_);
            compute_bracket(t_leg_end_s,   t1_idx0_, t1_idx1_, t1_w0_, t1_w1_);
            // Keep xp_3d_ / xp_psfc_ bound to nearest end-slot snapshot for 3D fallback callers
            const int end_near = (t1_w1_ >= 0.5) ? t1_idx1_ : t1_idx0_;
            xp_3d_   = xp_3d_seq_[static_cast<size_t>(end_near)];
            xp_psfc_ = xp_psfc_seq_[static_cast<size_t>(end_near)];
            has_4d_window_ = true;
        } else if (xp_3d_.size() > 0) {
            // Mode B (CoarseEnsembleStepper snapshot or stationary single-time fallback)
            t0_idx0_ = 0; t0_idx1_ = 0; t0_w0_ = 1.0; t0_w1_ = 0.0;
            t1_idx0_ = 0; t1_idx1_ = 0; t1_w0_ = 1.0; t1_w1_ = 0.0;
            has_4d_window_ = true;
        } else {
            has_4d_window_ = false;
        }
    }

    bool has_4d_endpoints() const {
        return initialized_ && n_ens_ >= 2 && has_4d_window_ &&
               (xp_3d_seq_.size() >= 2 || xp_3d_.size() > 0);
    }

    // Prolongate member m's normalized perturbation at t_start (end_slot=false) or
    // t_end (end_slot=true) onto fine/synoptic VarPhys::f3 layout (5, nz, ny_f, nx_f):
    //   slot 0: pi (k=0 from coarse psfc, k>0 zero for subsequent apply_K_hyd_f5_inplace)
    //   slot 1..4: theta, qv, u, v
    void prolongate_member_endpoint(int m, bool end_slot, const View4D<double>& dx_f5_out) const {
        if (!initialized_ || !has_ensemble() || m < 0 || m >= n_ens_ ||
            dx_f5_out.extent_int(0) < 5 || dx_f5_out.extent_int(1) != nz_ ||
            dx_f5_out.extent_int(2) != ny_f_ || dx_f5_out.extent_int(3) != nx_f_) {
            if (dx_f5_out.size() > 0) Kokkos::deep_copy(dx_f5_out, 0.0);
            return;
        }

        View4D<StorageReal> xp3_a, xp3_b;
        View3D<StorageReal> xpp_a, xpp_b;
        double wa = 1.0, wb = 0.0, psc = pert_scale_;
        resolve_endpoint_views_(end_slot, xp3_a, xp3_b, xpp_a, xpp_b, wa, wb, psc);

        const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
        const int b = m * kNumVars3D;
        const bool uc = use_coast_, ut = use_terrain_;
        const double idh2 = inv_dh2_;
        const double sa = psc * wa;
        const double sb = psc * wb;
        const bool has_b = (wb != 0.0);
        auto lmf = land_mask_f_; auto lmc = land_mask_c_;
        auto htf = h_topo_f_;    auto htc = h_topo_c_;

        Kokkos::parallel_for(
            "dualres.prolong_endpoint_1m",
            detail::make_dualres_policy_3d(nz, nyf, nxf),
            KOKKOS_LAMBDA(int k, int jf, int if_) {
                const detail::ProlongStencil st = detail::eval_prolong_stencil(
                    jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, sp = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const double w = st.w[c];
                    const int cj = st.jc[c], ci = st.ic[c];
                    double v0 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 0, k, cj, ci)));
                    double v1 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 1, k, cj, ci)));
                    double v2 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 2, k, cj, ci)));
                    double v3 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 3, k, cj, ci)));
                    if (has_b) {
                        v0 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 0, k, cj, ci)));
                        v1 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 1, k, cj, ci)));
                        v2 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 2, k, cj, ci)));
                        v3 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 3, k, cj, ci)));
                    }
                    s0 += w * v0;
                    s1 += w * v1;
                    s2 += w * v2;
                    s3 += w * v3;
                    if (k == 0) {
                        double vp = sa * static_cast<double>(static_cast<float>(xpp_a(m, cj, ci)));
                        if (has_b) vp += sb * static_cast<double>(static_cast<float>(xpp_b(m, cj, ci)));
                        sp += w * vp;
                    }
                }
                dx_f5_out(0, k, jf, if_) = (k == 0) ? sp : 0.0;
                dx_f5_out(1, k, jf, if_) = s0;
                dx_f5_out(2, k, jf, if_) = s1;
                dx_f5_out(3, k, jf, if_) = s2;
                dx_f5_out(4, k, jf, if_) = s3;
            });
    }

    // Normalize per-obs raw vertical column weights w_raw(n_obs, nz) using DualResEnVarOp's
    // own vertical localization L_z = L_z^{1/2} L_z^{1/2 T} so w_out^T L_z w_out == 1.0.
    void compute_col_loc_weights(const View2D<double>& w_raw,
                                 View2D<double>& col_loc_w_out) const {
        const int n_obs = w_raw.extent_int(0);
        const int nz    = w_raw.extent_int(1);
        if (n_obs <= 0 || nz <= 0) {
            col_loc_w_out = View2D<double>{};
            return;
        }
        if (col_loc_w_out.extent_int(0) != n_obs || col_loc_w_out.extent_int(1) != nz) {
            col_loc_w_out = View2D<double>("dualres.col_loc_w", n_obs, nz);
        }

        const bool do_z = initialized_ && (nz == nz_) && (nz > 1) && (cfg_.vert_loc_m > 0.0);
        const int np = n_passes_;
        auto wz  = wz_;
        auto cpz = cp_z_;
        auto idz = id_z_;
        auto nzv = norm_z_;
        auto clw = col_loc_w_out;

        const int max_chunk = std::min(n_obs, 4096);
        View2D<double> tmp("dualres.clw_tmp", max_chunk, nz);

        for (int i0 = 0; i0 < n_obs; i0 += max_chunk) {
            const int cnt = std::min(max_chunk, n_obs - i0);
            Kokkos::parallel_for(
                "dualres.compute_col_loc_w",
                Kokkos::RangePolicy<ExecSpace>(0, cnt),
                KOKKOS_LAMBDA(int ci) {
                    const int i = i0 + ci;
                    double wsum = 0.0;
                    for (int k = 0; k < nz; ++k) {
                        const double v = w_raw(i, k);
                        const double av = Kokkos::isfinite(v) ? Kokkos::abs(v) : 0.0;
                        wsum += av;
                    }
                    if (wsum <= 1.0e-30) {
                        for (int k = 0; k < nz; ++k) clw(i, k) = 0.0;
                        return;
                    }
                    const double inv_sum = 1.0 / wsum;
                    for (int k = 0; k < nz; ++k) {
                        const double v = w_raw(i, k);
                        const double wk = (Kokkos::isfinite(v) ? Kokkos::abs(v) : 0.0) * inv_sum;
                        clw(i, k) = wk;
                        tmp(ci, k) = do_z ? (wk * nzv(k)) : wk;
                    }
                    if (do_z) {
                        for (int p = 0; p < np; ++p) {
                            tmp(ci, 0) *= idz(0);
                            for (int k = 1; k < nz; ++k) {
                                tmp(ci, k) = (tmp(ci, k) + wz(k - 1) * tmp(ci, k - 1)) * idz(k);
                            }
                            for (int k = nz - 2; k >= 0; --k) {
                                tmp(ci, k) -= cpz(k) * tmp(ci, k + 1);
                            }
                        }
                    }
                    double s2 = 0.0;
                    for (int k = 0; k < nz; ++k) {
                        const double tv = tmp(ci, k);
                        s2 += tv * tv;
                    }
                    const double inv_nrm = (s2 > 1.0e-30) ? (1.0 / Kokkos::sqrt(s2)) : 1.0;
                    for (int k = 0; k < nz; ++k) clw(i, k) *= inv_nrm;
                });
        }
    }

    // ------------------------------------------------------------------------
    // True 4D-DualRes-EnVar Coarse-Grid Observation-Space Covariance Apply:
    //   y_out = scale * (H_4D_dual L_c^{1/2}) (H_4D_dual L_c^{1/2})^T y_r
    //   - Batched over BM=8 members reusing coalesced alpha_bat_ (zero P/P^T per RPCG iter!)
    //   - Exact discrete self-adjointness (<y1, B y2> == <B y1, y2> to < 1e-13)
    //   - When dx_f5_out != nullptr (primal recovery ONLY), accumulates coarse
    //     sum_m x'_m(t_a) o alpha_m and prolongates ONCE onto *dx_f5_out.
    // ------------------------------------------------------------------------
    void apply_B_ens_4d_dual(int n_obs,
                             const View1D<DualRes4DObsMeta>& d_meta,
                             const View2D<double>& yb_4d,
                             const View2D<double>& col_loc_w,
                             const View1D<double>& y_r,
                             const View1D<double>& y_out,
                             double scale = 1.0,
                             double* v_norm2_out = nullptr,
                             const View4D<double>* dx_f5_out = nullptr) const {
        if (v_norm2_out != nullptr) *v_norm2_out = 0.0;
        if (!initialized_ || !has_ensemble() || n_obs <= 0 ||
            yb_4d.extent_int(0) < n_obs || yb_4d.extent_int(1) < n_ens_) {
            if (y_out.size() > 0) Kokkos::deep_copy(y_out, 0.0);
            if (dx_f5_out != nullptr && dx_f5_out->size() > 0) Kokkos::deep_copy(*dx_f5_out, 0.0);
            return;
        }

        const int bm_target = std::min(n_ens_, 8);
        ensure_batch_scratch_(bm_target);

        const bool alias_y = (y_out.data() == y_r.data());
        View1D<double> y_acc = alias_y ? View1D<double>("dualres.y4d_acc", n_obs) : y_out;
        Kokkos::deep_copy(y_acc, 0.0);

        const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
        const int bm = batch_m_;
        const double inv_nz = 1.0 / static_cast<double>(std::max(1, nz));
        const bool has_clw = (col_loc_w.extent_int(0) >= n_obs && col_loc_w.extent_int(1) >= nz);
        const bool do_primal = (dx_f5_out != nullptr &&
                                dx_f5_out->extent_int(0) >= 5 &&
                                dx_f5_out->extent_int(1) == nz_ &&
                                dx_f5_out->extent_int(2) == ny_f_ &&
                                dx_f5_out->extent_int(3) == nx_f_);

        View4D<StorageReal> xp3_a, xp3_b;
        View3D<StorageReal> xpp_a, xpp_b;
        double wa = 1.0, wb = 0.0, psc = pert_scale_;
        if (do_primal) {
            resolve_endpoint_views_(/*end_slot=*/true, xp3_a, xp3_b, xpp_a, xpp_b, wa, wb, psc);
        }
        const double sa = psc * wa;
        const double sb = psc * wb;
        const bool has_b = (wb != 0.0);

        auto ab   = alpha_bat_;
        auto dxc3 = work_dxc3_;
        auto dxcp = work_dxcp_;
        double total_v_norm2 = 0.0;

        for (int m0 = 0; m0 < n_ens_; m0 += bm) {
            const int b_cnt = std::min(bm, n_ens_ - m0);
            const bool first_batch = (m0 == 0);

            Kokkos::deep_copy(ab, 0.0);

            // 1. Adjoint scatter g_alpha = H_4D_dual^T y_r on coarse grid (nz, ny_c, nx_c, b_cnt)
            Kokkos::parallel_for(
                "dualres.h4d_adj_bat",
                Kokkos::RangePolicy<ExecSpace>(0, n_obs),
                KOKKOS_LAMBDA(int i) {
                    const double yi = y_r(i);
                    if (yi == 0.0) return;
                    const DualRes4DObsMeta ob = d_meta(i);
                    if (ob.type <= 3) return;
                    const ObsType tp = static_cast<ObsType>(ob.type);
                    const int jj[2] = {
                        Kokkos::max(0, Kokkos::min(nyc - 1, ob.jc0)),
                        Kokkos::max(0, Kokkos::min(nyc - 1, ob.jc1))
                    };
                    const int ii[2] = {
                        Kokkos::max(0, Kokkos::min(nxc - 1, ob.ic0)),
                        Kokkos::max(0, Kokkos::min(nxc - 1, ob.ic1))
                    };
                    const double wh[4] = {
                        (1.0 - ob.wyc) * (1.0 - ob.wxc),
                        (1.0 - ob.wyc) * ob.wxc,
                        ob.wyc * (1.0 - ob.wxc),
                        ob.wyc * ob.wxc
                    };
                    if (tp == ObsType::Psfc) {
                        for (int mb = 0; mb < b_cnt; ++mb) {
                            const double wm = yb_4d(i, m0 + mb) * yi;
                            if (wm == 0.0) continue;
                            for (int c = 0; c < 4; ++c) {
                                Kokkos::atomic_add(&ab(0, jj[c >> 1], ii[c & 1], mb), wh[c] * wm);
                            }
                        }
                    } else if (tp == ObsType::IPW || is_col_jac_obs(tp)) {
                        for (int mb = 0; mb < b_cnt; ++mb) {
                            const double wm = yb_4d(i, m0 + mb) * yi;
                            if (wm == 0.0) continue;
                            for (int c = 0; c < 4; ++c) {
                                const int cj = jj[c >> 1], ci = ii[c & 1];
                                const double wc = wh[c] * wm;
                                if (has_clw) {
                                    for (int k = 0; k < nz; ++k) {
                                        const double wk = col_loc_w(i, k);
                                        if (wk != 0.0) Kokkos::atomic_add(&ab(k, cj, ci, mb), wc * wk);
                                    }
                                } else {
                                    for (int k = 0; k < nz; ++k) {
                                        Kokkos::atomic_add(&ab(k, cj, ci, mb), wc * inv_nz);
                                    }
                                }
                            }
                        }
                    } else {
                        const int kk[2] = {
                            Kokkos::max(0, Kokkos::min(nz - 1, ob.k0)),
                            Kokkos::max(0, Kokkos::min(nz - 1, ob.k1))
                        };
                        const double wz_a[2] = {1.0 - ob.wz, ob.wz};
                        for (int mb = 0; mb < b_cnt; ++mb) {
                            const double wm = yb_4d(i, m0 + mb) * yi;
                            if (wm == 0.0) continue;
                            for (int kz = 0; kz < 2; ++kz) {
                                for (int c = 0; c < 4; ++c) {
                                    Kokkos::atomic_add(
                                        &ab(kk[kz], jj[c >> 1], ii[c & 1], mb),
                                        wz_a[kz] * wh[c] * wm);
                                }
                            }
                        }
                    }
                });

            // 2. Adjoint coarse localization v_c = L_c^{1/2 T} g_alpha
            smooth_scale_batch_z_(ab, b_cnt, true);
            smooth_scale_batch_y_(ab, b_cnt, true);
            smooth_scale_batch_x_(ab, b_cnt, true);

            if (v_norm2_out != nullptr) {
                double batch_v2 = 0.0;
                const int64_t n_tot = static_cast<int64_t>(nz) * nyc * nxc * b_cnt;
                Kokkos::parallel_reduce(
                    "dualres.h4d_vnorm2_bat",
                    Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_tot),
                    KOKKOS_LAMBDA(int64_t tid, double& acc) {
                        const int mb = static_cast<int>(tid % b_cnt);
                        int64_t rem  = tid / b_cnt;
                        const int ic = static_cast<int>(rem % nxc);
                        rem /= nxc;
                        const int jc = static_cast<int>(rem % nyc);
                        const int k  = static_cast<int>(rem / nyc);
                        const double v = ab(k, jc, ic, mb);
                        acc += v * v;
                    },
                    batch_v2);
                total_v_norm2 += batch_v2;
            }

            // 3. Forward coarse localization alpha = L_c^{1/2} v_c
            smooth_scale_batch_x_(ab, b_cnt, false);
            smooth_scale_batch_y_(ab, b_cnt, false);
            smooth_scale_batch_z_(ab, b_cnt, false);

            // 4. Forward obs-space gather y_out += scale * H_4D_dual(alpha)
            Kokkos::parallel_for(
                "dualres.h4d_fwd_bat",
                Kokkos::RangePolicy<ExecSpace>(0, n_obs),
                KOKKOS_LAMBDA(int i) {
                    const DualRes4DObsMeta ob = d_meta(i);
                    if (ob.type <= 3) return;
                    const ObsType tp = static_cast<ObsType>(ob.type);
                    const int jj[2] = {
                        Kokkos::max(0, Kokkos::min(nyc - 1, ob.jc0)),
                        Kokkos::max(0, Kokkos::min(nyc - 1, ob.jc1))
                    };
                    const int ii[2] = {
                        Kokkos::max(0, Kokkos::min(nxc - 1, ob.ic0)),
                        Kokkos::max(0, Kokkos::min(nxc - 1, ob.ic1))
                    };
                    const double wh[4] = {
                        (1.0 - ob.wyc) * (1.0 - ob.wxc),
                        (1.0 - ob.wyc) * ob.wxc,
                        ob.wyc * (1.0 - ob.wxc),
                        ob.wyc * ob.wxc
                    };
                    double val = 0.0;
                    if (tp == ObsType::Psfc) {
                        for (int mb = 0; mb < b_cnt; ++mb) {
                            double ae = 0.0;
                            for (int c = 0; c < 4; ++c) {
                                ae += wh[c] * ab(0, jj[c >> 1], ii[c & 1], mb);
                            }
                            val += yb_4d(i, m0 + mb) * ae;
                        }
                    } else if (tp == ObsType::IPW || is_col_jac_obs(tp)) {
                        for (int mb = 0; mb < b_cnt; ++mb) {
                            double ae = 0.0;
                            for (int c = 0; c < 4; ++c) {
                                const int cj = jj[c >> 1], ci = ii[c & 1];
                                double col = 0.0;
                                if (has_clw) {
                                    for (int k = 0; k < nz; ++k) {
                                        const double wk = col_loc_w(i, k);
                                        if (wk != 0.0) col += wk * ab(k, cj, ci, mb);
                                    }
                                } else {
                                    for (int k = 0; k < nz; ++k) col += inv_nz * ab(k, cj, ci, mb);
                                }
                                ae += wh[c] * col;
                            }
                            val += yb_4d(i, m0 + mb) * ae;
                        }
                    } else {
                        const int kk[2] = {
                            Kokkos::max(0, Kokkos::min(nz - 1, ob.k0)),
                            Kokkos::max(0, Kokkos::min(nz - 1, ob.k1))
                        };
                        const double wz_a[2] = {1.0 - ob.wz, ob.wz};
                        for (int mb = 0; mb < b_cnt; ++mb) {
                            double ae = 0.0;
                            for (int kz = 0; kz < 2; ++kz) {
                                for (int c = 0; c < 4; ++c) {
                                    ae += wz_a[kz] * wh[c] * ab(kk[kz], jj[c >> 1], ii[c & 1], mb);
                                }
                            }
                            val += yb_4d(i, m0 + mb) * ae;
                        }
                    }
                    y_acc(i) += scale * val;
                });

            // 5a. Optional primal recovery accumulation on coarse grid using t_a end-slot perturbations
            if (do_primal) {
                Kokkos::parallel_for(
                    "dualres.h4d_primal_acc",
                    detail::make_dualres_policy_3d(nz, nyc, nxc),
                    KOKKOS_LAMBDA(int k, int jc, int ic) {
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, sp = 0.0;
                        for (int mb = 0; mb < b_cnt; ++mb) {
                            const int m = m0 + mb;
                            const int b = m * 4;
                            const double a_val = ab(k, jc, ic, mb);
                            double v0 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 0, k, jc, ic)));
                            double v1 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 1, k, jc, ic)));
                            double v2 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 2, k, jc, ic)));
                            double v3 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 3, k, jc, ic)));
                            if (has_b) {
                                v0 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 0, k, jc, ic)));
                                v1 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 1, k, jc, ic)));
                                v2 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 2, k, jc, ic)));
                                v3 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 3, k, jc, ic)));
                            }
                            s0 += a_val * v0;
                            s1 += a_val * v1;
                            s2 += a_val * v2;
                            s3 += a_val * v3;
                            if (k == 0) {
                                double vp = sa * static_cast<double>(static_cast<float>(xpp_a(m, jc, ic)));
                                if (has_b) vp += sb * static_cast<double>(static_cast<float>(xpp_b(m, jc, ic)));
                                sp += a_val * vp;
                            }
                        }
                        if (first_batch) {
                            dxc3(0, k, jc, ic) = s0;
                            dxc3(1, k, jc, ic) = s1;
                            dxc3(2, k, jc, ic) = s2;
                            dxc3(3, k, jc, ic) = s3;
                            if (k == 0) dxcp(jc, ic) = sp;
                        } else {
                            dxc3(0, k, jc, ic) += s0;
                            dxc3(1, k, jc, ic) += s1;
                            dxc3(2, k, jc, ic) += s2;
                            dxc3(3, k, jc, ic) += s3;
                            if (k == 0) dxcp(jc, ic) += sp;
                        }
                    });
            }
        }

        if (alias_y) Kokkos::deep_copy(y_out, y_acc);
        if (v_norm2_out != nullptr) *v_norm2_out = total_v_norm2;

        // 5b. Hoisted prolongation P(dxc3, dxcp) -> *dx_f5_out ONCE at primal recovery
        if (do_primal) {
            const int nyf = ny_f_, nxf = nx_f_;
            const bool uc = use_coast_, ut = use_terrain_;
            const double idh2 = inv_dh2_;
            auto lmf = land_mask_f_; auto lmc = land_mask_c_;
            auto htf = h_topo_f_;    auto htc = h_topo_c_;
            auto dxf = *dx_f5_out;

            Kokkos::parallel_for(
                "dualres.h4d_primal_prolong",
                detail::make_dualres_policy_3d(nz, nyf, nxf),
                KOKKOS_LAMBDA(int k, int jf, int if_) {
                    const detail::ProlongStencil st = detail::eval_prolong_stencil(
                        jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                    double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, sp = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        const int cj = st.jc[c], ci = st.ic[c];
                        const double w = st.w[c];
                        s1 += w * dxc3(0, k, cj, ci);
                        s2 += w * dxc3(1, k, cj, ci);
                        s3 += w * dxc3(2, k, cj, ci);
                        s4 += w * dxc3(3, k, cj, ci);
                        if (k == 0) sp += w * dxcp(cj, ci);
                    }
                    dxf(0, k, jf, if_) = (k == 0) ? (scale * sp) : 0.0;
                    dxf(1, k, jf, if_) = scale * s1;
                    dxf(2, k, jf, if_) = scale * s2;
                    dxf(3, k, jf, if_) = scale * s3;
                    dxf(4, k, jf, if_) = scale * s4;
                });
        }
    }

    // Adapter: build coarse perturbations directly by area-averaging a fine-grid echo::State
    //   use_temperature_k: true -> T = (theta_bar + theta_p) * (pi_bar + pi_p); false -> theta_p
    //   use_psfc_pa:       true -> Psfc = p0 * (pi_bar(0) + pi_p(0))^(cp/Rd);   false -> pi_p(0)
    void build_perturbations_from_fine_state(const Grid& fine_grid,
                                             const ReferenceState& fine_ref,
                                             const State& fine_ens_state,
                                             bool use_temperature_k = true,
                                             bool use_psfc_pa = true) {
        const int ne = fine_ens_state.n_ens;
        if (ne < 2 || !initialized_) return;

        CoarseEnsembleMembers coarse("dualres.fine2coarse", ne, nz_, ny_c_, nx_c_);
        const int ng   = fine_grid.cfg.ng;
        const int nyf  = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_, nz = nz_;
        const double cp_rd = double(phys::cp) / double(phys::Rd);
        const double p0_d  = double(phys::p0);

        auto thb = fine_ref.theta_bar;
        auto pib = fine_ref.pi_bar;
        auto thp = fine_ens_state.theta_p;
        auto pip = fine_ens_state.pi_p;
        auto qv  = fine_ens_state.qv;
        auto u   = fine_ens_state.u;
        auto v   = fine_ens_state.v;

        auto cT  = coarse.T;
        auto cQv = coarse.qv;
        auto cU  = coarse.u;
        auto cV  = coarse.v;
        auto cPs = coarse.psfc;

        Kokkos::parallel_for(
            "dualres.restrict_fine_state_3d",
            make_policy_4d({0, 0, 0, 0}, {ne, nz, nyc, nxc}),
            KOKKOS_LAMBDA(int m, int k, int jc, int ic) {
                const int jf0 = (jc * nyf) / nyc;
                const int jf1 = Kokkos::max(jf0 + 1, ((jc + 1) * nyf) / nyc);
                const int if0 = (ic * nxf) / nxc;
                const int if1 = Kokkos::max(if0 + 1, ((ic + 1) * nxf) / nxc);
                double sT = 0.0, sQ = 0.0, sU = 0.0, sV = 0.0;
                int cnt = 0;
                for (int jf = jf0; jf < jf1 && jf < nyf; ++jf) {
                    const int gj = ng + jf;
                    for (int if_ = if0; if_ < if1 && if_ < nxf; ++if_) {
                        const int gi = ng + if_;
                        const double th_tot = static_cast<double>(thb(k, gj, gi) + thp(m, k, gj, gi));
                        const double pi_tot = Kokkos::max(0.05, static_cast<double>(pib(k, gj, gi) + pip(m, k, gj, gi)));
                        sT += use_temperature_k ? (th_tot * pi_tot) : static_cast<double>(thp(m, k, gj, gi));
                        sQ += static_cast<double>(qv(m, k, gj, gi));
                        sU += 0.5 * static_cast<double>(u(m, k, gj, gi) + u(m, k, gj, gi + 1));
                        sV += 0.5 * static_cast<double>(v(m, k, gj, gi) + v(m, k, gj + 1, gi));
                        ++cnt;
                    }
                }
                const double inv_cnt = 1.0 / static_cast<double>(Kokkos::max(1, cnt));
                cT(m, k, jc, ic)  = static_cast<Real>(sT * inv_cnt);
                cQv(m, k, jc, ic) = static_cast<Real>(sQ * inv_cnt);
                cU(m, k, jc, ic)  = static_cast<Real>(sU * inv_cnt);
                cV(m, k, jc, ic)  = static_cast<Real>(sV * inv_cnt);
            });

        Kokkos::parallel_for(
            "dualres.restrict_fine_state_psfc",
            detail::make_dualres_policy_3d(ne, nyc, nxc),
            KOKKOS_LAMBDA(int m, int jc, int ic) {
                const int jf0 = (jc * nyf) / nyc;
                const int jf1 = Kokkos::max(jf0 + 1, ((jc + 1) * nyf) / nyc);
                const int if0 = (ic * nxf) / nxc;
                const int if1 = Kokkos::max(if0 + 1, ((ic + 1) * nxf) / nxc);
                double sP = 0.0;
                int cnt = 0;
                for (int jf = jf0; jf < jf1 && jf < nyf; ++jf) {
                    const int gj = ng + jf;
                    for (int if_ = if0; if_ < if1 && if_ < nxf; ++if_) {
                        const int gi = ng + if_;
                        const double pi0 = Kokkos::max(0.05, static_cast<double>(pib(0, gj, gi) + pip(m, 0, gj, gi)));
                        sP += use_psfc_pa ? (p0_d * Kokkos::pow(pi0, cp_rd))
                                          : static_cast<double>(pip(m, 0, gj, gi));
                        ++cnt;
                    }
                }
                cPs(m, jc, ic) = static_cast<Real>(sP / static_cast<double>(Kokkos::max(1, cnt)));
            });

        build_perturbations(coarse);
    }

    // ------------------------------------------------------------------------
    // Prolongation P: coarse -> fine (3D & 2D)
    // ------------------------------------------------------------------------
    void prolongate_3d(const View3D<double>& x_c, const View3D<double>& x_f) const {
        const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
        const bool uc = use_coast_, ut = use_terrain_;
        const double idh2 = inv_dh2_;
        auto lmf = land_mask_f_; auto lmc = land_mask_c_;
        auto htf = h_topo_f_;    auto htc = h_topo_c_;

        Kokkos::parallel_for(
            "dualres.prolong_3d",
            detail::make_dualres_policy_3d(nz, nyf, nxf),
            KOKKOS_LAMBDA(int k, int jf, int if_) {
                const detail::ProlongStencil st = detail::eval_prolong_stencil(
                    jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                double val = 0.0;
                for (int c = 0; c < 4; ++c) {
                    val += st.w[c] * x_c(k, st.jc[c], st.ic[c]);
                }
                x_f(k, jf, if_) = val;
            });
    }

    void prolongate_2d(const View2D<double>& x_c, const View2D<double>& x_f) const {
        const int nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
        const bool uc = use_coast_, ut = use_terrain_;
        const double idh2 = inv_dh2_;
        auto lmf = land_mask_f_; auto lmc = land_mask_c_;
        auto htf = h_topo_f_;    auto htc = h_topo_c_;

        Kokkos::parallel_for(
            "dualres.prolong_2d",
            detail::make_dualres_policy_2d(nyf, nxf),
            KOKKOS_LAMBDA(int jf, int if_) {
                const detail::ProlongStencil st = detail::eval_prolong_stencil(
                    jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                double val = 0.0;
                for (int c = 0; c < 4; ++c) {
                    val += st.w[c] * x_c(st.jc[c], st.ic[c]);
                }
                x_f(jf, if_) = val;
            });
    }

    // ------------------------------------------------------------------------
    // EXACT Discrete Adjoint Restriction P^T: fine -> coarse (zero-atomic gather!)
    //   Guarantees <P x_c, y_f> == <x_c, P^T y_f> to < 1e-12 (bitwise deterministic!)
    // ------------------------------------------------------------------------
    void restrict_adj_3d(const View3D<double>& y_f, const View3D<double>& y_c) const {
        const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
        const bool uc = use_coast_, ut = use_terrain_;
        const double idh2 = inv_dh2_;
        auto lmf = land_mask_f_; auto lmc = land_mask_c_;
        auto htf = h_topo_f_;    auto htc = h_topo_c_;
        auto jbeg = fine_j_beg_; auto jend = fine_j_end_;
        auto ibeg = fine_i_beg_; auto iend = fine_i_end_;

        Kokkos::parallel_for(
            "dualres.restrict_adj_3d",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int jc, int ic) {
                const int jf0 = jbeg(jc), jf1 = jend(jc);
                const int if0 = ibeg(ic), if1 = iend(ic);
                double acc = 0.0;
                for (int jf = jf0; jf < jf1; ++jf) {
                    for (int if_ = if0; if_ < if1; ++if_) {
                        const detail::ProlongStencil st = detail::eval_prolong_stencil(
                            jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                        double w_hit = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                        }
                        if (w_hit != 0.0) acc += w_hit * y_f(k, jf, if_);
                    }
                }
                y_c(k, jc, ic) = acc;
            });
    }

    void restrict_adj_2d(const View2D<double>& y_f, const View2D<double>& y_c) const {
        const int nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
        const bool uc = use_coast_, ut = use_terrain_;
        const double idh2 = inv_dh2_;
        auto lmf = land_mask_f_; auto lmc = land_mask_c_;
        auto htf = h_topo_f_;    auto htc = h_topo_c_;
        auto jbeg = fine_j_beg_; auto jend = fine_j_end_;
        auto ibeg = fine_i_beg_; auto iend = fine_i_end_;

        Kokkos::parallel_for(
            "dualres.restrict_adj_2d",
            detail::make_dualres_policy_2d(nyc, nxc),
            KOKKOS_LAMBDA(int jc, int ic) {
                const int jf0 = jbeg(jc), jf1 = jend(jc);
                const int if0 = ibeg(ic), if1 = iend(ic);
                double acc = 0.0;
                for (int jf = jf0; jf < jf1; ++jf) {
                    for (int if_ = if0; if_ < if1; ++if_) {
                        const detail::ProlongStencil st = detail::eval_prolong_stencil(
                            jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                        double w_hit = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                        }
                        if (w_hit != 0.0) acc += w_hit * y_f(jf, if_);
                    }
                }
                y_c(jc, ic) = acc;
            });
    }

    void prolongate_fields(const DualResFieldSet& x_c, DualResFieldSet& x_f,
                           double scale = 1.0, bool accumulate = false) const {
        const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
        const bool uc = use_coast_, ut = use_terrain_;
        const double idh2 = inv_dh2_;
        auto lmf = land_mask_f_; auto lmc = land_mask_c_;
        auto htf = h_topo_f_;    auto htc = h_topo_c_;
        auto xc3 = x_c.f3d;      auto xf3 = x_f.f3d;
        auto xcp = x_c.psfc;     auto xfp = x_f.psfc;

        Kokkos::parallel_for(
            "dualres.prolong_fields_3d",
            detail::make_dualres_policy_3d(nz, nyf, nxf),
            KOKKOS_LAMBDA(int k, int jf, int if_) {
                const detail::ProlongStencil st = detail::eval_prolong_stencil(
                    jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const double w = st.w[c];
                    const int cj = st.jc[c], ci = st.ic[c];
                    v0 += w * xc3(0, k, cj, ci);
                    v1 += w * xc3(1, k, cj, ci);
                    v2 += w * xc3(2, k, cj, ci);
                    v3 += w * xc3(3, k, cj, ci);
                }
                if (accumulate) {
                    xf3(0, k, jf, if_) += scale * v0;
                    xf3(1, k, jf, if_) += scale * v1;
                    xf3(2, k, jf, if_) += scale * v2;
                    xf3(3, k, jf, if_) += scale * v3;
                } else {
                    xf3(0, k, jf, if_) = scale * v0;
                    xf3(1, k, jf, if_) = scale * v1;
                    xf3(2, k, jf, if_) = scale * v2;
                    xf3(3, k, jf, if_) = scale * v3;
                }
            });

        Kokkos::parallel_for(
            "dualres.prolong_fields_psfc",
            detail::make_dualres_policy_2d(nyf, nxf),
            KOKKOS_LAMBDA(int jf, int if_) {
                const detail::ProlongStencil st = detail::eval_prolong_stencil(
                    jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                double vp = 0.0;
                for (int c = 0; c < 4; ++c) vp += st.w[c] * xcp(st.jc[c], st.ic[c]);
                if (accumulate) xfp(jf, if_) += scale * vp;
                else            xfp(jf, if_)  = scale * vp;
            });
    }

    void restrict_adj_fields(const DualResFieldSet& y_f, DualResFieldSet& y_c) const {
        const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
        const bool uc = use_coast_, ut = use_terrain_;
        const double idh2 = inv_dh2_;
        auto lmf = land_mask_f_; auto lmc = land_mask_c_;
        auto htf = h_topo_f_;    auto htc = h_topo_c_;
        auto jbeg = fine_j_beg_; auto jend = fine_j_end_;
        auto ibeg = fine_i_beg_; auto iend = fine_i_end_;
        auto yf3 = y_f.f3d;      auto yc3 = y_c.f3d;
        auto yfp = y_f.psfc;     auto ycp = y_c.psfc;

        Kokkos::parallel_for(
            "dualres.restrict_fields_3d",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int jc, int ic) {
                const int jf0 = jbeg(jc), jf1 = jend(jc);
                const int if0 = ibeg(ic), if1 = iend(ic);
                double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                for (int jf = jf0; jf < jf1; ++jf) {
                    for (int if_ = if0; if_ < if1; ++if_) {
                        const detail::ProlongStencil st = detail::eval_prolong_stencil(
                            jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                        double w_hit = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                        }
                        if (w_hit != 0.0) {
                            a0 += w_hit * yf3(0, k, jf, if_);
                            a1 += w_hit * yf3(1, k, jf, if_);
                            a2 += w_hit * yf3(2, k, jf, if_);
                            a3 += w_hit * yf3(3, k, jf, if_);
                        }
                    }
                }
                yc3(0, k, jc, ic) = a0;
                yc3(1, k, jc, ic) = a1;
                yc3(2, k, jc, ic) = a2;
                yc3(3, k, jc, ic) = a3;
            });

        Kokkos::parallel_for(
            "dualres.restrict_fields_psfc",
            detail::make_dualres_policy_2d(nyc, nxc),
            KOKKOS_LAMBDA(int jc, int ic) {
                const int jf0 = jbeg(jc), jf1 = jend(jc);
                const int if0 = ibeg(ic), if1 = iend(ic);
                double ap = 0.0;
                for (int jf = jf0; jf < jf1; ++jf) {
                    for (int if_ = if0; if_ < if1; ++if_) {
                        const detail::ProlongStencil st = detail::eval_prolong_stencil(
                            jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                        double w_hit = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                        }
                        if (w_hit != 0.0) ap += w_hit * yfp(jf, if_);
                    }
                }
                ycp(jc, ic) = ap;
            });
    }

    // ------------------------------------------------------------------------
    // Coarse-Grid Schur Localization L_c^{1/2} & Exact Adjoint L_c^{1/2 T}
    //   P2-DA1: Per-node diagonal normalization in exact transpose order so
    //   diag(L_c) === 1.0 at every coast/island/terrain/stretched-k cell AND
    //   <L^{1/2} x, y> == <x, L^{1/2 T} y> to < 1e-14:
    //     Forward: S_x -> D_x -> S_y -> D_y -> S_z -> D_z
    //     Adjoint: D_z -> S_z -> D_y -> S_y -> D_x -> S_x
    //   Coast/terrain edge blocking is restricted strictly to z_agl <= 1000 m.
    // ------------------------------------------------------------------------
    void apply_L_half_1m_inplace(const View3D<double>& a) const {
        smooth_1m_x_inplace_(a);
        scale_1m_x_inplace_(a);
        smooth_1m_y_inplace_(a);
        scale_1m_y_inplace_(a);
        smooth_1m_z_inplace_(a);
        scale_1m_z_inplace_(a);
    }

    // 2D-only horizontal localization on slice k=0 (S_x -> D_x -> S_y -> D_y) for 2D fields like Psfc
    void apply_L_half_2d_slice0_inplace(const View3D<double>& a) const {
        const int nyc = ny_c_, nxc = nx_c_;
        if (nxc > 1 && beta_x_ > 0.0) {
            auto cx = cx_; auto cpx = cp_x_; auto idx = id_x_;
            auto nx2d = norm_x_;
            for (int p = 0; p < n_passes_; ++p) {
                Kokkos::parallel_for(
                    "dualres.smooth_x_2d_k0",
                    Kokkos::RangePolicy<ExecSpace>(0, nyc),
                    KOKKOS_LAMBDA(int j) {
                        a(0, j, 0) *= idx(j, 0);
                        for (int i = 1; i < nxc; ++i) {
                            a(0, j, i) = (a(0, j, i) + cx(j, i - 1) * a(0, j, i - 1)) * idx(j, i);
                        }
                        for (int i = nxc - 2; i >= 0; --i) {
                            a(0, j, i) -= cpx(j, i) * a(0, j, i + 1);
                        }
                    });
            }
            Kokkos::parallel_for(
                "dualres.scale_x_2d_k0",
                detail::make_dualres_policy_2d(nyc, nxc),
                KOKKOS_LAMBDA(int j, int i) { a(0, j, i) *= nx2d(j, i); });
        }
        if (nyc > 1 && beta_y_ > 0.0) {
            auto cy = cy_; auto cpy = cp_y_; auto idy = id_y_;
            auto ny2d = norm_y_;
            for (int p = 0; p < n_passes_; ++p) {
                Kokkos::parallel_for(
                    "dualres.smooth_y_2d_k0",
                    Kokkos::RangePolicy<ExecSpace>(0, nxc),
                    KOKKOS_LAMBDA(int i) {
                        a(0, 0, i) *= idy(0, i);
                        for (int j = 1; j < nyc; ++j) {
                            a(0, j, i) = (a(0, j, i) + cy(j - 1, i) * a(0, j - 1, i)) * idy(j, i);
                        }
                        for (int j = nyc - 2; j >= 0; --j) {
                            a(0, j, i) -= cpy(j, i) * a(0, j + 1, i);
                        }
                    });
            }
            Kokkos::parallel_for(
                "dualres.scale_y_2d_k0",
                detail::make_dualres_policy_2d(nyc, nxc),
                KOKKOS_LAMBDA(int j, int i) { a(0, j, i) *= ny2d(j, i); });
        }
    }

    void apply_L_half_adj_1m_inplace(const View3D<double>& a) const {
        scale_1m_z_inplace_(a);
        smooth_1m_z_inplace_(a);
        scale_1m_y_inplace_(a);
        smooth_1m_y_inplace_(a);
        scale_1m_x_inplace_(a);
        smooth_1m_x_inplace_(a);
    }

    void apply_L_half_inplace(DualResEnsCtrl& v_ens) const {
        const int ne = v_ens.n_ens();
        for (int m = 0; m < ne; ++m) {
            auto am = Kokkos::subview(v_ens.v, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            apply_L_half_1m_inplace(am);
        }
    }

    void apply_L_half_adj_inplace(DualResEnsCtrl& v_ens) const {
        const int ne = v_ens.n_ens();
        for (int m = 0; m < ne; ++m) {
            auto am = Kokkos::subview(v_ens.v, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            apply_L_half_adj_1m_inplace(am);
        }
    }

    // ------------------------------------------------------------------------
    // Full Dual-Res Control Transform U_e_dual(v_ens) -> dx_f
    //   U_e_dual(v_ens) = P( sum_{m=0}^{M-1} x'_m o (L_c^{1/2} v_m) )
    //   Streams members through alpha_1m_ -> zero mutation of v_ens, zero extra
    //   coarse 3D work buffers!
    // ------------------------------------------------------------------------
    void apply_U_e_dual(const DualResEnsCtrl& v_ens, DualResFieldSet& dx_f,
                        double scale = 1.0, bool accumulate = false) const {
        if (!accumulate) dx_f.zero();
        if (!initialized_ || n_ens_ < 2) return;

        for (int m = 0; m < n_ens_; ++m) {
            auto vm = Kokkos::subview(v_ens.v, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            Kokkos::deep_copy(alpha_1m_, vm);
            apply_L_half_1m_inplace(alpha_1m_);
            prolong_accumulate_member_(m, alpha_1m_, dx_f, scale);
        }
    }

    // ------------------------------------------------------------------------
    // EXACT Discrete Adjoint U_e_dual^T(g_f) -> v_ens_out
    //   (U_e_dual^T g_f)_m = L_c^{1/2 T}( x'_m \cdot (P^T g_f) )
    //   Zero extra coarse 3D buffers; exact to < 1e-12 in both BF16=OFF & BF16=ON!
    // ------------------------------------------------------------------------
    void apply_U_e_dual_adj(const DualResFieldSet& g_f, DualResEnsCtrl& v_ens_out) const {
        v_ens_out.zero();
        if (!initialized_ || n_ens_ < 2) return;

        for (int m = 0; m < n_ens_; ++m) {
            restrict_contract_member_(m, g_f, alpha_1m_);
            apply_L_half_adj_1m_inplace(alpha_1m_);
            auto vm = Kokkos::subview(v_ens_out.v, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            Kokkos::deep_copy(vm, alpha_1m_);
        }
    }

    // Release lazy batched coarse-grid scratch views (also freed automatically on destruction)
    void release_batch_scratch() const {
        work_gc3_  = View4D<double>{};
        work_gcp_  = View2D<double>{};
        work_dxc3_ = View4D<double>{};
        work_dxcp_ = View2D<double>{};
        alpha_bat_ = View4D<double>{};
        batch_m_   = 0;
    }

    // ------------------------------------------------------------------------
    // Hoisted P^T & P + Batched Coalesced Dual-Res Covariance Apply:
    //   dx_f (+)= scale * P( sum_{m=0}^{M-1} x'_m o L_c^{1/2} L_c^{1/2 T} (x'_m \cdot P^T g_f) )
    //   1) Hoists P^T(g_f) ONCE before ensemble batching (M-fold fine-grid read savings)
    //   2) Batches localization sweeps in M-innermost alpha_bat(nz, ny_c, nx_c, BM) layout
    //      with fused multi-pass Thomas + diagonal scaling (100% coalesced X/Y/Z sweeps)
    //   3) Accumulates dx_c on the coarse grid and calls P(dx_c) ONCE after batching
    //   Exact self-adjointness B_ens = B_ens^T preserved to machine precision (< 1e-12).
    // ------------------------------------------------------------------------
    void apply_B_ens_dual(const DualResFieldSet& g_f, DualResFieldSet& dx_f,
                          double scale = 1.0, bool accumulate = false,
                          double* v_norm2_out = nullptr) const {
        if (!accumulate) dx_f.zero();
        if (v_norm2_out != nullptr) *v_norm2_out = 0.0;
        if (!initialized_ || n_ens_ < 2) return;

        const int bm_target = std::min(n_ens_, 8);
        ensure_batch_scratch_(bm_target);

        const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
        const bool uc = use_coast_, ut = use_terrain_;
        const double idh2 = inv_dh2_;
        auto lmf  = land_mask_f_; auto lmc  = land_mask_c_;
        auto htf  = h_topo_f_;    auto htc  = h_topo_c_;
        auto jbeg = fine_j_beg_;  auto jend = fine_j_end_;
        auto ibeg = fine_i_beg_;  auto iend = fine_i_end_;
        auto gf3  = g_f.f3d;      auto gfp  = g_f.psfc;
        auto gc3  = work_gc3_;    auto gcp  = work_gcp_;
        auto dxc3 = work_dxc3_;   auto dxcp = work_dxcp_;

        // 1. Hoisted P^T(g_f) -> (gc3, gcp) ONCE
        Kokkos::parallel_for(
            "dualres.restrict_hoisted_3d",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int jc, int ic) {
                const int jf0 = jbeg(jc), jf1 = jend(jc);
                const int if0 = ibeg(ic), if1 = iend(ic);
                double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, ap = 0.0;
                for (int jf = jf0; jf < jf1; ++jf) {
                    for (int if_ = if0; if_ < if1; ++if_) {
                        const detail::ProlongStencil st = detail::eval_prolong_stencil(
                            jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                        double w_hit = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                        }
                        if (w_hit != 0.0) {
                            a0 += w_hit * gf3(0, k, jf, if_);
                            a1 += w_hit * gf3(1, k, jf, if_);
                            a2 += w_hit * gf3(2, k, jf, if_);
                            a3 += w_hit * gf3(3, k, jf, if_);
                            if (k == 0) ap += w_hit * gfp(jf, if_);
                        }
                    }
                }
                gc3(0, k, jc, ic) = a0;
                gc3(1, k, jc, ic) = a1;
                gc3(2, k, jc, ic) = a2;
                gc3(3, k, jc, ic) = a3;
                if (k == 0) gcp(jc, ic) = ap;
            });

        // 2. Batched coarse-grid contraction -> L_c^{1/2 T} -> L_c^{1/2} -> coarse accumulation
        const double total_v_norm2 = apply_coarse_B_batched_(gc3, gcp, dxc3, dxcp, v_norm2_out != nullptr);
        if (v_norm2_out != nullptr) *v_norm2_out = total_v_norm2;

        // 3. Hoisted P(dxc3, dxcp) -> dx_f ONCE
        auto xf3 = dx_f.f3d;
        auto xfp = dx_f.psfc;
        Kokkos::parallel_for(
            "dualres.prolong_hoisted_3d",
            detail::make_dualres_policy_3d(nz, nyf, nxf),
            KOKKOS_LAMBDA(int k, int jf, int if_) {
                const detail::ProlongStencil st = detail::eval_prolong_stencil(
                    jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, sp = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const int cj = st.jc[c], ci = st.ic[c];
                    const double w = st.w[c];
                    s0 += w * dxc3(0, k, cj, ci);
                    s1 += w * dxc3(1, k, cj, ci);
                    s2 += w * dxc3(2, k, cj, ci);
                    s3 += w * dxc3(3, k, cj, ci);
                    if (k == 0) sp += w * dxcp(cj, ci);
                }
                if (accumulate) {
                    xf3(0, k, jf, if_) += scale * s0;
                    xf3(1, k, jf, if_) += scale * s1;
                    xf3(2, k, jf, if_) += scale * s2;
                    xf3(3, k, jf, if_) += scale * s3;
                    if (k == 0) xfp(jf, if_) += scale * sp;
                } else {
                    xf3(0, k, jf, if_) = scale * s0;
                    xf3(1, k, jf, if_) = scale * s1;
                    xf3(2, k, jf, if_) = scale * s2;
                    xf3(3, k, jf, if_) = scale * s3;
                    if (k == 0) xfp(jf, if_) = scale * sp;
                }
            });
    }

    // Direct ECHO real_case_io.cpp VarPhys::f3 (5, nz, ny_f, nx_f) Adapter:
    //   Maps VarPhys::f3 slots [0=pi(k=0->psfc), 1=theta/T, 2=qv, 3=u, 4=v] directly
    //   with hoisted P^T (ONCE before ensemble batching), coalesced M-innermost coarse
    //   localization sweeps, and hoisted P (ONCE after batching).
    //   Safe when g_f5 aliases dx_f5 (Phase 1 finishes reading g_f5 before Phase 3 writes dx_f5).
    void apply_B_ens_dual_packed5(const View4D<double>& g_f5,
                                  const View4D<double>& dx_f5,
                                  double scale = 1.0,
                                  bool accumulate = false,
                                  double* v_norm2_out = nullptr) const {
        if (v_norm2_out != nullptr) *v_norm2_out = 0.0;
        if (!initialized_ || n_ens_ < 2) {
            if (!accumulate) Kokkos::deep_copy(dx_f5, 0.0);
            return;
        }

        const int bm_target = std::min(n_ens_, 8);
        ensure_batch_scratch_(bm_target);

        const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
        const bool uc = use_coast_, ut = use_terrain_;
        const double idh2 = inv_dh2_;
        auto lmf  = land_mask_f_; auto lmc  = land_mask_c_;
        auto htf  = h_topo_f_;    auto htc  = h_topo_c_;
        auto jbeg = fine_j_beg_;  auto jend = fine_j_end_;
        auto ibeg = fine_i_beg_;  auto iend = fine_i_end_;
        auto gc3  = work_gc3_;    auto gcp  = work_gcp_;
        auto dxc3 = work_dxc3_;   auto dxcp = work_dxcp_;

        // 1. Hoisted P^T(g_f5) -> (gc3, gcp) ONCE (eliminates M-1 redundant fine-grid reads)
        Kokkos::parallel_for(
            "dualres.restrict_hoisted_p5",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int jc, int ic) {
                const int jf0 = jbeg(jc), jf1 = jend(jc);
                const int if0 = ibeg(ic), if1 = iend(ic);
                double g1 = 0.0, g2 = 0.0, g3 = 0.0, g4 = 0.0, gp = 0.0;
                for (int jf = jf0; jf < jf1; ++jf) {
                    for (int if_ = if0; if_ < if1; ++if_) {
                        const detail::ProlongStencil st = detail::eval_prolong_stencil(
                            jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                        double w_hit = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                        }
                        if (w_hit != 0.0) {
                            g1 += w_hit * g_f5(1, k, jf, if_);
                            g2 += w_hit * g_f5(2, k, jf, if_);
                            g3 += w_hit * g_f5(3, k, jf, if_);
                            g4 += w_hit * g_f5(4, k, jf, if_);
                            if (k == 0) gp += w_hit * g_f5(0, 0, jf, if_);
                        }
                    }
                }
                gc3(0, k, jc, ic) = g1;
                gc3(1, k, jc, ic) = g2;
                gc3(2, k, jc, ic) = g3;
                gc3(3, k, jc, ic) = g4;
                if (k == 0) gcp(jc, ic) = gp;
            });

        // 2. Batched coarse-grid contraction -> L_c^{1/2 T} -> L_c^{1/2} -> coarse accumulation
        const double total_v_norm2 = apply_coarse_B_batched_(gc3, gcp, dxc3, dxcp, v_norm2_out != nullptr);
        if (v_norm2_out != nullptr) *v_norm2_out = total_v_norm2;

        // 3. Hoisted P(dxc3, dxcp) -> dx_f5 ONCE (eliminates M-1 fine-grid read-modify-writes)
        Kokkos::parallel_for(
            "dualres.prolong_hoisted_p5",
            detail::make_dualres_policy_3d(nz, nyf, nxf),
            KOKKOS_LAMBDA(int k, int jf, int if_) {
                const detail::ProlongStencil st = detail::eval_prolong_stencil(
                    jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, sp = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const int cj = st.jc[c], ci = st.ic[c];
                    const double w = st.w[c];
                    s1 += w * dxc3(0, k, cj, ci);
                    s2 += w * dxc3(1, k, cj, ci);
                    s3 += w * dxc3(2, k, cj, ci);
                    s4 += w * dxc3(3, k, cj, ci);
                    if (k == 0) sp += w * dxcp(cj, ci);
                }
                if (accumulate) {
                    dx_f5(1, k, jf, if_) += scale * s1;
                    dx_f5(2, k, jf, if_) += scale * s2;
                    dx_f5(3, k, jf, if_) += scale * s3;
                    dx_f5(4, k, jf, if_) += scale * s4;
                    if (k == 0) dx_f5(0, 0, jf, if_) += scale * sp;
                } else {
                    dx_f5(0, k, jf, if_) = (k == 0) ? (scale * sp) : 0.0;
                    dx_f5(1, k, jf, if_) = scale * s1;
                    dx_f5(2, k, jf, if_) = scale * s2;
                    dx_f5(3, k, jf, if_) = scale * s3;
                    dx_f5(4, k, jf, if_) = scale * s4;
                }
            });
    }

    // Accessors
    bool is_initialized() const { return initialized_; }
    bool has_ensemble()   const { return initialized_ && n_ens_ >= 2 && xp_3d_.size() > 0; }
    int nx_f()  const { return nx_f_; }
    int ny_f()  const { return ny_f_; }
    int nz()    const { return nz_; }
    int nx_c()  const { return nx_c_; }
    int ny_c()  const { return ny_c_; }
    int n_ens() const { return n_ens_; }
    double dx_c() const { return dx_c_; }
    double dy_c() const { return dy_c_; }
    double loc_scale() const { return scale_loc_; }
    const DualResConfig& config() const { return cfg_; }
    const View1D<double>& z_levels()     const { return z_levels_; }
    const View4D<StorageReal>& xp_3d()   const { return xp_3d_; }
    const View3D<StorageReal>& xp_psfc() const { return xp_psfc_; }

    uint64_t allocated_vram_bytes() const {
        const auto b = compute_vram_budget_breakdown(nx_c_, ny_c_, nz_, n_ens_, sizeof(StorageReal) == 2);
        const uint64_t n_snaps = (xp_3d_seq_.size() >= 2)
            ? static_cast<uint64_t>(xp_3d_seq_.size())
            : ((xp_3d_t0_snap_.size() > 0) ? 2ULL : 1ULL);
        return n_snaps * (b.pert_3d_bytes + b.pert_psfc_bytes) +
               b.loc_scratch_bytes + b.aux_tables_bytes;
    }

    // Internal GPU streaming ingest & endpoint resolution helpers (public for NVCC lambda rule)
    void stream_ingest_member_gpu_(const Grid& grid,
                                   const ReferenceState& ref,
                                   int m,
                                   bool convert_T_to_theta,
                                   bool convert_ps_to_pi,
                                   bool do_rot_lcc,
                                   const View4D<float>& d_slab3,
                                   const View2D<float>& d_slabp,
                                   const View4D<double>& d_ref3,
                                   const View2D<double>& d_refp,
                                   const View4D<double>& d_sum3,
                                   const View2D<double>& d_sump,
                                   const View4D<StorageReal>& xp3_dst,
                                   const View3D<StorageReal>& xpp_dst) const {
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
        const int ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
        const int b = m * kNumVars3D;
        const double p0_d  = double(phys::p0);
        const double rd_cp = double(phys::Rd) / double(phys::cp);
        const auto proj = grid.proj;
        auto pib   = ref.pi_bar;
        auto lon_v = grid.lon;

        Kokkos::parallel_for(
            "dualres.stream_ingest_3d",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int jc, int ic) {
                const int gj = ng + Kokkos::min(ny - 1, (jc * ny) / nyc);
                const int gi = ng + Kokkos::min(nx - 1, (ic * nx) / nxc);
                double t_val = static_cast<double>(d_slab3(kVarT, k, jc, ic));
                if (convert_T_to_theta) {
                    const double pi_k = Kokkos::max(0.05, static_cast<double>(pib(k, gj, gi)));
                    t_val /= pi_k;
                }
                const double q_val = static_cast<double>(d_slab3(kVarQv, k, jc, ic));
                double u_val = static_cast<double>(d_slab3(kVarU, k, jc, ic));
                double v_val = static_cast<double>(d_slab3(kVarV, k, jc, ic));
                if (do_rot_lcc) {
                    Real ug = Real(0.0), vg = Real(0.0);
                    proj.earth_to_grid_wind(static_cast<Real>(u_val), static_cast<Real>(v_val),
                                            static_cast<double>(lon_v(gj, gi)), ug, vg);
                    u_val = static_cast<double>(ug);
                    v_val = static_cast<double>(vg);
                }
                if (m == 0) {
                    d_ref3(0, k, jc, ic) = t_val;
                    d_ref3(1, k, jc, ic) = q_val;
                    d_ref3(2, k, jc, ic) = u_val;
                    d_ref3(3, k, jc, ic) = v_val;
                    xp3_dst(b + 0, k, jc, ic) = StorageReal(0.0f);
                    xp3_dst(b + 1, k, jc, ic) = StorageReal(0.0f);
                    xp3_dst(b + 2, k, jc, ic) = StorageReal(0.0f);
                    xp3_dst(b + 3, k, jc, ic) = StorageReal(0.0f);
                } else {
                    const double d0 = t_val - d_ref3(0, k, jc, ic);
                    const double d1 = q_val - d_ref3(1, k, jc, ic);
                    const double d2 = u_val - d_ref3(2, k, jc, ic);
                    const double d3 = v_val - d_ref3(3, k, jc, ic);
                    d_sum3(0, k, jc, ic) += d0;
                    d_sum3(1, k, jc, ic) += d1;
                    d_sum3(2, k, jc, ic) += d2;
                    d_sum3(3, k, jc, ic) += d3;
                    xp3_dst(b + 0, k, jc, ic) = StorageReal(static_cast<float>(d0));
                    xp3_dst(b + 1, k, jc, ic) = StorageReal(static_cast<float>(d1));
                    xp3_dst(b + 2, k, jc, ic) = StorageReal(static_cast<float>(d2));
                    xp3_dst(b + 3, k, jc, ic) = StorageReal(static_cast<float>(d3));
                }
            });

        Kokkos::parallel_for(
            "dualres.stream_ingest_psfc",
            detail::make_dualres_policy_2d(nyc, nxc),
            KOKKOS_LAMBDA(int jc, int ic) {
                double p_val = static_cast<double>(d_slabp(jc, ic));
                if (convert_ps_to_pi) {
                    p_val = Kokkos::pow(Kokkos::max(1000.0, p_val) / p0_d, rd_cp);
                }
                if (m == 0) {
                    d_refp(jc, ic) = p_val;
                    xpp_dst(0, jc, ic) = StorageReal(0.0f);
                } else {
                    const double dp = p_val - d_refp(jc, ic);
                    d_sump(jc, ic) += dp;
                    xpp_dst(m, jc, ic) = StorageReal(static_cast<float>(dp));
                }
            });
    }

    void stream_finalize_center_gpu_(int ne,
                                     double inv_ne,
                                     double norm_p,
                                     const View4D<double>& d_sum3,
                                     const View2D<double>& d_sump,
                                     const View4D<StorageReal>& xp3_dst,
                                     const View3D<StorageReal>& xpp_dst) const {
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
        Kokkos::parallel_for(
            "dualres.stream_center_3d",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int jc, int ic) {
                const double mu0 = d_sum3(0, k, jc, ic) * inv_ne;
                const double mu1 = d_sum3(1, k, jc, ic) * inv_ne;
                const double mu2 = d_sum3(2, k, jc, ic) * inv_ne;
                const double mu3 = d_sum3(3, k, jc, ic) * inv_ne;
                for (int m = 0; m < ne; ++m) {
                    const int b = m * 4;
                    const double v0 = (static_cast<double>(static_cast<float>(xp3_dst(b + 0, k, jc, ic))) - mu0) * norm_p;
                    const double v1 = (static_cast<double>(static_cast<float>(xp3_dst(b + 1, k, jc, ic))) - mu1) * norm_p;
                    const double v2 = (static_cast<double>(static_cast<float>(xp3_dst(b + 2, k, jc, ic))) - mu2) * norm_p;
                    const double v3 = (static_cast<double>(static_cast<float>(xp3_dst(b + 3, k, jc, ic))) - mu3) * norm_p;
                    xp3_dst(b + 0, k, jc, ic) = StorageReal(static_cast<float>(v0));
                    xp3_dst(b + 1, k, jc, ic) = StorageReal(static_cast<float>(v1));
                    xp3_dst(b + 2, k, jc, ic) = StorageReal(static_cast<float>(v2));
                    xp3_dst(b + 3, k, jc, ic) = StorageReal(static_cast<float>(v3));
                }
            });

        Kokkos::parallel_for(
            "dualres.stream_center_psfc",
            detail::make_dualres_policy_2d(nyc, nxc),
            KOKKOS_LAMBDA(int jc, int ic) {
                const double mup = d_sump(jc, ic) * inv_ne;
                for (int m = 0; m < ne; ++m) {
                    const double vp = (static_cast<double>(static_cast<float>(xpp_dst(m, jc, ic))) - mup) * norm_p;
                    xpp_dst(m, jc, ic) = StorageReal(static_cast<float>(vp));
                }
            });
    }

    void resolve_endpoint_views_(bool end_slot,
                                 View4D<StorageReal>& xp3_a,
                                 View4D<StorageReal>& xp3_b,
                                 View3D<StorageReal>& xpp_a,
                                 View3D<StorageReal>& xpp_b,
                                 double& wa,
                                 double& wb,
                                 double& psc) const {
        if (xp_3d_seq_.size() >= 2 && has_4d_window_) {
            const int i0 = end_slot ? t1_idx0_ : t0_idx0_;
            const int i1 = end_slot ? t1_idx1_ : t0_idx1_;
            xp3_a = xp_3d_seq_[static_cast<size_t>(i0)];
            xp3_b = xp_3d_seq_[static_cast<size_t>(i1)];
            xpp_a = xp_psfc_seq_[static_cast<size_t>(i0)];
            xpp_b = xp_psfc_seq_[static_cast<size_t>(i1)];
            wa    = end_slot ? t1_w0_ : t0_w0_;
            wb    = end_slot ? t1_w1_ : t0_w1_;
            psc   = pert_scale_;
        } else if (!end_slot && xp_3d_t0_snap_.size() > 0 && n_ens_t0_snap_ == n_ens_) {
            xp3_a = xp_3d_t0_snap_;
            xp3_b = xp_3d_t0_snap_;
            xpp_a = xp_psfc_t0_snap_;
            xpp_b = xp_psfc_t0_snap_;
            wa    = 1.0;
            wb    = 0.0;
            psc   = pert_scale_t0_snap_;
        } else {
            xp3_a = xp_3d_;
            xp3_b = xp_3d_;
            xpp_a = xp_psfc_;
            xpp_b = xp_psfc_;
            wa    = 1.0;
            wb    = 0.0;
            psc   = pert_scale_;
        }
    }

    // Internal Kokkos kernel helpers (public for NVCC extended __host__ __device__ lambda rule)
    static void build_support_ranges_1d_(int n_f, int n_c,
                                         View1D<int>& d_beg, View1D<int>& d_end) {
        auto h_beg = Kokkos::create_mirror_view(d_beg);
        auto h_end = Kokkos::create_mirror_view(d_end);
        for (int ic = 0; ic < n_c; ++ic) {
            h_beg(ic) = n_f;
            h_end(ic) = 0;
        }
        for (int if_ = 0; if_ < n_f; ++if_) {
            int c0 = 0, c1 = 0;
            double w = 0.0;
            detail::fine_to_coarse_1d(if_, n_f, n_c, c0, c1, w);
            h_beg(c0) = std::min(h_beg(c0), if_);
            h_end(c0) = std::max(h_end(c0), if_ + 1);
            h_beg(c1) = std::min(h_beg(c1), if_);
            h_end(c1) = std::max(h_end(c1), if_ + 1);
        }
        for (int ic = 0; ic < n_c; ++ic) {
            if (h_beg(ic) > h_end(ic)) {
                h_beg(ic) = 0;
                h_end(ic) = 0;
            }
        }
        Kokkos::deep_copy(d_beg, h_beg);
        Kokkos::deep_copy(d_end, h_end);
    }

    void coarsen_2d_avg_(const View2D<Real>& fine_v, View2D<Real>& coarse_v,
                         bool threshold_mask) const {
        const int nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
        Kokkos::parallel_for(
            "dualres.coarsen_2d",
            detail::make_dualres_policy_2d(nyc, nxc),
            KOKKOS_LAMBDA(int jc, int ic) {
                const int jf0 = (jc * nyf) / nyc;
                const int jf1 = Kokkos::max(jf0 + 1, ((jc + 1) * nyf) / nyc);
                const int if0 = (ic * nxf) / nxc;
                const int if1 = Kokkos::max(if0 + 1, ((ic + 1) * nxf) / nxc);
                double sum = 0.0;
                int cnt = 0;
                for (int jf = jf0; jf < jf1 && jf < nyf; ++jf) {
                    for (int if_ = if0; if_ < if1 && if_ < nxf; ++if_) {
                        sum += static_cast<double>(fine_v(jf, if_));
                        ++cnt;
                    }
                }
                const double avg = sum / static_cast<double>(Kokkos::max(1, cnt));
                coarse_v(jc, ic) = threshold_mask ? ((avg >= 0.5) ? Real(1.0) : Real(0.0))
                                                  : static_cast<Real>(avg);
            });
    }

    static void compute_1d_diag_norms_(int n, const double* w, const double* cp, const double* id,
                                       int n_passes, double* out_norm) {
        if (n <= 1) {
            if (n == 1) out_norm[0] = 1.0;
            return;
        }
        bool any_w = false;
        for (int i = 0; i < n - 1; ++i) {
            if (w[i] > 0.0) { any_w = true; break; }
        }
        if (!any_w || n_passes <= 0) {
            for (int i = 0; i < n; ++i) out_norm[i] = 1.0;
            return;
        }
        std::vector<double> v(static_cast<size_t>(n), 0.0);
        for (int i0 = 0; i0 < n; ++i0) {
            std::fill(v.begin(), v.end(), 0.0);
            v[static_cast<size_t>(i0)] = 1.0;
            for (int p = 0; p < n_passes; ++p) {
                v[0] *= id[0];
                for (int i = 1; i < n; ++i) {
                    v[static_cast<size_t>(i)] =
                        (v[static_cast<size_t>(i)] + w[i - 1] * v[static_cast<size_t>(i - 1)]) * id[i];
                }
                for (int i = n - 2; i >= 0; --i) {
                    v[static_cast<size_t>(i)] -= cp[i] * v[static_cast<size_t>(i + 1)];
                }
            }
            double s2 = 0.0;
            for (int i = 0; i < n; ++i) s2 += v[static_cast<size_t>(i)] * v[static_cast<size_t>(i)];
            out_norm[i0] = (s2 > 1.0e-30) ? (1.0 / std::sqrt(s2)) : 1.0;
        }
    }

    void build_coarse_localization_(const View1D<double>& z_levels_m) {
        const double denom_p = 4.0 * static_cast<double>(n_passes_);
        const double lh = std::max(0.0, cfg_.horiz_loc_m);
        const double lz = std::max(0.0, cfg_.vert_loc_m);
        beta_x_ = (nx_c_ > 1 && lh > 0.0) ? ((lh * lh) / (denom_p * dx_c_ * dx_c_)) : 0.0;
        beta_y_ = (ny_c_ > 1 && lh > 0.0) ? ((lh * lh) / (denom_p * dy_c_ * dy_c_)) : 0.0;
        const double lz2 = (nz_ > 1 && lz > 0.0) ? ((lz * lz) / denom_p) : 0.0;

        // P2-DA1: Restrict coast/terrain edge blocking strictly to z_agl <= 1000 m
        auto h_z = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, z_levels_);
        k_bl_max_ = -1;
        for (int k = 0; k < nz_; ++k) {
            if (h_z(k) <= 1000.0) k_bl_max_ = k;
        }

        // Unmasked 1D horizontal Thomas factors & per-node norms for aloft levels (z_agl > 1000 m)
        std::vector<double> wx_aloft_vec(static_cast<size_t>(std::max(0, nx_c_ - 1)), beta_x_);
        std::vector<double> wy_aloft_vec(static_cast<size_t>(std::max(0, ny_c_ - 1)), beta_y_);
        View1D<double> wx_aloft_tmp, wy_aloft_tmp;
        detail::precompute_thomas_1d(wx_aloft_vec, wx_aloft_tmp, cp_x_aloft_, id_x_aloft_);
        detail::precompute_thomas_1d(wy_aloft_vec, wy_aloft_tmp, cp_y_aloft_, id_y_aloft_);

        norm_x_aloft_ = View1D<double>("dualres.norm_x_aloft", std::max(1, nx_c_));
        norm_y_aloft_ = View1D<double>("dualres.norm_y_aloft", std::max(1, ny_c_));
        auto h_cpx_a = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cp_x_aloft_);
        auto h_idx_a = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, id_x_aloft_);
        auto h_cpy_a = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cp_y_aloft_);
        auto h_idy_a = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, id_y_aloft_);
        auto h_nx_a  = Kokkos::create_mirror_view(norm_x_aloft_);
        auto h_ny_a  = Kokkos::create_mirror_view(norm_y_aloft_);
        compute_1d_diag_norms_(nx_c_, wx_aloft_vec.data(), h_cpx_a.data(), h_idx_a.data(), n_passes_, h_nx_a.data());
        compute_1d_diag_norms_(ny_c_, wy_aloft_vec.data(), h_cpy_a.data(), h_idy_a.data(), n_passes_, h_ny_a.data());
        Kokkos::deep_copy(norm_x_aloft_, h_nx_a);
        Kokkos::deep_copy(norm_y_aloft_, h_ny_a);

        // Horizontal 2D symmetric edge conductances & precomputed Thomas factors (BL k <= k_bl_max_)
        cx_     = View2D<double>("dualres.cx",     ny_c_, std::max(1, nx_c_ - 1));
        cy_     = View2D<double>("dualres.cy",     std::max(1, ny_c_ - 1), nx_c_);
        cp_x_   = View2D<double>("dualres.cp_x",   ny_c_, nx_c_);
        id_x_   = View2D<double>("dualres.id_x",   ny_c_, nx_c_);
        cp_y_   = View2D<double>("dualres.cp_y",   ny_c_, nx_c_);
        id_y_   = View2D<double>("dualres.id_y",   ny_c_, nx_c_);
        norm_x_ = View2D<double>("dualres.norm_x", ny_c_, nx_c_);
        norm_y_ = View2D<double>("dualres.norm_y", ny_c_, nx_c_);

        const int nyc = ny_c_, nxc = nx_c_;
        const double bx = beta_x_, by = beta_y_, idh2 = inv_dh2_;
        const bool uc = use_coast_, ut = use_terrain_;
        auto lmc = land_mask_c_;
        auto htc = h_topo_c_;
        auto cx  = cx_;
        auto cy  = cy_;

        Kokkos::parallel_for(
            "dualres.loc_edges",
            detail::make_dualres_policy_2d(nyc, nxc),
            KOKKOS_LAMBDA(int j, int i) {
                const bool l0 = uc ? (static_cast<double>(lmc(j, i)) > 0.5) : false;
                const double h0 = ut ? static_cast<double>(htc(j, i)) : 0.0;
                if (i < nxc - 1) {
                    double m = 1.0;
                    if (uc && ((static_cast<double>(lmc(j, i + 1)) > 0.5) != l0)) m = 0.0;
                    if (ut && m > 0.0) {
                        const double dh = static_cast<double>(htc(j, i + 1)) - h0;
                        m *= Kokkos::exp(-dh * dh * idh2);
                    }
                    cx(j, i) = bx * m;
                }
                if (j < nyc - 1) {
                    double m = 1.0;
                    if (uc && ((static_cast<double>(lmc(j + 1, i)) > 0.5) != l0)) m = 0.0;
                    if (ut && m > 0.0) {
                        const double dh = static_cast<double>(htc(j + 1, i)) - h0;
                        m *= Kokkos::exp(-dh * dh * idh2);
                    }
                    cy(j, i) = by * m;
                }
            });

        // Precompute 2D Thomas factors along X (parallel over j) and Y (parallel over i)
        auto cpx = cp_x_; auto idx = id_x_;
        Kokkos::parallel_for("dualres.thomas_x_pre", nyc, KOKKOS_LAMBDA(int j) {
            if (nxc <= 1) {
                idx(j, 0) = 1.0;
                cpx(j, 0) = 0.0;
                return;
            }
            const double w0 = cx(j, 0);
            idx(j, 0) = 1.0 / (1.0 + w0);
            cpx(j, 0) = -w0 * idx(j, 0);
            for (int i = 1; i < nxc; ++i) {
                const double wl = cx(j, i - 1);
                const double wr = (i < nxc - 1) ? cx(j, i) : 0.0;
                idx(j, i) = 1.0 / (1.0 + wl + wr + wl * cpx(j, i - 1));
                cpx(j, i) = -wr * idx(j, i);
            }
        });

        auto cpy = cp_y_; auto idy = id_y_;
        Kokkos::parallel_for("dualres.thomas_y_pre", nxc, KOKKOS_LAMBDA(int i) {
            if (nyc <= 1) {
                idy(0, i) = 1.0;
                cpy(0, i) = 0.0;
                return;
            }
            const double w0 = cy(0, i);
            idy(0, i) = 1.0 / (1.0 + w0);
            cpy(0, i) = -w0 * idy(0, i);
            for (int j = 1; j < nyc; ++j) {
                const double wl = cy(j - 1, i);
                const double wr = (j < nyc - 1) ? cy(j, i) : 0.0;
                idy(j, i) = 1.0 / (1.0 + wl + wr + wl * cpy(j - 1, i));
                cpy(j, i) = -wr * idy(j, i);
            }
        });

        // Exact per-node 2D diagonal normalization norm_x_(j,i), norm_y_(j,i) (P2-DA1)
        auto h_cx  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cx_);
        auto h_cpx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cp_x_);
        auto h_idx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, id_x_);
        auto h_cy  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cy_);
        auto h_cpy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cp_y_);
        auto h_idy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, id_y_);
        auto h_nx  = Kokkos::create_mirror_view(norm_x_);
        auto h_ny  = Kokkos::create_mirror_view(norm_y_);

        {
            std::vector<double> w_row(static_cast<size_t>(std::max(1, nxc - 1)));
            std::vector<double> cp_row(static_cast<size_t>(std::max(1, nxc)));
            std::vector<double> id_row(static_cast<size_t>(std::max(1, nxc)));
            std::vector<double> nr_row(static_cast<size_t>(std::max(1, nxc)));
            for (int j = 0; j < nyc; ++j) {
                bool uniform = true;
                for (int i = 0; i < nxc - 1; ++i) {
                    w_row[static_cast<size_t>(i)] = h_cx(j, i);
                    if (std::abs(h_cx(j, i) - beta_x_) > 1.0e-12 * std::max(1.0, beta_x_)) uniform = false;
                }
                if (uniform) {
                    for (int i = 0; i < nxc; ++i) h_nx(j, i) = h_nx_a(i);
                } else {
                    for (int i = 0; i < nxc; ++i) {
                        cp_row[static_cast<size_t>(i)] = h_cpx(j, i);
                        id_row[static_cast<size_t>(i)] = h_idx(j, i);
                    }
                    compute_1d_diag_norms_(nxc, w_row.data(), cp_row.data(), id_row.data(), n_passes_, nr_row.data());
                    for (int i = 0; i < nxc; ++i) h_nx(j, i) = nr_row[static_cast<size_t>(i)];
                }
            }
        }
        {
            std::vector<double> w_col(static_cast<size_t>(std::max(1, nyc - 1)));
            std::vector<double> cp_col(static_cast<size_t>(std::max(1, nyc)));
            std::vector<double> id_col(static_cast<size_t>(std::max(1, nyc)));
            std::vector<double> nr_col(static_cast<size_t>(std::max(1, nyc)));
            for (int i = 0; i < nxc; ++i) {
                bool uniform = true;
                for (int j = 0; j < nyc - 1; ++j) {
                    w_col[static_cast<size_t>(j)] = h_cy(j, i);
                    if (std::abs(h_cy(j, i) - beta_y_) > 1.0e-12 * std::max(1.0, beta_y_)) uniform = false;
                }
                if (uniform) {
                    for (int j = 0; j < nyc; ++j) h_ny(j, i) = h_ny_a(j);
                } else {
                    for (int j = 0; j < nyc; ++j) {
                        cp_col[static_cast<size_t>(j)] = h_cpy(j, i);
                        id_col[static_cast<size_t>(j)] = h_idy(j, i);
                    }
                    compute_1d_diag_norms_(nyc, w_col.data(), cp_col.data(), id_col.data(), n_passes_, nr_col.data());
                    for (int j = 0; j < nyc; ++j) h_ny(j, i) = nr_col[static_cast<size_t>(j)];
                }
            }
        }
        Kokkos::deep_copy(norm_x_, h_nx);
        Kokkos::deep_copy(norm_y_, h_ny);

        // Vertical 1D symmetric Thomas factors & exact per-level 1/sqrt(diag(L_z)_k) (P2-DA1)
        std::vector<double> wz_vec(static_cast<size_t>(std::max(0, nz_ - 1)), 0.0);
        if (nz_ > 1 && lz2 > 0.0) {
            auto h_z_in = (z_levels_m.extent_int(0) >= nz_)
                ? Kokkos::create_mirror_view_and_copy(HostMemSpace{}, z_levels_m)
                : h_z;
            for (int k = 0; k < nz_ - 1; ++k) {
                const double dz_k = std::max(10.0, std::abs(h_z_in(k + 1) - h_z_in(k)));
                wz_vec[static_cast<size_t>(k)] = lz2 / (dz_k * dz_k);
            }
        }
        detail::precompute_thomas_1d(wz_vec, wz_, cp_z_, id_z_);

        norm_z_ = View1D<double>("dualres.norm_z", std::max(1, nz_));
        auto h_cpz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cp_z_);
        auto h_idz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, id_z_);
        auto h_nz  = Kokkos::create_mirror_view(norm_z_);
        compute_1d_diag_norms_(nz_, wz_vec.data(), h_cpz.data(), h_idz.data(), n_passes_, h_nz.data());
        Kokkos::deep_copy(norm_z_, h_nz);

        // Representative interior normalization scalar for diagnostics/accessors
        const double gx = (nx_c_ > 0) ? h_nx_a(nx_c_ / 2) : 1.0;
        const double gy = (ny_c_ > 0) ? h_ny_a(ny_c_ / 2) : 1.0;
        const double gz = (nz_ > 0)   ? h_nz(nz_ / 2)     : 1.0;
        scale_loc_ = gx * gy * gz;
    }

    void scale_1m_x_inplace_(const View3D<double>& a) const {
        if (nx_c_ <= 1 || beta_x_ <= 0.0) return;
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_, kbl = k_bl_max_;
        auto nx2d = norm_x_;
        auto nxa  = norm_x_aloft_;
        Kokkos::parallel_for(
            "dualres.scale_x_1m",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                a(k, j, i) *= (k <= kbl) ? nx2d(j, i) : nxa(i);
            });
    }

    void scale_1m_y_inplace_(const View3D<double>& a) const {
        if (ny_c_ <= 1 || beta_y_ <= 0.0) return;
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_, kbl = k_bl_max_;
        auto ny2d = norm_y_;
        auto nya  = norm_y_aloft_;
        Kokkos::parallel_for(
            "dualres.scale_y_1m",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                a(k, j, i) *= (k <= kbl) ? ny2d(j, i) : nya(j);
            });
    }

    void scale_1m_z_inplace_(const View3D<double>& a) const {
        if (nz_ <= 1 || cfg_.vert_loc_m <= 0.0) return;
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
        auto nzv = norm_z_;
        Kokkos::parallel_for(
            "dualres.scale_z_1m",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                a(k, j, i) *= nzv(k);
            });
    }

    void smooth_1m_x_inplace_(const View3D<double>& a) const {
        if (nx_c_ <= 1 || beta_x_ <= 0.0) return;
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_, kbl = k_bl_max_;
        const double bx = beta_x_;
        auto cx = cx_; auto cpx = cp_x_; auto idx = id_x_;
        auto cpxa = cp_x_aloft_; auto idxa = id_x_aloft_;
        for (int p = 0; p < n_passes_; ++p) {
            Kokkos::parallel_for(
                "dualres.smooth_x_1m",
                detail::make_dualres_policy_2d(nz, nyc),
                KOKKOS_LAMBDA(int k, int j) {
                    if (k <= kbl) {
                        a(k, j, 0) *= idx(j, 0);
                        for (int i = 1; i < nxc; ++i) {
                            a(k, j, i) = (a(k, j, i) + cx(j, i - 1) * a(k, j, i - 1)) * idx(j, i);
                        }
                        for (int i = nxc - 2; i >= 0; --i) {
                            a(k, j, i) -= cpx(j, i) * a(k, j, i + 1);
                        }
                    } else {
                        a(k, j, 0) *= idxa(0);
                        for (int i = 1; i < nxc; ++i) {
                            a(k, j, i) = (a(k, j, i) + bx * a(k, j, i - 1)) * idxa(i);
                        }
                        for (int i = nxc - 2; i >= 0; --i) {
                            a(k, j, i) -= cpxa(i) * a(k, j, i + 1);
                        }
                    }
                });
        }
    }

    void smooth_1m_y_inplace_(const View3D<double>& a) const {
        if (ny_c_ <= 1 || beta_y_ <= 0.0) return;
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_, kbl = k_bl_max_;
        const double by = beta_y_;
        auto cy = cy_; auto cpy = cp_y_; auto idy = id_y_;
        auto cpya = cp_y_aloft_; auto idya = id_y_aloft_;
        for (int p = 0; p < n_passes_; ++p) {
            Kokkos::parallel_for(
                "dualres.smooth_y_1m",
                detail::make_dualres_policy_2d(nz, nxc),
                KOKKOS_LAMBDA(int k, int i) {
                    if (k <= kbl) {
                        a(k, 0, i) *= idy(0, i);
                        for (int j = 1; j < nyc; ++j) {
                            a(k, j, i) = (a(k, j, i) + cy(j - 1, i) * a(k, j - 1, i)) * idy(j, i);
                        }
                        for (int j = nyc - 2; j >= 0; --j) {
                            a(k, j, i) -= cpy(j, i) * a(k, j + 1, i);
                        }
                    } else {
                        a(k, 0, i) *= idya(0);
                        for (int j = 1; j < nyc; ++j) {
                            a(k, j, i) = (a(k, j, i) + by * a(k, j - 1, i)) * idya(j);
                        }
                        for (int j = nyc - 2; j >= 0; --j) {
                            a(k, j, i) -= cpya(j) * a(k, j + 1, i);
                        }
                    }
                });
        }
    }

    void smooth_1m_z_inplace_(const View3D<double>& a) const {
        if (nz_ <= 1 || cfg_.vert_loc_m <= 0.0) return;
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
        auto wz = wz_; auto cpz = cp_z_; auto idz = id_z_;
        for (int p = 0; p < n_passes_; ++p) {
            Kokkos::parallel_for(
                "dualres.smooth_z_1m",
                detail::make_dualres_policy_2d(nyc, nxc),
                KOKKOS_LAMBDA(int j, int i) {
                    a(0, j, i) *= idz(0);
                    for (int k = 1; k < nz; ++k) {
                        a(k, j, i) = (a(k, j, i) + wz(k - 1) * a(k - 1, j, i)) * idz(k);
                    }
                    for (int k = nz - 2; k >= 0; --k) {
                        a(k, j, i) -= cpz(k) * a(k + 1, j, i);
                    }
                });
        }
    }

    // Fused P^T(g_f) contracted with member m's perturbations -> alpha_out(nz, ny_c, nx_c)
    void restrict_contract_member_(int m, const DualResFieldSet& g_f,
                                   const View3D<double>& alpha_out) const {
        const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
        const int b  = m * kNumVars3D;
        const bool uc = use_coast_, ut = use_terrain_;
        const double idh2 = inv_dh2_;
        const double psc  = pert_scale_;
        auto lmf  = land_mask_f_; auto lmc  = land_mask_c_;
        auto htf  = h_topo_f_;    auto htc  = h_topo_c_;
        auto jbeg = fine_j_beg_;  auto jend = fine_j_end_;
        auto ibeg = fine_i_beg_;  auto iend = fine_i_end_;
        auto gf3  = g_f.f3d;      auto gfp  = g_f.psfc;
        auto xp3  = xp_3d_;       auto xpp  = xp_psfc_;

        Kokkos::parallel_for(
            "dualres.restrict_contract_1m",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int jc, int ic) {
                const int jf0 = jbeg(jc), jf1 = jend(jc);
                const int if0 = ibeg(ic), if1 = iend(ic);
                double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0, gp = 0.0;
                for (int jf = jf0; jf < jf1; ++jf) {
                    for (int if_ = if0; if_ < if1; ++if_) {
                        const detail::ProlongStencil st = detail::eval_prolong_stencil(
                            jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                        double w_hit = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                        }
                        if (w_hit != 0.0) {
                            g0 += w_hit * gf3(0, k, jf, if_);
                            g1 += w_hit * gf3(1, k, jf, if_);
                            g2 += w_hit * gf3(2, k, jf, if_);
                            g3 += w_hit * gf3(3, k, jf, if_);
                            if (k == 0) gp += w_hit * gfp(jf, if_);
                        }
                    }
                }
                double val = static_cast<double>(static_cast<float>(xp3(b + 0, k, jc, ic))) * g0 +
                             static_cast<double>(static_cast<float>(xp3(b + 1, k, jc, ic))) * g1 +
                             static_cast<double>(static_cast<float>(xp3(b + 2, k, jc, ic))) * g2 +
                             static_cast<double>(static_cast<float>(xp3(b + 3, k, jc, ic))) * g3;
                if (k == 0) {
                    val += static_cast<double>(static_cast<float>(xpp(m, jc, ic))) * gp;
                }
                alpha_out(k, jc, ic) = psc * val;
            });
    }

    // Fused dx_f += scale * P( x'_m o alpha_in )
    void prolong_accumulate_member_(int m, const View3D<double>& alpha_in,
                                    DualResFieldSet& dx_f, double scale) const {
        const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
        const int b  = m * kNumVars3D;
        const bool uc = use_coast_, ut = use_terrain_;
        const double idh2 = inv_dh2_;
        const double eff_scale = scale * pert_scale_;
        auto lmf = land_mask_f_; auto lmc = land_mask_c_;
        auto htf = h_topo_f_;    auto htc = h_topo_c_;
        auto xf3 = dx_f.f3d;     auto xfp = dx_f.psfc;
        auto xp3 = xp_3d_;       auto xpp = xp_psfc_;

        Kokkos::parallel_for(
            "dualres.prolong_acc_3d_1m",
            detail::make_dualres_policy_3d(nz, nyf, nxf),
            KOKKOS_LAMBDA(int k, int jf, int if_) {
                const detail::ProlongStencil st = detail::eval_prolong_stencil(
                    jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const int cj = st.jc[c], ci = st.ic[c];
                    const double wa = st.w[c] * alpha_in(k, cj, ci);
                    s0 += wa * static_cast<double>(static_cast<float>(xp3(b + 0, k, cj, ci)));
                    s1 += wa * static_cast<double>(static_cast<float>(xp3(b + 1, k, cj, ci)));
                    s2 += wa * static_cast<double>(static_cast<float>(xp3(b + 2, k, cj, ci)));
                    s3 += wa * static_cast<double>(static_cast<float>(xp3(b + 3, k, cj, ci)));
                }
                xf3(0, k, jf, if_) += eff_scale * s0;
                xf3(1, k, jf, if_) += eff_scale * s1;
                xf3(2, k, jf, if_) += eff_scale * s2;
                xf3(3, k, jf, if_) += eff_scale * s3;
            });

        Kokkos::parallel_for(
            "dualres.prolong_acc_psfc_1m",
            detail::make_dualres_policy_2d(nyf, nxf),
            KOKKOS_LAMBDA(int jf, int if_) {
                const detail::ProlongStencil st = detail::eval_prolong_stencil(
                    jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                double sp = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const int cj = st.jc[c], ci = st.ic[c];
                    sp += st.w[c] * alpha_in(0, cj, ci) *
                          static_cast<double>(static_cast<float>(xpp(m, cj, ci)));
                }
                xfp(jf, if_) += eff_scale * sp;
            });
    }

    // Batched M-innermost coalesced coarse-grid localization helpers (public for NVCC extended lambda rule)
    void ensure_batch_scratch_(int bm_target) const {
        const int bm = std::max(1, bm_target);
        if (work_gc3_.extent_int(1) != nz_ || work_gc3_.extent_int(2) != ny_c_ || work_gc3_.extent_int(3) != nx_c_) {
            work_gc3_  = View4D<double>("dualres.work_gc3",  kNumVars3D, nz_, ny_c_, nx_c_);
            work_gcp_  = View2D<double>("dualres.work_gcp",  ny_c_, nx_c_);
            work_dxc3_ = View4D<double>("dualres.work_dxc3", kNumVars3D, nz_, ny_c_, nx_c_);
            work_dxcp_ = View2D<double>("dualres.work_dxcp", ny_c_, nx_c_);
        }
        if (alpha_bat_.extent_int(0) != nz_ || alpha_bat_.extent_int(1) != ny_c_ ||
            alpha_bat_.extent_int(2) != nx_c_ || alpha_bat_.extent_int(3) != bm) {
            alpha_bat_ = View4D<double>("dualres.alpha_bat", nz_, ny_c_, nx_c_, bm);
            batch_m_   = bm;
        }
    }

    void smooth_scale_batch_x_(const View4D<double>& a, int b_cnt, bool adj) const {
        if (nx_c_ <= 1 || beta_x_ <= 0.0) return;
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_, kbl = k_bl_max_, np = n_passes_;
        const double bx = beta_x_;
        auto cx = cx_; auto cpx = cp_x_; auto idx = id_x_;
        auto cpxa = cp_x_aloft_; auto idxa = id_x_aloft_;
        auto nx2d = norm_x_; auto nxa = norm_x_aloft_;
        const int64_t n_lines = static_cast<int64_t>(nz) * nyc * b_cnt;
        Kokkos::parallel_for(
            "dualres.sm_sc_x_bat",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_lines),
            KOKKOS_LAMBDA(int64_t tid) {
                const int mb  = static_cast<int>(tid % b_cnt);
                const int64_t rem = tid / b_cnt;
                const int j   = static_cast<int>(rem % nyc);
                const int k   = static_cast<int>(rem / nyc);
                const bool in_bl = (k <= kbl);
                if (adj) {
                    if (in_bl) {
                        for (int i = 0; i < nxc; ++i) a(k, j, i, mb) *= nx2d(j, i);
                    } else {
                        for (int i = 0; i < nxc; ++i) a(k, j, i, mb) *= nxa(i);
                    }
                }
                for (int p = 0; p < np; ++p) {
                    if (in_bl) {
                        a(k, j, 0, mb) *= idx(j, 0);
                        for (int i = 1; i < nxc; ++i) {
                            a(k, j, i, mb) = (a(k, j, i, mb) + cx(j, i - 1) * a(k, j, i - 1, mb)) * idx(j, i);
                        }
                        for (int i = nxc - 2; i >= 0; --i) {
                            a(k, j, i, mb) -= cpx(j, i) * a(k, j, i + 1, mb);
                        }
                    } else {
                        a(k, j, 0, mb) *= idxa(0);
                        for (int i = 1; i < nxc; ++i) {
                            a(k, j, i, mb) = (a(k, j, i, mb) + bx * a(k, j, i - 1, mb)) * idxa(i);
                        }
                        for (int i = nxc - 2; i >= 0; --i) {
                            a(k, j, i, mb) -= cpxa(i) * a(k, j, i + 1, mb);
                        }
                    }
                }
                if (!adj) {
                    if (in_bl) {
                        for (int i = 0; i < nxc; ++i) a(k, j, i, mb) *= nx2d(j, i);
                    } else {
                        for (int i = 0; i < nxc; ++i) a(k, j, i, mb) *= nxa(i);
                    }
                }
            });
    }

    void smooth_scale_batch_y_(const View4D<double>& a, int b_cnt, bool adj) const {
        if (ny_c_ <= 1 || beta_y_ <= 0.0) return;
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_, kbl = k_bl_max_, np = n_passes_;
        const double by = beta_y_;
        auto cy = cy_; auto cpy = cp_y_; auto idy = id_y_;
        auto cpya = cp_y_aloft_; auto idya = id_y_aloft_;
        auto ny2d = norm_y_; auto nya = norm_y_aloft_;
        const int64_t n_lines = static_cast<int64_t>(nz) * nxc * b_cnt;
        Kokkos::parallel_for(
            "dualres.sm_sc_y_bat",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_lines),
            KOKKOS_LAMBDA(int64_t tid) {
                const int mb  = static_cast<int>(tid % b_cnt);
                const int64_t rem = tid / b_cnt;
                const int i   = static_cast<int>(rem % nxc);
                const int k   = static_cast<int>(rem / nxc);
                const bool in_bl = (k <= kbl);
                if (adj) {
                    if (in_bl) {
                        for (int j = 0; j < nyc; ++j) a(k, j, i, mb) *= ny2d(j, i);
                    } else {
                        for (int j = 0; j < nyc; ++j) a(k, j, i, mb) *= nya(j);
                    }
                }
                for (int p = 0; p < np; ++p) {
                    if (in_bl) {
                        a(k, 0, i, mb) *= idy(0, i);
                        for (int j = 1; j < nyc; ++j) {
                            a(k, j, i, mb) = (a(k, j, i, mb) + cy(j - 1, i) * a(k, j - 1, i, mb)) * idy(j, i);
                        }
                        for (int j = nyc - 2; j >= 0; --j) {
                            a(k, j, i, mb) -= cpy(j, i) * a(k, j + 1, i, mb);
                        }
                    } else {
                        a(k, 0, i, mb) *= idya(0);
                        for (int j = 1; j < nyc; ++j) {
                            a(k, j, i, mb) = (a(k, j, i, mb) + by * a(k, j - 1, i, mb)) * idya(j);
                        }
                        for (int j = nyc - 2; j >= 0; --j) {
                            a(k, j, i, mb) -= cpya(j) * a(k, j + 1, i, mb);
                        }
                    }
                }
                if (!adj) {
                    if (in_bl) {
                        for (int j = 0; j < nyc; ++j) a(k, j, i, mb) *= ny2d(j, i);
                    } else {
                        for (int j = 0; j < nyc; ++j) a(k, j, i, mb) *= nya(j);
                    }
                }
            });
    }

    void smooth_scale_batch_z_(const View4D<double>& a, int b_cnt, bool adj) const {
        if (nz_ <= 1 || cfg_.vert_loc_m <= 0.0) return;
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_, np = n_passes_;
        auto wz = wz_; auto cpz = cp_z_; auto idz = id_z_; auto nzv = norm_z_;
        const int64_t n_lines = static_cast<int64_t>(nyc) * nxc * b_cnt;
        Kokkos::parallel_for(
            "dualres.sm_sc_z_bat",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_lines),
            KOKKOS_LAMBDA(int64_t tid) {
                const int mb  = static_cast<int>(tid % b_cnt);
                const int64_t rem = tid / b_cnt;
                const int i   = static_cast<int>(rem % nxc);
                const int j   = static_cast<int>(rem / nxc);
                if (adj) {
                    for (int k = 0; k < nz; ++k) a(k, j, i, mb) *= nzv(k);
                }
                for (int p = 0; p < np; ++p) {
                    a(0, j, i, mb) *= idz(0);
                    for (int k = 1; k < nz; ++k) {
                        a(k, j, i, mb) = (a(k, j, i, mb) + wz(k - 1) * a(k - 1, j, i, mb)) * idz(k);
                    }
                    for (int k = nz - 2; k >= 0; --k) {
                        a(k, j, i, mb) -= cpz(k) * a(k + 1, j, i, mb);
                    }
                }
                if (!adj) {
                    for (int k = 0; k < nz; ++k) a(k, j, i, mb) *= nzv(k);
                }
            });
    }

    double apply_coarse_B_batched_(const View4D<double>& gc3,
                                   const View2D<double>& gcp,
                                   const View4D<double>& dxc3,
                                   const View2D<double>& dxcp,
                                   bool compute_v_norm2) const {
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
        const int bm = batch_m_;
        const double psc = pert_scale_;
        auto xp3 = xp_3d_;
        auto xpp = xp_psfc_;
        auto ab  = alpha_bat_;
        double total_v_norm2 = 0.0;

        for (int m0 = 0; m0 < n_ens_; m0 += bm) {
            const int b_cnt = std::min(bm, n_ens_ - m0);
            const bool first_batch = (m0 == 0);

            // Contract coarse gradient gc3/gcp with members m0..m0+b_cnt-1 -> alpha_bat(k, jc, ic, mb)
            Kokkos::parallel_for(
                "dualres.contract_bat",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int jc, int ic) {
                    const double g0 = gc3(0, k, jc, ic);
                    const double g1 = gc3(1, k, jc, ic);
                    const double g2 = gc3(2, k, jc, ic);
                    const double g3 = gc3(3, k, jc, ic);
                    const double gp = (k == 0) ? gcp(jc, ic) : 0.0;
                    for (int mb = 0; mb < b_cnt; ++mb) {
                        const int m = m0 + mb;
                        const int b = m * 4;
                        double val = static_cast<double>(static_cast<float>(xp3(b + 0, k, jc, ic))) * g0 +
                                     static_cast<double>(static_cast<float>(xp3(b + 1, k, jc, ic))) * g1 +
                                     static_cast<double>(static_cast<float>(xp3(b + 2, k, jc, ic))) * g2 +
                                     static_cast<double>(static_cast<float>(xp3(b + 3, k, jc, ic))) * g3;
                        if (k == 0) {
                            val += static_cast<double>(static_cast<float>(xpp(m, jc, ic))) * gp;
                        }
                        ab(k, jc, ic, mb) = psc * val;
                    }
                });

            // Adjoint localization L_c^{1/2 T}: (S_x D_x) (S_y D_y) (S_z D_z)
            smooth_scale_batch_z_(ab, b_cnt, true);
            smooth_scale_batch_y_(ab, b_cnt, true);
            smooth_scale_batch_x_(ab, b_cnt, true);

            if (compute_v_norm2) {
                double batch_v2 = 0.0;
                const int64_t n_tot = static_cast<int64_t>(nz) * nyc * nxc * b_cnt;
                Kokkos::parallel_reduce(
                    "dualres.v_norm2_bat",
                    Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_tot),
                    KOKKOS_LAMBDA(int64_t tid, double& acc) {
                        const int mb = static_cast<int>(tid % b_cnt);
                        int64_t rem  = tid / b_cnt;
                        const int ic = static_cast<int>(rem % nxc);
                        rem /= nxc;
                        const int jc = static_cast<int>(rem % nyc);
                        const int k  = static_cast<int>(rem / nyc);
                        const double v = ab(k, jc, ic, mb);
                        acc += v * v;
                    },
                    batch_v2);
                total_v_norm2 += batch_v2;
            }

            // Forward localization L_c^{1/2}: (D_z S_z) (D_y S_y) (D_x S_x)
            smooth_scale_batch_x_(ab, b_cnt, false);
            smooth_scale_batch_y_(ab, b_cnt, false);
            smooth_scale_batch_z_(ab, b_cnt, false);

            // Accumulate coarse increments dxc3/dxcp across batch members m0..m0+b_cnt-1
            Kokkos::parallel_for(
                "dualres.expand_bat",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int jc, int ic) {
                    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, sp = 0.0;
                    for (int mb = 0; mb < b_cnt; ++mb) {
                        const int m = m0 + mb;
                        const int b = m * 4;
                        const double a_val = ab(k, jc, ic, mb);
                        s0 += a_val * static_cast<double>(static_cast<float>(xp3(b + 0, k, jc, ic)));
                        s1 += a_val * static_cast<double>(static_cast<float>(xp3(b + 1, k, jc, ic)));
                        s2 += a_val * static_cast<double>(static_cast<float>(xp3(b + 2, k, jc, ic)));
                        s3 += a_val * static_cast<double>(static_cast<float>(xp3(b + 3, k, jc, ic)));
                        if (k == 0) {
                            sp += a_val * static_cast<double>(static_cast<float>(xpp(m, jc, ic)));
                        }
                    }
                    if (first_batch) {
                        dxc3(0, k, jc, ic) = psc * s0;
                        dxc3(1, k, jc, ic) = psc * s1;
                        dxc3(2, k, jc, ic) = psc * s2;
                        dxc3(3, k, jc, ic) = psc * s3;
                        if (k == 0) dxcp(jc, ic) = psc * sp;
                    } else {
                        dxc3(0, k, jc, ic) += psc * s0;
                        dxc3(1, k, jc, ic) += psc * s1;
                        dxc3(2, k, jc, ic) += psc * s2;
                        dxc3(3, k, jc, ic) += psc * s3;
                        if (k == 0) dxcp(jc, ic) += psc * sp;
                    }
                });
        }
        return total_v_norm2;
    }

private:
    DualResConfig cfg_{};
    bool initialized_ = false;
    bool use_coast_   = false;
    bool use_terrain_ = false;
    int nx_f_ = 0, ny_f_ = 0, nz_ = 0;
    int nx_c_ = 0, ny_c_ = 0;
    int n_ens_ = 0;
    int n_passes_ = 2;
    double dx_c_ = 10000.0, dy_c_ = 10000.0;
    double beta_x_ = 0.0, beta_y_ = 0.0;
    double inv_dh2_ = 1.0;
    double scale_loc_ = 1.0;
    double pert_scale_ = 1.0;

    // 1D contiguous fine-support ranges for zero-atomic P^T gather
    View1D<int> fine_i_beg_, fine_i_end_, fine_j_beg_, fine_j_end_;

    // Optional fine & coarse land_mask / h_topo
    View2D<Real> land_mask_f_, land_mask_c_;
    View2D<Real> h_topo_f_, h_topo_c_;

    // Precomputed symmetric Thomas factors & exact per-node norms for L_c^{1/2} (P2-DA1)
    int k_bl_max_ = -1;
    View1D<double> z_levels_;
    View2D<double> cx_, cy_, cp_x_, id_x_, cp_y_, id_y_;
    View2D<double> norm_x_, norm_y_;
    View1D<double> cp_x_aloft_, id_x_aloft_, norm_x_aloft_;
    View1D<double> cp_y_aloft_, id_y_aloft_, norm_y_aloft_;
    View1D<double> wz_, cp_z_, id_z_, norm_z_;

    // Coarse ensemble perturbations in StorageReal (BF16 when ECHO_USE_BF16_STORAGE=1)
    View4D<StorageReal> xp_3d_;    // (n_ens * 4, nz, ny_c, nx_c)
    View3D<StorageReal> xp_psfc_;  // (n_ens, ny_c, nx_c)

    // Multi-time 4D-DualRes-EnVar snapshots (Mode A) & start-endpoint snapshot (Mode B)
    std::vector<View4D<StorageReal>> xp_3d_seq_;
    std::vector<View3D<StorageReal>> xp_psfc_seq_;
    std::vector<double>              time_s_seq_;
    View4D<StorageReal>              xp_3d_t0_snap_;
    View3D<StorageReal>              xp_psfc_t0_snap_;
    int    n_ens_t0_snap_      = 0;
    double pert_scale_t0_snap_ = 1.0;
    bool   has_4d_window_      = false;
    int    t0_idx0_ = 0, t0_idx1_ = 0;
    int    t1_idx0_ = 0, t1_idx1_ = 0;
    double t0_w0_ = 1.0, t0_w1_ = 0.0;
    double t1_w0_ = 1.0, t1_w1_ = 0.0;

    // Single-member streaming FP64 localization scratch slab
    View3D<double> alpha_1m_;      // (nz, ny_c, nx_c)

    // Lazy batched coarse-grid scratch views for hoisted P^T/P & coalesced M-innermost sweeps
    // (freed automatically on DualResEnVarOp destruction or release_batch_scratch()).
    mutable View4D<double> work_gc3_;   // (4, nz, ny_c, nx_c)
    mutable View2D<double> work_gcp_;   // (ny_c, nx_c)
    mutable View4D<double> work_dxc3_;  // (4, nz, ny_c, nx_c)
    mutable View2D<double> work_dxcp_;  // (ny_c, nx_c)
    mutable View4D<double> alpha_bat_;  // (nz, ny_c, nx_c, batch_m_)
    mutable int            batch_m_ = 0;
};

// ============================================================================
// CoarseEnsembleStepper & GEPS NetCDF Ingest Helper
//   Allows a 2 km deterministic run to EITHER:
//     (a) ingest external coarse GEPS/ensemble NetCDF members, OR
//     (b) initialize & advance lightweight, flow-dependent, front-/jet-aligned
//         coarse-grid ensemble perturbations in-process (phase-displacement +
//         semi-Lagrangian advection on the coarse grid -> 25x-36x fewer cells!).
// ============================================================================
struct CoarseStepperConfig {
    int n_ens = 24;
    double pos_shift_std_m  = 14000.0;  // Smooth horizontal phase-displacement std [m] (captures front/jet timing error!)
    double amp_T_std_k      = 0.35;     // Additive synoptic temperature spread [K]
    double amp_qv_std       = 3.0e-4;   // Additive synoptic moisture spread [kg kg^-1]
    double amp_uv_std_ms    = 0.8;      // Additive synoptic wind spread [m s^-1]
    double amp_psfc_std_pa  = 35.0;     // Additive synoptic Psfc spread [Pa]
    double relax_tau_s      = 21600.0;  // Gentle 6 h relaxation damping timescale [s]
    uint64_t rng_seed       = 20261223ULL;
};

class CoarseEnsembleStepper {
public:
    CoarseEnsembleStepper() = default;

    // Exact peak VRAM budget [bytes] for CoarseEnsembleStepper (member-streamed step()):
    //   Stores zero-mean perturbations in StorageReal (BF16/FP32) + coarse background wind (bg_u, bg_v)
    //   + 1-variable 1-member FP32 advection scratch (75 MiB @ 640x512x60; 0 full-ensemble double-buffering!)
    static uint64_t compute_stepper_step_vram_bytes(
        int nx_c, int ny_c, int nz, int n_ens, bool bf16) {
        if (nx_c <= 0 || ny_c <= 0 || nz <= 0 || n_ens <= 0) return 0ULL;
        const uint64_t elem_b = bf16 ? 2ULL : 4ULL;
        const uint64_t n2 = static_cast<uint64_t>(ny_c) * static_cast<uint64_t>(nx_c);
        const uint64_t n3 = n2 * static_cast<uint64_t>(nz);
        const uint64_t m  = static_cast<uint64_t>(n_ens);
        const uint64_t pert_bytes  = (static_cast<uint64_t>(kNumVars3D) * m * n3 + m * n2) * elem_b;
        const uint64_t bg_uv_bytes = 2ULL * n3 * sizeof(Real);
        const uint64_t scratch_1v  = (n3 + n2) * sizeof(Real);
        return pert_bytes + bg_uv_bytes + scratch_1v;
    }

    // Initialize lean zero-mean StorageReal perturbations from a coarse background field set by
    // applying smooth flow-dependent horizontal phase displacements (dx_m, dy_m) plus small
    // additive synoptic spread -> automatically front-/jet-aligned & cross-variable coupled
    // across all 5 fields (T, qv, u, v, Psfc) while staying strictly < 4.0 GiB on 640x512x60 BF16!
    void init_from_coarse_background(const DualResEnVarOp& op,
                                     const DualResFieldSet& bg_coarse,
                                     const CoarseStepperConfig& scfg = CoarseStepperConfig{}) {
        scfg_  = scfg;
        nx_c_  = op.nx_c();
        ny_c_  = op.ny_c();
        nz_    = op.nz();
        n_ens_ = std::max(2, scfg.n_ens);
        dx_c_  = op.dx_c();
        dy_c_  = op.dy_c();

        const int ne = n_ens_, nz = nz_, nyc = ny_c_, nxc = nx_c_;
        pert_3d_   = View4D<StorageReal>("dualres.step_p3d", ne * kNumVars3D, nz, nyc, nxc);
        pert_psfc_ = View3D<StorageReal>("dualres.step_pps", ne, nyc, nxc);
        bg_u_      = View3D<Real>("dualres.step_bgu", nz, nyc, nxc);
        bg_v_      = View3D<Real>("dualres.step_bgv", nz, nyc, nxc);

        auto bf3 = bg_coarse.f3d;
        auto bps = bg_coarse.psfc;
        auto bgu = bg_u_;
        auto bgv = bg_v_;
        Kokkos::parallel_for(
            "dualres.step_copy_bg_uv",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                bgu(k, j, i) = static_cast<Real>(bf3(kVarU, k, j, i));
                bgv(k, j, i) = static_cast<Real>(bf3(kVarV, k, j, i));
            });

        // Lean 1-member scratch: 1x FP64 localization buffer + 2x FP32 displacement slabs (~293 MiB @ 640x512x60)
        View3D<double> loc_buf("dualres.step_loc", nz, nyc, nxc);
        View3D<Real> dx_fld("dualres.step_dx", nz, nyc, nxc);
        View3D<Real> dy_fld("dualres.step_dy", nz, nyc, nxc);

        const uint64_t seed = scfg.rng_seed;
        const double inv_dxc = 1.0 / std::max(1.0, dx_c_);
        const double inv_dyc = 1.0 / std::max(1.0, dy_c_);
        const double pos_std = scfg.pos_shift_std_m;
        const double sT = scfg.amp_T_std_k;
        const double sQ = scfg.amp_qv_std;
        const double sU = scfg.amp_uv_std_ms;
        const double sP = scfg.amp_psfc_std_pa;

        // v5.3.4 P0-D1: Vertical Clausius-Clapeyron qsat(k)/qsat(0) taper for additive qv spread
        // so upper-tropospheric qv prior std scales physically with saturation specific humidity
        // (eliminates 342x ABI B08 prior covariance explosion while preserving boundary-layer spread).
        View1D<double> qv_z_scale("dualres.step_qv_z_scale", nz);
        {
            auto h_qz = Kokkos::create_mirror_view(qv_z_scale);
            auto h_zl = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, op.z_levels());
            auto h_bf = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, bg_coarse.f3d);
            auto h_bp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, bg_coarse.psfc);
            const int jc_ref = nyc / 2;
            const int ic_ref = nxc / 2;
            const double t0_probe = h_bf(kVarT, 0, jc_ref, ic_ref);
            const bool has_total_T = (std::isfinite(t0_probe) && t0_probe > 150.0 && t0_probe < 360.0);
            const double ps_probe = h_bp(jc_ref, ic_ref);
            const double p_sfc_ref = (std::isfinite(ps_probe) && ps_probe > 10000.0 && ps_probe < 120000.0)
                                         ? ps_probe : 101325.0;
            const double g_over_rd = double(phys::g) / double(phys::Rd);

            auto eval_qsat = [](double T_k, double p_pa) {
                const double tc = std::max(180.0, std::min(340.0, T_k));
                const double pc = std::max(500.0, p_pa);
                const double es = 610.94 * std::exp(17.625 * (tc - 273.15) / std::max(30.0, tc - 30.11));
                return std::max(1.0e-7, 0.622 * es / std::max(100.0, pc - es));
            };

            std::vector<double> T_prof(static_cast<size_t>(nz), 288.15);
            std::vector<double> p_prof(static_cast<size_t>(nz), p_sfc_ref);
            for (int k = 0; k < nz; ++k) {
                const double zk = std::max(0.0, (k < h_zl.extent_int(0)) ? h_zl(k) : (500.0 * k));
                if (has_total_T) {
                    const double tk = h_bf(kVarT, k, jc_ref, ic_ref);
                    T_prof[static_cast<size_t>(k)] = std::isfinite(tk) ? std::max(180.0, std::min(340.0, tk)) : 250.0;
                    if (k == 0) {
                        p_prof[0] = p_sfc_ref * std::exp(-g_over_rd * zk / T_prof[0]);
                    } else {
                        const double z_prev = std::max(0.0, (k - 1 < h_zl.extent_int(0)) ? h_zl(k - 1) : (500.0 * (k - 1)));
                        const double dz_k   = std::max(0.0, zk - z_prev);
                        const double t_mid  = 0.5 * (T_prof[static_cast<size_t>(k - 1)] + T_prof[static_cast<size_t>(k)]);
                        p_prof[static_cast<size_t>(k)] = p_prof[static_cast<size_t>(k - 1)] * std::exp(-g_over_rd * dz_k / t_mid);
                    }
                } else {
                    // US Standard Atmosphere hydrostatic profile from physical height z_k
                    constexpr double z_trop = 11000.0;
                    constexpr double T0_std = 288.15;
                    constexpr double gamma  = 0.0065;
                    constexpr double T_trop = 216.65;
                    constexpr double p_trop = 22632.06;
                    if (zk <= z_trop) {
                        const double tk = T0_std - gamma * zk;
                        T_prof[static_cast<size_t>(k)] = tk;
                        p_prof[static_cast<size_t>(k)] = 101325.0 * std::pow(tk / T0_std, g_over_rd / gamma);
                    } else {
                        T_prof[static_cast<size_t>(k)] = T_trop;
                        p_prof[static_cast<size_t>(k)] = p_trop * std::exp(-g_over_rd * (zk - z_trop) / T_trop);
                    }
                }
            }
            const double qs0 = eval_qsat(T_prof[0], p_prof[0]);
            double prev_scale = 1.0;
            for (int k = 0; k < nz; ++k) {
                const double frac = eval_qsat(T_prof[static_cast<size_t>(k)], p_prof[static_cast<size_t>(k)]) /
                                    std::max(1.0e-7, qs0);
                // Enforce monotonic non-increasing stratospheric taper so 1/p above tropopause never rebounds
                const double sc = std::max(0.0, std::min(prev_scale, std::min(1.0, frac)));
                h_qz(k) = sc;
                prev_scale = sc;
            }
            Kokkos::deep_copy(qv_z_scale, h_qz);
        }

        auto p3d = pert_3d_;
        auto pps = pert_psfc_;

        for (int m = 0; m < ne; ++m) {
            const int b = m * kNumVars3D;
            const double gx_m = detail::hash_randn(seed, m, 0, 0, 0, 11) * pos_std;
            const double gy_m = detail::hash_randn(seed, m, 0, 0, 0, 23) * pos_std;

            // Smooth dx field -> dx_fld (FP32)
            Kokkos::parallel_for(
                "dualres.step_rng_dx",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    loc_buf(k, j, i) = detail::hash_randn(seed, m, k, j, i, 101);
                });
            op.apply_L_half_1m_inplace(loc_buf);
            Kokkos::parallel_for(
                "dualres.step_save_dx",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int j, int i) { dx_fld(k, j, i) = static_cast<Real>(loc_buf(k, j, i)); });

            // Smooth dy field -> dy_fld (FP32)
            Kokkos::parallel_for(
                "dualres.step_rng_dy",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    loc_buf(k, j, i) = detail::hash_randn(seed, m, k, j, i, 202);
                });
            op.apply_L_half_1m_inplace(loc_buf);
            Kokkos::parallel_for(
                "dualres.step_save_dy",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int j, int i) { dy_fld(k, j, i) = static_cast<Real>(loc_buf(k, j, i)); });

            // NCH-A3b: Independent smooth additive fields (separate hash salts) for dT, dQv, dU, dV, dPsfc,
            // leaving genuine front/jet cross-variable covariance solely to the shared phase warp (dx, dy).
            // Pass 1: warp + independent dT additive field (salt 303)
            Kokkos::parallel_for(
                "dualres.step_rng_add_T",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    loc_buf(k, j, i) = detail::hash_randn(seed, m, k, j, i, 303);
                });
            op.apply_L_half_1m_inplace(loc_buf);

            Kokkos::parallel_for(
                "dualres.step_warp_3d",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    const double dx_v = static_cast<double>(dx_fld(k, j, i));
                    const double dy_v = static_cast<double>(dy_fld(k, j, i));
                    const double shift_x = (0.75 * gx_m + 0.35 * pos_std * dx_v) * inv_dxc;
                    const double shift_y = (0.75 * gy_m + 0.35 * pos_std * dy_v) * inv_dyc;
                    const double xs = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nxc - 1), static_cast<double>(i) + shift_x));
                    const double ys = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nyc - 1), static_cast<double>(j) + shift_y));
                    const int i0 = Kokkos::min(nxc - 1, static_cast<int>(Kokkos::floor(xs)));
                    const int j0 = Kokkos::min(nyc - 1, static_cast<int>(Kokkos::floor(ys)));
                    const int i1 = Kokkos::min(nxc - 1, i0 + 1);
                    const int j1 = Kokkos::min(nyc - 1, j0 + 1);
                    const double wx = xs - static_cast<double>(i0);
                    const double wy = ys - static_cast<double>(j0);

                    const double dT = (detail::sample_bilin_4d(bf3, kVarT,  k, j0, j1, i0, i1, wy, wx) - bf3(kVarT,  k, j, i)) + sT * loc_buf(k, j, i);
                    const double dQ = (detail::sample_bilin_4d(bf3, kVarQv, k, j0, j1, i0, i1, wy, wx) - bf3(kVarQv, k, j, i));
                    const double dU = (detail::sample_bilin_4d(bf3, kVarU,  k, j0, j1, i0, i1, wy, wx) - bf3(kVarU,  k, j, i));
                    const double dV = (detail::sample_bilin_4d(bf3, kVarV,  k, j0, j1, i0, i1, wy, wx) - bf3(kVarV,  k, j, i));

                    p3d(b + kVarT,  k, j, i) = StorageReal(static_cast<float>(dT));
                    p3d(b + kVarQv, k, j, i) = StorageReal(static_cast<float>(dQ));
                    p3d(b + kVarU,  k, j, i) = StorageReal(static_cast<float>(dU));
                    p3d(b + kVarV,  k, j, i) = StorageReal(static_cast<float>(dV));
                });

            // Pass 2: independent dQv additive field (salt 404)
            Kokkos::parallel_for(
                "dualres.step_rng_add_Qv",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    loc_buf(k, j, i) = detail::hash_randn(seed, m, k, j, i, 404);
                });
            op.apply_L_half_1m_inplace(loc_buf);
            Kokkos::parallel_for(
                "dualres.step_add_Qv",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    const double cur = static_cast<double>(static_cast<float>(p3d(b + kVarQv, k, j, i)));
                    p3d(b + kVarQv, k, j, i) = StorageReal(static_cast<float>(cur + (sQ * qv_z_scale(k)) * loc_buf(k, j, i)));
                });

            // Pass 3: independent dU additive field (salt 505)
            Kokkos::parallel_for(
                "dualres.step_rng_add_U",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    loc_buf(k, j, i) = detail::hash_randn(seed, m, k, j, i, 505);
                });
            op.apply_L_half_1m_inplace(loc_buf);
            Kokkos::parallel_for(
                "dualres.step_add_U",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    const double cur = static_cast<double>(static_cast<float>(p3d(b + kVarU, k, j, i)));
                    p3d(b + kVarU, k, j, i) = StorageReal(static_cast<float>(cur + sU * loc_buf(k, j, i)));
                });

            // Pass 4: independent dV additive field (salt 606)
            Kokkos::parallel_for(
                "dualres.step_rng_add_V",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    loc_buf(k, j, i) = detail::hash_randn(seed, m, k, j, i, 606);
                });
            op.apply_L_half_1m_inplace(loc_buf);
            Kokkos::parallel_for(
                "dualres.step_add_V",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    const double cur = static_cast<double>(static_cast<float>(p3d(b + kVarV, k, j, i)));
                    p3d(b + kVarV, k, j, i) = StorageReal(static_cast<float>(cur + sU * loc_buf(k, j, i)));
                });

            // Pass 5: independent 2D dPsfc additive field (salt 707, k=0 slice only)
            Kokkos::parallel_for(
                "dualres.step_rng_add_Psfc",
                detail::make_dualres_policy_2d(nyc, nxc),
                KOKKOS_LAMBDA(int j, int i) {
                    loc_buf(0, j, i) = detail::hash_randn(seed, m, 0, j, i, 707);
                });
            op.apply_L_half_2d_slice0_inplace(loc_buf);

            Kokkos::parallel_for(
                "dualres.step_warp_psfc",
                detail::make_dualres_policy_2d(nyc, nxc),
                KOKKOS_LAMBDA(int j, int i) {
                    const double dx_v = static_cast<double>(dx_fld(0, j, i));
                    const double dy_v = static_cast<double>(dy_fld(0, j, i));
                    const double shift_x = (0.75 * gx_m + 0.35 * pos_std * dx_v) * inv_dxc;
                    const double shift_y = (0.75 * gy_m + 0.35 * pos_std * dy_v) * inv_dyc;
                    const double xs = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nxc - 1), static_cast<double>(i) + shift_x));
                    const double ys = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nyc - 1), static_cast<double>(j) + shift_y));
                    const int i0 = Kokkos::min(nxc - 1, static_cast<int>(Kokkos::floor(xs)));
                    const int j0 = Kokkos::min(nyc - 1, static_cast<int>(Kokkos::floor(ys)));
                    const int i1 = Kokkos::min(nxc - 1, i0 + 1);
                    const int j1 = Kokkos::min(nyc - 1, j0 + 1);
                    const double wx = xs - static_cast<double>(i0);
                    const double wy = ys - static_cast<double>(j0);
                    const double vp = (1.0 - wy) * ((1.0 - wx) * bps(j0, i0) + wx * bps(j0, i1)) +
                                      wy * ((1.0 - wx) * bps(j1, i0) + wx * bps(j1, i1));
                    pps(m, j, i) = StorageReal(static_cast<float>((vp - bps(j, i)) + sP * loc_buf(0, j, i)));
                });
        }

        recenter_inplace_();
        record_initial_rms_();
    }

    // Refresh coarse steering winds (bg_u_, bg_v_) from live fine-grid State (0 B extra persistent VRAM!)
    void refresh_bg_winds(const Grid& grid, const State& state) {
        if (bg_u_.size() == 0 || bg_v_.size() == 0) return;
        const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
        const int ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
        const int ne_s = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
        if (nz != grid.cfg.nz || ny <= 0 || nx <= 0 || nyc <= 0 || nxc <= 0) return;
        const double inv_ne = 1.0 / static_cast<double>(ne_s);
        auto u   = state.u;
        auto v   = state.v;
        auto bgu = bg_u_;
        auto bgv = bg_v_;
        Kokkos::parallel_for(
            "dualres.step_refresh_bg_uv",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int jc, int ic) {
                const int gj = ng + Kokkos::min(ny - 1, (jc * ny) / nyc);
                const int gi = ng + Kokkos::min(nx - 1, (ic * nx) / nxc);
                double um = 0.0, vm = 0.0;
                for (int e = 0; e < ne_s; ++e) {
                    um += 0.5 * static_cast<double>(u(e, k, gj, gi) + u(e, k, gj, gi + 1));
                    vm += 0.5 * static_cast<double>(v(e, k, gj, gi) + v(e, k, gj + 1, gi));
                }
                bgu(k, jc, ic) = static_cast<Real>(um * inv_ne);
                bgv(k, jc, ic) = static_cast<Real>(vm * inv_ne);
            });
    }

    // Refresh coarse steering winds directly from a coarse DualResFieldSet (0 B extra VRAM!)
    void refresh_bg_winds(const DualResFieldSet& bg_coarse) {
        if (bg_u_.size() == 0 || bg_v_.size() == 0) return;
        if (bg_coarse.f3d.extent_int(1) != nz_ ||
            bg_coarse.f3d.extent_int(2) != ny_c_ ||
            bg_coarse.f3d.extent_int(3) != nx_c_) {
            return;
        }
        auto bf3 = bg_coarse.f3d;
        auto bgu = bg_u_;
        auto bgv = bg_v_;
        Kokkos::parallel_for(
            "dualres.step_refresh_bg_uv_c",
            detail::make_dualres_policy_3d(nz_, ny_c_, nx_c_),
            KOKKOS_LAMBDA(int k, int j, int i) {
                bgu(k, j, i) = static_cast<Real>(bf3(kVarU, k, j, i));
                bgv(k, j, i) = static_cast<Real>(bf3(kVarV, k, j, i));
            });
    }

    // Advance coarse ensemble perturbations by dt_s via substepped member-streamed semi-Lagrangian
    // advection (4 x 900 s for a 3600 s leg) with exact per-level RMS variance preservation
    // and zero ensemble mean. Uses ONLY a single 1-variable 1-member FP32 scratch slab
    // (0 B extra persistent GPU VRAM -> H100-safe < 3.8 GiB peak!).
    void step(double dt_s) {
        if (n_ens_ < 2 || dt_s <= 0.0 || pert_3d_.size() == 0) return;
        if (static_cast<int>(init_rms_3d_.size()) != kNumVars3D * nz_) {
            record_initial_rms_();
        }
        const int ne = n_ens_, nz = nz_, nyc = ny_c_, nxc = nx_c_;
        const double inv_dxc = 1.0 / std::max(1.0, dx_c_);
        const double inv_dyc = 1.0 / std::max(1.0, dy_c_);
        const int n_sub = std::max(1, static_cast<int>(std::ceil(dt_s / 900.0)));
        const double dt_sub = dt_s / static_cast<double>(n_sub);
        const double damp_sub = (scfg_.relax_tau_s > 0.0) ? std::exp(-dt_sub / scfg_.relax_tau_s) : 1.0;

        View3D<Real> tmp3("dualres.step_tmp3", nz, nyc, nxc);
        View2D<Real> tmp2("dualres.step_tmp2", nyc, nxc);
        auto bgu = bg_u_;
        auto bgv = bg_v_;
        auto p3d = pert_3d_;
        auto pps = pert_psfc_;

        for (int m = 0; m < ne; ++m) {
            for (int c = 0; c < kNumVars3D; ++c) {
                const int slot = m * kNumVars3D + c;
                for (int sub = 0; sub < n_sub; ++sub) {
                    Kokkos::parallel_for(
                        "dualres.step_adv_1m_1v",
                        detail::make_dualres_policy_3d(nz, nyc, nxc),
                        KOKKOS_LAMBDA(int k, int j, int i) {
                            const double xd = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nxc - 1),
                                static_cast<double>(i) - static_cast<double>(bgu(k, j, i)) * dt_sub * inv_dxc));
                            const double yd = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nyc - 1),
                                static_cast<double>(j) - static_cast<double>(bgv(k, j, i)) * dt_sub * inv_dyc));
                            const int i0 = Kokkos::min(nxc - 1, static_cast<int>(Kokkos::floor(xd)));
                            const int j0 = Kokkos::min(nyc - 1, static_cast<int>(Kokkos::floor(yd)));
                            const int i1 = Kokkos::min(nxc - 1, i0 + 1);
                            const int j1 = Kokkos::min(nyc - 1, j0 + 1);
                            const double wx = xd - static_cast<double>(i0);
                            const double wy = yd - static_cast<double>(j0);
                            const double v00 = static_cast<double>(static_cast<float>(p3d(slot, k, j0, i0)));
                            const double v01 = static_cast<double>(static_cast<float>(p3d(slot, k, j0, i1)));
                            const double v10 = static_cast<double>(static_cast<float>(p3d(slot, k, j1, i0)));
                            const double v11 = static_cast<double>(static_cast<float>(p3d(slot, k, j1, i1)));
                            const double val = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) +
                                               wy * ((1.0 - wx) * v10 + wx * v11);
                            tmp3(k, j, i) = static_cast<Real>(damp_sub * val);
                        });
                    Kokkos::parallel_for(
                        "dualres.step_store_1m_1v",
                        detail::make_dualres_policy_3d(nz, nyc, nxc),
                        KOKKOS_LAMBDA(int k, int j, int i) {
                            p3d(slot, k, j, i) = StorageReal(tmp3(k, j, i));
                        });
                }
            }

            for (int sub = 0; sub < n_sub; ++sub) {
                Kokkos::parallel_for(
                    "dualres.step_adv_1m_psfc",
                    detail::make_dualres_policy_2d(nyc, nxc),
                    KOKKOS_LAMBDA(int j, int i) {
                        const double xd = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nxc - 1),
                            static_cast<double>(i) - static_cast<double>(bgu(0, j, i)) * dt_sub * inv_dxc));
                        const double yd = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nyc - 1),
                            static_cast<double>(j) - static_cast<double>(bgv(0, j, i)) * dt_sub * inv_dyc));
                        const int i0 = Kokkos::min(nxc - 1, static_cast<int>(Kokkos::floor(xd)));
                        const int j0 = Kokkos::min(nyc - 1, static_cast<int>(Kokkos::floor(yd)));
                        const int i1 = Kokkos::min(nxc - 1, i0 + 1);
                        const int j1 = Kokkos::min(nyc - 1, j0 + 1);
                        const double wx = xd - static_cast<double>(i0);
                        const double wy = yd - static_cast<double>(j0);
                        const double v00 = static_cast<double>(static_cast<float>(pps(m, j0, i0)));
                        const double v01 = static_cast<double>(static_cast<float>(pps(m, j0, i1)));
                        const double v10 = static_cast<double>(static_cast<float>(pps(m, j1, i0)));
                        const double v11 = static_cast<double>(static_cast<float>(pps(m, j1, i1)));
                        const double val = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) +
                                           wy * ((1.0 - wx) * v10 + wx * v11);
                        tmp2(j, i) = static_cast<Real>(damp_sub * val);
                    });
                Kokkos::parallel_for(
                    "dualres.step_store_1m_psfc",
                    detail::make_dualres_policy_2d(nyc, nxc),
                    KOKKOS_LAMBDA(int j, int i) {
                        pps(m, j, i) = StorageReal(tmp2(j, i));
                    });
            }
        }

        recenter_inplace_();
        restore_level_rms_inplace_();
    }

    // Bind stepper's lean StorageReal perturbations directly into DualResEnVarOp (0 B duplicate copy!)
    void bind_to_operator(DualResEnVarOp& op) const {
        op.bind_coarse_perturbations(pert_3d_, pert_psfc_, n_ens_, /*apply_norm_and_infl=*/true);
    }

    // Ingest external coarse GEPS / ensemble NetCDF file with dimensions:
    //   T(ens, z, y, x), qv(ens, z, y, x), u(ens, z, y, x), v(ens, z, y, x), psfc(ens, y, x)
    // Returns false cleanly if file missing, shape mismatch, or NetCDF disabled.
    static bool load_geps_ensemble_netcdf(const std::string& path,
                                          int expected_n_ens,
                                          int expected_nz,
                                          int expected_ny_c,
                                          int expected_nx_c,
                                          CoarseEnsembleMembers& out) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) return false;
        auto close_guard = [&]() { if (ncid >= 0) { nc_close(ncid); ncid = -1; } };

        int vT = -1, vQ = -1, vU = -1, vV = -1, vP = -1;
        if (nc_inq_varid(ncid, "T", &vT) != NC_NOERR &&
            nc_inq_varid(ncid, "theta", &vT) != NC_NOERR) { close_guard(); return false; }
        if (nc_inq_varid(ncid, "qv", &vQ) != NC_NOERR ||
            nc_inq_varid(ncid, "u",  &vU) != NC_NOERR ||
            nc_inq_varid(ncid, "v",  &vV) != NC_NOERR) { close_guard(); return false; }
        if (nc_inq_varid(ncid, "psfc", &vP) != NC_NOERR &&
            nc_inq_varid(ncid, "Psfc", &vP) != NC_NOERR) { close_guard(); return false; }

        int ndims = 0;
        int dimids[4] = {-1, -1, -1, -1};
        if (nc_inq_varndims(ncid, vT, &ndims) != NC_NOERR || ndims != 4 ||
            nc_inq_vardimid(ncid, vT, dimids) != NC_NOERR) { close_guard(); return false; }
        size_t dims[4] = {0, 0, 0, 0};
        for (int d = 0; d < 4; ++d) {
            if (nc_inq_dimlen(ncid, dimids[d], &dims[d]) != NC_NOERR) { close_guard(); return false; }
        }
        const int ne = static_cast<int>(dims[0]);
        const int nz = static_cast<int>(dims[1]);
        const int ny = static_cast<int>(dims[2]);
        const int nx = static_cast<int>(dims[3]);
        if ((expected_n_ens > 0 && ne != expected_n_ens) ||
            (expected_nz > 0 && nz != expected_nz) ||
            (expected_ny_c > 0 && ny != expected_ny_c) ||
            (expected_nx_c > 0 && nx != expected_nx_c)) {
            close_guard();
            return false;
        }

        out = CoarseEnsembleMembers("dualres.geps", ne, nz, ny, nx);
        const size_t n4 = static_cast<size_t>(ne) * static_cast<size_t>(nz) *
                          static_cast<size_t>(ny) * static_cast<size_t>(nx);
        const size_t n3 = static_cast<size_t>(ne) * static_cast<size_t>(ny) * static_cast<size_t>(nx);
        std::vector<float> buf4(n4, 0.0f);
        std::vector<float> buf3(n3, 0.0f);

        auto load_4d = [&](int vid, View4D<Real>& dst) -> bool {
            if (nc_get_var_float(ncid, vid, buf4.data()) != NC_NOERR) return false;
            auto h = Kokkos::create_mirror_view(dst);
            size_t idx = 0;
            for (int m = 0; m < ne; ++m)
                for (int k = 0; k < nz; ++k)
                    for (int j = 0; j < ny; ++j)
                        for (int i = 0; i < nx; ++i)
                            h(m, k, j, i) = static_cast<Real>(buf4[idx++]);
            Kokkos::deep_copy(dst, h);
            return true;
        };

        if (!load_4d(vT, out.T) || !load_4d(vQ, out.qv) ||
            !load_4d(vU, out.u) || !load_4d(vV, out.v)) {
            close_guard();
            return false;
        }
        if (nc_get_var_float(ncid, vP, buf3.data()) != NC_NOERR) { close_guard(); return false; }
        {
            auto h = Kokkos::create_mirror_view(out.psfc);
            size_t idx = 0;
            for (int m = 0; m < ne; ++m)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i)
                        h(m, j, i) = static_cast<Real>(buf3[idx++]);
            Kokkos::deep_copy(out.psfc, h);
        }

        close_guard();
        return true;
#else
        (void)path; (void)expected_n_ens; (void)expected_nz;
        (void)expected_ny_c; (void)expected_nx_c; (void)out;
        return false;
#endif
    }

    int n_ens() const { return n_ens_; }
    const View4D<StorageReal>& pert_3d()   const { return pert_3d_; }
    const View3D<StorageReal>& pert_psfc() const { return pert_psfc_; }

    // Internal Kokkos kernel helpers (public for NVCC extended __host__ __device__ lambda rule;
    // zero nested lambdas for strict CUDA 13.0.88 compliance and 0 B extra persistent GPU VRAM).
    void record_initial_rms_() {
        const int ne = n_ens_, nz = nz_, nyc = ny_c_, nxc = nx_c_;
        const int n_lev = kNumVars3D * nz;
        init_rms_3d_.assign(static_cast<size_t>(std::max(0, n_lev)), 0.0);
        init_rms_psfc_ = 0.0;
        if (ne < 2 || nz <= 0 || nyc <= 0 || nxc <= 0 || pert_3d_.size() == 0) return;

        const double inv_n3 = 1.0 / (static_cast<double>(ne) * static_cast<double>(nyc) * static_cast<double>(nxc));
        View1D<double> d_ssq("dualres.init_ssq_tmp", n_lev);
        Kokkos::deep_copy(d_ssq, 0.0);
        auto p3d = pert_3d_;
        Kokkos::parallel_for(
            "dualres.step_init_ssq_3d",
            detail::make_dualres_policy_3d(ne * kNumVars3D, nz, nyc * nxc),
            KOKKOS_LAMBDA(int slot, int k, int ji) {
                const int c = slot % kNumVars3D;
                const int j = ji / nxc;
                const int i = ji % nxc;
                const double v = static_cast<double>(static_cast<float>(p3d(slot, k, j, i)));
                Kokkos::atomic_add(&d_ssq(c * nz + k), v * v);
            });
        auto h_ssq = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_ssq);
        for (int t = 0; t < n_lev; ++t) {
            init_rms_3d_[static_cast<size_t>(t)] = std::sqrt(std::max(0.0, h_ssq(t) * inv_n3));
        }

        auto pps = pert_psfc_;
        double ssq_p = 0.0;
        Kokkos::parallel_reduce(
            "dualres.step_init_rms_psfc",
            detail::make_dualres_policy_3d(ne, nyc, nxc),
            KOKKOS_LAMBDA(int m, int j, int i, double& acc) {
                const double v = static_cast<double>(static_cast<float>(pps(m, j, i)));
                acc += v * v;
            },
            ssq_p);
        init_rms_psfc_ = std::sqrt(std::max(0.0, ssq_p * inv_n3));
    }

    void restore_level_rms_inplace_() {
        const int ne = n_ens_, nz = nz_, nyc = ny_c_, nxc = nx_c_;
        const int n_lev = kNumVars3D * nz;
        if (ne < 2 || nz <= 0 || nyc <= 0 || nxc <= 0 ||
            static_cast<int>(init_rms_3d_.size()) != n_lev) {
            return;
        }
        const double inv_n3 = 1.0 / (static_cast<double>(ne) * static_cast<double>(nyc) * static_cast<double>(nxc));
        View1D<double> d_ssq("dualres.cur_ssq_tmp", n_lev);
        Kokkos::deep_copy(d_ssq, 0.0);
        auto p3d = pert_3d_;
        Kokkos::parallel_for(
            "dualres.step_cur_ssq_3d",
            detail::make_dualres_policy_3d(ne * kNumVars3D, nz, nyc * nxc),
            KOKKOS_LAMBDA(int slot, int k, int ji) {
                const int c = slot % kNumVars3D;
                const int j = ji / nxc;
                const int i = ji % nxc;
                const double v = static_cast<double>(static_cast<float>(p3d(slot, k, j, i)));
                Kokkos::atomic_add(&d_ssq(c * nz + k), v * v);
            });
        auto h_ssq = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_ssq);
        View1D<double> d_fac("dualres.rms_fac_tmp", n_lev);
        auto h_fac = Kokkos::create_mirror_view(d_fac);
        bool any_scale = false;
        for (int t = 0; t < n_lev; ++t) {
            const double tgt = init_rms_3d_[static_cast<size_t>(t)];
            const double cur = std::sqrt(std::max(0.0, h_ssq(t) * inv_n3));
            double fac = 1.0;
            if (tgt > 1.0e-12 && cur > 1.0e-12) {
                fac = std::max(0.5, std::min(4.0, tgt / cur));
                if (std::abs(fac - 1.0) > 1.0e-9) any_scale = true;
            }
            h_fac(t) = fac;
        }
        if (any_scale) {
            Kokkos::deep_copy(d_fac, h_fac);
            Kokkos::parallel_for(
                "dualres.step_scale_rms_3d",
                detail::make_dualres_policy_3d(ne * kNumVars3D, nz, nyc * nxc),
                KOKKOS_LAMBDA(int slot, int k, int ji) {
                    const int c = slot % kNumVars3D;
                    const int j = ji / nxc;
                    const int i = ji % nxc;
                    const double fac = d_fac(c * nz + k);
                    const double v = static_cast<double>(static_cast<float>(p3d(slot, k, j, i)));
                    p3d(slot, k, j, i) = StorageReal(static_cast<float>(v * fac));
                });
        }

        if (init_rms_psfc_ > 1.0e-12) {
            auto pps = pert_psfc_;
            double ssq_p = 0.0;
            Kokkos::parallel_reduce(
                "dualres.step_cur_rms_psfc",
                detail::make_dualres_policy_3d(ne, nyc, nxc),
                KOKKOS_LAMBDA(int m, int j, int i, double& acc) {
                    const double v = static_cast<double>(static_cast<float>(pps(m, j, i)));
                    acc += v * v;
                },
                ssq_p);
            const double cur_p = std::sqrt(std::max(0.0, ssq_p * inv_n3));
            if (cur_p > 1.0e-12) {
                const double fac_p = std::max(0.5, std::min(4.0, init_rms_psfc_ / cur_p));
                Kokkos::parallel_for(
                    "dualres.step_scale_psfc",
                    detail::make_dualres_policy_3d(ne, nyc, nxc),
                    KOKKOS_LAMBDA(int m, int j, int i) {
                        const double v = static_cast<double>(static_cast<float>(pps(m, j, i)));
                        pps(m, j, i) = StorageReal(static_cast<float>(v * fac_p));
                    });
            }
        }
        // Re-center after StorageReal scaling so exact zero ensemble mean holds even under BF16 quantization
        recenter_inplace_();
    }

    void recenter_inplace_() {
        const int ne = n_ens_, nz = nz_, nyc = ny_c_, nxc = nx_c_;
        const double inv_ne = 1.0 / static_cast<double>(ne);
        auto p3d = pert_3d_;
        auto pps = pert_psfc_;

        Kokkos::parallel_for(
            "dualres.step_recenter_3d",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
                for (int m = 0; m < ne; ++m) {
                    const int b = m * kNumVars3D;
                    m0 += static_cast<double>(static_cast<float>(p3d(b + 0, k, j, i)));
                    m1 += static_cast<double>(static_cast<float>(p3d(b + 1, k, j, i)));
                    m2 += static_cast<double>(static_cast<float>(p3d(b + 2, k, j, i)));
                    m3 += static_cast<double>(static_cast<float>(p3d(b + 3, k, j, i)));
                }
                m0 *= inv_ne; m1 *= inv_ne; m2 *= inv_ne; m3 *= inv_ne;
                for (int m = 0; m < ne; ++m) {
                    const int b = m * kNumVars3D;
                    p3d(b + 0, k, j, i) = StorageReal(static_cast<float>(static_cast<double>(static_cast<float>(p3d(b + 0, k, j, i))) - m0));
                    p3d(b + 1, k, j, i) = StorageReal(static_cast<float>(static_cast<double>(static_cast<float>(p3d(b + 1, k, j, i))) - m1));
                    p3d(b + 2, k, j, i) = StorageReal(static_cast<float>(static_cast<double>(static_cast<float>(p3d(b + 2, k, j, i))) - m2));
                    p3d(b + 3, k, j, i) = StorageReal(static_cast<float>(static_cast<double>(static_cast<float>(p3d(b + 3, k, j, i))) - m3));
                }
            });

        Kokkos::parallel_for(
            "dualres.step_recenter_psfc",
            detail::make_dualres_policy_2d(nyc, nxc),
            KOKKOS_LAMBDA(int j, int i) {
                double mp = 0.0;
                for (int m = 0; m < ne; ++m) mp += static_cast<double>(static_cast<float>(pps(m, j, i)));
                mp *= inv_ne;
                for (int m = 0; m < ne; ++m) {
                    pps(m, j, i) = StorageReal(static_cast<float>(static_cast<double>(static_cast<float>(pps(m, j, i))) - mp));
                }
            });
    }

private:
    CoarseStepperConfig scfg_{};
    int nx_c_ = 0, ny_c_ = 0, nz_ = 0, n_ens_ = 0;
    double dx_c_ = 10000.0, dy_c_ = 10000.0;
    View4D<StorageReal> pert_3d_;    // (n_ens * 4, nz, ny_c, nx_c) zero-mean BF16/FP32 perturbations
    View3D<StorageReal> pert_psfc_;  // (n_ens, ny_c, nx_c)
    View3D<Real> bg_u_, bg_v_;       // (nz, ny_c, nx_c)
    std::vector<double> init_rms_3d_; // Host-only (4 * nz) initial per-level RMS (0 B GPU VRAM!)
    double init_rms_psfc_ = 0.0;
};

}  // namespace echo::da
