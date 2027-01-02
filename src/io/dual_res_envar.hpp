#pragma once

// Dual-resolution flow-dependent hybrid ensemble covariance operator (B_ens).
// Localizes coarse-grid ensemble perturbations via symmetric Thomas recursive
// filters and prolongates/restricts between coarse and fine grids with exact
// discrete adjoints (<P x_c, y_f> == <x_c, P^T y_f>). Includes a coarse-grid
// perturbation stepper and external ensemble NetCDF-4 streaming ingest.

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
                    const View2D<Real>& h_topo_c    = View2D<Real>{});

    // Build centered, inflated coarse ensemble perturbations stored in StorageReal (BF16/FP32)
    //   x'_m = infl_factor * (x_m - mean(x)) / sqrt(M - 1)
    void build_perturbations(const CoarseEnsembleMembers& members);

    // Zero-copy bind to pre-centered StorageReal perturbations (e.g., from CoarseEnsembleStepper)
    // Avoids allocating a duplicate 3.53 GiB BF16 buffer on 80 GB H100!
    // If apply_norm_and_infl is true, applies infl_factor / sqrt(n_ens - 1) on the fly in FP64.
    void bind_coarse_perturbations(const View4D<StorageReal>& pert_3d,
                                   const View3D<StorageReal>& pert_psfc,
                                   int n_ens,
                                   bool apply_norm_and_infl = true);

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
                                        std::vector<double>& time_s_out);

    // Mode B helper: snapshot current perturbations as t_start endpoint before CoarseEnsembleStepper::step()
    void snapshot_start_endpoint();

    // Configure 4D-DualRes-EnVar leg window [t_leg_start_s, t_leg_end_s] with 0 B extra GPU VRAM
    void set_leg_4d_window(double t_leg_start_s, double t_leg_end_s);

    bool has_4d_endpoints() const {
        return initialized_ && n_ens_ >= 2 && has_4d_window_ &&
               (xp_3d_seq_.size() >= 2 || xp_3d_.size() > 0);
    }

    // Prolongate member m's normalized perturbation at t_start (end_slot=false) or
    // t_end (end_slot=true) onto fine/synoptic VarPhys::f3 layout (5, nz, ny_f, nx_f):
    //   slot 0: pi (k=0 from coarse psfc, k>0 zero for subsequent apply_K_hyd_f5_inplace)
    //   slot 1..4: theta, qv, u, v
    void prolongate_member_endpoint(int m, bool end_slot, const View4D<double>& dx_f5_out) const;

    // Normalize per-obs raw vertical column weights w_raw(n_obs, nz) using DualResEnVarOp's
    // own vertical localization L_z = L_z^{1/2} L_z^{1/2 T} so w_out^T L_z w_out == 1.0.
    void compute_col_loc_weights(const View2D<double>& w_raw,
                                 View2D<double>& col_loc_w_out) const;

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
                             const View4D<double>* dx_f5_out = nullptr) const;

    // Adapter: build coarse perturbations directly by area-averaging a fine-grid echo::State
    //   use_temperature_k: true -> T = (theta_bar + theta_p) * (pi_bar + pi_p); false -> theta_p
    //   use_psfc_pa:       true -> Psfc = p0 * (pi_bar(0) + pi_p(0))^(cp/Rd);   false -> pi_p(0)
    void build_perturbations_from_fine_state(const Grid& fine_grid,
                                             const ReferenceState& fine_ref,
                                             const State& fine_ens_state,
                                             bool use_temperature_k = true,
                                             bool use_psfc_pa = true);

    // ------------------------------------------------------------------------
    // Prolongation P: coarse -> fine (3D & 2D)
    // ------------------------------------------------------------------------
    void prolongate_3d(const View3D<double>& x_c, const View3D<double>& x_f) const;

    void prolongate_2d(const View2D<double>& x_c, const View2D<double>& x_f) const;

    // ------------------------------------------------------------------------
    // EXACT Discrete Adjoint Restriction P^T: fine -> coarse (zero-atomic gather!)
    //   Guarantees <P x_c, y_f> == <x_c, P^T y_f> to < 1e-12 (bitwise deterministic!)
    // ------------------------------------------------------------------------
    void restrict_adj_3d(const View3D<double>& y_f, const View3D<double>& y_c) const;

    void restrict_adj_2d(const View2D<double>& y_f, const View2D<double>& y_c) const;

    void prolongate_fields(const DualResFieldSet& x_c, DualResFieldSet& x_f,
                           double scale = 1.0, bool accumulate = false) const;

    void restrict_adj_fields(const DualResFieldSet& y_f, DualResFieldSet& y_c) const;

    // ------------------------------------------------------------------------
    // Coarse-Grid Schur Localization L_c^{1/2} & Exact Adjoint L_c^{1/2 T}
    // Per-node diagonal normalization in exact transpose order so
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
    void apply_L_half_2d_slice0_inplace(const View3D<double>& a) const;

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
                        double scale = 1.0, bool accumulate = false) const;

    // ------------------------------------------------------------------------
    // EXACT Discrete Adjoint U_e_dual^T(g_f) -> v_ens_out
    //   (U_e_dual^T g_f)_m = L_c^{1/2 T}( x'_m \cdot (P^T g_f) )
    //   Zero extra coarse 3D buffers; exact to < 1e-12 in both BF16=OFF & BF16=ON!
    // ------------------------------------------------------------------------
    void apply_U_e_dual_adj(const DualResFieldSet& g_f, DualResEnsCtrl& v_ens_out) const;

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
                          double* v_norm2_out = nullptr) const;

    // Direct ECHO real_case_io.cpp VarPhys::f3 (5, nz, ny_f, nx_f) Adapter:
    //   Maps VarPhys::f3 slots [0=pi(k=0->psfc), 1=theta/T, 2=qv, 3=u, 4=v] directly
    //   with hoisted P^T (ONCE before ensemble batching), coalesced M-innermost coarse
    //   localization sweeps, and hoisted P (ONCE after batching).
    // Safe when g_f5 aliases dx_f5 (finishes reading g_f5 before writes dx_f5).
    void apply_B_ens_dual_packed5(const View4D<double>& g_f5,
                                  const View4D<double>& dx_f5,
                                  double scale = 1.0,
                                  bool accumulate = false,
                                  double* v_norm2_out = nullptr) const;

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
                                   const View3D<StorageReal>& xpp_dst) const;

    void stream_finalize_center_gpu_(int ne,
                                     double inv_ne,
                                     double norm_p,
                                     const View4D<double>& d_sum3,
                                     const View2D<double>& d_sump,
                                     const View4D<StorageReal>& xp3_dst,
                                     const View3D<StorageReal>& xpp_dst) const;

    void resolve_endpoint_views_(bool end_slot,
                                 View4D<StorageReal>& xp3_a,
                                 View4D<StorageReal>& xp3_b,
                                 View3D<StorageReal>& xpp_a,
                                 View3D<StorageReal>& xpp_b,
                                 double& wa,
                                 double& wb,
                                 double& psc) const;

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
                         bool threshold_mask) const;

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

    void build_coarse_localization_(const View1D<double>& z_levels_m);

    void scale_1m_x_inplace_(const View3D<double>& a) const;

    void scale_1m_y_inplace_(const View3D<double>& a) const;

    void scale_1m_z_inplace_(const View3D<double>& a) const;

    void smooth_1m_x_inplace_(const View3D<double>& a) const;

    void smooth_1m_y_inplace_(const View3D<double>& a) const;

    void smooth_1m_z_inplace_(const View3D<double>& a) const;

    // Fused P^T(g_f) contracted with member m's perturbations -> alpha_out(nz, ny_c, nx_c)
    void restrict_contract_member_(int m, const DualResFieldSet& g_f,
                                   const View3D<double>& alpha_out) const;

    // Fused dx_f += scale * P( x'_m o alpha_in )
    void prolong_accumulate_member_(int m, const View3D<double>& alpha_in,
                                    DualResFieldSet& dx_f, double scale) const;

    // Batched M-innermost coalesced coarse-grid localization helpers (public for NVCC extended lambda rule)
    void ensure_batch_scratch_(int bm_target) const;

    void smooth_scale_batch_x_(const View4D<double>& a, int b_cnt, bool adj) const;

    void smooth_scale_batch_y_(const View4D<double>& a, int b_cnt, bool adj) const;

    void smooth_scale_batch_z_(const View4D<double>& a, int b_cnt, bool adj) const;

    double apply_coarse_B_batched_(const View4D<double>& gc3,
                                   const View2D<double>& gcp,
                                   const View4D<double>& dxc3,
                                   const View2D<double>& dxcp,
                                   bool compute_v_norm2) const;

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

    // Precomputed symmetric Thomas factors & exact per-node norms for L_c^{1/2}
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
                                     const CoarseStepperConfig& scfg = CoarseStepperConfig{});

    // Refresh coarse steering winds (bg_u_, bg_v_) from live fine-grid State (0 B extra persistent VRAM!)
    void refresh_bg_winds(const Grid& grid, const State& state);

    // Refresh coarse steering winds directly from a coarse DualResFieldSet (0 B extra VRAM!)
    void refresh_bg_winds(const DualResFieldSet& bg_coarse);

    // Advance coarse ensemble perturbations by dt_s via substepped member-streamed semi-Lagrangian
    // advection (4 x 900 s for a 3600 s leg) with exact per-level RMS variance preservation
    // and zero ensemble mean. Uses ONLY a single 1-variable 1-member FP32 scratch slab
    // (0 B extra persistent GPU VRAM -> H100-safe < 3.8 GiB peak!).
    void step(double dt_s);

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
    void record_initial_rms_();

    void restore_level_rms_inplace_();

    void recenter_inplace_();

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
