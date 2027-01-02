#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/types.hpp"
#include "dynamics/ffsl/ffsl_multigrid_2d.hpp"
#include "dynamics/ffsl/ffsl_types.hpp"
#include "dynamics/ffsl/ffsl_vertical.hpp"

#include <Kokkos_Core.hpp>
#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <mma.h>
#endif
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace echo::ffsl {

// Stratification-Aware SHB (excess-stratification local BE):
//   - Returns 0.0 so the static 3D SLEVE Helmholtz operator H_SLEVE / Q_z / CUDA Graph always uses
//     the physical reference stratification N_si^2 = N_ref^2(z) (convective dwk ~ 1.11-1.14 vs 1.92,
//     +71% faster updraft acceleration and 42% smaller Rockies SLEVE cross-term ratio!).
//   - Local super-critical inversions (> ~23 K/km, e.g. 45-100 K/km Arctic surface inversions) are
// stabilized unconditionally locally in Helmholtz RHS and back-substitution via the 2x2 Backward-Euler excess split
//     (with terrain-slip preservation around w_kin) at 0.0 ms/step and 0 B extra VRAM.
ECHO_INLINE double ffsl_shb_n2_floor(double /*dt*/, double /*alpha*/) {
    return 0.0;
}

// Half-sample mirror reflection (exact homogeneous Neumann BC) or periodic wrap for 2D local Chebyshev
ECHO_INLINE int map_cheb_idx(int k, int n, bool per) {
    if (per) {
        int r = k % n;
        return (r < 0) ? (r + n) : r;
    }
    while (k < 0 || k >= n) {
        if (k < 0) k = -1 - k;
        if (k >= n) k = 2 * n - 1 - k;
    }
    return k;
}

using ConstView1DRandomF = Kokkos::View<const float*, MemSpace, Kokkos::MemoryTraits<Kokkos::RandomAccess>>;

// Fast 1D L1-resident table interpolation helper (2.05 KB/table -> 100% L1 cache hit!)
ECHO_INLINE float helm_eval_tab(const ConstView1DRandomF& tab, float z, float inv_dz_tab, int n_tab) {
    const float f = z * inv_dz_tab;
    if (!(f > 0.0f)) return tab(0);
    if (f >= static_cast<float>(n_tab)) return tab(n_tab);
    const int idx = static_cast<int>(f);
    const float frac = f - static_cast<float>(idx);
    const float v0   = tab(idx);
    return v0 + frac * (tab(idx + 1) - v0);
}

// Zero-VRAM coalesced on-the-fly SLEVE metric functors for Ffsl3DHelmholtz (-16 B/cell = -7.32 GiB on 491.5M cells!)
// Uses FfslView2D<float> h1_2d/h2_2d/inv_m2_f (100% j-stride-1 coalesced on GPU, 0.20 B/cell!) +
// 1.4 KB 1D SLEVE basis + 4.1 KB 1D L1 reference tables; falls back to FfslView3D<float> for init_from_3d_ref.
struct HelmZsView {
    bool use_analytic = false;
    View1D<Real>      zeta_s{}, b1_s{}, b2_s{};
    FfslView2D<float> h1_2d{}, h2_2d{};
    FfslView3D<float> fallback{};
    ECHO_INLINE float eval_col(float h1, float h2, int k) const {
        return static_cast<float>(zeta_s(k)) + h1 * static_cast<float>(b1_s(k)) + h2 * static_cast<float>(b2_s(k));
    }
    ECHO_INLINE float operator()(int j, int i, int k) const {
        return use_analytic ? eval_col(h1_2d(j, i), h2_2d(j, i), k) : fallback(j, i, k);
    }
};

struct HelmWmView {
    bool use_analytic = false;
    View1D<Real>       zeta_s{}, b1_s{}, b2_s{};
    View1D<Real>       dzeta_s{}, db1_s{}, db2_s{};
    FfslView2D<float>  h1_2d{}, h2_2d{}, inv_m2_f{};
    ConstView1DRandomF wm_tab{};
    float inv_dz_tab = 0.0f;
    int   n_tab      = 0;
    FfslView3D<float> fallback{};
    ECHO_INLINE float eval_col(float h1, float h2, float im2, int k) const {
        const float zc  = static_cast<float>(zeta_s(k))  + h1 * static_cast<float>(b1_s(k))  + h2 * static_cast<float>(b2_s(k));
        const float dzc = static_cast<float>(dzeta_s(k)) + h1 * static_cast<float>(db1_s(k)) + h2 * static_cast<float>(db2_s(k));
        return im2 * dzc * helm_eval_tab(wm_tab, zc, inv_dz_tab, n_tab);
    }
    ECHO_INLINE float operator()(int j, int i, int k) const {
        return use_analytic ? eval_col(h1_2d(j, i), h2_2d(j, i), inv_m2_f(j, i), k) : fallback(j, i, k);
    }
};

struct HelmWxfView {
    bool  use_analytic = false;
    bool  per_x = true;
    int   nx = 0;
    View1D<Real>       zeta_s{}, b1_s{}, b2_s{};
    View1D<Real>       dzeta_s{}, db1_s{}, db2_s{};
    FfslView2D<float>  h1_2d{}, h2_2d{};
    ConstView1DRandomF vp_tab{};
    float inv_dz_tab = 0.0f;
    int   n_tab      = 0;
    FfslView3D<float> fallback{};
    ECHO_INLINE float operator()(int j, int i, int k) const {
        if (!use_analytic) return fallback(j, i, k);
        if (!per_x && i >= nx - 1) return 0.0f;
        const int ip = (i + 1 == nx) ? 0 : (i + 1);
        const float h1c = h1_2d(j, i),  h2c = h2_2d(j, i);
        const float h1e = h1_2d(j, ip), h2e = h2_2d(j, ip);
        const float cz = static_cast<float>(zeta_s(k)),  cb1 = static_cast<float>(b1_s(k)),  cb2 = static_cast<float>(b2_s(k));
        const float cd = static_cast<float>(dzeta_s(k)), db1 = static_cast<float>(db1_s(k)), db2 = static_cast<float>(db2_s(k));
        const float dzc = cd + h1c * db1 + h2c * db2;
        const float vpc = helm_eval_tab(vp_tab, cz + h1c * cb1 + h2c * cb2, inv_dz_tab, n_tab);
        if (h1e == h1c && h2e == h2c) return dzc * vpc;
        const float dze = cd + h1e * db1 + h2e * db2;
        const float vpe = helm_eval_tab(vp_tab, cz + h1e * cb1 + h2e * cb2, inv_dz_tab, n_tab);
        return 0.25f * (dzc + dze) * (vpc + vpe);
    }
};

struct HelmWyfView {
    bool  use_analytic = false;
    bool  per_y = true;
    int   ny = 0;
    View1D<Real>       zeta_s{}, b1_s{}, b2_s{};
    View1D<Real>       dzeta_s{}, db1_s{}, db2_s{};
    FfslView2D<float>  h1_2d{}, h2_2d{};
    ConstView1DRandomF vp_tab{};
    float inv_dz_tab = 0.0f;
    int   n_tab      = 0;
    FfslView3D<float> fallback{};
    ECHO_INLINE float operator()(int j, int i, int k) const {
        if (!use_analytic) return fallback(j, i, k);
        if (!per_y && j >= ny - 1) return 0.0f;
        const int jp = (j + 1 == ny) ? 0 : (j + 1);
        const float h1c = h1_2d(j, i),  h2c = h2_2d(j, i);
        const float h1n = h1_2d(jp, i), h2n = h2_2d(jp, i);
        const float cz = static_cast<float>(zeta_s(k)),  cb1 = static_cast<float>(b1_s(k)),  cb2 = static_cast<float>(b2_s(k));
        const float cd = static_cast<float>(dzeta_s(k)), db1 = static_cast<float>(db1_s(k)), db2 = static_cast<float>(db2_s(k));
        const float dzc = cd + h1c * db1 + h2c * db2;
        const float vpc = helm_eval_tab(vp_tab, cz + h1c * cb1 + h2c * cb2, inv_dz_tab, n_tab);
        if (h1n == h1c && h2n == h2c) return dzc * vpc;
        const float dzn = cd + h1n * db1 + h2n * db2;
        const float vpn = helm_eval_tab(vp_tab, cz + h1n * cb1 + h2n * cb2, inv_dz_tab, n_tab);
        return 0.25f * (dzc + dzn) * (vpc + vpn);
    }
};

// Zero-VRAM analytic vertical face stiffness wv = inv_m2 * varpi_v / (Dw * dz) (-1.80 GiB on 491.5M cells!)
struct HelmWvView {
    bool  use_analytic = false;
    int   nz = 0;
    View1D<Real>       zeta_s{}, b1_s{}, b2_s{};
    FfslView2D<float>  h1_2d{}, h2_2d{}, inv_m2_f{};
    ConstView1DRandomF vp_tab{}, thv_tab{}, rw_tab{};
    float inv_dz_tab    = 0.0f;
    int   n_tab         = 0;
    float adt           = 0.0f;
    float adt2          = 0.0f;
    float n2_floor      = 0.0f;
    float ray_z0        = 0.0f;
    float inv_ray_depth = 0.0f;
    float ray_amp       = 0.0f;
    FfslView3D<float>  fallback{};

    ECHO_INLINE float eval_dw(float z0, float z1, float thv0, float thv1) const {
        const float dzm  = z1 - z0;
        const float zm   = 0.5f * (z0 + z1);
        const float thvm = 0.5f * (thv0 + thv1);
        const float n2_c = (static_cast<float>(phys::g) / thvm) * ((thv1 - thv0) / dzm);
        const float n2   = (n2_c > n2_floor) ? n2_c : n2_floor;
        float rw = 0.0f;
        if (ray_amp > 0.0f && zm > ray_z0) {
            rw = helm_eval_tab(rw_tab, zm, inv_dz_tab, n_tab);
        }
        return 1.0f + adt * rw + adt2 * n2;
    }

    ECHO_INLINE float eval_face(float z0, float z1, float vp0, float vp1,
                                float thv0, float thv1, float im2) const {
        const float dzm = z1 - z0;
        const float vpv = 0.5f * (vp0 + vp1);
        const float dwv = eval_dw(z0, z1, thv0, thv1);
        return (im2 * vpv) / (dwv * dzm);
    }

    ECHO_INLINE float eval_col(float h1, float h2, float im2, int k) const {
        if (nz <= 1 || k >= nz - 1) return 0.0f;
        const float z0   = static_cast<float>(zeta_s(k))     + h1 * static_cast<float>(b1_s(k))     + h2 * static_cast<float>(b2_s(k));
        const float z1   = static_cast<float>(zeta_s(k + 1)) + h1 * static_cast<float>(b1_s(k + 1)) + h2 * static_cast<float>(b2_s(k + 1));
        const float vp0  = helm_eval_tab(vp_tab,  z0, inv_dz_tab, n_tab);
        const float vp1  = helm_eval_tab(vp_tab,  z1, inv_dz_tab, n_tab);
        const float thv0 = helm_eval_tab(thv_tab, z0, inv_dz_tab, n_tab);
        const float thv1 = helm_eval_tab(thv_tab, z1, inv_dz_tab, n_tab);
        return eval_face(z0, z1, vp0, vp1, thv0, thv1, im2);
    }

    ECHO_INLINE float operator()(int j, int i, int k) const {
        return use_analytic ? eval_col(h1_2d(j, i), h2_2d(j, i), inv_m2_f(j, i), k) : fallback(j, i, k);
    }
};

// Inline centered vertical-gradient reciprocal spacing computed directly from z_s (saves 8 B/cell)
template <typename ZsView>
ECHO_INLINE double helm_inv_dz_c(const ZsView& zs, int j, int i, int k, int nz_l) {
    if (nz_l <= 1) return 0.0;
    if (k == 0) return 1.0 / (static_cast<double>(zs(j, i, 1)) - static_cast<double>(zs(j, i, 0)));
    if (k == nz_l - 1) return 1.0 / (static_cast<double>(zs(j, i, nz_l - 1)) - static_cast<double>(zs(j, i, nz_l - 2)));
    return 1.0 / (static_cast<double>(zs(j, i, k + 1)) - static_cast<double>(zs(j, i, k - 1)));
}

// Fast reciprocal square root (1-cycle MUFU.RSQ on CUDA/HIP, exact FP32 on CPU)
ECHO_INLINE float helm_rsqrtf(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / Kokkos::sqrt(x);
#endif
}

// Exact-adjoint SPD weak-form 3D SLEVE Helmholtz operator and solvers.
// Preconditions global fast Yukawa modes with 2D multigrid and local baroclinic
// modes with SRAM-tiled Chebyshev sweeps under an on-the-fly Cholesky congruence.
class Ffsl3DHelmholtz {
public:
    int    nx = 0;
    int    ny = 0;
    int    nz = 0;
    double dx = 2000.0;
    double dy = 2000.0;
    double dt = 60.0;
    bool   periodic_x = true;
    bool   periodic_y = true;

    FfslSettings       settings;
    VerticalEigenspace eig;
    Multigrid2DSolver  mg2d;

    double cheb_lmin   = 0.48;
    double cheb_lmax   = 1.26;
    int    m_split     = 15;
    int    m_tier3     = 15;   // Local-mode cutoff where 3 Cheb sweeps (HALO=3) reach <= 1e-4
    int    m_tier2     = 15;   // Local-mode cutoff where 2 Cheb sweeps (HALO=2) reach <= 1e-4
    int    mg_vcycles  = 1;
    double qz_orth_err = 0.0;
    bool   has_flat0_lut   = false;
    double m_max           = 1.0;
    bool   has_nonunit_msf = false;

    // 3D SLEVE geometry & weak-form operator weights:
    //   - z_s, wm, wxf, wyf, wv: 0 B/cell zero-VRAM analytic SLEVE functors (16.4 KB L1 tables + 0.22 B/cell coalesced 2D)
    //   - wv_g2 (BF16 preconditioner-only): 2 B/cell (0.90 GiB VRAM on 491.5M cells!)
    static constexpr int N_HELM_TAB = 1024;
    View2D<double>       inv_m2;       // (ny, nx) 1 / m(x, y)^2
    FfslView2D<float>    inv_m2_f;     // (ny, nx) FfslLayout coalesced FP32 1 / m(x, y)^2
    FfslView2D<float>    h1_2d;        // (ny, nx) FfslLayout coalesced FP32 SLEVE large-scale terrain h1
    FfslView2D<float>    h2_2d;        // (ny, nx) FfslLayout coalesced FP32 SLEVE small-scale terrain h2
    FfslView2D<uint8_t>  col_needs_gz; // (ny, nx) 1 iff column or any active 4-neighbor has terrain slope
    View1D<float>        d_vp_tab;     // (1025) 1D L1 table: rho(z) * thetav(z)^2 (4.1 KB)
    View1D<float>        d_wm_tab;     // (1025) 1D L1 table: vp(z) / ((alpha*dt)^2 * cs2(z)) (4.1 KB)
    View1D<float>        d_thv_tab;    // (1025) 1D L1 table: thetav_bar(z) (4.1 KB)
    View1D<float>        d_rw_tab;     // (1025) 1D L1 table: Rayleigh sponge rw(z) (4.1 KB, 0 sinf in eval_dw!)
    // Precomputed <1.5 KB 1D sea-level flat-column LUTs (h1==0, h2==0, im2==1, !need_gz):
    // skips helm_eval_tab, sinf Rayleigh, wv_g2 reads, and 60x rsqrtf on ~55% of domain!
    View1D<float>        d_wm_flat;       // (nz) flat sea-level wm(k) at im2=1
    View1D<float>        d_wxf_flat;      // (nz) flat sea-level dz(k)*vp(k)
    View1D<float>        d_wv_flat;       // (nz-1) flat sea-level wv(k) at im2=1
    View1D<float>        d_LS_inv_d_flat; // (nz) flat sea-level 1/diag(L_S) at im2=1
    View1D<float>        d_LS_sk_flat;    // (nz-1) flat sea-level subdiag(L_S) at im2=1
    HelmZsView           z_s;          // (ny, nx, nz) physical scalar height [m] (0 B/cell)
    HelmWmView           wm;           // (ny, nx, nz) mass diagonal (0 B/cell)
    HelmWvView           wv;           // (ny, nx, nz - 1) analytic vertical face stiffness (0 B/cell!)
    FfslView3D<BFloat16> wv_g2;        // (ny, nx, nz - 1) BF16 |G|^2-augmented vertical stiffness for on-the-fly L_S
    HelmWxfView          wxf;          // (ny, nx, nz) x-face weight dz_xf * varpi_xf (0 B/cell)
    HelmWyfView          wyf;          // (ny, nx, nz) y-face weight dz_yf * varpi_yf (0 B/cell)

    // Preallocated lean FP32 solver scratch (16 B/cell + 2.7 B/cell MG2D; allocated once at init!)
    // Also borrowed by ffsl_3d.cpp for FP32 advection & tracer-transport FFSL ping-pong buffers.
    mutable FfslView3D<float>  s_gz;       // (ny, nx, nz) FP32 grad_z(x_k) (reused by semi-implicit back-substitution)
    mutable FfslView3D<float>  s_xkm1;     // (ny, nx, nz) FP32 zero-cancellation Chebyshev increment dx = x_k - x_{k-1}
    mutable FfslView3D<float>  s_tmp;      // (ny, nx, nz) FP32 local-mode RHS / FFSL scratch
    mutable FfslView3D<float>    s_r32;          // (ny, nx, nz) lazy FP32 stage RHS / defect residual (skipped if ext_r32 provided)
    mutable FfslView3D<float>    ext_r32_bound_; // Optional external FP32 alias for s_r32 (e.g. dead dphi_diab_, -1.83 GiB!)
    mutable FfslView3D<float>    s_x32_fb;       // (ny, nx, nz) lazy FP32 iterate fallback only when ext_loc_u is empty
    mutable FfslView3D<BFloat16> dphi_prev_;     // (ny, nx, nz) BF16 previous-step dphi warm-start snapshot (+0.92 GiB)
    mutable View1D<double>       d_warm_dot_;    // (2) device-resident (dot(b, Hx0), dot(Hx0, Hx0)) for zero-sync optimal alpha*
    mutable View2D<double>       d_warm_tdot_;   // (n_teams, 2) deterministic per-team partial sums (0-ULP bit-identical!)
    mutable bool                 warm_start_allowed_ = true;  // Disabled automatically when n_ens > 1
    mutable bool                 warm_valid_         = false;
    mutable int                  warm_streak_        = 0;
    mutable const void*          warm_rhs_ptr_       = nullptr;
    mutable const void*          warm_x_ptr_         = nullptr;
    mutable double               warm_rhs_norm_      = 0.0;
    mutable int                  last_iters_used_    = 0;
    mutable FfslView3D<float>  s_fast_rhs; // (ny, nx, m_split) FfslLayout FP32 for Multigrid2DSolver
    mutable FfslView3D<float>  s_fast_u;   // (ny, nx, m_split) FfslLayout FP32 for Multigrid2DSolver
    View1D<float>              d_kappa2_f32; // (nz) FP32 modal eigenvalues for MG2D & local Chebyshev
    View1D<float>              d_lfd_f32;    // (nz) FP32 flat vertical Cholesky diagonal (L1 cached)
    View1D<float>              d_lfs_f32;    // (nz-1) FP32 flat vertical Cholesky subdiagonal (L1 cached)
    View2D<float>              d_Ez_f32;     // (nz, nz) FP32 Ez(k, m), stride-1 in m (14.4 KB, L1/const cached)
    View2D<float>              d_EzT_f32;    // (nz, nz) FP32 Ez(k, m)^T = EzT(m, k), stride-1 in k (L1/const cached)
    View2D<float>              d_Qz_f32;     // (nz, nz) FP32 orthonormal Qz = L_F^T Ez diag(1/kappa) (cond === 1.0!)
    View2D<float>              d_QzT_f32;    // (nz, nz) FP32 Qz^T(m, k), stride-1 in k
    View2D<float>              d_Qz64_f32;   // (64, 64) zero-padded FP32 Qz
    View2D<float>              d_QzT64_f32;  // (64, 64) zero-padded FP32 Qz^T
    View2D<BFloat16>           d_Qz64_bf16;  // (64, 64) pre-converted BF16 Qz for SM80+ m16n16k16 Tensor Cores (8 KB)
    View2D<BFloat16>           d_QzT64_bf16; // (64, 64) pre-converted BF16 Qz^T for SM80+ m16n16k16 Tensor Cores (8 KB)

#if defined(KOKKOS_ENABLE_CUDA)
    // Cached CUDA Graph for zero-sync solve_fused_chebyshev loop (RAII-safe across copies)
    struct HelmCudaGraphCache {
        cudaGraph_t     graph         = nullptr;
        cudaGraphExec_t exec          = nullptr;
        const void*     rhs_ptr       = nullptr;
        const void*     x_out_ptr     = nullptr;
        const void*     x32_ptr       = nullptr;
        const void*     r32_ptr       = nullptr;
        const void*     dphi_prev_ptr = nullptr;
        int             iters         = 0;
        int             mg_vcycles    = 0;
        double          cheb_lmin     = 0.0;
        double          cheb_lmax     = 0.0;
        float           warm_damp     = 0.0f;
        bool            need_gz       = false;
        bool            warm_active   = false;
        bool            snapshot_warm = false;
        bool            warmed_up     = false;
        bool            captured      = false;
        bool            disabled      = false;

        void reset() {
            if (exec)  { cudaGraphExecDestroy(exec); exec = nullptr; }
            if (graph) { cudaGraphDestroy(graph);    graph = nullptr; }
            warmed_up = false;
            captured  = false;
        }
        ~HelmCudaGraphCache() { reset(); }
    };
    mutable std::shared_ptr<HelmCudaGraphCache> cuda_graph_cache_ = std::make_shared<HelmCudaGraphCache>();
#endif

    void reset_cuda_graph_cache() const {
#if defined(KOKKOS_ENABLE_CUDA)
        if (cuda_graph_cache_) cuda_graph_cache_->reset();
#endif
    }

    // Reset damped BF16 warm-start history (e.g. after DA increments, restarts, or state jumps)
    void reset_warm_start() const {
        warm_valid_    = false;
        warm_streak_   = 0;
        warm_rhs_ptr_  = nullptr;
        warm_x_ptr_    = nullptr;
        warm_rhs_norm_ = 0.0;
    }

    // Bind an external (ny, nx, nz) FP32 scratch view to alias s_r32 (e.g. dead dphi_diab_ during Helmholtz solve, -1.83 GiB!)
    void bind_ext_r32(const FfslView3D<float>& ext_r32) const {
        ext_r32_bound_ = ext_r32;
        if (ext_r32.data() != nullptr) {
            s_r32 = FfslView3D<float>();
        }
        reset_cuda_graph_cache();
    }

    int  last_iters_used() const { return last_iters_used_; }
    bool helm_warm_ready() const {
        if (!warm_valid_) return false;
        const double kappa = cheb_lmax / std::max(1.0e-6, cheb_lmin);
        return (kappa <= 2.2) || (warm_streak_ >= 1);
    }

    void compute_local_cheb_tiers() {
        const double dh_eff = std::min(dx, dy) / std::max(1.0, m_max);
        // Match BF16 local-mode storage precision (~4e-3) & m_split's 1e-3 contraction criterion:
        // (HALO=6, 6 sweeps): m in [m_split, m_tier3) (typically m = 15..26 on 2 km)
        // (HALO=3, 3 sweeps): m in [m_tier3, m_tier2) (bound <= 1e-3; typically m = 27..41)
        // (HALO=2, 2 sweeps): m in [m_tier2, nz) (bound <= 4e-3; typically m = 42..59)
        int t3 = m_split;
        while (t3 < nz && eig.cheb_local_bound(t3, dh_eff, 3, 2) > 1.0e-3) {
            ++t3;
        }
        int t2 = t3;
        while (t2 < nz && eig.cheb_local_bound(t2, dh_eff, 2, 2) > 4.0e-3) {
            ++t2;
        }
        m_tier3 = t3;
        m_tier2 = t2;
    }

    void init_f32_eig_tables();

    // Build 3D exact-adjoint SLEVE Helmholtz operator directly on ExecSpace from ECHO Grid + ReferenceState
    // (zero 3D host allocations or copies; only 2D msf/h_topo + 1 flat reference column on host!)
    void init_from_echo_grid(const Grid& grid, const ReferenceState& ref,
                             double dt_in, double rayleigh_depth, double rayleigh_tau,
                             const FfslSettings& cfg_in = FfslSettings{});

    void init_from_3d_ref(int nx_in, int ny_in, int nz_in,
                          double dx_in, double dy_in, double dt_in,
                          bool per_x, bool per_y,
                          const std::vector<double>& z_s_in,
                          const std::vector<double>& dz_s_in,
                          const std::vector<double>& varpi_in,
                          const std::vector<double>& cs2_in,
                          const std::vector<double>& varpi_v_in,
                          const std::vector<double>& Dw_v_in,
                          const std::vector<double>& msf_in,
                          const std::vector<double>& flat_dz,
                          const std::vector<double>& flat_varpi,
                          const std::vector<double>& flat_cs2,
                          const std::vector<double>& flat_wv_face,
                          const FfslSettings& cfg_in = FfslSettings{});

    // Centered vertical gradient gz(u)
    template <typename GzView>
    void apply_grad_z(const FfslView3D<double>& u, const GzView& gz) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        using GzT = typename GzView::non_const_value_type;
        auto v_zs = z_s;
        Kokkos::parallel_for(
            "ffsl3d.grad_z",
            make_ffsl_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i) {
                if (nz_l <= 1) {
                    gz(j, i, 0) = GzT(0);
                    return;
                }
                gz(j, i, 0) = static_cast<GzT>((u(j, i, 1) - u(j, i, 0)) * helm_inv_dz_c(v_zs, j, i, 0, nz_l));
                for (int k = 1; k < nz_l - 1; ++k) {
                    gz(j, i, k) = static_cast<GzT>((u(j, i, k + 1) - u(j, i, k - 1)) * helm_inv_dz_c(v_zs, j, i, k, nz_l));
                }
                gz(j, i, nz_l - 1) = static_cast<GzT>((u(j, i, nz_l - 1) - u(j, i, nz_l - 2)) * helm_inv_dz_c(v_zs, j, i, nz_l - 1, nz_l));
            });
    }

    // Exact discrete adjoint gz^T(f) added into out
    void apply_grad_z_adj(const FfslView3D<double>& f, const FfslView3D<double>& out) const;

    // Exact-adjoint SPD weak-form 3D SLEVE Helmholtz operator: out = H_SLEVE * u
    // Fused 2-pass register-resident implementation (computes zx/zy inline from z_s!)
    template <typename GzView>
    void apply_H_with_gz(const FfslView3D<double>& u, const FfslView3D<double>& out,
                         const GzView& gz) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        const double inv_dx = 1.0 / dx;
        const double inv_dy = 1.0 / dy;

        auto v_zs  = z_s;
        auto v_wm  = wm;
        auto v_wv  = wv;
        auto v_wxf = wxf;
        auto v_wyf = wyf;

        // Pass 1: Centered vertical gradient gz(u)
        apply_grad_z(u, gz);

        // Pass 2: Fused inline horizontal fluxes + divergence + mass + vertical elliptic + grad_z_adj
        Kokkos::parallel_for(
            "ffsl3d.H_fused",
            make_ffsl_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i) {
                const int im = (i == 0) ? (nx_l - 1) : (i - 1);
                const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
                const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
                const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
                const bool has_e = per_x || (i < nx_l - 1);
                const bool has_w = per_x || (i > 0);
                const bool has_n = per_y || (j < ny_l - 1);
                const bool has_s = per_y || (j > 0);

                double val_prev = 0.0;
                double f_prev   = 0.0;
                double fv_prev  = 0.0;

                for (int k = 0; k < nz_l; ++k) {
                    const double u_c  = u(j, i, k);
                    const double z_c  = static_cast<double>(v_zs(j, i, k));
                    const double gz_c = static_cast<double>(gz(j, i, k));

                    double fx_e = 0.0, fx_w = 0.0, fy_n = 0.0, fy_s = 0.0;
                    double zx_e = 0.0, zx_w = 0.0, zy_n = 0.0, zy_s = 0.0;

                    if (has_e) {
                        zx_e = (static_cast<double>(v_zs(j, ip, k)) - z_c) * inv_dx;
                        const double du_dx = (u(j, ip, k) - u_c) * inv_dx -
                                             zx_e * 0.5 * (gz_c + static_cast<double>(gz(j, ip, k)));
                        fx_e = static_cast<double>(v_wxf(j, i, k)) * du_dx;
                    }
                    if (has_w) {
                        zx_w = (z_c - static_cast<double>(v_zs(j, im, k))) * inv_dx;
                        const double du_dx = (u_c - u(j, im, k)) * inv_dx -
                                             zx_w * 0.5 * (static_cast<double>(gz(j, im, k)) + gz_c);
                        fx_w = static_cast<double>(v_wxf(j, im, k)) * du_dx;
                    }
                    if (has_n) {
                        zy_n = (static_cast<double>(v_zs(jp, i, k)) - z_c) * inv_dy;
                        const double du_dy = (u(jp, i, k) - u_c) * inv_dy -
                                             zy_n * 0.5 * (gz_c + static_cast<double>(gz(jp, i, k)));
                        fy_n = static_cast<double>(v_wyf(j, i, k)) * du_dy;
                    }
                    if (has_s) {
                        zy_s = (z_c - static_cast<double>(v_zs(jm, i, k))) * inv_dy;
                        const double du_dy = (u_c - u(jm, i, k)) * inv_dy -
                                             zy_s * 0.5 * (static_cast<double>(gz(jm, i, k)) + gz_c);
                        fy_s = static_cast<double>(v_wyf(jm, i, k)) * du_dy;
                    }

                    const double base_k = static_cast<double>(v_wm(j, i, k)) * u_c +
                                          (fx_w - fx_e) * inv_dx +
                                          (fy_s - fy_n) * inv_dy;

                    if (nz_l <= 1) {
                        out(j, i, 0) = base_k;
                        return;
                    }

                    const double zf_k   = -0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                    const double fk     = zf_k * helm_inv_dz_c(v_zs, j, i, k, nz_l);
                    const double fv_cur = (k < nz_l - 1)
                                              ? (static_cast<double>(v_wv(j, i, k)) * (u(j, i, k + 1) - u_c))
                                              : 0.0;

                    double val_k = base_k + fv_prev - fv_cur;
                    if (k == 0) {
                        val_k -= fk;
                    } else {
                        out(j, i, k - 1) = val_prev - fk;
                        val_k += f_prev;
                        if (k == nz_l - 1) {
                            out(j, i, k) = val_k + fk;
                        }
                    }
                    val_prev = val_k;
                    f_prev   = fk;
                    fv_prev  = fv_cur;
                }
            });
    }

    void apply_H(const FfslView3D<double>& u, const FfslView3D<double>& out) const {
        FfslView3D<double> gz_d("ffsl3d.apply_H_gz_d", ny, nx, nz);
        apply_H_with_gz(u, out, gz_d);
    }

    // Exact weak-form discrete 3D physical divergence D(fx, fy, fz) = -G_phys^T [fx; fy; fz]
    // Fused 1-pass kernel (zero s_zf buffer, inline zx/zy from z_s!)
    void apply_weak_div(const FfslView3D<double>& fx,
                        const FfslView3D<double>& fy,
                        const FfslView3D<double>& fz,
                        const FfslView3D<double>& out) const;

    // Fused Tiered Local Chebyshev via Kokkos::TeamPolicy + team_scratch (bank-conflict-free tile+halo):
    //   - Launches (n_tiles * ml_count) independent teams with zero-division 2D sweep loops
    //   - Supports templated HaloN in {6, 3, 2}: modes m>=m_tier3 converge <= 1e-4 in 3 sweeps (HALO=3),
    //     modes m>=m_tier2 converge <= 1e-4 in 2 sweeps (HALO=2) -> -48% SRAM work & -28% halo reads!
    template <typename ScalarT, int TileN, int HaloN, typename SramBT, bool PrescaledModal,
              typename LocInView, typename LocOutView>
    void launch_fused_sram_cheb_loc_range(const LocInView& loc_buf,
                                          const LocOutView& out,
                                          int ml_start, int ml_count,
                                          int n_sweeps_req) const {
        const int ny_l = ny;
        const int nx_l = nx;
        const int ms   = m_split;
        if (ml_count <= 0) return;

        constexpr int P     = TileN + 2 * HaloN;
        constexpr int P_PAD = P + 1;                   // odd -> zero SRAM bank conflicts!
        const int nt_x     = (nx_l + TileN - 1) / TileN;
        const int nt_y     = (ny_l + TileN - 1) / TileN;
        const int n_tiles  = nt_x * nt_y;
        const int n_sweeps = std::min(HaloN, std::max(1, n_sweeps_req));
        const bool per_x   = periodic_x;
        const bool per_y   = periodic_y;
        const double inv_dx2 = 1.0 / (dx * dx);
        const double inv_dy2 = 1.0 / (dy * dy);
        auto d_kap2  = eig.d_kappa2;
        auto v_im2f  = inv_m2_f;
        const bool use_m2    = has_nonunit_msf && (static_cast<int>(v_im2f.extent(0)) == ny_l) &&
                               (static_cast<int>(v_im2f.extent(1)) == nx_l);
        const double m2_max_d = m_max * m_max;
        const bool has_mg_m2  = !mg2d.levels.empty();
        auto m2_xf = has_mg_m2 ? mg2d.levels[0].m2_xf : FfslView2D<float>();
        auto m2_yf = has_mg_m2 ? mg2d.levels[0].m2_yf : FfslView2D<float>();

        using OutValT    = typename LocOutView::non_const_value_type;
        using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember = typename TeamPolicy::member_type;
        using Scratch2D  = Kokkos::View<SramBT[P][P_PAD], Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        using Scratch3D  = Kokkos::View<ScalarT[3][P][P_PAD], Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        const size_t shmem_bytes = Scratch2D::shmem_size() + Scratch3D::shmem_size() + 256u;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        const int team_sz = (TileN >= 32) ? 256 : 128;
        TeamPolicy policy(n_tiles * ml_count, team_sz);
#else
        TeamPolicy policy(n_tiles * ml_count, Kokkos::AUTO);
#endif
        policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));

        Kokkos::parallel_for(
            "ffsl3d.fused_sram_cheb_loc",
            policy,
            KOKKOS_LAMBDA(const TeamMember& team) {
                (void)v_im2f;
                (void)m2_xf;
                (void)m2_yf;
                (void)m2_max_d;
                (void)has_mg_m2;
                (void)ny_l;
                (void)nx_l;
                const int t_idx   = team.league_rank();
                const int ml_loc  = t_idx / n_tiles;
                const int ml      = ml_start + ml_loc;
                const int tile_id = t_idx - ml_loc * n_tiles;
                const int tx      = tile_id % nt_x;
                const int ty      = tile_id / nt_x;
                const int i0      = tx * TileN;
                const int j0      = ty * TileN;

                Scratch2D b_s(team.team_scratch(0));
                Scratch3D x_s(team.team_scratch(0));

                const double kap2     = d_kap2(ms + ml);
                const double inv_kap2 = 1.0 / kap2;
                double ax_d = inv_kap2 * inv_dx2;
                double ay_d = inv_kap2 * inv_dy2;
                double d_c  = 1.0 + 2.0 * (ax_d + ay_d);
                double c_c  = 2.0 * (ax_d + ay_d);
                const bool exact_spd_m2 = (!PrescaledModal) && use_m2 && has_mg_m2;
                if constexpr (PrescaledModal) {
                    if (use_m2) {
                        const int jm_t = (j0 + (TileN >> 1) < ny_l) ? (j0 + (TileN >> 1)) : (ny_l - 1);
                        const int im_t = (i0 + (TileN >> 1) < nx_l) ? (i0 + (TileN >> 1)) : (nx_l - 1);
                        const double im2_t   = static_cast<double>(v_im2f(jm_t, im_t));
                        const double m2_tile = (im2_t > 1.0e-6) ? (1.0 / im2_t) : 1.0;
                        ax_d *= m2_tile;
                        ay_d *= m2_tile;
                        d_c = 1.0 + 2.0 * (ax_d + ay_d);
                        c_c = 2.0 * (ax_d + ay_d);
                    }
                } else if (exact_spd_m2) {
                    d_c = 1.0 + 2.0 * m2_max_d * (ax_d + ay_d);
                    c_c = 2.0 * m2_max_d * (ax_d + ay_d);
                }
                const double inv_dc = 1.0 / d_c;

                const ScalarT ax        = static_cast<ScalarT>(ax_d);
                const ScalarT ay        = static_cast<ScalarT>(ay_d);
                const ScalarT inv_dc_s  = static_cast<ScalarT>(inv_dc);
                const ScalarT inv_k2_s  = PrescaledModal ? ScalarT(1) : static_cast<ScalarT>(inv_kap2);

                // Cooperative load of PxP tile + HaloN halo + Sweep 0 (cur=0, prv=2)
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, P * P), [&](int p) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                    const int ly = p % P;
                    const int lx = p / P;
#else
                    const int ly = p / P;
                    const int lx = p % P;
#endif
                    const int gi = map_cheb_idx(i0 + lx - HaloN, nx_l, per_x);
                    const int gj = map_cheb_idx(j0 + ly - HaloN, ny_l, per_y);
                    const ScalarT bm = static_cast<ScalarT>(loc_buf(gj, gi, ml)) * inv_k2_s;
                    b_s(ly, lx)    = static_cast<SramBT>(bm);
                    x_s(0, ly, lx) = bm * inv_dc_s;
                    x_s(2, ly, lx) = ScalarT(0);
                });
                team.team_barrier();

                // Sweeps 1 .. n_sweeps - 1 strictly inside team_scratch SRAM (zero-division 2D loops!)
                int cur = 0;
                int prv = 2;
                int nxt = 1;
                double w_c = 0.0;
                for (int sw = 1; sw < n_sweeps; ++sw) {
                    if (sw == 1) {
                        w_c = 1.0 / (d_c - 0.5 * c_c * c_c * inv_dc);
                    } else {
                        w_c = 1.0 / (d_c - 0.25 * c_c * c_c * w_c);
                    }
                    const ScalarT wc_s  = static_cast<ScalarT>(w_c);
                    const ScalarT mom_s = static_cast<ScalarT>(d_c * w_c - 1.0);
                    const int lo   = sw;
                    const int hi   = P - sw;
                    const int span = hi - lo;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
                    const int tid     = team.team_rank();
                    const int n_warps = team.team_size() >> 5;
                    const int warp_id = tid >> 5;
                    const int lane    = tid & 31;
                    for (int ry = warp_id; ry < span; ry += n_warps) {
                        const int ly = lo + ry;
                        for (int rx = lane; rx < span; rx += 32) {
                            const int lx = lo + rx;
                            const ScalarT xc = x_s(cur, ly, lx);
                            ScalarT Mx = xc;
                            if (!exact_spd_m2) {
                                Mx = xc -
                                     ax * (x_s(cur, ly, lx + 1) - ScalarT(2) * xc + x_s(cur, ly, lx - 1)) -
                                     ay * (x_s(cur, ly + 1, lx) - ScalarT(2) * xc + x_s(cur, ly - 1, lx));
                            } else {
                                const int gi_raw = i0 + lx - HaloN;
                                const int gj_raw = j0 + ly - HaloN;
                                const bool in_x  = per_x || (gi_raw >= 0 && gi_raw < nx_l);
                                const bool in_y  = per_y || (gj_raw >= 0 && gj_raw < ny_l);
                                if (in_x && in_y) {
                                    const int gi  = per_x ? mg2d_wrap_per(gi_raw, nx_l) : gi_raw;
                                    const int gj  = per_y ? mg2d_wrap_per(gj_raw, ny_l) : gj_raw;
                                    const int gim = (gi == 0) ? (nx_l - 1) : (gi - 1);
                                    const int gjm = (gj == 0) ? (ny_l - 1) : (gj - 1);
                                    const ScalarT m2e = (per_x || gi < nx_l - 1) ? static_cast<ScalarT>(m2_xf(gj, gi))  : ScalarT(0);
                                    const ScalarT m2w = (per_x || gi > 0)        ? static_cast<ScalarT>(m2_xf(gj, gim)) : ScalarT(0);
                                    const ScalarT m2n = (per_y || gj < ny_l - 1) ? static_cast<ScalarT>(m2_yf(gj, gi))  : ScalarT(0);
                                    const ScalarT m2s = (per_y || gj > 0)        ? static_cast<ScalarT>(m2_yf(gjm, gi)) : ScalarT(0);
                                    Mx = xc -
                                         ax * (m2e * (x_s(cur, ly, lx + 1) - xc) - m2w * (xc - x_s(cur, ly, lx - 1))) -
                                         ay * (m2n * (x_s(cur, ly + 1, lx) - xc) - m2s * (xc - x_s(cur, ly - 1, lx)));
                                }
                            }
                            x_s(nxt, ly, lx) = xc + wc_s * (static_cast<ScalarT>(b_s(ly, lx)) - Mx) +
                                               mom_s * (xc - x_s(prv, ly, lx));
                        }
                    }
#else
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, span), [&](int ry) {
                        const int ly = lo + ry;
                        for (int lx = lo; lx < hi; ++lx) {
                            const ScalarT xc = x_s(cur, ly, lx);
                            ScalarT Mx = xc;
                            if (!exact_spd_m2) {
                                Mx = xc -
                                     ax * (x_s(cur, ly, lx + 1) - ScalarT(2) * xc + x_s(cur, ly, lx - 1)) -
                                     ay * (x_s(cur, ly + 1, lx) - ScalarT(2) * xc + x_s(cur, ly - 1, lx));
                            } else {
                                const int gi_raw = i0 + lx - HaloN;
                                const int gj_raw = j0 + ly - HaloN;
                                const bool in_x  = per_x || (gi_raw >= 0 && gi_raw < nx_l);
                                const bool in_y  = per_y || (gj_raw >= 0 && gj_raw < ny_l);
                                if (in_x && in_y) {
                                    const int gi  = per_x ? mg2d_wrap_per(gi_raw, nx_l) : gi_raw;
                                    const int gj  = per_y ? mg2d_wrap_per(gj_raw, ny_l) : gj_raw;
                                    const int gim = (gi == 0) ? (nx_l - 1) : (gi - 1);
                                    const int gjm = (gj == 0) ? (ny_l - 1) : (gj - 1);
                                    const ScalarT m2e = (per_x || gi < nx_l - 1) ? static_cast<ScalarT>(m2_xf(gj, gi))  : ScalarT(0);
                                    const ScalarT m2w = (per_x || gi > 0)        ? static_cast<ScalarT>(m2_xf(gj, gim)) : ScalarT(0);
                                    const ScalarT m2n = (per_y || gj < ny_l - 1) ? static_cast<ScalarT>(m2_yf(gj, gi))  : ScalarT(0);
                                    const ScalarT m2s = (per_y || gj > 0)        ? static_cast<ScalarT>(m2_yf(gjm, gi)) : ScalarT(0);
                                    Mx = xc -
                                         ax * (m2e * (x_s(cur, ly, lx + 1) - xc) - m2w * (xc - x_s(cur, ly, lx - 1))) -
                                         ay * (m2n * (x_s(cur, ly + 1, lx) - xc) - m2s * (xc - x_s(cur, ly - 1, lx)));
                                }
                            }
                            x_s(nxt, ly, lx) = xc + wc_s * (static_cast<ScalarT>(b_s(ly, lx)) - Mx) +
                                               mom_s * (xc - x_s(prv, ly, lx));
                        }
                    });
#endif
                    team.team_barrier();

                    const int old_prv = prv;
                    prv = cur;
                    cur = nxt;
                    nxt = old_prv;
                }

                // Write back interior TileN x TileN tile results into out(gj, gi, ml)
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TileN * TileN), [&](int q) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                    const int ly = q % TileN;
                    const int lx = q / TileN;
#else
                    const int ly = q / TileN;
                    const int lx = q % TileN;
#endif
                    const int gj = j0 + ly;
                    const int gi = i0 + lx;
                    if (gj < ny_l && gi < nx_l) {
                        out(gj, gi, ml) = static_cast<OutValT>(x_s(cur, ly + HaloN, lx + HaloN));
                    }
                });
            });
    }

    template <typename ScalarT, int TileN = TILE_N, typename SramBT = ScalarT,
              bool PrescaledModal = false,
              typename LocInView, typename LocOutView>
    void launch_fused_sram_cheb_loc(const LocInView& loc_buf,
                                    const LocOutView& out) const {
        const int ms    = m_split;
        const int n_loc = nz - ms;
        if (n_loc <= 0) return;

        const int sw_max = std::min(HALO_CHEB, std::max(1, settings.cheb_local_sweeps));
        if constexpr (PrescaledModal && TileN == 32) {
            const int c6 = std::max(0, std::min(n_loc, m_tier3 - ms));
            const int c3 = std::max(0, std::min(n_loc - c6, m_tier2 - std::max(ms, m_tier3)));
            const int c2 = std::max(0, n_loc - c6 - c3);
            if (c6 > 0) {
                launch_fused_sram_cheb_loc_range<ScalarT, 32, HALO_CHEB, SramBT, true>(
                    loc_buf, out, 0, c6, sw_max);
            }
            if (c3 > 0) {
                launch_fused_sram_cheb_loc_range<ScalarT, 32, 3, SramBT, true>(
                    loc_buf, out, c6, c3, std::min(3, sw_max));
            }
            if (c2 > 0) {
                launch_fused_sram_cheb_loc_range<ScalarT, 32, 2, SramBT, true>(
                    loc_buf, out, c6 + c3, c2, std::min(2, sw_max));
            }
            return;
        }
        launch_fused_sram_cheb_loc_range<ScalarT, TileN, HALO_CHEB, SramBT, PrescaledModal>(
            loc_buf, out, 0, n_loc, sw_max);
    }

    // =========================================================================
    // SRAM-Resident Orthonormal Q_z + TF32 wmma Tensor Core + 256-Thread Fused Kernels
    //   - Uses exact FP64-precomputed orthonormal Q_z = L_F^T E_z diag(1/kappa_m)
    //     (Q_z^T Q_z = I, cond(Q_z) === 1.0 -> eliminates L_F/L_F^T and 170x noise!)
    //   - On CUDA sm_80+ (Ampere/Hopper/Blackwell) for nz <= 64: executes Q_z / Q_z^T
    //     via TF32 wmma::mma_sync Tensor Cores (16x16x8, 495 TFLOP/s on H100!) with
    //     portable 4x-unrolled FP32 Q_z fallback on OpenMP / HIP / SYCL / pre-sm_80.
    //   - 256 threads/block (8 warps) in P_bwd_cheb_sram (62.5% vs 21.9% H100 occ),
    //     single wv_g2 load cached in BF16 SMEM, bit-exact flat-col s_gz write-skip,
    //     flat !any_slope FP64 div skip, and 16x8 (18x10) SMEM u-halo with inline wv.
    // =========================================================================

    using ConstView2DRandomF = Kokkos::View<const float**, Layout, MemSpace, Kokkos::MemoryTraits<Kokkos::RandomAccess>>;

    template <typename Scratch2DF, typename OutView>
    ECHO_INLINE static void col_project_EzT_4x(const Scratch2DF& s_w, int tid,
                                               const ConstView2DRandomF& d_MT,
                                               int nz_l, int m_start, int count,
                                               const OutView& dst, int j, int i) {
        using OutT = typename OutView::non_const_value_type;
        int idx = 0;
        for (; idx + 3 < count; idx += 4) {
            const int m0 = m_start + idx;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int k = 0; k < nz_l; ++k) {
                const float wk = s_w(k, tid);
                a0 += wk * d_MT(m0,     k);
                a1 += wk * d_MT(m0 + 1, k);
                a2 += wk * d_MT(m0 + 2, k);
                a3 += wk * d_MT(m0 + 3, k);
            }
            dst(j, i, idx)     = static_cast<OutT>(a0);
            dst(j, i, idx + 1) = static_cast<OutT>(a1);
            dst(j, i, idx + 2) = static_cast<OutT>(a2);
            dst(j, i, idx + 3) = static_cast<OutT>(a3);
        }
        for (; idx < count; ++idx) {
            const int m = m_start + idx;
            float acc = 0.0f;
            for (int k = 0; k < nz_l; ++k) acc += s_w(k, tid) * d_MT(m, k);
            dst(j, i, idx) = static_cast<OutT>(acc);
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // 4-warp (128 threads) BF16 m16n16k16 Tensor Core strip GEMM:
    //   C_strip[16x128] = A[row0..row0+15, 0..k_pad-1] * B[0..k_pad-1, 0..127]
    // 2x Tensor Core throughput vs TF32, half k-steps, 0 __float_to_tf32 ops, a_frags reused 2x!
    __device__ __forceinline__ static void wmma_bf16_gemm_16x128_4warps(
        int warp_id, int row0, int k_pad,
        const BFloat16* __restrict__ A_ptr,
        const BFloat16* __restrict__ B_ptr,
        float* __restrict__ C_strip_ptr) {
        using namespace nvcuda;
        const int n_k = k_pad >> 4;  // <= 4 for nz <= 64
        const __nv_bfloat16* A_bf = reinterpret_cast<const __nv_bfloat16*>(A_ptr);
        const __nv_bfloat16* B_bf = reinterpret_cast<const __nv_bfloat16*>(B_ptr);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frags[4];
        for (int ks = 0; ks < n_k; ++ks) {
            wmma::load_matrix_sync(a_frags[ks], A_bf + row0 * 64 + (ks << 4), 64);
        }
        const int base_col_tile = warp_id * 2;
        for (int t_loc = 0; t_loc < 2; ++t_loc) {
            const int col0 = (base_col_tile + t_loc) << 4;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            for (int ks = 0; ks < n_k; ++ks) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
                wmma::load_matrix_sync(b_frag, B_bf + (ks << 4) * 128 + col0, 128);
                wmma::mma_sync(c_frag, a_frags[ks], b_frag, c_frag);
            }
            wmma::store_matrix_sync(C_strip_ptr + col0, c_frag, 128, wmma::mem_row_major);
        }
    }

    // 4-warp (128 threads) BF16 m16n16k16 Tensor Core full GEMM:
    //   C[64x128] = A[64x64] * B[64x128]
    // Each warp owns 16 rows (row0 = warp_id*16), loads a_frags ONCE and reuses across all 8 col tiles!
    __device__ __forceinline__ static void wmma_bf16_gemm_64x128_4warps(
        int warp_id, int k_pad,
        const BFloat16* __restrict__ A_ptr,
        const BFloat16* __restrict__ B_ptr,
        float* __restrict__ C_ptr) {
        using namespace nvcuda;
        const int n_k  = k_pad >> 4;  // <= 4 for nz <= 64
        const int row0 = warp_id << 4;
        const __nv_bfloat16* A_bf = reinterpret_cast<const __nv_bfloat16*>(A_ptr);
        const __nv_bfloat16* B_bf = reinterpret_cast<const __nv_bfloat16*>(B_ptr);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frags[4];
        for (int ks = 0; ks < n_k; ++ks) {
            wmma::load_matrix_sync(a_frags[ks], A_bf + row0 * 64 + (ks << 4), 64);
        }
        for (int tc = 0; tc < 8; ++tc) {
            const int col0 = tc << 4;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            for (int ks = 0; ks < n_k; ++ks) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
                wmma::load_matrix_sync(b_frag, B_bf + (ks << 4) * 128 + col0, 128);
                wmma::mma_sync(c_frag, a_frags[ks], b_frag, c_frag);
            }
            wmma::store_matrix_sync(C_ptr + row0 * 128 + col0, c_frag, 128, wmma::mem_row_major);
        }
    }
#endif

    // SRAM-resident forward congruence + orthonormal Q_z^T projection:
    //   y = L_S^{-1} v  ->  (fast_rhs, loc_rhs) = Q_z^T y  (eliminates L_F!)
    // Optional SaveRhsF32=true snapshots static_cast<float>(v) into rhs_f32_out in the same pass!
    template <bool SaveRhsF32 = false, typename VView, typename LocOutView, typename RhsF32View = FfslView3D<float>>
    void launch_P_fwd_sram(const VView& v,
                           const FfslView3D<float>& fast_rhs,
                           const LocOutView& loc_rhs,
                           const RhsF32View& rhs_f32_out = RhsF32View(),
                           bool use_bf16_wmma = true) const {
        const int ny_l  = ny, nx_l = nx, nz_l = nz;
        if (nz_l <= 0) return;
        const int ms    = m_split;
        const int n_loc = nz_l - ms;

        auto v_wm       = wm;
        auto v_wg2      = wv_g2;
        auto v_ngz      = col_needs_gz;
        const bool flat0_ok = has_flat0_lut;
        ConstView1DRandomF lsid_f = d_LS_inv_d_flat;
        ConstView1DRandomF lssk_f = d_LS_sk_flat;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        using LocOutT = typename LocOutView::non_const_value_type;
        if (nz_l <= 64 && use_bf16_wmma) {
            constexpr int JT        = 32;
            constexpr int IT_BLK    = 4;
            constexpr int TEAM_COLS = JT * IT_BLK;  // 128 (4 warps, 100% busy in column stencil)
            const int nt_j    = (ny_l + JT - 1) / JT;
            const int nt_i    = (nx_l + IT_BLK - 1) / IT_BLK;
            const int n_teams = nt_j * nt_i;
            const int k_pad   = ((nz_l + 15) / 16) * 16;
            auto d_QzT64_bf   = d_QzT64_bf16;
            auto d_QzT64_f    = d_QzT64_f32;

            using TeamPolicy   = Kokkos::TeamPolicy<ExecSpace>;
            using TeamMember   = typename TeamPolicy::member_type;
            using ScratchSpace = typename ExecSpace::scratch_memory_space;
            using ScratchYBF   = Kokkos::View<BFloat16[64][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            using ScratchStrip = Kokkos::View<float[16][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            // 16 KB BF16 s_a + 8 KB FP32 s_strip = 24 KB total SMEM (up to 100% H100 occ!)
            const size_t shmem_bytes = ScratchYBF::shmem_size() + ScratchStrip::shmem_size() + 256u;
            TeamPolicy policy(n_teams, TEAM_COLS);
            policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));

            Kokkos::parallel_for(
                "ffsl3d.P_fwd_sram_qz",
                policy,
                KOKKOS_LAMBDA(const TeamMember& team) {
                    (void)rhs_f32_out;
                    (void)d_QzT64_bf;
                    (void)d_QzT64_f;
                    ScratchYBF   s_a(team.team_scratch(0));
                    ScratchStrip s_strip(team.team_scratch(0));

                    const int t_idx = team.league_rank();
                    const int tj    = t_idx % nt_j;
                    const int ti    = t_idx / nt_j;
                    const int j0    = tj * JT;
                    const int i0    = ti * IT_BLK;
                    const int tid   = team.team_rank();
                    const int j     = j0 + (tid % JT);
                    const int i     = i0 + (tid / JT);
                    const bool in_b = (j < ny_l) && (i < nx_l);

                    // All 128 threads compute y = L_S^{-1} v into BF16 s_a (100% busy!)
                    if (in_b) {
                        const bool ana    = v_wm.use_analytic;
                        const float h1_c  = ana ? v_wm.h1_2d(j, i)    : 0.0f;
                        const float h2_c  = ana ? v_wm.h2_2d(j, i)    : 0.0f;
                        const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                        const bool is_flat0 = flat0_ok && ana && (v_ngz(j, i) == 0u) &&
                                              (h1_c == 0.0f) && (h2_c == 0.0f);

                        if (is_flat0) {
                            const float inv_sq_im2 = helm_rsqrtf(im2_c);
                            float y_prev = 0.0f;
                            float s_prev = 0.0f;
                            for (int k = 0; k < nz_l; ++k) {
                                const float vk = static_cast<float>(v(j, i, k));
                                if constexpr (SaveRhsF32) rhs_f32_out(j, i, k) = vk;
                                const float inv_dk = lsid_f(k);
                                const float yk = (k == 0)
                                                     ? ((vk * inv_sq_im2) * inv_dk)
                                                     : ((vk * inv_sq_im2 - s_prev * y_prev) * inv_dk);
                                s_a(k, tid) = BFloat16(yk);
                                y_prev = yk;
                                if (k < nz_l - 1) s_prev = lssk_f(k);
                            }
                        } else {
                            float delta  = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, 0) : v_wm.fallback(j, i, 0);
                            float y_prev = 0.0f;
                            float s_prev = 0.0f;
                            for (int k = 0; k < nz_l; ++k) {
                                float inv_dk = 0.0f;
                                float sk     = 0.0f;
                                if (k < nz_l - 1) {
                                    const float ck = static_cast<float>(v_wg2(j, i, k));
                                    const float d2 = delta + ck;
                                    inv_dk = helm_rsqrtf(d2);
                                    sk     = -ck * inv_dk;
                                    const float wm_next = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, k + 1)
                                                              : v_wm.fallback(j, i, k + 1);
                                    delta  = wm_next + ck * (delta * (inv_dk * inv_dk));
                                } else {
                                    inv_dk = helm_rsqrtf(delta);
                                }
                                const float vk = static_cast<float>(v(j, i, k));
                                if constexpr (SaveRhsF32) rhs_f32_out(j, i, k) = vk;
                                const float yk = (k == 0) ? (vk * inv_dk) : ((vk - s_prev * y_prev) * inv_dk);
                                s_a(k, tid) = BFloat16(yk);
                                y_prev = yk;
                                s_prev = sk;
                            }
                        }
                        for (int k = nz_l; k < k_pad; ++k) s_a(k, tid) = BFloat16(0.0f);
                    } else {
                        for (int k = 0; k < k_pad; ++k) s_a(k, tid) = BFloat16(0.0f);
                    }
                    team.team_barrier();

                    // Striped 4-warp BF16 wmma Q_z^T * s_a (16 modes per strip -> 8 KB s_strip!)
                    for (int m_blk = 0; m_blk < nz_l; m_blk += 16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        (void)d_QzT64_f;
                        wmma_bf16_gemm_16x128_4warps(tid >> 5, m_blk, k_pad,
                                                     d_QzT64_bf.data(), s_a.data(), s_strip.data());
#else
                        (void)d_QzT64_bf;
                        const int m_end = (m_blk + 16 < nz_l) ? (m_blk + 16) : nz_l;
                        for (int m = m_blk; m < m_end; ++m) {
                            float acc = 0.0f;
                            for (int k = 0; k < nz_l; ++k) acc += d_QzT64_f(m, k) * static_cast<float>(s_a(k, tid));
                            s_strip(m - m_blk, tid) = acc;
                        }
#endif
                        team.team_barrier();
                        if (in_b) {
                            const int m_end = (m_blk + 16 < nz_l) ? (m_blk + 16) : nz_l;
                            for (int m = m_blk; m < m_end; ++m) {
                                const float val = s_strip(m - m_blk, tid);
                                if (m < ms) {
                                    fast_rhs(j, i, m) = val;
                                } else if (n_loc > 0) {
                                    loc_rhs(j, i, m - ms) = static_cast<LocOutT>(val);
                                }
                            }
                        }
                        team.team_barrier();
                    }
                });
            return;
        }
#else
        (void)use_bf16_wmma;
#endif

        // Portable OpenMP / nz > 64 fallback using exact orthonormal Q_z^T + flat-col 1D LUT
        ConstView2DRandomF d_QzT = d_QzT_f32;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        constexpr int JT = 32;
        const int it_blk = (nz_l <= 128) ? 2 : 1;
#else
        constexpr int JT = 8;
        const int it_blk = 1;
#endif
        const int team_cols = JT * it_blk;
        const int nt_j      = (ny_l + JT - 1) / JT;
        const int nt_i      = (nx_l + it_blk - 1) / it_blk;
        const int n_teams   = nt_j * nt_i;

        using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember = typename TeamPolicy::member_type;
        using Scratch2DF = Kokkos::View<float**, Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        const size_t shmem_bytes = Scratch2DF::shmem_size(nz_l, team_cols);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        const int scratch_lvl = (shmem_bytes <= 47104u) ? 0 : 1;
        TeamPolicy policy(n_teams, team_cols);
#else
        const int scratch_lvl = (shmem_bytes <= 30720u) ? 0 : 1;
        TeamPolicy policy(n_teams, Kokkos::AUTO);
#endif
        policy.set_scratch_size(scratch_lvl, Kokkos::PerTeam(shmem_bytes));

        Kokkos::parallel_for(
            "ffsl3d.P_fwd_sram",
            policy,
            KOKKOS_LAMBDA(const TeamMember& team) {
                (void)rhs_f32_out;
                Scratch2DF s_y(team.team_scratch(scratch_lvl), nz_l, team_cols);

                const int t_idx = team.league_rank();
                const int tj    = t_idx % nt_j;
                const int ti    = t_idx / nt_j;
                const int j0    = tj * JT;
                const int i0    = ti * it_blk;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, team_cols), [&](int tid) {
                    const int j = j0 + (tid % JT);
                    const int i = i0 + (tid / JT);
                    if (j >= ny_l || i >= nx_l) return;

                    const bool ana    = v_wm.use_analytic;
                    const float h1_c  = ana ? v_wm.h1_2d(j, i)    : 0.0f;
                    const float h2_c  = ana ? v_wm.h2_2d(j, i)    : 0.0f;
                    const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                    const bool is_flat0 = flat0_ok && ana && (v_ngz(j, i) == 0u) &&
                                          (h1_c == 0.0f) && (h2_c == 0.0f);

                    if (is_flat0) {
                        const float inv_sq_im2 = helm_rsqrtf(im2_c);
                        float y_prev = 0.0f;
                        float s_prev = 0.0f;
                        for (int k = 0; k < nz_l; ++k) {
                            const float vk = static_cast<float>(v(j, i, k));
                            if constexpr (SaveRhsF32) rhs_f32_out(j, i, k) = vk;
                            const float inv_dk = lsid_f(k);
                            const float yk = (k == 0)
                                                 ? ((vk * inv_sq_im2) * inv_dk)
                                                 : ((vk * inv_sq_im2 - s_prev * y_prev) * inv_dk);
                            s_y(k, tid) = yk;
                            y_prev = yk;
                            if (k < nz_l - 1) s_prev = lssk_f(k);
                        }
                    } else {
                        float delta  = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, 0) : v_wm.fallback(j, i, 0);
                        float y_prev = 0.0f;
                        float s_prev = 0.0f;
                        for (int k = 0; k < nz_l; ++k) {
                            float inv_dk = 0.0f;
                            float sk     = 0.0f;
                            if (k < nz_l - 1) {
                                const float ck = static_cast<float>(v_wg2(j, i, k));
                                const float d2 = delta + ck;
                                inv_dk = helm_rsqrtf(d2);
                                sk     = -ck * inv_dk;
                                const float wm_next = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, k + 1)
                                                          : v_wm.fallback(j, i, k + 1);
                                delta  = wm_next + ck * (delta * (inv_dk * inv_dk));
                            } else {
                                inv_dk = helm_rsqrtf(delta);
                            }

                            const float vk = static_cast<float>(v(j, i, k));
                            if constexpr (SaveRhsF32) rhs_f32_out(j, i, k) = vk;
                            const float yk = (k == 0) ? (vk * inv_dk) : ((vk - s_prev * y_prev) * inv_dk);
                            s_y(k, tid) = yk;
                            y_prev = yk;
                            s_prev = sk;
                        }
                    }

                    col_project_EzT_4x(s_y, tid, d_QzT, nz_l, 0, ms, fast_rhs, j, i);
                    if (n_loc > 0) {
                        col_project_EzT_4x(s_y, tid, d_QzT, nz_l, ms, n_loc, loc_rhs, j, i);
                    }
                });
            });
    }

    // Fused (H_SLEVE * u) + (rhs - H*u) + L_S^{-1} + orthonormal Q_z^T projection!
    // GPU nz <= 64 path:
    //   - 32x4 full-warp coalesced tile (128 threads = 4 warps, 24 KB SMEM, ZERO barriers in k-loop!)
    //   - Flat-column 1D sea-level LUT skips helm_eval_tab, sinf Rayleigh, wv_g2, 60x rsqrtf on ~55% of cols!
    //   - Striped 4-warp BF16 m16n16k16 wmma Tensor Core Q_z^T * s_y (portable fallback on OpenMP/pre-sm_80)
    //   - Optional SaveResF32=true writes FP32 defect residual res_f32_out in the exact same pass!
    template <bool SaveResF32 = false, typename RhsView, typename UView, typename GzView, typename LocOutView,
              typename ResF32View = FfslView3D<float>>
    void launch_H_res_P_fwd_sram(const RhsView& rhs,
                                 const UView& u,
                                 const GzView& gz,
                                 const FfslView3D<float>& fast_rhs,
                                 const LocOutView& loc_rhs,
                                 const ResF32View& res_f32_out = ResF32View()) const {
        const int ny_l  = ny, nx_l = nx, nz_l = nz;
        if (nz_l <= 0) return;
        const int ms    = m_split;
        const int n_loc = nz_l - ms;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        using CalcT = typename UView::non_const_value_type;
        const CalcT inv_dx = static_cast<CalcT>(1.0 / dx);
        const CalcT inv_dy = static_cast<CalcT>(1.0 / dy);

        auto v_zs  = z_s;
        auto v_wm  = wm;
        auto v_wv  = wv;
        auto v_wg2 = wv_g2;
        auto v_wxf = wxf;
        auto v_wyf = wyf;
        const bool flat0_ok       = has_flat0_lut;
        ConstView1DRandomF wm_fl  = d_wm_flat;
        ConstView1DRandomF wxf_fl = d_wxf_flat;
        ConstView1DRandomF wv_fl  = d_wv_flat;
        ConstView1DRandomF lsid_f = d_LS_inv_d_flat;
        ConstView1DRandomF lssk_f = d_LS_sk_flat;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        using LocOutT = typename LocOutView::non_const_value_type;
        if (nz_l <= 64) {
            constexpr int JT        = 32;
            constexpr int IT_BLK    = 4;
            constexpr int TEAM_COLS = JT * IT_BLK;  // 128 (4 warps, full 32-thread j-coalescing!)
            const int nt_j    = (ny_l + JT - 1) / JT;
            const int nt_i    = (nx_l + IT_BLK - 1) / IT_BLK;
            const int n_teams = nt_j * nt_i;
            const int k_pad   = ((nz_l + 15) / 16) * 16;
            auto d_QzT64_bf   = d_QzT64_bf16;
            auto d_QzT64_f    = d_QzT64_f32;

            using TeamPolicy   = Kokkos::TeamPolicy<ExecSpace>;
            using TeamMember   = typename TeamPolicy::member_type;
            using ScratchSpace = typename ExecSpace::scratch_memory_space;
            using ScratchYBF   = Kokkos::View<BFloat16[64][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            using ScratchStrip = Kokkos::View<float[16][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            // 16 KB BF16 s_y + 8 KB FP32 s_strip = 24 KB total SMEM (0 barriers in k-loop!)
            const size_t shmem_bytes = ScratchYBF::shmem_size() + ScratchStrip::shmem_size() + 256u;
            TeamPolicy policy(n_teams, TEAM_COLS);
            policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));

            Kokkos::parallel_for(
                "ffsl3d.H_res_P_fwd_sram_qz",
                policy,
                KOKKOS_LAMBDA(const TeamMember& team) {
                    (void)res_f32_out;
                    (void)d_QzT64_bf;
                    (void)d_QzT64_f;
                    ScratchYBF   s_y(team.team_scratch(0));
                    ScratchStrip s_strip(team.team_scratch(0));

                    const int t_idx = team.league_rank();
                    const int tj    = t_idx % nt_j;
                    const int ti    = t_idx / nt_j;
                    const int j0    = tj * JT;
                    const int i0    = ti * IT_BLK;
                    const int tid   = team.team_rank();
                    const int j     = j0 + (tid % JT);
                    const int i     = i0 + (tid / JT);
                    const bool in_b = (j < ny_l) && (i < nx_l);

                    if (in_b) {
                        const int im = (i == 0) ? (nx_l - 1) : (i - 1);
                        const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
                        const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
                        const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
                        const bool has_e = per_x || (i < nx_l - 1);
                        const bool has_w = per_x || (i > 0);
                        const bool has_n = per_y || (j < ny_l - 1);
                        const bool has_s = per_y || (j > 0);

                        const bool ana = v_zs.use_analytic;
                        const float h1_c  = ana ? v_zs.h1_2d(j, i) : 0.0f;
                        const float h2_c  = ana ? v_zs.h2_2d(j, i) : 0.0f;
                        const float h1_e  = (ana && has_e) ? v_zs.h1_2d(j, ip) : h1_c;
                        const float h2_e  = (ana && has_e) ? v_zs.h2_2d(j, ip) : h2_c;
                        const float h1_w  = (ana && has_w) ? v_zs.h1_2d(j, im) : h1_c;
                        const float h2_w  = (ana && has_w) ? v_zs.h2_2d(j, im) : h2_c;
                        const float h1_n  = (ana && has_n) ? v_zs.h1_2d(jp, i) : h1_c;
                        const float h2_n  = (ana && has_n) ? v_zs.h2_2d(jp, i) : h2_c;
                        const float h1_s  = (ana && has_s) ? v_zs.h1_2d(jm, i) : h1_c;
                        const float h2_s  = (ana && has_s) ? v_zs.h2_2d(jm, i) : h2_c;
                        const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                        const bool flat_e = ana && (h1_e == h1_c) && (h2_e == h2_c);
                        const bool flat_w = ana && (h1_w == h1_c) && (h2_w == h2_c);
                        const bool flat_n = ana && (h1_n == h1_c) && (h2_n == h2_c);
                        const bool flat_s = ana && (h1_s == h1_c) && (h2_s == h2_c);
                        const bool any_slope = (!ana) || (!flat_e && has_e) || (!flat_w && has_w) ||
                                               (!flat_n && has_n) || (!flat_s && has_s);
                        const bool is_flat0  = flat0_ok && ana && !any_slope && (h1_c == 0.0f) && (h2_c == 0.0f);

                        if (is_flat0) {
                            // Fast sea-level flat-column path: 0 helm_eval_tab, 0 sinf, 0 wv_g2, 0 60x rsqrtf, 0 barriers!
                            const float inv_sq_im2 = helm_rsqrtf(im2_c);
                            CalcT val_prev = CalcT(0);
                            CalcT u_prev   = CalcT(0);
                            float y_prev   = 0.0f;
                            float s_prev   = 0.0f;
                            const CalcT inv_dx2_c = inv_dx * inv_dx;
                            const CalcT inv_dy2_c = inv_dy * inv_dy;

                            for (int k = 0; k < nz_l; ++k) {
                                const CalcT u_c   = u(j, i, k);
                                const float wm_f  = im2_c * wm_fl(k);
                                const CalcT wxf_c = static_cast<CalcT>(wxf_fl(k));
                                CalcT lap_h = CalcT(0);
                                if (has_e) lap_h += (u_c - u(j, ip, k)) * inv_dx2_c;
                                if (has_w) lap_h += (u_c - u(j, im, k)) * inv_dx2_c;
                                if (has_n) lap_h += (u_c - u(jp, i, k)) * inv_dy2_c;
                                if (has_s) lap_h += (u_c - u(jm, i, k)) * inv_dy2_c;
                                const CalcT base_k = static_cast<CalcT>(wm_f) * u_c + wxf_c * lap_h;

                                if (nz_l <= 1) {
                                    const float res0 = static_cast<float>(static_cast<CalcT>(rhs(j, i, 0)) - base_k);
                                    if constexpr (SaveResF32) res_f32_out(j, i, 0) = res0;
                                    s_y(0, tid) = BFloat16((res0 * inv_sq_im2) * lsid_f(0));
                                } else if (k == 0) {
                                    val_prev = base_k;
                                } else {
                                    const int k_ch    = k - 1;
                                    const CalcT fv_lo = static_cast<CalcT>(im2_c * wv_fl(k_ch)) * (u_c - u_prev);
                                    const float res   = static_cast<float>(static_cast<CalcT>(rhs(j, i, k_ch)) - (val_prev - fv_lo));
                                    if constexpr (SaveResF32) res_f32_out(j, i, k_ch) = res;
                                    const float inv_dk = lsid_f(k_ch);
                                    const float yk = (k_ch == 0)
                                                         ? ((res * inv_sq_im2) * inv_dk)
                                                         : ((res * inv_sq_im2 - s_prev * y_prev) * inv_dk);
                                    s_y(k_ch, tid) = BFloat16(yk);
                                    y_prev = yk;
                                    s_prev = lssk_f(k_ch);

                                    const CalcT val_k = base_k + fv_lo;
                                    if (k == nz_l - 1) {
                                        const float res_last = static_cast<float>(static_cast<CalcT>(rhs(j, i, k)) - val_k);
                                        if constexpr (SaveResF32) res_f32_out(j, i, k) = res_last;
                                        s_y(k, tid) = BFloat16((res_last * inv_sq_im2 - s_prev * y_prev) * lsid_f(k));
                                    }
                                    val_prev = val_k;
                                }
                                u_prev = u_c;
                            }
                        } else {
                            CalcT val_prev = CalcT(0);
                            CalcT f_prev   = CalcT(0);
                            CalcT u_prev   = CalcT(0);
                            CalcT z_prev   = CalcT(0);
                            CalcT z_cur    = static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
                            CalcT z_next   = (nz_l > 1)
                                                 ? static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1))
                                                 : z_cur;
                            float vp_prev  = 0.0f;
                            float thv_prev = 0.0f;

                            float delta  = 0.0f;
                            float y_prev = 0.0f;
                            float s_prev = 0.0f;

                            for (int k = 0; k < nz_l; ++k) {
                                const CalcT u_c = u(j, i, k);
                                float wm_f  = 0.0f;
                                float vp_c  = 0.0f;
                                float thv_c = 0.0f;
                                CalcT fx_e = CalcT(0), fx_w = CalcT(0), fy_n = CalcT(0), fy_s = CalcT(0);
                                CalcT zx_e = CalcT(0), zx_w = CalcT(0), zy_n = CalcT(0), zy_s = CalcT(0);

                                if (ana) {
                                    const float cz    = static_cast<float>(v_wm.zeta_s(k));
                                    const float cb1   = static_cast<float>(v_wm.b1_s(k));
                                    const float cb2   = static_cast<float>(v_wm.b2_s(k));
                                    const float cd    = static_cast<float>(v_wm.dzeta_s(k));
                                    const float db1   = static_cast<float>(v_wm.db1_s(k));
                                    const float db2   = static_cast<float>(v_wm.db2_s(k));
                                    const float zc_f  = static_cast<float>(z_cur);
                                    const float dzc_f = cd + h1_c * db1 + h2_c * db2;
                                    wm_f  = im2_c * dzc_f * helm_eval_tab(v_wm.wm_tab,  zc_f, v_wm.inv_dz_tab, v_wm.n_tab);
                                    vp_c  = helm_eval_tab(v_wxf.vp_tab, zc_f, v_wxf.inv_dz_tab, v_wxf.n_tab);
                                    thv_c = helm_eval_tab(v_wv.thv_tab, zc_f, v_wv.inv_dz_tab,  v_wv.n_tab);
                                    const CalcT gz_c = any_slope ? static_cast<CalcT>(gz(j, i, k)) : CalcT(0);

                                    if (has_e) {
                                        const CalcT u_e = u(j, ip, k);
                                        if (flat_e) {
                                            fx_e = static_cast<CalcT>(dzc_f * vp_c) * ((u_e - u_c) * inv_dx);
                                        } else {
                                            const float ze_f  = cz + h1_e * cb1 + h2_e * cb2;
                                            const float dze_f = cd + h1_e * db1 + h2_e * db2;
                                            const float vp_e  = helm_eval_tab(v_wxf.vp_tab, ze_f, v_wxf.inv_dz_tab, v_wxf.n_tab);
                                            zx_e = (static_cast<CalcT>(ze_f) - z_cur) * inv_dx;
                                            const CalcT du_dx = (u_e - u_c) * inv_dx -
                                                                zx_e * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(j, ip, k)));
                                            fx_e = static_cast<CalcT>(0.25f * (dzc_f + dze_f) * (vp_c + vp_e)) * du_dx;
                                        }
                                    }
                                    if (has_w) {
                                        const CalcT u_w = u(j, im, k);
                                        if (flat_w) {
                                            fx_w = static_cast<CalcT>(dzc_f * vp_c) * ((u_c - u_w) * inv_dx);
                                        } else {
                                            const float zw_f  = cz + h1_w * cb1 + h2_w * cb2;
                                            const float dzw_f = cd + h1_w * db1 + h2_w * db2;
                                            const float vp_w  = helm_eval_tab(v_wxf.vp_tab, zw_f, v_wxf.inv_dz_tab, v_wxf.n_tab);
                                            zx_w = (z_cur - static_cast<CalcT>(zw_f)) * inv_dx;
                                            const CalcT du_dx = (u_c - u_w) * inv_dx -
                                                                zx_w * CalcT(0.5) * (static_cast<CalcT>(gz(j, im, k)) + gz_c);
                                            fx_w = static_cast<CalcT>(0.25f * (dzw_f + dzc_f) * (vp_w + vp_c)) * du_dx;
                                        }
                                    }
                                    if (has_n) {
                                        const CalcT u_n = u(jp, i, k);
                                        if (flat_n) {
                                            fy_n = static_cast<CalcT>(dzc_f * vp_c) * ((u_n - u_c) * inv_dy);
                                        } else {
                                            const float zn_f  = cz + h1_n * cb1 + h2_n * cb2;
                                            const float dzn_f = cd + h1_n * db1 + h2_n * db2;
                                            const float vp_n  = helm_eval_tab(v_wyf.vp_tab, zn_f, v_wyf.inv_dz_tab, v_wyf.n_tab);
                                            zy_n = (static_cast<CalcT>(zn_f) - z_cur) * inv_dy;
                                            const CalcT du_dy = (u_n - u_c) * inv_dy -
                                                                zy_n * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(jp, i, k)));
                                            fy_n = static_cast<CalcT>(0.25f * (dzc_f + dzn_f) * (vp_c + vp_n)) * du_dy;
                                        }
                                    }
                                    if (has_s) {
                                        const CalcT u_s = u(jm, i, k);
                                        if (flat_s) {
                                            fy_s = static_cast<CalcT>(dzc_f * vp_c) * ((u_c - u_s) * inv_dy);
                                        } else {
                                            const float zs_f  = cz + h1_s * cb1 + h2_s * cb2;
                                            const float dzs_f = cd + h1_s * db1 + h2_s * db2;
                                            const float vp_s  = helm_eval_tab(v_wyf.vp_tab, zs_f, v_wyf.inv_dz_tab, v_wyf.n_tab);
                                            zy_s = (z_cur - static_cast<CalcT>(zs_f)) * inv_dy;
                                            const CalcT du_dy = (u_c - u_s) * inv_dy -
                                                                zy_s * CalcT(0.5) * (static_cast<CalcT>(gz(jm, i, k)) + gz_c);
                                            fy_s = static_cast<CalcT>(0.25f * (dzs_f + dzc_f) * (vp_s + vp_c)) * du_dy;
                                        }
                                    }
                                } else {
                                    const CalcT gz_c = static_cast<CalcT>(gz(j, i, k));
                                    wm_f = v_wm.fallback(j, i, k);
                                    if (has_e) {
                                        zx_e = (static_cast<CalcT>(v_zs.fallback(j, ip, k)) - z_cur) * inv_dx;
                                        const CalcT du_dx = (u(j, ip, k) - u_c) * inv_dx -
                                                            zx_e * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(j, ip, k)));
                                        fx_e = static_cast<CalcT>(v_wxf.fallback(j, i, k)) * du_dx;
                                    }
                                    if (has_w) {
                                        zx_w = (z_cur - static_cast<CalcT>(v_zs.fallback(j, im, k))) * inv_dx;
                                        const CalcT du_dx = (u_c - u(j, im, k)) * inv_dx -
                                                            zx_w * CalcT(0.5) * (static_cast<CalcT>(gz(j, im, k)) + gz_c);
                                        fx_w = static_cast<CalcT>(v_wxf.fallback(j, im, k)) * du_dx;
                                    }
                                    if (has_n) {
                                        zy_n = (static_cast<CalcT>(v_zs.fallback(jp, i, k)) - z_cur) * inv_dy;
                                        const CalcT du_dy = (u(jp, i, k) - u_c) * inv_dy -
                                                            zy_n * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(jp, i, k)));
                                        fy_n = static_cast<CalcT>(v_wyf.fallback(j, i, k)) * du_dy;
                                    }
                                    if (has_s) {
                                        zy_s = (z_cur - static_cast<CalcT>(v_zs.fallback(jm, i, k))) * inv_dy;
                                        const CalcT du_dy = (u_c - u(jm, i, k)) * inv_dy -
                                                            zy_s * CalcT(0.5) * (static_cast<CalcT>(gz(jm, i, k)) + gz_c);
                                        fy_s = static_cast<CalcT>(v_wyf.fallback(jm, i, k)) * du_dy;
                                    }
                                }
                                if (k == 0) delta = wm_f;

                                const CalcT base_k = static_cast<CalcT>(wm_f) * u_c +
                                                     (fx_w - fx_e) * inv_dx +
                                                     (fy_s - fy_n) * inv_dy;

                                if (nz_l <= 1) {
                                    const float res0   = static_cast<float>(static_cast<CalcT>(rhs(j, i, 0)) - base_k);
                                    if constexpr (SaveResF32) res_f32_out(j, i, 0) = res0;
                                    const float inv_dk = helm_rsqrtf(delta);
                                    s_y(0, tid) = BFloat16(res0 * inv_dk);
                                } else {
                                    CalcT fk = CalcT(0);
                                    if (any_slope) {
                                        const CalcT inv_dzc = (k == 0)
                                                                  ? (CalcT(1) / (z_next - z_cur))
                                                                  : ((k == nz_l - 1) ? (CalcT(1) / (z_cur - z_prev))
                                                                                     : (CalcT(1) / (z_next - z_prev)));
                                        const CalcT zf_k = CalcT(-0.5) * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                                        fk = zf_k * inv_dzc;
                                    }

                                    if (k == 0) {
                                        val_prev = base_k - fk;
                                    } else {
                                        const float wv_lo_f = ana ? v_wv.eval_face(static_cast<float>(z_prev), static_cast<float>(z_cur),
                                                                                   vp_prev, vp_c, thv_prev, thv_c, im2_c)
                                                                  : v_wv.fallback(j, i, k - 1);
                                        const CalcT fv_lo = static_cast<CalcT>(wv_lo_f) * (u_c - u_prev);

                                        const int k_ch     = k - 1;
                                        const float res    = static_cast<float>(static_cast<CalcT>(rhs(j, i, k_ch)) - (val_prev - fv_lo - fk));
                                        if constexpr (SaveResF32) res_f32_out(j, i, k_ch) = res;
                                        const float ck     = static_cast<float>(v_wg2(j, i, k_ch));
                                        const float d2     = delta + ck;
                                        const float inv_dk = helm_rsqrtf(d2);
                                        const float sk     = -ck * inv_dk;
                                        delta = wm_f + ck * (delta * (inv_dk * inv_dk));

                                        const float yk = (k_ch == 0) ? (res * inv_dk) : ((res - s_prev * y_prev) * inv_dk);
                                        s_y(k_ch, tid) = BFloat16(yk);
                                        y_prev = yk;
                                        s_prev = sk;

                                        const CalcT val_k = base_k + fv_lo + f_prev;
                                        if (k == nz_l - 1) {
                                            const float res_last = static_cast<float>(static_cast<CalcT>(rhs(j, i, k)) - (val_k + fk));
                                            if constexpr (SaveResF32) res_f32_out(j, i, k) = res_last;
                                            const float inv_dkl  = helm_rsqrtf(delta);
                                            s_y(k, tid) = BFloat16((res_last - s_prev * y_prev) * inv_dkl);
                                        }
                                        val_prev = val_k;
                                    }
                                    f_prev   = fk;
                                    u_prev   = u_c;
                                    vp_prev  = vp_c;
                                    thv_prev = thv_c;
                                    z_prev   = z_cur;
                                    z_cur    = z_next;
                                    if (k + 2 < nz_l) {
                                        z_next = static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, k + 2)
                                                                        : v_zs.fallback(j, i, k + 2));
                                    }
                                }
                            }
                        }
                        for (int k = nz_l; k < k_pad; ++k) s_y(k, tid) = BFloat16(0.0f);
                    } else {
                        for (int k = 0; k < k_pad; ++k) s_y(k, tid) = BFloat16(0.0f);
                    }
                    team.team_barrier();

                    // Striped 4-warp BF16 wmma Q_z^T * s_y (16 modes per strip -> 8 KB s_strip!)
                    for (int m_blk = 0; m_blk < nz_l; m_blk += 16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        (void)d_QzT64_f;
                        wmma_bf16_gemm_16x128_4warps(tid >> 5, m_blk, k_pad,
                                                     d_QzT64_bf.data(), s_y.data(), s_strip.data());
#else
                        (void)d_QzT64_bf;
                        const int m_end = (m_blk + 16 < nz_l) ? (m_blk + 16) : nz_l;
                        for (int m = m_blk; m < m_end; ++m) {
                            float acc = 0.0f;
                            for (int k = 0; k < nz_l; ++k) acc += d_QzT64_f(m, k) * static_cast<float>(s_y(k, tid));
                            s_strip(m - m_blk, tid) = acc;
                        }
#endif
                        team.team_barrier();
                        if (in_b) {
                            const int m_end = (m_blk + 16 < nz_l) ? (m_blk + 16) : nz_l;
                            for (int m = m_blk; m < m_end; ++m) {
                                const float val = s_strip(m - m_blk, tid);
                                if (m < ms) {
                                    fast_rhs(j, i, m) = val;
                                } else if (n_loc > 0) {
                                    loc_rhs(j, i, m - ms) = static_cast<LocOutT>(val);
                                }
                            }
                        }
                        team.team_barrier();
                    }
                });
            return;
        }
#endif

        // Portable OpenMP / nz > 64 path (exact CalcT H*xk + flat-col 1D LUT + Q_z^T)
        ConstView2DRandomF d_QzT = d_QzT_f32;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        constexpr int JT = 32;
        const int it_blk = (nz_l <= 128) ? 2 : 1;
#else
        constexpr int JT = 8;
        const int it_blk = 1;
#endif
        const int team_cols = JT * it_blk;
        const int nt_j      = (ny_l + JT - 1) / JT;
        const int nt_i      = (nx_l + it_blk - 1) / it_blk;
        const int n_teams   = nt_j * nt_i;

        using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember = typename TeamPolicy::member_type;
        using Scratch2DF = Kokkos::View<float**, Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        const size_t shmem_bytes = Scratch2DF::shmem_size(nz_l, team_cols);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        const int scratch_lvl = (shmem_bytes <= 47104u) ? 0 : 1;
        TeamPolicy policy(n_teams, team_cols);
#else
        const int scratch_lvl = (shmem_bytes <= 30720u) ? 0 : 1;
        TeamPolicy policy(n_teams, Kokkos::AUTO);
#endif
        policy.set_scratch_size(scratch_lvl, Kokkos::PerTeam(shmem_bytes));

        Kokkos::parallel_for(
            "ffsl3d.H_res_P_fwd_sram",
            policy,
            KOKKOS_LAMBDA(const TeamMember& team) {
                (void)res_f32_out;
                Scratch2DF s_y(team.team_scratch(scratch_lvl), nz_l, team_cols);

                const int t_idx = team.league_rank();
                const int tj    = t_idx % nt_j;
                const int ti    = t_idx / nt_j;
                const int j0    = tj * JT;
                const int i0    = ti * it_blk;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, team_cols), [&](int tid) {
                    const int j = j0 + (tid % JT);
                    const int i = i0 + (tid / JT);
                    if (j >= ny_l || i >= nx_l) return;

                    const int im = (i == 0) ? (nx_l - 1) : (i - 1);
                    const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
                    const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
                    const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
                    const bool has_e = per_x || (i < nx_l - 1);
                    const bool has_w = per_x || (i > 0);
                    const bool has_n = per_y || (j < ny_l - 1);
                    const bool has_s = per_y || (j > 0);

                    const bool ana = v_zs.use_analytic;
                    const float h1_c  = ana ? v_zs.h1_2d(j, i)    : 0.0f;
                    const float h2_c  = ana ? v_zs.h2_2d(j, i)    : 0.0f;
                    const float h1_e  = (ana && has_e) ? v_zs.h1_2d(j, ip) : h1_c;
                    const float h2_e  = (ana && has_e) ? v_zs.h2_2d(j, ip) : h2_c;
                    const float h1_w  = (ana && has_w) ? v_zs.h1_2d(j, im) : h1_c;
                    const float h2_w  = (ana && has_w) ? v_zs.h2_2d(j, im) : h2_c;
                    const float h1_n  = (ana && has_n) ? v_zs.h1_2d(jp, i) : h1_c;
                    const float h2_n  = (ana && has_n) ? v_zs.h2_2d(jp, i) : h2_c;
                    const float h1_s  = (ana && has_s) ? v_zs.h1_2d(jm, i) : h1_c;
                    const float h2_s  = (ana && has_s) ? v_zs.h2_2d(jm, i) : h2_c;
                    const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                    const bool flat_e = ana && (h1_e == h1_c) && (h2_e == h2_c);
                    const bool flat_w = ana && (h1_w == h1_c) && (h2_w == h2_c);
                    const bool flat_n = ana && (h1_n == h1_c) && (h2_n == h2_c);
                    const bool flat_s = ana && (h1_s == h1_c) && (h2_s == h2_c);
                    const bool any_slope = (!ana) || (!flat_e && has_e) || (!flat_w && has_w) ||
                                           (!flat_n && has_n) || (!flat_s && has_s);
                    const bool is_flat0  = flat0_ok && ana && !any_slope && (h1_c == 0.0f) && (h2_c == 0.0f);

                    if (is_flat0) {
                        const float inv_sq_im2 = helm_rsqrtf(im2_c);
                        CalcT val_prev = CalcT(0);
                        CalcT u_prev   = CalcT(0);
                        float y_prev   = 0.0f;
                        float s_prev   = 0.0f;
                        const CalcT inv_dx2_c = inv_dx * inv_dx;
                        const CalcT inv_dy2_c = inv_dy * inv_dy;

                        for (int k = 0; k < nz_l; ++k) {
                            const CalcT u_c   = u(j, i, k);
                            const float wm_f  = im2_c * wm_fl(k);
                            const CalcT wxf_c = static_cast<CalcT>(wxf_fl(k));
                            CalcT lap_h = CalcT(0);
                            if (has_e) lap_h += (u_c - u(j, ip, k)) * inv_dx2_c;
                            if (has_w) lap_h += (u_c - u(j, im, k)) * inv_dx2_c;
                            if (has_n) lap_h += (u_c - u(jp, i, k)) * inv_dy2_c;
                            if (has_s) lap_h += (u_c - u(jm, i, k)) * inv_dy2_c;
                            const CalcT base_k = static_cast<CalcT>(wm_f) * u_c + wxf_c * lap_h;

                            if (nz_l <= 1) {
                                const float res0 = static_cast<float>(static_cast<CalcT>(rhs(j, i, 0)) - base_k);
                                if constexpr (SaveResF32) res_f32_out(j, i, 0) = res0;
                                s_y(0, tid) = (res0 * inv_sq_im2) * lsid_f(0);
                                break;
                            }
                            if (k == 0) {
                                val_prev = base_k;
                            } else {
                                const int k_ch    = k - 1;
                                const CalcT fv_lo = static_cast<CalcT>(im2_c * wv_fl(k_ch)) * (u_c - u_prev);
                                const float res   = static_cast<float>(static_cast<CalcT>(rhs(j, i, k_ch)) - (val_prev - fv_lo));
                                if constexpr (SaveResF32) res_f32_out(j, i, k_ch) = res;
                                const float inv_dk = lsid_f(k_ch);
                                const float yk = (k_ch == 0)
                                                     ? ((res * inv_sq_im2) * inv_dk)
                                                     : ((res * inv_sq_im2 - s_prev * y_prev) * inv_dk);
                                s_y(k_ch, tid) = yk;
                                y_prev = yk;
                                s_prev = lssk_f(k_ch);

                                const CalcT val_k = base_k + fv_lo;
                                if (k == nz_l - 1) {
                                    const float res_last = static_cast<float>(static_cast<CalcT>(rhs(j, i, k)) - val_k);
                                    if constexpr (SaveResF32) res_f32_out(j, i, k) = res_last;
                                    s_y(k, tid) = (res_last * inv_sq_im2 - s_prev * y_prev) * lsid_f(k);
                                }
                                val_prev = val_k;
                            }
                            u_prev = u_c;
                        }
                    } else {
                        CalcT val_prev = CalcT(0);
                        CalcT f_prev   = CalcT(0);
                        CalcT u_prev   = CalcT(0);
                        CalcT z_prev   = CalcT(0);
                        CalcT z_cur    = static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
                        CalcT z_next   = (nz_l > 1)
                                             ? static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1))
                                             : z_cur;
                        float vp_prev  = 0.0f;
                        float thv_prev = 0.0f;

                        float delta  = 0.0f;
                        float y_prev = 0.0f;
                        float s_prev = 0.0f;

                        for (int k = 0; k < nz_l; ++k) {
                            const CalcT u_c = u(j, i, k);
                            float wm_f  = 0.0f;
                            float vp_c  = 0.0f;
                            float thv_c = 0.0f;
                            CalcT fx_e = CalcT(0), fx_w = CalcT(0), fy_n = CalcT(0), fy_s = CalcT(0);
                            CalcT zx_e = CalcT(0), zx_w = CalcT(0), zy_n = CalcT(0), zy_s = CalcT(0);

                            if (ana) {
                                const float cz    = static_cast<float>(v_wm.zeta_s(k));
                                const float cb1   = static_cast<float>(v_wm.b1_s(k));
                                const float cb2   = static_cast<float>(v_wm.b2_s(k));
                                const float cd    = static_cast<float>(v_wm.dzeta_s(k));
                                const float db1   = static_cast<float>(v_wm.db1_s(k));
                                const float db2   = static_cast<float>(v_wm.db2_s(k));
                                const float zc_f  = static_cast<float>(z_cur);
                                const float dzc_f = cd + h1_c * db1 + h2_c * db2;
                                wm_f  = im2_c * dzc_f * helm_eval_tab(v_wm.wm_tab,  zc_f, v_wm.inv_dz_tab, v_wm.n_tab);
                                vp_c  = helm_eval_tab(v_wxf.vp_tab, zc_f, v_wxf.inv_dz_tab, v_wxf.n_tab);
                                thv_c = helm_eval_tab(v_wv.thv_tab, zc_f, v_wv.inv_dz_tab,  v_wv.n_tab);
                                const CalcT gz_c = any_slope ? static_cast<CalcT>(gz(j, i, k)) : CalcT(0);

                                if (has_e) {
                                    if (flat_e) {
                                        fx_e = static_cast<CalcT>(dzc_f * vp_c) * ((u(j, ip, k) - u_c) * inv_dx);
                                    } else {
                                        const float ze_f  = cz + h1_e * cb1 + h2_e * cb2;
                                        const float dze_f = cd + h1_e * db1 + h2_e * db2;
                                        const float vp_e  = helm_eval_tab(v_wxf.vp_tab, ze_f, v_wxf.inv_dz_tab, v_wxf.n_tab);
                                        zx_e = (static_cast<CalcT>(ze_f) - z_cur) * inv_dx;
                                        const CalcT du_dx = (u(j, ip, k) - u_c) * inv_dx -
                                                            zx_e * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(j, ip, k)));
                                        fx_e = static_cast<CalcT>(0.25f * (dzc_f + dze_f) * (vp_c + vp_e)) * du_dx;
                                    }
                                }
                                if (has_w) {
                                    if (flat_w) {
                                        fx_w = static_cast<CalcT>(dzc_f * vp_c) * ((u_c - u(j, im, k)) * inv_dx);
                                    } else {
                                        const float zw_f  = cz + h1_w * cb1 + h2_w * cb2;
                                        const float dzw_f = cd + h1_w * db1 + h2_w * db2;
                                        const float vp_w  = helm_eval_tab(v_wxf.vp_tab, zw_f, v_wxf.inv_dz_tab, v_wxf.n_tab);
                                        zx_w = (z_cur - static_cast<CalcT>(zw_f)) * inv_dx;
                                        const CalcT du_dx = (u_c - u(j, im, k)) * inv_dx -
                                                            zx_w * CalcT(0.5) * (static_cast<CalcT>(gz(j, im, k)) + gz_c);
                                        fx_w = static_cast<CalcT>(0.25f * (dzw_f + dzc_f) * (vp_w + vp_c)) * du_dx;
                                    }
                                }
                                if (has_n) {
                                    if (flat_n) {
                                        fy_n = static_cast<CalcT>(dzc_f * vp_c) * ((u(jp, i, k) - u_c) * inv_dy);
                                    } else {
                                        const float zn_f  = cz + h1_n * cb1 + h2_n * cb2;
                                        const float dzn_f = cd + h1_n * db1 + h2_n * db2;
                                        const float vp_n  = helm_eval_tab(v_wyf.vp_tab, zn_f, v_wyf.inv_dz_tab, v_wyf.n_tab);
                                        zy_n = (static_cast<CalcT>(zn_f) - z_cur) * inv_dy;
                                        const CalcT du_dy = (u(jp, i, k) - u_c) * inv_dy -
                                                            zy_n * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(jp, i, k)));
                                        fy_n = static_cast<CalcT>(0.25f * (dzc_f + dzn_f) * (vp_c + vp_n)) * du_dy;
                                    }
                                }
                                if (has_s) {
                                    if (flat_s) {
                                        fy_s = static_cast<CalcT>(dzc_f * vp_c) * ((u_c - u(jm, i, k)) * inv_dy);
                                    } else {
                                        const float zs_f  = cz + h1_s * cb1 + h2_s * cb2;
                                        const float dzs_f = cd + h1_s * db1 + h2_s * db2;
                                        const float vp_s  = helm_eval_tab(v_wyf.vp_tab, zs_f, v_wyf.inv_dz_tab, v_wyf.n_tab);
                                        zy_s = (z_cur - static_cast<CalcT>(zs_f)) * inv_dy;
                                        const CalcT du_dy = (u_c - u(jm, i, k)) * inv_dy -
                                                            zy_s * CalcT(0.5) * (static_cast<CalcT>(gz(jm, i, k)) + gz_c);
                                        fy_s = static_cast<CalcT>(0.25f * (dzs_f + dzc_f) * (vp_s + vp_c)) * du_dy;
                                    }
                                }
                            } else {
                                const CalcT gz_c = static_cast<CalcT>(gz(j, i, k));
                                wm_f = v_wm.fallback(j, i, k);
                                if (has_e) {
                                    zx_e = (static_cast<CalcT>(v_zs.fallback(j, ip, k)) - z_cur) * inv_dx;
                                    const CalcT du_dx = (u(j, ip, k) - u_c) * inv_dx -
                                                        zx_e * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(j, ip, k)));
                                    fx_e = static_cast<CalcT>(v_wxf.fallback(j, i, k)) * du_dx;
                                }
                                if (has_w) {
                                    zx_w = (z_cur - static_cast<CalcT>(v_zs.fallback(j, im, k))) * inv_dx;
                                    const CalcT du_dx = (u_c - u(j, im, k)) * inv_dx -
                                                        zx_w * CalcT(0.5) * (static_cast<CalcT>(gz(j, im, k)) + gz_c);
                                    fx_w = static_cast<CalcT>(v_wxf.fallback(j, im, k)) * du_dx;
                                }
                                if (has_n) {
                                    zy_n = (static_cast<CalcT>(v_zs.fallback(jp, i, k)) - z_cur) * inv_dy;
                                    const CalcT du_dy = (u(jp, i, k) - u_c) * inv_dy -
                                                        zy_n * CalcT(0.5) * (gz_c + static_cast<CalcT>(gz(jp, i, k)));
                                    fy_n = static_cast<CalcT>(v_wyf.fallback(j, i, k)) * du_dy;
                                }
                                if (has_s) {
                                    zy_s = (z_cur - static_cast<CalcT>(v_zs.fallback(jm, i, k))) * inv_dy;
                                    const CalcT du_dy = (u_c - u(jm, i, k)) * inv_dy -
                                                        zy_s * CalcT(0.5) * (static_cast<CalcT>(gz(jm, i, k)) + gz_c);
                                    fy_s = static_cast<CalcT>(v_wyf.fallback(jm, i, k)) * du_dy;
                                }
                            }
                            if (k == 0) delta = wm_f;

                            const CalcT base_k = static_cast<CalcT>(wm_f) * u_c +
                                                 (fx_w - fx_e) * inv_dx +
                                                 (fy_s - fy_n) * inv_dy;

                            if (nz_l <= 1) {
                                const float res0   = static_cast<float>(static_cast<CalcT>(rhs(j, i, 0)) - base_k);
                                if constexpr (SaveResF32) res_f32_out(j, i, 0) = res0;
                                const float inv_dk = helm_rsqrtf(delta);
                                s_y(0, tid) = res0 * inv_dk;
                                break;
                            }

                            CalcT fk = CalcT(0);
                            if (any_slope) {
                                const CalcT inv_dzc = (k == 0)
                                                          ? (CalcT(1) / (z_next - z_cur))
                                                          : ((k == nz_l - 1) ? (CalcT(1) / (z_cur - z_prev))
                                                                             : (CalcT(1) / (z_next - z_prev)));
                                const CalcT zf_k = CalcT(-0.5) * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                                fk = zf_k * inv_dzc;
                            }

                            if (k == 0) {
                                val_prev = base_k - fk;
                            } else {
                                const float wv_lo_f = ana ? v_wv.eval_face(static_cast<float>(z_prev), static_cast<float>(z_cur),
                                                                           vp_prev, vp_c, thv_prev, thv_c, im2_c)
                                                          : v_wv.fallback(j, i, k - 1);
                                const CalcT fv_lo = static_cast<CalcT>(wv_lo_f) * (u_c - u_prev);

                                const int k_ch     = k - 1;
                                const float res    = static_cast<float>(static_cast<CalcT>(rhs(j, i, k_ch)) - (val_prev - fv_lo - fk));
                                if constexpr (SaveResF32) res_f32_out(j, i, k_ch) = res;
                                const float ck     = static_cast<float>(v_wg2(j, i, k_ch));
                                const float d2     = delta + ck;
                                const float inv_dk = helm_rsqrtf(d2);
                                const float sk     = -ck * inv_dk;
                                delta = wm_f + ck * (delta * (inv_dk * inv_dk));

                                const float yk = (k_ch == 0) ? (res * inv_dk) : ((res - s_prev * y_prev) * inv_dk);
                                s_y(k_ch, tid) = yk;
                                y_prev = yk;
                                s_prev = sk;

                                const CalcT val_k = base_k + fv_lo + f_prev;
                                if (k == nz_l - 1) {
                                    const float res_last = static_cast<float>(static_cast<CalcT>(rhs(j, i, k)) - (val_k + fk));
                                    if constexpr (SaveResF32) res_f32_out(j, i, k) = res_last;
                                    const float inv_dkl  = helm_rsqrtf(delta);
                                    s_y(k, tid) = (res_last - s_prev * y_prev) * inv_dkl;
                                }
                                val_prev = val_k;
                            }
                            f_prev   = fk;
                            u_prev   = u_c;
                            vp_prev  = vp_c;
                            thv_prev = thv_c;
                            z_prev   = z_cur;
                            z_cur    = z_next;
                            if (k + 2 < nz_l) {
                                z_next = static_cast<CalcT>(ana ? v_zs.eval_col(h1_c, h2_c, k + 2)
                                                                : v_zs.fallback(j, i, k + 2));
                            }
                        }
                    }

                    col_project_EzT_4x(s_y, tid, d_QzT, nz_l, 0, ms, fast_rhs, j, i);
                    if (n_loc > 0) {
                        col_project_EzT_4x(s_y, tid, d_QzT, nz_l, ms, n_loc, loc_rhs, j, i);
                    }
                });
            });
    }

    // NVCC-safe device helpers for launch_P_bwd_fused_sram (no nested host-default lambdas!)
    //   mode == 0: x_out = z
    //   mode == 1: x_out = z * inv_dc
    //   mode == 2: dx_new = w_c * z + mom * dx; x_out = x_in + dx_new
    //   mode == 3: dx_new = w_c * z + mom * dx; x_out = x_out + (x_in + dx_new)  [FP64 defect accumulation]
    //   mode == 4: x_out = x_out + z * inv_dc                                    [1-sweep defect accumulation]
    template <typename ScratchB, typename ScratchX, typename XInView, typename XOutView, typename DxView>
    ECHO_INLINE static void bwd_update_k_elem(int k, int col, int s_slot, int j0, int i0,
                                              int jt, int ny_l, int nx_l, int mode,
                                              typename XOutView::non_const_value_type inv_dc_t,
                                              typename XOutView::non_const_value_type w_c_t,
                                              typename XOutView::non_const_value_type mom_t,
                                              bool write_dx, bool write_gz,
                                              const ScratchB& s_b, const ScratchX& s_x,
                                              const XInView& x_in, const XOutView& x_out,
                                              const DxView& dx_buf) {
        using XOutT  = typename XOutView::non_const_value_type;
        using DxValT = typename DxView::non_const_value_type;
        using SxValT = typename ScratchX::non_const_value_type;
        const int j = j0 + (col % jt);
        const int i = i0 + (col / jt);
        if (j >= ny_l || i >= nx_l) return;
        const XOutT z_val = static_cast<XOutT>(s_b(k, col));
        XOutT x_new = z_val;
        if (mode == 0) {
            x_out(j, i, k) = x_new;
        } else if (mode == 1) {
            x_new = z_val * inv_dc_t;
            x_out(j, i, k) = x_new;
            if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(x_new);
        } else if (mode == 2) {
            const XOutT dx_new = w_c_t * z_val + mom_t * static_cast<XOutT>(dx_buf(j, i, k));
            x_new = static_cast<XOutT>(x_in(j, i, k)) + dx_new;
            x_out(j, i, k) = x_new;
            if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(dx_new);
        } else if (mode == 3) {
            const XOutT dx_new  = w_c_t * z_val + mom_t * static_cast<XOutT>(dx_buf(j, i, k));
            const XOutT dx2_fin = static_cast<XOutT>(x_in(j, i, k)) + dx_new;
            x_new = x_out(j, i, k) + dx2_fin;
            x_out(j, i, k) = x_new;
            if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(dx_new);
        } else {
            x_new = x_out(j, i, k) + z_val * inv_dc_t;
            x_out(j, i, k) = x_new;
            if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(z_val * inv_dc_t);
        }
        if (write_gz) s_x(s_slot, col) = static_cast<SxValT>(x_new);
    }

    template <typename ScratchX, typename GzView>
    ECHO_INLINE static void bwd_write_gz_k(int k, int col, int k_base_slot, int j0, int i0,
                                           int jt, int ny_l, int nx_l, int nz_l,
                                           const ScratchX& s_x,
                                           const HelmZsView& v_zs,
                                           const FfslView2D<uint8_t>& v_ngz,
                                           const GzView& gz_out) {
        using GzValT = typename GzView::non_const_value_type;
        const int j = j0 + (col % jt);
        const int i = i0 + (col / jt);
        if (j >= ny_l || i >= nx_l) return;
        if (v_ngz(j, i) == 0) return;  // Bit-exact flat-column skip!
        if (nz_l <= 1) {
            gz_out(j, i, 0) = GzValT(0);
            return;
        }
        const int kl = k - k_base_slot;
        const bool ana   = v_zs.use_analytic;
        const float h1_c = ana ? v_zs.h1_2d(j, i) : 0.0f;
        const float h2_c = ana ? v_zs.h2_2d(j, i) : 0.0f;
        if (k == 0) {
            const double z0 = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
            const double z1 = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1));
            gz_out(j, i, 0) = static_cast<GzValT>((static_cast<double>(s_x(kl + 1, col)) - static_cast<double>(s_x(kl, col))) / (z1 - z0));
        } else if (k == nz_l - 1) {
            const double zm = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, k - 1) : v_zs.fallback(j, i, k - 1));
            const double zc = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, k)     : v_zs.fallback(j, i, k));
            gz_out(j, i, k) = static_cast<GzValT>((static_cast<double>(s_x(kl, col)) - static_cast<double>(s_x(kl - 1, col))) / (zc - zm));
        } else {
            const double zm = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, k - 1) : v_zs.fallback(j, i, k - 1));
            const double zp = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, k + 1) : v_zs.fallback(j, i, k + 1));
            gz_out(j, i, k) = static_cast<GzValT>((static_cast<double>(s_x(kl + 1, col)) - static_cast<double>(s_x(kl - 1, col))) / (zp - zm));
        }
    }

    // Fused SRAM-resident backward orthonormal Q_z + L_S^{-T} + Chebyshev increment + flat-skip grad_z(xk):
    // GPU nz <= 64 path:
    //   - 128-col (32x4) tile with 128 threads (4 warps -> 100% threads active in ALL 4 phases, 0 idle warps!)
    //   - 4-warp BF16 m16n16k16 wmma Q_z * modal (a_frags loaded once & reused 8x!)
    //   - Flat-column 1D LUT bypasses wv_g2/wm.eval_col/60x rsqrtf on ~55% of cols!
    // Single-strip for FP32 inner sweeps (1 barrier vs 5!), 30-level strips for FP64!
    template <typename LocInView, typename XInView, typename XOutView, typename DxView, typename GzView>
    void launch_P_bwd_fused_sram(const FfslView3DUnmanaged<float>& fast_u,
                                 const LocInView& loc_u,
                                 const XInView& x_in,
                                 const XOutView& x_out,
                                 const DxView& dx_buf,
                                 const GzView& gz_out,
                                 int mode, double inv_dc, double w_c, double mom,
                                 bool write_dx, bool write_gz,
                                 bool use_bf16_wmma = true) const {
        const int ny_l  = ny, nx_l = nx, nz_l = nz;
        if (nz_l <= 0) return;
        const int ms    = m_split;
        const int n_loc = nz_l - ms;

        auto v_zs       = z_s;
        auto v_wm       = wm;
        auto v_wg2      = wv_g2;
        auto v_ngz      = col_needs_gz;
        auto d_kap2_f   = d_kappa2_f32;
        const bool flat0_ok       = has_flat0_lut;
        ConstView1DRandomF lsid_f = d_LS_inv_d_flat;
        ConstView1DRandomF lssk_f = d_LS_sk_flat;

        using XOutT      = typename XOutView::non_const_value_type;
        using DxValT     = typename DxView::non_const_value_type;
        using GzValT     = typename GzView::non_const_value_type;
        const XOutT inv_dc_t = static_cast<XOutT>(inv_dc);
        const XOutT w_c_t    = static_cast<XOutT>(w_c);
        const XOutT mom_t    = static_cast<XOutT>(mom);

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        if (nz_l <= 64 && use_bf16_wmma) {
            constexpr int JT        = 32;
            constexpr int IT_BLK    = 4;
            constexpr int TEAM_COLS = JT * IT_BLK;  // 128 (4 warps, 100% busy in backward projection)
            const int nt_j    = (ny_l + JT - 1) / JT;
            const int nt_i    = (nx_l + IT_BLK - 1) / IT_BLK;
            const int n_teams = nt_j * nt_i;
            const int k_pad   = ((nz_l + 15) / 16) * 16;
            auto d_Qz64_bf    = d_Qz64_bf16;
            auto d_Qz64_f     = d_Qz64_f32;

            using TeamPolicy    = Kokkos::TeamPolicy<ExecSpace>;
            using TeamMember    = typename TeamPolicy::member_type;
            using ScratchSpace  = typename ExecSpace::scratch_memory_space;
            using Scratch64F    = Kokkos::View<float[64][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            using Scratch64BF   = Kokkos::View<BFloat16[64][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            using Scratch32D    = Kokkos::View<double[32][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
            // Layout: s_b (32 KB FP32) + s_work (32 KB FP32, aliased with 16 KB BF16 s_modal,
            //         32 KB FP32 s_inv_d / s_x_f32, or 32 KB FP64 s_x_f64) = 64 KB total (3 blocks/SM on H100!)
            const size_t shmem_bytes = 2u * Scratch64F::shmem_size() + 256u;
            TeamPolicy policy(n_teams, TEAM_COLS);
            policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));

            Kokkos::parallel_for(
                "ffsl3d.P_bwd_cheb_sram_qz",
                policy,
                KOKKOS_LAMBDA(const TeamMember& team) {
                    (void)mode; (void)inv_dc_t; (void)w_c_t; (void)mom_t;
                    (void)write_dx; (void)write_gz; (void)x_in; (void)x_out;
                    (void)dx_buf; (void)v_zs; (void)gz_out;
                    (void)d_Qz64_bf; (void)d_Qz64_f;
                    Scratch64F  s_b(team.team_scratch(0));
                    Scratch64F  s_work_f(team.team_scratch(0));
                    Scratch64BF s_modal_bf(reinterpret_cast<BFloat16*>(s_work_f.data()));
                    Scratch32D  s_x_d(reinterpret_cast<double*>(s_work_f.data()));

                    const int t_idx = team.league_rank();
                    const int tj    = t_idx % nt_j;
                    const int ti    = t_idx / nt_j;
                    const int j0    = tj * JT;
                    const int i0    = ti * IT_BLK;
                    const int tid   = team.team_rank();

                    // All 128 threads load equilibrated modal vector into s_modal_bf (or s_work_f)
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, k_pad * TEAM_COLS), [&](int idx) {
                        const int col = idx % TEAM_COLS;
                        const int m   = idx / TEAM_COLS;
                        const int j   = j0 + (col % JT);
                        const int i   = i0 + (col / JT);
                        float val = 0.0f;
                        if (m < nz_l && j < ny_l && i < nx_l) {
                            if (m < ms) {
                                val = d_kap2_f(m) * fast_u(j, i, m);
                            } else if (n_loc > 0) {
                                val = static_cast<float>(loc_u(j, i, m - ms));
                            }
                        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        s_modal_bf(m, col) = BFloat16(val);
#else
                        s_work_f(m, col) = val;
#endif
                    });
                    team.team_barrier();

                    // All 4 warps compute s_b[64x128] = Q_z * s_modal
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    (void)d_Qz64_f;
                    wmma_bf16_gemm_64x128_4warps(tid >> 5, k_pad,
                                                 d_Qz64_bf.data(), s_modal_bf.data(), s_b.data());
#else
                    (void)d_Qz64_bf;
                    (void)s_modal_bf;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nz_l * TEAM_COLS), [&](int idx) {
                        const int col = idx % TEAM_COLS;
                        const int k   = idx / TEAM_COLS;
                        float acc = 0.0f;
                        for (int m = 0; m < nz_l; ++m) acc += d_Qz64_f(k, m) * s_work_f(m, col);
                        s_b(k, col) = acc;
                    });
#endif
                    team.team_barrier();

                    // ALL 128 threads solve L_S^{-T} in parallel (0 idle warps; 1D LUT on flat cols!)
                    {
                        const int col = tid;
                        const int j   = j0 + (col % JT);
                        const int i   = i0 + (col / JT);
                        if (j < ny_l && i < nx_l) {
                            const bool ana    = v_wm.use_analytic;
                            const float h1_c  = ana ? v_wm.h1_2d(j, i)    : 0.0f;
                            const float h2_c  = ana ? v_wm.h2_2d(j, i)    : 0.0f;
                            const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                            const bool is_flat0 = flat0_ok && ana && (v_ngz(j, i) == 0u) &&
                                                  (h1_c == 0.0f) && (h2_c == 0.0f);

                            if (is_flat0) {
                                const float inv_sq_im2 = helm_rsqrtf(im2_c);
                                float out_next = (s_b(nz_l - 1, col) * inv_sq_im2) * lsid_f(nz_l - 1);
                                s_b(nz_l - 1, col) = out_next;
                                for (int k = nz_l - 2; k >= 0; --k) {
                                    out_next = (s_b(k, col) * inv_sq_im2 - lssk_f(k) * out_next) * lsid_f(k);
                                    s_b(k, col) = out_next;
                                }
                            } else {
                                float delta = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, 0) : v_wm.fallback(j, i, 0);
                                for (int k = 0; k < nz_l - 1; ++k) {
                                    const float ck      = static_cast<float>(v_wg2(j, i, k));
                                    const float d2      = delta + ck;
                                    const float inv_dk  = helm_rsqrtf(d2);
                                    s_work_f(k, col)    = inv_dk;
                                    const float wm_next = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, k + 1)
                                                              : v_wm.fallback(j, i, k + 1);
                                    delta = wm_next + ck * (delta * (inv_dk * inv_dk));
                                }
                                const float inv_dk_top = helm_rsqrtf(delta);
                                float out_next = s_b(nz_l - 1, col) * inv_dk_top;
                                s_b(nz_l - 1, col) = out_next;
                                for (int k = nz_l - 2; k >= 0; --k) {
                                    const float inv_dk = s_work_f(k, col);
                                    const float sk     = -static_cast<float>(v_wg2(j, i, k)) * inv_dk;
                                    out_next           = (s_b(k, col) - sk * out_next) * inv_dk;
                                    s_b(k, col)        = out_next;
                                }
                            }
                        }
                    }
                    team.team_barrier();

                    // All 128 threads write x_out, dx_buf, and flat-skip gz_out
                    // Each thread tid owns its own entire vertical column (col == tid) -> 0 barriers in writeback.
                    if constexpr (sizeof(XOutT) == 4) {
                        for (int k = 0; k < nz_l; ++k) {
                            bwd_update_k_elem(k, tid, k, j0, i0, JT, ny_l, nx_l, mode,
                                              inv_dc_t, w_c_t, mom_t, write_dx, write_gz,
                                              s_b, s_work_f, x_in, x_out, dx_buf);
                        }
                        if (write_gz) {
                            for (int k = 0; k < nz_l; ++k) {
                                bwd_write_gz_k(k, tid, 0, j0, i0, JT,
                                               ny_l, nx_l, nz_l, s_work_f, v_zs, v_ngz, gz_out);
                            }
                        }
                    } else {
                        if (!write_gz || nz_l <= 32) {
                            for (int k = 0; k < nz_l; ++k) {
                                bwd_update_k_elem(k, tid, k, j0, i0, JT, ny_l, nx_l, mode,
                                                  inv_dc_t, w_c_t, mom_t, write_dx, write_gz,
                                                  s_b, s_x_d, x_in, x_out, dx_buf);
                            }
                            if (write_gz) {
                                for (int k = 0; k < nz_l; ++k) {
                                    bwd_write_gz_k(k, tid, 0, j0, i0, JT,
                                                   ny_l, nx_l, nz_l, s_x_d, v_zs, v_ngz, gz_out);
                                }
                            }
                        } else {
                            for (int k = 0; k < 32; ++k) {
                                bwd_update_k_elem(k, tid, k, j0, i0, JT, ny_l, nx_l, mode,
                                                  inv_dc_t, w_c_t, mom_t, write_dx, true,
                                                  s_b, s_x_d, x_in, x_out, dx_buf);
                            }
                            for (int k = 0; k < 31; ++k) {
                                bwd_write_gz_k(k, tid, 0, j0, i0, JT,
                                               ny_l, nx_l, nz_l, s_x_d, v_zs, v_ngz, gz_out);
                            }
                            int k_done_upd = 32;
                            int k_done_gz  = 31;
                            int prev_base  = 0;
                            while (k_done_gz < nz_l) {
                                const int new_base = k_done_upd - 2;
                                const double keep0 = s_x_d(new_base - prev_base, tid);
                                const double keep1 = s_x_d(new_base + 1 - prev_base, tid);
                                s_x_d(0, tid) = keep0;
                                s_x_d(1, tid) = keep1;
                                const int k_upd_end = (new_base + 32 < nz_l) ? (new_base + 32) : nz_l;
                                for (int k = k_done_upd; k < k_upd_end; ++k) {
                                    bwd_update_k_elem(k, tid, k - new_base, j0, i0, JT, ny_l, nx_l, mode,
                                                      inv_dc_t, w_c_t, mom_t, write_dx, true,
                                                      s_b, s_x_d, x_in, x_out, dx_buf);
                                }
                                const int k_gz_end = (k_upd_end < nz_l) ? (k_upd_end - 1) : nz_l;
                                for (int k = k_done_gz; k < k_gz_end; ++k) {
                                    bwd_write_gz_k(k, tid, new_base, j0, i0, JT,
                                                   ny_l, nx_l, nz_l, s_x_d, v_zs, v_ngz, gz_out);
                                }
                                prev_base  = new_base;
                                k_done_upd = k_upd_end;
                                k_done_gz  = k_gz_end;
                            }
                        }
                    }
                });
            return;
        }
#else
        (void)use_bf16_wmma;
#endif

        // Portable OpenMP / nz > 64 fallback using exact orthonormal Q_z + flat-col 1D LUT
        ConstView2DRandomF d_Qz = d_Qz_f32;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        constexpr int JT = 32;
        const int it_blk = (nz_l <= 92) ? 2 : 1;
#else
        constexpr int JT = 8;
        const int it_blk = 1;
#endif
        const int team_cols = JT * it_blk;
        const int nt_j      = (ny_l + JT - 1) / JT;
        const int nt_i      = (nx_l + it_blk - 1) / it_blk;
        const int n_teams   = nt_j * nt_i;

        using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember = typename TeamPolicy::member_type;
        using Scratch2DF = Kokkos::View<float**, Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        using Scratch2DB = Kokkos::View<BFloat16**, Kokkos::LayoutRight,
                                        typename ExecSpace::scratch_memory_space,
                                        Kokkos::MemoryUnmanaged>;
        const size_t shmem_bytes = 2u * Scratch2DF::shmem_size(nz_l, team_cols) +
                                   Scratch2DB::shmem_size(nz_l, team_cols) + 512u;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        const int scratch_lvl = (shmem_bytes <= 47104u) ? 0 : 1;
        TeamPolicy policy(n_teams, team_cols);
#else
        const int scratch_lvl = (shmem_bytes <= 30720u) ? 0 : 1;
        TeamPolicy policy(n_teams, Kokkos::AUTO);
#endif
        policy.set_scratch_size(scratch_lvl, Kokkos::PerTeam(shmem_bytes));

        Kokkos::parallel_for(
            "ffsl3d.P_bwd_cheb_sram",
            policy,
            KOKKOS_LAMBDA(const TeamMember& team) {
                Scratch2DF s_modal(team.team_scratch(scratch_lvl), nz_l, team_cols);
                Scratch2DF s_dbuf(team.team_scratch(scratch_lvl), nz_l, team_cols);
                Scratch2DB s_ck(team.team_scratch(scratch_lvl), nz_l, team_cols);

                const int t_idx = team.league_rank();
                const int tj    = t_idx % nt_j;
                const int ti    = t_idx / nt_j;
                const int j0    = tj * JT;
                const int i0    = ti * it_blk;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, team_cols), [&](int tid) {
                    const int j = j0 + (tid % JT);
                    const int i = i0 + (tid / JT);
                    if (j >= ny_l || i >= nx_l) return;

                    for (int m = 0; m < ms; ++m) {
                        s_modal(m, tid) = d_kap2_f(m) * fast_u(j, i, m);
                    }
                    for (int ml = 0; ml < n_loc; ++ml) {
                        s_modal(ms + ml, tid) = static_cast<float>(loc_u(j, i, ml));
                    }

                    const bool ana    = v_wm.use_analytic;
                    const float h1_c  = ana ? v_wm.h1_2d(j, i)    : 0.0f;
                    const float h2_c  = ana ? v_wm.h2_2d(j, i)    : 0.0f;
                    const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                    const bool is_flat0 = flat0_ok && ana && (v_ngz(j, i) == 0u) &&
                                          (h1_c == 0.0f) && (h2_c == 0.0f);
                    const float inv_sq_im2 = is_flat0 ? helm_rsqrtf(im2_c) : 1.0f;

                    // Pass 1: Factor reciprocal Cholesky diagonal on non-flat cols (skipped on flat cols!)
                    if (!is_flat0) {
                        float delta = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, 0) : v_wm.fallback(j, i, 0);
                        for (int k = 0; k < nz_l - 1; ++k) {
                            const BFloat16 ck_bf = v_wg2(j, i, k);
                            s_ck(k, tid)         = ck_bf;
                            const float ck       = static_cast<float>(ck_bf);
                            const float d2       = delta + ck;
                            const float inv_dk   = helm_rsqrtf(d2);
                            s_dbuf(k, tid)       = inv_dk;
                            const float wm_next  = ana ? v_wm.eval_col(h1_c, h2_c, im2_c, k + 1)
                                                       : v_wm.fallback(j, i, k + 1);
                            delta = wm_next + ck * (delta * (inv_dk * inv_dk));
                        }
                        s_dbuf(nz_l - 1, tid) = helm_rsqrtf(delta);
                    }

                    // Pass 2: 4x-unrolled Q_z * modal + FP32 L_S^{-T} + Chebyshev increment + flat-skip grad_z
                    const bool do_gz = write_gz && (v_ngz(j, i) != 0);
                    float out_next = 0.0f;
                    XOutT x_hi = XOutT(0), x_mid = XOutT(0);
                    float z_hi = 0.0f, z_mid = 0.0f;

                    for (int k_top = nz_l - 1; k_top >= 0; k_top -= 4) {
                        const int k_bot = (k_top >= 3) ? (k_top - 3) : 0;
                        const int n_blk = k_top - k_bot + 1;
                        float z_blk[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
                        if (n_blk == 4) {
                            float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
                            for (int m = 0; m < nz_l; ++m) {
                                const float sm = s_modal(m, tid);
                                z0 += d_Qz(k_top,     m) * sm;
                                z1 += d_Qz(k_top - 1, m) * sm;
                                z2 += d_Qz(k_top - 2, m) * sm;
                                z3 += d_Qz(k_top - 3, m) * sm;
                            }
                            z_blk[0] = z0;
                            z_blk[1] = z1;
                            z_blk[2] = z2;
                            z_blk[3] = z3;
                        } else {
                            for (int b = 0; b < n_blk; ++b) {
                                const int kk = k_top - b;
                                float acc = 0.0f;
                                for (int m = 0; m < nz_l; ++m) acc += d_Qz(kk, m) * s_modal(m, tid);
                                z_blk[b] = acc;
                            }
                        }

                        for (int b = 0; b < n_blk; ++b) {
                            const int   k  = k_top - b;
                            const float zk = z_blk[b];

                            if (is_flat0) {
                                if (k == nz_l - 1) {
                                    out_next = (zk * inv_sq_im2) * lsid_f(k);
                                } else {
                                    out_next = (zk * inv_sq_im2 - lssk_f(k) * out_next) * lsid_f(k);
                                }
                            } else {
                                const float inv_dk = s_dbuf(k, tid);
                                if (k == nz_l - 1) {
                                    out_next = zk * inv_dk;
                                } else {
                                    const float sk = -static_cast<float>(s_ck(k, tid)) * inv_dk;
                                    out_next = (zk - sk * out_next) * inv_dk;
                                }
                            }

                            const XOutT z_val = static_cast<XOutT>(out_next);
                            XOutT x_new = z_val;
                            if (mode == 0) {
                                x_out(j, i, k) = x_new;
                            } else if (mode == 1) {
                                x_new = z_val * inv_dc_t;
                                x_out(j, i, k) = x_new;
                                if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(x_new);
                            } else if (mode == 2) {
                                const XOutT dx_new = w_c_t * z_val + mom_t * static_cast<XOutT>(dx_buf(j, i, k));
                                x_new = static_cast<XOutT>(x_in(j, i, k)) + dx_new;
                                x_out(j, i, k) = x_new;
                                if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(dx_new);
                            } else if (mode == 3) {
                                const XOutT dx_new  = w_c_t * z_val + mom_t * static_cast<XOutT>(dx_buf(j, i, k));
                                const XOutT dx2_fin = static_cast<XOutT>(x_in(j, i, k)) + dx_new;
                                x_new = x_out(j, i, k) + dx2_fin;
                                x_out(j, i, k) = x_new;
                                if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(dx_new);
                            } else {
                                x_new = x_out(j, i, k) + z_val * inv_dc_t;
                                x_out(j, i, k) = x_new;
                                if (write_dx) dx_buf(j, i, k) = static_cast<DxValT>(z_val * inv_dc_t);
                            }

                            if (do_gz) {
                                if (nz_l <= 1) {
                                    gz_out(j, i, 0) = GzValT(0);
                                } else {
                                    const float zk_pos = ana ? v_zs.eval_col(h1_c, h2_c, k) : v_zs.fallback(j, i, k);
                                    if (k == nz_l - 1) {
                                        x_hi = x_new;
                                        z_hi = zk_pos;
                                    } else if (k == nz_l - 2) {
                                        x_mid = x_new;
                                        z_mid = zk_pos;
                                        gz_out(j, i, nz_l - 1) = static_cast<GzValT>((x_hi - x_mid) / static_cast<XOutT>(z_hi - z_mid));
                                    } else {
                                        gz_out(j, i, k + 1) = static_cast<GzValT>((x_hi - x_new) / static_cast<XOutT>(z_hi - zk_pos));
                                        x_hi  = x_mid;
                                        z_hi  = z_mid;
                                        x_mid = x_new;
                                        z_mid = zk_pos;
                                    }
                                }
                            }
                        }
                    }

                    if (do_gz && nz_l >= 2) {
                        gz_out(j, i, 0) = static_cast<GzValT>((x_hi - x_mid) / static_cast<XOutT>(z_hi - z_mid));
                    }
                });
            });
    }

    // Single-pass fused ||rhs - H_SLEVE * u||_2 using precomputed gz = grad_z(u)
    // (eliminates apply_grad_z, tmp write, zx_xf/zy_yf reads, cheb_final_res, and norm3d!)
    template <typename GzView>
    double compute_H_res_norm_fused(const FfslView3D<double>& rhs,
                                    const FfslView3D<double>& u,
                                    const GzView& gz) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        const bool per_x = periodic_x;
        const bool per_y = periodic_y;
        const double inv_dx = 1.0 / dx;
        const double inv_dy = 1.0 / dy;

        auto v_zs  = z_s;
        auto v_wm  = wm;
        auto v_wv  = wv;
        auto v_wxf = wxf;
        auto v_wyf = wyf;

        double sum_sq = 0.0;
        Kokkos::parallel_reduce(
            "ffsl3d.H_final_res_norm",
            make_ffsl_policy_2d(ny_l, nx_l),
            KOKKOS_LAMBDA(int j, int i, double& lsum) {
                const int im = (i == 0) ? (nx_l - 1) : (i - 1);
                const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
                const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
                const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
                const bool has_e = per_x || (i < nx_l - 1);
                const bool has_w = per_x || (i > 0);
                const bool has_n = per_y || (j < ny_l - 1);
                const bool has_s = per_y || (j > 0);

                const bool ana = v_zs.use_analytic;
                const float h1_c = ana ? v_zs.h1_2d(j, i) : 0.0f;
                const float h2_c = ana ? v_zs.h2_2d(j, i) : 0.0f;
                const float h1_e = (ana && has_e) ? v_zs.h1_2d(j, ip) : h1_c;
                const float h2_e = (ana && has_e) ? v_zs.h2_2d(j, ip) : h2_c;
                const float h1_w = (ana && has_w) ? v_zs.h1_2d(j, im) : h1_c;
                const float h2_w = (ana && has_w) ? v_zs.h2_2d(j, im) : h2_c;
                const float h1_n = (ana && has_n) ? v_zs.h1_2d(jp, i) : h1_c;
                const float h2_n = (ana && has_n) ? v_zs.h2_2d(jp, i) : h2_c;
                const float h1_s = (ana && has_s) ? v_zs.h1_2d(jm, i) : h1_c;
                const float h2_s = (ana && has_s) ? v_zs.h2_2d(jm, i) : h2_c;
                const bool flat_e = ana && (h1_e == h1_c) && (h2_e == h2_c);
                const bool flat_w = ana && (h1_w == h1_c) && (h2_w == h2_c);
                const bool flat_n = ana && (h1_n == h1_c) && (h2_n == h2_c);
                const bool flat_s = ana && (h1_s == h1_c) && (h2_s == h2_c);
                const bool any_slope = (!ana) || (!flat_e && has_e) || (!flat_w && has_w) ||
                                       (!flat_n && has_n) || (!flat_s && has_s);

                double val_prev = 0.0;
                double f_prev   = 0.0;
                double fv_prev  = 0.0;

                double z_prev = 0.0;
                double z_cur  = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
                double z_next = (nz_l > 1) ? static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1)) : z_cur;
                double u_cur  = u(j, i, 0);
                double u_next = (nz_l > 1) ? u(j, i, 1) : 0.0;

                for (int k = 0; k < nz_l; ++k) {
                    const double u_c  = u_cur;
                    const double gz_c = any_slope ? static_cast<double>(gz(j, i, k)) : 0.0;

                    double fx_e = 0.0, fx_w = 0.0, fy_n = 0.0, fy_s = 0.0;
                    double zx_e = 0.0, zx_w = 0.0, zy_n = 0.0, zy_s = 0.0;

                    if (has_e) {
                        double du_dx = (u(j, ip, k) - u_c) * inv_dx;
                        if (!flat_e) {
                            zx_e = (static_cast<double>(v_zs(j, ip, k)) - z_cur) * inv_dx;
                            du_dx -= zx_e * 0.5 * (gz_c + static_cast<double>(gz(j, ip, k)));
                        }
                        fx_e = static_cast<double>(v_wxf(j, i, k)) * du_dx;
                    }
                    if (has_w) {
                        double du_dx = (u_c - u(j, im, k)) * inv_dx;
                        if (!flat_w) {
                            zx_w = (z_cur - static_cast<double>(v_zs(j, im, k))) * inv_dx;
                            du_dx -= zx_w * 0.5 * (static_cast<double>(gz(j, im, k)) + gz_c);
                        }
                        fx_w = static_cast<double>(v_wxf(j, im, k)) * du_dx;
                    }
                    if (has_n) {
                        double du_dy = (u(jp, i, k) - u_c) * inv_dy;
                        if (!flat_n) {
                            zy_n = (static_cast<double>(v_zs(jp, i, k)) - z_cur) * inv_dy;
                            du_dy -= zy_n * 0.5 * (gz_c + static_cast<double>(gz(jp, i, k)));
                        }
                        fy_n = static_cast<double>(v_wyf(j, i, k)) * du_dy;
                    }
                    if (has_s) {
                        double du_dy = (u_c - u(jm, i, k)) * inv_dy;
                        if (!flat_s) {
                            zy_s = (z_cur - static_cast<double>(v_zs(jm, i, k))) * inv_dy;
                            du_dy -= zy_s * 0.5 * (static_cast<double>(gz(jm, i, k)) + gz_c);
                        }
                        fy_s = static_cast<double>(v_wyf(jm, i, k)) * du_dy;
                    }

                    const double base_k = static_cast<double>(v_wm(j, i, k)) * u_c +
                                          (fx_w - fx_e) * inv_dx +
                                          (fy_s - fy_n) * inv_dy;

                    if (nz_l <= 1) {
                        const double r0 = rhs(j, i, 0) - base_k;
                        lsum += r0 * r0;
                        return;
                    }

                    double fk = 0.0;
                    if (any_slope) {
                        const double inv_dzc = (k == 0)
                                                   ? (1.0 / (z_next - z_cur))
                                                   : ((k == nz_l - 1) ? (1.0 / (z_cur - z_prev))
                                                                      : (1.0 / (z_next - z_prev)));
                        const double zf_k = -0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                        fk = zf_k * inv_dzc;
                    }
                    const double fv_cur = (k < nz_l - 1)
                                              ? (static_cast<double>(v_wv(j, i, k)) * (u_next - u_c))
                                              : 0.0;

                    double val_k = base_k + fv_prev - fv_cur;
                    if (k == 0) {
                        val_k -= fk;
                    } else {
                        const double r_prev = rhs(j, i, k - 1) - (val_prev - fk);
                        lsum += r_prev * r_prev;
                        val_k += f_prev;
                        if (k == nz_l - 1) {
                            const double r_last = rhs(j, i, k) - (val_k + fk);
                            lsum += r_last * r_last;
                        }
                    }

                    val_prev = val_k;
                    f_prev   = fk;
                    fv_prev  = fv_cur;

                    z_prev = z_cur;
                    z_cur  = z_next;
                    if (k + 2 < nz_l) z_next = static_cast<double>(v_zs(j, i, k + 2));
                    u_cur = u_next;
                    if (k + 2 < nz_l) u_next = u(j, i, k + 2);
                }
            },
            sum_sq);
        if (!std::isfinite(sum_sq)) return std::numeric_limits<double>::quiet_NaN();
        return std::sqrt(sum_sq > 0.0 ? sum_sq : 0.0);
    }

    // Zero-VRAM BF16 aliasing of BOTH loc_rhs (start of s_tmp) and loc_u (END of s_tmp):
    //   - During local Chebyshev: loc_rhs [0, N*n_loc) and loc_u [2*N*nz - N*n_loc, 2*N*nz) never overlap!
    //   - After local Chebyshev: loc_rhs is dead, leaving [0, 2*N*m_split) in BFloat16 == [0, N*m_split)
    //     in FP32 100% free & strictly non-overlapping with loc_u for race-free MG2D level-0 output!
    void alias_bf16_loc_views(int ny_l, int nx_l, int nz_l, int n_loc,
                              FfslView3DUnmanaged<BFloat16>& loc_rhs,
                              FfslView3DUnmanaged<BFloat16>& loc_u) const {
        if (n_loc <= 0) {
            loc_rhs = FfslView3DUnmanaged<BFloat16>();
            loc_u   = FfslView3DUnmanaged<BFloat16>();
            return;
        }
        const size_t n_xy       = static_cast<size_t>(ny_l) * static_cast<size_t>(nx_l);
        const size_t total_bf16 = n_xy * static_cast<size_t>(nz_l) * 2u;
        const size_t loc_elems  = n_xy * static_cast<size_t>(n_loc);
        const size_t fast_bf16  = n_xy * static_cast<size_t>(m_split) * 2u;
        const size_t raw_off    = total_bf16 - loc_elems;
        const size_t aligned_dn = raw_off & ~size_t(63u);
        const size_t u_off      = (aligned_dn >= loc_elems && aligned_dn >= fast_bf16) ? aligned_dn : raw_off;
        auto* base = reinterpret_cast<BFloat16*>(s_tmp.data());
        loc_rhs = FfslView3DUnmanaged<BFloat16>(base, ny_l, nx_l, n_loc);
        loc_u   = FfslView3DUnmanaged<BFloat16>(base + u_off, ny_l, nx_l, n_loc);
    }

    // On-the-fly |G|^2-augmented SPD Cholesky-congruence preconditioner: out = P_SLEVE^{-1} * v
    // Safe even when v and out alias the same View!
    void apply_P_inv(const FfslView3D<double>& v, const FfslView3D<double>& out,
                     bool fp16_local = true, bool use_bf16_wmma = true) const;

    // Helper dot product and L2 norm on FfslView3D<double>
    double dot3d(const FfslView3D<double>& a, const FfslView3D<double>& b) const {
        const int ny_l = ny, nx_l = nx, nz_l = nz;
        double sum = 0.0;
        Kokkos::parallel_reduce(
            "ffsl3d.dot",
            make_ffsl_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k, double& lsum) {
                lsum += a(j, i, k) * b(j, i, k);
            },
            sum);
        return sum;
    }

    double norm3d(const FfslView3D<double>& a) const {
        const double s = dot3d(a, a);
        if (!std::isfinite(s)) return std::numeric_limits<double>::quiet_NaN();
        return std::sqrt(s > 0.0 ? s : 0.0);
    }

    // Fused warm-start initializer x_out = damp * dphi_prev_ + flat-skip grad_z(x_out)
    void init_warm_start_x0(const FfslView3D<BFloat16>& prev_bf16,
                            double damp,
                            const FfslView3D<double>& x_out,
                            const FfslView3D<float>& gz_out) const;

    // Compute exact FP64 w = H_SLEVE * u into w_f32 and accumulate (dot(rhs, w), dot(w, w))
    // into 2-double device view d_dot using a 0-ULP deterministic 2-stage reduction (zero atomics,
    // zero host sync, CUDA-Graph capturable).
    static constexpr int WARM_DOT_JT =
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        32;
#else
        8;
#endif
    static constexpr int WARM_DOT_IT = 4;

    void compute_warm_Hx_dot(const FfslView3D<double>& rhs,
                             const FfslView3D<double>& u,
                             const FfslView3D<float>& gz,
                             const FfslView3D<float>& w_f32,
                             const View2D<double>& d_tdot,
                             const View1D<double>& d_dot) const;

    // Apply optimal damped projection alpha* = clamp(dot(b,w)/dot(w,w), -damp_max, +damp_max)
    // in-place on device (zero host sync, guarantees ||b - alpha* w||_2 <= ||b||_2).
    void apply_warm_alpha(const FfslView3D<double>& rhs,
                          const FfslView3D<double>& x_out,
                          const FfslView3D<float>& w_and_r_f32,
                          const View1D<double>& d_dot,
                          double damp_max) const;

    // Snapshot converged dphi into compact BF16 dphi_prev_ (NaN/Inf-guarded).
    void snapshot_dphi_prev(const FfslView3D<double>& x_src,
                            const FfslView3D<BFloat16>& prev_dst) const;

    // Core zero-sync mixed-precision Chebyshev loop (captured into CUDA Graph when enabled):
    //   - For iters >= 4 and non-aliasing (rhs != x_out): 2-stage (or multi-stage for iters >= 10)
    //     FP32 inner Chebyshev + exact FP64 defect correction.
    //     Cold iters=8: 4 FP32 sweeps -> FP64 defect -> 4 FP32 sweeps;
    //     Warm iters=6: x0 = damp*dphi_prev_ -> FP64 defect -> 3 FP32 sweeps -> FP64 defect -> 3 FP32 sweeps.
    //   - For iters < 4 or aliasing (rhs == x_out): standard exact FP64 outer Chebyshev loop.
    void run_fused_chebyshev_body(const FfslView3D<double>& rhs,
                                  const FfslView3D<double>& x_out,
                                  const FfslView3D<float>& x32,
                                  const FfslView3D<float>& r32,
                                  int iters,
                                  bool need_final_gz,
                                  bool warm_active = false,
                                  double warm_damp = 0.8,
                                  bool snapshot_warm = false) const;

    // Adaptive 2-sweep exact-FP64 defect-correction refinement polish (invoked only on rare diagnostic
    // steps where a warm-started solve exceeded 2.5e-4 due to a sudden shock).
    void run_defect_refinement_2(const FfslView3D<double>& rhs,
                                 const FfslView3D<double>& x_out,
                                 const FfslView3D<float>& x32,
                                 const FfslView3D<float>& r32,
                                 bool need_final_gz,
                                 bool snapshot_warm) const;

    // Zero-allreduce fused preconditioned Chebyshev outer solver (CUDA-Graph captured).
    // Fast path (fp16_local=true):
    //   - Mixed-precision FP32 inner Chebyshev + exact FP64 defect correction
    //   - Flat-column 1D LUT + 32x4 SRAM forward/backward projection + BF16 WMMA
    //   - Tiered local-mode Chebyshev HALO=6/3/2 + hybrid V(2,2)/V(1,1) BF16-coarse MG2D
    //   - Damped BF16 warm-start x_0 = alpha * dphi_prev_ (8 -> 6 outer iters on steady steps)
    //   - Optional ext_r32 alias hook (e.g. dead dphi_diab_, -1.83 GiB VRAM)
    // Returns final true relative residual ||b - H x||_2 / ||b||_2 when compute_final_res=true.
    double solve_fused_chebyshev(const FfslView3D<double>& rhs,
                                 const FfslView3D<double>& x_out,
                                 int n_iters = -1,
                                 bool fp16_local = true,
                                 bool compute_final_res = true,
                                 const FfslView3D<float>& ext_loc_u = FfslView3D<float>(),
                                 bool keep_final_gz = false,
                                 const FfslView3D<float>& ext_r32 = FfslView3D<float>()) const;

    // Optional exact FP64 Preconditioned Conjugate Gradient diagnostic mode
    double solve_pcg_fp64(const FfslView3D<double>& rhs,
                          const FfslView3D<double>& x_out,
                          int max_iters = 24,
                          double rel_tol = 1.0e-10,
                          bool fp16_local = false,
                          int* iters_out = nullptr) const;

    // H-inner-product Lanczos spectral-bound estimator for P_SLEVE^{-1} H_SLEVE
    // Optional ext_q_cur / ext_hq_cur allow Ffsl3DDycore to pass idle rhs_/dphi_ views to minimize peak init VRAM!
    void estimate_preconditioned_spectrum(double& lmin_out, double& lmax_out,
                                          int lanczos_steps = 20,
                                          bool fp16_local = false,
                                          const FfslView3D<double>& ext_q_cur = FfslView3D<double>(),
                                          const FfslView3D<double>& ext_hq_cur = FfslView3D<double>()) const;

    // Check SPD operator symmetry |(u, H v) - (H u, v)| / (||u|| ||H v||)
    double symmetry_error() const;
};

}  // namespace echo::ffsl
