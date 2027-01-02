#pragma once

#include "io/real_case_io.hpp"
#include "io/real_case_io_internal.hpp"
#include "io/abi_radiance_op.hpp"
#include "io/dual_res_envar.hpp"
#include "io/satellite_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace echo::io::det3dvar {

using echo::io::detail::calc_qsat_eff_dev;
using echo::io::detail::oi_compute_zpbl_eff;
using echo::io::detail::oi_most_wind_scale;

inline Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>
make_policy_2d(int n0, int n1) {
    return Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
        {0, 0}, {n0, n1});
}

constexpr int MAX_NZ_VAR = 128;

struct VarObsItem {
    int type = 0;
    int i0 = 0, i1 = 0, j0 = 0, j1 = 0, k0 = 0, k1 = 0;
    int i_sfc = 0, j_sfc = 0;
    int abi_idx = -1;
    int abi_ch  = -1;
    int mw_ch   = -1;
    int obs_4d_idx = -1;
    double wx = 0.0, wy = 0.0, wz = 0.0;
    double innov = 0.0;
    double inv_r = 1.0;
    double inv_sig = 1.0;
    double c_tskin = 0.0;
    double vbc_w   = 1.0;
    double c_pi[4]     = {0.0, 0.0, 0.0, 0.0};
    double c_thv[4]    = {0.0, 0.0, 0.0, 0.0};
    double t3d_pi[8]   = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double t3d_th[8]   = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double abi_pred[4] = {0.0, 0.0, 0.0, 0.0};
};

// Exact 1D discrete variance normalization for P implicit passes of (I + L_w)^-1

// Packed control (ps + 4x3D [th,qv,u,v] on synoptic grid + 4x2D [t2,q2,u10,v10] on native grid)
struct VarCtrl {
    View2D<double> ps;
    View4D<double> f3;   // (4, nz, ny_s, nx_s): 0=th, 1=qv, 2=u, 3=v
    View3D<double> sfc;  // (4, ny, nx):         0=t2, 1=q2, 2=u10, 3=v10

    VarCtrl() = default;
    VarCtrl(const char* tag, int nz, int ny_s, int nx_s, int ny, int nx)
        : ps(std::string(tag) + ".ps", ny_s, nx_s),
          f3(std::string(tag) + ".f3", 4, nz, ny_s, nx_s),
          sfc(std::string(tag) + ".sfc", 4, ny, nx) {}
};

// Packed physical increment (5x3D [pi,th,qv,u,v] on synoptic grid + 4x2D [t2,q2,u10,v10] on native grid)
struct VarPhys {
    View4D<double> f3;   // (5, nz, ny_s, nx_s): 0=pi, 1=th, 2=qv, 3=u, 4=v
    View3D<double> sfc;  // (4, ny, nx):         0=t2, 1=q2, 2=u10, 3=v10

    VarPhys() = default;
    VarPhys(const char* tag, int nz, int ny_s, int nx_s, int ny, int nx)
        : f3(std::string(tag) + ".f3", 5, nz, ny_s, nx_s),
          sfc(std::string(tag) + ".sfc", 4, ny, nx) {}
};

struct VarAux {
    int nz = 0, nz_full = 0, ny = 0, nx = 0, ng = 0;
    int ny_s = 0, nx_s = 0, stride_syn = 1;
    int n_passes = 2;
    bool pass2_meso_mode = false;
    bool enable_stability_lz = false;
    double dx = 2000.0, dy = 2000.0, dx_s = 2000.0, dy_s = 2000.0;
    double beta_syn_x = 0.0, beta_syn_y = 0.0, beta_sfc_x = 0.0, beta_sfc_y = 0.0;
    double lz2_d = 0.0, lz2_wind_d = 0.0;
    double scale_ps = 1.0, scale_f3[4] = {1.0, 1.0, 1.0, 1.0}, scale_sfc[4] = {1.0, 1.0, 1.0, 1.0};

    View3D<double> a_th, a_qv, h_hyd, c_geo; // (nz, ny_s, nx_s); c_geo skipped in pass2_meso_mode
    View3D<double> rho_dz;                   // (nz, ny_s, nx_s) exact rho_bar * dz_s for H_IPW / H_IPW^T (skipped in pass2_meso_mode)
    View3D<double> w_m0;                     // (nz, ny_s, nx_s) normalized Helmholtz Mode-0 weight (rho_bar*thv_bar^2*dz_s)/sum
    View1D<double> qv_z_scale;               // (nz) Clausius-Clapeyron qsat(z)/qsat(0) moisture error profile
    View1D<double> norm_syn_z;               // (nz) exact per-level 1/sqrt(diag(L_z)_k) for th/qv
    View1D<double> norm_syn_z_wind;          // (nz) exact per-level 1/sqrt(diag(L_z)_k) for u/v
    View3D<float>  wz_3d;                    // (nz-1, ny_s, nx_s) optional stability-aware vertical conductances (FP32)
    View3D<float>  norm_z_3d;                // (nz, ny_s, nx_s) optional exact per-node stability-aware diag norm (FP32)
    View1D<int>    is_near_sfc_k;            // (nz) 1 for near-surface levels (z_agl <= 1000 m), 0 aloft
    // Read-only 2D terrain- & coastline-aware Thomas factors + per-cell 1D marginal norms
    View2D<double> cx_syn, cy_syn;                 // Aloft terrain-damped edge conductances
    View2D<double> cp_syn_x, id_syn_x;             // Aloft precomputed Thomas along X
    View2D<double> cp_syn_y, id_syn_y;             // Aloft precomputed Thomas along Y
    View2D<double> norm_syn_x, norm_syn_y;         // Aloft exact 1D marginal norms along X & Y
    View2D<double> cx_syn_sfc, cy_syn_sfc;         // Near-surface terrain-damped + coast-blocked conductances
    View2D<double> cp_syn_x_sfc, id_syn_x_sfc;     // Near-surface precomputed Thomas along X
    View2D<double> cp_syn_y_sfc, id_syn_y_sfc;     // Near-surface precomputed Thomas along Y
    View2D<double> norm_syn_x_sfc, norm_syn_y_sfc; // Near-surface exact 1D marginal norms along X & Y
    View2D<double> cx_sfc, cy_sfc;                 // Native 2D mask-aware & terrain-damped surface conductances
    View2D<double> cp_sfc_x, id_sfc_x;             // Native 2D surface precomputed Thomas along X
    View2D<double> cp_sfc_y, id_sfc_y;             // Native 2D surface precomputed Thomas along Y
    View2D<double> cx_sfc_T, cp_sfc_x_T, id_sfc_x_T; // Transposed (nx, ny) X-factors for coalesced GPU smooth_sfc
    View2D<double> norm_sfc_2d;                    // Native 2D surface Joint-2D interleaved marginal norm D_2D
    View3D<double> sfc_T;                          // Reusable (4, nx, ny) transpose workspace (freed with VarAux)
    View2D<int>    lm_syn;                         // (ny_s, nx_s) 1=land (lm>=0.5), 0=water (lm<0.5) for masked prolongation
    View2D<double> q2m_scale;                      // (ny, nx) Clausius-Clapeyron 0.22*qsat(T2m)/bg_sigma_q2m diagonal weight
    View3D<double> sfc_obs_cov;                    // (2, ny, nx) local T2m/Q2m station coverage [0, 1] for PBL synoptic taper
    View2D<double> abi_j_pi, abi_j_th, abi_j_qv;   // (n_abi, nz) exact GOES ABI column Jacobians
};

// Ensemble control variable (v_e3d, v_esfc) & auxiliary data for Hybrid 3DEnVar / 4DEnVar:
//   U_e v_e = sum_{m=0}^{ne-1} x'_m o (L^{1/2} v_{e,m})
struct VarEnsCtrl {
    View4D<double> a3;   // (ne, nz, ny_s, nx_s)
    View3D<double> asfc; // (ne, ny, nx)

    VarEnsCtrl() = default;
    VarEnsCtrl(const char* tag, int ne, int nz, int ny_s, int nx_s, int ny, int nx)
        : a3(std::string(tag) + ".a3", ne, nz, ny_s, nx_s),
          asfc(std::string(tag) + ".asfc", ne, ny, nx) {}
};

struct VarEnsAux {
    int ne = 0;
    int nz = 0, ny = 0, nx = 0, ng = 0;
    int ny_s = 0, nx_s = 0;
    int n_passes = 2;
    double beta_ens_x = 0.0, beta_ens_y = 0.0, beta_sfc_x = 0.0, beta_sfc_y = 0.0, lz2_ens = 0.0;
    double scale_3d = 1.0, scale_sfc = 1.0;

    View4D<double> xp_3d;   // (ne * 5, nz, ny_s, nx_s): [m*5 + (0=pi,1=th,2=qv,3=u,4=v)]
    View3D<double> xp_sfc;  // (ne * 4, ny, nx):         [m*4 + (0=t2,1=q2,2=u10,3=v10)]
    View1D<double> cp_x, id_x, cp_y, id_y;
    View2D<double> cx_sfc, cy_sfc;
    View2D<double> cp_sfc_x, id_sfc_x, cp_sfc_y, id_sfc_y;
    View2D<double> norm_sfc_2d;
    View2D<double> yb_4d_pert; // (n_obs, ne) normalized 4D trajectory obs perturbations
    View2D<double> col_loc_w;  // (n_obs, nz) normalized vertical WF localization weights for column/radiance obs
    bool has_4d = false;
};


ECHO_INLINE int syn_to_fine_idx(int idx_s, int n_fine, int n_syn) {
    if (n_syn <= 1 || n_fine <= 1) return 0;
    const double pos = (static_cast<double>(idx_s) + 0.5) *
                       (static_cast<double>(n_fine) / static_cast<double>(n_syn)) - 0.5;
    return Kokkos::max(0, Kokkos::min(n_fine - 1, static_cast<int>(Kokkos::floor(pos + 0.5))));
}

ECHO_INLINE double sample_syn_2d(const View4D<double>& f, int comp, int k,
                                 double x_m, double y_m, int ny_s, int nx_s,
                                 double dx_s, double dy_s) {
    const double fi = x_m / dx_s - 0.5;
    const double fj = (ny_s > 1) ? (y_m / dy_s - 0.5) : 0.0;
    const int i0 = Kokkos::max(0, Kokkos::min(nx_s - 1, static_cast<int>(Kokkos::floor(fi))));
    const int i1 = Kokkos::min(nx_s - 1, i0 + 1);
    const double wx = Kokkos::max(0.0, Kokkos::min(1.0, fi - static_cast<double>(i0)));
    const int j0 = Kokkos::max(0, Kokkos::min(ny_s - 1, static_cast<int>(Kokkos::floor(fj))));
    const int j1 = Kokkos::min(ny_s - 1, j0 + 1);
    const double wy = (ny_s > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fj - static_cast<double>(j0))) : 0.0;
    return (1.0 - wy) * ((1.0 - wx) * f(comp, k, j0, i0) + wx * f(comp, k, j0, i1)) +
           wy * ((1.0 - wx) * f(comp, k, j1, i0) + wx * f(comp, k, j1, i1));
}

// A3a: Mask-gated 8 km -> 2 km synoptic bilinear prolongation below 1000 m AGL
// (smoothly blending to unmasked synoptic prolongation across 1000..1500 m AGL, with unmasked
// fallback only when all 4 surrounding synoptic corners have opposite land/water mask).
// Eliminates 8 km land-corner bleed onto 2 km coastal/bay/harbor water cells!
ECHO_INLINE double sample_syn_2d_masked(const View4D<double>& f, int comp, int k,
                                        double x_m, double y_m, int ny_s, int nx_s,
                                        double dx_s, double dy_s,
                                        const View2D<int>& lm_syn, int target_is_land,
                                        double z_agl, bool coast_block) {
    const double val_raw = sample_syn_2d(f, comp, k, x_m, y_m, ny_s, nx_s, dx_s, dy_s);
    if (!coast_block || z_agl >= 1500.0 ||
        lm_syn.extent_int(0) != ny_s || lm_syn.extent_int(1) != nx_s) {
        return val_raw;
    }
    const double fi = x_m / dx_s - 0.5;
    const double fj = (ny_s > 1) ? (y_m / dy_s - 0.5) : 0.0;
    const int i0 = Kokkos::max(0, Kokkos::min(nx_s - 1, static_cast<int>(Kokkos::floor(fi))));
    const int i1 = Kokkos::min(nx_s - 1, i0 + 1);
    const double wx = Kokkos::max(0.0, Kokkos::min(1.0, fi - static_cast<double>(i0)));
    const int j0 = Kokkos::max(0, Kokkos::min(ny_s - 1, static_cast<int>(Kokkos::floor(fj))));
    const int j1 = Kokkos::min(ny_s - 1, j0 + 1);
    const double wy = (ny_s > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fj - static_cast<double>(j0))) : 0.0;

    const double w00 = (1.0 - wy) * (1.0 - wx) * ((lm_syn(j0, i0) == target_is_land) ? 1.0 : 0.0);
    const double w01 = (1.0 - wy) * wx         * ((lm_syn(j0, i1) == target_is_land) ? 1.0 : 0.0);
    const double w10 = wy         * (1.0 - wx) * ((lm_syn(j1, i0) == target_is_land) ? 1.0 : 0.0);
    const double w11 = wy         * wx         * ((lm_syn(j1, i1) == target_is_land) ? 1.0 : 0.0);
    const double w_sum = w00 + w01 + w10 + w11;
    if (w_sum <= 1.0e-12) {
        return val_raw;
    }
    const double val_masked = (w00 * f(comp, k, j0, i0) + w01 * f(comp, k, j0, i1) +
                               w10 * f(comp, k, j1, i0) + w11 * f(comp, k, j1, i1)) / w_sum;
    if (z_agl <= 1000.0) {
        return val_masked;
    }
    const double tb = Kokkos::max(0.0, Kokkos::min(1.0, (z_agl - 1000.0) / 500.0));
    const double wb = tb * tb * (3.0 - 2.0 * tb);
    return (1.0 - wb) * val_masked + wb * val_raw;
}

// Overlap-free PBL residual between mask-isolated surface increment `t` and synoptic k=0 increment `s`:
// removes only same-sign overlap so co-located obs never double-count and distant tails never cancel `s`.
ECHO_INLINE double pbl_overlap_resid(double t, double s) {
    const double ov = (t * s > 0.0) ? ((t > 0.0) ? Kokkos::min(t, s) : Kokkos::max(t, s)) : 0.0;
    return t - ov;
}

// Precompute spatially varying Clausius-Clapeyron Q2m prior std scaling
// q2m_scale(j, i) = clamp(0.22 * qsat(T2m_bg, Psfc_bg) / bg_sigma_q2m, 0.20, 1.0) in [0.20, 1.0].

// Host-side 40-element VarBC vector: [0..15] = 4 ABI channels x 4 predictors,
// [16..39] = 6 MW channels x 4 predictors (NOT passed to Kokkos::parallel_reduce -> 0 B SMEM!)
struct VarBCVec40 {
    double v[40] = {};
};

struct VarBCOp {
    static constexpr int kSize = 40;
    bool active = false;
    double bg_std[kSize] = {};
    View1D<double> d_pt_y; // (40) atomic_add adjoint accumulator on ExecSpace
    View1D<double> d_db;   // (40) forward bias-increment buffer on ExecSpace
};


// Background covariance, balance, ensemble localization, and VarBC operators (var3d_background.cpp)
double compute_1d_norm_weights(const std::vector<double>& w_edge, int n_passes);
int resolve_syn_stride(const Grid& grid, const Balanced3DVarConfig& cfg);
int resolve_nz_active(const Grid& grid, const Balanced3DVarConfig& cfg);
void compute_q2m_prior_scale_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                                 double bg_sigma_q2m, View2D<double>& out_scale);
void build_var_aux(const Grid& grid, const ReferenceState& ref, const State& state,
                   const Balanced3DVarConfig& cfg, VarAux& aux,
                   const View2D<double>* precomputed_q2m_scale = nullptr);
void smooth_ps_inplace(const View2D<double>& ps, const VarAux& aux, bool reverse_axes);
void smooth_sfc_masked_inplace(const View3D<double>& sfc, const VarAux& aux, bool reverse_axes);
void scale_ctrl_inplace(VarCtrl& w, const VarAux& aux);
void apply_B_half_inplace(const VarAux& aux, const Grid& grid, VarCtrl& w);
void apply_B_half_adj_inplace(const VarAux& aux, const Grid& grid, VarCtrl& w);
void apply_K_hyd_f5_inplace(const VarAux& aux, const View4D<double>& f5);
void apply_K_hyd_f5_adj_inplace(const VarAux& aux, const View4D<double>& g5);
void apply_K_bal(const VarAux& aux, const VarCtrl& w, VarPhys& dx);
void apply_K_bal_adj(const VarAux& aux, VarPhys& g, VarCtrl& w_adj);
void apply_H(int n_obs, const View1D<VarObsItem>& d_obs, const VarAux& aux,
             const VarPhys& dx, const View1D<double>& y_out);
void apply_H_adj(int n_obs, const View1D<VarObsItem>& d_obs, const VarAux& aux,
                 const View1D<double>& y_in, VarPhys& g_out);
void build_ens_aux(const Grid& grid, const State& ens_src, const VarAux& aux,
                   const Balanced3DVarConfig& cfg, VarEnsAux& eaux);
void scale_ens_ctrl_inplace(VarEnsCtrl& ve, const VarEnsAux& eaux);
void apply_L_half_inplace(const VarEnsAux& eaux, const Grid& grid, VarEnsCtrl& ve);
void apply_L_half_adj_inplace(const VarEnsAux& eaux, const Grid& grid, VarEnsCtrl& ve);
void apply_U_ens_from_alpha(const VarEnsAux& eaux, const VarEnsCtrl& alpha,
                            VarPhys& dx, double scale_fac, bool accumulate);
void apply_U_ens_adj(const VarEnsAux& eaux, const Grid& grid, const VarPhys& g, VarEnsCtrl& ve_out);
void apply_H4D_from_alpha(int n_obs, const View1D<VarObsItem>& d_obs, const VarEnsAux& eaux,
                          const VarEnsCtrl& alpha, const View1D<double>& y_out);
void apply_H4D_U_ens_adj(int n_obs, const View1D<VarObsItem>& d_obs, const VarEnsAux& eaux,
                         const Grid& grid, const View1D<double>& y_in, VarEnsCtrl& ve_out);
double dot_ens_ctrl(const VarEnsCtrl& a, const VarEnsCtrl& b);
void add_varbc_term(int n_obs, const View1D<VarObsItem>& d_obs, const VarBCOp& vbc,
                    const View1D<double>& y_r, const View1D<double>& y_acc,
                    VarBCVec40* v_beta_out = nullptr, VarBCVec40* dbeta_out = nullptr);
double dot_ctrl_weighted(const VarCtrl& a, const VarCtrl& b, double w_syn, double w_sfc);
double dot_ctrl(const VarCtrl& a, const VarCtrl& b);
double dot_phys(const VarPhys& a, const VarPhys& b);

// Forward observation evaluators & state increment application (var3d_obs_ops.cpp)
void eval_3dvar_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                        const Balanced3DVarConfig& cfg, int nz_act, int ny_s, int nx_s, double dx_s, double dy_s,
                        const View1D<da::Observation>& d_in, int n_in,
                        const View1D<VarObsItem>& d_out, const View1D<int>& d_status);
void eval_abi_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                      const View1D<da::Observation>& d_in,
                      const View1D<int>& d_abi_orig_idx,
                      int n_abi_cand,
                      const VarBCState& vbc_bg,
                      bool do_varbc,
                      bool has_fgat_traj,
                      const View1D<VarObsItem>& d_out,
                      const View1D<int>& d_status,
                      const View2D<double>& d_jpi,
                      const View2D<double>& d_jth,
                      const View2D<double>& d_jqv);
void eval_gpsro_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                        const View1D<da::Observation>& d_in,
                        const View1D<int>& d_ro_orig_idx,
                        int n_ro_cand,
                        const View1D<VarObsItem>& d_out,
                        const View1D<int>& d_status,
                        const View2D<double>& d_jpi,
                        const View2D<double>& d_jth,
                        const View2D<double>& d_jqv);
void eval_mw_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                     const View1D<da::Observation>& d_in,
                     const View1D<int>& d_mw_orig_idx,
                     int n_mw_cand,
                     const VarBCState& vbc_bg,
                     bool do_varbc,
                     const View1D<VarObsItem>& d_out,
                     const View1D<int>& d_status,
                     const View2D<double>& d_jpi,
                     const View2D<double>& d_jth,
                     const View2D<double>& d_jqv);
void re_eval_accepted_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                              const VarAux& aux, const VarPhys& dx_cur,
                              const View1D<da::Observation>& d_in_acc,
                              const View1D<VarObsItem>& d_obs,
                              int n_obs);
void re_eval_accepted_abi_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                              const VarPhys& dx_cur,
                              const View1D<da::Observation>& d_in_acc,
                              const View1D<int>& d_abi_acc_idx,
                              int n_abi,
                              const View1D<VarObsItem>& d_obs,
                              const View2D<double>& d_jpi,
                              const View2D<double>& d_jth,
                              const View2D<double>& d_jqv);
void re_eval_accepted_gpsro_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                                const VarPhys& dx_cur,
                                const View1D<da::Observation>& d_in_acc,
                                const View1D<int>& d_ro_acc_idx,
                                int n_ro,
                                const View1D<VarObsItem>& d_obs,
                                const View2D<double>& d_jpi,
                                const View2D<double>& d_jth,
                                const View2D<double>& d_jqv);
void re_eval_accepted_mw_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                             const VarPhys& dx_cur,
                             const View1D<da::Observation>& d_in_acc,
                             const View1D<int>& d_mw_acc_idx,
                             int n_mw,
                             const View1D<VarObsItem>& d_obs,
                             const View2D<double>& d_jpi,
                             const View2D<double>& d_jth,
                             const View2D<double>& d_jqv);
void apply_3dvar_increments_gpu(const Grid& grid, const ReferenceState& ref, const VarAux& aux,
                                const VarPhys& dx, bool has_syn, bool has_sfc, State& state,
                                bool wind_inc_member0_only = false, bool taper_syn_wind = true,
                                bool coast_block = true, bool taper_syn_pbl = false);

}  // namespace echo::io::det3dvar
