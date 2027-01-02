#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "dynamics/ffsl/ffsl_duhamel.hpp"
#include "dynamics/ffsl/ffsl_helmholtz_3d.hpp"
#include "dynamics/ffsl/ffsl_mpi.hpp"
#include "dynamics/ffsl/ffsl_qdeim.hpp"
#include "dynamics/ffsl/ffsl_tucker.hpp"
#include "dynamics/ffsl/ffsl_types.hpp"
#include "ensemble/stochastic.hpp"

#include <memory>
#include <vector>

namespace echo::ffsl {

// Per-step diagnostic & compression audit metrics returned by Ffsl3DDycore
struct FfslStepStats {
    double helm_rel_res       = 0.0;
    double max_helm_rel_res   = 0.0;
    int    helm_iters         = 0;

    // 3-slab Tucker + RH/flux guard + Q-DEIM statistics
    double active_3d_col_frac = 1.0;
    double pct_calm_slabs     = 0.0;
    double pct_front_slabs    = 0.0;
    double pct_raw_slabs      = 0.0;
    double qdeim_rad_col_frac = 1.0;

    // Wet-cell stream-compacted 2M P3 statistics
    double wet_p3_cell_frac   = 0.0;
    double wet_p3_col_frac    = 0.0;

    // Conservation & timing diagnostics
    double dry_mass_total     = 0.0;
    double dry_mass_rel_drift = 0.0;
    double water_mass_total   = 0.0;
    double precip_mass_total  = 0.0;
    double water_rel_drift    = 0.0;
    double step_wall_ms       = 0.0;

    FfslCompressionStats comp_stats;
};

// Complete 3D Non-Hydrostatic ECHO FFSL Dynamical Core
//   - Interoperates natively with ECHO's Grid, ReferenceState, ModelConfig, SurfaceState, and State
//   - Ensemble-ready (n_ens >= 1)
//   - Uniform timestep dt = 15-60 s with zero acoustic substeps (off-centered Crank-Nicolson +
//     exact-adjoint 3D SLEVE Helmholtz solved via zero-Allreduce Fused Preconditioned Chebyshev)
//   - Conservative 3D Strang-split FFSL for dry air mass, momentum, and tracers (with automatic
//     Duhamel/FFSL regime selection and strict hydrometeor positivity)
//   - Decoupled 2D horizontal Smagorinsky (WRF km_opt=4) + 6th-order monotonic filter
//   - Full 4-physics coupling: 100% 2 km MOST surface + MYNN/EDMF TKE PBL + Q-DEIM clear-sky
//     Delta-Eddington radiation + persistent-thread wet-cell stream-compacted 2M P3 + diabatic d(pi')
class Ffsl3DDycore {
public:
    Ffsl3DDycore(const Grid& grid, const ReferenceState& ref,
                 const ModelConfig& mcfg, const FfslSettings& gcfg = FfslSettings{});

    // Optional solver / filtering / MPI controls
    void set_use_pcg_reference(bool use_pcg) { use_pcg_reference_ = use_pcg; }
    void set_fp16_local_modes(bool fp16) { fp16_local_modes_ = fp16; }
    void set_diff_6th_factor(double f) { diff_6th_factor_ = f; }
    void set_tucker_audit_interval(int steps) { tucker_audit_interval_ = std::max(1, steps); }
    void set_diag_interval(int steps) { diag_interval_ = std::max(1, steps); }
    void set_sfc_diag_interval(int steps) { sfc_diag_interval_ = std::max(1, steps); }
    void set_mpi_halo(const FfslMpiHalo* mpi) {
        mpi_halo_   = mpi;
        dct_cap_mx_ = 0;
        dct_cap_my_ = 0;
    }
    // Spectral nudging relaxation timescale [s] (supports 3600 s vs 10800-21600 s 4-day calibration),
    // per-member LBC mode toggle (default false = ensemble-mean nudging preserving 100% member spread!),
    // and optional explicit global DCT-II domain coordinates for multi-GPU / tile-sum verification.
    void   set_spec_nudge_tau_s(double tau_s) {
        spec_nudge_tau_s_         = tau_s;
        mcfg_.spectral_nudge_tau  = tau_s;
        mcfg_.spec_nudge_tau_s    = static_cast<Real>(tau_s);
    }
    double spec_nudge_tau_s() const { return spec_nudge_tau_s_; }
    void   set_spec_nudge_per_member_lbc(bool per_member) {
        spec_nudge_per_member_lbc_     = per_member;
        mcfg_.spec_nudge_ens_mean_only = !per_member;
    }
    bool   spec_nudge_per_member_lbc() const { return spec_nudge_per_member_lbc_; }
    void   configure_spp(const echo::ensemble::SPPConfig& spp_cfg);
    void   set_global_dct_domain(int global_nx, int global_ny, int i_start, int j_start) {
        dct_global_nx_ = global_nx;
        dct_global_ny_ = global_ny;
        dct_i_start_   = i_start;
        dct_j_start_   = j_start;
        dct_cap_mx_    = 0;
        dct_cap_my_    = 0;
    }

    // Synchronize dry density and initial mass baselines from an ECHO State
    void import_from_state(const State& state);
    // Resync conservative rho_dry_ to EOS + enforce bottom terrain-slip w(0)=w_kin(u,v) after an
    // IAU increment step without resetting mass baselines or injecting dphi_diab_.
    void sync_rho_dry_after_iau(State& state);
    void export_to_state(State& state) const;
    void reset_mass_baselines(const State& state);
    void invalidate_halos() {
        halos_valid_      = false;
        qcond_mask_valid_ = false;
    }
    void reset_ab2_history() {
        ab2_history_valid_   = false;
        ab2_prev_dt_         = -1.0;
        ab2_prev_state_ptr_  = nullptr;
        ab2_prev_sim_time_s_ = -1.0e30;
    }
    void reset_helm_warm_start() { helm_.reset_warm_start(); }
    bool   ab2_traj_active()   const { return ab2_enabled_; }
    bool   ab2_history_valid() const { return ab2_history_valid_; }
    size_t ab2_history_bytes() const {
        return (u_prev_post_.size() + v_prev_post_.size()) * sizeof(StorageReal);
    }

    // Operational Davies lateral boundary relaxation, large-scale spectral nudging, & cycle-init blending
    void apply_davies_lbc(State& state, double dt);
    void apply_spectral_nudging(State& state, double dt);
    void apply_large_scale_blend(State& state, const State& parent,
                                 double alpha_blend = 0.5,
                                 double lambda_lo_m = 600.0e3,
                                 double lambda_hi_m = 1200.0e3);

    // Advance one full semi-implicit ECHO FFSL step (dynamics + transport + 4-physics + diabatic d(pi'))
    void step(State& state, double dt_override = -1.0);

    // Advance n_steps timesteps
    void advance(State& state, int n_steps, double dt_override = -1.0);

    // Run 3-slab Tucker compression + RH>95% / flux-variance guard + Q-DEIM basis audit
    FfslCompressionStats run_tucker_qdeim_audit(const State& state, int ens_idx = 0);

    const FfslStepStats&      last_stats()      const { return stats_; }
    const Ffsl3DHelmholtz&    helmholtz()       const { return helm_; }
    const View4D<double>&     rho_dry()         const { return rho_dry_; }
    const FfslView3D<double>& scratch_rhs()     const { return rhs_; }
    const FfslView3D<double>& scratch_dphi()    const { return dphi_; }
    const View2D<uint64_t>&   qcond_tile_mask() const { return qcond_tile_mask_; }
    bool                      qcond_mask_valid() const { return qcond_mask_valid_; }
    const View4D<double>&     last_dct_coeff()   const { return d_nudge_coeff_; }
    int                       nudge_k_start()    const { return nudge_k_start_; }
    int                       nudge_nmx()        const { return nudge_nmx_; }
    int                       nudge_nmy()        const { return nudge_nmy_; }

    // Public for NVCC extended __host__ __device__ lambda compatibility
    void init_metrics_and_workspace(double dt_init);
    void rebuild_for_dt(double dt_new);
    void step_member_dynamics(State& state, int e, double dt, bool compute_res = true, double ab2_gamma = 0.0);
    void step_member_dynamics_body(State& state, int e, double dt, bool compute_res, double ab2_gamma, bool defer_eos_repair);
    void step_member_advect_core(State& state, int e, double dt, double ab2_gamma);
    void step_member_implicit_solve(State& state, int e, double dt, bool compute_res);
    void step_member_transport_tracers(State& state, int e, double dt, bool defer_eos_repair);
    void reset_dyn_cuda_graphs();
    void apply_smagorinsky_and_filter6(State& state, int e, double dt);
    void step_wet_compacted_p3(State& state, double dt, bool update_diag = true,
                               const echo::ensemble::SPPFields* spp = nullptr);
    void step_qdeim_radiation(State& state, double dt);
    void sync_qdeim_to_device();
    void ensure_dct2_tables(int req_nmx, int req_nmy, int req_nfields);
    void apply_diabatic_exner_coupling(State& state);
    void compute_mass_stats(const State& state);
    void step_impl(State& state, double dt_override, bool force_diag);
    double effective_rad_dt(double sim_time_s) const;

private:
    const Grid&           grid_;
    const ReferenceState& ref_;
    ModelConfig           mcfg_;
    FfslSettings          gcfg_;
    Ffsl3DHelmholtz       helm_;

    double cached_dt_          = -1.0;
    bool   use_pcg_reference_  = false;
    bool   fp16_local_modes_   = true;
    double diff_6th_factor_    = 0.10;
    int    tucker_audit_interval_ = 10;
    int    diag_interval_      = 15;
    int    sfc_diag_interval_  = 5;
    int    step_counter_       = 0;

    // Radiation subcycling (nocturnal cadence bounds) & baseline mass tracking
    bool   rad_initialized_    = false;
    double last_rad_time_s_    = -1.0e30;
    double last_rad_sw_utc_s_  = -1.0;
    bool   has_latlon_bounds_  = false;
    double lat_min_deg_        = -90.0;
    double lat_max_deg_        = 90.0;
    double lon_min_deg_        = -180.0;
    double lon_max_deg_        = 180.0;
    bool   baselines_set_      = false;
    double init_dry_mass_      = 0.0;
    double init_water_mass_    = 0.0;

    // Precomputed 2D helper arrays on interior (ny, nx)
    // (3D reference/metric fields read directly from ref_ and grid_ -> 0 B/cell duplication!)
    View2D<double>      davies_wt_;      // (ny, nx)
    View2D<double>      coriolis_;       // (ny, nx)
    FfslView2D<float>   m_2d_;           // (ny, nx) coalesced FP32 map-scale factor m(j,i) (0 sqrt/div in FFSL!)
    FfslView2D<uint8_t> flat_col_mask_;  // (ny, nx) static 2D terrain-slope bitmask for exact flat-terrain skips

    // Preallocated 2D boundary velocity staging planes (eliminates per-step cudaMalloc/cudaFree!)
    FfslView2D<float>   u_n_east_;       // (ny, nz)
    FfslView2D<float>   v_n_north_;      // (nx, nz)

    // Preallocated 16x16 active-tile uint64_t k-bitmasks for bit-exact 3x3 hydrometeor & qcond skipping
    View2D<uint64_t>    hydro_mask1_;    // (nt_y, nt_x) raw active k-bits after Z1 (scalar 1)
    View2D<uint64_t>    hydro_mask2_;    // (nt_y, nt_x) raw active k-bits after Z1 (scalar 2)
    View2D<uint64_t>    hydro_mask3_;    // (nt_y, nt_x) raw active k-bits after Z1 (scalar 3)
    View2D<uint64_t>    hydro_mask4_;    // (nt_y, nt_x) raw active k-bits after Z1 (scalar 4)
    View2D<uint64_t>    hydro_p2_1_;     // (nt_y, nt_x) 1D-dilated active k-bits for Pass 2 (scalar 1)
    View2D<uint64_t>    hydro_p2_2_;     // (nt_y, nt_x) 1D-dilated active k-bits for Pass 2 (scalar 2)
    View2D<uint64_t>    hydro_p2_3_;     // (nt_y, nt_x) 1D-dilated active k-bits for Pass 2 (scalar 3)
    View2D<uint64_t>    hydro_p2_4_;     // (nt_y, nt_x) 1D-dilated active k-bits for Pass 2 (scalar 4)
    View2D<uint64_t>    hydro_dil1_;     // (nt_y, nt_x) 3x3 dilated active k-bits for Pass 3/Z2 (scalar 1)
    View2D<uint64_t>    hydro_dil2_;     // (nt_y, nt_x) 3x3 dilated active k-bits for Pass 3/Z2 (scalar 2)
    View2D<uint64_t>    hydro_dil3_;     // (nt_y, nt_x) 3x3 dilated active k-bits for Pass 3/Z2 (scalar 3)
    View2D<uint64_t>    hydro_dil4_;     // (nt_y, nt_x) 3x3 dilated active k-bits for Pass 3/Z2 (scalar 4)
    View2D<uint64_t>    qcond_tile_mask_;// (nt_y, nt_x) 3-bit phase mask (bit0=liq, bit1=ice1, bit2=ice2) for advection/RHS/transport
    bool                qcond_mask_valid_ = false;

    // Precomputed 1D flat-column (h1==h2==0) reference/Rayleigh LUTs (< 4 KB, L1-resident; 0 sin() on flat cols!)
    View1D<float>       flat_z_s_;
    View1D<float>       flat_dz_s_;
    View1D<float>       flat_thb_;
    View1D<float>       flat_thvb_;
    View1D<float>       flat_qvb_;
    View1D<float>       flat_rhob_;
    View1D<float>       flat_dthdz_;
    View1D<float>       flat_dz_span_;
    View1D<float>       flat_dzm_;
    View1D<float>       flat_thvm_;
    View1D<float>       flat_rw_;
    View1D<float>       flat_dwk_;
    bool                flat_lut_valid_ = false;

    // 8-word device flag bank eliminating mid-step blocking host syncs in dynamics stages:
    //   [0]=s1a_uv_viol, [1]=s1b_om_cnt, [2]=s5b_om_cnt, [3]=s6_uv_viol,
    //   [4]=s6_eos_viol, [5]=uv_lim_cnt_x, [6]=uv_lim_cnt_y, [7]=reserved
    View1D<int>                      d_dyn_flags_;
    Kokkos::View<int*, HostMemSpace> h_dyn_flags_;

    // Alternating 2-slot CUDA Graph cache for steady-state dynamics stages (xy_first = false / true)
    struct DynCudaGraphCache {
#if defined(KOKKOS_ENABLE_CUDA)
        struct Slot {
            cudaGraph_t     graph        = nullptr;
            cudaGraphExec_t exec         = nullptr;
            bool            warmed_up    = false;
            bool            captured     = false;
            int             e            = -1;
            double          dt           = -1.0;
            double          ab2_gamma    = -1.0;
            bool            use_diab     = false;
            bool            use_qcm      = false;
            bool            has_2cat     = false;
            bool            has_3mom     = false;
            bool            has_3mom_c2  = false;
            bool            has_smoke    = false;
            bool            ab2_on       = false;
            bool            helm_warm    = false;
            bool            lbc_active   = false;
            bool            lbc_u_const  = true;
            bool            lbc_v_const  = true;
            Real            lbc_u_val    = Real(0.0);
            Real            lbc_v_val    = Real(0.0);
            const void*     p_u          = nullptr;
            const void*     p_v          = nullptr;
            const void*     p_w          = nullptr;
            const void*     p_thp        = nullptr;
            const void*     p_pip        = nullptr;
            const void*     p_qv         = nullptr;
            const void*     p_tke        = nullptr;
            const void*     p_qc         = nullptr;
            const void*     p_qi         = nullptr;
            const void*     p_qi2        = nullptr;
            const void*     p_zi1        = nullptr;
            const void*     p_zi2        = nullptr;
            const void*     p_qsmoke     = nullptr;
            const void*     p_rdry       = nullptr;
            const void*     p_diab       = nullptr;
            const void*     p_lbc_u      = nullptr;
            const void*     p_lbc_v      = nullptr;
            void reset() {
                if (exec)  { cudaGraphExecDestroy(exec); exec = nullptr; }
                if (graph) { cudaGraphDestroy(graph);    graph = nullptr; }
                captured = false;
            }
            ~Slot() { reset(); }
        };
        std::vector<std::unique_ptr<Slot>> slots;
        bool disabled = false;
        void reset() {
            for (auto& sp : slots) {
                if (sp) sp->reset();
            }
        }
#else
        void reset() {}
#endif
    };
    std::shared_ptr<DynCudaGraphCache> dyn_graph_cache_ = std::make_shared<DynCudaGraphCache>();

    // Guarded single-halo-sync tracking (skips redundant top-of-step halo fill between consecutive steps)
    bool                halos_valid_          = false;
    const void*         last_halo_state_ptr_  = nullptr;
    double              last_halo_sim_time_s_ = -1.0e30;

    // Clean post-physics StorageReal (BF16 when ECHO_USE_BF16_STORAGE=ON, FP32 when OFF) previous-step
    // horizontal wind history for 2nd-order AB2 trajectories (-1.83 GiB NA VRAM; compute stays FP32!)
    View4D<StorageReal> u_prev_post_;         // (ne, nz, ny, nx + 1)
    View4D<StorageReal> v_prev_post_;         // (ne, nz, ny + 1, nx)
    bool                ab2_enabled_          = false;
    bool                ab2_history_valid_    = false;
    double              ab2_prev_dt_          = -1.0;
    const void*         ab2_prev_state_ptr_   = nullptr;
    double              ab2_prev_sim_time_s_  = -1.0e30;

    // Conservative dry air density (n_ens, nz, ny, nx) in FP64 (i-stride-1 matching State) for < 1e-13 conservation
    View4D<double> rho_dry_;

    // Lean preallocated per-member dynamics scratch (5 FfslView3D<Real> + 2 FfslView3D<double> = 36 B/cell,
    // warp-coalesced LayoutLeft on GPU / L1-contiguous LayoutRight on CPU; stages aggressively aliased +
    // FFSL borrows idle helm_.s_xkm1/s_tmp/s_gz during non-Helmholtz phases!)
    FfslView3D<Real>   u_adv_;    // (ny, nx + 1, nz): u_adv -> u_dag -> u_mid
    FfslView3D<Real>   v_adv_;    // (ny + 1, nx, nz): v_adv -> v_dag -> v_mid
    FfslView3D<Real>   w_buf_;    // (ny, nx, nz + 1): omega_n -> w_adv -> w_dag -> om_mid
    FfslView3D<Real>   thp_buf_;  // (ny, nx, nz): thp_adv -> thp_dag (also pre-physics thp when n_ens == 1)
    FfslView3D<Real>   phi_adv_;  // (ny, nx, nz): phi_adv (also pre-physics qv when n_ens == 1)
    FfslView3D<double> rhs_;      // (ny, nx, nz): Helmholtz RHS (also FFSL/Smag/grad_z scratch)
    FfslView3D<double> dphi_;     // (ny, nx, nz): Helmholtz solution (also FFSL/Smag/grad_z scratch)

    // Pre-physics snapshots for exact diabatic Exner pressure expansion & SPPT
    // (allocated only when n_ens > 1; for n_ens == 1, thp_buf_ & phi_adv_ hold the pre-physics snapshots!)
    View4D<Real> thp_pre_;
    View4D<Real> qv_pre_;

    // Deferred diabatic thermal expansion dphi_diab = cp*(Rd/cv)*(pi/thv)*dthv [m^2 s^-2 K^-1]
    // projected cleanly inside the Helmholtz RHS (eliminates end-of-step isochoric acoustic shocks!)
    View4D<Real> dphi_diab_;
    bool         dphi_diab_pending_ = false;

    // Persistent-thread wet-column & 32-col warp-coherent strip compaction queues for 2M P3 (zero-sync)
    View1D<uint8_t>                  wet_col_flags_;
    View1D<int>                      wet_col_queue_;
    View1D<uint8_t>                  wet_strip_flags_;
    View1D<int>                      wet_strip_queue_;
    View1D<int>                      d_p3_counts_;     // [0] = n_wet_strips, [1] = n_wet_cols (device-side atomic)
    Kokkos::View<int*, HostMemSpace> h_p3_counts_;

    // GPU-native 2x2 smooth-clear-sky radiation gate mask (ne * (ny/2) * (nx/2))
    View1D<uint8_t>                  rad_quad_smooth_;

    // Per-tile (nt_y * nt_x) cached Q-DEIM operators & clear-sky flags for radiation
    int nt_x_ = 0;
    int nt_y_ = 0;
    std::vector<uint8_t>       tile_is_clear_;
    std::vector<QDeimOperator> tile_qdeim_;

    // Device-resident Q-DEIM tile tables & sample scratch (0 host copies in step_qdeim_radiation!)
    View1D<uint8_t> d_tile_is_clear_;
    View1D<int>     d_qdeim_tile_ns_;
    View1D<int>     d_qdeim_tile_off_;
    View1D<int>     d_qdeim_proj_off_;
    View1D<int>     d_qdeim_samp_j_;
    View1D<int>     d_qdeim_samp_i_;
    View1D<double>  d_qdeim_proj_;
    View2D<double>  d_qdeim_rad_samp_;
    View2D<double>  d_qdeim_sfc_samp_;
    int             total_qdeim_samples_ = 0;
    int             total_qdeim_tiles_   = 0;

    // Device-resident spectral nudging DCT-II tables & cached center z-profile (global MPI + ensemble-safe)
    double              spec_nudge_tau_s_          = 3600.0;
    bool                spec_nudge_per_member_lbc_ = false;
    int                 dct_global_nx_             = 0;
    int                 dct_global_ny_             = 0;
    int                 dct_i_start_               = 0;
    int                 dct_j_start_               = 0;
    int                 dct_cached_gnx_            = 0;
    int                 dct_cached_gny_            = 0;
    int                 dct_cached_is0_            = 0;
    int                 dct_cached_js0_            = 0;
    std::vector<double> z_center_host_;
    View1D<double>      d_z_center_;
    int                 nudge_k_start_ = 0;
    int                 nudge_nmx_ = 0;
    int                 nudge_nmy_ = 0;
    int                 dct_cap_mx_ = 0;
    int                 dct_cap_my_ = 0;
    int                 dct_cap_fields_ = 0;
    View2D<double>      d_nudge_cx_;
    View2D<double>      d_nudge_cy_;
    View2D<double>      d_nudge_cx_u_;
    View2D<double>      d_nudge_cy_v_;
    View3D<double>      d_nudge_tmp_y_;
    View4D<double>      d_nudge_coeff_;
    View4D<float>       d_nudge_row_x_;
    View3D<float>       d_nudge_row_u_;

    // Optional ensemble stochastic physics (SPPT / SKEB) and MPI halo exchange
    std::unique_ptr<echo::ensemble::StochasticEngine> stoch_;
    const FfslMpiHalo* mpi_halo_ = nullptr;

    FfslStepStats stats_;
};

}  // namespace echo::ffsl
