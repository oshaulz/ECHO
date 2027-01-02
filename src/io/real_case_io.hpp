#pragma once

#include "core/config.hpp"
#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "dynamics/ffsl/ffsl_types.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

namespace echo::ffsl {
class Ffsl3DHelmholtz;
}  // namespace echo::ffsl

namespace echo::da {
class DualResEnVarOp;
}  // namespace echo::da

namespace echo::io {

// Metadata loaded from echo_init.nc (RDPS / RAP / RRFS + WCPS / GLERL + DEM)
struct CaseMetadata {
    GridConfig grid_cfg;
    double day_of_year = 180.0;
    double utc_hour = 12.0;
    double p_sfc_ref = phys::p0;
    std::string valid_time_utc = "2026-01-01T00:00:00Z";
    std::string source_model = "UNKNOWN";
};

// Backend-agnostic configuration for assimilating fused 3D/4D multi-radar analyses
// (supports CF-1.10 NetCDF-4 multi-radar 4D analyses from PyDDA, SAMURAI, FRACTL, or radar mosaics).
struct FusedRadarConfig {
    int horiz_stride = 8;            // Thinning stride in radar grid x/y (~16 km superobs)
    int vert_stride = 2;             // Thinning stride in radar vertical z
    double min_dbz = 12.0;           // Minimum reflectivity [dBZ] to assimilate (excludes clutter)
    double sigma_uv_2plus = 3.0;     // Wind error [m/s] where support_class >= 2
    double sigma_uv_1dir  = 4.5;     // Wind error [m/s] where support_class == 1
    double sigma_w_2plus  = 2.0;     // Vertical velocity error [m/s] where support_class >= 2
    double sigma_w_1dir   = 3.5;     // Vertical velocity error [m/s] where support_class == 1
    double sigma_dbz      = 4.0;     // Reflectivity error [dBZ]
    bool assimilate_uv    = true;
    bool assimilate_w     = true;
    bool assimilate_dbz   = true;
    bool assimilate_clear_air_dbz = true;  // Emit sparse 0 dBZ no-precip superobs in radar-covered clear air
    int  clear_air_dbz_stride     = 16;    // Clear-air no-precip stride (~32 km on 2 km grid)
    double sigma_clear_air_dbz    = 8.0;   // Clear-air 0 dBZ observation error [dBZ]
    double nudge_weight   = 0.25;    // Spin-up weight in [0, 1] for apply_fused_radar_nudging
    double stratiform_qv_weight = -1.0; // RAD-DA2: < 0 uses legacy (w_nudge >= 0.75 ? 1.0 : 0.0)
    double core_qv_weight = -1.0;    // v5.4.3: < 0 defaults to nudge_weight (warm-leg de-stacking sets 0.25)
    double clear_air_z_min_m = 600.0; // Min AGL height [m] for confirmed clear-air qv cap
    double clear_air_qv_cap_rh = 0.85; // Max mixed-phase RH in confirmed clear-air columns aloft
};

// Configuration for Gridded DA (4D multi-radar wind + dual-pol P3 hydrometeor assimilation,
// updraft-core thermodynamic balance, and SLEVE Helmholtz continuity projection).
struct GriddedDAConfig {
    // Support-class blending weights in [0, 1]
    double w_uv_2plus             = 0.75;   // Horizontal wind weight where support_class >= 2
    double w_uv_1dir              = 0.08;   // Horizontal wind weight where support_class == 1
    double w_w_2plus              = 0.0;    // Vertical velocity weight where support_class >= 2 (0 = Helmholtz-native w)
    double w_w_1dir               = 0.0;    // Vertical velocity weight where support_class == 1 (0 = off by default)
    double min_dbz                = 12.0;   // Minimum reflectivity [dBZ] for dual-pol P3 nudging
    double p3_nudge_weight        = 0.78;   // Dual-pol P3 hydrometeor/moisture blending weight
    double clear_air_z_min_m      = 1500.0; // Min AGL height [m] for confirmed clear-air qv cap (zero PBL touch)
    double clear_air_qv_cap_rh    = 0.85;   // Max mixed-phase RH in confirmed clear-air columns aloft

    // Gross-error innovation caps (shock protection)
    double max_duv_ms             = 25.0;   // Cap |du|, |dv| [m/s]
    double max_dw_ms              = 18.0;   // Cap |dw| [m/s]

    // Support-footprint boundary taper (cells inside support > 0 adjacent to support == 0)
    int    edge_taper_cells       = 3;      // Smooth 2-3 cell cosine ramp from 0 at edge to 1 inside

    // Updraft-core thermodynamic balance (strictly aloft inside radar-supported updraft cores)
    bool   enable_updraft_balance = true;
    double updraft_w_min_ms       = 1.5;    // Minimum analyzed vertical velocity [m/s] (with dBZ >= updraft_dbz_min)
    double updraft_dbz_min        = 20.0;   // Minimum reflectivity [dBZ] paired with w_ana >= updraft_w_min_ms
    double updraft_zdr_dbz_min    = 25.0;   // Minimum reflectivity [dBZ] paired with zdr_col_depth >= threshold
    double updraft_zdr_col_min_m  = 500.0;  // Minimum 2D ZDR column depth [m] corroborating updraft
    double updraft_z_agl_min_m    = 800.0;  // Strictly aloft [m AGL] (zero PBL/surface contamination)
    double updraft_rh_target      = 0.98;   // Target mixed-phase RH inside updraft core
    double updraft_max_dtheta_k   = 1.2;    // Maximum gentle warm buoyancy increment [K]

    // SLEVE Helmholtz continuity projection & incremental hydrostatic pressure balance
    bool   enable_helmholtz_project = true;
    double projection_dt_s          = 60.0; // Projection timescale [s] for Sturm-Liouville solve
    bool   enable_hydrostatic_rebal = true; // Incremental hydrostatic pi_p balance on modified columns

    // CMRA V3.1 guarded two-way prior blend strictly on support_class == 1 single-radar gaps
    // (keeps multi-radar support_class >= 2 strictly observation-dominated; opt-in via enable_sup1_prior_blend)
    bool   enable_sup1_prior_blend  = false; // Blend CMRA sup==1 gap winds with ECHO prior
    double sup1_prior_blend_alpha   = 0.50;  // Fraction of ECHO prior retained on sup==1 in [0, 1]
    double sup1_max_prior_diff_ms   = 15.0;  // Guardrail innovation threshold [m/s] on sup==1 gaps
};

// Diagnostics returned by apply_gridded_radar_da
struct GriddedDAStats {
    size_t n_uv_cells              = 0;   // ECHO interior scalar cells with non-zero (u, v) support weight
    size_t n_w_levels              = 0;   // ECHO interior w half-levels with non-zero w support weight
    size_t n_sup2_cells            = 0;   // ECHO cells with multi-radar support (support_class >= 2)
    size_t n_sup1_cells            = 0;   // ECHO cells with single-direction support (support_class == 1)
    size_t n_sup1_prior_blended    = 0;   // sup==1 cells modulated by guarded two-way prior blend
    size_t n_sup1_guarded          = 0;   // sup==1 cells damped by |u_cmra - u_echo| > sup1_max_prior_diff_ms
    size_t n_updraft_cells         = 0;   // ECHO cells receiving updraft-core saturation/buoyancy balance
    size_t n_zdr_col_updraft_cells = 0;   // Updraft cells corroborated by dual-pol zdr_col_depth
    size_t n_wet_cells             = 0;   // ECHO cells receiving dual-pol P3 hydrometeor nudging
    double max_duv_applied         = 0.0; // Max |du| or |dv| applied [m/s] (before Helmholtz projection)
    double max_duv_sup2            = 0.0; // Max |du| or |dv| on multi-radar support_class >= 2 [m/s]
    double max_duv_sup1            = 0.0; // Max |du| or |dv| on single-radar support_class == 1 [m/s]
    double max_dw_applied          = 0.0; // Max |dw| applied [m/s] (before Helmholtz projection)
    double max_dtheta_applied      = 0.0; // Max updraft theta_p increment [K]
    double div_norm_before         = 0.0; // Weak continuity divergence norm before Helmholtz projection
    double div_norm_after          = 0.0; // Weak continuity divergence norm after Helmholtz projection
    double max_helm_rel_res        = 0.0; // Max relative residual from Sturm-Liouville Helmholtz solve
    double max_slip_err            = 0.0; // Max terrain-slip residual |w_0 - m u_h . grad h|
};

// Load echo_init.nc -> builds Grid (with SLEVE terrain), ReferenceState, and initial State
// Broadcasts initial fields across n_ens_override members (if > 0).
bool load_init_netcdf(const std::string& path,
                      int n_ens_override,
                      CaseMetadata& meta_out,
                      std::unique_ptr<Grid>& grid_out,
                      std::unique_ptr<ReferenceState>& ref_out,
                      std::unique_ptr<State>& state_out);

// Write a complete echo_init.nc file from an existing Grid + ReferenceState + State (member 0)
// Useful for round-trip testing, warm-case archiving, and idealized-to-real test harnesses.
bool write_init_netcdf(const std::string& path,
                       const CaseMetadata& meta,
                       const Grid& grid,
                       const ReferenceState& ref,
                       const State& state,
                       int member = 0);

// Streams time-varying Davies lateral boundary conditions from echo_lbc.nc (time, z, y, x)
class LBCStreamer {
public:
    LBCStreamer() = default;
    ~LBCStreamer();

    LBCStreamer(const LBCStreamer&) = delete;
    LBCStreamer& operator=(const LBCStreamer&) = delete;

    // Open echo_lbc.nc and validate dimensions against Grid
    bool open(const std::string& path, const Grid& grid, int davies_width = 10);
    void close();

    bool is_open() const { return ncid_ >= 0 && !times_s_.empty(); }
    int num_times() const { return static_cast<int>(times_s_.size()); }

    // Linearly interpolate LBC target state at sim_time_s onto state.lbc (on device)
    bool update(double sim_time_s, const ReferenceState& ref, State& state);

private:
    struct SlabGeom {
        int ny = 0, nx = 0;
        int n_rim_x = 0, n_rim_y = 0, ny_syn = 0, nx_syn = 0;
    };
    struct HostCompactSlab {
        int nz = 0, ny = 0, nx = 0;
        int n_rim_x = 0, n_rim_y = 0, ny_syn = 0, nx_syn = 0;
        std::vector<Real> west, east, south, north, syn;
    };
    struct HostSlicePayload {
        int tidx = -1;
        bool ok = false;
        HostCompactSlab u, v, thp, pip, qv;
    };

    bool load_slice_to_host_(int tidx, const ReferenceState::HostRefView& h_thb, HostSlicePayload& out) const;
    void upload_payload_to_slot_(const HostSlicePayload& p, int slot);
    void start_prefetch_(int tidx, const ReferenceState::HostRefView& h_thb);
    void cancel_prefetch_();
    bool read_time_slice(int tidx, int slot, const ReferenceState& ref);

    int ncid_ = -1;
    GridConfig cfg_{};
    LambertConformalProjection proj_{};
    HostView2D<Real> h_lon_;
    Grid::HostMetricView h_zs_{}, h_zw_{};
    HostView2D<Real> h_z0_eff_;
    bool has_z0_eff_ = false;
    std::vector<double> times_s_;
    int v_u_ = -1, v_v_ = -1, v_th_ = -1, v_qv_ = -1, v_pi_ = -1;

    // Optional ECHO_COMPACT_LBC_V1 layout (4 full-res rim strips + coarse synoptic interior)
    bool is_compact_ = false;
    bool th_is_pert_ = false;  // P2-DA4: true when compact LBC stores theta_p = theta - theta_bar
    int n_rim_ = 0;
    int ny_syn_ = 0;
    int nx_syn_ = 0;
    struct CompactVarIds {
        int syn = -1, west = -1, east = -1, south = -1, north = -1;
    };
    CompactVarIds cv_u_{}, cv_v_{}, cv_th_{}, cv_qv_{}, cv_pi_{};

    // Immutable slab geometry snapshots populated once in open() for race-free background prefetch
    SlabGeom u_geom_{}, v_geom_{}, scalar_geom_{};

    int cached_idx_[2] = {-1, -1};
    CompactLBCField u_buf_[2];
    CompactLBCField v_buf_[2];
    CompactLBCField thp_buf_[2];
    CompactLBCField pip_buf_[2];
    CompactLBCField qv_buf_[2];

    // Background host-only async prefetch of next LBC slice (i1 + 1)
    std::thread prefetch_thread_;
    int prefetch_tidx_ = -1;
    HostSlicePayload prefetch_payload_;
};

// Load surface/upper-air observations from echo_obs.csv (SWOB-ML, NDBC/GLOS buoys, sondes).
// Projects (lat, lon) onto Grid LCC coordinates and excludes out-of-domain or holdout==1 rows.
bool load_obs_csv(const std::string& path,
                  const Grid& grid,
                  std::vector<da::Observation>& obs_out,
                  int* n_holdout_skipped = nullptr);

// Lean host-CPU Barnes/OI assimilation for deterministic (n_ens == 1) / --no-letkf runs:
// Assimilates non-holdout surface (T2m, Q2m, U10m, V10m) and upper-air/AMDAR (T3D, Theta3D, Qv3D, U3D, V3D)
// obs with strict gross-error QC, elevation-barrier & land/water masking, and PBL vertical decay (0 extra VRAM).
int apply_surface_obs_oi(const Grid& grid,
                         const ReferenceState& ref,
                         const std::vector<da::Observation>& obs,
                         State& state);

// Preprocessing & QC configuration for GOES AMVs (QI >= 80 + height-assignment shear inflation)
// and high-density Mesonets (station-exposure QC + 10-15 km buddy-check thinning + coastal isolation).
struct ObsPreprocessConfig {
    bool   enable_amv_qc           = true;
    double amv_min_qi              = 80.0;     // Strict GOES AMV Quality Indicator floor [0..100]
    double amv_thin_dist_m         = 70000.0;  // Horizontal thinning bin [m] (60-100 km; 0 = off)
    double amv_thin_dz_m           = 1500.0;   // Vertical thinning bin [m]
    double amv_height_err_m        = 500.0;    // Default AMV height-assignment std [m] (overridden by aux_param > 0)
    double amv_shear_inflate_scale = 1.0;      // Inflate sigma_o^2 += (scale * |du/dz| * sigma_z)^2

    bool   enable_mesonet_qc       = true;
    double mesonet_min_exposure    = 60.0;     // Minimum station exposure score [0..100]
    double mesonet_thin_dist_m     = 12500.0;  // 10-15 km buddy-check thinning cluster radius [m] (0 = off)
    bool   mesonet_strict_coast    = true;     // Strict coastal land/water mask match (0 cross-coast leak)
};

struct ObsPreprocessStats {
    int    n_amv_in           = 0;
    int    n_amv_qi_rej       = 0;
    int    n_amv_thinned      = 0;
    int    n_amv_kept         = 0;
    double amv_mean_sigma_in  = 0.0;
    double amv_mean_sigma_out = 0.0;

    int    n_meso_in          = 0;
    int    n_meso_exp_rej     = 0;
    int    n_meso_coast_rej   = 0;
    int    n_meso_buddy_rej   = 0;
    int    n_meso_thinned     = 0;
    int    n_meso_kept        = 0;
};

// Apply GOES AMV QI/shear-inflation/thinning and Mesonet exposure/coastal/buddy-thinning QC.
// Standard (non-AMV, non-Mesonet) observations are passed through unchanged.
std::vector<da::Observation> preprocess_and_qc_obs(const Grid& grid,
                                                   const ReferenceState& ref,
                                                   const State& state,
                                                   const std::vector<da::Observation>& raw_obs,
                                                   const ObsPreprocessConfig& pcfg = ObsPreprocessConfig{},
                                                   ObsPreprocessStats* stats_out = nullptr);

// Persistent per-channel Online Variational Bias Correction (VarBC) state for GOES-16/18/19 ABI
// channels (WV 6.2 / 6.9 / 7.3 um + IR 10.3 um) and optional 6-channel MW sounder/imager radiances
// (ATMS / MHS / GMI). Jointly updated inside the RPCG control vector.
struct VarBCState {
    static constexpr int kNumChannels   = 4; // 0=WV62, 1=WV69, 2=WV73, 3=IR103 (preserved for v1 compat)
    static constexpr int kNumMwChannels = 6; // 0=23.8, 1=31.4, 2=50.3, 3=52.8, 4=89.0, 5=183.3+/-3 GHz
    static constexpr int kNumPredictors = 4; // 0=const, 1=PW, 2=airmass_T, 3=sec(zen)-1

    double beta[kNumChannels][kNumPredictors] = {};
    double bg_std[kNumChannels][kNumPredictors] = {
        {1.0, 0.5, 0.5, 0.5},
        {1.0, 0.5, 0.5, 0.5},
        {1.0, 0.5, 0.5, 0.5},
        {1.0, 0.5, 0.5, 0.5}
    };
    double mw_beta[kNumMwChannels][kNumPredictors] = {};
    double mw_bg_std[kNumMwChannels][kNumPredictors] = {
        {1.5, 0.5, 0.5, 0.75},
        {1.5, 0.5, 0.5, 0.75},
        {1.5, 0.5, 0.5, 0.75},
        {1.5, 0.5, 0.5, 0.75},
        {1.5, 0.5, 0.5, 0.75},
        {1.5, 0.5, 0.5, 0.75}
    };
    bool enabled = true;
};

// Save / load persistent Online VarBC bias state as a clean JSON sidecar so GOES ABI
// bias predictors persist and learn across warm cycles instead of resetting to 0.
bool save_varbc_state(const std::string& path, const VarBCState& varbc);
bool load_varbc_state(const std::string& path, VarBCState& varbc);

struct Balanced3DVarConfig;

// Compute interior domain fraction with column hydrometeor path >= lwp_iwp_thresh_kgm2 [kg m^-2].
double compute_domain_cloud_fraction(const Grid& grid,
                                     const ReferenceState& ref,
                                     const State& state,
                                     double lwp_iwp_thresh_kgm2 = 1.0e-4);

struct ColdVarBCSpinupDecision {
    bool   active          = false;
    bool   defer_abi       = false;
    double cycle_std_scale = 0.50;
};

// Configure cold-start ABI & MW VarBC prior std; defers ABI bias spin-up on a cloud-free
// zero-duration Leg 1 (< 1% domain cloud fraction) and retains full spin-up scale on each
// instrument's first VarBC-active leg while tightening already-spun-up instruments to 0.5x.
ColdVarBCSpinupDecision configure_cold_varbc_spinup(bool warm_started,
                                                    bool varbc_loaded,
                                                    size_t lidx,
                                                    double leg_duration_min,
                                                    double domain_cloud_frac,
                                                    bool abi_varbc_started,
                                                    bool mw_varbc_started,
                                                    VarBCState& varbc_state,
                                                    Balanced3DVarConfig& vcfg);

// Restore steady-state ABI & MW VarBC background predictor standard deviations.
void restore_default_varbc_bg_std(VarBCState& varbc_state);

// Persistent static 2D surface covariance & coalesced Thomas factor cache across
// sequential assimilation legs (call reset() before free forecast for 0 B extra VRAM).
struct StaticSfcVarCache {
    bool     valid            = false;
    int      ny               = 0;
    int      nx               = 0;
    int      n_passes         = 0;
    double   dx               = 0.0;
    double   dy               = 0.0;
    double   sfc_horiz_loc_m  = 0.0;
    double   var_topo_scale_m = 0.0;
    bool     var_coast_block  = false;
    uint64_t geom_hash        = 0;

    View2D<double> cx_sfc;
    View2D<double> cy_sfc;
    View2D<double> cp_sfc_x;
    View2D<double> id_sfc_x;
    View2D<double> cp_sfc_y;
    View2D<double> id_sfc_y;
    View2D<double> cx_sfc_T;
    View2D<double> cp_sfc_x_T;
    View2D<double> id_sfc_x_T;
    View2D<double> norm_sfc_2d;

    uint64_t hits   = 0;
    uint64_t misses = 0;

    void reset() {
        *this = StaticSfcVarCache{};
    }
};

// Configuration & diagnostics for Deterministic Balanced GPU 3D-Var & Hybrid 3D/4D-EnVar
// (Gratton-Tshimanga monotone RPCG solver with optional Online VarBC).
struct Balanced3DVarConfig {
    int    max_cg_iters      = 80;       // Max RPCG iterations on strictly SPD Hessian (I + M)
    double cg_rel_tol        = 1.0e-5;   // Relative residual convergence tolerance ||g|| / ||g_0||
    double syn_horiz_loc_m   = 200000.0; // Synoptic (Psfc / upper-air) horizontal correlation scale L_h [m]
    double syn_vert_loc_m    = 3000.0;   // Synoptic vertical correlation scale L_z [m] (theta/qv)
    double syn_vert_loc_wind_m = 1500.0; // Synoptic vertical correlation scale L_z [m] for wind (u/v)
    double sfc_horiz_loc_m   = 90000.0;  // Surface (T2m/Q2m/U10m/V10m) horizontal correlation scale [m]
    double sfc_elev_bar_m    = 400.0;    // Surface topographic elevation-barrier scale [m]
    double bg_sigma_ps_pi    = 4.0e-4;   // Background Exner surface-pressure std (~140 Pa)
    double bg_sigma_theta_k  = 1.5;      // Background synoptic theta std [K]
    double bg_sigma_qv       = 0.002;    // Background synoptic qv std [kg/kg]
    double bg_sigma_uv_unb   = 3.0;      // Background unbalanced horizontal wind std [m/s]
    double bg_sigma_t2m_k    = 1.8;      // Background T2m std [K] (calibrated for w_sfc_stat=1.0)
    double bg_sigma_q2m      = 0.00120;  // Warm-ceiling background Q2m std [kg/kg] (modulated by 0.22*qsat(T2m))
    double bg_sigma_uv10     = 1.60;     // Background U10m/V10m std [m/s] (rebalanced against 3D UA/ABI cycling)
    double geo_balance_w     = 0.25;     // Damped mesoscale-synoptic geostrophic / thermal-wind coupling weight
    double f_min_s           = 5.0e-5;   // Minimum |f_eff| Coriolis floor [s^-1]
    double psfc_max_dz_m     = 300.0;    // Max |z_stn - h_topo| elevation QC for Psfc [m]
    bool   project_helmholtz = true;     // Apply FFSL SLEVE continuity projection when helm != nullptr

    // Hybrid 3DEnVar / 4DEnVar ensemble covariance blending:
    //   B_hyb = (1 - hybrid_beta) * U_s U_s^T + hybrid_beta * U_e U_e^T
    double hybrid_beta       = 0.0;      // Ensemble covariance weight in [0, 1] (0.0 = pure static 3D-Var)
    double ens_horiz_loc_m   = 120000.0; // Ensemble 3D horizontal localization scale L_h [m]
    double ens_vert_loc_m    = 3500.0;   // Ensemble 3D vertical localization scale L_z [m]
    double ens_sfc_loc_m     = 50000.0;  // Mask-aware 2D surface ensemble localization scale [m]
    double ens_infl_factor   = 1.0;      // Optional ensemble perturbation inflation factor

    // GOES ABI radiance spatial-correlation R-inflation, FGAT cycling inflation & Online VarBC
    double abi_corr_radius_m      = 120000.0; // Spatial error-correlation radius for same-channel ABI pixels [m]
    double abi_r_inflate_max      = 12.0;     // Cap on spatial-correlation R variance inflation factor
    double abi_fgat_r_inflate     = 1.8;      // Cycled FGAT leg R variance inflation for serially correlated hourly ABI
    bool   enable_varbc           = true;     // Jointly augment RPCG control vector with VarBC bias predictors
    double varbc_cycle_std_scale  = 0.20;     // Cycled FGAT leg VarBC prior std scale (stabilizes hourly random walk)
    bool   enable_mw_tb           = false;    // v5.4.2: Gate uncalibrated MW_TB assimilation OFF by default until MW VarBC exists

    // v5.3.6/v5.3.7 G-DA1..A3: Decoupled surface & 3D upper-air spatial/FGAT-cycling regularization
    double sfc_corr_radius_m       = 40000.0; // Spatial error-correlation radius for dense same-type Sfc/Psfc obs [m]
    double sfc_r_inflate_max       = 2.75;    // Cap on thermo (T2m/Q2m) spatial-correlation R variance inflation
    double sfc_fgat_r_inflate      = 1.50;    // Cycled FGAT leg R variance inflation for hourly T2m/Q2m
    double sfc_wind_r_inflate_max  = 1.30;    // Post-superob kinematic/mass (U10m/V10m/Psfc) spatial R inflation cap
    double sfc_wind_fgat_r_inflate = 1.10;    // Post-superob kinematic/mass (U10m/V10m/Psfc) FGAT R inflation
    bool   taper_syn_pbl           = true;    // Shallow surface-layer (40..180 m AGL) synoptic dtheta/dqv taper (preserves >=180 m EML cap)
    double ua_corr_radius_m        = 45000.0; // Horizontal cluster radius for dense 3D UA (ACARS/AMDAR/VAD/AMV) [m]
    double ua_corr_dz_m            = 750.0;   // Vertical cluster thickness for dense 3D UA [m]
    double ua_r_inflate_max        = 10.0;    // Cap on 3D UA spatial-cluster R variance inflation factor
    double ua_fgat_r_inflate       = 2.0;     // Cycled FGAT leg R variance inflation for hourly 3D UA
    double ua_qv_r_inflate_max     = 4.0;     // DA-UA-QV: Decoupled spatial/vertical R-inflation cap for Qv3D (RAOB/WVSS-II)
    double ua_qv_fgat_r_inflate    = 1.6;     // DA-UA-QV: Decoupled FGAT R-inflation for Qv3D
    double fgat_syn_b_scale        = 0.52;    // Cycled FGAT leg 3D synoptic B variance damping (1.0 on cold start)
    double fgat_sfc_b_scale        = 0.85;    // Cycled FGAT leg 2D surface B variance damping (1.0 on cold start)
    double fgat_cg_rel_tol         = 0.005;   // Tightened RPCG convergence tolerance on cycled FGAT legs
    bool   enable_rpcg_precond     = true;    // Enable exact M(I+M)-reorthogonalized / spectral LMP RPCG

    // Automatic AMV / Mesonet QC preprocessing before variational solve
    bool   enable_amv_meso_qc = true;
    ObsPreprocessConfig obs_qc_cfg{};

    // W5.4: Terrain- & coastline-aware 3D-Var background correlations (U_s & U_s^T)
    double var_topo_scale_m   = 350.0;   // Elevation-difference damping scale dz_scale [m] (<= 0 disables)
    bool   var_coast_block    = true;    // Strict land/water mask blocking (land_mask >= 0.5 vs < 0.5)

    // W5.5: Multiple nonlinear outer loops & ECMWF-style smooth Huber-norm Variational QC (VarQC)
    int    var_outer_loops    = 2;       // Nonlinear outer loops for re-linearization & IRLS (1 = single pass)
    bool   varqc_huber        = true;    // Smooth Huber-norm Variational QC via IRLS weights
    double varqc_huber_c      = 2.5;     // Huber transition cutoff c [sigma]
    double varqc_gross_sigma  = 9.0;     // Hard gross-error rejection guard [sigma_tot]

    // W5.2: Optional GPU-native Dual-Resolution Flow-Dependent Hybrid B_ens (0 B VRAM when off!)
    const da::DualResEnVarOp* dual_res_op   = nullptr;
    double                    dual_res_beta = 0.0; // Dual-res ensemble weight in [0, 1]

    // True 4D-DualRes-EnVar (coarse-grid multi-time obs-space covariance on FGAT legs)
    bool   enable_dual_res_4d   = false;
    double leg_duration_s       = 0.0;

    // 2-Pass Multi-Scale Cascade controls (all default to legacy 1-pass 0-ULP behavior)
    int    syn_stride_override  = 0;     // 0 = legacy auto (4 for >1M cells, else 1); >0 forces stride (e.g. 2 = 4 km)
    int    nz_active            = 0;     // 0 = full grid.cfg.nz; >0 clamps active 3D levels to [1, nz] (e.g. 25)
    bool   enable_stability_lz  = false; // Column-specific self-adjoint stability-aware L_z(PBLH, Ri_b)
    bool   pass2_meso_mode      = false; // Mesoscale Pass 2: skip Psfc/geo/DualRes/VarBC, cosine top taper
    double cascade_sfc_var_frac = 1.0;   // Variance-splitting factor alpha_sfc in (0, 1] (sigma_b *= sqrt(alpha))
    double cascade_3d_var_frac  = 1.0;   // Variance-splitting factor alpha_3d in (0, 1] (sigma_b *= sqrt(alpha))

    // Optional caller-owned static 2D surface normalization & Thomas-factor cache across legs
    StaticSfcVarCache*        sfc_var_cache = nullptr;
};

struct Balanced3DVarStats {
    int    n_obs_used          = 0;
    int    n_obs_rejected      = 0;
    int    n_psfc_used         = 0;
    int    n_ua_used           = 0;
    int    n_sfc_used          = 0;
    int    n_ipw_used          = 0;
    int    n_abi_used          = 0;
    int    n_gpsro_used        = 0;
    int    n_mw_used           = 0;
    int    cg_iters            = 0;
    double cost_initial        = 0.0;   // J(0) = prior variational cost (Huber-norm when varqc_huber=true)
    double cost_final          = 0.0;   // J(v_a) = posterior variational cost anchored to x_b
    double cg_rel_res          = 0.0;
    bool   cost_monotone       = true;
    double hybrid_beta_eff     = 0.0;   // Effective ensemble weight used (0 if no ensemble available)
    bool   used_4d_traj        = false; // True when 4DEnVar EnsembleObsTrajectory was active
    double varbc_bias_const[4] = {0.0, 0.0, 0.0, 0.0}; // Posterior constant bias [K] per ABI channel
    int    outer_loops_run      = 0;    // Number of nonlinear outer loops executed
    int    n_huber_downweighted = 0;    // Observations smoothly down-weighted by Huber VarQC (w_i < 1.0)
    double cost_after_outer1    = 0.0;  // Variational cost J after outer loop 1
    bool   used_dual_res_4d     = false; // True when 4D-DualRes-EnVar coarse obs-space op ran
};

// Configuration for 2-Pass Multi-Scale Cascade (HRRR/RTMA-style variance-split synoptic + mesoscale DA)
struct MultiscaleCascadeConfig {
    double sfc_var_frac_p1       = 0.65;    // Pass 1 synoptic surface variance fraction f_1
    double sfc_var_frac_p2       = 0.35;    // Pass 2 mesoscale surface variance fraction f_2 (= 1 - f_1)
    double trop3d_var_frac_p1    = 0.75;    // Pass 1 lower-trop 3D variance fraction f_1
    double trop3d_var_frac_p2    = 0.25;    // Pass 2 lower-trop 3D variance fraction f_2 (= 1 - f_1)
    double pass2_max_z_agl_m     = 4500.0;  // Max AGL height [m] for Pass 2 3D obs (VAD/ACARS/RAOB)
    int    pass2_stride          = 2;       // Pass 2 3D horizontal stride (2 => 4 km on 2 km grid)
    int    pass2_nz_active       = 25;      // Pass 2 active vertical levels (k=0..24, z <= ~4.72 km)
    double pass2_sfc_horiz_loc_m = 22000.0; // Pass 2 native 2 km surface L_h [m]
    double pass2_syn_horiz_loc_m = 32000.0; // Pass 2 4 km lower-trop 3D L_h [m]
    double pass2_elev_barrier_m  = 180.0;   // Pass 2 surface/PBL elevation barrier scale [m]
    double pass2_sfc_corr_rad_m  = 12000.0; // Pass 2 surface obs spatial correlation radius [m]
    double pass2_ua_corr_rad_m   = 20000.0; // Pass 2 lower-trop 3D obs spatial correlation radius [m]
    int    pass2_outer_loops     = 1;       // Pass 2 outer loops
    int    pass2_max_cg_iters    = 45;      // Pass 2 max RPCG iterations
    double pass2_cg_rel_tol      = 0.01;    // Pass 2 RPCG relative tolerance
};

// Build variance-split Pass 1 and Pass 2 Balanced3DVarConfig from a base config
Balanced3DVarConfig make_pass1_cascade_config(
    const Balanced3DVarConfig& base_cfg,
    const MultiscaleCascadeConfig& mcfg = MultiscaleCascadeConfig{});
Balanced3DVarConfig make_pass2_cascade_config(
    const Balanced3DVarConfig& base_cfg,
    const MultiscaleCascadeConfig& mcfg = MultiscaleCascadeConfig{});

// Inflate Pass-1 observation errors by unresolved Pass-2 prior variance (sigma_{o,1}^2 = sigma_o^2 + sigma_{b2}^2)
// for Pass-2-eligible obs (T2m/Q2m/U10m/V10m and lower-trop U3D/V3D/T3D/Theta3D/Qv3D with z_agl <= pass2_max_z_agl_m)
// so Pass 1 + Pass 2 is mathematically free of obs-error double-counting.
std::vector<da::Observation> prepare_pass1_variance_split_obs(
    const Grid& grid,
    const ReferenceState& ref,
    const State& state,
    const std::vector<da::Observation>& obs,
    const Balanced3DVarConfig& base_cfg,
    const MultiscaleCascadeConfig& mcfg = MultiscaleCascadeConfig{},
    bool is_fgat = false);

// Filter observations strictly to Pass 2 mesoscale subset (T2m/Q2m/U10m/V10m + lower-trop 3D obs <= pass2_max_z_agl_m;
// excludes Psfc, ABI, MW_TB, GPSRO, IPW, AMV, and upper-level obs > pass2_max_z_agl_m).
std::vector<da::Observation> filter_pass2_mesoscale_obs(
    const Grid& grid,
    const std::vector<da::Observation>& obs,
    const MultiscaleCascadeConfig& mcfg = MultiscaleCascadeConfig{});

// Build Pass-2 FGAT trajectory by filtering Pass-2-eligible obs from `traj_p1` (preserving original obs errors)
// and shifting `yb_vals` by exact end-of-leg Pass-1 increment `dH^(1) = H(x^(1)(t_a)) - H(x^b(t_a))`.
bool build_pass2_shifted_fgat_trajectory(
    const Grid& grid,
    const da::EnsembleObsTrajectory& traj_p1,
    const da::EnsembleObsTrajectory& eval_before_p1,
    const da::EnsembleObsTrajectory& eval_after_p1,
    da::EnsembleObsTrajectory& traj_p2_out,
    const MultiscaleCascadeConfig& mcfg = MultiscaleCascadeConfig{});

// Evaluate H(state) for all observations in `obs` into an EnsembleObsTrajectory snapshot (for FGAT shift).
da::EnsembleObsTrajectory evaluate_obs_trajectory_snapshot(
    const Grid& grid,
    const ReferenceState& ref,
    const State& state,
    const std::vector<da::Observation>& obs);

// Deterministic Balanced GPU 3D-Var / Hybrid 3DEnVar / 4DEnVar (Gratton-Tshimanga monotone RPCG):
// Jointly assimilates Psfc, T2m, Q2m, U10m, V10m, U3D, V3D, T3D, Theta3D, Qv3D, GPS-IPW, and
// All-Sky GOES ABI (WV 6.2/6.9/7.3 um + IR 10.3 um) with optional Online VarBC and hybrid
// flow-dependent ensemble covariance B_hyb = (1-beta) U_s U_s^T + beta U_e U_e^T.
int apply_balanced_3dvar_deterministic(const Grid& grid,
                                       const ReferenceState& ref,
                                       const std::vector<da::Observation>& obs,
                                       State& state,
                                       const ffsl::Ffsl3DHelmholtz* helm = nullptr,
                                       const Balanced3DVarConfig& cfg = Balanced3DVarConfig{},
                                       Balanced3DVarStats* stats_out = nullptr,
                                       const ffsl::FfslView3D<double>* ext_rhs = nullptr,
                                       const ffsl::FfslView3D<double>* ext_dphi = nullptr,
                                       const State* ens_bg = nullptr,
                                       const da::EnsembleObsTrajectory* traj_4d = nullptr,
                                       VarBCState* varbc_state = nullptr);

// Algebraic adjoint verification for B^{1/2} and full U = K_bal B^{1/2}:
// Returns max relative adjoint error across B^{1/2} and K_bal * B^{1/2} (< 1e-12 in FP64).
double verify_balanced_3dvar_adjoint(const Grid& grid,
                                     const ReferenceState& ref,
                                     const State& state,
                                     const Balanced3DVarConfig& cfg = Balanced3DVarConfig{});

// Comprehensive Wave 2 discrete adjoint & TLM verification diagnostics:
// Checks static U_s, ensemble U_e, hybrid U_hyb, coastal mask isolation (0.0 leak in U_e),
// exact H_IPW adjoint, exact H_BT adjoint, and finite-difference TLM accuracy for H_BT.
struct HybridAdjointCheckResult {
    double err_B_half      = 0.0;
    double err_U_static    = 0.0;
    double err_U_ens       = 0.0;
    double err_U_hyb       = 0.0;
    double err_H_ipw       = 0.0;
    double err_H_bt        = 0.0;
    double err_H_bt_fd_tlm = 0.0;
    double coast_leak_U_e  = 0.0;
};

HybridAdjointCheckResult verify_hybrid_envar_and_obs_adjoints(
    const Grid& grid,
    const ReferenceState& ref,
    const State& state,
    const Balanced3DVarConfig& cfg = Balanced3DVarConfig{});

// Coastal-safe land soil (layers 0 & 1) and composite skin coupling to lowest-level atmospheric DA
// increment: applies `weight` (1.0 for direct DA; iau_hann_weight(step, N) for Bloom-Hann IAU) of
// total increment `dth0_4d(e, 0, j, i)` and shifts composite t_skin strictly by f_land * (t0_new - t0_old)
// (never overwrites warm-lake/snowy-coast composite t_skin).
void couple_soil_to_da_increment(const Grid& grid,
                                 const ReferenceState& ref,
                                 const View4D<Real>& dth0_4d,
                                 State& state,
                                 double weight = 1.0);

// Direct-DA overload (iau_steps == 0): computes dth0 = state.theta_p(e,0,j,i) - bg_thp0(e,j,i)
// from a compact 3D (ne, ny_tot, nx_tot) pre-DA k=0 snapshot and applies exact coastal coupling.
void couple_soil_from_bg_thp0(const Grid& grid,
                              const ReferenceState& ref,
                              const View3D<Real>& bg_thp0,
                              State& state,
                              double weight = 1.0);

// Load 2D GOES-IR brightness temperature [K] and 2D radar-echo protection mask (1 where column-max
// radar dBZ >= 10 dBZ, with 1D lat/lon gap-fill, 2-cell dilation, and optional fused_radar_path union)
// onto ECHO interior (ny, nx) for GSD Cloud Analysis (based on NOAA/GSD HRRR; 0 B 3D VRAM).
bool load_goes_ir_and_echo_mask(const std::string& path,
                                const Grid& grid,
                                View2D<float>& goes_ir_bt_out,
                                View2D<uint8_t>& radar_echo_mask_out,
                                const std::string& fused_radar_path = "");

// Extract LETKF observations (RadarU3D, RadarV3D, W3D, RadarDBZ) from a fused multi-radar CF-1.10 NetCDF-4 file
// (multi-radar 4D analyses, PyDDA, SAMURAI, FRACTL, etc.) using support_class-aware error scaling.
bool load_fused_radar_obs(const std::string& path,
                          const Grid& grid,
                          const FusedRadarConfig& rcfg,
                          std::vector<da::Observation>& obs_out);

// Optional warm-cycling / cold-start spin-up nudging from a fused multi-radar CF-1.10 NetCDF-4 file:
// Maps 3D reflectivity + optional dual-pol (zdr, kdp, rhohv) into P3 rain/ice/rime moments and
// gently nudges interior (qv, qr, nr, qi, qir, bir, ni) inside active radar echo.
bool apply_fused_radar_nudging(const std::string& path,
                               const Grid& grid,
                               const ReferenceState& ref,
                               const FusedRadarConfig& rcfg,
                               State& state);

// Full 3D Gridded DA: assimilates multi-radar 4D gridded (u, v, w) winds + optional dual-pol P3
// hydrometeors + updraft-core thermodynamic balance into deterministic (n_ens == 1) and ensemble
// (n_ens >= 2, exact spread-preserving mean increment) ECHO states. When helm != nullptr (FFSL),
// applies a SLEVE Sturm-Liouville Helmholtz continuity projection to prevent acoustic/gravity shocks.
bool apply_gridded_radar_da(const std::string& path,
                            const Grid& grid,
                            const ReferenceState& ref,
                            const GriddedDAConfig& gcfg,
                            State& state,
                            const ffsl::Ffsl3DHelmholtz* helm = nullptr,
                            GriddedDAStats* stats_out = nullptr,
                            const ffsl::FfslView3D<double>* ext_rhs = nullptr,
                            const ffsl::FfslView3D<double>* ext_dphi = nullptr);

// Guarded Pre-Forecast Radar Latent Heating IAU (LH-IAU):
// Pre-cycling ONLY (100% OFF during free forecast -> 0 B alloc, 0 kernels, 0.0 ms/step).
// Gently drives aloft mesoscale divergent ascent inside active >=25 dBZ stratiform/convective
// shields without eroding PBL/T2m/caps, overcooking active updrafts, or violating rho_dry / RH.
struct LatentHeatingIAUConfig {
    double duration_s    = 900.0;   // Pre-forecast ramp window [s] (hard-capped <= 3600 s)
    double end_time_s    = -1.0;    // Time separation [s] between start & end radar snapshots (<= 0 => duration_s)
    double max_rate_k_s  = 0.0012;  // Peak diabatic heating rate [K/s] (<= 0.072 K/step @ dt=60s)
    double min_dbz       = 25.0;    // Lower reflectivity gate [dBZ]
    double full_dbz      = 45.0;    // Reflectivity where Q reaches max_rate_k_s [dBZ]
    double z_agl_min_m   = 1200.0;  // Strict aloft-only floor [m AGL] (zero PBL/T2m/cap erosion)
    double z_agl_ramp_m  = 2000.0;  // Full aloft heating height [m AGL]
    double z_agl_top0_m  = 11000.0; // Start of upper-troposphere taper [m AGL]
    double z_agl_top1_m  = 14000.0; // Zero upper-troposphere cutoff [m AGL]
    double min_temp_k    = 210.0;   // Tropopause cold guard [K]
    double w_up_start    = 1.5;     // Start of updraft self-shutdown [m/s]
    double w_up_zero     = 3.0;     // Full updraft handoff to ECHO/P3 [m/s]
    double w_dn_zero     = -2.0;    // Full cold-pool downdraft cutoff [m/s]
    double w_dn_start    = -1.0;    // Start of downdraft taper [m/s]
    double max_cum_dth_k = 0.95;    // Baroclinic-safe cumulative leg warming cap [K]
    double cum_taper_k   = 0.35;    // Smooth taper width below max_cum_dth_k [K]
    double max_rh_cap    = 0.96;    // Companion RH-preserving qv cap (<= 0.96 * qsat_new)
    double tukey_frac    = 0.15;    // 15% cosine ramp-in / 15% cosine ramp-out
    // Phase 2: Guarded Sub-Cloud Evaporative Cold-Pool Nudging (pre-cycling --lh-iau-radar ONLY)
    // Disabled by default when Pass A/B already seeds qr so P3 rain evaporation is never double-counted.
    bool   enable_cold_pool_cooling = false;
    double cool_min_dbz             = 35.0;   // Heavy rain reflectivity gate [dBZ]
    double cool_full_dbz            = 50.0;   // Reflectivity for peak evap cooling rate [dBZ]
    double cool_max_rate_k_s        = 0.0025; // Peak sub-cloud cooling rate [K/s]
    double cool_min_temp_k          = 274.15; // Strictly below melting level (T > +1 C) [K]
    double cool_z_agl_max_m         = 2500.0; // Strict sub-cloud ceiling [m AGL]
    double cool_z_agl_taper_m       = 1800.0; // Start of sub-cloud upper taper [m AGL]
    double cool_rh_start            = 0.88;   // Subsaturated onset gate (exact 0 for RH >= 0.88)
    double cool_rh_full             = 0.72;   // Full cooling below this RH
    double cool_rh_cap              = 0.92;   // Wet-bulb moistening RH ceiling (<= 0.92)
    double cool_w_up_start          = 1.0;    // Start of updraft protection taper [m/s]
    double cool_w_up_zero           = 2.0;    // Exact 0 cooling in updrafts (w >= 2.0 m/s)
    double cool_max_cum_dth_k       = 0.8;    // Cumulative leg cooling cap |Delta theta| <= 0.8 K
    double cool_cum_taper_k         = 0.25;   // Smooth taper width approaching cool_max_cum_dth_k [K]
    // ICON-D2 clear-air false-storm suppression (strictly aloft >=1500 m, zero PBL cold-pool creation)
    bool   enable_clear_air_suppress = true;  // Gently dry false aloft storms where radar confirms <5 dBZ
    double clear_air_obs_max_dbz     = 5.0;   // Confirmed radar clear-air ceiling [dBZ] (> -900)
    double clear_air_mod_min_dbz     = 15.0;  // False model storm threshold [dBZ] (v5.4.3: aligned with FSS20(15))
    double clear_air_z_min_m         = 1500.0;// Strictly aloft [m AGL]
    double clear_air_target_rh       = 0.85;  // Target drying RH in false storms
    double clear_air_tau_s           = 600.0; // Exponential drying timescale [s]
    // v5.3.6: Guarded Cold-Start Stratiform (15..25 dBZ) Shield Maintenance (00-06h 1 mm QPF protection)
    bool   enable_stratiform_maint   = true;   // Maintain 15..25 dBZ aloft stratiform shields against dry-slot evaporation
    double strat_min_dbz             = 15.0;   // Lower stratiform reflectivity gate [dBZ] (< min_dbz=25)
    double strat_rate_scale          = 0.14;   // Max stratiform heating fraction of max_rate_k_s (<= 0.14 * max_rate_k_s)
    double strat_max_cum_dth_k       = 0.25;   // Strict stratiform cumulative warming ceiling [K] (zero high-CAPE detonation)
    double strat_w_up_zero           = 1.0;    // Shut off stratiform maintenance when w_c >= 1.0 m/s
    double strat_z_min_m             = 1500.0; // Strictly aloft [m AGL] (zero PBL/T2m/EML-cap impact)
    double strat_qv_tau_s            = 1800.0; // Sub-saturated qv maintenance timescale [s] toward RH_target = 0.86..0.93
    bool   strat_qv_cold_only        = false;  // Restrict stratiform qv maintenance to sub-freezing (T < 0 C) levels only
    // RAD-DA3: Strictly causal linear ramp-down 1 -> 0 from t0 over [0, duration_s] (HRRR DFI-TTEN)
    bool   decay_from_t0             = false;
};

class RadarLatentHeatingIAU {
public:
    RadarLatentHeatingIAU() = default;

    // Load 3D radar reflectivity (reflectivity / DBZH / dbz) onto ECHO interior (nz, ny, nx)
    // using MSL height binning. Allocates 0 B unless init() is called.
    bool init(const std::string& path,
              const Grid& grid,
              const LatentHeatingIAUConfig& cfg = LatentHeatingIAUConfig{});

    // Optional end-of-leg 3D radar reflectivity for smooth moving-storm linear interpolation
    // across a 15-min hand-holding leg (0 B VRAM when not called).
    bool set_end_reflectivity(const std::string& path, const Grid& grid);

    // Sub-hourly multi-waypoint 3D radar reflectivity streaming (e.g. 15-min MRMS over a 60-min leg).
    // Holds at most 2 slices (d_dbz_, d_dbz_end_) on GPU (0 B extra VRAM vs 2-file mode) and swaps
    // in-place across waypoint boundaries with graceful bridging if an intermediate file is unreadable.
    bool init_waypoints(const std::vector<std::pair<double, std::string>>& waypoints_s,
                        const Grid& grid,
                        const LatentHeatingIAUConfig& cfg = LatentHeatingIAUConfig{});

    // Apply one guarded LH-IAU step at [sim_time_s, sim_time_s + dt] right before dycore.step().
    // Returns true if heating was active on this step (caller should invalidate dycore halos).
    // Leaves Ffsl3DDycore::rho_dry_ and momentum/pressure fields untouched and never increases RH.
    bool apply_step(double sim_time_s,
                    double dt,
                    const Grid& grid,
                    const ReferenceState& ref,
                    State& state);

    bool is_active() const { return active_; }
    bool has_end_reflectivity() const { return d_dbz_end_.size() > 0; }
    double duration_s() const { return cfg_.duration_s; }
    int num_echo_cells() const { return n_echo_cells_; }
    size_t num_waypoints() const { return waypoints_.size(); }
    int num_waypoint_swaps() const { return n_swaps_; }
    size_t current_prev_waypoint() const { return wp_prev_idx_; }
    size_t current_next_waypoint() const { return wp_next_idx_; }
    const View3D<float>& dbz_view() const { return d_dbz_; }
    const View3D<float>& dbz_end_view() const { return d_dbz_end_; }
    const View4D<float>& cum_dth_view() const { return d_cum_dth_; }

private:
    bool active_ = false;
    int n_echo_cells_ = 0;
    LatentHeatingIAUConfig cfg_{};
    View3D<float> d_dbz_;     // (nz, ny, nx) start-of-bracket binned radar dBZ (-9999.0f = no coverage)
    View3D<float> d_dbz_end_; // Optional (nz, ny, nx) end-of-bracket binned radar dBZ (0 B when unset)
    View4D<float> d_cum_dth_; // (n_ens, nz, ny, nx) cumulative leg theta_p warming/cooling [K]
    std::vector<std::pair<double, std::string>> waypoints_; // Host-only sorted (time_s, path)
    size_t wp_prev_idx_ = 0;
    size_t wp_next_idx_ = 0;
    int n_swaps_ = 0;
};

// Runtime options for CF-1.10 ForecastWriter (compression, Lustre sync cadence, async queue depth)
struct ForecastWriterOptions {
    MembersExportMode members_mode = MembersExportMode::All;
    ForecastCompression compress = ForecastCompression::Deflate;
    OutputProfile out_profile = OutputProfile::Full;
    int sync_interval = 4;        // nc_sync every N frames (0 = sync only on close)
    size_t max_queue_depth = 2;   // Bounded FIFO depth for persistent async writer thread
};

// CF-1.10 NetCDF-4 Ensemble Forecast Writer (appends lead times along unlimited time dimension)
class ForecastWriter {
public:
    ForecastWriter() = default;
    ~ForecastWriter();

    ForecastWriter(const ForecastWriter&) = delete;
    ForecastWriter& operator=(const ForecastWriter&) = delete;

    bool create(const std::string& path,
                const CaseMetadata& meta,
                const Grid& grid,
                const State& state,
                const ForecastWriterOptions& opts);

    bool create(const std::string& path,
                const CaseMetadata& meta,
                const Grid& grid,
                const State& state,
                MembersExportMode members_mode) {
        ForecastWriterOptions opts;
        opts.members_mode = members_mode;
        return create(path, meta, grid, state, opts);
    }

    bool create(const std::string& path,
                const CaseMetadata& meta,
                const Grid& grid,
                const State& state,
                bool save_members = true) {
        ForecastWriterOptions opts;
        opts.members_mode = save_members ? MembersExportMode::All : MembersExportMode::None;
        return create(path, meta, grid, state, opts);
    }

    bool append_step(double sim_time_s,
                     const Grid& grid,
                     const ReferenceState& ref,
                     const State& state,
                     ensemble::EnsembleDiagnostics& diag,
                     bool skip_diag_compute = false);

    ForecastCompression active_compression() const { return active_compress_; }
    OutputProfile active_out_profile() const { return out_profile_; }

    void flush();
    void close();

private:
    struct PendingWriteJob {
        size_t t_idx = 0;
        double sim_time_s = 0.0;
        int ne = 0, ny = 0, nx = 0;
        float dx_m = 2000.0f, dy_m = 2000.0f;
        std::vector<std::pair<int, std::vector<float>>> fields2d;
        std::vector<std::pair<int, std::vector<float>>> fields3d;
        // Raw member slabs staged once for async PMM / Median / 40 km NMEP (+ reused for member_* export!)
        std::vector<float> mem_dbz;
        std::vector<float> mem_precip;
        std::vector<float> mem_uh25;
        bool write_mem_dbz = false;
        bool write_mem_precip = false;
    };

    void start_worker_();
    void stop_worker_();
    void worker_loop_();
    void execute_write_job_(PendingWriteJob&& job);

    int ncid_ = -1;
    MembersExportMode members_mode_ = MembersExportMode::All;
    ForecastCompression active_compress_ = ForecastCompression::Deflate;
    OutputProfile out_profile_ = OutputProfile::Full;
    int sync_interval_ = 4;
    size_t max_queue_depth_ = 2;
    int time_step_ = 0;
    GridConfig cfg_{};

    std::thread writer_thread_;
    std::mutex queue_mtx_;
    std::condition_variable cv_not_empty_;
    std::condition_variable cv_not_full_;
    std::condition_variable cv_idle_;
    std::deque<PendingWriteJob> job_queue_;
    bool writer_stop_ = false;
    bool writer_busy_ = false;
    std::atomic<bool> async_write_ok_{true};

    std::string stream_dir_;
    int stream_stride_ = 1;
    std::vector<float> stream_htopo_;

    // Reusable 2D scratch views for on-GPU ensemble reductions & fast contiguous float32 D2H staging
    using StageDev2D = Kokkos::View<float**, Kokkos::LayoutRight, MemSpace>;
#if defined(KOKKOS_ENABLE_CUDA)
    using StageHostMemSpace = Kokkos::CudaHostPinnedSpace;
#else
    using StageHostMemSpace = HostMemSpace;
#endif
    using StageHost2D = Kokkos::View<float**, Kokkos::LayoutRight, StageHostMemSpace>;

    static constexpr int STAGE_RING_N = 4;

    View2D<Real> tmp_mean_, tmp_spread_, tmp_prob_, tmp_u_hold_;
    View3D<Real> tmp_wspd_, tmp_precip_tot_;
    StageDev2D stage_d2d_ring_[STAGE_RING_N];
    StageHost2D stage_h2d_ring_[STAGE_RING_N];
#if defined(KOKKOS_ENABLE_CUDA)
    cudaStream_t io_stream_ = nullptr;
    cudaEvent_t pack_evts_[STAGE_RING_N] = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t d2h_evts_[STAGE_RING_N]  = {nullptr, nullptr, nullptr, nullptr};
#endif

    // NetCDF variable IDs
    int v_time_ = -1;
    int v_t2m_mean_ = -1, v_t2m_spr_ = -1;
    int v_q2m_mean_ = -1, v_q2m_spr_ = -1;
    int v_u10m_mean_ = -1, v_u10m_spr_ = -1;
    int v_v10m_mean_ = -1, v_v10m_spr_ = -1, v_wspd10m_mean_ = -1;
    int v_u500_mean_ = -1, v_v500_mean_ = -1;
    int v_pblh_mean_ = -1, v_hfx_mean_ = -1, v_lhfx_mean_ = -1, v_sw_down_mean_ = -1, v_t_skin_mean_ = -1;
    int v_lw_down_mean_ = -1, v_olr_mean_ = -1, v_p_sfc_mean_ = -1, v_mslp_mean_ = -1, v_snow_depth_m_mean_ = -1;
    int v_dbz_mean_ = -1, v_dbz_max_ = -1, v_dbz_1km_mean_ = -1, v_prob_dbz40_ = -1;
    int v_bt_ir103_mean_ = -1;
    int v_dbz_pmm_ = -1, v_dbz_med_ = -1, v_precip_pmm_ = -1;
    int v_nmep_dbz40_ = -1, v_nmep_dbz35_ = -1, v_nmep_uh75_ = -1, v_nmep_p10_ = -1;
    int v_uh_mean_ = -1, v_uh03_mean_ = -1, v_prob_uh75_ = -1;
    int v_swath_uh25_max_ = -1, v_swath_uh03_max_ = -1, v_swath_wup_max_ = -1, v_swath_wdn_max_ = -1;
    int v_cape_mean_ = -1, v_mlcape_mean_ = -1, v_sbcin_mean_ = -1, v_lcl_mean_ = -1, v_pwat_mean_ = -1;
    int v_srh01_mean_ = -1, v_srh03_mean_ = -1, v_shear06_mean_ = -1, v_stp_mean_ = -1, v_prob_stp1_ = -1;
    int v_gust_mean_ = -1, v_swath_gust_max_ = -1, v_prob_gust25_ = -1;
    int v_hail_max_ = -1, v_swath_hail_max_ = -1, v_hail_ke_max_ = -1, v_prob_hail25_ = -1;
    int v_ltng_mean_ = -1, v_swath_ltng_max_ = -1;
    int v_slr_mean_ = -1, v_ptype_mode_ = -1, v_prob_fzra_ = -1;
    int v_fzra_accum_mean_ = -1, v_snow_cm_mean_ = -1;
    int v_precip_mean_ = -1, v_precip_spr_ = -1, v_prob_p10_ = -1;
    int v_snow_mean_ = -1;
    int v_mem_t2m_ = -1, v_mem_wspd10m_ = -1, v_mem_dbz_ = -1, v_mem_precip_ = -1;
};

// Save / load full batched ensemble prognostic state for warm 6-min / hourly cycling.
// When ref != nullptr, stores the 1D ReferenceState (theta_bar/pi_bar) tables so loading onto
// a new cycle's ReferenceState automatically re-references (theta_p, pi_p) with exact total parity.
bool save_restart_netcdf(const std::string& path, const Grid& grid, const State& state,
                         const ReferenceState* ref = nullptr);
bool load_restart_netcdf(const std::string& path, const Grid& grid, State& state,
                         const ReferenceState* ref = nullptr,
                         bool* loaded_sfc_diag = nullptr);

// On-GPU P3-moment-aware simulated GOES ABI Band 13 (10.35 um) all-sky brightness temperature [K]
// (decoupled from EnVar abi_radiance_op.hpp; out_bt has haloed extent ny_tot x nx_tot).
void compute_bt_ir103_mean_2d(const Grid& grid, const ReferenceState& ref,
                              const State& state, View2D<Real>& out_bt);

// On-demand 0-B permanent-VRAM WMO HRRR 2D diagnostic fields (haloed extent ny_tot x nx_tot):
//   - compute_olr_mean_2d          : 5-band x 2-g correlated-k TOA outgoing longwave flux [W m^-2]
//   - compute_p_sfc_mean_2d        : exact hydrostatic surface air pressure [Pa]
//   - compute_mslp_mean_2d         : WMO/HRRR Shuell (1952) / Benjamin-Miller 150 m AGL MSLP [Pa]
//   - compute_snow_depth_m_mean_2d : physical land snowpack thickness snow_swe / rho_snow [m]
void compute_olr_mean_2d(const Grid& grid, const ReferenceState& ref,
                         const State& state, View2D<Real>& out_olr);
void compute_p_sfc_mean_2d(const Grid& grid, const ReferenceState& ref,
                           const State& state, View2D<Real>& out_psfc);
void compute_mslp_mean_2d(const Grid& grid, const ReferenceState& ref,
                          const State& state, View2D<Real>& out_mslp);
void compute_snow_depth_m_mean_2d(const Grid& grid, const State& state,
                                  View2D<Real>& out_snod);

// Ordered causal leg configuration for the in-process Pre-Forecast Boost Period (--boost-manifest).
struct BoostLegConfig {
    struct RadarWaypoint {
        double      time_min = -1.0;       // Offset from leg start [min] (<0 => uniform spacing across leg)
        std::string path;                  // 3D radar NetCDF-4 path
    };

    double      duration_min      = 0.0;   // Leg integration length [min]
    std::string obs_csv;                   // Optional leg observations CSV (time_s in [0, duration_min*60] for FGAT)
    std::string mrms_goes;                 // Optional leg-end Pass-A MRMS+GOES NetCDF-4
    std::string fused_radar;               // Optional leg-end Pass-B GriddedDA multi-radar NetCDF-4
    std::string lh_iau_radar;              // Optional start-of-leg LH-IAU radar NetCDF-4
    std::string lh_iau_radar_end;          // Optional end-of-leg LH-IAU radar NetCDF-4
    std::vector<RadarWaypoint> lh_iau_radar_waypoints; // Optional sub-hourly LH-IAU radar waypoints
    double      lh_iau_minutes    = -1.0;  // LH-IAU duration [min] (<0 => min(duration_min, 15))
    bool        use_fgat          = true;  // Evaluate H(x(t_obs)) along trajectory before leg-end 3D-Var
    bool        rapid_refresh     = false; // True for sub-hourly rapid-refresh legs (e.g., 30-min 02:30Z/03:00Z)
    std::string ecmwf_ens_path;            // Optional per-leg coarse ensemble NetCDF override
};

// Optional top-level metadata parsed from boost_manifest.json (100% backward-compatible with v1 manifests)
struct BoostManifestMeta {
    bool        rapid_refresh_final_hour = false;
    std::string ecmwf_ens_path;            // Parsed from "ecmwf_ens_nc" or "ecmwf_ens_path"
    int         ecmwf_ens_members        = 0;
    int         ecmwf_ens_stride         = 0;
};

// Scaling parameters for sub-hourly rapid-refresh legs (rapid_refresh || duration_min <= 35 min)
struct RapidRefreshScale {
    bool   is_rapid_refresh   = false;
    double lh_iau_dth_scale   = 1.0;   // min(1.0, duration_min / 60.0)
    double fgat_b_var_scale   = 1.0;   // sqrt(min(1.0, duration_min / 60.0))
    double mrms_interm_weight = 0.55;  // 0.40 on rapid-refresh intermediate leg, 0.55 standard
};

RapidRefreshScale compute_rapid_refresh_scale(const BoostLegConfig& leg);

// Parse JSON boost manifest: {"legs": [{duration_min, obs_csv, mrms_goes, fused_radar, lh_iau_radar, lh_iau_radar_end, lh_iau_minutes, use_fgat, rapid_refresh}], "ecmwf_ens_nc": ...}
bool load_boost_manifest(const std::string& path,
                         std::vector<BoostLegConfig>& legs_out,
                         BoostManifestMeta* meta_out = nullptr);

// Advance CaseMetadata solar clock and ISO-8601 valid_time_utc by delta_s seconds (used at boost -> forecast handoff).
void advance_case_metadata_time(CaseMetadata& meta, double delta_s);

}  // namespace echo::io
