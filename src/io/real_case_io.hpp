#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"

#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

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
// (supports CF-1.10 NetCDF-4 output from CMRA, PyDDA, SAMURAI, FRACTL, or radar mosaics).
struct FusedRadarConfig {
    int horiz_stride = 8;            // Thinning stride in radar grid x/y (~16 km superobs)
    int vert_stride = 2;             // Thinning stride in radar vertical z
    double min_dbz = 18.0;           // Minimum reflectivity [dBZ] to assimilate (excludes clutter)
    double sigma_uv_2plus = 3.0;     // Wind error [m/s] where support_class >= 2
    double sigma_uv_1dir  = 4.5;     // Wind error [m/s] where support_class == 1
    double sigma_w_2plus  = 2.0;     // Vertical velocity error [m/s] where support_class >= 2
    double sigma_w_1dir   = 3.5;     // Vertical velocity error [m/s] where support_class == 1
    double sigma_dbz      = 4.0;     // Reflectivity error [dBZ]
    bool assimilate_uv    = true;
    bool assimilate_w     = true;
    bool assimilate_dbz   = true;
    double nudge_weight   = 0.25;    // Gentle spin-up weight in [0, 1] for apply_fused_radar_nudging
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
    bool open(const std::string& path, const Grid& grid);
    void close();

    bool is_open() const { return ncid_ >= 0 && !times_s_.empty(); }
    int num_times() const { return static_cast<int>(times_s_.size()); }

    // Linearly interpolate LBC target state at sim_time_s onto state.lbc (on device)
    bool update(double sim_time_s, const ReferenceState& ref, State& state);

private:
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
    int n_rim_ = 0;
    int ny_syn_ = 0;
    int nx_syn_ = 0;
    struct CompactVarIds {
        int syn = -1, west = -1, east = -1, south = -1, north = -1;
    };
    CompactVarIds cv_u_{}, cv_v_{}, cv_th_{}, cv_qv_{}, cv_pi_{};

    int cached_idx_[2] = {-1, -1};
    CompactLBCField u_buf_[2];
    CompactLBCField v_buf_[2];
    CompactLBCField thp_buf_[2];
    CompactLBCField pip_buf_[2];
    CompactLBCField qv_buf_[2];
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

// Extract LETKF observations (U3D, V3D, W3D, RadarDBZ) from a fused multi-radar CF-1.10 NetCDF-4 file
// (CMRA, PyDDA, SAMURAI, FRACTL, etc.) using support_class-aware error scaling.
bool load_fused_radar_obs(const std::string& path,
                          const Grid& grid,
                          const FusedRadarConfig& rcfg,
                          std::vector<da::Observation>& obs_out);

// Optional warm-cycling / cold-start spin-up nudging from a fused multi-radar CF-1.10 NetCDF-4 file:
// Maps 3D reflectivity + optional dual-pol (zdr, kdp, rhohv) into P3 rain/ice/rime moments and
// gently nudges interior (u, v, w, qv, qr, nr, qi, qir, bir, ni) inside active radar echo.
bool apply_fused_radar_nudging(const std::string& path,
                               const Grid& grid,
                               const ReferenceState& ref,
                               const FusedRadarConfig& rcfg,
                               State& state);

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
                bool save_members = true);

    bool append_step(double sim_time_s,
                     const Grid& grid,
                     const ReferenceState& ref,
                     const State& state,
                     ensemble::EnsembleDiagnostics& diag);

    void flush();
    void close();

private:
    int ncid_ = -1;
    bool save_members_ = true;
    int time_step_ = 0;
    GridConfig cfg_{};
    std::thread writer_thread_;
    std::atomic<bool> async_write_ok_{true};
    std::string stream_dir_;
    int stream_stride_ = 1;
    std::vector<float> stream_htopo_;

    // Reusable 2D scratch views for on-GPU ensemble mean / spread / probability reductions
    View2D<Real> tmp_mean_, tmp_spread_, tmp_prob_;
    View3D<Real> tmp_wspd_, tmp_precip_tot_;

    // NetCDF variable IDs
    int v_time_ = -1;
    int v_t2m_mean_ = -1, v_t2m_spr_ = -1;
    int v_q2m_mean_ = -1, v_u10m_mean_ = -1, v_v10m_mean_ = -1, v_wspd10m_mean_ = -1;
    int v_u500_mean_ = -1, v_v500_mean_ = -1;
    int v_pblh_mean_ = -1, v_hfx_mean_ = -1, v_lhfx_mean_ = -1;
    int v_dbz_mean_ = -1, v_dbz_max_ = -1, v_dbz_1km_mean_ = -1, v_prob_dbz40_ = -1;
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

}  // namespace echo::io
