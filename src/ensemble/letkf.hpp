#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include <vector>

namespace echo::da {

enum class ObsType : int {
    T2m      = 0,  // SWOB-ML / METAR / Buoy 2-meter temperature [K]
    Q2m      = 1,  // SWOB-ML / METAR / Buoy 2-meter mixing ratio [kg kg^-1]
    U10m     = 2,  // SWOB-ML / Buoy 10-meter u-wind [m s^-1]
    V10m     = 3,  // SWOB-ML / Buoy 10-meter v-wind [m s^-1]
    Theta3D  = 4,  // Upper-air / sounding potential temperature [K]
    Qv3D     = 5,  // Upper-air / sounding water vapor mixing ratio [kg kg^-1]
    U3D      = 6,  // Upper-air / fused-radar 3D u-wind [m s^-1]
    V3D      = 7,  // Upper-air / fused-radar 3D v-wind [m s^-1]
    RadarDBZ = 8,  // 3D Radar reflectivity [dBZ] (via P3 forward operator)
    W3D      = 9,  // Fused multi-radar 3D vertical air velocity [m s^-1]
    T3D      = 10, // AMDAR aircraft / radiosonde 3D air temperature [K]
    Psfc     = 11, // Station surface pressure [Pa] at station elevation z_m [m MSL]
    RadarU3D = 12, // Storm-scale fused multi-radar 3D u-wind [m s^-1] (radar localization)
    RadarV3D = 13, // Storm-scale fused multi-radar 3D v-wind [m s^-1] (radar localization)
    Ceil      = 14, // METAR/SWOB ceilometer cloud-base height [m AGL] (cloud analysis only)
    ClrSky    = 15, // METAR/SWOB confirmed clear-sky below ceiling [m AGL] (cloud analysis only)
    IPW       = 16, // GNSS / GPS-IPW column-integrated precipitable water [mm == kg m^-2]
    ABI_WV62  = 17, // GOES-16/18 ABI Band 8 (6.19 um upper-trop WV) brightness temp [K]
    ABI_WV69  = 18, // GOES-16/18 ABI Band 9 (6.95 um mid-trop WV) brightness temp [K]
    ABI_WV73  = 19, // GOES-16/18 ABI Band 10 (7.34 um lower-mid WV) brightness temp [K]
    ABI_IR103 = 20, // GOES-16/18 ABI Band 13 (10.35 um clean IR window) brightness temp [K]
    GPSRO     = 21, // COSMIC-2 / MetOp / Spire GNSS-RO bending angle alpha [rad] (z_m = impact_height_m)
    MW_TB     = 22  // ATMS / MHS / GMI all-sky microwave brightness temp Tb [K] (z_m = channel_id 0..5)
};

enum class ObsSourceClass : int {
    Standard  = 0,  // SWOB-ML, METAR, Buoy, RAOB, AMDAR, Fused Radar
    GoesAMV   = 1,  // GOES-16/18 Atmospheric Motion Vectors (QI + height-assignment error inflation)
    Mesonet   = 2,  // High-density Mesonets (exposure QC + 10-15 km buddy thinning + coastal isolation)
    GpsIPW    = 3,  // GNSS / SuomiNet GPS-IPW column precipitable water
    GoesABI   = 4,  // GOES-16/18 ABI all-sky infrared / water-vapor radiances
    GpsRO     = 5,  // COSMIC-2 / NESDIS GNSS Radio Occultation bending angles
    MwSounder = 6,  // JPSS ATMS / MetOp MHS cross-track all-sky microwave sounders
    MwConical = 7   // GPM GMI conical-scanning all-sky microwave imager (pure-V pol)
};

ECHO_INLINE bool is_abi_obs(ObsType t) {
    const int iv = static_cast<int>(t);
    return iv >= static_cast<int>(ObsType::ABI_WV62) && iv <= static_cast<int>(ObsType::ABI_IR103);
}

ECHO_INLINE int abi_channel_index(ObsType t) {
    if (!is_abi_obs(t)) return -1;
    return static_cast<int>(t) - static_cast<int>(ObsType::ABI_WV62);
}

ECHO_INLINE bool is_gpsro_obs(ObsType t) {
    return t == ObsType::GPSRO;
}

ECHO_INLINE bool is_mw_obs(ObsType t) {
    return t == ObsType::MW_TB;
}

ECHO_INLINE bool is_col_jac_obs(ObsType t) {
    return is_abi_obs(t) || is_gpsro_obs(t) || is_mw_obs(t);
}

// Single observation record (POD struct safe for Kokkos device views)
struct Observation {
    Real x_m = Real(0.0);         // Grid-relative x coordinate [m] from west interior edge
    Real y_m = Real(0.0);         // Grid-relative y coordinate [m] from south interior edge
    Real z_m = Real(2.0);         // Height above ground [m] (or MSL for upper-air/Psfc)
    Real value = Real(0.0);       // Observed physical value
    Real error_std = Real(1.0);   // Observation error standard deviation sigma_o
    Real land_mask = Real(1.0);   // Station surface type: 1.0 = land (SWOB), 0.0 = water (buoy)
    int type = 0;                 // static_cast<int>(ObsType)
    Real time_s = Real(0.0);      // Observation timestamp [s] for 4D-LETKF / 4DEnVar asynchronous DA
    Real quality = Real(100.0);   // Quality indicator: AMV QI [0..100], Mesonet exposure score [0..100]
    Real aux_param = Real(0.0);   // Obs-specific aux: ABI satellite zenith [deg], AMV sigma_z [m]
    int  source_class = 0;        // static_cast<int>(ObsSourceClass)
};

struct LETKFConfig {
    double horiz_loc_m = 40000.0;   // Gaspari-Cohn half-width R_h [m] (cutoff = 2 * R_h)
    double vert_loc_m  = 3000.0;    // Gaspari-Cohn vertical half-width R_z [m]
    double mult_inflation = 1.05;   // Baseline multiplicative covariance inflation rho >= 1.0
    bool adaptive_inflation = true; // Desroziers et al. (2005) online adaptive inflation
    double max_adaptive_inflation = 1.50; // Upper cap on adaptive inflation factor
    double adaptive_blend = 0.70;         // Blend weight toward Desroziers innovation estimate in [0, 1]
    double rtps_alpha = 0.70;       // Relaxation-to-Prior-Spread alpha in [0, 1] (Whitaker & Hamill 2012)
    double qc_sigma = 5.0;          // Innovation gross-error rejection threshold
    bool mask_aware_surface = true; // Prevent land SWOB obs from smearing across warm Great Lakes water
    bool hydrostatic_rebalance = true; // Recompute discrete hydrostatic pi_p after analysis update
    bool assimilate_hydrometeors = true; // Update qr/qi when radar obs are present
    bool assimilate_w = true;            // Update interior vertical velocity w (fused multi-radar wind)
    int weight_stride_xy = 1;            // Coarse-grid weight interpolation stride in x/y (e.g. 4 -> 16x fewer eigensolves)
    int weight_stride_z  = 1;            // Coarse-grid weight interpolation stride in z (e.g. 2 -> 32x total speedup)
    // Obs-type-adaptive localization (DWD ICON-D2 KENDA / HRRR GSI-EnKF):
    // When enabled, overrides (horiz_loc_m, vert_loc_m) per obs class so noisy 2m surface obs
    // stay confined to the PBL while synoptic Psfc/RAOB/AMDAR update broad fronts cleanly.
    bool adaptive_obs_loc = false;
    double radar_horiz_loc_m = 16000.0;  // RadarDBZ / W3D horizontal half-width [m]
    double radar_vert_loc_m  = 2500.0;   // RadarDBZ / W3D vertical half-width [m]
    double sfc_horiz_loc_m   = 80000.0;  // T2m / Q2m / U10m / V10m horizontal half-width [m]
    double sfc_vert_loc_m    = 900.0;    // T2m / Q2m / U10m / V10m PBL-confined vertical half-width [m]
    double ua_horiz_loc_m    = 200000.0; // Psfc / RAOB / AMDAR synoptic horizontal half-width [m]
    double ua_vert_loc_m     = 3500.0;   // Psfc / RAOB / AMDAR vertical half-width [m]
    double psfc_max_dz_m     = 300.0;    // Max |z_stn - h_topo| elevation QC for Psfc [m]
};

struct LETKFStats {
    int total_obs = 0;
    int assimilated_obs = 0;
    int assimilated_psfc = 0;
    int rejected_qc = 0;
    double prior_rmse = 0.0;
    double posterior_rmse = 0.0;
    double mean_prior_spread = 0.0;
    double mean_posterior_spread = 0.0;
    double applied_inflation = 1.0;  // Effective multiplicative inflation applied (incl. Desroziers)
    double prior_chi2 = 0.0;         // Dimensionless macro-averaged prior innovation chi^2 = <d^2 / (sig_b^2 + sig_o^2)>
    double posterior_chi2 = 0.0;     // Dimensionless macro-averaged posterior residual chi^2
    double applied_rtps_alpha = 0.0; // Effective spread-skill-adapted RTPS alpha in [0.50, 0.95] (or 0 if disabled)
};

// 4D-LETKF asynchronous observation-space trajectory buffer (Hunt et al. 2007):
// Evaluates H(x^b_e(t_m)) on-the-fly at each observation's exact timestamp t_m during
// the ensemble forward integration, then assimilates all time slots simultaneously at t_a.
struct EnsembleObsTrajectory {
    std::vector<Observation> obs_host;
    View1D<Observation> obs_dev;
    View2D<Real> yb_vals;     // (n_obs, n_ens) recorded H(x^b_e(t_m))
    View1D<int> recorded;     // (n_obs) 1 once H(x^b_e(t_m)) has been recorded
    int n_obs = 0;
    int n_ens = 0;

    EnsembleObsTrajectory() = default;
    EnsembleObsTrajectory(const std::vector<Observation>& obs, int ensemble_members);

    // Count how many observations have been recorded along the forecast trajectory
    int count_recorded() const;
};

// Record H(x^b_e(sim_time_s)) for all unrecorded obs with |obs.time_s - sim_time_s| <= slot_half_width_s
int record_obs_slot(const Grid& grid, const ReferenceState& ref,
                    const State& state, double sim_time_s,
                    double slot_half_width_s,
                    EnsembleObsTrajectory& traj);

// 4D-LETKF asynchronous assimilation using pre-recorded multi-time H(x^b_e(t_m)) trajectory
LETKFStats assimilate_4d_letkf(const Grid& grid, const ReferenceState& ref,
                               const LETKFConfig& cfg,
                               const EnsembleObsTrajectory& traj,
                               State& state);

// Shared Suspect-Only Spatial Buddy Check + SPD-Preserving Huber VarQC (callable by LETKF & 3D-Var):
//   - Buddy check triggers strictly when |d|/sig_tot > c_huber (default 2.5); honors any pre-set qc_ok[m]==0.
//   - Same-ObsType neighbors within R_bud (120 km Psfc/UA, 60 km Sfc matching land_mask, |dz| <= 500 m):
//     >= 2 buddies -> median + 1.4826*MAD: reject if |d - d_bud| > 3.5*s_bud, else rescue up to c_gross_rescued.
//     <  2 buddies (or radar obs) -> c_gross_isolated * sig_tot gross gate.
//   - Passing obs receive w_H = (z <= c_huber) ? 1.0 : c_huber / z in (0, 1] (R_eff^{-1} = w_H * sig_o^{-2}).
// Returns the count of passing observations.
int apply_buddy_and_huber_qc(const std::vector<Observation>& obs,
                             const std::vector<double>& bg_vals,
                             const std::vector<double>& sig_b,
                             const Grid& grid,
                             const View2D<Real>& land_mask,
                             std::vector<uint8_t>& qc_ok,
                             std::vector<double>& huber_weight,
                             double c_huber = 2.5,
                             double c_gross_rescued = 8.0,
                             double c_gross_isolated = 5.0);

// Custom GPU-native Kokkos Local Ensemble Transform Kalman Filter (Hunt, Kostelich & Szunyogh 2007):
//  - Zero external linear-algebra dependencies (self-contained in-register symmetric Jacobi eigensolver)
//  - Mask-aware Gaspari-Cohn horizontal/vertical localization
//  - Supports SWOB-ML surface obs, Great Lakes buoys, upper-air sondes, and P3 3D radar dBZ
//  - Applies RTPS inflation and discrete hydrostatic rebalance to prevent acoustic shockwaves
LETKFStats assimilate_letkf(const Grid& grid, const ReferenceState& ref,
                            const LETKFConfig& cfg,
                            const std::vector<Observation>& obs_host,
                            State& state);

// Incremental Analysis Update (IAU) tendency buffer (Bloom et al. 1996 cosine-bell / Hann weights):
// Stores total analysis increment (x_a - x_b) and applies smooth sin^2 weights summing strictly to 1.0.
struct IAUIncrement {
    View4D<Real> du, dv, dw, dtheta_p, dpi_p, dqv;
    int n_steps = 1;
    bool stores_total_increment = false;
    mutable int applied_steps = 0;

    IAUIncrement() = default;
    explicit IAUIncrement(const GridConfig& cfg, int steps = 10);
};

// Exact normalized Bloom-Hann (sin^2) IAU step weight for 1-based step s in [1..n_steps]:
//   sum_{s=1}^N w_s === 1.0 identically for all N >= 1.
double iau_hann_weight(int step_1based, int n_steps);

// Enforce exact discrete vertical hydrostatic balance on pi_p.
// When anchor_surface == true (e.g. after assimilating Psfc obs), anchors at k=0 so
// barotropic surface-pressure increments survive rebalancing intact; otherwise preserves
// top-down model-top anchoring.
void hydrostatic_rebalance(const Grid& grid, const ReferenceState& ref, State& state,
                           bool anchor_surface = false);

// Compute total IAU increment (analysis - background) on device (weighted by Bloom-Hann at apply time)
void compute_iau_increment(const State& bg, const State& analysis, IAUIncrement& inc);

// In-place swap helper when inc holds background x_b and state holds analysis x_a:
// writes total (x_a - x_b) into inc and rewinds state back to x_b in one coalesced pass.
void init_iau_from_analysis(const Grid& grid, State& state, IAUIncrement& inc);

// Apply one step of the IAU increment to the evolving ensemble state (step_1based < 1 auto-increments)
void apply_iau_step(const Grid& grid, const IAUIncrement& inc, State& state, int step_1based = -1);

}  // namespace echo::da
