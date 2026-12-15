#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "dynamics/gale/gale_types.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace echo::gale {

// =============================================================================
// 1. Sparse 500 m Active-Storm Hazard Canvas (GALE Section 2.4 & Table 2)
//    Keyed by active 2 km tile ID (ty * ntx + tx). Each allocated tile holds a
//    64 x 64 (500 m sub-grid of a 16 x 16 2 km tile) block of 4 FP32 fields:
//      1. Max surface hail diameter D_sfc [mm]
//      2. Peak oblique hail impact kinetic energy E_k [J]
//      3. Peak 2-5 km Updraft Helicity UH [m^2 s^-2]
//      4. Peak downdraft outflow momentum flux rho * w_dn * |u_h| [Pa]
//    Tiles are allocated ONLY when active convection or hail enters them.
// =============================================================================
struct HazardTile500m {
    static constexpr int SUB_FACTOR = 4;                  // 2 km -> 500 m (4x4 sub-cells)
    static constexpr int SUB_N      = TILE_N * SUB_FACTOR; // 64
    static constexpr int SUB_N2     = SUB_N * SUB_N;       // 4096

    std::array<float, SUB_N2> max_hail_diam_mm{};      // D_sfc [mm]
    std::array<float, SUB_N2> max_hail_ke{};           // Oblique impact kinetic energy E_k [J]
    std::array<float, SUB_N2> max_uh_2_5{};            // Peak 2-5 km UH [m^2 s^-2]
    std::array<float, SUB_N2> max_outflow_mom_flux{};  // Peak rho * w_dn * |u_h| [Pa]
};
static_assert(sizeof(HazardTile500m) == 4u * 4096u * sizeof(float),
              "HazardTile500m must be exactly 64 KB (4 FP32 64x64 fields)");

struct HazardCanvasMemoryReport {
    size_t active_tiles           = 0;
    size_t total_tiles            = 0;
    size_t allocated_bytes        = 0;
    size_t dense_equivalent_bytes = 0;
    double active_fraction        = 0.0;
    double memory_savings_ratio   = 1.0;
};

class SparseHazardCanvas500m {
public:
    SparseHazardCanvas500m() = default;
    SparseHazardCanvas500m(int nx, int ny, double dx, double dy,
                           bool periodic_x = true, bool periodic_y = true);

    void init(int nx, int ny, double dx, double dy,
              bool periodic_x = true, bool periodic_y = true);
    void clear();

    // Deposit a fallen hailstone onto the 500 m sub-grid (allocates tile only if D > 0 or E_k > 0)
    void deposit_hail(double x_m, double y_m, float diam_mm, float ke_j);

    // Deposit UH / outflow momentum flux at a physical location if above active-storm thresholds
    void deposit_convective(double x_m, double y_m, float uh_2_5, float outflow_flux_pa,
                            float uh_thresh = 25.0f, float outflow_thresh = 10.0f);

    // Scan 3D State for 2-5 km UH and downdraft outflow momentum flux rho * w_dn * |u_h|
    // and populate ONLY tiles exceeding active convection thresholds
    void update_convective_swaths(const Grid& grid, const ReferenceState& ref,
                                  const State& state, int ens_idx = 0,
                                  float uh_thresh = 25.0f, float outflow_thresh = 10.0f);

    // Point queries (returns 0.0f for unallocated clear-air tiles)
    float query_hail_mm(double x_m, double y_m) const;
    float query_hail_ke(double x_m, double y_m) const;
    float query_uh_2_5(double x_m, double y_m) const;
    float query_outflow_flux(double x_m, double y_m) const;

    // Global summary maxima across all allocated tiles
    float max_hail_diam_mm() const;
    float max_hail_ke() const;
    float max_uh_2_5() const;
    float max_outflow_flux() const;

    // Sparse memory-usage audit
    HazardCanvasMemoryReport memory_report() const;

    int    nx() const { return nx_; }
    int    ny() const { return ny_; }
    int    ntx() const { return ntx_; }
    int    nty() const { return nty_; }
    double sub_dx() const { return sub_dx_; }
    double sub_dy() const { return sub_dy_; }

    const std::unordered_map<uint64_t, HazardTile500m>& tiles() const { return tiles_; }

private:
    int    nx_         = 0;
    int    ny_         = 0;
    int    ntx_        = 0;
    int    nty_        = 0;
    double dx_         = 2000.0;
    double dy_         = 2000.0;
    double sub_dx_     = 500.0;
    double sub_dy_     = 500.0;
    bool   periodic_x_ = true;
    bool   periodic_y_ = true;

    std::unordered_map<uint64_t, HazardTile500m> tiles_;

    // Reusable GPU/host scratch buffers for zero-3D-copy convective swath scans
    // (allocated lazily on first update_convective_swaths call)
    View2D<float>        d_uh_2d_;
    View2D<float>        d_of_2d_;
    View1D<uint8_t>      d_tile_active_;
    HostView1D<uint8_t>  h_tile_active_;
    View1D<int>          d_active_ids_;
    HostView1D<int>      h_active_ids_;
    View2D<float>        d_tile_uh_;
    HostView2D<float>    h_tile_uh_;
    View2D<float>        d_tile_of_;
    HostView2D<float>    h_tile_of_;

    bool map_coords(double x_m, double y_m, uint64_t& key, int& local_idx) const;
};

// =============================================================================
// 2. Exact P3 Hail Physics (Kumjian-Lombardo Riming + Rasmussen-Heymsfield Eq. 13)
//    All formulas are ECHO_INLINE in FP64 with exact SI units.
// =============================================================================
namespace hail_phys {

inline constexpr double rho_h    = 900.0;       // Hailstone density [kg m^-3]
inline constexpr double c_w      = 4186.0;      // Specific heat of liquid water [J kg^-1 K^-1]
inline constexpr double T0       = phys::T0;    // 273.15 K
inline constexpr double Lv       = phys::Lv;    // 2.501e6 J kg^-1
inline constexpr double Lf       = phys::Lf;    // 3.337e5 J kg^-1
inline constexpr double Pr       = 0.71;        // Prandtl number of air
inline constexpr double Sc       = 0.60;        // Schmidt number of water vapor in air
inline constexpr double es_0     = 611.2;       // Saturation vapor pressure at 0 C [Pa] (Bolton 1980)
inline constexpr double cd_hail0 = 0.55;        // Asymptotic spherical hailstone drag coefficient
inline constexpr double delta0   = 5.83;        // Bohm (1989) boundary-layer drag parameter

// Air dynamic viscosity mu_a(T) [Pa s]
ECHO_INLINE double air_dynamic_viscosity(double T) {
    const double T_safe = (T > 150.0) ? T : 150.0;
    return 1.718e-5 * Kokkos::pow(T_safe / T0, 0.75);
}

// Air thermal conductivity k_a(T) [W m^-1 K^-1]
ECHO_INLINE double air_thermal_conductivity(double T) {
    return 0.0243 + 7.5e-5 * (T - T0);
}

// Diffusivity of water vapor in air D_v(T, p) [m^2 s^-1]
ECHO_INLINE double vapor_diffusivity(double T, double p) {
    const double T_safe = (T > 150.0) ? T : 150.0;
    const double p_safe = (p > 1000.0) ? p : 1000.0;
    return 2.11e-5 * Kokkos::pow(T_safe / T0, 1.94) * (101325.0 / p_safe);
}

// 0 C ice-surface saturation vapor density rho_{vs,0} [kg m^-3]
ECHO_INLINE double rho_vs_zero_c() {
    return es_0 / (phys::Rv * T0);
}

// Bohm / Rasmussen-Heymsfield density-adjusted hailstone terminal velocity v_t(D, rho_a, T) [m s^-1]
// Also outputs exact Reynolds number Re = rho_a * v_t * D / mu_a.
ECHO_INLINE double hail_terminal_velocity(double D, double rho_a, double T,
                                          double& Re_out, double rho_ice = rho_h) {
    if (D <= 1.0e-6 || rho_a <= 1.0e-4) {
        Re_out = 0.0;
        return 0.0;
    }
    const double mu_a = air_dynamic_viscosity(T);
    // Best (Davies) number X = (4/3) * rho_ice * rho_a * g * D^3 / mu_a^2
    const double X = (4.0 / 3.0) * rho_ice * rho_a * phys::g * (D * D * D) / (mu_a * mu_a);
    const double d02 = delta0 * delta0;
    const double arg = 1.0 + (4.0 * Kokkos::sqrt(X)) / (d02 * Kokkos::sqrt(cd_hail0));
    const double rt  = Kokkos::sqrt(arg) - 1.0;
    const double Re  = 0.25 * d02 * rt * rt;
    Re_out = Re;
    return (Re * mu_a) / (rho_a * D);
}

// Rasmussen-Heymsfield ventilation factors f_h and f_v (Eq. 13)
ECHO_INLINE double ventilation_heat(double Re) {
    return 0.78 + 0.308 * Kokkos::cbrt(Pr) * Kokkos::sqrt((Re > 0.0) ? Re : 0.0);
}

ECHO_INLINE double ventilation_vapor(double Re) {
    return 0.78 + 0.308 * Kokkos::cbrt(Sc) * Kokkos::sqrt((Re > 0.0) ? Re : 0.0);
}

// Warm-rain accretion mass rate (dm/dt)_acc [kg s^-1] and heat transfer Q_dot_acc [W]
ECHO_INLINE double warm_rain_accretion_heat_w(double D, double T, double rho_a,
                                              double qr, double vt_hail) {
    if (T <= T0 || qr <= 0.0 || D <= 1.0e-6) return 0.0;
    const double rho_fac = Kokkos::sqrt(1.225 / ((rho_a > 0.05) ? rho_a : 0.05));
    const double vt_rain = (5.0 * rho_fac < 8.5) ? (5.0 * rho_fac) : 8.5;
    const double dv = vt_hail - vt_rain;
    if (dv <= 0.0) return 0.0;
    const double dm_dt_acc = 0.25 * phys::pi_num * (D * D) * rho_a * qr * dv;
    return c_w * (T - T0) * dm_dt_acc;
}

// Exact Rasmussen-Heymsfield (1987) below-freezing-level (T > T0) melting rate dD/dt [m s^-1] (Eq. 13):
//   dD/dt|_melt = - 4 * max(f_h k_a (T - T0) + f_v L_v D_v (rho_v - rho_{vs,0}) + Q_acc / (2 pi D), 0)
//                   / (rho_h L_f D)
ECHO_INLINE double rasmussen_heymsfield_melting_dD_dt(double D, double T, double p,
                                                      double rho_a, double qv, double qr,
                                                      double rho_ice = rho_h) {
    if (T <= T0 || D <= 1.0e-6) return 0.0;
    double Re = 0.0;
    const double vt    = hail_terminal_velocity(D, rho_a, T, Re, rho_ice);
    const double fh    = ventilation_heat(Re);
    const double fv    = ventilation_vapor(Re);
    const double ka    = air_thermal_conductivity(T);
    const double Dv    = vapor_diffusivity(T, p);
    const double rho_v = rho_a * ((qv > 0.0) ? qv : 0.0);
    const double rvs0  = rho_vs_zero_c();
    const double q_acc = warm_rain_accretion_heat_w(D, T, rho_a, qr, vt);

    const double term_cond = fh * ka * (T - T0);
    const double term_evap = fv * Lv * Dv * (rho_v - rvs0);
    const double term_acc  = q_acc / (2.0 * phys::pi_num * D);
    const double bracket   = term_cond + term_evap + term_acc;
    if (bracket <= 0.0) return 0.0;
    return -4.0 * bracket / (rho_ice * Lf * D);
}

// Kumjian-Lombardo (2020) supercooled riming growth rate dD/dt [m s^-1] (T < T0)
// with Schumann-Ludlam wet-growth shedding cap.
ECHO_INLINE double kumjian_lombardo_riming_dD_dt(double D, double T, double p,
                                                 double rho_a, double qv,
                                                 double qc, double qr, double qi,
                                                 bool& is_wet_growth,
                                                 double rho_ice = rho_h) {
    is_wet_growth = false;
    if (T >= T0 || D <= 1.0e-6) return 0.0;

    double Re = 0.0;
    const double vt = hail_terminal_velocity(D, rho_a, T, Re, rho_ice);
    const double qc_pos = (qc > 0.0) ? qc : 0.0;
    const double qr_pos = (qr > 0.0) ? qr : 0.0;
    const double qi_pos = (qi > 0.0) ? qi : 0.0;

    // Dry liquid collection efficiencies (cloud droplets ~0.85, supercooled raindrops ~1.0)
    constexpr double Ec = 0.85;
    constexpr double Er = 1.00;
    const double dD_dry_liq = (vt * rho_a * (Ec * qc_pos + Er * qr_pos)) / (2.0 * rho_ice);

    // Schumann-Ludlam wet-growth heat dissipation ceiling
    const double fh    = ventilation_heat(Re);
    const double fv    = ventilation_vapor(Re);
    const double ka    = air_thermal_conductivity(T);
    const double Dv    = vapor_diffusivity(T, p);
    const double rho_v = rho_a * ((qv > 0.0) ? qv : 0.0);
    const double rvs0  = rho_vs_zero_c();

    const double q_diss = fh * ka * (T0 - T) + fv * Lv * Dv * (rvs0 - rho_v);
    const double L_eff  = ((Lf + c_w * (T - T0)) > 0.5 * Lf) ? (Lf + c_w * (T - T0)) : (0.5 * Lf);
    const double dD_sl  = (q_diss > 0.0) ? (4.0 * q_diss / (rho_ice * L_eff * D)) : 0.0;

    double dD_liq = dD_dry_liq;
    double Ei = 0.08;
    if (dD_dry_liq > dD_sl) {
        is_wet_growth = true;
        // Spongy wet-growth liquid retention (~30% unfrozen water inside porous ice lattice)
        // capped above the Rasmussen-Heymsfield wet-growth torus shedding limit
        constexpr double inv_1m_fw = 1.0 / (1.0 - 0.30);
        const double dD_wet_cap = dD_sl * inv_1m_fw;
        dD_liq = (dD_dry_liq < dD_wet_cap) ? dD_dry_liq : dD_wet_cap;
        Ei = 0.50;  // Wet hailstone collects supercooled snow/graupel efficiently
    }
    const double dD_ice = (vt * rho_a * Ei * qi_pos) / (2.0 * rho_ice);
    return dD_liq + dD_ice;
}

// Total diameter tendency dD/dt [m s^-1] combining Kumjian-Lombardo riming and Eq. (13) melting
ECHO_INLINE double total_hail_dD_dt(double D, double T, double p, double rho_a,
                                    double qv, double qc, double qr, double qi,
                                    bool& is_wet_growth, double rho_ice = rho_h) {
    if (T < T0) {
        return kumjian_lombardo_riming_dD_dt(D, T, p, rho_a, qv, qc, qr, qi, is_wet_growth, rho_ice);
    }
    is_wet_growth = false;
    return rasmussen_heymsfield_melting_dD_dt(D, T, p, rho_a, qv, qr, rho_ice);
}

// Single-stone oblique surface impact kinetic energy E_k = 0.5 * m * (v_t^2 + u_h^2) [J]
ECHO_INLINE double oblique_impact_ke_j(double D, double vt_sfc, double u_sfc, double v_sfc,
                                       double rho_ice = rho_h) {
    const double mass = (phys::pi_num / 6.0) * rho_ice * (D * D * D);
    const double v2   = vt_sfc * vt_sfc + u_sfc * u_sfc + v_sfc * v_sfc;
    return 0.5 * mass * v2;
}

}  // namespace hail_phys

// =============================================================================
// 3. One-Way Diagnostic 3D P3 Hail Trajectory Tracker (GaleHailTracker)
// =============================================================================
struct HailTrackerConfig {
    double seed_w_min_ms      = 4.0;      // Min updraft w [m/s] for embryo seeding
    double seed_T_max_k       = 273.15;   // Supercooled ceiling [K]
    double seed_T_min_k       = 233.15;   // Homogeneous freezing floor [K]
    double seed_ql_min_kgkg   = 1.0e-4;   // Min supercooled liquid (qc + qr) [kg/kg]
    double embryo_d_min_mm    = 5.0;      // Min initial embryo diameter [mm]
    double embryo_d_max_mm    = 8.0;      // Max initial embryo diameter [mm]
    int    embryos_per_cell   = 2;        // Stratified embryos seeded per qualifying cell
    size_t max_particles      = 65536;    // Pool cap
    double min_alive_diam_mm  = 0.5;      // Completely melted threshold [mm]
    double max_sub_dt_s       = 5.0;      // RK2 maximum trajectory substep [s]
};

struct HailParticle {
    double  x_m        = 0.0;
    double  y_m        = 0.0;
    double  z_m        = 0.0;
    double  diam_m     = 0.006;
    double  max_diam_m = 0.006;
    double  age_s      = 0.0;
    float   seed_x_m   = 0.0f;
    float   seed_y_m   = 0.0f;
    uint8_t active     = 0;
    uint8_t wet_growth = 0;
};

struct FallenHailstone {
    double x_m           = 0.0;
    double y_m           = 0.0;
    double seed_x_m      = 0.0;
    double seed_y_m      = 0.0;
    double diam_mm       = 0.0;
    double max_diam_mm   = 0.0;
    double vt_sfc        = 0.0;
    double ke_j          = 0.0;
    double flight_time_s = 0.0;
};

namespace detail {

// Trivial POD structs for CUDA/Kokkos device views (no non-trivial default constructors)
struct HailSeedCandidate {
    double z_s;
    double z_sfc;
    double dz_loc;
    int    k;
    int    j;
    int    i;
};

struct HailParticleDev {
    double  x_m;
    double  y_m;
    double  z_m;
    double  diam_m;
    double  max_diam_m;
    double  age_s;
    float   seed_x_m;
    float   seed_y_m;
    uint8_t active;
    uint8_t wet_growth;
};

struct HailStepOutput {
    double   x_m;
    double   y_m;
    double   seed_x_m;
    double   seed_y_m;
    double   diam_mm;
    double   max_diam_mm;
    double   vt_sfc;
    double   ke_j;
    double   flight_time_s;
    double   max_d_mm;
    uint32_t wet_cnt;
    uint8_t  fell_flag;
    uint8_t  melted_flag;
};

}  // namespace detail

class GaleHailTracker {
public:
    explicit GaleHailTracker(const HailTrackerConfig& cfg = HailTrackerConfig{});

    void clear();

    // One-way diagnostic seeder in supercooled updrafts (w > 4 m/s, T < 273.15 K, qc + qr > 1e-4)
    size_t seed_embryos(const Grid& grid, const ReferenceState& ref,
                        const State& state, int ens_idx = 0);

    // Manually add an embryo (useful for targeted trajectory diagnostics)
    void add_embryo(double x_m, double y_m, double z_m, double diam_mm);

    // Advance all active hailstone trajectories over dt using RK2 integration,
    // Kumjian-Lombardo riming, exact Rasmussen-Heymsfield Eq. (13) melting,
    // and deposit fallen hailstones onto the SparseHazardCanvas500m.
    size_t step(const Grid& grid, const ReferenceState& ref, const State& state,
                double dt, SparseHazardCanvas500m& canvas, int ens_idx = 0);

    size_t active_count() const;
    size_t total_seeded() const { return total_seeded_; }
    size_t total_melted() const { return total_melted_; }
    size_t total_fallen() const { return fallen_.size(); }
    double max_aloft_diam_mm() const { return max_aloft_diam_mm_; }
    double max_surface_diam_mm() const { return max_sfc_diam_mm_; }
    size_t wet_growth_steps() const { return wet_growth_events_; }

    const std::vector<HailParticle>&    particles() const { return particles_; }
    const std::vector<FallenHailstone>& fallen()    const { return fallen_; }

private:
    HailTrackerConfig            cfg_;
    std::vector<HailParticle>    particles_;
    std::vector<FallenHailstone> fallen_;
    uint64_t                     seed_counter_      = 0;
    size_t                       total_seeded_      = 0;
    size_t                       total_melted_      = 0;
    size_t                       wet_growth_events_ = 0;
    double                       max_aloft_diam_mm_ = 0.0;
    double                       max_sfc_diam_mm_   = 0.0;

    // Reusable compact device/host buffers for zero-3D-copy GPU seeding & RK2 stepping
    View1D<int>                           d_seed_count_;
    HostView1D<int>                       h_seed_count_;
    View1D<detail::HailSeedCandidate>     d_seed_cands_;
    HostView1D<detail::HailSeedCandidate> h_seed_cands_;
    View1D<detail::HailParticleDev>       d_particles_;
    HostView1D<detail::HailParticleDev>   h_particles_;
    View1D<detail::HailStepOutput>        d_step_out_;
    HostView1D<detail::HailStepOutput>    h_step_out_;
};

// =============================================================================
// 4. Diagnostic 2D Okubo-Weiss Swirling Strength & Resolved-Velocity
//    Cumulative Flux-Form Lagrangian Vorticity Budgets (GALE Eq. 14)
// =============================================================================

// Exact signed 2D Okubo-Weiss swirling strength:
//   lambda_ci = sign(zeta) * 0.5 * sqrt(max(0, zeta^2 - s_n^2 - s_s^2))
// where zeta = dv/dx - du/dy, s_n = du/dx - dv/dy, s_s = dv/dx + du/dy.
// Strictly vanishes on pure shear (u = S*y, v = 0 -> 0.0) and equals Omega on
// solid-body rotation (u = -Omega*y, v = Omega*x -> Omega).
ECHO_INLINE double compute_okubo_weiss_lambda_ci(double du_dx, double du_dy,
                                                 double dv_dx, double dv_dy) {
    const double zeta = dv_dx - du_dy;
    const double sn   = du_dx - dv_dy;
    const double ss   = dv_dx + du_dy;
    // Algebraic identity: zeta^2 - s_n^2 - s_s^2 == -4 * du_dy * dv_dx - s_n^2
    // Avoids catastrophic FMA cancellation between zeta^2 and s_s^2 on pure shear.
    const double disc  = -4.0 * du_dy * dv_dx - sn * sn;
    const double scale = zeta * zeta + sn * sn + ss * ss;
    if (disc <= 1.0e-15 * scale) return 0.0;
    const double mag = 0.5 * Kokkos::sqrt(disc);
    return (zeta >= 0.0) ? mag : -mag;
}

// Compute 3D field of signed 2D Okubo-Weiss swirling strength lambda_ci [s^-1]
// Output layout: (k * ny + j) * nx + i
void compute_swirling_strength_field(const Grid& grid, const State& state,
                                     int ens_idx, std::vector<double>& lambda_ci_3d);

// Compute 0-1 km streamwise vorticity ingestion diagnostics on the 2D grid (ny * nx):
//   - srh_0_1_out      : 0-1 km storm-relative helicity integral int_0^{1km} (omega_h . v_sr) dz [m^2 s^-2]
//   - omega_s_0_1_out  : 0-1 km layer-mean streamwise vorticity <omega_s> [s^-1]
void compute_streamwise_ingestion_0_1km(const Grid& grid, const ReferenceState& ref,
                                        const State& state, int ens_idx,
                                        double u_storm, double v_storm,
                                        std::vector<double>& srh_0_1_out,
                                        std::vector<double>& omega_s_0_1_out);

struct VorticityParcel {
    double x_m = 0.0;
    double y_m = 0.0;
    double z_m = 0.0;

    std::array<double, 3> omega_init{0.0, 0.0, 0.0};
    std::array<double, 3> omega_resolved{0.0, 0.0, 0.0};

    // Cumulative Eq. (14) resolved-velocity vorticity budget terms [s^-1]
    std::array<double, 3> domega_stretch_tilt{0.0, 0.0, 0.0};  // int (omega_a . grad) u dt
    std::array<double, 3> domega_compress{0.0, 0.0, 0.0};      // int -omega_a (div u) dt
    std::array<double, 3> domega_baroclinic{0.0, 0.0, 0.0};    // int (grad rho x grad p)/rho^2 dt
    std::array<double, 3> domega_pbl{0.0, 0.0, 0.0};           // int curl(F_PBL) dt
    std::array<double, 3> domega_smag{0.0, 0.0, 0.0};          // int curl((1/rho) div_h(rho nu_h grad_h u)) dt
    std::array<double, 3> domega_total{0.0, 0.0, 0.0};         // Sum of all 5 budget terms

    // Separate vertical tilting vs vertical stretching diagnostics for omega_z
    double domega_z_tilting    = 0.0;  // int (omega_ax dw/dx + omega_ay dw/dy) dt
    double domega_z_stretching = 0.0;  // int (omega_az dw/dz) dt

    // 0-1 km streamwise vorticity ingestion & swirling-strength tracking
    double streamwise_vort_init     = 0.0;
    double streamwise_vort_cur      = 0.0;
    double streamwise_baro_accum    = 0.0;  // Cumulative streamwise projection of baroclinic term
    double max_abs_lambda_ci        = 0.0;
    double time_integrated_s        = 0.0;
    uint8_t active                  = 1;
};

class GaleVorticityBudget {
public:
    GaleVorticityBudget() = default;

    void clear();

    // Seed explicit parcel coordinates [(x_m, y_m, z_m), ...]
    void seed_parcels(const std::vector<std::array<double, 3>>& xyz_list,
                      const Grid& grid, const ReferenceState& ref,
                      const State& state, double u_storm = 0.0, double v_storm = 0.0,
                      int ens_idx = 0);

    // Seed a structured box of forward-flank / inflow parcels
    void seed_box(const Grid& grid, const ReferenceState& ref, const State& state,
                  double x_min_m, double x_max_m,
                  double y_min_m, double y_max_m,
                  double z_min_m, double z_max_m,
                  int nx_p, int ny_p, int nz_p,
                  double u_storm = 0.0, double v_storm = 0.0,
                  int ens_idx = 0);

    // Integrate Eq. (14) over dt using resolved velocity & resolved absolute vorticity omega_a
    // (guaranteed bounded, zero exponential runaway; cleanly separates vertical F_PBL curl
    //  from conservative flux-form horizontal Smagorinsky curl).
    void step(const Grid& grid, const ReferenceState& ref, const ModelConfig& mcfg,
              const State& state, double dt,
              double u_storm = 0.0, double v_storm = 0.0, int ens_idx = 0);

    const std::vector<VorticityParcel>& parcels() const { return parcels_; }
    size_t parcel_count() const { return parcels_.size(); }

private:
    std::vector<VorticityParcel> parcels_;
};

}  // namespace echo::gale
