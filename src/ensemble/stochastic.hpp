#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"

namespace echo::ensemble {

// Counter-based deterministic GPU PRNG (SplitMix64 -> standard normal via Box-Muller)
ECHO_INLINE uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

ECHO_INLINE Real hash_gaussian(uint64_t seed, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    uint64_t h1 = splitmix64(seed ^ (a * 0x9e3779b185ebca87ULL) ^ (b * 0xc2b2ae3d27d4eb4fULL) ^
                             (c * 0x165667b19e3779f9ULL) ^ (d * 0x85ebca77c2b2ae63ULL));
    uint64_t h2 = splitmix64(h1 ^ 0x27d4eb2f165667c5ULL);
    constexpr double inv53 = 1.0 / 9007199254740992.0;
    double u1 = static_cast<double>((h1 >> 11) + 1ULL) * inv53;
    double u2 = static_cast<double>(h2 >> 11) * inv53;
    return static_cast<Real>(Kokkos::sqrt(-2.0 * Kokkos::log(u1)) *
                             Kokkos::cos(2.0 * phys::pi_num * u2));
}

// Configuration for Stochastically Perturbed Parameterizations (SPP, W4.2):
// Bounded log-normal multipliers exp(clamp(sigma * xi, -log_cap, +log_cap)) driven by
// independent smooth 2D AR(1) fields per parameter & ensemble member.
struct SPPConfig {
    bool   enable_spp       = false;     // Lazy-allocated: 0 B VRAM when false
    double tau_s            = 3600.0;    // AR(1) temporal decorrelation timescale [s]
    double sigma_r_skin     = 0.25;      // Skin resistance r_skin log-normal sigma (~+/-25%)
    double sigma_z0         = 0.25;      // Surface roughness z0 log-normal sigma (~+/-25%)
    double sigma_edmf_ent   = 0.22;      // PBL EDMF entrainment log-normal sigma (~+/-22%)
    double sigma_p3_rime    = 0.28;      // P3 ice riming efficiency log-normal sigma (~+/-28%)
    double sigma_p3_auto    = 0.30;      // P3 warm-rain autoconversion log-normal sigma (~+/-30%)
    double log_cap          = 0.336472;  // Symmetric log bound: exp(+-0.3365) in [0.714, 1.400]
};

// Device-accessible SPP multiplier fields (n_ens, ny_tot, nx_tot), lazy-allocated only when enabled.
// Safe device accessors return exact 1.0 when SPP is disabled (0 B allocated).
struct SPPFields {
    View3D<Real> spp_r_skin;    // Surface skin resistance multiplier
    View3D<Real> spp_z0;        // Surface aerodynamic roughness z0 multiplier
    View3D<Real> spp_edmf_ent;  // PBL EDMF entrainment rate multiplier
    View3D<Real> spp_p3_rime;   // P3 riming collection efficiency multiplier
    View3D<Real> spp_p3_auto;   // P3 warm-rain autoconversion multiplier

    bool allocated() const { return spp_r_skin.extent(0) > 0; }

    size_t device_bytes() const {
        if (!allocated()) return 0;
        return (spp_r_skin.size() + spp_z0.size() + spp_edmf_ent.size() +
                spp_p3_rime.size() + spp_p3_auto.size()) * sizeof(Real);
    }

    ECHO_INLINE Real r_skin(int e, int j, int i) const {
        return (spp_r_skin.extent(0) > 0) ? spp_r_skin(e, j, i) : Real(1.0);
    }
    ECHO_INLINE Real z0(int e, int j, int i) const {
        return (spp_z0.extent(0) > 0) ? spp_z0(e, j, i) : Real(1.0);
    }
    ECHO_INLINE Real edmf_ent(int e, int j, int i) const {
        return (spp_edmf_ent.extent(0) > 0) ? spp_edmf_ent(e, j, i) : Real(1.0);
    }
    ECHO_INLINE Real p3_rime(int e, int j, int i) const {
        return (spp_p3_rime.extent(0) > 0) ? spp_p3_rime(e, j, i) : Real(1.0);
    }
    ECHO_INLINE Real p3_auto(int e, int j, int i) const {
        return (spp_p3_auto.extent(0) > 0) ? spp_p3_auto(e, j, i) : Real(1.0);
    }
};

// GPU-native stochastic perturbation engine for batched ensembles:
//  - Smooth spatially & temporally correlated AR(1) 2D patterns per ensemble member
//  - SPPT (Stochastically Perturbed Parameterization Tendencies)
//  - SKEB (Stochastic Kinetic Energy Backscatter)
//  - SPP  (Stochastically Perturbed Parameterizations: bounded log-normal multipliers, lazy 0 B when off)
//  - Balanced zero-mean initial-condition perturbations across ensemble members
class StochasticEngine {
public:
    StochasticEngine() = default;
    explicit StochasticEngine(const GridConfig& cfg, uint64_t seed = 424242ULL);
    StochasticEngine(const GridConfig& cfg, uint64_t seed, const SPPConfig& spp_cfg);

    // Lazily allocate (enable_spp==true) or release (enable_spp==false -> 0 B VRAM) SPP fields
    void configure_spp(const GridConfig& cfg, const SPPConfig& spp_cfg);

    // Advance smooth AR(1) 2D random patterns (SPPT/SKEB, plus SPP if enabled) by dt
    void advance_patterns(const GridConfig& cfg, double dt, double tau_s);

    // Advance the 5 independent SPP AR(1) patterns by dt and update bounded log-normal multipliers
    void advance_spp(const GridConfig& cfg, double dt);

    // Apply SPPT multiplicative perturbation to physics tendencies (delta_theta, delta_qv)
    // given saved pre-physics state (th_before, qv_before)
    void apply_sppt(const Grid& grid, const ModelConfig& mcfg, State& state,
                    const View4D<Real>& th_before, const View4D<Real>& qv_before);

    // Apply rotational SKEB wind perturbations to (u, v)
    void apply_skeb(const Grid& grid, const ModelConfig& mcfg, State& state, double dt);

    // Add smooth, mesoscale, solenoidal, zero-ensemble-mean initial condition perturbations
    // Optional ref enables exact 0.92 * qsat(T, p) moisture saturation cap.
    static void add_ic_perturbations(const Grid& grid, State& state,
                                     Real amp_theta, Real amp_wind, Real amp_qv,
                                     uint64_t seed = 1337ULL, int smooth_passes = 8,
                                     const ReferenceState* ref = nullptr);

    const View3D<Real>& pattern() const { return pat_; }
    const View3D<Real>& streamfunction() const { return psi_; }
    const SPPFields&    spp_fields() const { return spp_; }
    const SPPConfig&    spp_config() const { return spp_cfg_; }
    bool                spp_enabled() const { return spp_cfg_.enable_spp && spp_.allocated(); }
    size_t              spp_device_bytes() const;

private:
    static constexpr int kNumSPPFields = 5;

    View3D<Real> pat_;     // (n_ens, ny_tot, nx_tot) fine cell-center SPPT pattern
    View3D<Real> psi_;     // (n_ens, ny + 1, nx + 1) fine corner SKEB streamfunction
    View3D<Real> pat_c_;   // (n_ens, ny_c, nx_c) coarse AR(1) SPPT pattern
    View3D<Real> psi_c_;   // (n_ens, ny_c, nx_c) coarse AR(1) SKEB streamfunction
    View3D<Real> tmp_c_;   // (n_ens, ny_c, nx_c) coarse innovation scratch
    View3D<Real> work_c_;  // (n_ens, ny_c, nx_c) coarse smoother scratch

    SPPConfig    spp_cfg_;
    SPPFields    spp_;                         // Lazy-allocated fine SPP multipliers (0 B when off)
    View3D<Real> spp_c_[kNumSPPFields];        // Lazy-allocated coarse AR(1) SPP patterns (0 B when off)
    uint64_t     spp_step_counter_ = 0;

    int stride_x_ = 1;
    int stride_y_ = 1;
    int nx_c_     = 1;
    int ny_c_     = 1;
    uint64_t seed_ = 424242ULL;
    uint64_t step_counter_ = 0;
    double time_since_update_ = 1.0e9;
};

}  // namespace echo::ensemble
