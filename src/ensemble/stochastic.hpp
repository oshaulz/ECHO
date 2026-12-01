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

// GPU-native stochastic perturbation engine for batched ensembles:
//  - Smooth spatially & temporally correlated AR(1) 2D patterns per ensemble member
//  - SPPT (Stochastically Perturbed Parameterization Tendencies)
//  - SKEB (Stochastic Kinetic Energy Backscatter)
//  - Balanced zero-mean initial-condition perturbations across ensemble members
class StochasticEngine {
public:
    StochasticEngine() = default;
    explicit StochasticEngine(const GridConfig& cfg, uint64_t seed = 424242ULL);

    // Advance smooth AR(1) 2D random pattern by dt with decorrelation timescale tau_s
    void advance_patterns(const GridConfig& cfg, double dt, double tau_s);

    // Apply SPPT multiplicative perturbation to physics tendencies (delta_theta, delta_qv)
    // given saved pre-physics state (th_before, qv_before)
    void apply_sppt(const Grid& grid, const ModelConfig& mcfg, State& state,
                    const View4D<Real>& th_before, const View4D<Real>& qv_before);

    // Apply rotational SKEB wind perturbations to (u, v)
    void apply_skeb(const Grid& grid, const ModelConfig& mcfg, State& state, double dt);

    // Add smooth, spatially correlated, zero-ensemble-mean initial condition perturbations
    static void add_ic_perturbations(const Grid& grid, State& state,
                                     Real amp_theta, Real amp_wind, Real amp_qv,
                                     uint64_t seed = 1337ULL, int smooth_passes = 8);

    const View3D<Real>& pattern() const { return pat_; }

private:
    View3D<Real> pat_;
    View3D<Real> tmp_;
    View3D<Real> work_;
    uint64_t seed_ = 424242ULL;
    uint64_t step_counter_ = 0;
    double time_since_update_ = 1.0e9;
};

}  // namespace echo::ensemble
