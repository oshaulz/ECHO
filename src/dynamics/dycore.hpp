#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "ensemble/stochastic.hpp"

namespace echo {

// Non-hydrostatic compressible atmospheric dynamical core:
//  - Wicker & Skamarock (2002) 3-stage RK3 macro-step (CUDA Graph captured on NVIDIA GPUs)
//  - 5th-order WENO-Z advection (and positive-definite tracer transport)
//  - HEVI (Horizontally Explicit, Vertically Implicit) acoustic sub-stepping with
//    pre-factored static LU Thomas solver & Klemp (2008) implicit Rayleigh top sponge
//  - Skamarock & Klemp (1992) 3D acoustic divergence damping
//  - SLEVE terrain-following metric terms & Davies lateral boundary sponge
class Dycore {
public:
    Dycore(const Grid& grid, const ReferenceState& ref, const ModelConfig& mcfg);
    ~Dycore();

    Dycore(const Dycore&) = delete;
    Dycore& operator=(const Dycore&) = delete;

    // Advance the batched ensemble state by one full RK3 macro-step dt (including turbulence & P3)
    void step(State& state, double dt);

    // Advance by n_steps macro-steps
    void advance(State& state, int n_steps, double dt);

    const ModelConfig& config() const { return mcfg_; }
    DycoreWorkspace& workspace() { return ws_; }
    void configure_spp(const ensemble::SPPConfig& spp_cfg) {
        mcfg_.enable_spp = spp_cfg.enable_spp;
        stoch_.configure_spp(grid_.cfg, spp_cfg);
    }

    // Public for NVCC extended __host__ __device__ lambda compatibility
    void init_damping();
    void prefactor_hevi(double dtau);
    void save_time_level_n(const State& state);
    void compute_contravariant_omega(const State& state);
    void compute_slow_tendencies(State& state, int stage_idx);
    void acoustic_substeps(State& state, double dt_stage, int n_sub, int stage_idx);
    void advance_qv_stage(State& state, double dt_stage);
    void advect_hydrometeors_stage3(State& state, double dt);
    void run_rk3_core(State& state, double dt);
    void apply_davies_sponge(State& state, double dt);

private:
    const Grid& grid_;
    const ReferenceState& ref_;
    ModelConfig mcfg_;
    DycoreWorkspace ws_;
    ensemble::StochasticEngine stoch_;
    double time_since_rad_    = 1.0e9;  // Forces radiation evaluation on step 0 when enabled
    double last_rad_sw_utc_s_ = -1.0;   // Last UTC [s] at which sw_down/sw_net were evaluated/rescaled
};

}  // namespace echo
