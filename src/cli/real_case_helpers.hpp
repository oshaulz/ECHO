#pragma once

#include "core/config.hpp"
#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "ensemble/letkf.hpp"
#include "io/dual_res_envar.hpp"
#include "io/real_case_io.hpp"

#include <memory>
#include <string>
#include <vector>

namespace echo::cli {

struct SoilSkinSnap {
    echo::View3D<echo::Real> tskin, tsoil0, tveg, tsnow0, tsnow1;
};

struct PreRadarScreenSnap {
    echo::View3D<echo::Real> t2m, q2m, u10m, v10m, thp0, qv0, tskin;
    bool active = false;
};

struct RealCaseCLIOptions {
    std::string lh_iau_radar_path;
    std::string lh_iau_radar_end_path;
    double      lh_iau_minutes        = -1.0;
    std::string obs_4d_path;
    bool        force_det_3dvar       = false;
    double      ls_blend_alpha        = 0.0;
    bool        enable_caldas_soil_da = false;
    bool        enable_cloud_analysis = false;
    double      hybrid_envar_beta     = 0.0;
    bool        enable_varbc          = true;
    bool        enable_mw_tb          = false;
    std::string varbc_file_path;
    std::string varbc_in_path;
    std::string varbc_out_path;
    bool        enable_morphing_letkf = true;
    bool        cmra_sup1_blend       = false;
    std::string boost_manifest_path;

    // Dual-Resolution Flow-Dependent Hybrid EnVar (0 B VRAM when off!)
    bool        enable_dual_res_envar     = false;
    bool        enable_dual_res_4d        = true;
    double      dual_res_beta             = 0.5;
    int         dual_res_stride           = 5;
    int         dual_res_members          = 24;
    bool        dual_res_stride_explicit  = false;
    bool        dual_res_members_explicit = false;
    std::string dual_res_geps_path;

    // 2-Pass Multi-Scale Cascade (opt-in; default false keeps legacy 1-pass 0-ULP intact)
    bool        enable_multiscale_da      = false;
    bool        cloud_before_pass2        = true;

    // Terrain/Coast B & Multi-Outer-Loop Huber VarQC
    double      var_topo_scale_m          = 350.0;
    bool        var_coast_block           = true;
    int         var_outer_loops           = 2;
    bool        varqc_huber               = true;
    double      varqc_huber_c             = 2.5;
};

struct EnsembleMeanSnapshot {
    echo::View3D<echo::Real> u, v, w, theta_p, pi_p, qv;
    echo::View2D<echo::Real> t2m, q2m, u10m, v10m;
    bool has_sfc = false;
};

void sync_surface_ic_diagnostics(const echo::Grid& grid,
                                 const echo::ReferenceState& ref,
                                 const echo::ModelConfig& mcfg,
                                 echo::State& state,
                                 bool perturb_soil);
SoilSkinSnap snapshot_soil0_skin(const echo::State& state);
void restore_soil0_skin(const SoilSkinSnap& snap, echo::State& state);
PreRadarScreenSnap snapshot_pre_radar_screen(const echo::State& state);
void sync_surface_preserving_untouched(const echo::Grid& grid,
                                       const echo::ReferenceState& ref,
                                       const echo::ModelConfig& mcfg,
                                       const PreRadarScreenSnap& snap,
                                       echo::State& state);
void stash_iau_bg(const echo::State& state, echo::da::IAUIncrement& iau_inc);
bool can_fit_iau_buffer(const echo::GridConfig& gcfg, double extra_reserve_gib = 1.5);
void configure_3dvar_from_cli(const RealCaseCLIOptions& t1,
                              echo::io::Balanced3DVarConfig& vcfg,
                              const echo::da::DualResEnVarOp* dual_res_op = nullptr);
void init_optional_dual_res_envar(const echo::Grid& grid,
                                  const echo::ReferenceState& ref,
                                  const echo::State& state,
                                  const RealCaseCLIOptions& t1,
                                  std::unique_ptr<echo::da::DualResEnVarOp>& op_out,
                                  std::unique_ptr<echo::da::CoarseEnsembleStepper>& stepper_out);
void compute_mean_4d_to_3d(const echo::View4D<echo::Real>& src, const echo::View3D<echo::Real>& dst);
void compute_mean_3d_to_2d(const echo::View3D<echo::Real>& src, const echo::View2D<echo::Real>& dst);
void recenter_4d_to_mean(const echo::View3D<echo::Real>& target,
                         const echo::View4D<echo::Real>& field,
                         bool clamp_nonneg);
void recenter_3d_to_mean(const echo::View2D<echo::Real>& target,
                         const echo::View3D<echo::Real>& field,
                         bool clamp_nonneg);
EnsembleMeanSnapshot snapshot_ensemble_mean(const echo::State& state, bool include_sfc);
void recenter_ensemble_to_mean(const EnsembleMeanSnapshot& target,
                               echo::State& state,
                               bool include_w,
                               bool include_sfc,
                               bool include_q = true);
bool has_cloud_obs(const std::vector<echo::da::Observation>& obs);
void snapshot_screen_tq(const echo::State& state,
                        echo::View3D<echo::Real>& bg_t2m,
                        echo::View3D<echo::Real>& bg_q2m);
void compute_screen_inc(const echo::Grid& grid,
                        const echo::View3D<echo::Real>& bg_t2m,
                        const echo::View3D<echo::Real>& bg_q2m,
                        const echo::State& state,
                        echo::View3D<echo::Real>& d_t2m,
                        echo::View3D<echo::Real>& d_q2m);
bool run_cloud_analysis_if_enabled(const echo::Grid& grid,
                                   const echo::ReferenceState& ref,
                                   const std::string& mrms_goes_path,
                                   const std::string& fused_radar_path,
                                   const std::vector<echo::da::Observation>& obs,
                                   bool force_cloud,
                                   echo::State& state);
bool should_use_det_3dvar(const std::vector<echo::da::Observation>& obs, bool force_det_3dvar);

echo::View3D<echo::Real> snapshot_k0_thp(const echo::State& state);
echo::View3D<echo::Real> compute_total_precip_mm(const echo::State& state);
echo::View3D<echo::Real> compute_precip_delta_mm(const echo::State& state,
                                                 const echo::View3D<echo::Real>& p0);

void print_usage();
void print_config_summary(const echo::RunConfig& rcfg, const std::vector<std::string>& warnings);

int run_real_case_ffsl(const echo::RunConfig& rcfg,
                       const RealCaseCLIOptions& t1 = RealCaseCLIOptions{});
int run_real_case(int argc, char* argv[]);

}  // namespace echo::cli
