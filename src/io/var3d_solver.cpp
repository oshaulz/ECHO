#include "io/real_case_io.hpp"
#include "io/real_case_io_internal.hpp"
#include "io/var3d_internal.hpp"
#include "dynamics/boundary.hpp"
#include "dynamics/ffsl/ffsl_da.hpp"
#include "physics/microphysics/p3_column.hpp"
#include "physics/surface/surface_column.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <vector>

namespace echo::io {

using namespace detail;

namespace det3dvar {

struct DualRes4DRpcgCtx {
    bool active = false;
    View1D<da::DualRes4DObsMeta> d_meta;
    View2D<double> yb_4d;
    View2D<double> col_loc_w;
};

inline void apply_M_rpcg(int n_obs,
                         const View1D<VarObsItem>& d_obs,
                         const VarAux& aux,
                         const VarEnsAux* eaux,
                         double w_stat,
                         double w_sfc_stat_in,
                         double beta_ens,
                         const da::DualResEnVarOp* dual_res_op,
                         double beta_dual,
                         const View4D<double>& g_dual_f5,
                         const VarBCOp& vbc,
                         const Grid& grid,
                         const View1D<double>& in_v,
                         const View1D<double>& out_v,
                         const View1D<double>& y_r,
                         const View1D<double>& y_acc,
                         const View1D<double>& y_part,
                         VarCtrl& w_tmp,
                         VarEnsCtrl* ve_tmp,
                         VarPhys& dx_tmp,
                         const DualRes4DRpcgCtx* dual4d = nullptr) {
    Kokkos::parallel_for("var3d.rinv_in", n_obs, KOKKOS_LAMBDA(int m) {
        y_r(m) = d_obs(m).inv_sig * in_v(m);
        y_acc(m) = 0.0;
    });

    const bool do_stat     = (w_stat > 1.0e-12);
    const bool do_ens      = (beta_ens > 1.0e-12 && eaux != nullptr && eaux->ne >= 2 && ve_tmp != nullptr);
    const bool do_ens3d    = (do_ens && !eaux->has_4d);
    const bool do_ens4d    = (do_ens && eaux->has_4d);
    const bool do_dual_4d  = (beta_dual > 1.0e-12 && dual_res_op != nullptr &&
                              dual_res_op->is_initialized() && dual_res_op->n_ens() >= 2 &&
                              dual4d != nullptr && dual4d->active);
    const bool do_dual_res = (!do_dual_4d && beta_dual > 1.0e-12 && dual_res_op != nullptr &&
                              dual_res_op->is_initialized() && dual_res_op->n_ens() >= 2 &&
                              g_dual_f5.size() > 0);
    // A2: DualRes zeroes dx_tmp.sfc, so preserve full/FGAT-scaled static B_sfc variance w_sfc_stat_in
    // symmetrically across RPCG Hessian (I + M) and primal recovery.
    const double w_sfc_stat = do_ens ? w_stat : w_sfc_stat_in;
    const bool do_sfc_stat  = (w_sfc_stat > 1.0e-12);

    // 1. Shared H^T(y_r) and SINGLE combined apply_H for static U_s, 3D Dual-Res B_ens_dual, and 3DEnVar U_e
    if (do_stat || do_sfc_stat || do_ens3d || do_dual_res) {
        apply_H_adj(n_obs, d_obs, aux, y_r, dx_tmp);
        if (do_dual_res) {
            Kokkos::deep_copy(g_dual_f5, dx_tmp.f3);
            // Exact adjoint of hydrostatic aloft pi integration K_hyd^T before DualRes B_ens
            apply_K_hyd_f5_adj_inplace(aux, g_dual_f5);
        }
        if (do_ens3d) {
            apply_U_ens_adj(*eaux, grid, dx_tmp, *ve_tmp);
        }
        bool dx_has_content = false;
        if (do_stat || do_sfc_stat) {
            apply_K_bal_adj(aux, dx_tmp, w_tmp);
            apply_B_half_adj_inplace(aux, grid, w_tmp);
            apply_B_half_inplace(aux, grid, w_tmp);
            apply_K_bal(aux, w_tmp, dx_tmp);
            auto df3 = dx_tmp.f3; auto dsfc = dx_tmp.sfc;
            if (std::abs(w_stat - 1.0) > 1.0e-12) {
                Kokkos::parallel_for("var3d.m_sc_f3",
                    make_policy_4d({0, 0, 0, 0}, {5, aux.nz, aux.ny_s, aux.nx_s}),
                    KOKKOS_LAMBDA(int c, int k, int j, int i) { df3(c, k, j, i) *= w_stat; });
            }
            if (std::abs(w_sfc_stat - 1.0) > 1.0e-12) {
                Kokkos::parallel_for("var3d.m_sc_sfc",
                    make_policy_3d({0, 0, 0}, {4, aux.ny, aux.nx}),
                    KOKKOS_LAMBDA(int c, int j, int i) { dsfc(c, j, i) *= w_sfc_stat; });
            }
            dx_has_content = true;
        }
        if (do_dual_res) {
            if (dx_has_content) {
                // In-place into g_dual_f5 (safe: hoisted P^T finishes reading g_dual_f5 before P writes it)
                dual_res_op->apply_B_ens_dual_packed5(g_dual_f5, g_dual_f5, beta_dual, /*accumulate=*/false);
                apply_K_hyd_f5_inplace(aux, g_dual_f5);
                auto df3 = dx_tmp.f3;
                Kokkos::parallel_for("var3d.m_add_dual_f3",
                    make_policy_4d({0, 0, 0, 0}, {5, aux.nz, aux.ny_s, aux.nx_s}),
                    KOKKOS_LAMBDA(int c, int k, int j, int i) { df3(c, k, j, i) += g_dual_f5(c, k, j, i); });
            } else {
                Kokkos::deep_copy(dx_tmp.sfc, 0.0);
                dual_res_op->apply_B_ens_dual_packed5(g_dual_f5, dx_tmp.f3, beta_dual, /*accumulate=*/false);
                apply_K_hyd_f5_inplace(aux, dx_tmp.f3);
            }
            dx_has_content = true;
        }
        if (do_ens3d) {
            apply_L_half_inplace(*eaux, grid, *ve_tmp);
            apply_U_ens_from_alpha(*eaux, *ve_tmp, dx_tmp, beta_ens, /*accumulate=*/dx_has_content);
            dx_has_content = true;
        }
        if (dx_has_content) {
            apply_H(n_obs, d_obs, aux, dx_tmp, y_acc);
        }
    }

    // 2. 4DEnVar ensemble trajectory operator beta * (H_4D U_e)(H_4D U_e)^T y_r
    if (do_ens4d) {
        apply_H4D_U_ens_adj(n_obs, d_obs, *eaux, grid, y_r, *ve_tmp);
        apply_L_half_inplace(*eaux, grid, *ve_tmp);
        apply_H4D_from_alpha(n_obs, d_obs, *eaux, *ve_tmp, y_part);
        Kokkos::parallel_for("var3d.acc_ens4d", n_obs, KOKKOS_LAMBDA(int m) {
            y_acc(m) += beta_ens * y_part(m);
        });
    }

    // 2b. True 4D-DualRes-EnVar coarse obs-space operator beta_dual * (H_4D_dual L_c^{1/2})(H_4D_dual L_c^{1/2})^T y_r
    if (do_dual_4d) {
        dual_res_op->apply_B_ens_4d_dual(
            n_obs, dual4d->d_meta, dual4d->yb_4d, dual4d->col_loc_w,
            y_r, y_part, beta_dual, nullptr, nullptr);
        Kokkos::parallel_for("var3d.acc_dual4d", n_obs, KOKKOS_LAMBDA(int m) {
            y_acc(m) += y_part(m);
        });
    }

    // 3. Joint Online VarBC covariance P * B_beta * P^T y_r (exact SPD augmentation)
    if (vbc.active) {
        add_varbc_term(n_obs, d_obs, vbc, y_r, y_acc);
    }

    Kokkos::parallel_for("var3d.rinv_out", n_obs, KOKKOS_LAMBDA(int m) {
        out_v(m) = d_obs(m).inv_sig * y_acc(m);
    });
}


}  // namespace det3dvar

int apply_balanced_3dvar_deterministic(const Grid& grid,
                                       const ReferenceState& ref,
                                       const std::vector<da::Observation>& obs,
                                       State& state,
                                       const ffsl::Ffsl3DHelmholtz* helm,
                                       const Balanced3DVarConfig& cfg,
                                       Balanced3DVarStats* stats_out,
                                       const ffsl::FfslView3D<double>* ext_rhs,
                                       const ffsl::FfslView3D<double>* ext_dphi,
                                       const State* ens_bg,
                                       const da::EnsembleObsTrajectory* traj_4d,
                                       VarBCState* varbc_state) {
    if (stats_out != nullptr) *stats_out = Balanced3DVarStats{};
    const std::vector<da::Observation>* src_obs_ptr = &obs;
    std::vector<da::Observation> preprocessed_obs;
    const State& ens_src = (ens_bg != nullptr) ? *ens_bg : state;
    const int ne_cov = ens_src.n_ens;
    const bool has_fgat_traj = (traj_4d != nullptr && traj_4d->n_obs > 0 && traj_4d->n_ens == ne_cov && ne_cov >= 1);
    const bool use_4d = (has_fgat_traj && ne_cov >= 2);
    if (has_fgat_traj) {
        src_obs_ptr = &traj_4d->obs_host;
    } else if (cfg.enable_amv_meso_qc && !obs.empty()) {
        preprocessed_obs = preprocess_and_qc_obs(grid, ref, state, obs, cfg.obs_qc_cfg, nullptr);
        src_obs_ptr = &preprocessed_obs;
    }
    const std::vector<da::Observation>& work_obs = *src_obs_ptr;
    if (work_obs.empty()) return 0;

    const auto t0 = std::chrono::steady_clock::now();
    const int nz_full = grid.cfg.nz;
    const int nz = det3dvar::resolve_nz_active(grid, cfg);
    const int ny = grid.cfg.ny, nx = grid.cfg.nx;
    const int stride = det3dvar::resolve_syn_stride(grid, cfg);
    const int ny_s = (ny + stride - 1) / stride, nx_s = (nx + stride - 1) / stride;
    const double dx_s = (nx * grid.cfg.dx) / static_cast<double>(nx_s);
    const double dy_s = (ny * grid.cfg.dy) / static_cast<double>(ny_s);

    const bool do_dual_res = (!cfg.pass2_meso_mode &&
                              cfg.dual_res_op != nullptr &&
                              cfg.dual_res_beta > 1.0e-12 &&
                              cfg.dual_res_op->is_initialized() &&
                              cfg.dual_res_op->n_ens() >= 2 &&
                              cfg.dual_res_op->nz() == nz &&
                              cfg.dual_res_op->ny_f() == ny_s &&
                              cfg.dual_res_op->nx_f() == nx_s);
    const bool do_dual_res_4d = (do_dual_res && has_fgat_traj && cfg.enable_dual_res_4d &&
                                 cfg.dual_res_op->has_4d_endpoints());
    double beta_ens_eff  = (!cfg.pass2_meso_mode && ne_cov >= 2) ? std::max(0.0, std::min(1.0, cfg.hybrid_beta)) : 0.0;
    double beta_dual_eff = do_dual_res ? std::max(0.0, std::min(1.0, cfg.dual_res_beta)) : 0.0;
    if (beta_ens_eff + beta_dual_eff > 1.0) {
        const double inv_sum = 1.0 / (beta_ens_eff + beta_dual_eff);
        beta_ens_eff  *= inv_sum;
        beta_dual_eff *= inv_sum;
    }
    const double w_stat_eff = std::max(0.0, 1.0 - beta_ens_eff - beta_dual_eff);
    const double beta_eff   = beta_ens_eff + beta_dual_eff;
    const bool do_varbc   = (!cfg.pass2_meso_mode) && cfg.enable_varbc && (varbc_state == nullptr || varbc_state->enabled);
    VarBCState local_varbc{};
    VarBCState& vbc_ref = (varbc_state != nullptr) ? *varbc_state : local_varbc;

    std::vector<det3dvar::VarObsItem> obs_used;
    std::vector<da::Observation> obs_raw_used;
    std::vector<double> inv_sig_base_used;
    std::vector<int> used_abi_cand_idx;
    std::vector<int> used_abi_acc_idx;
    std::vector<int> used_ro_cand_idx;
    std::vector<int> used_ro_acc_idx;
    std::vector<int> used_mw_cand_idx;
    std::vector<int> used_mw_acc_idx;
    // Maps unified column-Jacobian slot -> (src_kind: 0=ABI, 1=GPSRO, 2=MW_TB; src_cand_idx)
    std::vector<std::pair<int, int>> used_coljac_src;
    std::vector<int> used_orig_idx;
    View2D<double> abi_jpi_cand, abi_jth_cand, abi_jqv_cand;
    View2D<double> ro_jpi_cand, ro_jth_cand, ro_jqv_cand;
    View2D<double> mw_jpi_cand, mw_jth_cand, mw_jqv_cand;
    int n_psfc = 0, n_ua = 0, n_sfc = 0, n_ipw = 0, n_abi = 0, n_gpsro = 0, n_mw = 0, n_rej = 0;

    // Host mirrors of 4D / FGAT observation trajectory when active (supports BOTH n_ens == 1 FGAT & n_ens >= 2 4DEnVar)
    std::vector<int> h_rec_4d;
    std::vector<double> h_yb_mean_4d, h_yb_std_4d;
    if (has_fgat_traj) {
        auto m_rec = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, traj_4d->recorded);
        auto m_yb  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, traj_4d->yb_vals);
        const int n4 = traj_4d->n_obs;
        h_rec_4d.resize(static_cast<size_t>(n4), 0);
        h_yb_mean_4d.assign(static_cast<size_t>(n4), 0.0);
        h_yb_std_4d.assign(static_cast<size_t>(n4), 0.0);
        const double inv_ne = 1.0 / static_cast<double>(ne_cov);
        for (int m = 0; m < n4; ++m) {
            h_rec_4d[static_cast<size_t>(m)] = m_rec(m);
            if (m_rec(m) == 0) continue;
            double mu = 0.0;
            for (int e = 0; e < ne_cov; ++e) mu += static_cast<double>(m_yb(m, e));
            mu *= inv_ne;
            double vv = 0.0;
            if (ne_cov >= 2) {
                for (int e = 0; e < ne_cov; ++e) {
                    const double dv = static_cast<double>(m_yb(m, e)) - mu;
                    vv += dv * dv;
                }
            }
            h_yb_mean_4d[static_cast<size_t>(m)] = mu;
            h_yb_std_4d[static_cast<size_t>(m)]  = (ne_cov >= 2) ? std::sqrt(vv / static_cast<double>(ne_cov - 1)) : 0.0;
        }
    }

    // Lifecycle Guard: precompute spatially varying Clausius-Clapeyron Q2m prior scale
    // BEFORE populating cand_sig_b (line ~7100) and pass directly into build_var_aux below.
    View2D<double> d_q2m_scale_pre;
    det3dvar::compute_q2m_prior_scale_gpu(grid, ref, state, cfg.bg_sigma_q2m, d_q2m_scale_pre);
    auto h_q2m_scale_pre = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_q2m_scale_pre);

    std::vector<double> orig_end_innov;
    {
        const int n_in = static_cast<int>(work_obs.size());
        View1D<da::Observation> d_in("var3d.in", n_in);
        auto h_in = Kokkos::create_mirror_view(d_in);
        for (int m = 0; m < n_in; ++m) h_in(m) = work_obs[static_cast<size_t>(m)];
        Kokkos::deep_copy(d_in, h_in);

        View1D<det3dvar::VarObsItem> d_out("var3d.ev", n_in);
        View1D<int> d_st("var3d.st", n_in);
        det3dvar::eval_3dvar_obs_gpu(grid, ref, state, cfg, nz, ny_s, nx_s, dx_s, dy_s, d_in, n_in, d_out, d_st);
        auto h_st = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_st);

        // Evaluate all-sky GOES ABI, GPS-RO, and all-sky MW radiances in dedicated zero-stack GPU kernels
        std::vector<int> abi_orig_list, ro_orig_list, mw_orig_list;
        for (int m = 0; m < n_in; ++m) {
            if (h_st(m) == 5) abi_orig_list.push_back(m);
            else if (h_st(m) == 6) ro_orig_list.push_back(m);
            else if (h_st(m) == 7) mw_orig_list.push_back(m);
        }
        const int n_abi_cand = static_cast<int>(abi_orig_list.size());
        if (n_abi_cand > 0) {
            View1D<int> d_abi_idx("var3d.abi_idx", n_abi_cand);
            auto h_aidx = Kokkos::create_mirror_view(d_abi_idx);
            for (int a = 0; a < n_abi_cand; ++a) h_aidx(a) = abi_orig_list[static_cast<size_t>(a)];
            Kokkos::deep_copy(d_abi_idx, h_aidx);
            abi_jpi_cand = View2D<double>("var3d.abijpi_c", n_abi_cand, nz);
            abi_jth_cand = View2D<double>("var3d.abijth_c", n_abi_cand, nz);
            abi_jqv_cand = View2D<double>("var3d.abijqv_c", n_abi_cand, nz);
            det3dvar::eval_abi_obs_gpu(grid, ref, state, d_in, d_abi_idx, n_abi_cand,
                                       vbc_ref, do_varbc, has_fgat_traj, d_out, d_st,
                                       abi_jpi_cand, abi_jth_cand, abi_jqv_cand);
        }
        const int n_ro_cand = static_cast<int>(ro_orig_list.size());
        if (n_ro_cand > 0) {
            View1D<int> d_ro_idx("var3d.ro_idx", n_ro_cand);
            auto h_ridx = Kokkos::create_mirror_view(d_ro_idx);
            for (int a = 0; a < n_ro_cand; ++a) h_ridx(a) = ro_orig_list[static_cast<size_t>(a)];
            Kokkos::deep_copy(d_ro_idx, h_ridx);
            ro_jpi_cand = View2D<double>("var3d.rojpi_c", n_ro_cand, nz);
            ro_jth_cand = View2D<double>("var3d.rojth_c", n_ro_cand, nz);
            ro_jqv_cand = View2D<double>("var3d.rojqv_c", n_ro_cand, nz);
            det3dvar::eval_gpsro_obs_gpu(grid, ref, state, d_in, d_ro_idx, n_ro_cand,
                                         d_out, d_st, ro_jpi_cand, ro_jth_cand, ro_jqv_cand);
        }
        const int n_mw_cand = static_cast<int>(mw_orig_list.size());
        if (n_mw_cand > 0) {
            View1D<int> d_mw_idx("var3d.mw_idx", n_mw_cand);
            auto h_midx = Kokkos::create_mirror_view(d_mw_idx);
            for (int a = 0; a < n_mw_cand; ++a) h_midx(a) = mw_orig_list[static_cast<size_t>(a)];
            Kokkos::deep_copy(d_mw_idx, h_midx);
            mw_jpi_cand = View2D<double>("var3d.mwjpi_c", n_mw_cand, nz);
            mw_jth_cand = View2D<double>("var3d.mwjth_c", n_mw_cand, nz);
            mw_jqv_cand = View2D<double>("var3d.mwjqv_c", n_mw_cand, nz);
            det3dvar::eval_mw_obs_gpu(grid, ref, state, d_in, d_mw_idx, n_mw_cand,
                                      vbc_ref, do_varbc, d_out, d_st,
                                      mw_jpi_cand, mw_jth_cand, mw_jqv_cand);
        }
        if (n_abi_cand > 0 || n_ro_cand > 0 || n_mw_cand > 0) {
            h_st = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_st);
        }

        auto h_out = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_out);

        std::vector<da::Observation> cand_obs;
        std::vector<double> cand_bg, cand_sig_b;
        std::vector<int> cand_idx;
        cand_obs.reserve(static_cast<size_t>(n_in));
        cand_bg.reserve(static_cast<size_t>(n_in));
        cand_sig_b.reserve(static_cast<size_t>(n_in));
        cand_idx.reserve(static_cast<size_t>(n_in));
        orig_end_innov.assign(static_cast<size_t>(n_in), 0.0);

        for (int m = 0; m < n_in; ++m) {
            const auto& ob = work_obs[static_cast<size_t>(m)];
            const auto tp = static_cast<da::ObsType>(ob.type);
            const bool use_fgat_obs = has_fgat_traj && !da::is_mw_obs(tp) && !da::is_gpsro_obs(tp);
            if (use_fgat_obs && (m >= static_cast<int>(h_rec_4d.size()) || h_rec_4d[static_cast<size_t>(m)] == 0)) {
                continue;
            }
            if (h_st(m) == -1) {
                ++n_rej;
            } else if (h_st(m) > 0) {
                orig_end_innov[static_cast<size_t>(m)] = h_out(m).innov;
                double bias_bg = 0.0;
                if (h_st(m) == 5 && do_varbc) {
                    const int ch = h_out(m).abi_ch;
                    if (ch >= 0 && ch < VarBCState::kNumChannels) {
                        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
                            bias_bg += vbc_ref.beta[ch][p] * h_out(m).abi_pred[p];
                        }
                    }
                    h_out(m).innov -= bias_bg;
                } else if (h_st(m) == 7 && do_varbc) {
                    const int ch = h_out(m).mw_ch;
                    if (ch >= 0 && ch < VarBCState::kNumMwChannels) {
                        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
                            bias_bg += vbc_ref.mw_beta[ch][p] * h_out(m).abi_pred[p];
                        }
                    }
                    h_out(m).innov -= bias_bg;
                }
                if (use_fgat_obs) {
                    const double bg4 = h_yb_mean_4d[static_cast<size_t>(m)] + bias_bg;
                    h_out(m).innov = static_cast<double>(ob.value) - bg4;
                    const double max_d_fgat = (tp == da::ObsType::Psfc) ? 4000.0
                                            : (tp == da::ObsType::Q2m || tp == da::ObsType::Qv3D) ? 0.015
                                            : (tp == da::ObsType::T2m || tp == da::ObsType::T3D || tp == da::ObsType::Theta3D) ? 25.0
                                            : (tp == da::ObsType::IPW) ? 40.0
                                            : da::is_abi_obs(tp) ? 65.0
                                            : (tp == da::ObsType::GPSRO) ? 0.015
                                            : (tp == da::ObsType::MW_TB) ? 100.0 : 60.0;
                    if (!std::isfinite(h_out(m).innov) || std::abs(h_out(m).innov) > max_d_fgat) {
                        ++n_rej;
                        continue;
                    }
                }

                const double sc_sfc_qc = std::sqrt(std::max(0.0, cfg.cascade_sfc_var_frac));
                const double sc_3d_qc  = std::sqrt(std::max(0.0, cfg.cascade_3d_var_frac));
                double sb = cfg.bg_sigma_theta_k * sc_3d_qc;
                if (tp == da::ObsType::T2m) {
                    sb = cfg.bg_sigma_t2m_k * sc_sfc_qc;
                } else if (tp == da::ObsType::Q2m) {
                    const int jq = std::max(0, std::min(ny - 1, h_out(m).j0));
                    const int iq = std::max(0, std::min(nx - 1, h_out(m).i0));
                    sb = cfg.bg_sigma_q2m * h_q2m_scale_pre(jq, iq) * sc_sfc_qc;
                } else if (tp == da::ObsType::U10m || tp == da::ObsType::V10m) {
                    sb = cfg.bg_sigma_uv10 * sc_sfc_qc;
                } else if (tp == da::ObsType::Psfc) {
                    const double dpdpi_avg = 0.25 * (h_out(m).c_pi[0] + h_out(m).c_pi[1] +
                                                     h_out(m).c_pi[2] + h_out(m).c_pi[3]);
                    sb = cfg.bg_sigma_ps_pi * std::max(1.0e4, std::abs(dpdpi_avg));
                } else if (tp == da::ObsType::Qv3D) {
                    sb = cfg.bg_sigma_qv * sc_3d_qc;
                } else if (tp == da::ObsType::U3D || tp == da::ObsType::V3D) {
                    sb = std::hypot(cfg.bg_sigma_uv_unb * sc_3d_qc, 8.0 * sc_3d_qc);
                } else if (tp == da::ObsType::IPW) {
                    sb = 4.0;
                } else if (da::is_abi_obs(tp)) {
                    sb = 3.5;
                } else if (tp == da::ObsType::GPSRO) {
                    const double ro_bg = std::abs(static_cast<double>(ob.value) - h_out(m).innov);
                    sb = std::max(5.0e-5, 0.05 * std::max(1.0e-4, ro_bg));
                } else if (tp == da::ObsType::MW_TB) {
                    sb = 4.0;
                }
                if (use_4d && use_fgat_obs && h_yb_std_4d[static_cast<size_t>(m)] > 1.0e-6) {
                    sb = std::hypot(std::sqrt(1.0 - beta_eff) * sb, std::sqrt(beta_eff) * h_yb_std_4d[static_cast<size_t>(m)]);
                }
                cand_obs.push_back(ob);
                cand_bg.push_back(static_cast<double>(ob.value) - h_out(m).innov);
                cand_sig_b.push_back(sb);
                cand_idx.push_back(m);
            }
        }

        if (!cand_obs.empty()) {
            // FGAT-index-preserving co-located same-cell Surface & Psfc superobbing.
            // Merges duplicate reports (e.g. MADIS metar + hfmetar in cached obs_hr_*.csv) sharing the
            // same (type, j_cell, i_cell) [and |dz| <= 25 m for Psfc] via precision-weighted averaging
            // with correlated-sensor error floor sigma_eff = min_i(sigma_i) (exact 0-ULP no-op when N=1!).
            {
                const double inv_dx_f = 1.0 / std::max(1.0, grid.cfg.dx);
                const double inv_dy_f = 1.0 / std::max(1.0, grid.cfg.dy);
                std::unordered_map<uint64_t, std::vector<size_t>> cell_groups;
                cell_groups.reserve(cand_obs.size());
                std::vector<uint8_t> cand_keep(cand_obs.size(), uint8_t(1));
                for (size_t c = 0; c < cand_obs.size(); ++c) {
                    const int m = cand_idx[c];
                    const int st = h_st(m);
                    if (st != 1 && st != 3) continue;
                    int jc = h_out(m).j0, ic = h_out(m).i0;
                    int z_bin = 0;
                    if (st == 1) {
                        ic = std::max(0, std::min(nx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].x_m) * inv_dx_f))));
                        jc = std::max(0, std::min(ny - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].y_m) * inv_dy_f))));
                        z_bin = static_cast<int>(std::floor(static_cast<double>(cand_obs[c].z_m) / 25.0 + 0.5)) + 500;
                    }
                    const int lm_bit = (static_cast<double>(cand_obs[c].land_mask) >= 0.5) ? 1 : 0;
                    const uint64_t key = (static_cast<uint64_t>(cand_obs[c].type & 0x3F) << 56) |
                                         (static_cast<uint64_t>(lm_bit & 0x1) << 55) |
                                         (static_cast<uint64_t>(z_bin & 0x7FFF) << 40) |
                                         (static_cast<uint64_t>(static_cast<uint32_t>(jc) & 0xFFFFF) << 20) |
                                         static_cast<uint64_t>(static_cast<uint32_t>(ic) & 0xFFFFF);
                    cell_groups[key].push_back(c);
                }
                bool any_merged = false;
                for (const auto& kv : cell_groups) {
                    const auto& grp = kv.second;
                    if (grp.size() <= 1u) continue;
                    // For Psfc, enforce strict |z_m - z_rep| <= 25 m guard
                    size_t c_rep = grp[0];
                    double best_inv_sig = h_out(cand_idx[c_rep]).inv_sig;
                    for (size_t idx = 1; idx < grp.size(); ++idx) {
                        const size_t ci = grp[idx];
                        const double isig = h_out(cand_idx[ci]).inv_sig;
                        if (isig > best_inv_sig) {
                            best_inv_sig = isig;
                            c_rep = ci;
                        }
                    }
                    const int m_rep = cand_idx[c_rep];
                    const bool is_psfc = (h_st(m_rep) == 1);
                    const double z_rep = static_cast<double>(cand_obs[c_rep].z_m);
                    double w_sum = 0.0, innov_sum = 0.0, bg_sum = 0.0, x_sum = 0.0, y_sum = 0.0;
                    double max_isig = 0.0;
                    int n_merged = 0;
                    for (size_t ci : grp) {
                        if (is_psfc && std::abs(static_cast<double>(cand_obs[ci].z_m) - z_rep) > 25.0) continue;
                        const int mi = cand_idx[ci];
                        const double wi = std::max(1.0e-18, h_out(mi).inv_r);
                        w_sum     += wi;
                        innov_sum += wi * h_out(mi).innov;
                        bg_sum    += wi * cand_bg[ci];
                        x_sum     += wi * static_cast<double>(cand_obs[ci].x_m);
                        y_sum     += wi * static_cast<double>(cand_obs[ci].y_m);
                        max_isig   = std::max(max_isig, h_out(mi).inv_sig);
                        if (ci != c_rep) {
                            cand_keep[ci] = uint8_t(0);
                            any_merged = true;
                        }
                        ++n_merged;
                    }
                    if (n_merged >= 2 && w_sum > 0.0 && max_isig > 0.0) {
                        const double innov_bar = innov_sum / w_sum;
                        const double bg_bar    = bg_sum / w_sum;
                        h_out(m_rep).innov   = innov_bar;
                        h_out(m_rep).inv_sig = max_isig;
                        h_out(m_rep).inv_r   = max_isig * max_isig;
                        cand_bg[c_rep]           = bg_bar;
                        cand_obs[c_rep].value    = static_cast<Real>(bg_bar + innov_bar);
                        cand_obs[c_rep].error_std = static_cast<Real>(1.0 / max_isig);
                        cand_obs[c_rep].x_m      = static_cast<Real>(x_sum / w_sum);
                        cand_obs[c_rep].y_m      = static_cast<Real>(y_sum / w_sum);
                    }
                }
                if (any_merged) {
                    size_t dst = 0;
                    for (size_t c = 0; c < cand_obs.size(); ++c) {
                        if (cand_keep[c] == 0) continue;
                        if (dst != c) {
                            cand_obs[dst]   = cand_obs[c];
                            cand_bg[dst]    = cand_bg[c];
                            cand_sig_b[dst] = cand_sig_b[c];
                            cand_idx[dst]   = cand_idx[c];
                        }
                        ++dst;
                    }
                    cand_obs.resize(dst);
                    cand_bg.resize(dst);
                    cand_sig_b.resize(dst);
                    cand_idx.resize(dst);
                }
            }

            // Spatial buddy check + configurable hard gross-error guard (8-10 sigma under Huber VarQC).
            // Huber IRLS weights are computed freshly per outer loop from unweighted inv_sig_base (zero double-weighting!).
            std::vector<uint8_t> qc_ok(cand_obs.size(), uint8_t(1));
            std::vector<double> huber_w_bg(cand_obs.size(), 1.0);
            const double c_huber_cfg = std::max(0.5, cfg.varqc_huber_c);
            const double c_gross_iso = cfg.varqc_huber
                ? std::max(c_huber_cfg, cfg.varqc_gross_sigma)
                : std::max(0.5, cfg.varqc_gross_sigma);
            const double c_gross_res = cfg.varqc_huber ? std::max(c_gross_iso, 10.0) : c_gross_iso;
            const double c_huber_bg  = cfg.varqc_huber ? c_huber_cfg : c_gross_iso;
            da::apply_buddy_and_huber_qc(cand_obs, cand_bg, cand_sig_b, grid,
                                         state.sfc.land_mask, qc_ok, huber_w_bg,
                                         c_huber_bg, c_gross_res, c_gross_iso);

            // Unified two-radius (60 -> 110 km) dryline-safe screen buddy QC, isolated gross-error cap
            // (3.6*sig_tot screen / 4.5*sig_tot non-screen), 90 km cross-mask coastal wind check, and physical
            // dewpoint/marine-SST sanity guards across all 4 screen types (T2m, Q2m, U10m, V10m).
            // Strictly gated per obs type on type_c.size() >= 4u && cfg.varqc_huber so small synthetic
            // checks (varqc_gross_sigma = 9.0) and explicit varqc_huber=false unit tests remain preserved.
            if (cfg.varqc_huber && cand_obs.size() >= 4u) {
                std::unordered_map<int, std::vector<size_t>> by_type;
                by_type.reserve(16);
                for (size_t c = 0; c < cand_obs.size(); ++c) {
                    if (qc_ok[c] != 0 && huber_w_bg[c] > 0.0) {
                        by_type[cand_obs[c].type].push_back(c);
                    }
                }
                bool any_ge4 = false;
                for (const auto& kv : by_type) {
                    if (kv.second.size() >= 4u) { any_ge4 = true; break; }
                }
                if (any_ge4) {
                    const int ng_q = grid.cfg.ng;
                    const int ne_q = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
                    const double inv_ne_q = 1.0 / static_cast<double>(ne_q);
                    auto h_topo_q  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.h_topo);
                    auto h_lm_q    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);
                    auto h_t2m_q   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t2m);
                    auto h_tskin_q = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t_skin);

                    std::vector<double> c_topo(cand_obs.size(), 0.0);
                    std::vector<double> c_glm(cand_obs.size(), 1.0);
                    std::vector<double> c_t2bg(cand_obs.size(), 285.0);
                    std::vector<double> c_tsbg(cand_obs.size(), 285.0);
                    for (const auto& kv : by_type) {
                        if (kv.second.size() < 4u) continue;
                        for (size_t c : kv.second) {
                            const int ix_f = std::max(0, std::min(nx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].x_m) / grid.cfg.dx))));
                            const int iy_f = (ny > 1) ? std::max(0, std::min(ny - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].y_m) / grid.cfg.dy)))) : 0;
                            const int gj_f = ng_q + iy_f, gi_f = ng_q + ix_f;
                            c_topo[c] = static_cast<double>(h_topo_q(gj_f, gi_f));
                            c_glm[c]  = static_cast<double>(h_lm_q(gj_f, gi_f));
                            double t2_s = 0.0, ts_s = 0.0;
                            for (int e = 0; e < ne_q; ++e) {
                                t2_s += static_cast<double>(h_t2m_q(e, gj_f, gi_f));
                                ts_s += static_cast<double>(h_tskin_q(e, gj_f, gi_f));
                            }
                            c_t2bg[c] = t2_s * inv_ne_q;
                            c_tsbg[c] = ts_s * inv_ne_q;
                        }
                    }

                    auto median_vec = [](std::vector<double>& v) -> double {
                        std::sort(v.begin(), v.end());
                        const size_t k = v.size();
                        return (k & 1u) ? v[k / 2] : 0.5 * (v[k / 2 - 1] + v[k / 2]);
                    };

                    const double r_bin  = 55000.0;
                    const double inv_rb = 1.0 / r_bin;
                    const int nbx = std::max(1, static_cast<int>(std::ceil(nx * grid.cfg.dx * inv_rb)) + 1);
                    const int nby = std::max(1, static_cast<int>(std::ceil(ny * grid.cfg.dy * inv_rb)) + 1);
                    const double r2_60  = 60000.0 * 60000.0;
                    const double r2_90  = 90000.0 * 90000.0;
                    const double r2_110 = 110000.0 * 110000.0;
                    const double r2_120 = 120000.0 * 120000.0;

                    std::vector<std::vector<size_t>> bins(static_cast<size_t>(nbx * nby));
                    std::vector<double> bud_60, bud_110, bud_cm90, dev_v;
                    std::vector<size_t> rej_list;

                    for (const auto& kv : by_type) {
                        const int tp_int = kv.first;
                        const auto& type_c = kv.second;
                        if (type_c.size() < 4u) continue;

                        const auto tp = static_cast<da::ObsType>(tp_int);
                        const bool is_screen = (tp == da::ObsType::T2m || tp == da::ObsType::Q2m ||
                                                tp == da::ObsType::U10m || tp == da::ObsType::V10m);
                        const bool is_wind10 = (tp == da::ObsType::U10m || tp == da::ObsType::V10m);
                        for (auto& b : bins) b.clear();
                        for (size_t c : type_c) {
                            const int bx = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].x_m) * inv_rb))));
                            const int by = (ny > 1) ? std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].y_m) * inv_rb)))) : 0;
                            bins[static_cast<size_t>(by * nbx + bx)].push_back(c);
                        }

                        rej_list.clear();
                        for (size_t ca : type_c) {
                            const double obs_val = static_cast<double>(cand_obs[ca].value);
                            const double d_ca    = obs_val - cand_bg[ca];
                            const double sig_o   = std::max(1.0e-6, static_cast<double>(cand_obs[ca].error_std));
                            const double sig_b   = std::max(0.0, cand_sig_b[ca]);
                            const double sig_tot = std::sqrt(sig_o * sig_o + sig_b * sig_b);
                            const double z_ca    = std::abs(d_ca) / std::max(1.0e-9, sig_tot);
                            const double lm_a    = static_cast<double>(cand_obs[ca].land_mask);

                            if (is_screen) {
                                // Physical gross sanity guards:
                                // (a) Stuck -45 C dewpoint AWOS hygrometer (e.g. KAQR Q2m < 0.15 g/kg in T2m_bg > 270 K air)
                                if (tp == da::ObsType::Q2m && obs_val < 1.5e-4 &&
                                    c_t2bg[ca] > 270.0 && d_ca < -2.0e-3) {
                                    rej_list.push_back(ca);
                                    continue;
                                }
                                // (b) Uncalibrated warm/cold ship deck sensor over open unfrozen marine water
                                if (tp == da::ObsType::T2m && lm_a < 0.5 && c_glm[ca] < 0.5 &&
                                    c_tsbg[ca] > 275.0 && std::abs(obs_val - c_tsbg[ca]) > 9.0 &&
                                    std::abs(d_ca) > 5.0) {
                                    rej_list.push_back(ca);
                                    continue;
                                }

                                const int bx0 = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].x_m) * inv_rb))));
                                const int by0 = (ny > 1) ? std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].y_m) * inv_rb)))) : 0;
                                bud_60.clear();
                                bud_110.clear();
                                bud_cm90.clear();
                                for (int by = std::max(0, by0 - 2); by <= std::min(nby - 1, by0 + 2); ++by) {
                                    for (int bx = std::max(0, bx0 - 2); bx <= std::min(nbx - 1, bx0 + 2); ++bx) {
                                        for (size_t cb : bins[static_cast<size_t>(by * nbx + bx)]) {
                                            if (cb == ca) continue;
                                            const double dxo = static_cast<double>(cand_obs[cb].x_m) - static_cast<double>(cand_obs[ca].x_m);
                                            const double dyo = (ny > 1) ? (static_cast<double>(cand_obs[cb].y_m) - static_cast<double>(cand_obs[ca].y_m)) : 0.0;
                                            const double r2  = dxo * dxo + dyo * dyo;
                                            if (r2 > r2_110) continue;
                                            const double dz_obs  = std::abs(static_cast<double>(cand_obs[cb].z_m) - static_cast<double>(cand_obs[ca].z_m));
                                            const double dz_topo = std::abs(c_topo[cb] - c_topo[ca]);
                                            const double d_cb    = static_cast<double>(cand_obs[cb].value) - cand_bg[cb];
                                            const bool same_m    = (std::abs(static_cast<double>(cand_obs[cb].land_mask) - lm_a) <= 0.5);
                                            if (same_m) {
                                                if (r2 <= r2_60 && dz_obs <= 500.0 && dz_topo <= 500.0) {
                                                    bud_60.push_back(d_cb);
                                                }
                                                if (dz_obs <= 350.0 && dz_topo <= 350.0) {
                                                    bud_110.push_back(d_cb);
                                                }
                                            }
                                            if ((is_wind10 || tp == da::ObsType::Q2m) &&
                                                r2 <= r2_90 && dz_obs <= 300.0 && dz_topo <= 300.0) {
                                                bud_cm90.push_back(d_cb);
                                            }
                                        }
                                    }
                                }

                                const double sig_oa = (tp == da::ObsType::Q2m) ? std::max(0.75e-3, sig_o)
                                                    : (tp == da::ObsType::T2m) ? std::max(0.90, sig_o)
                                                                               : std::max(1.35, sig_o);
                                bool bad = false;
                                if (bud_60.size() >= 3u) {
                                    // Primary (60 km, z-unconditional): tight local same-mask buddy check
                                    const double d_med = median_vec(bud_60);
                                    dev_v.resize(bud_60.size());
                                    for (size_t q = 0; q < bud_60.size(); ++q) dev_v[q] = std::abs(bud_60[q] - d_med);
                                    const double mad   = 1.4826 * median_vec(dev_v);
                                    const double s_bud = std::max(sig_oa, mad);
                                    if (std::abs(d_ca - d_med) > 3.0 * s_bud) bad = true;
                                } else if (bud_110.size() >= 3u) {
                                    // Fallback (110 km rural AWOS radius, only when <3 buddies in 60 km):
                                    // gated by dryline/frontal airmass consensus MAD cap + physical floor!
                                    const double d_med = median_vec(bud_110);
                                    dev_v.resize(bud_110.size());
                                    for (size_t q = 0; q < bud_110.size(); ++q) dev_v[q] = std::abs(bud_110[q] - d_med);
                                    const double mad     = 1.4826 * median_vec(dev_v);
                                    const double mad_max = (tp == da::ObsType::Q2m) ? 1.2e-3
                                                         : (tp == da::ObsType::T2m) ? 1.8
                                                                                    : 2.2;
                                    const double flr     = (tp == da::ObsType::Q2m) ? 2.5e-3
                                                         : (tp == da::ObsType::T2m) ? 3.5
                                                                                    : 4.8;
                                    if (mad <= mad_max) {
                                        const double s_bud = std::max(sig_oa, mad);
                                        if (std::abs(d_ca - d_med) > std::max(3.5 * s_bud, flr)) bad = true;
                                    } else if (z_ca > 4.5 ||
                                               std::abs(d_ca - d_med) > std::max(4.5 * std::max(sig_oa, mad), 1.8 * flr)) {
                                        // A4-Q2M: Reject gross local broken sensors even when regional MAD is elevated
                                        bad = true;
                                    }
                                } else {
                                    // Sparse / isolated screen station (<3 same-mask buddies in 110 km)
                                    const double z_cap = (bud_110.size() < 2u) ? 3.6 : 4.0;
                                    if (z_ca > z_cap) bad = true;
                                    if (!bad && bud_110.size() == 2u) {
                                        const double mad2 = std::abs(bud_110[0] - bud_110[1]);
                                        const double mad_max = (tp == da::ObsType::Q2m) ? 1.2e-3
                                                             : (tp == da::ObsType::T2m) ? 1.8
                                                                                        : 2.2;
                                        const double flr = (tp == da::ObsType::Q2m) ? 2.5e-3
                                                         : (tp == da::ObsType::T2m) ? 3.5
                                                                                    : 4.8;
                                        if (mad2 <= mad_max &&
                                            std::abs(d_ca - 0.5 * (bud_110[0] + bud_110[1])) >
                                                std::max(4.0 * sig_oa, 1.25 * flr)) {
                                            bad = true;
                                        }
                                    }
                                    if (!bad && tp == da::ObsType::Q2m && bud_cm90.size() >= 2u) {
                                        // A4-Q2M: Cross-mask gross-error check for isolated coastal/island hygrometers
                                        const double d_med_cm = median_vec(bud_cm90);
                                        dev_v.resize(bud_cm90.size());
                                        for (size_t q = 0; q < bud_cm90.size(); ++q) {
                                            dev_v[q] = std::abs(bud_cm90[q] - d_med_cm);
                                        }
                                        const double mad_cm = 1.4826 * median_vec(dev_v);
                                        const double s_cm   = std::max(1.0e-3, mad_cm);
                                        if (std::abs(d_ca - d_med_cm) > std::max(5.5e-3, 4.5 * s_cm)) {
                                            bad = true;
                                        }
                                    }
                                }
                                // WIND-DA4: Unconditional 90 km cross-mask wind buddy QC (catches broken coastal
                                // buoys even when >=3 marine neighbors exist with high MAD).
                                if (!bad && is_wind10 && bud_cm90.size() >= 2u) {
                                    const double d_med_cm = median_vec(bud_cm90);
                                    dev_v.resize(bud_cm90.size());
                                    for (size_t q = 0; q < bud_cm90.size(); ++q) {
                                        dev_v[q] = std::abs(bud_cm90[q] - d_med_cm);
                                    }
                                    const double mad_cm = 1.4826 * median_vec(dev_v);
                                    const double s_cm   = std::max(1.85, mad_cm);
                                    if (std::abs(d_ca - d_med_cm) > std::max(6.5, 3.8 * s_cm)) {
                                        bad = true;
                                    }
                                }
                                if (bad) rej_list.push_back(ca);
                            } else if (z_ca > 4.5) {
                                // Non-screen isolated gross-error cap (4.5 * sig_tot when <2 buddies in 120 km)
                                const int bx0 = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].x_m) * inv_rb))));
                                const int by0 = (ny > 1) ? std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].y_m) * inv_rb)))) : 0;
                                int n_bud_ns = 0;
                                for (int by = std::max(0, by0 - 3); by <= std::min(nby - 1, by0 + 3) && n_bud_ns < 2; ++by) {
                                    for (int bx = std::max(0, bx0 - 3); bx <= std::min(nbx - 1, bx0 + 3) && n_bud_ns < 2; ++bx) {
                                        for (size_t cb : bins[static_cast<size_t>(by * nbx + bx)]) {
                                            if (cb == ca) continue;
                                            if (std::abs(static_cast<double>(cand_obs[cb].z_m) -
                                                         static_cast<double>(cand_obs[ca].z_m)) > 1000.0) continue;
                                            const double dxo = static_cast<double>(cand_obs[cb].x_m) - static_cast<double>(cand_obs[ca].x_m);
                                            const double dyo = (ny > 1) ? (static_cast<double>(cand_obs[cb].y_m) - static_cast<double>(cand_obs[ca].y_m)) : 0.0;
                                            if (dxo * dxo + dyo * dyo <= r2_120) {
                                                ++n_bud_ns;
                                                if (n_bud_ns >= 2) break;
                                            }
                                        }
                                    }
                                }
                                if (n_bud_ns < 2) rej_list.push_back(ca);
                            }
                        }

                        for (size_t ca : rej_list) {
                            qc_ok[ca]      = 0u;
                            huber_w_bg[ca] = 0.0;
                        }
                    }
                }
            }

            // Spatial-correlation + FGAT-cycling R-inflation for dense same-channel GOES ABI & MW_TB radiances
            std::vector<size_t> passing_abi_c;
            for (size_t c = 0; c < cand_obs.size(); ++c) {
                const int st_c = h_st(cand_idx[c]);
                if (qc_ok[c] != 0 && huber_w_bg[c] > 0.0 && (st_c == 5 || st_c == 7)) {
                    passing_abi_c.push_back(c);
                }
            }
            std::vector<double> abi_r_inf(cand_obs.size(), 1.0);
            if (passing_abi_c.size() > 1u && cfg.abi_corr_radius_m > 1.0 && cfg.abi_r_inflate_max > 1.0) {
                // Exact O(N) 2D spatial-bin neighbor counting (0-ULP identical to pairwise scan)
                const double cell_m   = cfg.abi_corr_radius_m;
                const double inv_cell = 1.0 / cell_m;
                const double r2_corr  = cell_m * cell_m;
                const int nbx_r = std::max(1, static_cast<int>(std::ceil(nx * grid.cfg.dx * inv_cell)) + 1);
                const int nby_r = (ny > 1)
                                      ? std::max(1, static_cast<int>(std::ceil(ny * grid.cfg.dy * inv_cell)) + 1)
                                      : 1;
                std::vector<std::vector<size_t>> rad_bins(static_cast<size_t>(nbx_r) * static_cast<size_t>(nby_r));
                for (size_t c : passing_abi_c) {
                    const int bx = std::max(0, std::min(nbx_r - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].x_m) * inv_cell))));
                    const int by = (nby_r > 1)
                                       ? std::max(0, std::min(nby_r - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].y_m) * inv_cell))))
                                       : 0;
                    rad_bins[static_cast<size_t>(by) * static_cast<size_t>(nbx_r) + static_cast<size_t>(bx)].push_back(c);
                }
                for (size_t ca : passing_abi_c) {
                    const int ch_a = (h_st(cand_idx[ca]) == 7)
                                         ? static_cast<int>(std::llround(static_cast<double>(cand_obs[ca].z_m)))
                                         : -1;
                    const int bx0 = std::max(0, std::min(nbx_r - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].x_m) * inv_cell))));
                    const int by0 = (nby_r > 1)
                                        ? std::max(0, std::min(nby_r - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].y_m) * inv_cell))))
                                        : 0;
                    int n_nbr = 0;
                    const int by_lo = std::max(0, by0 - 1), by_hi = std::min(nby_r - 1, by0 + 1);
                    const int bx_lo = std::max(0, bx0 - 1), bx_hi = std::min(nbx_r - 1, bx0 + 1);
                    for (int by = by_lo; by <= by_hi; ++by) {
                        for (int bx = bx_lo; bx <= bx_hi; ++bx) {
                            const auto& bucket = rad_bins[static_cast<size_t>(by) * static_cast<size_t>(nbx_r) + static_cast<size_t>(bx)];
                            for (size_t cb : bucket) {
                                if (ca == cb || cand_obs[ca].type != cand_obs[cb].type) continue;
                                if (ch_a >= 0 && static_cast<int>(std::llround(static_cast<double>(cand_obs[cb].z_m))) != ch_a) continue;
                                const double dxo = static_cast<double>(cand_obs[ca].x_m - cand_obs[cb].x_m);
                                const double dyo = static_cast<double>(cand_obs[ca].y_m - cand_obs[cb].y_m);
                                if (dxo * dxo + dyo * dyo <= r2_corr) ++n_nbr;
                            }
                        }
                    }
                    abi_r_inf[ca] = std::min(cfg.abi_r_inflate_max, 1.0 + 0.25 * static_cast<double>(n_nbr));
                }
            }
            if (has_fgat_traj && cfg.abi_fgat_r_inflate > 1.0) {
                for (size_t ca : passing_abi_c) {
                    abi_r_inf[ca] *= cfg.abi_fgat_r_inflate;
                }
            }

            // Factor A: Per-occultation 3D column vertical-correlation & FGAT R-inflation for GPS-RO (h_st == 6)
            // Replaces inadequate fixed 2.0x single-level factor so multi-level profiles never inject dPsfc waves.
            std::vector<double> ro_r_inf(cand_obs.size(), 1.0);
            {
                std::vector<size_t> passing_ro_c;
                for (size_t c = 0; c < cand_obs.size(); ++c) {
                    if (qc_ok[c] != 0 && huber_w_bg[c] > 0.0 && h_st(cand_idx[c]) == 6) {
                        passing_ro_c.push_back(c);
                    }
                }
                if (passing_ro_c.size() > 1u) {
                    const double r2_ro = 150000.0 * 150000.0;
                    const double dz_ro = 4000.0;
                    for (size_t ca : passing_ro_c) {
                        const double za = static_cast<double>(cand_obs[ca].z_m);
                        int n_vert_nbr = 0;
                        for (size_t cb : passing_ro_c) {
                            if (ca == cb) continue;
                            if (std::abs(za - static_cast<double>(cand_obs[cb].z_m)) > dz_ro) continue;
                            const double dxo = static_cast<double>(cand_obs[ca].x_m - cand_obs[cb].x_m);
                            const double dyo = static_cast<double>(cand_obs[ca].y_m - cand_obs[cb].y_m);
                            if (dxo * dxo + dyo * dyo <= r2_ro) ++n_vert_nbr;
                        }
                        ro_r_inf[ca] = std::min(16.0, 1.0 + 0.50 * static_cast<double>(n_vert_nbr));
                    }
                }
                if (has_fgat_traj) {
                    for (size_t ca : passing_ro_c) {
                        ro_r_inf[ca] *= 1.5;
                    }
                }
            }

            // DA-UA-QV: O(N) tiled 3D upper-air spatial-cluster & FGAT cycling R-inflation
            // Skips same-balloon vertical self-levels for thermodynamic soundings (Qv3D/Theta3D/T3D) and applies
            // decoupled ua_qv_r_inflate_max / ua_qv_fgat_r_inflate strictly to Qv3D.
            std::vector<double> ua_r_inf(cand_obs.size(), 1.0);
            {
                std::vector<size_t> passing_ua_c;
                passing_ua_c.reserve(cand_obs.size());
                for (size_t c = 0; c < cand_obs.size(); ++c) {
                    if (qc_ok[c] != 0 && huber_w_bg[c] > 0.0 && h_st(cand_idx[c]) == 2) {
                        passing_ua_c.push_back(c);
                    }
                }
                if (passing_ua_c.size() > 1u && cfg.ua_corr_radius_m > 1.0 &&
                    cfg.ua_corr_dz_m > 1.0 && (cfg.ua_r_inflate_max > 1.0 || cfg.ua_qv_r_inflate_max > 1.0)) {
                    const double r_corr  = cfg.ua_corr_radius_m;
                    const double r2_corr = r_corr * r_corr;
                    const double dz_corr = cfg.ua_corr_dz_m;
                    const int nbx = std::max(1, static_cast<int>(std::ceil((nx * grid.cfg.dx) / r_corr)));
                    const int nby = std::max(1, static_cast<int>(std::ceil((ny * grid.cfg.dy) / r_corr)));
                    std::vector<std::vector<size_t>> bins(static_cast<size_t>(nbx * nby));
                    for (size_t c : passing_ua_c) {
                        const int bx = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].x_m) / r_corr))));
                        const int by = std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].y_m) / r_corr))));
                        bins[static_cast<size_t>(by * nbx + bx)].push_back(c);
                    }
                    for (size_t ca : passing_ua_c) {
                        const auto tp_a = static_cast<da::ObsType>(cand_obs[ca].type);
                        const bool is_thermo_ua = (tp_a == da::ObsType::Qv3D ||
                                                   tp_a == da::ObsType::Theta3D ||
                                                   tp_a == da::ObsType::T3D);
                        const double cap_ua = (tp_a == da::ObsType::Qv3D) ? cfg.ua_qv_r_inflate_max : cfg.ua_r_inflate_max;
                        if (cap_ua <= 1.0) continue;
                        const int bx0 = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].x_m) / r_corr))));
                        const int by0 = std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].y_m) / r_corr))));
                        const double za = static_cast<double>(cand_obs[ca].z_m);
                        int n_nbr = 0;
                        int n_vert_nbr = 0;
                        for (int dby = -1; dby <= 1; ++dby) {
                            const int by = by0 + dby;
                            if (by < 0 || by >= nby) continue;
                            for (int dbx = -1; dbx <= 1; ++dbx) {
                                const int bx = bx0 + dbx;
                                if (bx < 0 || bx >= nbx) continue;
                                for (size_t cb : bins[static_cast<size_t>(by * nbx + bx)]) {
                                    if (ca == cb || cand_obs[ca].type != cand_obs[cb].type) continue;
                                    const double dza = std::abs(za - static_cast<double>(cand_obs[cb].z_m));
                                    const double dxo = static_cast<double>(cand_obs[ca].x_m - cand_obs[cb].x_m);
                                    const double dyo = static_cast<double>(cand_obs[ca].y_m - cand_obs[cb].y_m);
                                    const double r2_xy = dxo * dxo + dyo * dyo;
                                    // Mild vertical-correlation R-inflation on same-balloon thermodynamic soundings
                                    // (Qv3D, T3D, Theta3D; r < 2 km & 180 m <= |dz| <= 1500 m), excluding them from
                                    // horizontal cluster counting so single-RAOB profiles neither overfit nor double-count.
                                    if (is_thermo_ua && r2_xy < 4.0e6 && dza >= 180.0) {
                                        if (dza <= 1500.0) ++n_vert_nbr;
                                        continue;
                                    }
                                    if (dza > dz_corr) continue;
                                    if (r2_xy <= r2_corr) ++n_nbr;
                                }
                            }
                        }
                        ua_r_inf[ca] = std::min(cap_ua, 1.0 + 0.65 * static_cast<double>(n_nbr) +
                                                            0.35 * static_cast<double>(n_vert_nbr));
                    }
                }
                if (has_fgat_traj) {
                    for (size_t ca : passing_ua_c) {
                        const auto tp_a = static_cast<da::ObsType>(cand_obs[ca].type);
                        const double fg_ua = (tp_a == da::ObsType::Qv3D) ? cfg.ua_qv_fgat_r_inflate : cfg.ua_fgat_r_inflate;
                        if (fg_ua > 1.0) ua_r_inf[ca] *= fg_ua;
                    }
                }
            }

            // Decoupled post-superob O(N) tiled spatial-correlation & FGAT cycling R-inflation
            // (gentle cap on kinematic/mass U10m/V10m/Psfc vs stronger cap on dense thermodynamic T2m/Q2m)
            std::vector<double> sfc_r_inf(cand_obs.size(), 1.0);
            {
                std::vector<size_t> passing_sfc_c;
                passing_sfc_c.reserve(cand_obs.size());
                for (size_t c = 0; c < cand_obs.size(); ++c) {
                    const int st = h_st(cand_idx[c]);
                    if (qc_ok[c] != 0 && huber_w_bg[c] > 0.0 && (st == 1 || st == 3)) {
                        passing_sfc_c.push_back(c);
                    }
                }
                if (passing_sfc_c.size() > 1u && cfg.sfc_corr_radius_m > 1.0 &&
                    (cfg.sfc_r_inflate_max > 1.0 || cfg.sfc_wind_r_inflate_max > 1.0)) {
                    const double r_corr  = cfg.sfc_corr_radius_m;
                    const double r2_corr = r_corr * r_corr;
                    const int nbx = std::max(1, static_cast<int>(std::ceil((nx * grid.cfg.dx) / r_corr)));
                    const int nby = std::max(1, static_cast<int>(std::ceil((ny * grid.cfg.dy) / r_corr)));
                    std::vector<std::vector<size_t>> bins(static_cast<size_t>(nbx * nby));
                    for (size_t c : passing_sfc_c) {
                        const int bx = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].x_m) / r_corr))));
                        const int by = std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].y_m) / r_corr))));
                        bins[static_cast<size_t>(by * nbx + bx)].push_back(c);
                    }
                    for (size_t ca : passing_sfc_c) {
                        const auto tp_a = static_cast<da::ObsType>(cand_obs[ca].type);
                        const bool is_kin_mass = (h_st(cand_idx[ca]) == 1 ||
                                                  tp_a == da::ObsType::U10m ||
                                                  tp_a == da::ObsType::V10m);
                        const double sfc_cap   = is_kin_mass ? cfg.sfc_wind_r_inflate_max : cfg.sfc_r_inflate_max;
                        const double sfc_slope = is_kin_mass ? 0.20 : 0.30;
                        if (sfc_cap <= 1.0) continue;
                        const int bx0 = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].x_m) / r_corr))));
                        const int by0 = std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].y_m) / r_corr))));
                        const bool land_a = (static_cast<double>(cand_obs[ca].land_mask) >= 0.5);
                        int n_nbr = 0;
                        for (int dby = -1; dby <= 1; ++dby) {
                            const int by = by0 + dby;
                            if (by < 0 || by >= nby) continue;
                            for (int dbx = -1; dbx <= 1; ++dbx) {
                                const int bx = bx0 + dbx;
                                if (bx < 0 || bx >= nbx) continue;
                                for (size_t cb : bins[static_cast<size_t>(by * nbx + bx)]) {
                                    if (ca == cb || cand_obs[ca].type != cand_obs[cb].type) continue;
                                    if (cfg.var_coast_block && ((static_cast<double>(cand_obs[cb].land_mask) >= 0.5) != land_a)) continue;
                                    const double dxo = static_cast<double>(cand_obs[ca].x_m - cand_obs[cb].x_m);
                                    const double dyo = static_cast<double>(cand_obs[ca].y_m - cand_obs[cb].y_m);
                                    if (dxo * dxo + dyo * dyo <= r2_corr) ++n_nbr;
                                }
                            }
                        }
                        sfc_r_inf[ca] = std::min(sfc_cap, 1.0 + sfc_slope * static_cast<double>(n_nbr));
                    }
                }
                if (has_fgat_traj) {
                    for (size_t ca : passing_sfc_c) {
                        const auto tp_a = static_cast<da::ObsType>(cand_obs[ca].type);
                        const bool is_kin_mass = (h_st(cand_idx[ca]) == 1 ||
                                                  tp_a == da::ObsType::U10m ||
                                                  tp_a == da::ObsType::V10m);
                        const double fg_inf = is_kin_mass ? cfg.sfc_wind_fgat_r_inflate : cfg.sfc_fgat_r_inflate;
                        if (fg_inf > 1.0) sfc_r_inf[ca] *= fg_inf;
                    }
                }
            }

            obs_used.reserve(cand_obs.size());
            obs_raw_used.reserve(cand_obs.size());
            inv_sig_base_used.reserve(cand_obs.size());
            used_orig_idx.reserve(cand_obs.size());
            for (size_t c = 0; c < cand_obs.size(); ++c) {
                const int m = cand_idx[c];
                if (qc_ok[c] == 0 || huber_w_bg[c] <= 0.0) {
                    ++n_rej;
                    continue;
                }
                det3dvar::VarObsItem item = h_out(m);
                // Store unweighted base inv_sig (with ABI, 3D UA, and surface spatial/cycling R-inflation;
                // Huber IRLS weight is applied cleanly per outer loop without double-weighting!)
                const double r_inf_tot    = std::max(1.0, abi_r_inf[c] * ro_r_inf[c] * sfc_r_inf[c] * ua_r_inf[c]);
                const double inv_sig_base = item.inv_sig / std::sqrt(r_inf_tot);
                item.inv_sig = inv_sig_base;
                item.inv_r   = inv_sig_base * inv_sig_base;
                item.obs_4d_idx = m;
                const int acc_idx = static_cast<int>(obs_used.size());
                if (h_st(m) == 5) {
                    const int cand_a = item.abi_idx;
                    item.abi_idx = static_cast<int>(used_coljac_src.size());
                    used_coljac_src.push_back({0, cand_a});
                    used_abi_cand_idx.push_back(cand_a);
                    used_abi_acc_idx.push_back(acc_idx);
                    ++n_abi;
                } else if (h_st(m) == 6) {
                    const int cand_a = item.abi_idx;
                    item.abi_idx = static_cast<int>(used_coljac_src.size());
                    used_coljac_src.push_back({1, cand_a});
                    used_ro_cand_idx.push_back(cand_a);
                    used_ro_acc_idx.push_back(acc_idx);
                    ++n_gpsro;
                } else if (h_st(m) == 7) {
                    const int cand_a = item.abi_idx;
                    item.abi_idx = static_cast<int>(used_coljac_src.size());
                    used_coljac_src.push_back({2, cand_a});
                    used_mw_cand_idx.push_back(cand_a);
                    used_mw_acc_idx.push_back(acc_idx);
                    ++n_mw;
                } else if (h_st(m) == 1) {
                    ++n_psfc;
                } else if (h_st(m) == 2) {
                    ++n_ua;
                } else if (h_st(m) == 3) {
                    ++n_sfc;
                } else if (h_st(m) == 4) {
                    ++n_ipw;
                }
                obs_used.push_back(item);
                obs_raw_used.push_back(cand_obs[c]);
                inv_sig_base_used.push_back(inv_sig_base);
                used_orig_idx.push_back(m);
            }
        }
    }
    if (obs_used.empty()) {
        if (stats_out != nullptr) stats_out->n_obs_rejected = n_rej;
        return 0;
    }

    const int n_obs = static_cast<int>(obs_used.size());
    const int n_coljac = static_cast<int>(used_coljac_src.size());
    const int n_outer = std::max(1, cfg.var_outer_loops);
    const bool do_huber = cfg.varqc_huber;
    const double c_huber = std::max(0.5, cfg.varqc_huber_c);
    const bool has_syn = (n_psfc > 0 || n_ua > 0 || n_ipw > 0 || n_abi > 0 || n_gpsro > 0 || n_mw > 0);
    const bool has_sfc = (n_sfc > 0 || n_abi > 0 || n_mw > 0);
    const bool do_helm_inc = (helm != nullptr && cfg.project_helmholtz && has_syn);
    int iters = 0;
    int outer_loops_run = 0;
    int n_huber_dw = 0;
    double cost_init = 0.0, cost_after_outer1 = 0.0, cost_final = 0.0, rel_res = 0.0;
    bool monotone = true;

    // Single-member background velocity snapshot in Host RAM (0 B VRAM when do_helm_inc == false,
    // and only a single 2D k-slab in VRAM during post-projection restore) so Helmholtz continuity
    // projection acts STRICTLY on the DA wind increment (du, dv, dw) without recoiling across the
    // background PBL Ekman/synoptic flow.
    // Dedicated HostView3D<Real> allocations guarantee non-aliasing separate buffers on both CUDA and OpenMP.
    HostView3D<Real> h_u_bg0, h_v_bg0, h_w_bg0;
    det3dvar::VarPhys dx_final;
    det3dvar::VarAux aux_meta{};

    // Scoped Multi-Outer-Loop Dual/PSAS 3D-Var / Hybrid 3D/4D-EnVar solve:
    // 100% of temporary views (aux, w_tmp, eaux, ve_tmp, g_dual_f5, RPCG) freed BEFORE u_bg0 snapshot!
    {
        det3dvar::VarAux aux;
        det3dvar::build_var_aux(grid, ref, state, cfg, aux, &d_q2m_scale_pre);
        d_q2m_scale_pre = View2D<double>{};
        aux_meta.nz   = aux.nz;   aux_meta.nz_full = aux.nz_full;
        aux_meta.pass2_meso_mode = aux.pass2_meso_mode;
        aux_meta.ny_s = aux.ny_s; aux_meta.nx_s = aux.nx_s;
        aux_meta.dx   = aux.dx;   aux_meta.dy   = aux.dy;
        aux_meta.dx_s = aux.dx_s; aux_meta.dy_s = aux.dy_s;
        aux_meta.lm_syn = aux.lm_syn;

        // Compact passing ABI + GPSRO + MW_TB column Jacobians into unified aux.abi_j_* table
        if (n_coljac > 0) {
            aux.abi_j_pi = View2D<double>("var3d.coljpi", n_coljac, nz);
            aux.abi_j_th = View2D<double>("var3d.coljth", n_coljac, nz);
            aux.abi_j_qv = View2D<double>("var3d.coljqv", n_coljac, nz);
            auto h_jpi   = Kokkos::create_mirror_view(aux.abi_j_pi);
            auto h_jth   = Kokkos::create_mirror_view(aux.abi_j_th);
            auto h_jqv   = Kokkos::create_mirror_view(aux.abi_j_qv);
            HostView2D<double> h_ajpi, h_ajth, h_ajqv;
            HostView2D<double> h_rjpi, h_rjth, h_rjqv;
            HostView2D<double> h_mjpi, h_mjth, h_mjqv;
            if (n_abi > 0) {
                h_ajpi = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, abi_jpi_cand);
                h_ajth = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, abi_jth_cand);
                h_ajqv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, abi_jqv_cand);
            }
            if (n_gpsro > 0) {
                h_rjpi = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ro_jpi_cand);
                h_rjth = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ro_jth_cand);
                h_rjqv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ro_jqv_cand);
            }
            if (n_mw > 0) {
                h_mjpi = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mw_jpi_cand);
                h_mjth = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mw_jth_cand);
                h_mjqv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mw_jqv_cand);
            }
            for (int jidx = 0; jidx < n_coljac; ++jidx) {
                const int kind  = used_coljac_src[static_cast<size_t>(jidx)].first;
                const int src_a = used_coljac_src[static_cast<size_t>(jidx)].second;
                for (int k = 0; k < nz; ++k) {
                    if (kind == 0) {
                        h_jpi(jidx, k) = h_ajpi(src_a, k);
                        h_jth(jidx, k) = h_ajth(src_a, k);
                        h_jqv(jidx, k) = h_ajqv(src_a, k);
                    } else if (kind == 1) {
                        h_jpi(jidx, k) = h_rjpi(src_a, k);
                        h_jth(jidx, k) = h_rjth(src_a, k);
                        h_jqv(jidx, k) = h_rjqv(src_a, k);
                    } else {
                        h_jpi(jidx, k) = h_mjpi(src_a, k);
                        h_jth(jidx, k) = h_mjth(src_a, k);
                        h_jqv(jidx, k) = h_mjqv(src_a, k);
                    }
                }
            }
            Kokkos::deep_copy(aux.abi_j_pi, h_jpi);
            Kokkos::deep_copy(aux.abi_j_th, h_jth);
            Kokkos::deep_copy(aux.abi_j_qv, h_jqv);
        }
        // Release candidate Jacobian buffers immediately
        abi_jpi_cand = View2D<double>{}; abi_jth_cand = View2D<double>{}; abi_jqv_cand = View2D<double>{};
        ro_jpi_cand  = View2D<double>{}; ro_jth_cand  = View2D<double>{}; ro_jqv_cand  = View2D<double>{};
        mw_jpi_cand  = View2D<double>{}; mw_jth_cand  = View2D<double>{}; mw_jqv_cand  = View2D<double>{};

        // Build ensemble auxiliary covariance operator U_e when beta_ens_eff > 0 and ne_cov >= 2
        det3dvar::VarEnsAux eaux;
        std::unique_ptr<det3dvar::VarEnsCtrl> ve_tmp;
        if (beta_ens_eff > 1.0e-12 && ne_cov >= 2) {
            det3dvar::build_ens_aux(grid, ens_src, aux, cfg, eaux);
            ve_tmp = std::make_unique<det3dvar::VarEnsCtrl>("var3d.ve", ne_cov, nz, ny_s, nx_s, ny, nx);
            if (use_4d) {
                eaux.has_4d = true;
                eaux.yb_4d_pert = View2D<double>("var3d.yb4d", n_obs, ne_cov);
                eaux.col_loc_w  = View2D<double>("var3d.col_loc_w", n_obs, nz);
                auto h_yb_src = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, traj_4d->yb_vals);
                auto h_yb_dst = Kokkos::create_mirror_view(eaux.yb_4d_pert);
                auto h_clw    = Kokkos::create_mirror_view(eaux.col_loc_w);
                const double norm_p = std::max(0.1, cfg.ens_infl_factor) / std::sqrt(static_cast<double>(ne_cov - 1));

                // Precompute vertical-WF column localization weights w_col(m,k) / sqrt(w^T L_z w)
                // and populate yb_4d_pert for GPSRO & MW_TB directly from ensemble members.
                HostView2D<double> h_jpi_4d, h_jth_4d, h_jqv_4d;
                if (n_coljac > 0) {
                    h_jpi_4d = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, aux.abi_j_pi);
                    h_jth_4d = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, aux.abi_j_th);
                    h_jqv_4d = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, aux.abi_j_qv);
                }
                auto h_rdz_4d = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, aux.rho_dz);
                auto h_zs_4d  = grid.host_z_s();
                const int ng_4d = grid.cfg.ng;
                const int jc_4d = ng_4d + ny / 2, ic_4d = ng_4d + nx / 2;
                std::vector<double> wz_e(static_cast<size_t>(std::max(0, nz - 1)), 0.0);
                std::vector<double> cp_e(static_cast<size_t>(nz), 0.0), id_e(static_cast<size_t>(nz), 1.0);
                if (nz > 1 && eaux.lz2_ens > 0.0) {
                    for (int k = 0; k < nz - 1; ++k) {
                        const double dz_k = std::max(10.0, std::abs(static_cast<double>(h_zs_4d(k + 1, jc_4d, ic_4d) - h_zs_4d(k, jc_4d, ic_4d))));
                        wz_e[static_cast<size_t>(k)] = eaux.lz2_ens / (dz_k * dz_k);
                    }
                    id_e[0] = 1.0 / (1.0 + wz_e[0]);
                    cp_e[0] = -wz_e[0] * id_e[0];
                    for (int k = 1; k < nz; ++k) {
                        const double wl = wz_e[static_cast<size_t>(k - 1)];
                        const double wr = (k < nz - 1) ? wz_e[static_cast<size_t>(k)] : 0.0;
                        id_e[static_cast<size_t>(k)] = 1.0 / (1.0 + wl + wr + wl * cp_e[static_cast<size_t>(k - 1)]);
                        cp_e[static_cast<size_t>(k)] = -wr * id_e[static_cast<size_t>(k)];
                    }
                }
                auto apply_Lz_half = [&](std::vector<double>& v) {
                    if (nz <= 1 || eaux.lz2_ens <= 0.0) return;
                    for (int p = 0; p < eaux.n_passes; ++p) {
                        v[0] *= id_e[0];
                        for (int k = 1; k < nz; ++k) {
                            v[static_cast<size_t>(k)] = (v[static_cast<size_t>(k)] + wz_e[static_cast<size_t>(k - 1)] * v[static_cast<size_t>(k - 1)]) * id_e[static_cast<size_t>(k)];
                        }
                        for (int k = nz - 2; k >= 0; --k) {
                            v[static_cast<size_t>(k)] -= cp_e[static_cast<size_t>(k)] * v[static_cast<size_t>(k + 1)];
                        }
                    }
                };
                const double gz_e_scalar = (nz > 1 && eaux.lz2_ens > 0.0) ? det3dvar::compute_1d_norm_weights(wz_e, eaux.n_passes) : 1.0;

                // Optional host copies for GPSRO/MW_TB 4D ensemble perturbation evaluation
                bool need_ens_sat = (n_gpsro > 0 || n_mw > 0);
                HostView4D<Real> h_thp_e, h_pip_e, h_qv_e;
                HostView4D<StorageReal> h_qc_e, h_qi_e, h_qi2_e, h_qr_e;
                HostView3D<Real> h_ts_e, h_u10_e, h_v10_e;
                HostView2D<Real> h_lm_e;
                if (need_ens_sat) {
                    h_thp_e = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.theta_p);
                    h_pip_e = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.pi_p);
                    h_qv_e  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.qv);
                    h_qc_e  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.qc);
                    h_qi_e  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.qi);
                    if (ens_src.has_p3_2cat()) h_qi2_e = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.qi2);
                    h_qr_e  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.qr);
                    h_ts_e  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.sfc.t_skin);
                    h_u10_e = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.sfc.u10m);
                    h_v10_e = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.sfc.v10m);
                    h_lm_e  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.sfc.land_mask);
                }
                auto h_thb_e = ref.host_theta_bar();
                auto h_pib_e = ref.host_pi_bar();
                auto h_rb_e  = ref.host_rho_bar();
                auto h_dz_e  = grid.host_dz_s();
                const double cp_rd_e = double(phys::cp) / double(phys::Rd);

                std::vector<double> w_col(static_cast<size_t>(nz), 0.0);
                std::vector<double> w_tmp_z(static_cast<size_t>(nz), 0.0);
                for (int m = 0; m < n_obs; ++m) {
                    const int orig_m = used_orig_idx[static_cast<size_t>(m)];
                    const auto& ob_it = obs_used[static_cast<size_t>(m)];
                    const auto tp_m = static_cast<da::ObsType>(ob_it.type);

                    // 1. Vertical WF localization weight vector for column/radiance obs
                    if (tp_m == da::ObsType::IPW || da::is_col_jac_obs(tp_m)) {
                        double wsum = 0.0;
                        if (da::is_col_jac_obs(tp_m) && ob_it.abi_idx >= 0 && ob_it.abi_idx < n_coljac) {
                            const int a = ob_it.abi_idx;
                            for (int k = 0; k < nz; ++k) {
                                const double wk = std::abs(h_jpi_4d(a, k)) * cfg.bg_sigma_ps_pi +
                                                  std::abs(h_jth_4d(a, k)) * cfg.bg_sigma_theta_k +
                                                  std::abs(h_jqv_4d(a, k)) * cfg.bg_sigma_qv;
                                w_col[static_cast<size_t>(k)] = wk;
                                wsum += wk;
                            }
                        } else {
                            for (int k = 0; k < nz; ++k) {
                                const double wk = std::max(0.0, h_rdz_4d(k, ob_it.j0, ob_it.i0));
                                w_col[static_cast<size_t>(k)] = wk;
                                wsum += wk;
                            }
                        }
                        if (wsum <= 1.0e-30) {
                            for (int k = 0; k < nz; ++k) w_col[static_cast<size_t>(k)] = 1.0 / static_cast<double>(std::max(1, nz));
                        } else {
                            for (int k = 0; k < nz; ++k) w_col[static_cast<size_t>(k)] /= wsum;
                        }
                        w_tmp_z = w_col;
                        apply_Lz_half(w_tmp_z);
                        double w_lz_w = 0.0;
                        for (int k = 0; k < nz; ++k) {
                            const double v = w_tmp_z[static_cast<size_t>(k)] * gz_e_scalar;
                            w_lz_w += v * v;
                        }
                        const double inv_nrm = (w_lz_w > 1.0e-30) ? (1.0 / std::sqrt(w_lz_w)) : 1.0;
                        for (int k = 0; k < nz; ++k) h_clw(m, k) = w_col[static_cast<size_t>(k)] * inv_nrm;
                    } else {
                        for (int k = 0; k < nz; ++k) h_clw(m, k) = 0.0;
                    }

                    // 2. Populate yb_4d_pert(m, e) — evaluate GPSRO/MW_TB directly across ensemble members
                    if (da::is_gpsro_obs(tp_m) || da::is_mw_obs(tp_m)) {
                        const int gj_s = ng_4d + ob_it.j_sfc, gi_s = ng_4d + ob_it.i_sfc;
                        std::vector<double> ym_vals(static_cast<size_t>(ne_cov), 0.0);
                        std::vector<double> T_c(static_cast<size_t>(nz)), qv_c(static_cast<size_t>(nz));
                        std::vector<double> P_c(static_cast<size_t>(nz)), z_c(static_cast<size_t>(nz));
                        std::vector<double> qc_c(static_cast<size_t>(nz)), qi_c(static_cast<size_t>(nz));
                        std::vector<double> qr_c(static_cast<size_t>(nz));
                        std::vector<double> pf_c(static_cast<size_t>(nz)), am_c(static_cast<size_t>(nz));
                        double mu_sat = 0.0;
                        for (int e = 0; e < ne_cov; ++e) {
                            for (int k = 0; k < nz; ++k) {
                                const double pi_k = std::max(0.05, static_cast<double>(h_pib_e(k, gj_s, gi_s) + h_pip_e(e, k, gj_s, gi_s)));
                                T_c[static_cast<size_t>(k)]  = static_cast<double>(h_thb_e(k, gj_s, gi_s) + h_thp_e(e, k, gj_s, gi_s)) * pi_k;
                                qv_c[static_cast<size_t>(k)] = std::max(0.0, static_cast<double>(h_qv_e(e, k, gj_s, gi_s)));
                                pf_c[static_cast<size_t>(k)] = std::pow(pi_k, cp_rd_e);
                                P_c[static_cast<size_t>(k)]  = phys::p0 * pf_c[static_cast<size_t>(k)];
                                z_c[static_cast<size_t>(k)]  = static_cast<double>(h_zs_4d(k, gj_s, gi_s));
                                qc_c[static_cast<size_t>(k)] = std::max(0.0, static_cast<double>(static_cast<float>(h_qc_e(e, k, gj_s, gi_s))));
                                double qik = std::max(0.0, static_cast<double>(static_cast<float>(h_qi_e(e, k, gj_s, gi_s))));
                                if (ens_src.has_p3_2cat()) qik += std::max(0.0, static_cast<double>(static_cast<float>(h_qi2_e(e, k, gj_s, gi_s))));
                                qi_c[static_cast<size_t>(k)] = qik;
                                qr_c[static_cast<size_t>(k)] = std::max(0.0, static_cast<double>(static_cast<float>(h_qr_e(e, k, gj_s, gi_s))));
                                am_c[static_cast<size_t>(k)] = static_cast<double>(h_rb_e(k, gj_s, gi_s)) * static_cast<double>(h_dz_e(k, gj_s, gi_s));
                            }
                            if (da::is_gpsro_obs(tp_m)) {
                                const double a_tgt = phys::R_earth + static_cast<double>(obs_raw_used[static_cast<size_t>(m)].z_m);
                                ym_vals[static_cast<size_t>(e)] = sat::GPSROOperator::eval_bending_angle(
                                    nz, T_c.data(), qv_c.data(), P_c.data(), z_c.data(), a_tgt);
                            } else {
                                const double fl = std::max(0.0, std::min(1.0, static_cast<double>(h_lm_e(gj_s, gi_s))));
                                const double wspd = std::hypot(static_cast<double>(h_u10_e(e, gj_s, gi_s)),
                                                               static_cast<double>(h_v10_e(e, gj_s, gi_s)));
                                const bool is_conical = (obs_raw_used[static_cast<size_t>(m)].source_class ==
                                                         static_cast<int>(da::ObsSourceClass::MwConical));
                                ym_vals[static_cast<size_t>(e)] = sat::MicrowaveSounderOp::eval_column_tb_allsky(
                                    ob_it.mw_ch, nz, T_c.data(), qv_c.data(), qc_c.data(), qi_c.data(), qr_c.data(),
                                    pf_c.data(), am_c.data(), static_cast<double>(h_ts_e(e, gj_s, gi_s)),
                                    static_cast<double>(obs_raw_used[static_cast<size_t>(m)].aux_param), wspd, fl, -1.0, is_conical);
                            }
                            mu_sat += ym_vals[static_cast<size_t>(e)];
                        }
                        mu_sat /= static_cast<double>(ne_cov);
                        for (int e = 0; e < ne_cov; ++e) {
                            h_yb_dst(m, e) = (ym_vals[static_cast<size_t>(e)] - mu_sat) * norm_p;
                        }
                    } else {
                        const double mu = h_yb_mean_4d[static_cast<size_t>(orig_m)];
                        for (int e = 0; e < ne_cov; ++e) {
                            h_yb_dst(m, e) = (static_cast<double>(h_yb_src(orig_m, e)) - mu) * norm_p;
                        }
                    }
                }
                Kokkos::deep_copy(eaux.yb_4d_pert, h_yb_dst);
                Kokkos::deep_copy(eaux.col_loc_w, h_clw);
            }
        }

        // Optional Dual-Res gradient staging buffer (strictly 0 B VRAM when do_dual_res == false!)
        View4D<double> g_dual_f5;
        if (do_dual_res) {
            g_dual_f5 = View4D<double>("var3d.g_dual_f5", 5, nz, ny_s, nx_s);
        }

        const VarBCState vbc_bg = vbc_ref;
        VarBCState vbc_cur = vbc_bg;
        det3dvar::VarBCOp vbc_op{};
        View1D<double> d_vbc_bg, d_vbc_cur;
        if (do_varbc && (n_abi > 0 || n_mw > 0)) {
            vbc_op.active = true;
            vbc_op.d_pt_y = View1D<double>("var3d.vbc_pty", det3dvar::VarBCOp::kSize);
            vbc_op.d_db   = View1D<double>("var3d.vbc_db", det3dvar::VarBCOp::kSize);
            d_vbc_bg      = View1D<double>("var3d.vbc_bg", det3dvar::VarBCOp::kSize);
            d_vbc_cur     = View1D<double>("var3d.vbc_cur", det3dvar::VarBCOp::kSize);
            auto h_vb = Kokkos::create_mirror_view(d_vbc_bg);
            const double cyc_vbc_scale = (has_fgat_traj && cfg.varbc_cycle_std_scale > 0.0)
                                             ? cfg.varbc_cycle_std_scale
                                             : 1.0;
            for (int c = 0; c < VarBCState::kNumChannels; ++c) {
                for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
                    vbc_op.bg_std[c * 4 + p] = std::max(0.0, vbc_bg.bg_std[c][p]) * cyc_vbc_scale;
                    h_vb(c * 4 + p) = vbc_bg.beta[c][p];
                }
            }
            for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
                for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
                    vbc_op.bg_std[16 + c * 4 + p] = std::max(0.0, vbc_bg.mw_bg_std[c][p]) * cyc_vbc_scale;
                    h_vb(16 + c * 4 + p) = vbc_bg.mw_beta[c][p];
                }
            }
            Kokkos::deep_copy(d_vbc_bg, h_vb);
            Kokkos::deep_copy(d_vbc_cur, h_vb);
        }

        View1D<det3dvar::VarObsItem> d_obs("var3d.obs", n_obs);
        View1D<da::Observation> d_obs_raw("var3d.obs_raw", n_obs);
        View1D<double> d_inv_sig_base("var3d.isig_base", n_obs);
        View1D<double> d_orig_fgat("var3d.orig_fgat", has_fgat_traj ? n_obs : 1);
        View1D<double> d_orig_end_innov("var3d.orig_end_innov", has_fgat_traj ? n_obs : 1);
        View1D<int> d_abi_acc_idx("var3d.abi_acc", std::max(1, n_abi));
        View1D<int> d_ro_acc_idx("var3d.ro_acc", std::max(1, n_gpsro));
        View1D<int> d_mw_acc_idx("var3d.mw_acc", std::max(1, n_mw));
        {
            auto h_obs = Kokkos::create_mirror_view(d_obs);
            auto h_raw = Kokkos::create_mirror_view(d_obs_raw);
            auto h_isb = Kokkos::create_mirror_view(d_inv_sig_base);
            auto h_fg  = Kokkos::create_mirror_view(d_orig_fgat);
            auto h_ei  = Kokkos::create_mirror_view(d_orig_end_innov);
            for (int m = 0; m < n_obs; ++m) {
                h_obs(m) = obs_used[static_cast<size_t>(m)];
                h_raw(m) = obs_raw_used[static_cast<size_t>(m)];
                h_isb(m) = inv_sig_base_used[static_cast<size_t>(m)];
                if (has_fgat_traj) {
                    h_fg(m) = obs_used[static_cast<size_t>(m)].innov;
                    h_ei(m) = orig_end_innov[static_cast<size_t>(used_orig_idx[static_cast<size_t>(m)])];
                }
            }
            Kokkos::deep_copy(d_obs, h_obs);
            Kokkos::deep_copy(d_obs_raw, h_raw);
            Kokkos::deep_copy(d_inv_sig_base, h_isb);
            if (has_fgat_traj) {
                Kokkos::deep_copy(d_orig_fgat, h_fg);
                Kokkos::deep_copy(d_orig_end_innov, h_ei);
            }
            if (n_abi > 0) {
                auto h_ai = Kokkos::create_mirror_view(d_abi_acc_idx);
                for (int a = 0; a < n_abi; ++a) h_ai(a) = used_abi_acc_idx[static_cast<size_t>(a)];
                Kokkos::deep_copy(d_abi_acc_idx, h_ai);
            }
            if (n_gpsro > 0) {
                auto h_ri = Kokkos::create_mirror_view(d_ro_acc_idx);
                for (int a = 0; a < n_gpsro; ++a) h_ri(a) = used_ro_acc_idx[static_cast<size_t>(a)];
                Kokkos::deep_copy(d_ro_acc_idx, h_ri);
            }
            if (n_mw > 0) {
                auto h_mi = Kokkos::create_mirror_view(d_mw_acc_idx);
                for (int a = 0; a < n_mw; ++a) h_mi(a) = used_mw_acc_idx[static_cast<size_t>(a)];
                Kokkos::deep_copy(d_mw_acc_idx, h_mi);
            }
        }

        // Gratton & Tshimanga (2009) RPCG in 1D obs space wrapped in incremental outer loops:
        //   J(v) = 0.5 * ||v||^2 + sum_i rho_c((H(x_b + U v) - y_i) / sigma_{o,i})
        //   Anchored strictly to x_b via shifted RHS d_hat^(k) = d^(k) + H_k dx^(k) + P_k (beta^(k) - beta_b)!
        View1D<double> lam("var3d.lam", n_obs), b_vec("var3d.b", n_obs);
        View1D<double> r("var3d.r", n_obs), rh("var3d.rh", n_obs);
        View1D<double> p("var3d.p", n_obs), ph("var3d.ph", n_obs), z_vec("var3d.z", n_obs);
        View1D<double> y_r("var3d.yr", n_obs), y_acc("var3d.yacc", n_obs), y_part("var3d.ypart", n_obs);
        View1D<double> d_cur("var3d.dcur", n_obs), d_hat("var3d.dhat", n_obs);
        View1D<double> w_cur("var3d.wcur", n_obs), w_prev("var3d.wprev", n_obs);
        Kokkos::deep_copy(lam, 0.0);
        Kokkos::deep_copy(w_prev, 1.0);

        const double fgat_b3d_scale = (has_fgat_traj && cfg.fgat_syn_b_scale > 0.0)
                                          ? cfg.fgat_syn_b_scale
                                          : 1.0;
        const double w_stat         = w_stat_eff * fgat_b3d_scale;
        const double beta_ens_rpcg  = beta_ens_eff * fgat_b3d_scale;
        const double beta_dual_rpcg = beta_dual_eff * fgat_b3d_scale;
        const bool do_stat          = (w_stat > 1.0e-12);
        const det3dvar::VarEnsAux* eaux_ptr = (beta_ens_rpcg > 1.0e-12 && ne_cov >= 2) ? &eaux : nullptr;
        const bool do_ens           = (beta_ens_rpcg > 1.0e-12 && eaux_ptr != nullptr && ve_tmp != nullptr);
        const bool do_ens3d         = (do_ens && !eaux.has_4d);
        const bool do_ens4d         = (do_ens && eaux.has_4d);
        const double fgat_bsfc_scale = (has_fgat_traj && cfg.fgat_sfc_b_scale > 0.0)
                                           ? cfg.fgat_sfc_b_scale
                                           : 1.0;
        const double w_sfc_stat     = do_ens ? w_stat : fgat_bsfc_scale;
        const bool do_sfc_stat      = (w_sfc_stat > 1.0e-12);
        const da::DualResEnVarOp* dual_ptr = (do_dual_res && beta_dual_rpcg > 1.0e-12) ? cfg.dual_res_op : nullptr;
        const double eff_cg_tol     = (has_fgat_traj && cfg.fgat_cg_rel_tol > cfg.cg_rel_tol)
                                          ? cfg.fgat_cg_rel_tol
                                          : cfg.cg_rel_tol;

        det3dvar::VarCtrl w_tmp("var3d.w", nz, ny_s, nx_s, ny, nx);
        det3dvar::VarPhys dx_tmp("var3d.dx", nz, ny_s, nx_s, ny, nx);
        Kokkos::deep_copy(dx_tmp.f3, 0.0);
        Kokkos::deep_copy(dx_tmp.sfc, 0.0);

        // True 4D-DualRes-EnVar coarse obs-space context (0 B VRAM when inactive!)
        det3dvar::DualRes4DRpcgCtx dual4d_ctx{};
        View1D<double> d_dual4d_tau;
        auto populate_dual4d_yb = [&]() {
            if (!dual4d_ctx.active || dual_ptr == nullptr) return;
            const int n_ens_d = dual_ptr->n_ens();
            Kokkos::deep_copy(dx_tmp.sfc, 0.0);
            auto yb4 = dual4d_ctx.yb_4d;
            auto dtau = d_dual4d_tau;
            for (int dm = 0; dm < n_ens_d; ++dm) {
                dual_ptr->prolongate_member_endpoint(dm, /*end_slot=*/false, dx_tmp.f3);
                det3dvar::apply_K_hyd_f5_inplace(aux, dx_tmp.f3);
                det3dvar::apply_H(n_obs, d_obs, aux, dx_tmp, y_part);
                dual_ptr->prolongate_member_endpoint(dm, /*end_slot=*/true, dx_tmp.f3);
                det3dvar::apply_K_hyd_f5_inplace(aux, dx_tmp.f3);
                det3dvar::apply_H(n_obs, d_obs, aux, dx_tmp, y_acc);
                Kokkos::parallel_for("var3d.fill_yb_dual4d", n_obs, KOKKOS_LAMBDA(int i) {
                    if (d_obs(i).type <= 3) {
                        yb4(i, dm) = 0.0;
                    } else {
                        const double tau = dtau(i);
                        yb4(i, dm) = (1.0 - tau) * y_part(i) + tau * y_acc(i);
                    }
                });
            }
            Kokkos::deep_copy(dx_tmp.f3, 0.0);
            Kokkos::deep_copy(dx_tmp.sfc, 0.0);
        };
        if (do_dual_res_4d && dual_ptr != nullptr) {
            const int n_ens_d = dual_ptr->n_ens();
            const int ny_c = dual_ptr->ny_c();
            const int nx_c = dual_ptr->nx_c();
            const double dx_c = (nx * grid.cfg.dx) / static_cast<double>(std::max(1, nx_c));
            const double dy_c = (ny * grid.cfg.dy) / static_cast<double>(std::max(1, ny_c));

            dual4d_ctx.d_meta = View1D<da::DualRes4DObsMeta>("var3d.d4d_meta", n_obs);
            dual4d_ctx.yb_4d  = View2D<double>("var3d.d4d_yb", n_obs, n_ens_d);
            d_dual4d_tau      = View1D<double>("var3d.d4d_tau", n_obs);

            double min_ot = 1.0e30, max_ot = -1.0e30;
            bool any_neg_ot = false;
            for (int m = 0; m < n_obs; ++m) {
                const double ot = static_cast<double>(obs_raw_used[static_cast<size_t>(m)].time_s);
                if (std::isfinite(ot)) {
                    min_ot = std::min(min_ot, ot);
                    max_ot = std::max(max_ot, ot);
                    if (ot < -1.0e-3) any_neg_ot = true;
                }
            }
            const double leg_dur = (cfg.leg_duration_s > 1.0e-6)
                                       ? cfg.leg_duration_s
                                       : ((max_ot > min_ot + 1.0e-6) ? (max_ot - min_ot) : 0.0);

            auto h_meta = Kokkos::create_mirror_view(dual4d_ctx.d_meta);
            auto h_tau  = Kokkos::create_mirror_view(d_dual4d_tau);
            for (int m = 0; m < n_obs; ++m) {
                const auto& ob_it = obs_used[static_cast<size_t>(m)];
                const auto& ob_rw = obs_raw_used[static_cast<size_t>(m)];
                const double ox = static_cast<double>(ob_rw.x_m);
                const double oy = static_cast<double>(ob_rw.y_m);
                const double fic = ox / dx_c - 0.5;
                const double fjc = (ny_c > 1) ? (oy / dy_c - 0.5) : 0.0;
                const int ic0 = std::max(0, std::min(nx_c - 1, static_cast<int>(std::floor(fic))));
                const int ic1 = std::min(nx_c - 1, ic0 + 1);
                const double wxc = std::max(0.0, std::min(1.0, fic - static_cast<double>(ic0)));
                const int jc0 = std::max(0, std::min(ny_c - 1, static_cast<int>(std::floor(fjc))));
                const int jc1 = std::min(ny_c - 1, jc0 + 1);
                const double wyc = (ny_c > 1) ? std::max(0.0, std::min(1.0, fjc - static_cast<double>(jc0))) : 0.0;

                da::DualRes4DObsMeta dm{};
                dm.type = ob_it.type;
                dm.jc0 = jc0; dm.jc1 = jc1; dm.ic0 = ic0; dm.ic1 = ic1;
                dm.k0 = ob_it.k0; dm.k1 = ob_it.k1;
                dm.wxc = wxc; dm.wyc = wyc; dm.wz = ob_it.wz;
                h_meta(m) = dm;

                double tau = 1.0;
                const double ot = static_cast<double>(ob_rw.time_s);
                if (leg_dur > 1.0e-6 && std::isfinite(ot)) {
                    const double t_rel = any_neg_ot ? (ot + leg_dur) : ot;
                    tau = std::max(0.0, std::min(1.0, t_rel / leg_dur));
                }
                h_tau(m) = tau;
            }
            Kokkos::deep_copy(dual4d_ctx.d_meta, h_meta);
            Kokkos::deep_copy(d_dual4d_tau, h_tau);

            if (n_ipw > 0 || n_coljac > 0) {
                View2D<double> w_raw("var3d.d4d_wraw", n_obs, nz);
                Kokkos::deep_copy(w_raw, 0.0);
                auto jpi = aux.abi_j_pi; auto jth = aux.abi_j_th; auto jqv = aux.abi_j_qv;
                auto rdz = aux.rho_dz;
                const bool has_cj = (n_coljac > 0 && jth.extent_int(0) >= n_coljac);
                const bool has_rdz = (rdz.size() > 0);
                const double s_ps = cfg.bg_sigma_ps_pi;
                const double s_th = cfg.bg_sigma_theta_k;
                const double s_qv = cfg.bg_sigma_qv;
                Kokkos::parallel_for("var3d.d4d_wraw_fill", n_obs, KOKKOS_LAMBDA(int m) {
                    const det3dvar::VarObsItem ob = d_obs(m);
                    const auto tp = static_cast<da::ObsType>(ob.type);
                    if (da::is_col_jac_obs(tp) && has_cj && ob.abi_idx >= 0) {
                        const int a = ob.abi_idx;
                        for (int k = 0; k < nz; ++k) {
                            w_raw(m, k) = Kokkos::abs(jpi(a, k)) * s_ps +
                                          Kokkos::abs(jth(a, k)) * s_th +
                                          Kokkos::abs(jqv(a, k)) * s_qv;
                        }
                    } else if (tp == da::ObsType::IPW && has_rdz) {
                        for (int k = 0; k < nz; ++k) {
                            w_raw(m, k) = Kokkos::max(0.0, rdz(k, ob.j0, ob.i0));
                        }
                    }
                });
                dual_ptr->compute_col_loc_weights(w_raw, dual4d_ctx.col_loc_w);
            }
            dual4d_ctx.active = true;
            populate_dual4d_yb();
        }
        const det3dvar::DualRes4DRpcgCtx* dual4d_ptr = dual4d_ctx.active ? &dual4d_ctx : nullptr;

        // Initial prior cost J(0) (exact Huber norm when varqc_huber=true, quadratic when false)
        Kokkos::parallel_reduce("var3d.init_cost", n_obs, KOKKOS_LAMBDA(int m, double& lc) {
            const double dm = d_obs(m).innov;
            d_cur(m) = dm;
            d_hat(m) = dm;
            const double rm = Kokkos::abs(dm * d_inv_sig_base(m));
            if (do_huber) {
                lc += (rm <= c_huber) ? (0.5 * rm * rm) : (c_huber * rm - 0.5 * c_huber * c_huber);
            } else {
                lc += 0.5 * rm * rm;
            }
        }, cost_init);
        cost_after_outer1 = cost_init;
        cost_final = cost_init;

        double v_norm2 = 0.0;
        double g0_norm_ref = 0.0;
        double prev_outer_cost = cost_init;
        const bool vbc_active = vbc_op.active;

        // Exact M(I+M)-reorthogonalized / Spectral Limited-Memory Preconditioned (LMP) RPCG basis:
        //   Maintains orthonormal basis V_bas, Vh_bas = M V_bas, Z_bas = M Vh_bas satisfying
        //   V_bas^T M (I + M) V_bas = I_L, preventing Krylov orthogonality loss / ghost eigenvalues
        //   and enabling 0-MatVec spectral subspace deflation across unchanged-M outer loops while
        //   preserving strict SPD primal cost monotonicity Q(lam_{k+1}) <= Q(lam_k).
        const int max_it_cfg = std::max(1, cfg.max_cg_iters);
        const bool use_lmp   = cfg.enable_rpcg_precond && (n_obs >= 2);
        const int lmp_cap    = use_lmp ? std::min(max_it_cfg, 128) : 0;
        View2D<double> v_bas, vh_bas, z_bas;
        View1D<double> lmp_coeff;
        if (use_lmp) {
            v_bas     = View2D<double>("var3d.lmp_v", lmp_cap, n_obs);
            vh_bas    = View2D<double>("var3d.lmp_vh", lmp_cap, n_obs);
            if (n_outer > 1) {
                z_bas = View2D<double>("var3d.lmp_z", lmp_cap, n_obs);
            }
            lmp_coeff = View1D<double>("var3d.lmp_c", lmp_cap);
        }
        int n_bas = 0;

        using LmpTeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using LmpTeamMember = LmpTeamPolicy::member_type;

        auto lmp_orth_p_ph = [&](int cur_bas) {
            if (!use_lmp || cur_bas <= 0) return;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
            LmpTeamPolicy dot_pol(cur_bas, 256);
#else
            LmpTeamPolicy dot_pol(cur_bas, Kokkos::AUTO);
#endif
            // Two-pass Classical Gram-Schmidt (CGS2) in exact M(I+M)-inner product:
            //   gamma_j = ph^T (v_j + vh_j), p -= sum_j gamma_j v_j, ph -= sum_j gamma_j vh_j
            for (int cgs_pass = 0; cgs_pass < 2; ++cgs_pass) {
                Kokkos::parallel_for(
                    "var3d.lmp_dots", dot_pol,
                    KOKKOS_LAMBDA(const LmpTeamMember& team) {
                        const int j = team.league_rank();
                        const int tsz = team.team_size();
                        double s = 0.0;
                        for (int m = team.team_rank(); m < n_obs; m += tsz) {
                            s += ph(m) * (v_bas(j, m) + vh_bas(j, m));
                        }
                        team.team_reduce(Kokkos::Sum<double>(s));
                        if (team.team_rank() == 0) lmp_coeff(j) = s;
                    });
                Kokkos::parallel_for(
                    "var3d.lmp_axpy", n_obs,
                    KOKKOS_LAMBDA(int m) {
                        double dp = 0.0, dph = 0.0;
                        for (int j = 0; j < cur_bas; ++j) {
                            const double gj = lmp_coeff(j);
                            dp  += gj * v_bas(j, m);
                            dph += gj * vh_bas(j, m);
                        }
                        p(m)  -= dp;
                        ph(m) -= dph;
                    });
            }
        };

        for (int outer = 0; outer < n_outer; ++outer) {
            if (outer > 0) {
                if (!has_fgat_traj) {
                    det3dvar::re_eval_accepted_obs_gpu(grid, ref, state, aux, dx_tmp, d_obs_raw, d_obs, n_obs);
                }
                // Re-linearize non-FGAT obs (GPSRO/MW) directly and refresh FGAT ABI Jacobians/incremental diff
                if (n_abi > 0) {
                    det3dvar::re_eval_accepted_abi_gpu(grid, ref, state, dx_tmp, d_obs_raw, d_abi_acc_idx, n_abi,
                                                       d_obs, aux.abi_j_pi, aux.abi_j_th, aux.abi_j_qv);
                }
                if (n_gpsro > 0) {
                    det3dvar::re_eval_accepted_gpsro_gpu(grid, ref, state, dx_tmp, d_obs_raw, d_ro_acc_idx, n_gpsro,
                                                         d_obs, aux.abi_j_pi, aux.abi_j_th, aux.abi_j_qv);
                }
                if (n_mw > 0) {
                    det3dvar::re_eval_accepted_mw_gpu(grid, ref, state, dx_tmp, d_obs_raw, d_mw_acc_idx, n_mw,
                                                      d_obs, aux.abi_j_pi, aux.abi_j_th, aux.abi_j_qv);
                }
                if (dual4d_ctx.active && (n_abi > 0 || n_gpsro > 0 || n_mw > 0)) {
                    populate_dual4d_yb();
                }
                if (vbc_active) {
                    auto h_vc = Kokkos::create_mirror_view(d_vbc_cur);
                    for (int c = 0; c < VarBCState::kNumChannels; ++c)
                        for (int q = 0; q < VarBCState::kNumPredictors; ++q)
                            h_vc(c * 4 + q) = vbc_cur.beta[c][q];
                    for (int c = 0; c < VarBCState::kNumMwChannels; ++c)
                        for (int q = 0; q < VarBCState::kNumPredictors; ++q)
                            h_vc(16 + c * 4 + q) = vbc_cur.mw_beta[c][q];
                    Kokkos::deep_copy(d_vbc_cur, h_vc);
                }

                // Compute H_k(dx_tot) on GPU BEFORE RPCG reuses dx_tmp as scratch (0 B extra VarPhys!).
                if (!has_fgat_traj || n_abi > 0 || n_gpsro > 0 || n_mw > 0) {
                    if (do_stat || do_sfc_stat || do_ens3d || do_dual_res) {
                        det3dvar::apply_H(n_obs, d_obs, aux, dx_tmp, y_part);
                    } else {
                        Kokkos::deep_copy(y_part, 0.0);
                    }
                }

                // Exact shifted incremental innovation d_hat^(k) = d^(k) + H_k dx^(k) + P_k (beta^(k) - beta_b)
                double obs_loss_cur = 0.0;
                Kokkos::parallel_reduce("var3d.shift_rhs", n_obs, KOKKOS_LAMBDA(int m, double& lc) {
                    const det3dvar::VarObsItem ob = d_obs(m);
                    const auto tp_m = static_cast<da::ObsType>(ob.type);
                    double b_cur = 0.0, b_bg = 0.0;
                    if (vbc_active) {
                        int base = -1;
                        if (ob.abi_ch >= 0 && ob.abi_ch < 4) {
                            base = ob.abi_ch * 4;
                        } else if (ob.mw_ch >= 0 && ob.mw_ch < 6) {
                            base = 16 + ob.mw_ch * 4;
                        }
                        if (base >= 0) {
                            double db_raw = 0.0;
                            for (int q = 0; q < 4; ++q) {
                                const double bg_q = d_vbc_bg(base + q);
                                b_bg   += bg_q * ob.abi_pred[q];
                                db_raw += (d_vbc_cur(base + q) - bg_q) * ob.abi_pred[q];
                            }
                            b_cur = b_bg + db_raw;
                        }
                    }
                    double dc = 0.0, dh = 0.0;
                    if (has_fgat_traj) {
                        if (da::is_gpsro_obs(tp_m)) {
                            // Non-FGAT GPS-RO: direct nonlinear re-linearization at x_end + dx
                            dc = ob.innov;
                            dh = dc + y_part(m);
                        } else if (da::is_mw_obs(tp_m)) {
                            // Non-FGAT MW_TB: direct nonlinear re-linearization + MW VarBC
                            dc = ob.innov - b_cur;
                            dh = dc + y_part(m) + (b_cur - b_bg);
                        } else if (da::is_abi_obs(tp_m)) {
                            // FGAT ABI: preserve FGAT time-anchor d_orig_fgat via exact incremental difference
                            const double dH_abi_nl = d_orig_end_innov(m) - ob.innov;
                            dc = d_orig_fgat(m) - dH_abi_nl - (b_cur - b_bg);
                            dh = dc + y_part(m) + (b_cur - b_bg);
                        } else {
                            dc = d_orig_fgat(m) - y_acc(m);
                            dh = d_orig_fgat(m);
                        }
                    } else {
                        dc = ob.innov - b_cur;
                        dh = dc + y_part(m) + (b_cur - b_bg);
                    }
                    d_cur(m) = dc;
                    d_hat(m) = dh;
                    const double rm = Kokkos::abs(dc * d_inv_sig_base(m));
                    if (do_huber) {
                        lc += (rm <= c_huber) ? (0.5 * rm * rm) : (c_huber * rm - 0.5 * c_huber * c_huber);
                    } else {
                        lc += 0.5 * rm * rm;
                    }
                }, obs_loss_cur);
                const double nl_cost_prev = 0.5 * v_norm2 + obs_loss_cur;
                if (outer == 1) cost_after_outer1 = nl_cost_prev;
                if (nl_cost_prev > prev_outer_cost + 1.0e-7 * std::max(1.0, prev_outer_cost)) {
                    monotone = false;
                }
                prev_outer_cost = nl_cost_prev;
            }

            // Compute ECMWF-style smooth Huber IRLS weights w_i = min(1.0, c / max(|d_i / sigma_i|, 1e-12))
            // directly from original unweighted d_inv_sig_base (never compounded across outer loops!).
            n_huber_dw = 0;
            double max_w_diff = 0.0;
            Kokkos::parallel_reduce("var3d.huber_irls", n_obs, KOKKOS_LAMBDA(int m, int& ldw, double& lmaxd) {
                const double isb = d_inv_sig_base(m);
                const double rm  = Kokkos::abs(d_cur(m) * isb);
                const double wm  = do_huber ? Kokkos::min(1.0, c_huber / Kokkos::max(rm, 1.0e-12)) : 1.0;
                w_cur(m) = wm;
                if (wm < 1.0 - 1.0e-12) ldw += 1;
                const double wd = Kokkos::abs(wm - w_prev(m));
                if (wd > lmaxd) lmaxd = wd;
                det3dvar::VarObsItem ob = d_obs(m);
                ob.inv_sig = isb * Kokkos::sqrt(wm);
                ob.inv_r   = isb * isb * wm;
                ob.innov   = d_hat(m);
                d_obs(m)   = ob;
            }, Kokkos::Sum<int>(n_huber_dw), Kokkos::Max<double>(max_w_diff));

            // Keep previous outer loop's exact M(I+M)-orthonormal spectral basis ONLY if M is unchanged
            const bool m_unchanged = (outer >= 1 && use_lmp && n_bas > 0 &&
                                      z_bas.size() > 0 &&
                                      max_w_diff <= 1.0e-14 &&
                                      n_abi == 0 && n_gpsro == 0 && n_mw == 0);
            if (!m_unchanged) {
                n_bas = 0;
            }

            double bb = 0.0;
            Kokkos::parallel_reduce("var3d.rpcg_rhs", n_obs, KOKKOS_LAMBDA(int m, double& lbb) {
                const det3dvar::VarObsItem ob = d_obs(m);
                const double b_m = ob.inv_sig * ob.innov;
                b_vec(m) = b_m;
                lbb += b_m * b_m;
            }, bb);
            const double q_zero = 0.5 * bb;
            const double b_norm = std::sqrt(std::max(0.0, bb));
            double cur_primal = q_zero;

            if (outer == 0) {
                Kokkos::deep_copy(lam, 0.0);
                Kokkos::deep_copy(r, b_vec);
            } else {
                // Warm-start dual vector lam from previous outer loop (rescaled by sqrt(w_prev / w_cur) so
                // y_r = R_k^{-1/2} lam matches previous y_r!) with strict Q(lam_0) <= Q(0) safety guard.
                Kokkos::parallel_for("var3d.warm_lam", n_obs, KOKKOS_LAMBDA(int m) {
                    const double ratio = w_prev(m) / Kokkos::max(w_cur(m), 1.0e-12);
                    lam(m) *= Kokkos::sqrt(ratio);
                });
                det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                       dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                       lam, z_vec, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);
                double q_warm = 0.0;
                Kokkos::parallel_reduce("var3d.q_warm", n_obs, KOKKOS_LAMBDA(int m, double& lq) {
                    const double zm = z_vec(m);
                    const double diff = zm - b_vec(m);
                    lq += 0.5 * (lam(m) * zm + diff * diff);
                }, q_warm);
                if (!std::isfinite(q_warm) || q_warm > q_zero) {
                    Kokkos::deep_copy(lam, 0.0);
                    Kokkos::deep_copy(r, b_vec);
                    cur_primal = q_zero;
                } else {
                    Kokkos::parallel_for("var3d.warm_r", n_obs, KOKKOS_LAMBDA(int m) {
                        r(m) = b_vec(m) - lam(m) - z_vec(m);
                    });
                    cur_primal = q_warm;
                }
            }

            if (b_norm > 1.0e-30) {
                det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                       dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                       r, rh, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);

                // Zero-MatVec exact spectral subspace deflation across unchanged-M outer loops
                if (m_unchanged && n_bas > 0) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
                    LmpTeamPolicy defl_pol(n_bas, 256);
#else
                    LmpTeamPolicy defl_pol(n_bas, Kokkos::AUTO);
#endif
                    const int cur_bas = n_bas;
                    Kokkos::parallel_for(
                        "var3d.lmp_defl_dots", defl_pol,
                        KOKKOS_LAMBDA(const LmpTeamMember& team) {
                            const int j = team.league_rank();
                            const int tsz = team.team_size();
                            double s = 0.0;
                            for (int m = team.team_rank(); m < n_obs; m += tsz) {
                                s += v_bas(j, m) * rh(m);
                            }
                            team.team_reduce(Kokkos::Sum<double>(s));
                            if (team.team_rank() == 0) lmp_coeff(j) = s;
                        });
                    double c2_sum = 0.0;
                    Kokkos::parallel_reduce(
                        "var3d.lmp_defl_c2", cur_bas,
                        KOKKOS_LAMBDA(int j, double& acc) {
                            const double cj = lmp_coeff(j);
                            acc += cj * cj;
                        },
                        c2_sum);
                    if (std::isfinite(c2_sum) && c2_sum > 1.0e-30) {
                        Kokkos::parallel_for(
                            "var3d.lmp_defl_apply", n_obs,
                            KOKKOS_LAMBDA(int m) {
                                double dlam = 0.0, dr = 0.0, drh = 0.0;
                                for (int j = 0; j < cur_bas; ++j) {
                                    const double cj = lmp_coeff(j);
                                    const double vj = v_bas(j, m);
                                    const double vhj = vh_bas(j, m);
                                    dlam += cj * vj;
                                    dr   += cj * (vj + vhj);
                                    drh  += cj * (vhj + z_bas(j, m));
                                }
                                lam(m) += dlam;
                                r(m)   -= dr;
                                rh(m)  -= drh;
                            });
                        cur_primal -= 0.5 * c2_sum;
                    }
                }

                Kokkos::deep_copy(p, r);
                Kokkos::deep_copy(ph, rh);
                if (m_unchanged && n_bas > 0) {
                    lmp_orth_p_ph(n_bas);
                }

                double rho = 0.0;
                Kokkos::parallel_reduce("var3d.rpcg_rho0", n_obs, KOKKOS_LAMBDA(int m, double& lr) {
                    lr += r(m) * rh(m);
                }, rho);
                const double g0_norm = std::sqrt(std::max(0.0, rho));
                if (outer == 0) g0_norm_ref = g0_norm;
                const double g_scale = std::max(g0_norm_ref, g0_norm);
                rel_res = (g_scale > 1.0e-30) ? (g0_norm / g_scale) : 0.0;
                const double outer_g_target = (outer >= 1)
                    ? std::max(cfg.cg_rel_tol * g_scale, 0.50 * g0_norm)
                    : (eff_cg_tol * g_scale);
                const bool need_rpcg = (g_scale > 1.0e-30) &&
                                       ((rel_res > eff_cg_tol) || (outer >= 1 && g0_norm > cfg.cg_rel_tol * g_scale));
                if (need_rpcg) {
                    const int max_it = max_it_cfg;
                    bool just_refreshed = false;
                    for (int it = 0; it < max_it; ++it) {
                        double delta = 0.0;
                        double rho_p = 0.0;
                        Kokkos::parallel_reduce(
                            "var3d.rpcg_delta", n_obs,
                            KOKKOS_LAMBDA(int m, double& ld, double& lrp) {
                                ld  += ph(m) * (p(m) + ph(m));
                                lrp += p(m) * rh(m);
                            },
                            delta, rho_p);

                        // Rock-solid SPD safety fallback if reorth direction drifts numerically
                        if ((!std::isfinite(delta) || delta <= 1.0e-30 ||
                             !std::isfinite(rho_p) || rho_p <= 0.0) && !just_refreshed) {
                            det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                                   dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                                   lam, z_vec, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);
                            Kokkos::parallel_for("var3d.rpcg_fb_r", n_obs, KOKKOS_LAMBDA(int m) {
                                r(m) = b_vec(m) - lam(m) - z_vec(m);
                            });
                            det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                                   dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                                   r, rh, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);
                            Kokkos::deep_copy(p, r);
                            Kokkos::deep_copy(ph, rh);
                            n_bas = 0;
                            delta = 0.0;
                            rho_p = 0.0;
                            Kokkos::parallel_reduce(
                                "var3d.rpcg_fb_delta", n_obs,
                                KOKKOS_LAMBDA(int m, double& ld, double& lrp) {
                                    ld  += ph(m) * (p(m) + ph(m));
                                    lrp += p(m) * rh(m);
                                },
                                delta, rho_p);
                            rho = rho_p;
                            just_refreshed = true;
                        }
                        if (!std::isfinite(delta) || delta <= 1.0e-30) break;
                        if (!std::isfinite(rho_p) || rho_p <= 0.0) break;

                        const double alpha = rho_p / delta;
                        if (!std::isfinite(alpha) || alpha <= 0.0) break;
                        just_refreshed = false;

                        det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                               dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                               ph, z_vec, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);

                        if (use_lmp && n_bas < lmp_cap) {
                            const int slot = n_bas;
                            const double inv_sd = 1.0 / std::sqrt(delta);
                            const bool save_z = (z_bas.size() > 0);
                            Kokkos::parallel_for("var3d.lmp_store", n_obs, KOKKOS_LAMBDA(int m) {
                                v_bas(slot, m)  = p(m) * inv_sd;
                                vh_bas(slot, m) = ph(m) * inv_sd;
                                if (save_z) z_bas(slot, m) = z_vec(m) * inv_sd;
                            });
                            ++n_bas;
                        }

                        const double next_primal = cur_primal - 0.5 * alpha * rho_p;
                        if (next_primal > cur_primal + 1.0e-10 * std::max(1.0, q_zero)) monotone = false;
                        cur_primal = next_primal;

                        double rho_new = 0.0;
                        Kokkos::parallel_reduce("var3d.rpcg_upd", n_obs, KOKKOS_LAMBDA(int m, double& lr) {
                            lam(m) += alpha * p(m);
                            const double rm  = r(m)  - alpha * (p(m)  + ph(m));
                            const double rhm = rh(m) - alpha * (ph(m) + z_vec(m));
                            r(m)  = rm;
                            rh(m) = rhm;
                            lr += rm * rhm;
                        }, rho_new);
                        ++iters;

                        const bool need_periodic_refresh = (!use_lmp || n_bas >= lmp_cap) &&
                                                           (((it + 1) % 20 == 0) && it + 1 < max_it);
                        if (!std::isfinite(rho_new) || rho_new <= 0.0 || need_periodic_refresh) {
                            det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                                   dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                                   lam, z_vec, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);
                            Kokkos::parallel_for("var3d.rpcg_re_r", n_obs, KOKKOS_LAMBDA(int m) {
                                r(m) = b_vec(m) - lam(m) - z_vec(m);
                            });
                            det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                                   dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                                   r, rh, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);
                            rho_new = 0.0;
                            Kokkos::parallel_reduce("var3d.rpcg_re_rho", n_obs, KOKKOS_LAMBDA(int m, double& lr) {
                                lr += r(m) * rh(m);
                            }, rho_new);
                            just_refreshed = true;
                        }
                        if (!std::isfinite(rho_new) || rho_new <= 0.0) {
                            rel_res = 0.0;
                            break;
                        }
                        const double g_cur = std::sqrt(rho_new);
                        rel_res = g_cur / g_scale;
                        if (rel_res <= eff_cg_tol && g_cur <= outer_g_target) { rho = rho_new; break; }

                        if (use_lmp && n_bas > 0 && n_bas < lmp_cap) {
                            Kokkos::deep_copy(p, r);
                            Kokkos::deep_copy(ph, rh);
                            lmp_orth_p_ph(n_bas);
                        } else {
                            const double beta_cg = rho_new / std::max(1.0e-30, rho);
                            Kokkos::parallel_for("var3d.rpcg_p", n_obs, KOKKOS_LAMBDA(int m) {
                                p(m)  = r(m)  + beta_cg * p(m);
                                ph(m) = rh(m) + beta_cg * ph(m);
                            });
                        }
                        rho = rho_new;
                    }
                }
            }

            // Exact total primal recovery anchored to x_b & beta_bg:
            //   v_s = sqrt(w_stat) U_s^T H_k^T y_r, v_e = sqrt(beta_ens) (H_e U_e)^T y_r,
            //   v_d = sqrt(beta_dual) U_d^T H_k^T y_r, v_beta = B_beta^{1/2} P_k^T y_r
            Kokkos::parallel_for("var3d.rinv_lam", n_obs, KOKKOS_LAMBDA(int m) {
                y_r(m) = d_obs(m).inv_sig * lam(m);
                y_acc(m) = 0.0;
            });

            v_norm2 = 0.0;
            Kokkos::deep_copy(dx_tmp.f3, 0.0);
            Kokkos::deep_copy(dx_tmp.sfc, 0.0);

            const bool do_dual3d_rec = (dual_ptr != nullptr && !dual4d_ctx.active);
            const bool do_dual4d_rec = (dual_ptr != nullptr && dual4d_ctx.active);

            if (do_stat || do_sfc_stat || do_ens3d || do_dual3d_rec) {
                det3dvar::apply_H_adj(n_obs, d_obs, aux, y_r, dx_tmp);
                if (do_dual3d_rec) {
                    Kokkos::deep_copy(g_dual_f5, dx_tmp.f3);
                    det3dvar::apply_K_hyd_f5_adj_inplace(aux, g_dual_f5);
                }
                if (do_ens3d) {
                    det3dvar::apply_U_ens_adj(eaux, grid, dx_tmp, *ve_tmp);
                    v_norm2 += beta_ens_rpcg * det3dvar::dot_ens_ctrl(*ve_tmp, *ve_tmp);
                }
                if (do_stat || do_sfc_stat) {
                    det3dvar::apply_K_bal_adj(aux, dx_tmp, w_tmp);
                    det3dvar::apply_B_half_adj_inplace(aux, grid, w_tmp);
                    v_norm2 += det3dvar::dot_ctrl_weighted(w_tmp, w_tmp, w_stat, w_sfc_stat);
                    det3dvar::apply_B_half_inplace(aux, grid, w_tmp);
                }
            }

            // Run 3D DualRes FIRST with accumulate=false -> K_hyd -> stash in g_dual_f5 (0 B extra VRAM!)
            // so static B's already-hydrostatic pi is NEVER double-integrated.
            bool dx_has_content = false;
            if (do_dual3d_rec) {
                double vn2_dual = 0.0;
                dual_ptr->apply_B_ens_dual_packed5(g_dual_f5, dx_tmp.f3, beta_dual_rpcg,
                                                   /*accumulate=*/false, &vn2_dual);
                det3dvar::apply_K_hyd_f5_inplace(aux, dx_tmp.f3);
                v_norm2 += beta_dual_rpcg * vn2_dual;
                if (do_stat || do_sfc_stat) {
                    Kokkos::deep_copy(g_dual_f5, dx_tmp.f3);
                } else {
                    Kokkos::deep_copy(dx_tmp.sfc, 0.0);
                    dx_has_content = true;
                }
            }
            if (do_stat || do_sfc_stat) {
                det3dvar::apply_K_bal(aux, w_tmp, dx_tmp);
                if (std::abs(w_stat - 1.0) > 1.0e-12) {
                    auto df3 = dx_tmp.f3;
                    Kokkos::parallel_for("var3d.sc_dx3",
                        make_policy_4d({0, 0, 0, 0}, {5, nz, ny_s, nx_s}),
                        KOKKOS_LAMBDA(int c, int k, int j, int i) { df3(c, k, j, i) *= w_stat; });
                }
                if (std::abs(w_sfc_stat - 1.0) > 1.0e-12) {
                    auto dsfc = dx_tmp.sfc;
                    Kokkos::parallel_for("var3d.sc_dxs",
                        make_policy_3d({0, 0, 0}, {4, ny, nx}),
                        KOKKOS_LAMBDA(int c, int j, int i) { dsfc(c, j, i) *= w_sfc_stat; });
                }
                if (do_dual3d_rec) {
                    auto df3 = dx_tmp.f3;
                    Kokkos::parallel_for("var3d.add_dual_f3",
                        make_policy_4d({0, 0, 0, 0}, {5, nz, ny_s, nx_s}),
                        KOKKOS_LAMBDA(int c, int k, int j, int i) { df3(c, k, j, i) += g_dual_f5(c, k, j, i); });
                }
                dx_has_content = true;
            }
            if (do_ens3d) {
                det3dvar::apply_L_half_inplace(eaux, grid, *ve_tmp);
                det3dvar::apply_U_ens_from_alpha(eaux, *ve_tmp, dx_tmp, beta_ens_rpcg, /*accumulate=*/dx_has_content);
                dx_has_content = true;
            }
            if (dx_has_content) {
                det3dvar::apply_H(n_obs, d_obs, aux, dx_tmp, y_acc);
            }
            if (do_dual4d_rec) {
                // Single hoisted prolongation at primal recovery ONLY -> exact 4D obs-space prediction + t_a state increment
                double vn2_dual4d = 0.0;
                dual_ptr->apply_B_ens_4d_dual(
                    n_obs, dual4d_ctx.d_meta, dual4d_ctx.yb_4d, dual4d_ctx.col_loc_w,
                    y_r, y_part, beta_dual_rpcg, &vn2_dual4d, &g_dual_f5);
                v_norm2 += beta_dual_rpcg * vn2_dual4d;
                Kokkos::parallel_for("var3d.rec_dual4d_y", n_obs, KOKKOS_LAMBDA(int m) {
                    y_acc(m) += y_part(m);
                });
                det3dvar::apply_K_hyd_f5_inplace(aux, g_dual_f5);
                if (dx_has_content) {
                    auto df3 = dx_tmp.f3;
                    Kokkos::parallel_for("var3d.add_dual4d_f3",
                        make_policy_4d({0, 0, 0, 0}, {5, nz, ny_s, nx_s}),
                        KOKKOS_LAMBDA(int c, int k, int j, int i) { df3(c, k, j, i) += g_dual_f5(c, k, j, i); });
                } else {
                    Kokkos::deep_copy(dx_tmp.f3, g_dual_f5);
                    Kokkos::deep_copy(dx_tmp.sfc, 0.0);
                    dx_has_content = true;
                }
            }
            if (do_ens4d) {
                det3dvar::apply_H4D_U_ens_adj(n_obs, d_obs, eaux, grid, y_r, *ve_tmp);
                v_norm2 += beta_ens_rpcg * det3dvar::dot_ens_ctrl(*ve_tmp, *ve_tmp);
                det3dvar::apply_L_half_inplace(eaux, grid, *ve_tmp);
                det3dvar::apply_H4D_from_alpha(n_obs, d_obs, eaux, *ve_tmp, y_part);
                Kokkos::parallel_for("var3d.rec_ens4d_y", n_obs, KOKKOS_LAMBDA(int m) {
                    y_acc(m) += beta_ens_rpcg * y_part(m);
                });
                det3dvar::apply_U_ens_from_alpha(eaux, *ve_tmp, dx_tmp, beta_ens_rpcg, /*accumulate=*/dx_has_content);
            }

            vbc_cur = vbc_bg;
            if (vbc_active) {
                det3dvar::VarBCVec40 vb{}, db{};
                det3dvar::add_varbc_term(n_obs, d_obs, vbc_op, y_r, y_acc, &vb, &db);
                for (int i = 0; i < det3dvar::VarBCOp::kSize; ++i) v_norm2 += vb.v[i] * vb.v[i];
                for (int c = 0; c < VarBCState::kNumChannels; ++c) {
                    for (int q = 0; q < VarBCState::kNumPredictors; ++q) {
                        vbc_cur.beta[c][q] = vbc_bg.beta[c][q] + db.v[c * 4 + q];
                    }
                }
                for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
                    for (int q = 0; q < VarBCState::kNumPredictors; ++q) {
                        vbc_cur.mw_beta[c][q] = vbc_bg.mw_beta[c][q] + db.v[16 + c * 4 + q];
                    }
                }
            }

            double cost_obs_lin = 0.0;
            Kokkos::parallel_reduce("var3d.cost_f", n_obs, KOKKOS_LAMBDA(int m, double& lc) {
                const double res = y_acc(m) - d_obs(m).innov;
                const double rm  = Kokkos::abs(res * d_inv_sig_base(m));
                if (do_huber) {
                    lc += (rm <= c_huber) ? (0.5 * rm * rm) : (c_huber * rm - 0.5 * c_huber * c_huber);
                } else {
                    lc += 0.5 * rm * rm;
                }
            }, cost_obs_lin);
            const double cost_lin = 0.5 * v_norm2 + cost_obs_lin;
            if (outer == 0) cost_after_outer1 = cost_lin;
            cost_final = cost_lin;
            Kokkos::deep_copy(w_prev, w_cur);
            outer_loops_run = outer + 1;
        }

        // Evaluate exact final nonlinear variational cost & Huber down-weight count when n_outer > 1
        if (n_outer > 1 && !has_fgat_traj) {
            det3dvar::re_eval_accepted_obs_gpu(grid, ref, state, aux, dx_tmp, d_obs_raw, d_obs, n_obs);
            if (n_abi > 0) {
                det3dvar::re_eval_accepted_abi_gpu(grid, ref, state, dx_tmp, d_obs_raw, d_abi_acc_idx, n_abi,
                                                   d_obs, aux.abi_j_pi, aux.abi_j_th, aux.abi_j_qv);
            }
            if (n_gpsro > 0) {
                det3dvar::re_eval_accepted_gpsro_gpu(grid, ref, state, dx_tmp, d_obs_raw, d_ro_acc_idx, n_gpsro,
                                                     d_obs, aux.abi_j_pi, aux.abi_j_th, aux.abi_j_qv);
            }
            if (n_mw > 0) {
                det3dvar::re_eval_accepted_mw_gpu(grid, ref, state, dx_tmp, d_obs_raw, d_mw_acc_idx, n_mw,
                                                  d_obs, aux.abi_j_pi, aux.abi_j_th, aux.abi_j_qv);
            }
            if (vbc_active) {
                auto h_vc = Kokkos::create_mirror_view(d_vbc_cur);
                for (int c = 0; c < VarBCState::kNumChannels; ++c)
                    for (int q = 0; q < VarBCState::kNumPredictors; ++q)
                        h_vc(c * 4 + q) = vbc_cur.beta[c][q];
                for (int c = 0; c < VarBCState::kNumMwChannels; ++c)
                    for (int q = 0; q < VarBCState::kNumPredictors; ++q)
                        h_vc(16 + c * 4 + q) = vbc_cur.mw_beta[c][q];
                Kokkos::deep_copy(d_vbc_cur, h_vc);
            }
            double obs_loss_f = 0.0;
            n_huber_dw = 0;
            Kokkos::parallel_reduce("var3d.final_nl_cost", n_obs, KOKKOS_LAMBDA(int m, double& lc, int& ldw) {
                const det3dvar::VarObsItem ob = d_obs(m);
                double b_cur = 0.0;
                if (vbc_active) {
                    int base = -1;
                    if (ob.abi_ch >= 0 && ob.abi_ch < 4) {
                        base = ob.abi_ch * 4;
                    } else if (ob.mw_ch >= 0 && ob.mw_ch < 6) {
                        base = 16 + ob.mw_ch * 4;
                    }
                    if (base >= 0) {
                        double b_bg = 0.0, db_raw = 0.0;
                        for (int q = 0; q < 4; ++q) {
                            const double bg_q = d_vbc_bg(base + q);
                            b_bg   += bg_q * ob.abi_pred[q];
                            db_raw += (d_vbc_cur(base + q) - bg_q) * ob.abi_pred[q];
                        }
                        b_cur = b_bg + db_raw;
                    }
                }
                const double dc = ob.innov - b_cur;
                const double rm = Kokkos::abs(dc * d_inv_sig_base(m));
                if (do_huber) {
                    lc += (rm <= c_huber) ? (0.5 * rm * rm) : (c_huber * rm - 0.5 * c_huber * c_huber);
                    if (rm > c_huber) ldw += 1;
                } else {
                    lc += 0.5 * rm * rm;
                }
            }, obs_loss_f, n_huber_dw);
            cost_final = 0.5 * v_norm2 + obs_loss_f;
            if (cost_final > prev_outer_cost + 1.0e-7 * std::max(1.0, prev_outer_cost)) {
                monotone = false;
            }
        }
        if (cost_final > cost_init + 1.0e-9 * std::max(1.0, cost_init)) monotone = false;
        vbc_ref = vbc_cur;
        dx_final = std::move(dx_tmp);
    }  // aux, w_tmp, eaux, ve_tmp, g_dual_f5, and all RPCG buffers freed BEFORE u_bg0/v_bg0/w_bg0!

    {
        if (do_helm_inc) {
            const int ny_t = grid.cfg.ny_tot();
            const int nx_t = grid.cfg.nx_tot();
            h_u_bg0 = HostView3D<Real>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "var3d.h_u_bg0"), nz_full, ny_t, nx_t + 1);
            h_v_bg0 = HostView3D<Real>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "var3d.h_v_bg0"), nz_full, ny_t + 1, nx_t);
            h_w_bg0 = HostView3D<Real>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "var3d.h_w_bg0"), nz_full + 1, ny_t, nx_t);
            auto su0 = Kokkos::subview(state.u, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto sv0 = Kokkos::subview(state.v, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto sw0 = Kokkos::subview(state.w, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            Kokkos::deep_copy(h_u_bg0, su0);
            Kokkos::deep_copy(h_v_bg0, sv0);
            Kokkos::deep_copy(h_w_bg0, sw0);
            Kokkos::deep_copy(su0, Real(0.0));
            Kokkos::deep_copy(sv0, Real(0.0));
            Kokkos::deep_copy(sw0, Real(0.0));
        }

        const bool taper_syn_wind = (has_sfc || beta_eff < 1.0e-6);
        const bool do_taper_syn_pbl = (has_syn && cfg.taper_syn_pbl);
        if (do_taper_syn_pbl) {
            // Build local coast-isolated T2m/Q2m coverage mask [0, 1] on GPU via exact 2-pass
            // separable Euclidean Distance Transform (0 host copies of land_mask/sfc_obs_cov, <1 ms):
            //   - Over water (LAND < 0.5): sfc_obs_cov = 1.0 (SST anchors the marine surface layer!)
            //   - Over land (LAND >= 0.5): exp(-d_min^2 / (2 L_h^2)) to nearest eligible station within r_cut.
            struct SfcCovPt { int j0, i0, comp; };
            std::vector<SfcCovPt> cov_pts;
            if (n_sfc > 0) {
                cov_pts.reserve(static_cast<size_t>(n_sfc));
                for (size_t m = 0; m < obs_used.size(); ++m) {
                    const int tp_i = obs_used[m].type;
                    if (tp_i == 0 || tp_i == 1) {
                        const int il = (static_cast<double>(obs_raw_used[m].land_mask) >= 0.5) ? 1 : 0;
                        // Water cells already have cov == 1.0; when var_coast_block is enabled,
                        // only land stations (il == 1) can influence land cells.
                        if (!cfg.var_coast_block || il == 1) {
                            cov_pts.push_back(SfcCovPt{obs_used[m].j0, obs_used[m].i0, tp_i});
                        }
                    }
                }
            }
            const int ng_g = grid.cfg.ng;
            auto d_lm = state.sfc.land_mask;
            int has_any_water = 0;
            if (cov_pts.empty()) {
                Kokkos::parallel_reduce(
                    "var3d.sfc_cov_has_water",
                    det3dvar::make_policy_2d(ny, nx),
                    KOKKOS_LAMBDA(int j, int i, int& lmax) {
                        if (static_cast<double>(d_lm(ng_g + j, ng_g + i)) < 0.5) lmax = 1;
                    },
                    Kokkos::Max<int>(has_any_water));
            }
            if (!cov_pts.empty() || has_any_water != 0) {
                aux_meta.sfc_obs_cov = View3D<double>("var3d.sfc_cov", 2, ny, nx);
                auto d_cov = aux_meta.sfc_obs_cov;
                if (cov_pts.empty()) {
                    Kokkos::parallel_for(
                        "var3d.sfc_cov_water_only",
                        det3dvar::make_policy_2d(ny, nx),
                        KOKKOS_LAMBDA(int j, int i) {
                            const double w0 = (static_cast<double>(d_lm(ng_g + j, ng_g + i)) < 0.5) ? 1.0 : 0.0;
                            d_cov(0, j, i) = w0;
                            d_cov(1, j, i) = w0;
                        });
                } else {
                    const double lh_s     = std::max(4000.0, cfg.sfc_horiz_loc_m);
                    const double r_cut    = 2.5 * lh_s;
                    const double r_cut2   = r_cut * r_cut;
                    const double inv_2lh2 = 1.0 / (2.0 * lh_s * lh_s);
                    const double dx_m_g   = grid.cfg.dx;
                    const double dy_m_g   = grid.cfg.dy;
                    const int rx = std::max(1, static_cast<int>(std::ceil(r_cut / std::max(1.0, dx_m_g))));
                    const int ry = std::max(1, static_cast<int>(std::ceil(r_cut / std::max(1.0, dy_m_g))));
                    const int n_pts = static_cast<int>(cov_pts.size());

                    View1D<int> d_pj("var3d.sfc_cov_pj", n_pts);
                    View1D<int> d_pi("var3d.sfc_cov_pi", n_pts);
                    View1D<int> d_pc("var3d.sfc_cov_pc", n_pts);
                    auto h_pj = Kokkos::create_mirror_view(d_pj);
                    auto h_pi = Kokkos::create_mirror_view(d_pi);
                    auto h_pc = Kokkos::create_mirror_view(d_pc);
                    for (int idx = 0; idx < n_pts; ++idx) {
                        h_pj(idx) = cov_pts[static_cast<size_t>(idx)].j0;
                        h_pi(idx) = cov_pts[static_cast<size_t>(idx)].i0;
                        h_pc(idx) = cov_pts[static_cast<size_t>(idx)].comp;
                    }
                    Kokkos::deep_copy(d_pj, h_pj);
                    Kokkos::deep_copy(d_pi, h_pi);
                    Kokkos::deep_copy(d_pc, h_pc);

                    View3D<uint8_t> d_seed("var3d.sfc_cov_seed", 2, ny, nx);
                    Kokkos::deep_copy(d_seed, static_cast<uint8_t>(0));
                    Kokkos::parallel_for(
                        "var3d.sfc_cov_mark", n_pts,
                        KOKKOS_LAMBDA(int idx) {
                            const int j0 = d_pj(idx);
                            const int i0 = d_pi(idx);
                            const int c0 = d_pc(idx);
                            if (c0 >= 0 && c0 < 2 && j0 >= 0 && j0 < ny && i0 >= 0 && i0 < nx) {
                                d_seed(c0, j0, i0) = static_cast<uint8_t>(1);
                            }
                        });

                    // Pass 1 (Y-pass, coalesced along i): exact min dy^2 in each column (c, i)
                    View3D<double> d_dy2("var3d.sfc_cov_dy2", 2, ny, nx);
                    const double inf_d2 = r_cut2 + 1.0;
                    Kokkos::parallel_for(
                        "var3d.sfc_cov_edt_y",
                        Kokkos::RangePolicy<ExecSpace>(0, 2 * nx),
                        KOKKOS_LAMBDA(int tid) {
                            const int c = tid / nx;
                            const int i = tid - c * nx;
                            int last_j = -1;
                            for (int j = 0; j < ny; ++j) {
                                if (d_seed(c, j, i) != 0) last_j = j;
                                if (last_j >= 0 && (j - last_j) <= ry) {
                                    const double dm = static_cast<double>(j - last_j) * dy_m_g;
                                    d_dy2(c, j, i) = dm * dm;
                                } else {
                                    d_dy2(c, j, i) = inf_d2;
                                }
                            }
                            int next_j = -1;
                            for (int j = ny - 1; j >= 0; --j) {
                                if (d_seed(c, j, i) != 0) next_j = j;
                                if (next_j >= 0 && (next_j - j) <= ry) {
                                    const double dm = static_cast<double>(next_j - j) * dy_m_g;
                                    const double d2 = dm * dm;
                                    if (d2 < d_dy2(c, j, i)) d_dy2(c, j, i) = d2;
                                }
                            }
                        });

                    // Pass 2 (X-pass, coalesced along i): exact min_r2 over ip in [i-rx, i+rx] + single exp()
                    Kokkos::parallel_for(
                        "var3d.sfc_cov_edt_x",
                        make_policy_3d({0, 0, 0}, {2, ny, nx}),
                        KOKKOS_LAMBDA(int c, int j, int i) {
                            if (static_cast<double>(d_lm(ng_g + j, ng_g + i)) < 0.5) {
                                d_cov(c, j, i) = 1.0;
                                return;
                            }
                            double min_r2 = inf_d2;
                            const int i_lo = Kokkos::max(0, i - rx);
                            const int i_hi = Kokkos::min(nx - 1, i + rx);
                            for (int ip = i_lo; ip <= i_hi; ++ip) {
                                const double dy2 = d_dy2(c, j, ip);
                                if (dy2 <= r_cut2) {
                                    const double dx_v = static_cast<double>(i - ip) * dx_m_g;
                                    const double r2   = dx_v * dx_v + dy2;
                                    if (r2 < min_r2) min_r2 = r2;
                                }
                            }
                            d_cov(c, j, i) = (min_r2 <= r_cut2) ? Kokkos::exp(-min_r2 * inv_2lh2) : 0.0;
                        });
                }
            }
        }
        det3dvar::apply_3dvar_increments_gpu(grid, ref, aux_meta, dx_final, has_syn, has_sfc, state,
                                             do_helm_inc, taper_syn_wind, cfg.var_coast_block, do_taper_syn_pbl);
        aux_meta.sfc_obs_cov = View3D<double>{};
        aux_meta.lm_syn      = View2D<int>{};
        dx_final = det3dvar::VarPhys{};  // Free dx_final BEFORE Helmholtz projection!
    }

    // Enforce exact discrete vertical hydrostatic balance while preserving Helmholtz Mode-0 column mass
    // (100% survival of Psfc Mode-0 increments without converting PBL thermal/taper mismatches into aloft domes).
    if (helm != nullptr) {
        ffsl::hydrostatic_terrain_rebalance(
            grid, ref, state, true, /*anchor_surface=*/(n_psfc > 0), /*preserve_mode0=*/true);
        if (do_helm_inc) {
            const double dt_proj = (helm->dt > 0.0) ? helm->dt : 60.0;
            Grid grid_m1 = grid;
            grid_m1.cfg.n_ens = 1;
            // Project ONLY the DA wind increment (du, dv, 0) stored in member 0!
            ffsl::sturm_liouville_continuity_project(grid_m1, ref, *helm, state, dt_proj, ext_rhs, ext_dphi);

            const int ne_s = state.n_ens;
            const int ny_t = grid.cfg.ny_tot();
            const int nx_t = grid.cfg.nx_tot();
            auto s_u = state.u;
            auto s_v = state.v;
            auto s_w = state.w;
            {
                View2D<Real> d_slab(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "var3d.u_bg_slab"), ny_t, nx_t + 1);
                for (int k = 0; k < nz_full; ++k) {
                    auto h_k = Kokkos::subview(h_u_bg0, k, Kokkos::ALL, Kokkos::ALL);
                    Kokkos::deep_copy(d_slab, h_k);
                    Kokkos::parallel_for(
                        "var3d.add_proj_u", det3dvar::make_policy_2d(ny_t, nx_t + 1),
                        KOKKOS_LAMBDA(int j, int i) {
                            const Real du = s_u(0, k, j, i);
                            s_u(0, k, j, i) = d_slab(j, i) + du;
                            for (int e = 1; e < ne_s; ++e) s_u(e, k, j, i) += du;
                        });
                }
                Kokkos::fence();
            }
            h_u_bg0 = HostView3D<Real>{};
            {
                View2D<Real> d_slab(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "var3d.v_bg_slab"), ny_t + 1, nx_t);
                for (int k = 0; k < nz_full; ++k) {
                    auto h_k = Kokkos::subview(h_v_bg0, k, Kokkos::ALL, Kokkos::ALL);
                    Kokkos::deep_copy(d_slab, h_k);
                    Kokkos::parallel_for(
                        "var3d.add_proj_v", det3dvar::make_policy_2d(ny_t + 1, nx_t),
                        KOKKOS_LAMBDA(int j, int i) {
                            const Real dv = s_v(0, k, j, i);
                            s_v(0, k, j, i) = d_slab(j, i) + dv;
                            for (int e = 1; e < ne_s; ++e) s_v(e, k, j, i) += dv;
                        });
                }
                Kokkos::fence();
            }
            h_v_bg0 = HostView3D<Real>{};
            {
                View2D<Real> d_slab(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "var3d.w_bg_slab"), ny_t, nx_t);
                for (int k = 0; k < nz_full; ++k) {
                    auto h_k = Kokkos::subview(h_w_bg0, k, Kokkos::ALL, Kokkos::ALL);
                    Kokkos::deep_copy(d_slab, h_k);
                    Kokkos::parallel_for(
                        "var3d.add_proj_w", det3dvar::make_policy_2d(ny_t, nx_t),
                        KOKKOS_LAMBDA(int j, int i) {
                            const Real dw = s_w(0, k, j, i);
                            s_w(0, k, j, i) = d_slab(j, i) + dw;
                            for (int e = 1; e < ne_s; ++e) s_w(e, k, j, i) += dw;
                        });
                }
                Kokkos::parallel_for(
                    "var3d.zero_proj_w_top", det3dvar::make_policy_2d(ny_t, nx_t),
                    KOKKOS_LAMBDA(int j, int i) {
                        for (int e = 0; e < ne_s; ++e) s_w(e, nz_full, j, i) = Real(0.0);
                    });
                Kokkos::fence();
            }
            h_w_bg0 = HostView3D<Real>{};
        }
    } else {
        da::hydrostatic_rebalance(grid, ref, state, /*anchor_surface=*/(n_psfc > 0));
    }

    bc::fill_dynamics_halos(state, grid.cfg);
    bc::fill_moisture_halos(state, grid.cfg);
    Kokkos::fence();

    if (stats_out != nullptr) {
        stats_out->n_obs_used           = n_obs;
        stats_out->n_obs_rejected       = n_rej;
        stats_out->n_psfc_used          = n_psfc;
        stats_out->n_ua_used            = n_ua;
        stats_out->n_sfc_used           = n_sfc;
        stats_out->n_ipw_used           = n_ipw;
        stats_out->n_abi_used           = n_abi;
        stats_out->n_gpsro_used         = n_gpsro;
        stats_out->n_mw_used            = n_mw;
        stats_out->cg_iters             = iters;
        stats_out->cost_initial         = cost_init;
        stats_out->cost_final           = cost_final;
        stats_out->cg_rel_res           = rel_res;
        stats_out->cost_monotone        = monotone;
        stats_out->hybrid_beta_eff      = beta_eff;
        stats_out->used_4d_traj         = has_fgat_traj;
        stats_out->outer_loops_run      = outer_loops_run;
        stats_out->n_huber_downweighted = n_huber_dw;
        stats_out->cost_after_outer1    = cost_after_outer1;
        stats_out->used_dual_res_4d     = do_dual_res_4d;
        for (int c = 0; c < VarBCState::kNumChannels; ++c) {
            stats_out->varbc_bias_const[c] = vbc_ref.beta[c][0];
        }
    }

    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const char* tag_prefix = cfg.pass2_meso_mode
        ? "[MesoPass2-GPU] "
        : (beta_eff > 0.0
               ? (use_4d ? "[4DEnVar-GPU] "
                         : (do_dual_res_4d ? "[4D-DualRes-EnVar-GPU] "
                                           : (do_dual_res ? "[DualRes-EnVar-GPU] " : "[3DEnVar-GPU] ")))
               : "[3DVar-GPU] ");
    std::cout << tag_prefix
              << "Assimilated " << n_obs << " obs (Psfc=" << n_psfc
              << ", UA=" << n_ua << ", Sfc=" << n_sfc << ", IPW=" << n_ipw
              << ", ABI=" << n_abi << ", GPSRO=" << n_gpsro << ", MW=" << n_mw
              << ", QC_rej=" << n_rej
              << ", Huber_dw=" << n_huber_dw
              << ") in " << std::fixed << std::setprecision(2) << elapsed_s
              << " s | beta=" << beta_eff << " | outer=" << outer_loops_run
              << " | RPCG iters=" << iters
              << " (rel_res=" << std::scientific << std::setprecision(2) << rel_res
              << ") | J: " << std::fixed << std::setprecision(2)
              << cost_init << " -> " << cost_final << "\n";
    return n_obs;
}

namespace {

inline bool is_pass2_mesoscale_obs_item(const da::Observation& ob,
                                        const Grid& grid,
                                        const Grid::HostMetricView& h_zw,
                                        double max_z_agl_m) {
    const auto tp = static_cast<da::ObsType>(ob.type);
    if (tp == da::ObsType::T2m || tp == da::ObsType::Q2m ||
        tp == da::ObsType::U10m || tp == da::ObsType::V10m) {
        return true;
    }
    if (tp == da::ObsType::U3D || tp == da::ObsType::V3D ||
        tp == da::ObsType::T3D || tp == da::ObsType::Theta3D ||
        tp == da::ObsType::Qv3D) {
        if (ob.source_class == static_cast<int>(da::ObsSourceClass::GoesAMV)) {
            return false;
        }
        const int nx = grid.cfg.nx, ny = grid.cfg.ny, ng = grid.cfg.ng;
        const int ix = std::max(0, std::min(nx - 1, static_cast<int>(std::floor(static_cast<double>(ob.x_m) / std::max(1.0, grid.cfg.dx)))));
        const int iy = (ny > 1)
                           ? std::max(0, std::min(ny - 1, static_cast<int>(std::floor(static_cast<double>(ob.y_m) / std::max(1.0, grid.cfg.dy)))))
                           : 0;
        const double z_sfc = static_cast<double>(h_zw(0, ng + iy, ng + ix));
        const double z_agl = static_cast<double>(ob.z_m) - z_sfc;
        return std::isfinite(z_agl) && (z_agl <= max_z_agl_m);
    }
    return false;
}

}  // namespace

Balanced3DVarConfig make_pass1_cascade_config(const Balanced3DVarConfig& base_cfg,
                                              const MultiscaleCascadeConfig& mcfg) {
    Balanced3DVarConfig p1 = base_cfg;
    p1.pass2_meso_mode      = false;
    p1.enable_stability_lz  = false;
    p1.cascade_sfc_var_frac = std::max(0.05, std::min(1.0, mcfg.sfc_var_frac_p1));
    p1.cascade_3d_var_frac  = std::max(0.05, std::min(1.0, mcfg.trop3d_var_frac_p1));
    return p1;
}

Balanced3DVarConfig make_pass2_cascade_config(const Balanced3DVarConfig& base_cfg,
                                              const MultiscaleCascadeConfig& mcfg) {
    Balanced3DVarConfig p2 = base_cfg;
    p2.pass2_meso_mode      = true;
    p2.syn_stride_override  = std::max(1, mcfg.pass2_stride);
    p2.nz_active            = std::max(1, mcfg.pass2_nz_active);
    p2.enable_stability_lz  = true;
    p2.bg_sigma_ps_pi       = 0.0;
    p2.geo_balance_w        = 0.0;
    p2.dual_res_op          = nullptr;
    p2.dual_res_beta        = 0.0;
    p2.enable_dual_res_4d   = false;
    p2.hybrid_beta          = 0.0;
    p2.enable_varbc         = false;
    p2.enable_mw_tb         = false;
    p2.sfc_corr_radius_m    = mcfg.pass2_sfc_corr_rad_m;
    p2.ua_corr_radius_m     = mcfg.pass2_ua_corr_rad_m;
    p2.sfc_horiz_loc_m      = mcfg.pass2_sfc_horiz_loc_m;
    p2.var_topo_scale_m     = mcfg.pass2_elev_barrier_m;
    p2.sfc_elev_bar_m       = mcfg.pass2_elev_barrier_m;
    p2.syn_horiz_loc_m      = mcfg.pass2_syn_horiz_loc_m;
    p2.var_coast_block      = true;
    p2.var_outer_loops      = std::max(1, mcfg.pass2_outer_loops);
    p2.cg_rel_tol           = mcfg.pass2_cg_rel_tol;
    p2.fgat_cg_rel_tol      = std::max(p2.fgat_cg_rel_tol, mcfg.pass2_cg_rel_tol);
    p2.max_cg_iters         = std::max(1, mcfg.pass2_max_cg_iters);
    p2.cascade_sfc_var_frac = std::max(0.05, std::min(1.0, mcfg.sfc_var_frac_p2));
    p2.cascade_3d_var_frac  = std::max(0.05, std::min(1.0, mcfg.trop3d_var_frac_p2));
    p2.sfc_var_cache        = nullptr; // Caller binds Pass-2 StaticSfcVarCache
    return p2;
}

std::vector<da::Observation> prepare_pass1_variance_split_obs(
    const Grid& grid,
    const ReferenceState& ref,
    const State& state,
    const std::vector<da::Observation>& obs,
    const Balanced3DVarConfig& base_cfg,
    const MultiscaleCascadeConfig& mcfg,
    bool is_fgat) {

    std::vector<da::Observation> out = obs;
    if (out.empty()) return out;

    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    auto h_zw  = grid.host_z_w();
    auto h_zs  = grid.host_z_s();
    auto h_thb = ref.host_theta_bar();
    auto h_pib = ref.host_pi_bar();

    // Compute exact spatially varying Q2m prior scale & vertical qv_z_scale matching build_var_aux
    View2D<double> d_q2s;
    det3dvar::compute_q2m_prior_scale_gpu(grid, ref, state, base_cfg.bg_sigma_q2m, d_q2s);
    auto h_q2s = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_q2s);

    std::vector<double> qv_z_sc(static_cast<size_t>(nz), 1.0);
    {
        const int jc = ng + ny / 2, ic = ng + nx / 2;
        const double cp_rd_q = double(phys::cp) / double(phys::Rd);
        const double p0_q = double(phys::p0);
        auto ref_qsat = [&](int k) {
            const double pi_k = std::max(0.05, static_cast<double>(h_pib(k, jc, ic)));
            const double T_k  = std::max(180.0, static_cast<double>(h_thb(k, jc, ic)) * pi_k);
            const double p_k  = p0_q * std::pow(pi_k, cp_rd_q);
            const double es   = 610.94 * std::exp(17.625 * (T_k - 273.15) / std::max(30.0, T_k - 30.11));
            return std::max(1.0e-6, 0.622 * es / std::max(100.0, p_k - es));
        };
        const double qs0 = ref_qsat(0);
        double prev_qz = 1.0;
        for (int k = 0; k < nz; ++k) {
            const double capped = std::min(prev_qz, std::min(1.0, ref_qsat(k) / std::max(1.0e-6, qs0)));
            qv_z_sc[static_cast<size_t>(k)] = std::max(0.003, capped);
            prev_qz = capped;
        }
    }

    const double fgat_sfc_b = (is_fgat && base_cfg.fgat_sfc_b_scale > 0.0) ? base_cfg.fgat_sfc_b_scale : 1.0;
    const double fgat_3d_b  = (is_fgat && base_cfg.fgat_syn_b_scale > 0.0) ? base_cfg.fgat_syn_b_scale : 1.0;
    const double f2_sfc     = std::max(0.0, mcfg.sfc_var_frac_p2) * fgat_sfc_b;
    const double f2_3d      = std::max(0.0, mcfg.trop3d_var_frac_p2) * fgat_3d_b;

    for (auto& ob : out) {
        if (!is_pass2_mesoscale_obs_item(ob, grid, h_zw, mcfg.pass2_max_z_agl_m)) continue;
        const auto tp = static_cast<da::ObsType>(ob.type);
        const int ix = std::max(0, std::min(nx - 1, static_cast<int>(std::floor(static_cast<double>(ob.x_m) / std::max(1.0, grid.cfg.dx)))));
        const int iy = (ny > 1)
                           ? std::max(0, std::min(ny - 1, static_cast<int>(std::floor(static_cast<double>(ob.y_m) / std::max(1.0, grid.cfg.dy)))))
                           : 0;
        double var_b2 = 0.0;
        if (tp == da::ObsType::T2m) {
            var_b2 = f2_sfc * base_cfg.bg_sigma_t2m_k * base_cfg.bg_sigma_t2m_k;
        } else if (tp == da::ObsType::Q2m) {
            const double sq = base_cfg.bg_sigma_q2m * h_q2s(iy, ix);
            var_b2 = f2_sfc * sq * sq;
        } else if (tp == da::ObsType::U10m || tp == da::ObsType::V10m) {
            var_b2 = f2_sfc * base_cfg.bg_sigma_uv10 * base_cfg.bg_sigma_uv10;
        } else {
            const int gj = ng + iy, gi = ng + ix;
            const double z_msl = static_cast<double>(ob.z_m);
            int k_near = 0;
            for (int k = 0; k < nz - 1; ++k) {
                if (z_msl >= static_cast<double>(h_zs(k, gj, gi))) k_near = k;
            }
            if (tp == da::ObsType::Theta3D) {
                var_b2 = f2_3d * base_cfg.bg_sigma_theta_k * base_cfg.bg_sigma_theta_k;
            } else if (tp == da::ObsType::T3D) {
                const double pi_k = std::max(0.05, static_cast<double>(h_pib(k_near, gj, gi)));
                const double st = base_cfg.bg_sigma_theta_k * pi_k;
                var_b2 = f2_3d * st * st;
            } else if (tp == da::ObsType::Qv3D) {
                const double sq = base_cfg.bg_sigma_qv * qv_z_sc[static_cast<size_t>(k_near)];
                var_b2 = f2_3d * sq * sq;
            } else if (tp == da::ObsType::U3D || tp == da::ObsType::V3D) {
                var_b2 = f2_3d * base_cfg.bg_sigma_uv_unb * base_cfg.bg_sigma_uv_unb;
            }
        }
        if (var_b2 > 0.0) {
            const double sig_o = std::max(1.0e-6, static_cast<double>(ob.error_std));
            ob.error_std = static_cast<Real>(std::sqrt(sig_o * sig_o + var_b2));
        }
    }
    return out;
}

std::vector<da::Observation> filter_pass2_mesoscale_obs(
    const Grid& grid,
    const std::vector<da::Observation>& obs,
    const MultiscaleCascadeConfig& mcfg) {

    std::vector<da::Observation> out;
    if (obs.empty()) return out;
    out.reserve(obs.size());
    auto h_zw = grid.host_z_w();
    for (const auto& ob : obs) {
        if (is_pass2_mesoscale_obs_item(ob, grid, h_zw, mcfg.pass2_max_z_agl_m)) {
            out.push_back(ob);
        }
    }
    return out;
}

da::EnsembleObsTrajectory evaluate_obs_trajectory_snapshot(
    const Grid& grid,
    const ReferenceState& ref,
    const State& state,
    const std::vector<da::Observation>& obs) {

    da::EnsembleObsTrajectory snap(obs, std::max(1, state.n_ens));
    if (snap.n_obs > 0) {
        (void)da::record_obs_slot(grid, ref, state, 0.0, 1.0e12, snap);
    }
    return snap;
}

bool build_pass2_shifted_fgat_trajectory(
    const Grid& grid,
    const da::EnsembleObsTrajectory& traj_p1,
    const da::EnsembleObsTrajectory& eval_before_p1,
    const da::EnsembleObsTrajectory& eval_after_p1,
    da::EnsembleObsTrajectory& traj_p2_out,
    const MultiscaleCascadeConfig& mcfg) {

    traj_p2_out = da::EnsembleObsTrajectory{};
    if (traj_p1.n_obs <= 0 || traj_p1.n_ens <= 0) return false;
    if (eval_before_p1.n_obs != traj_p1.n_obs || eval_after_p1.n_obs != traj_p1.n_obs ||
        eval_before_p1.n_ens != traj_p1.n_ens || eval_after_p1.n_ens != traj_p1.n_ens) {
        return false;
    }

    auto h_zw = grid.host_z_w();
    std::vector<int> keep_idx;
    std::vector<da::Observation> p2_obs;
    keep_idx.reserve(static_cast<size_t>(traj_p1.n_obs));
    p2_obs.reserve(static_cast<size_t>(traj_p1.n_obs));
    for (int m = 0; m < traj_p1.n_obs; ++m) {
        const auto& ob = traj_p1.obs_host[static_cast<size_t>(m)];
        if (is_pass2_mesoscale_obs_item(ob, grid, h_zw, mcfg.pass2_max_z_agl_m)) {
            keep_idx.push_back(m);
            p2_obs.push_back(ob);
        }
    }
    if (p2_obs.empty()) return false;

    const int n_p2 = static_cast<int>(p2_obs.size());
    const int ne   = traj_p1.n_ens;
    traj_p2_out = da::EnsembleObsTrajectory(p2_obs, ne);

    View1D<int> d_keep("var3d.p2_keep", n_p2);
    auto h_keep = Kokkos::create_mirror_view(d_keep);
    for (int i = 0; i < n_p2; ++i) h_keep(i) = keep_idx[static_cast<size_t>(i)];
    Kokkos::deep_copy(d_keep, h_keep);

    auto rec_src = traj_p1.recorded;
    auto yb_src  = traj_p1.yb_vals;
    auto yb_b    = eval_before_p1.yb_vals;
    auto rec_b   = eval_before_p1.recorded;
    auto yb_a    = eval_after_p1.yb_vals;
    auto rec_a   = eval_after_p1.recorded;
    auto rec_dst = traj_p2_out.recorded;
    auto yb_dst  = traj_p2_out.yb_vals;

    Kokkos::parallel_for("var3d.shift_fgat_p2", n_p2, KOKKOS_LAMBDA(int i) {
        const int src = d_keep(i);
        const int r_ok = rec_src(src);
        rec_dst(i) = r_ok;
        const bool shift_ok = (r_ok != 0 && rec_b(src) != 0 && rec_a(src) != 0);
        for (int e = 0; e < ne; ++e) {
            const Real base_v = yb_src(src, e);
            if (shift_ok) {
                const Real dh = yb_a(src, e) - yb_b(src, e);
                yb_dst(i, e) = Kokkos::isfinite(dh) ? (base_v + dh) : base_v;
            } else {
                yb_dst(i, e) = base_v;
            }
        }
    });
    return true;
}

RapidRefreshScale compute_rapid_refresh_scale(const BoostLegConfig& leg) {
    RapidRefreshScale sc{};
    const bool is_rr = leg.rapid_refresh || (leg.duration_min > 0.0 && leg.duration_min <= 35.0);
    sc.is_rapid_refresh = is_rr;
    if (is_rr) {
        const double frac = (leg.duration_min > 0.0)
                                ? std::max(0.1, std::min(1.0, leg.duration_min / 60.0))
                                : 0.5;
        sc.lh_iau_dth_scale   = frac;
        sc.fgat_b_var_scale   = std::sqrt(frac);
        sc.mrms_interm_weight = 0.40;
    }
    return sc;
}

double verify_balanced_3dvar_adjoint(const Grid& grid,
                                     const ReferenceState& ref,
                                     const State& state,
                                     const Balanced3DVarConfig& cfg) {
    det3dvar::VarAux aux;
    det3dvar::build_var_aux(grid, ref, state, cfg, aux);
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s, ny = aux.ny, nx = aux.nx;

    det3dvar::VarCtrl x("adj.x", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarCtrl y("adj.y", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarCtrl bx("adj.bx", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarCtrl bty("adj.bty", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarPhys ux("adj.ux", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarPhys py("adj.py", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarPhys py_work("adj.pyw", nz, ny_s, nx_s, ny, nx);

    auto xf3 = x.f3, yf3 = y.f3, pyf3 = py.f3;
    Kokkos::parallel_for("var3d.adj_f3", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const double p1 = 0.37 * (k + 1) + 0.71 * (j + 1) + 1.13 * (i + 1);
            const double p2 = 0.53 * (k + 1) - 0.89 * (j + 1) + 0.41 * (i + 1);
            for (int c = 0; c < 4; ++c) {
                xf3(c, k, j, i) = Kokkos::sin(p1 * (1.0 + 0.3 * c) + 0.2 * c);
                yf3(c, k, j, i) = Kokkos::cos(p2 * (1.0 + 0.4 * c) - 0.3 * c);
            }
            for (int c = 0; c < 5; ++c)
                pyf3(c, k, j, i) = Kokkos::sin(p2 * (0.9 + 0.3 * c) + 0.25 * c);
        });
    auto xps = x.ps, yps = y.ps;
    Kokkos::parallel_for("var3d.adj_ps", det3dvar::make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            xps(j, i) = Kokkos::sin(0.61 * (j + 1) + 0.97 * (i + 1));
            yps(j, i) = Kokkos::cos(0.83 * (j + 1) - 0.47 * (i + 1));
        });
    auto xs = x.sfc, ys = y.sfc, pys = py.sfc;
    Kokkos::parallel_for("var3d.adj_sfc", det3dvar::make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const double q1 = 0.61 * (j + 1) + 0.97 * (i + 1);
            const double q2 = 0.83 * (j + 1) - 0.47 * (i + 1);
            for (int c = 0; c < 4; ++c) {
                xs(c, j, i)  = Kokkos::cos(q1 * (1.1 + 0.3 * c) + 0.1 * c);
                ys(c, j, i)  = Kokkos::sin(q2 * (1.2 + 0.25 * c) - 0.2 * c);
                pys(c, j, i) = Kokkos::sin(q2 * (1.3 + 0.2 * c) + 0.3 * c);
            }
        });

    // 1. Test <B^{1/2} x, y> == <x, B^{1/2 T} y>
    Kokkos::deep_copy(bx.ps, x.ps);   Kokkos::deep_copy(bx.f3, x.f3);   Kokkos::deep_copy(bx.sfc, x.sfc);
    Kokkos::deep_copy(bty.ps, y.ps);  Kokkos::deep_copy(bty.f3, y.f3);  Kokkos::deep_copy(bty.sfc, y.sfc);
    det3dvar::apply_B_half_inplace(aux, grid, bx);
    det3dvar::apply_B_half_adj_inplace(aux, grid, bty);
    const double lhs_b = det3dvar::dot_ctrl(bx, y);
    const double rhs_b = det3dvar::dot_ctrl(x, bty);
    const double err_b = std::abs(lhs_b - rhs_b) /
                         std::max(1.0e-12, std::sqrt(det3dvar::dot_ctrl(bx, bx) * det3dvar::dot_ctrl(y, y)));

    // 2. Test <K_bal B^{1/2} x, py> == <x, B^{1/2 T} K_bal^T py> (incl. variational sfc coupling!)
    det3dvar::apply_K_bal(aux, bx, ux);
    Kokkos::deep_copy(py_work.f3, py.f3); Kokkos::deep_copy(py_work.sfc, py.sfc);
    det3dvar::apply_K_bal_adj(aux, py_work, bty);
    det3dvar::apply_B_half_adj_inplace(aux, grid, bty);
    const double lhs_u = det3dvar::dot_phys(ux, py);
    const double rhs_u = det3dvar::dot_ctrl(x, bty);
    const double err_u = std::abs(lhs_u - rhs_u) /
                         std::max(1.0e-12, std::sqrt(det3dvar::dot_phys(ux, ux) * det3dvar::dot_phys(py, py)));

    // 3. Test <K_hyd_f5 f5_x, f5_y> == <f5_x, K_hyd_f5^T f5_y> (Mode-0-orthogonal DualRes hydrostatic op)
    View4D<double> f5_x("var3d.adj_f5x", 5, nz, ny_s, nx_s);
    View4D<double> f5_kx("var3d.adj_f5kx", 5, nz, ny_s, nx_s);
    View4D<double> f5_kty("var3d.adj_f5kty", 5, nz, ny_s, nx_s);
    Kokkos::deep_copy(f5_x, ux.f3);
    Kokkos::deep_copy(f5_kx, f5_x);
    Kokkos::deep_copy(f5_kty, py.f3);
    det3dvar::apply_K_hyd_f5_inplace(aux, f5_kx);
    det3dvar::apply_K_hyd_f5_adj_inplace(aux, f5_kty);
    double lhs_k = 0.0, rhs_k = 0.0, nk1 = 0.0, nk2 = 0.0;
    auto py_f3_k = py.f3;
    Kokkos::parallel_reduce(
        "var3d.adj_khyd_dot", make_policy_4d({0, 0, 0, 0}, {5, nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int c, int k, int j, int i, double& l_acc, double& r_acc, double& n1_acc, double& n2_acc) {
            const double kx = f5_kx(c, k, j, i);
            const double pyv = py_f3_k(c, k, j, i);
            l_acc  += kx * pyv;
            r_acc  += f5_x(c, k, j, i) * f5_kty(c, k, j, i);
            n1_acc += kx * kx;
            n2_acc += pyv * pyv;
        }, lhs_k, rhs_k, nk1, nk2);
    const double err_khyd = std::abs(lhs_k - rhs_k) / std::max(1.0e-12, std::sqrt(nk1 * nk2));

    return std::max(std::max(err_b, err_u), err_khyd);
}

HybridAdjointCheckResult verify_hybrid_envar_and_obs_adjoints(const Grid& grid,
                                                              const ReferenceState& ref,
                                                              const State& state,
                                                              const Balanced3DVarConfig& cfg) {
    HybridAdjointCheckResult res{};
    det3dvar::VarAux aux;
    det3dvar::build_var_aux(grid, ref, state, cfg, aux);
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s, ny = aux.ny, nx = aux.nx, ng = aux.ng;
    const int ne = state.n_ens;

    det3dvar::VarCtrl xs_c("hadj.xs", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarCtrl ys_c("hadj.ys", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarCtrl bxs("hadj.bxs", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarCtrl btys("hadj.btys", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarPhys dx_s("hadj.dxs", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarPhys py("hadj.py", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarPhys py_w("hadj.pyw", nz, ny_s, nx_s, ny, nx);

    auto xf3 = xs_c.f3, yf3 = ys_c.f3, pyf3 = py.f3;
    Kokkos::parallel_for("hadj.init3", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const double p1 = 0.37 * (k + 1) + 0.71 * (j + 1) + 1.13 * (i + 1);
            const double p2 = 0.53 * (k + 1) - 0.89 * (j + 1) + 0.41 * (i + 1);
            for (int c = 0; c < 4; ++c) {
                xf3(c, k, j, i) = Kokkos::sin(p1 * (1.0 + 0.3 * c) + 0.2 * c);
                yf3(c, k, j, i) = Kokkos::cos(p2 * (1.0 + 0.4 * c) - 0.3 * c);
            }
            for (int c = 0; c < 5; ++c)
                pyf3(c, k, j, i) = Kokkos::sin(p2 * (0.9 + 0.3 * c) + 0.25 * c);
        });
    auto xps = xs_c.ps, yps = ys_c.ps;
    Kokkos::parallel_for("hadj.initps", det3dvar::make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            xps(j, i) = Kokkos::sin(0.61 * (j + 1) + 0.97 * (i + 1));
            yps(j, i) = Kokkos::cos(0.83 * (j + 1) - 0.47 * (i + 1));
        });
    auto xs2 = xs_c.sfc, ys2 = ys_c.sfc, pys2 = py.sfc;
    Kokkos::parallel_for("hadj.initsfc", det3dvar::make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const double q1 = 0.61 * (j + 1) + 0.97 * (i + 1);
            const double q2 = 0.83 * (j + 1) - 0.47 * (i + 1);
            for (int c = 0; c < 4; ++c) {
                xs2(c, j, i)  = Kokkos::cos(q1 * (1.1 + 0.3 * c) + 0.1 * c);
                ys2(c, j, i)  = Kokkos::sin(q2 * (1.2 + 0.25 * c) - 0.2 * c);
                pys2(c, j, i) = Kokkos::sin(q2 * (1.3 + 0.2 * c) + 0.3 * c);
            }
        });

    // 1. Static B^{1/2} and U_s = K_bal B^{1/2}
    Kokkos::deep_copy(bxs.ps, xs_c.ps);   Kokkos::deep_copy(bxs.f3, xs_c.f3);   Kokkos::deep_copy(bxs.sfc, xs_c.sfc);
    Kokkos::deep_copy(btys.ps, ys_c.ps);  Kokkos::deep_copy(btys.f3, ys_c.f3);  Kokkos::deep_copy(btys.sfc, ys_c.sfc);
    det3dvar::apply_B_half_inplace(aux, grid, bxs);
    det3dvar::apply_B_half_adj_inplace(aux, grid, btys);
    res.err_B_half = std::abs(det3dvar::dot_ctrl(bxs, ys_c) - det3dvar::dot_ctrl(xs_c, btys)) /
                     std::max(1.0e-12, std::sqrt(det3dvar::dot_ctrl(bxs, bxs) * det3dvar::dot_ctrl(ys_c, ys_c)));

    det3dvar::apply_K_bal(aux, bxs, dx_s);
    Kokkos::deep_copy(py_w.f3, py.f3); Kokkos::deep_copy(py_w.sfc, py.sfc);
    det3dvar::apply_K_bal_adj(aux, py_w, btys);
    det3dvar::apply_B_half_adj_inplace(aux, grid, btys);
    const double lhs_us = det3dvar::dot_phys(dx_s, py);
    const double rhs_us = det3dvar::dot_ctrl(xs_c, btys);
    res.err_U_static = std::abs(lhs_us - rhs_us) /
                       std::max(1.0e-12, std::sqrt(det3dvar::dot_phys(dx_s, dx_s) * det3dvar::dot_phys(py, py)));

    // 2. Ensemble U_e, Hybrid U_hyb, and exact 0.0 coastal mask isolation in U_e
    if (ne >= 2) {
        det3dvar::VarEnsAux eaux;
        det3dvar::build_ens_aux(grid, state, aux, cfg, eaux);
        det3dvar::VarEnsCtrl ve("hadj.ve", ne, nz, ny_s, nx_s, ny, nx);
        det3dvar::VarEnsCtrl ve_w("hadj.vew", ne, nz, ny_s, nx_s, ny, nx);
        det3dvar::VarEnsCtrl ve_adj("hadj.vea", ne, nz, ny_s, nx_s, ny, nx);
        det3dvar::VarPhys dx_e("hadj.dxe", nz, ny_s, nx_s, ny, nx);

        auto va3 = ve.a3; auto vas = ve.asfc;
        Kokkos::parallel_for("hadj.initve3", make_policy_4d({0, 0, 0, 0}, {ne, nz, ny_s, nx_s}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                va3(e, k, j, i) = Kokkos::sin(0.29 * (e + 1) + 0.43 * (k + 1) + 0.67 * (j + 1) - 0.51 * (i + 1));
            });
        Kokkos::parallel_for("hadj.initves", make_policy_3d({0, 0, 0}, {ne, ny, nx}),
            KOKKOS_LAMBDA(int e, int j, int i) {
                vas(e, j, i) = Kokkos::cos(0.31 * (e + 1) - 0.59 * (j + 1) + 0.73 * (i + 1));
            });

        Kokkos::deep_copy(ve_w.a3, ve.a3);
        Kokkos::deep_copy(ve_w.asfc, ve.asfc);
        det3dvar::apply_L_half_inplace(eaux, grid, ve_w);
        det3dvar::apply_U_ens_from_alpha(eaux, ve_w, dx_e, 1.0, false);
        det3dvar::apply_U_ens_adj(eaux, grid, py, ve_adj);

        const double lhs_ue = det3dvar::dot_phys(dx_e, py);
        const double rhs_ue = det3dvar::dot_ens_ctrl(ve, ve_adj);
        res.err_U_ens = std::abs(lhs_ue - rhs_ue) /
                        std::max(1.0e-12, std::sqrt(det3dvar::dot_phys(dx_e, dx_e) * det3dvar::dot_phys(py, py)));

        // Hybrid U_hyb = [sqrt(1-beta) U_s, sqrt(beta) U_e]
        const double beta = (cfg.hybrid_beta > 0.0 && cfg.hybrid_beta < 1.0) ? cfg.hybrid_beta : 0.65;
        const double ws = std::sqrt(1.0 - beta);
        const double we = std::sqrt(beta);
        const double lhs_hyb = ws * lhs_us + we * lhs_ue;
        const double rhs_hyb = ws * rhs_us + we * rhs_ue;
        const double norm_h  = std::sqrt(std::max(1.0e-24,
            (1.0 - beta) * det3dvar::dot_phys(dx_s, dx_s) + beta * det3dvar::dot_phys(dx_e, dx_e)) *
            det3dvar::dot_phys(py, py));
        res.err_U_hyb = std::abs(lhs_hyb - rhs_hyb) / std::max(1.0e-12, norm_h);

        // Coastal mask isolation check in U_e: impulse strictly on land -> water cells must be exact 0.0!
        Kokkos::deep_copy(py_w.f3, 0.0);
        Kokkos::deep_copy(py_w.sfc, 0.0);
        auto lm = state.sfc.land_mask;
        auto pw_s = py_w.sfc;
        Kokkos::parallel_for("hadj.land_imp", det3dvar::make_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                if (static_cast<double>(lm(ng + j, ng + i)) > 0.5) {
                    pw_s(0, j, i) = 1.0;
                    pw_s(1, j, i) = 0.5;
                }
            });
        det3dvar::apply_U_ens_adj(eaux, grid, py_w, ve_w);
        det3dvar::apply_L_half_inplace(eaux, grid, ve_w);
        det3dvar::apply_U_ens_from_alpha(eaux, ve_w, dx_e, 1.0, false);
        double max_water_leak = 0.0;
        auto dxe_s = dx_e.sfc;
        Kokkos::parallel_reduce("hadj.coast_chk", det3dvar::make_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i, double& lmax) {
                if (static_cast<double>(lm(ng + j, ng + i)) <= 0.5) {
                    for (int c = 0; c < 4; ++c) {
                        const double v = Kokkos::abs(dxe_s(c, j, i));
                        if (v > lmax) lmax = v;
                    }
                }
            }, Kokkos::Max<double>(max_water_leak));
        res.coast_leak_U_e = max_water_leak;
    }

    // 3. Exact discrete adjoint check for H_IPW
    {
        const int n_ipw_t = 4;
        View1D<det3dvar::VarObsItem> d_ipw("hadj.ipw_o", n_ipw_t);
        View1D<double> y_ipw("hadj.ipw_y", n_ipw_t), y_ipw_f("hadj.ipw_yf", n_ipw_t);
        auto h_io = Kokkos::create_mirror_view(d_ipw);
        auto h_iy = Kokkos::create_mirror_view(y_ipw);
        for (int m = 0; m < n_ipw_t; ++m) {
            det3dvar::VarObsItem it{};
            it.type = static_cast<int>(da::ObsType::IPW);
            it.i0 = std::min(nx_s - 1, std::max(0, (nx_s * (m + 1)) / (n_ipw_t + 1)));
            it.i1 = std::min(nx_s - 1, it.i0 + 1);
            it.j0 = std::min(ny_s - 1, std::max(0, (ny_s * (m + 1)) / (n_ipw_t + 1)));
            it.j1 = std::min(ny_s - 1, it.j0 + 1);
            it.wx = 0.35; it.wy = 0.62;
            h_io(m) = it;
            h_iy(m) = std::sin(1.7 * (m + 1));
        }
        Kokkos::deep_copy(d_ipw, h_io);
        Kokkos::deep_copy(y_ipw, h_iy);
        det3dvar::apply_H(n_ipw_t, d_ipw, aux, py, y_ipw_f);
        det3dvar::apply_H_adj(n_ipw_t, d_ipw, aux, y_ipw, py_w);
        double lhs = 0.0;
        Kokkos::parallel_reduce("hadj.ipw_dot", n_ipw_t,
            KOKKOS_LAMBDA(int m, double& s) { s += y_ipw_f(m) * y_ipw(m); }, lhs);
        const double rhs = det3dvar::dot_phys(py, py_w);
        double ny2 = 0.0;
        Kokkos::parallel_reduce("hadj.ipw_ny", n_ipw_t,
            KOKKOS_LAMBDA(int m, double& s) { s += y_ipw(m) * y_ipw(m); }, ny2);
        res.err_H_ipw = std::abs(lhs - rhs) /
                        std::max(1.0e-12, std::sqrt(det3dvar::dot_phys(py, py) * ny2));
    }

    // 4. Exact discrete adjoint & finite-difference TLM check for all 4 GOES ABI channels (WV 6.2/6.9/7.3 + IR 10.3)
    {
        const int n_eff = std::min(nz, abi::kMaxLevels);
        std::vector<double> T_c(static_cast<size_t>(n_eff)), qv_c(static_cast<size_t>(n_eff));
        std::vector<double> qc_c(static_cast<size_t>(n_eff)), qi_c(static_cast<size_t>(n_eff));
        std::vector<double> pf_c(static_cast<size_t>(n_eff)), am_c(static_cast<size_t>(n_eff));
        std::vector<double> dT(static_cast<size_t>(n_eff)), dqv(static_cast<size_t>(n_eff));
        std::vector<double> dqc(static_cast<size_t>(n_eff)), dqi(static_cast<size_t>(n_eff));
        auto h_tb = ref.host_theta_bar(); auto h_pb = ref.host_pi_bar();
        auto h_rb = ref.host_rho_bar();   auto h_dz = grid.host_dz_s();
        const int gj = ng + ny / 2, gi = ng + nx / 2;
        const double cp_rd = double(phys::cp) / double(phys::Rd);
        for (int k = 0; k < n_eff; ++k) {
            const double pk = std::max(0.1, static_cast<double>(h_pb(k, gj, gi)));
            T_c[static_cast<size_t>(k)]  = static_cast<double>(h_tb(k, gj, gi)) * pk;
            pf_c[static_cast<size_t>(k)] = std::pow(pk, cp_rd);
            am_c[static_cast<size_t>(k)] = static_cast<double>(h_rb(k, gj, gi)) * static_cast<double>(h_dz(k, gj, gi));
            qv_c[static_cast<size_t>(k)] = 0.010 * std::pow(pf_c[static_cast<size_t>(k)], 2.2) + 1.0e-5;
            qc_c[static_cast<size_t>(k)] = (k >= 1 && k <= n_eff / 3) ? 1.5e-4 : 1.0e-6;
            qi_c[static_cast<size_t>(k)] = (k >= n_eff / 2 && k < (3 * n_eff) / 4) ? 8.0e-5 : 1.0e-6;
            dT[static_cast<size_t>(k)]   = 0.8 * std::sin(0.5 * (k + 1));
            dqv[static_cast<size_t>(k)]  = 2.0e-4 * std::cos(0.7 * (k + 1));
            dqc[static_cast<size_t>(k)]  = 1.0e-5 * std::sin(0.9 * (k + 1));
            dqi[static_cast<size_t>(k)]  = 8.0e-6 * std::cos(1.1 * (k + 1));
        }
        const double Ts = 290.0, dTs = 0.75, em = 0.96, zen = 32.0;

        double max_fd_err = 0.0;
        double max_adj_err = 0.0;
        for (int ch = 0; ch < abi::kNumChannels; ++ch) {
            abi::ColumnJacobian jac;
            abi::eval_column_bt_and_jacobian(ch, n_eff, T_c.data(), qv_c.data(), qc_c.data(), qi_c.data(),
                                             pf_c.data(), am_c.data(), Ts, em, zen, jac);
            const double tlm = abi::eval_column_tlm(n_eff, jac, dT.data(), dqv.data(), dqc.data(), dqi.data(), dTs);

            // Central finite-difference check across all 5 perturbed fields (T, qv, qc, qi, T_skin)
            const double eps = 1.0e-6;
            std::vector<double> Tp(n_eff), Tm(n_eff), qvp(n_eff), qvm(n_eff), qcp(n_eff), qcm(n_eff), qip(n_eff), qim(n_eff);
            for (int k = 0; k < n_eff; ++k) {
                Tp[k]  = T_c[k]  + eps * dT[k];  Tm[k]  = T_c[k]  - eps * dT[k];
                qvp[k] = qv_c[k] + eps * dqv[k]; qvm[k] = qv_c[k] - eps * dqv[k];
                qcp[k] = qc_c[k] + eps * dqc[k]; qcm[k] = qc_c[k] - eps * dqc[k];
                qip[k] = qi_c[k] + eps * dqi[k]; qim[k] = qi_c[k] - eps * dqi[k];
            }
            const double btp = abi::eval_column_bt(ch, n_eff, Tp.data(), qvp.data(), qcp.data(), qip.data(),
                                                   pf_c.data(), am_c.data(), Ts + eps * dTs, em, zen);
            const double btm = abi::eval_column_bt(ch, n_eff, Tm.data(), qvm.data(), qcm.data(), qim.data(),
                                                   pf_c.data(), am_c.data(), Ts - eps * dTs, em, zen);
            const double fd  = (btp - btm) / (2.0 * eps);
            const double fd_err = std::abs(fd - tlm) / std::max(1.0e-12, std::abs(tlm));
            max_fd_err = std::max(max_fd_err, fd_err);

            // Exact discrete column adjoint inner-product check
            const double y_a = 1.37 - 0.23 * ch;
            std::vector<double> aT(n_eff, 0.0), aqv(n_eff, 0.0), aqc(n_eff, 0.0), aqi(n_eff, 0.0);
            double aTs = 0.0;
            abi::eval_column_adj(n_eff, jac, y_a, aT.data(), aqv.data(), aqc.data(), aqi.data(), aTs);
            const double lhs_c = tlm * y_a;
            double rhs_c = aTs * dTs;
            for (int k = 0; k < n_eff; ++k) {
                rhs_c += aT[k] * dT[k] + aqv[k] * dqv[k] + aqc[k] * dqc[k] + aqi[k] * dqi[k];
            }
            const double adj_err = std::abs(lhs_c - rhs_c) / std::max(1.0e-12, std::abs(lhs_c));
            max_adj_err = std::max(max_adj_err, adj_err);
        }

        // Also test full 3D GPU grid H_BT / H_BT^T operator in det3dvar
        aux.abi_j_pi = View2D<double>("hadj.abijpi", 4, nz);
        aux.abi_j_th = View2D<double>("hadj.abijth", 4, nz);
        aux.abi_j_qv = View2D<double>("hadj.abijqv", 4, nz);
        auto h_jpi = Kokkos::create_mirror_view(aux.abi_j_pi);
        auto h_jth = Kokkos::create_mirror_view(aux.abi_j_th);
        auto h_jqv = Kokkos::create_mirror_view(aux.abi_j_qv);
        View1D<det3dvar::VarObsItem> d_abo("hadj.abo", 4);
        View1D<double> y_ab("hadj.aby", 4), y_abf("hadj.abyf", 4);
        auto h_ao = Kokkos::create_mirror_view(d_abo);
        auto h_ay = Kokkos::create_mirror_view(y_ab);
        for (int ch = 0; ch < 4; ++ch) {
            abi::ColumnJacobian jac;
            abi::eval_column_bt_and_jacobian(ch, n_eff, T_c.data(), qv_c.data(), qc_c.data(), qi_c.data(),
                                             pf_c.data(), am_c.data(), Ts, em, zen, jac);
            for (int k = 0; k < nz; ++k) {
                const double pk = (k < n_eff) ? std::max(0.1, static_cast<double>(h_pb(k, gj, gi))) : 0.1;
                const double thk = (k < n_eff) ? static_cast<double>(h_tb(k, gj, gi)) : 300.0;
                h_jpi(ch, k) = (k < n_eff) ? (jac.dT[k] * thk) : 0.0;
                h_jth(ch, k) = (k < n_eff) ? (jac.dT[k] * pk)  : 0.0;
                h_jqv(ch, k) = (k < n_eff) ? jac.dqv[k]        : 0.0;
            }
            det3dvar::VarObsItem it{};
            it.type = static_cast<int>(da::ObsType::ABI_WV62) + ch;
            it.abi_idx = ch;
            it.abi_ch  = ch;
            it.i0 = std::min(nx_s - 1, nx_s / 2);
            it.i1 = std::min(nx_s - 1, it.i0 + 1);
            it.j0 = std::min(ny_s - 1, ny_s / 2);
            it.j1 = std::min(ny_s - 1, it.j0 + 1);
            it.i_sfc = std::min(nx - 1, nx / 2);
            it.j_sfc = std::min(ny - 1, ny / 2);
            it.wx = 0.41; it.wy = 0.58;
            it.c_tskin = jac.dT_skin * 0.8;
            h_ao(ch) = it;
            h_ay(ch) = std::cos(1.1 * (ch + 1));
        }
        Kokkos::deep_copy(aux.abi_j_pi, h_jpi);
        Kokkos::deep_copy(aux.abi_j_th, h_jth);
        Kokkos::deep_copy(aux.abi_j_qv, h_jqv);
        Kokkos::deep_copy(d_abo, h_ao);
        Kokkos::deep_copy(y_ab, h_ay);
        det3dvar::apply_H(4, d_abo, aux, py, y_abf);
        det3dvar::apply_H_adj(4, d_abo, aux, y_ab, py_w);
        double lhs_g = 0.0, ny2_g = 0.0;
        Kokkos::parallel_reduce("hadj.abi_dot", 4,
            KOKKOS_LAMBDA(int m, double& s) { s += y_abf(m) * y_ab(m); }, lhs_g);
        Kokkos::parallel_reduce("hadj.abi_ny", 4,
            KOKKOS_LAMBDA(int m, double& s) { s += y_ab(m) * y_ab(m); }, ny2_g);
        const double rhs_g = det3dvar::dot_phys(py, py_w);
        const double grid_adj_err = std::abs(lhs_g - rhs_g) /
                                    std::max(1.0e-12, std::sqrt(det3dvar::dot_phys(py, py) * ny2_g));

        res.err_H_bt        = std::max(max_adj_err, grid_adj_err);
        res.err_H_bt_fd_tlm = max_fd_err;
    }

    return res;
}

bool save_varbc_state(const std::string& path, const VarBCState& varbc) {
    if (path.empty()) return false;
    const std::string tmp_path = path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
    if (!ofs.is_open()) return false;

    ofs << std::setprecision(17);
    ofs << "{\n";
    ofs << "  \"format\": \"echo_varbc_v1\",\n";
    ofs << "  \"enabled\": " << (varbc.enabled ? "true" : "false") << ",\n";
    ofs << "  \"num_channels\": " << VarBCState::kNumChannels << ",\n";
    ofs << "  \"num_predictors\": " << VarBCState::kNumPredictors << ",\n";
    ofs << "  \"beta\": [\n";
    for (int c = 0; c < VarBCState::kNumChannels; ++c) {
        ofs << "    [";
        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
            const double v = std::isfinite(varbc.beta[c][p]) ? varbc.beta[c][p] : 0.0;
            ofs << v << ((p + 1 < VarBCState::kNumPredictors) ? ", " : "");
        }
        ofs << "]" << ((c + 1 < VarBCState::kNumChannels) ? ",\n" : "\n");
    }
    ofs << "  ],\n";
    ofs << "  \"bg_std\": [\n";
    for (int c = 0; c < VarBCState::kNumChannels; ++c) {
        ofs << "    [";
        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
            const double v = (std::isfinite(varbc.bg_std[c][p]) && varbc.bg_std[c][p] >= 0.0)
                                 ? varbc.bg_std[c][p] : 0.5;
            ofs << v << ((p + 1 < VarBCState::kNumPredictors) ? ", " : "");
        }
        ofs << "]" << ((c + 1 < VarBCState::kNumChannels) ? ",\n" : "\n");
    }
    ofs << "  ],\n";
    ofs << "  \"num_mw_channels\": " << VarBCState::kNumMwChannels << ",\n";
    ofs << "  \"mw_beta\": [\n";
    for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
        ofs << "    [";
        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
            const double v = std::isfinite(varbc.mw_beta[c][p]) ? varbc.mw_beta[c][p] : 0.0;
            ofs << v << ((p + 1 < VarBCState::kNumPredictors) ? ", " : "");
        }
        ofs << "]" << ((c + 1 < VarBCState::kNumMwChannels) ? ",\n" : "\n");
    }
    ofs << "  ],\n";
    ofs << "  \"mw_bg_std\": [\n";
    for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
        ofs << "    [";
        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
            const double v = (std::isfinite(varbc.mw_bg_std[c][p]) && varbc.mw_bg_std[c][p] >= 0.0)
                                 ? varbc.mw_bg_std[c][p] : 0.75;
            ofs << v << ((p + 1 < VarBCState::kNumPredictors) ? ", " : "");
        }
        ofs << "]" << ((c + 1 < VarBCState::kNumMwChannels) ? ",\n" : "\n");
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.flush();
    const bool ok_write = ofs.good();
    ofs.close();
    if (!ok_write || !ofs) {
        std::remove(tmp_path.c_str());
        return false;
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

bool load_varbc_state(const std::string& path, VarBCState& varbc) {
    if (path.empty()) return false;
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;

    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();
    if (text.empty()) return false;

    auto skip_ws = [&](size_t& pos) {
        while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
    };
    auto find_key_value = [&](const char* key, size_t& pos_out) -> bool {
        const std::string needle = std::string("\"") + key + "\"";
        const size_t kpos = text.find(needle);
        if (kpos == std::string::npos) return false;
        size_t p = kpos + needle.size();
        skip_ws(p);
        if (p >= text.size() || text[p] != ':') return false;
        ++p;
        skip_ws(p);
        pos_out = p;
        return true;
    };
    auto parse_matrix = [&](const char* key, int n_rows, double* out_flat,
                            bool require_nonneg) -> bool {
        size_t p = 0;
        if (!find_key_value(key, p)) return false;
        if (p >= text.size() || text[p] != '[') return false;
        ++p;
        for (int c = 0; c < n_rows; ++c) {
            skip_ws(p);
            if (p >= text.size() || text[p] != '[') return false;
            ++p;
            for (int k = 0; k < VarBCState::kNumPredictors; ++k) {
                skip_ws(p);
                if (p >= text.size()) return false;
                char* endp = nullptr;
                const double val = std::strtod(text.c_str() + p, &endp);
                if (endp == text.c_str() + p || !std::isfinite(val)) return false;
                if (require_nonneg && val < 0.0) return false;
                out_flat[c * VarBCState::kNumPredictors + k] = val;
                p = static_cast<size_t>(endp - text.c_str());
                skip_ws(p);
                if (k + 1 < VarBCState::kNumPredictors) {
                    if (p >= text.size() || text[p] != ',') return false;
                    ++p;
                }
            }
            skip_ws(p);
            if (p >= text.size() || text[p] != ']') return false;
            ++p;
            skip_ws(p);
            if (c + 1 < n_rows) {
                if (p >= text.size() || text[p] != ',') return false;
                ++p;
            }
        }
        skip_ws(p);
        return (p < text.size() && text[p] == ']');
    };

    VarBCState tmp{};
    tmp.enabled = varbc.enabled;
    size_t pos_en = 0;
    if (find_key_value("enabled", pos_en)) {
        if (text.compare(pos_en, 4, "true") == 0) {
            tmp.enabled = true;
        } else if (text.compare(pos_en, 5, "false") == 0) {
            tmp.enabled = false;
        } else {
            return false;
        }
    }
    if (!parse_matrix("beta", VarBCState::kNumChannels, &tmp.beta[0][0], false)) return false;
    if (!parse_matrix("bg_std", VarBCState::kNumChannels, &tmp.bg_std[0][0], true)) return false;
    // Optional MW VarBC fields (100% backward-compatible with v1 ABI-only JSON sidecars)
    size_t pos_mw = 0;
    if (find_key_value("mw_beta", pos_mw)) {
        if (!parse_matrix("mw_beta", VarBCState::kNumMwChannels, &tmp.mw_beta[0][0], false)) return false;
    }
    if (find_key_value("mw_bg_std", pos_mw)) {
        if (!parse_matrix("mw_bg_std", VarBCState::kNumMwChannels, &tmp.mw_bg_std[0][0], true)) return false;
    }

    varbc = tmp;
    return true;
}

double compute_domain_cloud_fraction(const Grid& grid,
                                     const ReferenceState& ref,
                                     const State& state,
                                     double lwp_iwp_thresh_kgm2) {
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int n_cols = ny * nx;
    if (nz <= 0 || n_cols <= 0) return 0.0;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const bool has_2cat = state.has_p3_2cat();

    auto dz_s   = grid.dz_s;
    auto rhobar = ref.rho_bar;
    auto qc     = state.qc;
    auto qi     = state.qi;
    auto qi2    = state.qi2;
    auto qr     = state.qr;
    const double thresh = std::max(0.0, lwp_iwp_thresh_kgm2);

    int n_cloudy = 0;
    Kokkos::parallel_reduce(
        "io.domain_cloud_frac",
        det3dvar::make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i, int& l_cld) {
            const int gj = ng + j, gi = ng + i;
            double path = 0.0;
            for (int k = 0; k < nz; ++k) {
                double q_e = 0.0;
                for (int e = 0; e < ne; ++e) {
                    q_e += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(e, k, gj, gi))));
                    q_e += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(e, k, gj, gi))));
                    if (has_2cat) {
                        q_e += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(e, k, gj, gi))));
                    }
                    q_e += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qr(e, k, gj, gi))));
                }
                const double am = static_cast<double>(rhobar(k, gj, gi)) * static_cast<double>(dz_s(k, gj, gi));
                path += (q_e * inv_ne) * am;
                if (path >= thresh) {
                    l_cld += 1;
                    return;
                }
            }
        },
        n_cloudy);
    return static_cast<double>(n_cloudy) / static_cast<double>(n_cols);
}

ColdVarBCSpinupDecision configure_cold_varbc_spinup(bool warm_started,
                                                    bool varbc_loaded,
                                                    size_t lidx,
                                                    double leg_duration_min,
                                                    double domain_cloud_frac,
                                                    bool abi_varbc_started,
                                                    bool mw_varbc_started,
                                                    VarBCState& varbc_state,
                                                    Balanced3DVarConfig& vcfg) {
    ColdVarBCSpinupDecision dec{};
    dec.active = (!warm_started && !varbc_loaded && lidx <= 3);
    if (!dec.active) {
        dec.cycle_std_scale = vcfg.varbc_cycle_std_scale;
        return dec;
    }
    dec.defer_abi = (lidx == 0 && leg_duration_min <= 0.0 && domain_cloud_frac < 0.01);
    const bool abi_first = (!abi_varbc_started && !dec.defer_abi);
    const bool mw_first  = (!mw_varbc_started);
    dec.cycle_std_scale = (abi_first || mw_first) ? 1.0 : 0.50;
    vcfg.varbc_cycle_std_scale = dec.cycle_std_scale;
    const double abi_mult = dec.defer_abi ? 0.0 : (abi_first ? 1.0 : (0.50 / dec.cycle_std_scale));
    const double mw_mult  = mw_first ? 1.0 : (0.50 / dec.cycle_std_scale);
    for (int c = 0; c < VarBCState::kNumChannels; ++c) {
        varbc_state.bg_std[c][0] = 3.5 * abi_mult;
        varbc_state.bg_std[c][1] = 1.0 * abi_mult;
        varbc_state.bg_std[c][2] = 1.0 * abi_mult;
        varbc_state.bg_std[c][3] = 1.0 * abi_mult;
    }
    for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
        varbc_state.mw_bg_std[c][0] = 3.5 * mw_mult;
        varbc_state.mw_bg_std[c][1] = 1.0 * mw_mult;
        varbc_state.mw_bg_std[c][2] = 1.0 * mw_mult;
        varbc_state.mw_bg_std[c][3] = 1.0 * mw_mult;
    }
    return dec;
}

void restore_default_varbc_bg_std(VarBCState& varbc_state) {
    for (int c = 0; c < VarBCState::kNumChannels; ++c) {
        varbc_state.bg_std[c][0] = 1.0;
        varbc_state.bg_std[c][1] = 0.5;
        varbc_state.bg_std[c][2] = 0.5;
        varbc_state.bg_std[c][3] = 0.5;
    }
    for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
        varbc_state.mw_bg_std[c][0] = 1.5;
        varbc_state.mw_bg_std[c][1] = 0.5;
        varbc_state.mw_bg_std[c][2] = 0.5;
        varbc_state.mw_bg_std[c][3] = 0.75;
    }
}

void couple_soil_to_da_increment(const Grid& grid,
                                 const ReferenceState& ref,
                                 const View4D<Real>& dth0_4d,
                                 State& state,
                                 double weight) {
    if (weight <= 0.0) return;
    const int ne = grid.cfg.n_ens;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const Real w_r = static_cast<Real>(weight);

    auto pip   = state.pi_p;
    auto pib   = ref.pi_bar;
    auto land  = state.sfc.land_mask;
    auto swe   = state.sfc.snow_swe;
    auto tsoil  = state.sfc.t_soil;
    auto tskin  = state.sfc.t_skin;
    auto tveg   = state.sfc.t_veg;
    auto tsnow0 = state.sfc.t_snow0;
    auto tsnow1 = state.sfc.t_snow1;

    Kokkos::parallel_for(
        "io.couple_soil_da",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), land(j, i)));
            if (f_land <= Real(0.01)) return;
            const Real pi0 = Kokkos::max(Real(0.2), pib(0, j, i) + pip(e, 0, j, i));
            const Real dT0_tot = Kokkos::max(Real(-8.0), Kokkos::min(Real(8.0), dth0_4d(e, 0, j, i) * pi0));
            const Real dT0 = w_r * dT0_tot;
            if (dT0 == Real(0.0)) return;
            const bool has_snow = (swe(e, j, i) > Real(1.0));
            const Real soil_cap = has_snow ? Real(273.15) : Real(340.0);
            const Real skin_cap = (f_land > Real(0.99)) ? soil_cap : Real(340.0);
            const Real t0_old = tsoil(e, 0, j, i);
            const Real dts_da = Real(0.75) * dT0;
            const Real t0_new = Kokkos::max(Real(200.0), Kokkos::min(soil_cap, t0_old + dts_da));
            const Real t1_new = Kokkos::max(Real(200.0), Kokkos::min(Real(340.0), tsoil(e, 1, j, i) + Real(0.35) * dT0));
            tsoil(e, 0, j, i) = t0_new;
            tsoil(e, 1, j, i) = t1_new;
            tskin(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(skin_cap, tskin(e, j, i) + f_land * dts_da));
            if (has_snow) {
                if (tsnow0(e, j, i) > Real(150.0)) {
                    tsnow0(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(Real(273.15), tsnow0(e, j, i) + dts_da));
                }
                if (tsnow1(e, j, i) > Real(150.0)) {
                    tsnow1(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(Real(273.15), tsnow1(e, j, i) + Real(0.5) * dts_da));
                }
            }
            if (tveg(e, j, i) > Real(150.0)) {
                tveg(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(Real(340.0), tveg(e, j, i) + dts_da));
            }
        });
}

void couple_soil_from_bg_thp0(const Grid& grid,
                              const ReferenceState& ref,
                              const View3D<Real>& bg_thp0,
                              State& state,
                              double weight) {
    if (weight <= 0.0) return;
    const int ne = grid.cfg.n_ens;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const Real w_r = static_cast<Real>(weight);

    auto thp    = state.theta_p;
    auto pip    = state.pi_p;
    auto pib    = ref.pi_bar;
    auto land   = state.sfc.land_mask;
    auto swe    = state.sfc.snow_swe;
    auto tsoil  = state.sfc.t_soil;
    auto tskin  = state.sfc.t_skin;
    auto tveg   = state.sfc.t_veg;
    auto tsnow0 = state.sfc.t_snow0;
    auto tsnow1 = state.sfc.t_snow1;

    Kokkos::parallel_for(
        "io.couple_soil_da_bg0",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), land(j, i)));
            if (f_land <= Real(0.01)) return;
            const Real pi0 = Kokkos::max(Real(0.2), pib(0, j, i) + pip(e, 0, j, i));
            const Real dT0_tot = Kokkos::max(Real(-8.0), Kokkos::min(Real(8.0), (thp(e, 0, j, i) - bg_thp0(e, j, i)) * pi0));
            const Real dT0 = w_r * dT0_tot;
            if (dT0 == Real(0.0)) return;
            const bool has_snow = (swe(e, j, i) > Real(1.0));
            const Real soil_cap = has_snow ? Real(273.15) : Real(340.0);
            const Real skin_cap = (f_land > Real(0.99)) ? soil_cap : Real(340.0);
            const Real t0_old = tsoil(e, 0, j, i);
            const Real dts_da = Real(0.75) * dT0;
            const Real t0_new = Kokkos::max(Real(200.0), Kokkos::min(soil_cap, t0_old + dts_da));
            const Real t1_new = Kokkos::max(Real(200.0), Kokkos::min(Real(340.0), tsoil(e, 1, j, i) + Real(0.35) * dT0));
            tsoil(e, 0, j, i) = t0_new;
            tsoil(e, 1, j, i) = t1_new;
            tskin(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(skin_cap, tskin(e, j, i) + f_land * dts_da));
            if (has_snow) {
                if (tsnow0(e, j, i) > Real(150.0)) {
                    tsnow0(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(Real(273.15), tsnow0(e, j, i) + dts_da));
                }
                if (tsnow1(e, j, i) > Real(150.0)) {
                    tsnow1(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(Real(273.15), tsnow1(e, j, i) + Real(0.5) * dts_da));
                }
            }
            if (tveg(e, j, i) > Real(150.0)) {
                tveg(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(Real(340.0), tveg(e, j, i) + dts_da));
            }
        });
}


}  // namespace echo::io
