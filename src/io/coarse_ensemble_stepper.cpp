#include "io/dual_res_envar.hpp"

namespace echo::da {

void CoarseEnsembleStepper::init_from_coarse_background(const DualResEnVarOp& op,
                                 const DualResFieldSet& bg_coarse,
                                 const CoarseStepperConfig& scfg) {
    scfg_  = scfg;
    nx_c_  = op.nx_c();
    ny_c_  = op.ny_c();
    nz_    = op.nz();
    n_ens_ = std::max(2, scfg.n_ens);
    dx_c_  = op.dx_c();
    dy_c_  = op.dy_c();

    const int ne = n_ens_, nz = nz_, nyc = ny_c_, nxc = nx_c_;
    pert_3d_   = View4D<StorageReal>("dualres.step_p3d", ne * kNumVars3D, nz, nyc, nxc);
    pert_psfc_ = View3D<StorageReal>("dualres.step_pps", ne, nyc, nxc);
    bg_u_      = View3D<Real>("dualres.step_bgu", nz, nyc, nxc);
    bg_v_      = View3D<Real>("dualres.step_bgv", nz, nyc, nxc);

    auto bf3 = bg_coarse.f3d;
    auto bps = bg_coarse.psfc;
    auto bgu = bg_u_;
    auto bgv = bg_v_;
    Kokkos::parallel_for(
        "dualres.step_copy_bg_uv",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int j, int i) {
            bgu(k, j, i) = static_cast<Real>(bf3(kVarU, k, j, i));
            bgv(k, j, i) = static_cast<Real>(bf3(kVarV, k, j, i));
        });

    // Lean 1-member scratch: 1x FP64 localization buffer + 2x FP32 displacement slabs (~293 MiB @ 640x512x60)
    View3D<double> loc_buf("dualres.step_loc", nz, nyc, nxc);
    View3D<Real> dx_fld("dualres.step_dx", nz, nyc, nxc);
    View3D<Real> dy_fld("dualres.step_dy", nz, nyc, nxc);

    const uint64_t seed = scfg.rng_seed;
    const double inv_dxc = 1.0 / std::max(1.0, dx_c_);
    const double inv_dyc = 1.0 / std::max(1.0, dy_c_);
    const double pos_std = scfg.pos_shift_std_m;
    const double sT = scfg.amp_T_std_k;
    const double sQ = scfg.amp_qv_std;
    const double sU = scfg.amp_uv_std_ms;
    const double sP = scfg.amp_psfc_std_pa;

    // Vertical Clausius-Clapeyron qsat(k)/qsat(0) taper for additive qv spread
    // so upper-tropospheric qv prior std scales physically with saturation specific humidity
    // (eliminates 342x ABI B08 prior covariance explosion while preserving boundary-layer spread).
    View1D<double> qv_z_scale("dualres.step_qv_z_scale", nz);
    {
        auto h_qz = Kokkos::create_mirror_view(qv_z_scale);
        auto h_zl = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, op.z_levels());
        auto h_bf = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, bg_coarse.f3d);
        auto h_bp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, bg_coarse.psfc);
        const int jc_ref = nyc / 2;
        const int ic_ref = nxc / 2;
        const double t0_probe = h_bf(kVarT, 0, jc_ref, ic_ref);
        const bool has_total_T = (std::isfinite(t0_probe) && t0_probe > 150.0 && t0_probe < 360.0);
        const double ps_probe = h_bp(jc_ref, ic_ref);
        const double p_sfc_ref = (std::isfinite(ps_probe) && ps_probe > 10000.0 && ps_probe < 120000.0)
                                     ? ps_probe : 101325.0;
        const double g_over_rd = double(phys::g) / double(phys::Rd);

        auto eval_qsat = [](double T_k, double p_pa) {
            const double tc = std::max(180.0, std::min(340.0, T_k));
            const double pc = std::max(500.0, p_pa);
            const double es = 610.94 * std::exp(17.625 * (tc - 273.15) / std::max(30.0, tc - 30.11));
            return std::max(1.0e-7, 0.622 * es / std::max(100.0, pc - es));
        };

        std::vector<double> T_prof(static_cast<size_t>(nz), 288.15);
        std::vector<double> p_prof(static_cast<size_t>(nz), p_sfc_ref);
        for (int k = 0; k < nz; ++k) {
            const double zk = std::max(0.0, (k < h_zl.extent_int(0)) ? h_zl(k) : (500.0 * k));
            if (has_total_T) {
                const double tk = h_bf(kVarT, k, jc_ref, ic_ref);
                T_prof[static_cast<size_t>(k)] = std::isfinite(tk) ? std::max(180.0, std::min(340.0, tk)) : 250.0;
                if (k == 0) {
                    p_prof[0] = p_sfc_ref * std::exp(-g_over_rd * zk / T_prof[0]);
                } else {
                    const double z_prev = std::max(0.0, (k - 1 < h_zl.extent_int(0)) ? h_zl(k - 1) : (500.0 * (k - 1)));
                    const double dz_k   = std::max(0.0, zk - z_prev);
                    const double t_mid  = 0.5 * (T_prof[static_cast<size_t>(k - 1)] + T_prof[static_cast<size_t>(k)]);
                    p_prof[static_cast<size_t>(k)] = p_prof[static_cast<size_t>(k - 1)] * std::exp(-g_over_rd * dz_k / t_mid);
                }
            } else {
                // US Standard Atmosphere hydrostatic profile from physical height z_k
                constexpr double z_trop = 11000.0;
                constexpr double T0_std = 288.15;
                constexpr double gamma  = 0.0065;
                constexpr double T_trop = 216.65;
                constexpr double p_trop = 22632.06;
                if (zk <= z_trop) {
                    const double tk = T0_std - gamma * zk;
                    T_prof[static_cast<size_t>(k)] = tk;
                    p_prof[static_cast<size_t>(k)] = 101325.0 * std::pow(tk / T0_std, g_over_rd / gamma);
                } else {
                    T_prof[static_cast<size_t>(k)] = T_trop;
                    p_prof[static_cast<size_t>(k)] = p_trop * std::exp(-g_over_rd * (zk - z_trop) / T_trop);
                }
            }
        }
        const double qs0 = eval_qsat(T_prof[0], p_prof[0]);
        double prev_scale = 1.0;
        for (int k = 0; k < nz; ++k) {
            const double frac = eval_qsat(T_prof[static_cast<size_t>(k)], p_prof[static_cast<size_t>(k)]) /
                                std::max(1.0e-7, qs0);
            // Enforce monotonic non-increasing stratospheric taper so 1/p above tropopause never rebounds
            const double sc = std::max(0.0, std::min(prev_scale, std::min(1.0, frac)));
            h_qz(k) = sc;
            prev_scale = sc;
        }
        Kokkos::deep_copy(qv_z_scale, h_qz);
    }

    auto p3d = pert_3d_;
    auto pps = pert_psfc_;

    for (int m = 0; m < ne; ++m) {
        const int b = m * kNumVars3D;
        const double gx_m = detail::hash_randn(seed, m, 0, 0, 0, 11) * pos_std;
        const double gy_m = detail::hash_randn(seed, m, 0, 0, 0, 23) * pos_std;

        // Smooth dx field -> dx_fld (FP32)
        Kokkos::parallel_for(
            "dualres.step_rng_dx",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                loc_buf(k, j, i) = detail::hash_randn(seed, m, k, j, i, 101);
            });
        op.apply_L_half_1m_inplace(loc_buf);
        Kokkos::parallel_for(
            "dualres.step_save_dx",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) { dx_fld(k, j, i) = static_cast<Real>(loc_buf(k, j, i)); });

        // Smooth dy field -> dy_fld (FP32)
        Kokkos::parallel_for(
            "dualres.step_rng_dy",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                loc_buf(k, j, i) = detail::hash_randn(seed, m, k, j, i, 202);
            });
        op.apply_L_half_1m_inplace(loc_buf);
        Kokkos::parallel_for(
            "dualres.step_save_dy",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) { dy_fld(k, j, i) = static_cast<Real>(loc_buf(k, j, i)); });

        // NCH-A3b: Independent smooth additive fields (separate hash salts) for dT, dQv, dU, dV, dPsfc,
        // leaving genuine front/jet cross-variable covariance solely to the shared phase warp (dx, dy).
        // Pass 1: warp + independent dT additive field (salt 303)
        Kokkos::parallel_for(
            "dualres.step_rng_add_T",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                loc_buf(k, j, i) = detail::hash_randn(seed, m, k, j, i, 303);
            });
        op.apply_L_half_1m_inplace(loc_buf);

        Kokkos::parallel_for(
            "dualres.step_warp_3d",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const double dx_v = static_cast<double>(dx_fld(k, j, i));
                const double dy_v = static_cast<double>(dy_fld(k, j, i));
                const double shift_x = (0.75 * gx_m + 0.35 * pos_std * dx_v) * inv_dxc;
                const double shift_y = (0.75 * gy_m + 0.35 * pos_std * dy_v) * inv_dyc;
                const double xs = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nxc - 1), static_cast<double>(i) + shift_x));
                const double ys = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nyc - 1), static_cast<double>(j) + shift_y));
                const int i0 = Kokkos::min(nxc - 1, static_cast<int>(Kokkos::floor(xs)));
                const int j0 = Kokkos::min(nyc - 1, static_cast<int>(Kokkos::floor(ys)));
                const int i1 = Kokkos::min(nxc - 1, i0 + 1);
                const int j1 = Kokkos::min(nyc - 1, j0 + 1);
                const double wx = xs - static_cast<double>(i0);
                const double wy = ys - static_cast<double>(j0);

                const double dT = (detail::sample_bilin_4d(bf3, kVarT,  k, j0, j1, i0, i1, wy, wx) - bf3(kVarT,  k, j, i)) + sT * loc_buf(k, j, i);
                const double dQ = (detail::sample_bilin_4d(bf3, kVarQv, k, j0, j1, i0, i1, wy, wx) - bf3(kVarQv, k, j, i));
                const double dU = (detail::sample_bilin_4d(bf3, kVarU,  k, j0, j1, i0, i1, wy, wx) - bf3(kVarU,  k, j, i));
                const double dV = (detail::sample_bilin_4d(bf3, kVarV,  k, j0, j1, i0, i1, wy, wx) - bf3(kVarV,  k, j, i));

                p3d(b + kVarT,  k, j, i) = StorageReal(static_cast<float>(dT));
                p3d(b + kVarQv, k, j, i) = StorageReal(static_cast<float>(dQ));
                p3d(b + kVarU,  k, j, i) = StorageReal(static_cast<float>(dU));
                p3d(b + kVarV,  k, j, i) = StorageReal(static_cast<float>(dV));
            });

        // Pass 2: independent dQv additive field (salt 404)
        Kokkos::parallel_for(
            "dualres.step_rng_add_Qv",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                loc_buf(k, j, i) = detail::hash_randn(seed, m, k, j, i, 404);
            });
        op.apply_L_half_1m_inplace(loc_buf);
        Kokkos::parallel_for(
            "dualres.step_add_Qv",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const double cur = static_cast<double>(static_cast<float>(p3d(b + kVarQv, k, j, i)));
                p3d(b + kVarQv, k, j, i) = StorageReal(static_cast<float>(cur + (sQ * qv_z_scale(k)) * loc_buf(k, j, i)));
            });

        // Pass 3: independent dU additive field (salt 505)
        Kokkos::parallel_for(
            "dualres.step_rng_add_U",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                loc_buf(k, j, i) = detail::hash_randn(seed, m, k, j, i, 505);
            });
        op.apply_L_half_1m_inplace(loc_buf);
        Kokkos::parallel_for(
            "dualres.step_add_U",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const double cur = static_cast<double>(static_cast<float>(p3d(b + kVarU, k, j, i)));
                p3d(b + kVarU, k, j, i) = StorageReal(static_cast<float>(cur + sU * loc_buf(k, j, i)));
            });

        // Pass 4: independent dV additive field (salt 606)
        Kokkos::parallel_for(
            "dualres.step_rng_add_V",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                loc_buf(k, j, i) = detail::hash_randn(seed, m, k, j, i, 606);
            });
        op.apply_L_half_1m_inplace(loc_buf);
        Kokkos::parallel_for(
            "dualres.step_add_V",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const double cur = static_cast<double>(static_cast<float>(p3d(b + kVarV, k, j, i)));
                p3d(b + kVarV, k, j, i) = StorageReal(static_cast<float>(cur + sU * loc_buf(k, j, i)));
            });

        // Pass 5: independent 2D dPsfc additive field (salt 707, k=0 slice only)
        Kokkos::parallel_for(
            "dualres.step_rng_add_Psfc",
            detail::make_dualres_policy_2d(nyc, nxc),
            KOKKOS_LAMBDA(int j, int i) {
                loc_buf(0, j, i) = detail::hash_randn(seed, m, 0, j, i, 707);
            });
        op.apply_L_half_2d_slice0_inplace(loc_buf);

        Kokkos::parallel_for(
            "dualres.step_warp_psfc",
            detail::make_dualres_policy_2d(nyc, nxc),
            KOKKOS_LAMBDA(int j, int i) {
                const double dx_v = static_cast<double>(dx_fld(0, j, i));
                const double dy_v = static_cast<double>(dy_fld(0, j, i));
                const double shift_x = (0.75 * gx_m + 0.35 * pos_std * dx_v) * inv_dxc;
                const double shift_y = (0.75 * gy_m + 0.35 * pos_std * dy_v) * inv_dyc;
                const double xs = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nxc - 1), static_cast<double>(i) + shift_x));
                const double ys = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nyc - 1), static_cast<double>(j) + shift_y));
                const int i0 = Kokkos::min(nxc - 1, static_cast<int>(Kokkos::floor(xs)));
                const int j0 = Kokkos::min(nyc - 1, static_cast<int>(Kokkos::floor(ys)));
                const int i1 = Kokkos::min(nxc - 1, i0 + 1);
                const int j1 = Kokkos::min(nyc - 1, j0 + 1);
                const double wx = xs - static_cast<double>(i0);
                const double wy = ys - static_cast<double>(j0);
                const double vp = (1.0 - wy) * ((1.0 - wx) * bps(j0, i0) + wx * bps(j0, i1)) +
                                  wy * ((1.0 - wx) * bps(j1, i0) + wx * bps(j1, i1));
                pps(m, j, i) = StorageReal(static_cast<float>((vp - bps(j, i)) + sP * loc_buf(0, j, i)));
            });
    }

    recenter_inplace_();
    record_initial_rms_();
}

void CoarseEnsembleStepper::refresh_bg_winds(const Grid& grid, const State& state) {
    if (bg_u_.size() == 0 || bg_v_.size() == 0) return;
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
    const int ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne_s = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    if (nz != grid.cfg.nz || ny <= 0 || nx <= 0 || nyc <= 0 || nxc <= 0) return;
    const double inv_ne = 1.0 / static_cast<double>(ne_s);
    auto u   = state.u;
    auto v   = state.v;
    auto bgu = bg_u_;
    auto bgv = bg_v_;
    Kokkos::parallel_for(
        "dualres.step_refresh_bg_uv",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int jc, int ic) {
            const int gj = ng + Kokkos::min(ny - 1, (jc * ny) / nyc);
            const int gi = ng + Kokkos::min(nx - 1, (ic * nx) / nxc);
            double um = 0.0, vm = 0.0;
            for (int e = 0; e < ne_s; ++e) {
                um += 0.5 * static_cast<double>(u(e, k, gj, gi) + u(e, k, gj, gi + 1));
                vm += 0.5 * static_cast<double>(v(e, k, gj, gi) + v(e, k, gj + 1, gi));
            }
            bgu(k, jc, ic) = static_cast<Real>(um * inv_ne);
            bgv(k, jc, ic) = static_cast<Real>(vm * inv_ne);
        });
}

void CoarseEnsembleStepper::refresh_bg_winds(const DualResFieldSet& bg_coarse) {
    if (bg_u_.size() == 0 || bg_v_.size() == 0) return;
    if (bg_coarse.f3d.extent_int(1) != nz_ ||
        bg_coarse.f3d.extent_int(2) != ny_c_ ||
        bg_coarse.f3d.extent_int(3) != nx_c_) {
        return;
    }
    auto bf3 = bg_coarse.f3d;
    auto bgu = bg_u_;
    auto bgv = bg_v_;
    Kokkos::parallel_for(
        "dualres.step_refresh_bg_uv_c",
        detail::make_dualres_policy_3d(nz_, ny_c_, nx_c_),
        KOKKOS_LAMBDA(int k, int j, int i) {
            bgu(k, j, i) = static_cast<Real>(bf3(kVarU, k, j, i));
            bgv(k, j, i) = static_cast<Real>(bf3(kVarV, k, j, i));
        });
}

void CoarseEnsembleStepper::step(double dt_s) {
    if (n_ens_ < 2 || dt_s <= 0.0 || pert_3d_.size() == 0) return;
    if (static_cast<int>(init_rms_3d_.size()) != kNumVars3D * nz_) {
        record_initial_rms_();
    }
    const int ne = n_ens_, nz = nz_, nyc = ny_c_, nxc = nx_c_;
    const double inv_dxc = 1.0 / std::max(1.0, dx_c_);
    const double inv_dyc = 1.0 / std::max(1.0, dy_c_);
    const int n_sub = std::max(1, static_cast<int>(std::ceil(dt_s / 900.0)));
    const double dt_sub = dt_s / static_cast<double>(n_sub);
    const double damp_sub = (scfg_.relax_tau_s > 0.0) ? std::exp(-dt_sub / scfg_.relax_tau_s) : 1.0;

    View3D<Real> tmp3("dualres.step_tmp3", nz, nyc, nxc);
    View2D<Real> tmp2("dualres.step_tmp2", nyc, nxc);
    auto bgu = bg_u_;
    auto bgv = bg_v_;
    auto p3d = pert_3d_;
    auto pps = pert_psfc_;

    for (int m = 0; m < ne; ++m) {
        for (int c = 0; c < kNumVars3D; ++c) {
            const int slot = m * kNumVars3D + c;
            for (int sub = 0; sub < n_sub; ++sub) {
                Kokkos::parallel_for(
                    "dualres.step_adv_1m_1v",
                    detail::make_dualres_policy_3d(nz, nyc, nxc),
                    KOKKOS_LAMBDA(int k, int j, int i) {
                        const double xd = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nxc - 1),
                            static_cast<double>(i) - static_cast<double>(bgu(k, j, i)) * dt_sub * inv_dxc));
                        const double yd = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nyc - 1),
                            static_cast<double>(j) - static_cast<double>(bgv(k, j, i)) * dt_sub * inv_dyc));
                        const int i0 = Kokkos::min(nxc - 1, static_cast<int>(Kokkos::floor(xd)));
                        const int j0 = Kokkos::min(nyc - 1, static_cast<int>(Kokkos::floor(yd)));
                        const int i1 = Kokkos::min(nxc - 1, i0 + 1);
                        const int j1 = Kokkos::min(nyc - 1, j0 + 1);
                        const double wx = xd - static_cast<double>(i0);
                        const double wy = yd - static_cast<double>(j0);
                        const double v00 = static_cast<double>(static_cast<float>(p3d(slot, k, j0, i0)));
                        const double v01 = static_cast<double>(static_cast<float>(p3d(slot, k, j0, i1)));
                        const double v10 = static_cast<double>(static_cast<float>(p3d(slot, k, j1, i0)));
                        const double v11 = static_cast<double>(static_cast<float>(p3d(slot, k, j1, i1)));
                        const double val = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) +
                                           wy * ((1.0 - wx) * v10 + wx * v11);
                        tmp3(k, j, i) = static_cast<Real>(damp_sub * val);
                    });
                Kokkos::parallel_for(
                    "dualres.step_store_1m_1v",
                    detail::make_dualres_policy_3d(nz, nyc, nxc),
                    KOKKOS_LAMBDA(int k, int j, int i) {
                        p3d(slot, k, j, i) = StorageReal(tmp3(k, j, i));
                    });
            }
        }

        for (int sub = 0; sub < n_sub; ++sub) {
            Kokkos::parallel_for(
                "dualres.step_adv_1m_psfc",
                detail::make_dualres_policy_2d(nyc, nxc),
                KOKKOS_LAMBDA(int j, int i) {
                    const double xd = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nxc - 1),
                        static_cast<double>(i) - static_cast<double>(bgu(0, j, i)) * dt_sub * inv_dxc));
                    const double yd = Kokkos::max(0.0, Kokkos::min(static_cast<double>(nyc - 1),
                        static_cast<double>(j) - static_cast<double>(bgv(0, j, i)) * dt_sub * inv_dyc));
                    const int i0 = Kokkos::min(nxc - 1, static_cast<int>(Kokkos::floor(xd)));
                    const int j0 = Kokkos::min(nyc - 1, static_cast<int>(Kokkos::floor(yd)));
                    const int i1 = Kokkos::min(nxc - 1, i0 + 1);
                    const int j1 = Kokkos::min(nyc - 1, j0 + 1);
                    const double wx = xd - static_cast<double>(i0);
                    const double wy = yd - static_cast<double>(j0);
                    const double v00 = static_cast<double>(static_cast<float>(pps(m, j0, i0)));
                    const double v01 = static_cast<double>(static_cast<float>(pps(m, j0, i1)));
                    const double v10 = static_cast<double>(static_cast<float>(pps(m, j1, i0)));
                    const double v11 = static_cast<double>(static_cast<float>(pps(m, j1, i1)));
                    const double val = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) +
                                       wy * ((1.0 - wx) * v10 + wx * v11);
                    tmp2(j, i) = static_cast<Real>(damp_sub * val);
                });
            Kokkos::parallel_for(
                "dualres.step_store_1m_psfc",
                detail::make_dualres_policy_2d(nyc, nxc),
                KOKKOS_LAMBDA(int j, int i) {
                    pps(m, j, i) = StorageReal(tmp2(j, i));
                });
        }
    }

    recenter_inplace_();
    restore_level_rms_inplace_();
}

void CoarseEnsembleStepper::record_initial_rms_() {
    const int ne = n_ens_, nz = nz_, nyc = ny_c_, nxc = nx_c_;
    const int n_lev = kNumVars3D * nz;
    init_rms_3d_.assign(static_cast<size_t>(std::max(0, n_lev)), 0.0);
    init_rms_psfc_ = 0.0;
    if (ne < 2 || nz <= 0 || nyc <= 0 || nxc <= 0 || pert_3d_.size() == 0) return;

    const double inv_n3 = 1.0 / (static_cast<double>(ne) * static_cast<double>(nyc) * static_cast<double>(nxc));
    View1D<double> d_ssq("dualres.init_ssq_tmp", n_lev);
    Kokkos::deep_copy(d_ssq, 0.0);
    auto p3d = pert_3d_;
    Kokkos::parallel_for(
        "dualres.step_init_ssq_3d",
        detail::make_dualres_policy_3d(ne * kNumVars3D, nz, nyc * nxc),
        KOKKOS_LAMBDA(int slot, int k, int ji) {
            const int c = slot % kNumVars3D;
            const int j = ji / nxc;
            const int i = ji % nxc;
            const double v = static_cast<double>(static_cast<float>(p3d(slot, k, j, i)));
            Kokkos::atomic_add(&d_ssq(c * nz + k), v * v);
        });
    auto h_ssq = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_ssq);
    for (int t = 0; t < n_lev; ++t) {
        init_rms_3d_[static_cast<size_t>(t)] = std::sqrt(std::max(0.0, h_ssq(t) * inv_n3));
    }

    auto pps = pert_psfc_;
    double ssq_p = 0.0;
    Kokkos::parallel_reduce(
        "dualres.step_init_rms_psfc",
        detail::make_dualres_policy_3d(ne, nyc, nxc),
        KOKKOS_LAMBDA(int m, int j, int i, double& acc) {
            const double v = static_cast<double>(static_cast<float>(pps(m, j, i)));
            acc += v * v;
        },
        ssq_p);
    init_rms_psfc_ = std::sqrt(std::max(0.0, ssq_p * inv_n3));
}

void CoarseEnsembleStepper::restore_level_rms_inplace_() {
    const int ne = n_ens_, nz = nz_, nyc = ny_c_, nxc = nx_c_;
    const int n_lev = kNumVars3D * nz;
    if (ne < 2 || nz <= 0 || nyc <= 0 || nxc <= 0 ||
        static_cast<int>(init_rms_3d_.size()) != n_lev) {
        return;
    }
    const double inv_n3 = 1.0 / (static_cast<double>(ne) * static_cast<double>(nyc) * static_cast<double>(nxc));
    View1D<double> d_ssq("dualres.cur_ssq_tmp", n_lev);
    Kokkos::deep_copy(d_ssq, 0.0);
    auto p3d = pert_3d_;
    Kokkos::parallel_for(
        "dualres.step_cur_ssq_3d",
        detail::make_dualres_policy_3d(ne * kNumVars3D, nz, nyc * nxc),
        KOKKOS_LAMBDA(int slot, int k, int ji) {
            const int c = slot % kNumVars3D;
            const int j = ji / nxc;
            const int i = ji % nxc;
            const double v = static_cast<double>(static_cast<float>(p3d(slot, k, j, i)));
            Kokkos::atomic_add(&d_ssq(c * nz + k), v * v);
        });
    auto h_ssq = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_ssq);
    View1D<double> d_fac("dualres.rms_fac_tmp", n_lev);
    auto h_fac = Kokkos::create_mirror_view(d_fac);
    bool any_scale = false;
    for (int t = 0; t < n_lev; ++t) {
        const double tgt = init_rms_3d_[static_cast<size_t>(t)];
        const double cur = std::sqrt(std::max(0.0, h_ssq(t) * inv_n3));
        double fac = 1.0;
        if (tgt > 1.0e-12 && cur > 1.0e-12) {
            fac = std::max(0.5, std::min(4.0, tgt / cur));
            if (std::abs(fac - 1.0) > 1.0e-9) any_scale = true;
        }
        h_fac(t) = fac;
    }
    if (any_scale) {
        Kokkos::deep_copy(d_fac, h_fac);
        Kokkos::parallel_for(
            "dualres.step_scale_rms_3d",
            detail::make_dualres_policy_3d(ne * kNumVars3D, nz, nyc * nxc),
            KOKKOS_LAMBDA(int slot, int k, int ji) {
                const int c = slot % kNumVars3D;
                const int j = ji / nxc;
                const int i = ji % nxc;
                const double fac = d_fac(c * nz + k);
                const double v = static_cast<double>(static_cast<float>(p3d(slot, k, j, i)));
                p3d(slot, k, j, i) = StorageReal(static_cast<float>(v * fac));
            });
    }

    if (init_rms_psfc_ > 1.0e-12) {
        auto pps = pert_psfc_;
        double ssq_p = 0.0;
        Kokkos::parallel_reduce(
            "dualres.step_cur_rms_psfc",
            detail::make_dualres_policy_3d(ne, nyc, nxc),
            KOKKOS_LAMBDA(int m, int j, int i, double& acc) {
                const double v = static_cast<double>(static_cast<float>(pps(m, j, i)));
                acc += v * v;
            },
            ssq_p);
        const double cur_p = std::sqrt(std::max(0.0, ssq_p * inv_n3));
        if (cur_p > 1.0e-12) {
            const double fac_p = std::max(0.5, std::min(4.0, init_rms_psfc_ / cur_p));
            Kokkos::parallel_for(
                "dualres.step_scale_psfc",
                detail::make_dualres_policy_3d(ne, nyc, nxc),
                KOKKOS_LAMBDA(int m, int j, int i) {
                    const double v = static_cast<double>(static_cast<float>(pps(m, j, i)));
                    pps(m, j, i) = StorageReal(static_cast<float>(v * fac_p));
                });
        }
    }
    // Re-center after StorageReal scaling so exact zero ensemble mean holds even under BF16 quantization
    recenter_inplace_();
}

void CoarseEnsembleStepper::recenter_inplace_() {
    const int ne = n_ens_, nz = nz_, nyc = ny_c_, nxc = nx_c_;
    const double inv_ne = 1.0 / static_cast<double>(ne);
    auto p3d = pert_3d_;
    auto pps = pert_psfc_;

    Kokkos::parallel_for(
        "dualres.step_recenter_3d",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int j, int i) {
            double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
            for (int m = 0; m < ne; ++m) {
                const int b = m * kNumVars3D;
                m0 += static_cast<double>(static_cast<float>(p3d(b + 0, k, j, i)));
                m1 += static_cast<double>(static_cast<float>(p3d(b + 1, k, j, i)));
                m2 += static_cast<double>(static_cast<float>(p3d(b + 2, k, j, i)));
                m3 += static_cast<double>(static_cast<float>(p3d(b + 3, k, j, i)));
            }
            m0 *= inv_ne; m1 *= inv_ne; m2 *= inv_ne; m3 *= inv_ne;
            for (int m = 0; m < ne; ++m) {
                const int b = m * kNumVars3D;
                p3d(b + 0, k, j, i) = StorageReal(static_cast<float>(static_cast<double>(static_cast<float>(p3d(b + 0, k, j, i))) - m0));
                p3d(b + 1, k, j, i) = StorageReal(static_cast<float>(static_cast<double>(static_cast<float>(p3d(b + 1, k, j, i))) - m1));
                p3d(b + 2, k, j, i) = StorageReal(static_cast<float>(static_cast<double>(static_cast<float>(p3d(b + 2, k, j, i))) - m2));
                p3d(b + 3, k, j, i) = StorageReal(static_cast<float>(static_cast<double>(static_cast<float>(p3d(b + 3, k, j, i))) - m3));
            }
        });

    Kokkos::parallel_for(
        "dualres.step_recenter_psfc",
        detail::make_dualres_policy_2d(nyc, nxc),
        KOKKOS_LAMBDA(int j, int i) {
            double mp = 0.0;
            for (int m = 0; m < ne; ++m) mp += static_cast<double>(static_cast<float>(pps(m, j, i)));
            mp *= inv_ne;
            for (int m = 0; m < ne; ++m) {
                pps(m, j, i) = StorageReal(static_cast<float>(static_cast<double>(static_cast<float>(pps(m, j, i))) - mp));
            }
        });
}

}  // namespace echo::da
