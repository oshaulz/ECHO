#include "dynamics/ffsl/ffsl_helmholtz_3d.hpp"

#include <cstdlib>

namespace echo::ffsl {

void Ffsl3DHelmholtz::init_f32_eig_tables() {
    const int nz_l = nz;
    const int nv_z = std::max(1, nz_l - 1);
    qz_orth_err  = eig.qz_orthogonality_error();
    d_kappa2_f32 = View1D<float>("ffsl3d.d_kappa2_f32", nz_l);
    d_lfd_f32    = View1D<float>("ffsl3d.d_lfd_f32", nz_l);
    d_lfs_f32    = View1D<float>("ffsl3d.d_lfs_f32", nv_z);
    d_Ez_f32     = View2D<float>("ffsl3d.d_Ez_f32", nz_l, nz_l);
    d_EzT_f32    = View2D<float>("ffsl3d.d_EzT_f32", nz_l, nz_l);
    d_Qz_f32     = View2D<float>("ffsl3d.d_Qz_f32", nz_l, nz_l);
    d_QzT_f32    = View2D<float>("ffsl3d.d_QzT_f32", nz_l, nz_l);
    d_Qz64_f32   = View2D<float>("ffsl3d.d_Qz64_f32", 64, 64);
    d_QzT64_f32  = View2D<float>("ffsl3d.d_QzT64_f32", 64, 64);
    d_Qz64_bf16  = View2D<BFloat16>("ffsl3d.d_Qz64_bf16", 64, 64);
    d_QzT64_bf16 = View2D<BFloat16>("ffsl3d.d_QzT64_bf16", 64, 64);

    auto h_k2f     = Kokkos::create_mirror_view(d_kappa2_f32);
    auto h_lfd     = Kokkos::create_mirror_view(d_lfd_f32);
    auto h_lfs     = Kokkos::create_mirror_view(d_lfs_f32);
    auto h_Ez      = Kokkos::create_mirror_view(d_Ez_f32);
    auto h_EzT     = Kokkos::create_mirror_view(d_EzT_f32);
    auto h_Qz      = Kokkos::create_mirror_view(d_Qz_f32);
    auto h_QzT     = Kokkos::create_mirror_view(d_QzT_f32);
    auto h_Qz64    = Kokkos::create_mirror_view(d_Qz64_f32);
    auto h_QzT64   = Kokkos::create_mirror_view(d_QzT64_f32);
    auto h_Qz64bf  = Kokkos::create_mirror_view(d_Qz64_bf16);
    auto h_QzT64bf = Kokkos::create_mirror_view(d_QzT64_bf16);

    for (int r = 0; r < 64; ++r) {
        for (int c = 0; c < 64; ++c) {
            h_Qz64(r, c)    = 0.0f;
            h_QzT64(r, c)   = 0.0f;
            h_Qz64bf(r, c)  = BFloat16(0.0f);
            h_QzT64bf(r, c) = BFloat16(0.0f);
        }
    }

    for (int k = 0; k < nz_l; ++k) {
        h_k2f(k) = static_cast<float>(eig.kappa2[static_cast<size_t>(k)]);
        h_lfd(k) = static_cast<float>(eig.LF_diag[static_cast<size_t>(k)]);
        for (int m = 0; m < nz_l; ++m) {
            const float ekm = static_cast<float>(eig.Ez[static_cast<size_t>(k) * nz_l + m]);
            const float qkm = static_cast<float>(eig.Qz[static_cast<size_t>(k) * nz_l + m]);
            h_Ez(k, m)  = ekm;
            h_EzT(m, k) = ekm;
            h_Qz(k, m)  = qkm;
            h_QzT(m, k) = qkm;
            if (nz_l <= 64) {
                h_Qz64(k, m)    = qkm;
                h_QzT64(m, k)   = qkm;
                h_Qz64bf(k, m)  = BFloat16(qkm);
                h_QzT64bf(m, k) = BFloat16(qkm);
            }
        }
    }
    for (int k = 0; k < nz_l - 1; ++k) {
        h_lfs(k) = static_cast<float>(eig.LF_sub[static_cast<size_t>(k)]);
    }
    if (nz_l <= 1) h_lfs(0) = 0.0f;

    Kokkos::deep_copy(d_kappa2_f32, h_k2f);
    Kokkos::deep_copy(d_lfd_f32, h_lfd);
    Kokkos::deep_copy(d_lfs_f32, h_lfs);
    Kokkos::deep_copy(d_Ez_f32, h_Ez);
    Kokkos::deep_copy(d_EzT_f32, h_EzT);
    Kokkos::deep_copy(d_Qz_f32, h_Qz);
    Kokkos::deep_copy(d_QzT_f32, h_QzT);
    Kokkos::deep_copy(d_Qz64_f32, h_Qz64);
    Kokkos::deep_copy(d_QzT64_f32, h_QzT64);
    Kokkos::deep_copy(d_Qz64_bf16, h_Qz64bf);
    Kokkos::deep_copy(d_QzT64_bf16, h_QzT64bf);
    compute_local_cheb_tiers();
    reset_cuda_graph_cache();
}

void Ffsl3DHelmholtz::init_from_echo_grid(const Grid& grid, const ReferenceState& ref,
                         double dt_in, double rayleigh_depth, double rayleigh_tau,
                         const FfslSettings& cfg_in) {
    nx = grid.cfg.nx;
    ny = grid.cfg.ny;
    nz = grid.cfg.nz;
    dx = grid.cfg.dx;
    dy = grid.cfg.dy;
    dt = dt_in;
    periodic_x = (grid.cfg.bc_x == BoundaryType::Periodic);
    periodic_y = (grid.cfg.bc_y == BoundaryType::Periodic);
    settings = cfg_in;
    cheb_lmin = cfg_in.cheb_lmin;
    cheb_lmax = cfg_in.cheb_lmax;

    const int ng = grid.cfg.ng;
    const bool use_msf = grid.cfg.enable_map_factors;
    auto h_htopo = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.h_topo);
    auto h_msf   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.msf);

    std::vector<double> msf_in(static_cast<size_t>(ny) * static_cast<size_t>(nx), 1.0);
    int j_flat = 0, i_flat = 0;
    double h_min = 1.0e30;
    m_max = 1.0;
    has_nonunit_msf = false;
    for (int j = 0; j < ny; ++j) {
        const int gj = ng + j;
        for (int i = 0; i < nx; ++i) {
            const int gi = ng + i;
            const double ht = static_cast<double>(h_htopo(gj, gi));
            if (ht < h_min) {
                h_min = ht;
                j_flat = j;
                i_flat = i;
            }
            const double m_val = std::max(0.5, use_msf ? static_cast<double>(h_msf(gj, gi)) : 1.0);
            msf_in[static_cast<size_t>(j) * nx + i] = m_val;
            if (m_val > m_max) m_max = m_val;
            if (std::abs(m_val - 1.0) > 1.0e-6) has_nonunit_msf = true;
        }
    }

    const double adt     = settings.alpha_si * dt;
    const double adt2    = adt * adt;
    const double z_top   = grid.cfg.z_top;
    const double ray_z0  = z_top - rayleigh_depth;
    const double ray_amp = (rayleigh_depth > 0.0 && rayleigh_tau > 0.0) ? (1.0 / rayleigh_tau) : 0.0;
    const double n2_floor = ffsl_shb_n2_floor(dt, settings.alpha_si);

    // Extract single 1D flat reference column on device (only 4 * nz doubles copied to host!)
    const int nz_l = nz;
    const int nv_z = std::max(1, nz_l - 1);
    const int gj_f = ng + j_flat;
    const int gi_f = ng + i_flat;

    auto g_zs_v  = grid.z_s;
    auto g_dzs_v = grid.dz_s;
    auto g_msf_v = grid.msf;
    auto r_rho_v = ref.rho_bar;
    auto r_thv_v = ref.thetav_bar;
    auto r_cs2_v = ref.cs2_bar;

    View1D<double> d_fdz("ffsl3d.fdz", nz_l);
    View1D<double> d_fvp("ffsl3d.fvp", nz_l);
    View1D<double> d_fcs2("ffsl3d.fcs2", nz_l);
    View1D<double> d_fwv("ffsl3d.fwv", nv_z);
    View1D<float>  d_fdw("ffsl3d.fdw", nv_z);

    Kokkos::parallel_for(
        "ffsl3d.init_flat_col",
        Kokkos::RangePolicy<ExecSpace>(0, nz_l),
        KOKKOS_LAMBDA(int k) {
            const double rho = static_cast<double>(r_rho_v(k, gj_f, gi_f));
            const double thv = static_cast<double>(r_thv_v(k, gj_f, gi_f));
            const double vp0 = rho * thv * thv;
            d_fdz(k)  = static_cast<double>(g_dzs_v(k, gj_f, gi_f));
            d_fvp(k)  = vp0;
            d_fcs2(k) = static_cast<double>(r_cs2_v(k, gj_f, gi_f));
            if (k < nz_l - 1) {
                const double z0   = static_cast<double>(g_zs_v(k, gj_f, gi_f));
                const double z1   = static_cast<double>(g_zs_v(k + 1, gj_f, gi_f));
                const double zm   = 0.5 * (z0 + z1);
                const double dzm  = z1 - z0;
                const double rho1 = static_cast<double>(r_rho_v(k + 1, gj_f, gi_f));
                const double thv1 = static_cast<double>(r_thv_v(k + 1, gj_f, gi_f));
                const double thvm = 0.5 * (thv + thv1);
                const double n2   = Kokkos::max(n2_floor, (double(phys::g) / thvm) * ((thv1 - thv) / dzm));
                double rw = 0.0;
                if (ray_amp > 0.0 && zm > ray_z0) {
                    const double f = Kokkos::min(1.0, (zm - ray_z0) / rayleigh_depth);
                    const double s = Kokkos::sin(0.5 * double(phys::pi_num) * f);
                    rw = ray_amp * s * s;
                }
                const double vpv = 0.5 * (vp0 + rho1 * thv1 * thv1);
                const double dwv = 1.0 + adt * rw + adt2 * n2;
                d_fwv(k) = vpv / (dwv * dzm);
                d_fdw(k) = static_cast<float>(dwv);
            } else if (nz_l == 1) {
                d_fdw(0) = 1.0f;
            }
        });

    auto h_fdz  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_fdz);
    auto h_fvp  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_fvp);
    auto h_fcs2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_fcs2);
    auto h_fwv  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_fwv);

    std::vector<double> flat_dz(static_cast<size_t>(nz_l));
    std::vector<double> flat_vp(static_cast<size_t>(nz_l));
    std::vector<double> flat_cs2(static_cast<size_t>(nz_l));
    std::vector<double> flat_wv(static_cast<size_t>(std::max(0, nz_l - 1)));
    for (int k = 0; k < nz_l; ++k) {
        flat_dz[static_cast<size_t>(k)]  = h_fdz(k);
        flat_vp[static_cast<size_t>(k)]  = h_fvp(k);
        flat_cs2[static_cast<size_t>(k)] = h_fcs2(k);
    }
    for (int k = 0; k < nz_l - 1; ++k) {
        flat_wv[static_cast<size_t>(k)] = h_fwv(k);
    }

    eig.build(nz_l, settings.alpha_si, dt, flat_dz, flat_vp, flat_cs2, flat_wv);

    const double dh_eff = std::min(dx, dy) / std::max(1.0, m_max);
    int m_req = std::min(nz_l, std::max(1, settings.n_fast_modes));
    while (m_req < nz_l && eig.cheb_local_bound(m_req, dh_eff, settings.cheb_local_sweeps, 2) > 1.0e-3) {
        ++m_req;
    }
    m_split = m_req;

    mg2d.build(m_split, nx, ny, dx, dy, periodic_x, periodic_y, msf_in);

    inv_m2       = View2D<double>("ffsl3d.inv_m2", ny, nx);
    inv_m2_f     = FfslView2D<float>("ffsl3d.inv_m2_f", ny, nx);
    h1_2d        = FfslView2D<float>("ffsl3d.h1_2d", ny, nx);
    h2_2d        = FfslView2D<float>("ffsl3d.h2_2d", ny, nx);
    col_needs_gz = FfslView2D<uint8_t>("ffsl3d.col_needs_gz", ny, nx);
    wv_g2        = FfslView3D<BFloat16>("ffsl3d.wv_g2", ny, nx, nv_z);

    // Build compact 4.1 KB 1D L1 lookup tables (1025 entries each, 16.4 KB total)
    // for varpi(z) = rho*thv^2, wm_coeff(z) = varpi / (adt^2 * cs^2), thetav(z), and Rayleigh rw(z).
    const int n_tab  = N_HELM_TAB;
    const int stride = ReferenceState::N_TAB / N_HELM_TAB;
    const double inv_dz_t_d = static_cast<double>(ref.inv_dz_tab_) / static_cast<double>(stride);
    const double dz_t_d     = (inv_dz_t_d > 0.0) ? (1.0 / inv_dz_t_d) : 0.0;
    d_vp_tab  = View1D<float>("ffsl3d.d_vp_tab", n_tab + 1);
    d_wm_tab  = View1D<float>("ffsl3d.d_wm_tab", n_tab + 1);
    d_thv_tab = View1D<float>("ffsl3d.d_thv_tab", n_tab + 1);
    d_rw_tab  = View1D<float>("ffsl3d.d_rw_tab", n_tab + 1);
    {
        auto r_rho_t = ref.rho_tab_;
        auto r_thv_t = ref.thetav_tab_;
        auto r_cs2_t = ref.cs2_tab_;
        auto vp_t    = d_vp_tab;
        auto wm_t    = d_wm_tab;
        auto thv_t   = d_thv_tab;
        auto rw_t    = d_rw_tab;
        Kokkos::parallel_for(
            "ffsl3d.init_1d_helm_tabs",
            Kokkos::RangePolicy<ExecSpace>(0, n_tab + 1),
            KOKKOS_LAMBDA(int t) {
                const int rt     = t * stride;
                const double thv = static_cast<double>(r_thv_t(rt));
                const double vp  = static_cast<double>(r_rho_t(rt)) * thv * thv;
                const double cs2 = static_cast<double>(r_cs2_t(rt));
                vp_t(t)  = static_cast<float>(vp);
                wm_t(t)  = static_cast<float>(vp / (adt2 * cs2));
                thv_t(t) = static_cast<float>(thv);
                double rw_val = 0.0;
                if (ray_amp > 0.0 && rayleigh_depth > 0.0) {
                    const double z_t = static_cast<double>(t) * dz_t_d;
                    if (z_t > ray_z0) {
                        const double f = Kokkos::min(1.0, (z_t - ray_z0) / rayleigh_depth);
                        const double s = Kokkos::sin(0.5 * double(phys::pi_num) * f);
                        rw_val = ray_amp * s * s;
                    }
                }
                rw_t(t) = static_cast<float>(rw_val);
            });
    }

    const int ny_l = ny, nx_l = nx;
    const bool per_x = periodic_x;
    const bool per_y = periodic_y;
    const double inv_dx = 1.0 / dx;
    const double inv_dy = 1.0 / dy;

    auto v_im2   = inv_m2;
    auto v_im2f  = inv_m2_f;
    auto v_h1    = h1_2d;
    auto v_h2    = h2_2d;
    auto v_ngz   = col_needs_gz;
    auto g_h1    = grid.h_topo1;
    auto g_h2    = grid.h_topo2;
    auto v_wg2   = wv_g2;

    // Pass 1: Populate coalesced FfslLayout 2D (inv_m2_f, h1_2d, h2_2d) directly on ExecSpace (0 3D writes!)
    Kokkos::parallel_for(
        "ffsl3d.init_metrics_pass1",
        make_ffsl_mixed_policy_2d(ny_l, nx_l),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            const double m_val = Kokkos::max(0.5, use_msf ? static_cast<double>(g_msf_v(gj, gi)) : 1.0);
            const double im2   = 1.0 / (m_val * m_val);
            v_im2(j, i)  = im2;
            v_im2f(j, i) = static_cast<float>(im2);
            v_h1(j, i)   = static_cast<float>(g_h1(gj, gi));
            v_h2(j, i)   = static_cast<float>(g_h2(gj, gi));
        });

    // Wire 0-VRAM coalesced analytic SLEVE functors for z_s, wm, wxf, wyf, wv (-1.80 GiB VRAM!)
    const float inv_dz_t     = static_cast<float>(ref.inv_dz_tab_ / static_cast<double>(stride));
    const float inv_ray_dep  = (rayleigh_depth > 0.0) ? static_cast<float>(1.0 / rayleigh_depth) : 0.0f;
    z_s = HelmZsView{true, grid.zeta_s, grid.b1_s, grid.b2_s, h1_2d, h2_2d, {}};
    wm  = HelmWmView{true, grid.zeta_s, grid.b1_s, grid.b2_s, grid.dzeta_s, grid.db1_s, grid.db2_s,
                     h1_2d, h2_2d, inv_m2_f, d_wm_tab, inv_dz_t, n_tab, {}};
    wxf = HelmWxfView{true, per_x, nx_l, grid.zeta_s, grid.b1_s, grid.b2_s, grid.dzeta_s, grid.db1_s, grid.db2_s,
                      h1_2d, h2_2d, d_vp_tab, inv_dz_t, n_tab, {}};
    wyf = HelmWyfView{true, per_y, ny_l, grid.zeta_s, grid.b1_s, grid.b2_s, grid.dzeta_s, grid.db1_s, grid.db2_s,
                      h1_2d, h2_2d, d_vp_tab, inv_dz_t, n_tab, {}};
    wv  = HelmWvView{true, nz_l, grid.zeta_s, grid.b1_s, grid.b2_s, h1_2d, h2_2d, inv_m2_f,
                     d_vp_tab, d_thv_tab, d_rw_tab, inv_dz_t, n_tab,
                     static_cast<float>(adt), static_cast<float>(adt2), static_cast<float>(n2_floor),
                     static_cast<float>(ray_z0), inv_ray_dep, static_cast<float>(ray_amp), {}};
    auto v_zs = z_s;
    auto v_wv = wv;

    // Pass 2: Populate col_needs_gz (exact flat-terrain mask) and |G|^2-augmented wv_g2 directly on ExecSpace
    //         using exact weak-form RMS face slopes 0.5*(zx_e^2 + zx_w^2) (fixes Rockies ridge/valley cancellation!)
    Kokkos::parallel_for(
        "ffsl3d.init_metrics_pass2",
        make_ffsl_policy_2d(ny_l, nx_l),
        KOKKOS_LAMBDA(int j, int i) {
            const int im  = (i == 0) ? (nx_l - 1) : (i - 1);
            const int ip  = (i + 1 == nx_l) ? 0 : (i + 1);
            const int jm  = (j == 0) ? (ny_l - 1) : (j - 1);
            const int jp  = (j + 1 == ny_l) ? 0 : (j + 1);
            const bool has_e = per_x || (i < nx_l - 1);
            const bool has_w = per_x || (i > 0);
            const bool has_n = per_y || (j < ny_l - 1);
            const bool has_s = per_y || (j > 0);

            const float h1c = v_h1(j, i), h2c = v_h2(j, i);
            const float im2f = v_im2f(j, i);
            const bool need_gz =
                (has_e && (v_h1(j, ip) != h1c || v_h2(j, ip) != h2c)) ||
                (has_w && (v_h1(j, im) != h1c || v_h2(j, im) != h2c)) ||
                (has_n && (v_h1(jp, i) != h1c || v_h2(jp, i) != h2c)) ||
                (has_s && (v_h1(jm, i) != h1c || v_h2(jm, i) != h2c));
            v_ngz(j, i) = need_gz ? uint8_t(1) : uint8_t(0);

            if (nz_l <= 1) {
                v_wg2(j, i, 0) = BFloat16(0.0f);
                return;
            }

            const bool is_elev = (h1c != 0.0f || h2c != 0.0f);
            for (int k = 0; k < nz_l - 1; ++k) {
                const float zc0_f  = v_zs.eval_col(h1c, h2c, k);
                const float zc1_f  = v_zs.eval_col(h1c, h2c, k + 1);
                const float vp0_f  = helm_eval_tab(v_wv.vp_tab,  zc0_f, v_wv.inv_dz_tab, v_wv.n_tab);
                const float vp1_f  = helm_eval_tab(v_wv.vp_tab,  zc1_f, v_wv.inv_dz_tab, v_wv.n_tab);
                const float t0_f   = helm_eval_tab(v_wv.thv_tab, zc0_f, v_wv.inv_dz_tab, v_wv.n_tab);
                const float t1_f   = helm_eval_tab(v_wv.thv_tab, zc1_f, v_wv.inv_dz_tab, v_wv.n_tab);
                const float dw_col = v_wv.eval_dw(zc0_f, zc1_f, t0_f, t1_f);
                // Preconditioner-ONLY tropopause-shift equilibration (H_SLEVE wv is 100% untouched!):
                // On elevated terrain (e.g. 5,000 m Rockies), z(k) enters the stratosphere (D_w ~ 1.49)
                // at a lower k-index than the sea-level eig basis Q_z (D_w ~ 1.11), which otherwise creates
                // an upper spectral outlier lmax = D_w_strat/D_w_trop ~ 1.34. Capping dw_prec <= d_fdw(k)
                // in L_S keeps both vertical (0.745) and horizontal (1.00) Rayleigh ratios strictly <= 1.0,
                // cutting 5,000 m Rockies kappa from 3.32 -> 2.61 and residual by 5-6x at 0.0 ms/step!
                const float dw_prec = is_elev ? Kokkos::min(dw_col, d_fdw(k)) : dw_col;
                const double zc0    = static_cast<double>(zc0_f);
                const double zc1    = static_cast<double>(zc1_f);
                const double dzm    = zc1 - zc0;
                const double vpv    = 0.5 * (static_cast<double>(vp0_f) + static_cast<double>(vp1_f));
                const double wv_pre = (static_cast<double>(im2f) * vpv) / (static_cast<double>(dw_prec) * dzm);

                if (!need_gz) {
                    v_wg2(j, i, k) = BFloat16(static_cast<float>(wv_pre));
                    continue;
                }

                const double zx_e0 = has_e ? ((static_cast<double>(v_zs(j, ip, k))     - zc0) * inv_dx) : 0.0;
                const double zx_w0 = has_w ? ((zc0 - static_cast<double>(v_zs(j, im, k)))     * inv_dx) : zx_e0;
                const double zx_e1 = has_e ? ((static_cast<double>(v_zs(j, ip, k + 1)) - zc1) * inv_dx) : 0.0;
                const double zx_w1 = has_w ? ((zc1 - static_cast<double>(v_zs(j, im, k + 1))) * inv_dx) : zx_e1;
                const double zy_n0 = has_n ? ((static_cast<double>(v_zs(jp, i, k))     - zc0) * inv_dy) : 0.0;
                const double zy_s0 = has_s ? ((zc0 - static_cast<double>(v_zs(jm, i, k)))     * inv_dy) : zy_n0;
                const double zy_n1 = has_n ? ((static_cast<double>(v_zs(jp, i, k + 1)) - zc1) * inv_dy) : 0.0;
                const double zy_s1 = has_s ? ((zc1 - static_cast<double>(v_zs(jm, i, k + 1))) * inv_dy) : zy_n1;

                // Exact weak-form RMS face-slope squared (prevents ridge/valley sign cancellation!)
                const double gx2_0 = 0.5 * (zx_e0 * zx_e0 + zx_w0 * zx_w0);
                const double gx2_1 = 0.5 * (zx_e1 * zx_e1 + zx_w1 * zx_w1);
                const double gy2_0 = 0.5 * (zy_n0 * zy_n0 + zy_s0 * zy_s0);
                const double gy2_1 = 0.5 * (zy_n1 * zy_n1 + zy_s1 * zy_s1);
                const double g2m   = 0.5 * (gx2_0 + gx2_1 + gy2_0 + gy2_1);

                v_wg2(j, i, k) = BFloat16(static_cast<float>(wv_pre + vpv * g2m / dzm));
            }
        });

    // Build <1.5 KB 1D sea-level flat-column LUTs (h1==0, h2==0, im2==1, !need_gz) on device
    d_wm_flat       = View1D<float>("ffsl3d.d_wm_flat", nz_l);
    d_wxf_flat      = View1D<float>("ffsl3d.d_wxf_flat", nz_l);
    d_wv_flat       = View1D<float>("ffsl3d.d_wv_flat", nv_z);
    d_LS_inv_d_flat = View1D<float>("ffsl3d.d_LS_inv_d_flat", nz_l);
    d_LS_sk_flat    = View1D<float>("ffsl3d.d_LS_sk_flat", nv_z);
    {
        auto wm_f   = d_wm_flat;
        auto wxf_f  = d_wxf_flat;
        auto wv_f   = d_wv_flat;
        auto lsid_f = d_LS_inv_d_flat;
        auto lssk_f = d_LS_sk_flat;
        auto v_wm_l = wm;
        auto v_wxf_l = wxf;
        Kokkos::parallel_for(
            "ffsl3d.init_flat0_lut",
            Kokkos::RangePolicy<ExecSpace>(0, 1),
            KOKKOS_LAMBDA(int) {
                float vp_prev = 0.0f, thv_prev = 0.0f, z_prev = 0.0f;
                for (int k = 0; k < nz_l; ++k) {
                    const float zc  = static_cast<float>(v_wm_l.zeta_s(k));
                    const float dzc = static_cast<float>(v_wm_l.dzeta_s(k));
                    const float vp  = helm_eval_tab(v_wxf_l.vp_tab, zc, v_wxf_l.inv_dz_tab, v_wxf_l.n_tab);
                    const float thv = helm_eval_tab(v_wv.thv_tab,   zc, v_wv.inv_dz_tab,    v_wv.n_tab);
                    wm_f(k)  = dzc * helm_eval_tab(v_wm_l.wm_tab, zc, v_wm_l.inv_dz_tab, v_wm_l.n_tab);
                    wxf_f(k) = dzc * vp;
                    if (k > 0) {
                        wv_f(k - 1) = v_wv.eval_face(z_prev, zc, vp_prev, vp, thv_prev, thv, 1.0f);
                    }
                    vp_prev  = vp;
                    thv_prev = thv;
                    z_prev   = zc;
                }
                if (nz_l <= 1) {
                    wv_f(0)   = 0.0f;
                    lssk_f(0) = 0.0f;
                    lsid_f(0) = (nz_l == 1) ? helm_rsqrtf(wm_f(0)) : 0.0f;
                } else {
                    float delta = wm_f(0);
                    for (int k = 0; k < nz_l - 1; ++k) {
                        const float ck     = wv_f(k);
                        const float d2     = delta + ck;
                        const float inv_dk = helm_rsqrtf(d2);
                        lsid_f(k) = inv_dk;
                        lssk_f(k) = -ck * inv_dk;
                        delta     = wm_f(k + 1) + ck * (delta * (inv_dk * inv_dk));
                    }
                    lsid_f(nz_l - 1) = helm_rsqrtf(delta);
                }
            });
    }
    has_flat0_lut = true;

    // Allocate lean FP32 solver scratch (12 B/cell + lazy s_r32 + BF16 coarse MG2D!)
    s_gz           = FfslView3D<float>("ffsl3d.s_gz", ny_l, nx_l, nz_l);
    s_xkm1         = FfslView3D<float>("ffsl3d.s_xkm1", ny_l, nx_l, nz_l);
    s_tmp          = FfslView3D<float>("ffsl3d.s_tmp", ny_l, nx_l, nz_l);
    s_r32          = FfslView3D<float>();
    ext_r32_bound_ = FfslView3D<float>();
    s_x32_fb       = FfslView3D<float>();
    dphi_prev_     = FfslView3D<BFloat16>();
    d_warm_dot_    = View1D<double>("ffsl3d.d_warm_dot", 2);
    d_warm_tdot_   = View2D<double>();
    warm_start_allowed_ = (grid.cfg.n_ens <= 1);
    reset_warm_start();
    s_fast_rhs = FfslView3D<float>("ffsl3d.s_fast_rhs", ny_l, nx_l, m_split);
    s_fast_u   = FfslView3D<float>("ffsl3d.s_fast_u", ny_l, nx_l, m_split);
    init_f32_eig_tables();
}

void Ffsl3DHelmholtz::init_from_3d_ref(int nx_in, int ny_in, int nz_in,
                      double dx_in, double dy_in, double dt_in,
                      bool per_x, bool per_y,
                      const std::vector<double>& z_s_in,
                      const std::vector<double>& dz_s_in,
                      const std::vector<double>& varpi_in,
                      const std::vector<double>& cs2_in,
                      const std::vector<double>& varpi_v_in,
                      const std::vector<double>& Dw_v_in,
                      const std::vector<double>& msf_in,
                      const std::vector<double>& flat_dz,
                      const std::vector<double>& flat_varpi,
                      const std::vector<double>& flat_cs2,
                      const std::vector<double>& flat_wv_face,
                      const FfslSettings& cfg_in) {
    nx = nx_in;
    ny = ny_in;
    nz = nz_in;
    dx = dx_in;
    dy = dy_in;
    dt = dt_in;
    periodic_x = per_x;
    periodic_y = per_y;
    settings = cfg_in;
    cheb_lmin = cfg_in.cheb_lmin;
    cheb_lmax = cfg_in.cheb_lmax;

    eig.build(nz, settings.alpha_si, dt, flat_dz, flat_varpi, flat_cs2, flat_wv_face);

    m_max = 1.0;
    has_nonunit_msf = false;
    if (!msf_in.empty()) {
        for (double mv : msf_in) {
            const double m_val = std::max(0.5, mv);
            if (m_val > m_max) m_max = m_val;
            if (std::abs(m_val - 1.0) > 1.0e-6) has_nonunit_msf = true;
        }
    }

    // Determine modal split m_split so all local modes satisfy <= 1e-3 Chebyshev contraction
    const double dh_eff = std::min(dx, dy) / std::max(1.0, m_max);
    int m_req = std::min(nz, std::max(1, settings.n_fast_modes));
    while (m_req < nz && eig.cheb_local_bound(m_req, dh_eff, settings.cheb_local_sweeps, 2) > 1.0e-3) {
        ++m_req;
    }
    m_split = m_req;

    mg2d.build(m_split, nx, ny, dx, dy, periodic_x, periodic_y, msf_in);

    const int nv_z = std::max(1, nz - 1);
    inv_m2       = View2D<double>("ffsl3d.inv_m2", ny, nx);
    inv_m2_f     = FfslView2D<float>("ffsl3d.inv_m2_f", ny, nx);
    col_needs_gz = FfslView2D<uint8_t>("ffsl3d.col_needs_gz", ny, nx);
    FfslView3D<float> fb_zs("ffsl3d.z_s", ny, nx, nz);
    FfslView3D<float> fb_wm("ffsl3d.wm", ny, nx, nz);
    FfslView3D<float> fb_wv("ffsl3d.wv", ny, nx, nv_z);
    wv_g2    = FfslView3D<BFloat16>("ffsl3d.wv_g2", ny, nx, nv_z);
    FfslView3D<float> fb_wxf("ffsl3d.wxf", ny, nx, nz);
    FfslView3D<float> fb_wyf("ffsl3d.wyf", ny, nx, nz);

    auto h_im2  = Kokkos::create_mirror_view(inv_m2);
    auto h_im2f = Kokkos::create_mirror_view(inv_m2_f);
    auto h_ngz  = Kokkos::create_mirror_view(col_needs_gz);
    auto h_zs   = Kokkos::create_mirror_view(fb_zs);
    auto h_wm   = Kokkos::create_mirror_view(fb_wm);
    auto h_wv   = Kokkos::create_mirror_view(fb_wv);
    auto h_wg2  = Kokkos::create_mirror_view(wv_g2);
    auto h_wxf  = Kokkos::create_mirror_view(fb_wxf);
    auto h_wyf  = Kokkos::create_mirror_view(fb_wyf);

    const double adt2 = (settings.alpha_si * dt) * (settings.alpha_si * dt);

    for (int j = 0; j < ny; ++j) {
        const int jp = (j + 1) % ny;
        for (int i = 0; i < nx; ++i) {
            const int ip = (i + 1) % nx;
            const double m_val = msf_in.empty() ? 1.0 : std::max(0.5, msf_in[static_cast<size_t>(j) * nx + i]);
            const double im2   = 1.0 / (m_val * m_val);
            h_im2(j, i)  = im2;
            h_im2f(j, i) = static_cast<float>(im2);

            for (int k = 0; k < nz; ++k) {
                const size_t idx   = (static_cast<size_t>(j) * nx + i) * nz + k;
                const size_t idx_e = (static_cast<size_t>(j) * nx + ip) * nz + k;
                const size_t idx_n = (static_cast<size_t>(jp) * nx + i) * nz + k;

                h_zs(j, i, k) = static_cast<float>(z_s_in[idx]);
                h_wm(j, i, k) = static_cast<float>(im2 * dz_s_in[idx] * varpi_in[idx] / (adt2 * cs2_in[idx]));

                if (periodic_x || i < nx - 1) {
                    h_wxf(j, i, k) = static_cast<float>(0.5 * (dz_s_in[idx] + dz_s_in[idx_e]) *
                                                        0.5 * (varpi_in[idx] + varpi_in[idx_e]));
                } else {
                    h_wxf(j, i, k) = 0.0f;
                }

                if (periodic_y || j < ny - 1) {
                    h_wyf(j, i, k) = static_cast<float>(0.5 * (dz_s_in[idx] + dz_s_in[idx_n]) *
                                                        0.5 * (varpi_in[idx] + varpi_in[idx_n]));
                } else {
                    h_wyf(j, i, k) = 0.0f;
                }
            }
        }
    }

    // Vertical face stiffness wv and |G|^2-augmented stiffness wv_g2 (for on-the-fly L_S)
    // Compute flat reference Dw_flat(k) from lowest-elevation column for tropopause-shift equilibration.
    std::vector<double> dw_flat_ref(static_cast<size_t>(std::max(1, nz - 1)), 1.0);
    if (nz > 1) {
        int j_lo = 0, i_lo = 0;
        double z0_min = 1.0e30;
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const double z0 = z_s_in[(static_cast<size_t>(j) * nx + i) * nz];
                if (z0 < z0_min) { z0_min = z0; j_lo = j; i_lo = i; }
            }
        const size_t base_v = (static_cast<size_t>(j_lo) * nx + i_lo) * (nz - 1);
        for (int k = 0; k < nz - 1; ++k) dw_flat_ref[static_cast<size_t>(k)] = Dw_v_in[base_v + k];
    }
    const double inv_dx = 1.0 / dx;
    const double inv_dy = 1.0 / dy;
    for (int j = 0; j < ny; ++j) {
        const int jm = (j == 0) ? (ny - 1) : (j - 1);
        const int jp = (j + 1 == ny) ? 0 : (j + 1);
        const bool has_n = periodic_y || (j < ny - 1);
        const bool has_s = periodic_y || (j > 0);
        for (int i = 0; i < nx; ++i) {
            const int im = (i == 0) ? (nx - 1) : (i - 1);
            const int ip = (i + 1 == nx) ? 0 : (i + 1);
            const bool has_e = periodic_x || (i < nx - 1);
            const bool has_w = periodic_x || (i > 0);
            const double im2 = h_im2(j, i);
            for (int k = 0; k < nz - 1; ++k) {
                const size_t idx0 = (static_cast<size_t>(j) * nx + i) * nz + k;
                const size_t idx1 = idx0 + 1;
                const size_t vidx = (static_cast<size_t>(j) * nx + i) * (nz - 1) + k;
                const double dzm  = z_s_in[idx1] - z_s_in[idx0];

                const double zc0   = static_cast<double>(h_zs(j, i, k));
                const double zc1   = static_cast<double>(h_zs(j, i, k + 1));
                const double zx_e0 = has_e ? ((static_cast<double>(h_zs(j, ip, k))     - zc0) * inv_dx) : 0.0;
                const double zx_w0 = has_w ? ((zc0 - static_cast<double>(h_zs(j, im, k)))     * inv_dx) : zx_e0;
                const double zx_e1 = has_e ? ((static_cast<double>(h_zs(j, ip, k + 1)) - zc1) * inv_dx) : 0.0;
                const double zx_w1 = has_w ? ((zc1 - static_cast<double>(h_zs(j, im, k + 1))) * inv_dx) : zx_e1;
                const double zy_n0 = has_n ? ((static_cast<double>(h_zs(jp, i, k))     - zc0) * inv_dy) : 0.0;
                const double zy_s0 = has_s ? ((zc0 - static_cast<double>(h_zs(jm, i, k)))     * inv_dy) : zy_n0;
                const double zy_n1 = has_n ? ((static_cast<double>(h_zs(jp, i, k + 1)) - zc1) * inv_dy) : 0.0;
                const double zy_s1 = has_s ? ((zc1 - static_cast<double>(h_zs(jm, i, k + 1))) * inv_dy) : zy_n1;

                // Exact weak-form RMS face-slope squared (prevents ridge/valley sign cancellation!)
                const double gx2_0 = 0.5 * (zx_e0 * zx_e0 + zx_w0 * zx_w0);
                const double gx2_1 = 0.5 * (zx_e1 * zx_e1 + zx_w1 * zx_w1);
                const double gy2_0 = 0.5 * (zy_n0 * zy_n0 + zy_s0 * zy_s0);
                const double gy2_1 = 0.5 * (zy_n1 * zy_n1 + zy_s1 * zy_s1);
                const double g2m   = 0.5 * (gx2_0 + gx2_1 + gy2_0 + gy2_1);

                const double wvk    = im2 * varpi_v_in[vidx] / (Dw_v_in[vidx] * dzm);
                const double dw_pre = std::min(Dw_v_in[vidx], dw_flat_ref[static_cast<size_t>(k)]);
                const double wv_pre = im2 * varpi_v_in[vidx] / (dw_pre * dzm);
                h_wv(j, i, k)  = static_cast<float>(wvk);
                h_wg2(j, i, k) = BFloat16(static_cast<float>(wv_pre + varpi_v_in[vidx] * g2m / dzm));
            }
            h_ngz(j, i) = uint8_t(1);
        }
    }
    if (nz == 1) {
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                h_wv(j, i, 0)  = 0.0f;
                h_wg2(j, i, 0) = BFloat16(0.0f);
            }
    }

    Kokkos::deep_copy(inv_m2, h_im2);
    Kokkos::deep_copy(inv_m2_f, h_im2f);
    Kokkos::deep_copy(col_needs_gz, h_ngz);
    Kokkos::deep_copy(fb_zs, h_zs);
    Kokkos::deep_copy(fb_wm, h_wm);
    Kokkos::deep_copy(fb_wv, h_wv);
    Kokkos::deep_copy(wv_g2, h_wg2);
    Kokkos::deep_copy(fb_wxf, h_wxf);
    Kokkos::deep_copy(fb_wyf, h_wyf);
    z_s = HelmZsView{false, {}, {}, {}, {}, {}, fb_zs};
    wm  = HelmWmView{false, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, 0.0f, 0, fb_wm};
    wv  = HelmWvView{false, nz, {}, {}, {}, {}, {}, {}, {}, {}, {}, 0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, fb_wv};
    wxf = HelmWxfView{false, periodic_x, nx, {}, {}, {}, {}, {}, {}, {}, {}, {}, 0.0f, 0, fb_wxf};
    wyf = HelmWyfView{false, periodic_y, ny, {}, {}, {}, {}, {}, {}, {}, {}, {}, 0.0f, 0, fb_wyf};

    // Allocate lean FP32 solver scratch (16 B/cell + FP32 FfslLayout MG2D!)
    has_flat0_lut   = false;
    d_wm_flat       = View1D<float>("ffsl3d.d_wm_flat", 1);
    d_wxf_flat      = View1D<float>("ffsl3d.d_wxf_flat", 1);
    d_wv_flat       = View1D<float>("ffsl3d.d_wv_flat", 1);
    d_LS_inv_d_flat = View1D<float>("ffsl3d.d_LS_inv_d_flat", 1);
    d_LS_sk_flat    = View1D<float>("ffsl3d.d_LS_sk_flat", 1);
    s_gz           = FfslView3D<float>("ffsl3d.s_gz", ny, nx, nz);
    s_xkm1         = FfslView3D<float>("ffsl3d.s_xkm1", ny, nx, nz);
    s_tmp          = FfslView3D<float>("ffsl3d.s_tmp", ny, nx, nz);
    s_r32          = FfslView3D<float>();
    ext_r32_bound_ = FfslView3D<float>();
    s_x32_fb       = FfslView3D<float>();
    dphi_prev_     = FfslView3D<BFloat16>();
    d_warm_dot_    = View1D<double>("ffsl3d.d_warm_dot", 2);
    d_warm_tdot_   = View2D<double>();
    warm_start_allowed_ = true;
    reset_warm_start();
    s_fast_rhs = FfslView3D<float>("ffsl3d.s_fast_rhs", ny, nx, m_split);
    s_fast_u   = FfslView3D<float>("ffsl3d.s_fast_u", ny, nx, m_split);
    init_f32_eig_tables();
}

void Ffsl3DHelmholtz::apply_grad_z_adj(const FfslView3D<double>& f, const FfslView3D<double>& out) const {
    const int ny_l = ny, nx_l = nx, nz_l = nz;
    auto v_zs = z_s;
    Kokkos::parallel_for(
        "ffsl3d.grad_z_adj",
        make_ffsl_policy_2d(ny_l, nx_l),
        KOKKOS_LAMBDA(int j, int i) {
            if (nz_l <= 1) return;
            const double f0 = f(j, i, 0) * helm_inv_dz_c(v_zs, j, i, 0, nz_l);
            out(j, i, 1) += f0;
            out(j, i, 0) -= f0;
            for (int k = 1; k < nz_l - 1; ++k) {
                const double fk = f(j, i, k) * helm_inv_dz_c(v_zs, j, i, k, nz_l);
                out(j, i, k + 1) += fk;
                out(j, i, k - 1) -= fk;
            }
            const double fl = f(j, i, nz_l - 1) * helm_inv_dz_c(v_zs, j, i, nz_l - 1, nz_l);
            out(j, i, nz_l - 1) += fl;
            out(j, i, nz_l - 2) -= fl;
        });
}

void Ffsl3DHelmholtz::apply_weak_div(const FfslView3D<double>& fx,
                    const FfslView3D<double>& fy,
                    const FfslView3D<double>& fz,
                    const FfslView3D<double>& out) const {
    const int ny_l = ny, nx_l = nx, nz_l = nz;
    const bool per_x = periodic_x;
    const bool per_y = periodic_y;
    const double inv_dx = 1.0 / dx;
    const double inv_dy = 1.0 / dy;

    auto v_zs = z_s;

    Kokkos::parallel_for(
        "ffsl3d.weak_div",
        make_ffsl_policy_2d(ny_l, nx_l),
        KOKKOS_LAMBDA(int j, int i) {
            const int im = (i == 0) ? (nx_l - 1) : (i - 1);
            const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
            const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
            const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
            const bool has_e = per_x || (i < nx_l - 1);
            const bool has_w = per_x || (i > 0);
            const bool has_n = per_y || (j < ny_l - 1);
            const bool has_s = per_y || (j > 0);

            double val_prev = 0.0;
            double f_prev   = 0.0;
            double fv_prev  = 0.0;

            for (int k = 0; k < nz_l; ++k) {
                const double fx_e = has_e ? fx(j, i, k)  : 0.0;
                const double fx_w = has_w ? fx(j, im, k) : 0.0;
                const double fy_n = has_n ? fy(j, i, k)  : 0.0;
                const double fy_s = has_s ? fy(jm, i, k) : 0.0;

                const double base_k = (fx_e - fx_w) * inv_dx + (fy_n - fy_s) * inv_dy;
                if (nz_l <= 1) {
                    out(j, i, 0) = base_k;
                    return;
                }

                const double z_c = static_cast<double>(v_zs(j, i, k));
                const double zx_e = has_e ? ((static_cast<double>(v_zs(j, ip, k)) - z_c) * inv_dx) : 0.0;
                const double zx_w = has_w ? ((z_c - static_cast<double>(v_zs(j, im, k))) * inv_dx) : 0.0;
                const double zy_n = has_n ? ((static_cast<double>(v_zs(jp, i, k)) - z_c) * inv_dy) : 0.0;
                const double zy_s = has_s ? ((z_c - static_cast<double>(v_zs(jm, i, k))) * inv_dy) : 0.0;

                const double zf_k = 0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                const double fk     = zf_k * helm_inv_dz_c(v_zs, j, i, k, nz_l);
                const double fv_cur = (k < nz_l - 1) ? fz(j, i, k) : 0.0;

                double val_k = base_k + fv_cur - fv_prev;
                if (k == 0) {
                    val_k -= fk;
                } else {
                    out(j, i, k - 1) = val_prev - fk;
                    val_k += f_prev;
                    if (k == nz_l - 1) {
                        out(j, i, k) = val_k + fk;
                    }
                }
                val_prev = val_k;
                f_prev   = fk;
                fv_prev  = fv_cur;
            }
        });
}

void Ffsl3DHelmholtz::apply_P_inv(const FfslView3D<double>& v, const FfslView3D<double>& out,
                 bool fp16_local, bool use_bf16_wmma) const {
    const int ny_l  = ny, nx_l = nx, nz_l = nz;
    const int ms    = m_split;
    const int n_loc = nz_l - ms;

    auto fast_rhs = s_fast_rhs;
    auto fast_u   = s_fast_u;
    FfslView3DUnmanaged<float> fast_u_alt(s_tmp.data(), ny_l, nx_l, ms);

    if (fp16_local) {
        // Alias loc_rhs (start of s_tmp) & loc_u (end of s_tmp). Run local Cheb FIRST so
        // dead loc_rhs frees s_tmp[0 .. N*m_split) as race-free MG2D level-0 output (0 B VRAM)!
        FfslView3DUnmanaged<BFloat16> loc_rhs_bf16, loc_u_bf16;
        alias_bf16_loc_views(ny_l, nx_l, nz_l, n_loc, loc_rhs_bf16, loc_u_bf16);
        launch_P_fwd_sram(v, fast_rhs, loc_rhs_bf16, FfslView3D<float>(), use_bf16_wmma);
        if (n_loc > 0) {
            launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs_bf16, loc_u_bf16);
        }
        const auto fast_res = mg2d.solve_batched_out(d_kappa2_f32, fast_rhs, fast_u, fast_u_alt, mg_vcycles);
        launch_P_bwd_fused_sram(fast_res, loc_u_bf16, out, out, s_xkm1, s_gz, 0, 0.0, 0.0, 0.0, false, false, use_bf16_wmma);
        return;
    }

    // Exact FP64 local-mode path (used by solve_pcg_fp64 & exact Lanczos diagnostics)
    auto v_wm  = wm;
    auto v_wg2 = wv_g2;
    auto d_lfd = eig.d_LF_diag;
    auto d_lfs = eig.d_LF_sub;
    auto d_Ez  = eig.d_Ez;
    FfslView3D<double> loc_buf("ffsl3d.P_loc_buf_d", ny_l, nx_l, std::max(1, n_loc));

    Kokkos::parallel_for(
        "ffsl3d.P_fwd_congruence_Ez",
        make_ffsl_policy_2d(ny_l, nx_l),
        KOKKOS_LAMBDA(int j, int i) {
            if (nz_l <= 0) return;

            double w_col[MAX_NZ];
            double delta  = static_cast<double>(v_wm(j, i, 0));
            double y_prev = 0.0;
            double s_prev = 0.0;
            for (int k = 0; k < nz_l; ++k) {
                double dk = 0.0;
                double sk = 0.0;
                if (k < nz_l - 1) {
                    const double ck = static_cast<double>(static_cast<float>(v_wg2(j, i, k)));
                    const double d2 = delta + ck;
                    dk = Kokkos::sqrt(d2);
                    sk = -ck / dk;
                    delta = static_cast<double>(v_wm(j, i, k + 1)) + ck * (delta / d2);
                } else {
                    dk = Kokkos::sqrt(delta);
                }

                const double vk = v(j, i, k);
                const double yk = (k == 0) ? (vk / dk) : ((vk - s_prev * y_prev) / dk);
                w_col[k] = (k == 0) ? (d_lfd(0) * yk)
                                    : (d_lfd(k) * yk + d_lfs(k - 1) * y_prev);
                y_prev = yk;
                s_prev = sk;
            }

            for (int m = 0; m < ms; ++m) {
                double acc = 0.0;
                for (int k = 0; k < nz_l; ++k) acc += w_col[k] * d_Ez(k, m);
                fast_rhs(j, i, m) = static_cast<float>(acc);
            }
            for (int ml = 0; ml < n_loc; ++ml) {
                const int m = ms + ml;
                double acc = 0.0;
                for (int k = 0; k < nz_l; ++k) acc += w_col[k] * d_Ez(k, m);
                loc_buf(j, i, ml) = acc;
            }
        });

    const auto fast_res_d = mg2d.solve_batched_out(d_kappa2_f32, fast_rhs, fast_u, fast_u_alt, mg_vcycles);

    if (n_loc > 0) {
        launch_fused_sram_cheb_loc<double, TILE_N, double>(loc_buf, out);
    }

    Kokkos::parallel_for(
        "ffsl3d.P_bwd_congruence_Ez",
        make_ffsl_policy_2d(ny_l, nx_l),
        KOKKOS_LAMBDA(int j, int i) {
            if (nz_l <= 0) return;

            double modal_col[MAX_NZ];
            double d_buf[MAX_NZ];

            for (int m = 0; m < ms; ++m) modal_col[m] = static_cast<double>(fast_res_d(j, i, m));
            for (int ml = 0; ml < n_loc; ++ml) modal_col[ms + ml] = out(j, i, ml);

            double delta = static_cast<double>(v_wm(j, i, 0));
            for (int k = 0; k < nz_l - 1; ++k) {
                const double ck = static_cast<double>(static_cast<float>(v_wg2(j, i, k)));
                const double d2 = delta + ck;
                d_buf[k] = Kokkos::sqrt(d2);
                delta = static_cast<double>(v_wm(j, i, k + 1)) + ck * (delta / d2);
            }
            d_buf[nz_l - 1] = Kokkos::sqrt(delta);

            double u_next = 0.0;
            for (int m = 0; m < nz_l; ++m) u_next += d_Ez(nz_l - 1, m) * modal_col[m];
            double out_next = (d_lfd(nz_l - 1) * u_next) / d_buf[nz_l - 1];
            out(j, i, nz_l - 1) = out_next;

            for (int k = nz_l - 2; k >= 0; --k) {
                double u_cur = 0.0;
                for (int m = 0; m < nz_l; ++m) u_cur += d_Ez(k, m) * modal_col[m];
                const double zk = d_lfd(k) * u_cur + d_lfs(k) * u_next;
                const double sk = -static_cast<double>(static_cast<float>(v_wg2(j, i, k))) / d_buf[k];
                out_next = (zk - sk * out_next) / d_buf[k];
                out(j, i, k) = out_next;
                u_next = u_cur;
            }
        });
}

void Ffsl3DHelmholtz::init_warm_start_x0(const FfslView3D<BFloat16>& prev_bf16,
                        double damp,
                        const FfslView3D<double>& x_out,
                        const FfslView3D<float>& gz_out) const {
    const int ny_l = ny, nx_l = nx, nz_l = nz;
    if (nz_l <= 0) return;
    auto v_zs  = z_s;
    auto v_ngz = col_needs_gz;
    Kokkos::parallel_for(
        "ffsl3d.warm_init_x0",
        make_ffsl_policy_2d(ny_l, nx_l),
        KOKKOS_LAMBDA(int j, int i) {
            const bool do_gz = (v_ngz(j, i) != 0u);
            if (nz_l == 1) {
                x_out(j, i, 0) = damp * static_cast<double>(static_cast<float>(prev_bf16(j, i, 0)));
                if (do_gz) gz_out(j, i, 0) = 0.0f;
                return;
            }
            if (!do_gz) {
                for (int k = 0; k < nz_l; ++k) {
                    x_out(j, i, k) = damp * static_cast<double>(static_cast<float>(prev_bf16(j, i, k)));
                }
                return;
            }
            const bool ana   = v_zs.use_analytic;
            const float h1_c = ana ? v_zs.h1_2d(j, i) : 0.0f;
            const float h2_c = ana ? v_zs.h2_2d(j, i) : 0.0f;
            double x_prev = damp * static_cast<double>(static_cast<float>(prev_bf16(j, i, 0)));
            double z_prev = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
            double x_cur  = damp * static_cast<double>(static_cast<float>(prev_bf16(j, i, 1)));
            double z_cur  = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1));
            x_out(j, i, 0)  = x_prev;
            x_out(j, i, 1)  = x_cur;
            gz_out(j, i, 0) = static_cast<float>((x_cur - x_prev) / (z_cur - z_prev));
            for (int k = 2; k < nz_l; ++k) {
                const double x_next = damp * static_cast<double>(static_cast<float>(prev_bf16(j, i, k)));
                const double z_next = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, k) : v_zs.fallback(j, i, k));
                x_out(j, i, k)      = x_next;
                gz_out(j, i, k - 1) = static_cast<float>((x_next - x_prev) / (z_next - z_prev));
                x_prev = x_cur;
                z_prev = z_cur;
                x_cur  = x_next;
                z_cur  = z_next;
            }
            gz_out(j, i, nz_l - 1) = static_cast<float>((x_cur - x_prev) / (z_cur - z_prev));
        });
}

void Ffsl3DHelmholtz::compute_warm_Hx_dot(const FfslView3D<double>& rhs,
                         const FfslView3D<double>& u,
                         const FfslView3D<float>& gz,
                         const FfslView3D<float>& w_f32,
                         const View2D<double>& d_tdot,
                         const View1D<double>& d_dot) const {
    const int ny_l = ny, nx_l = nx, nz_l = nz;
    if (nz_l <= 0) return;
    const bool per_x = periodic_x;
    const bool per_y = periodic_y;
    const double inv_dx = 1.0 / dx;
    const double inv_dy = 1.0 / dy;

    auto v_zs  = z_s;
    auto v_wm  = wm;
    auto v_wv  = wv;
    auto v_wxf = wxf;
    auto v_wyf = wyf;
    const bool flat0_ok       = has_flat0_lut;
    ConstView1DRandomF wm_fl  = d_wm_flat;
    ConstView1DRandomF wxf_fl = d_wxf_flat;
    ConstView1DRandomF wv_fl  = d_wv_flat;

    constexpr int JT        = WARM_DOT_JT;
    constexpr int IT_BLK    = WARM_DOT_IT;
    constexpr int TEAM_COLS = JT * IT_BLK;
    const int nt_j    = (ny_l + JT - 1) / JT;
    const int nt_i    = (nx_l + IT_BLK - 1) / IT_BLK;
    const int n_teams = nt_j * nt_i;

    using TeamPolicy   = Kokkos::TeamPolicy<ExecSpace>;
    using TeamMember   = typename TeamPolicy::member_type;
    using ScratchSpace = typename ExecSpace::scratch_memory_space;
    using ScratchCol2D = Kokkos::View<double[2][TEAM_COLS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
    const size_t shmem_bytes = ScratchCol2D::shmem_size() + 64u;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    TeamPolicy policy(n_teams, TEAM_COLS);
#else
    TeamPolicy policy(n_teams, Kokkos::AUTO);
#endif
    policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));

    Kokkos::parallel_for(
        "ffsl3d.warm_Hx_dot",
        policy,
        KOKKOS_LAMBDA(const TeamMember& team) {
            ScratchCol2D s_col(team.team_scratch(0));
            const int t_idx = team.league_rank();
            const int tj    = t_idx % nt_j;
            const int ti    = t_idx / nt_j;
            const int j0    = tj * JT;
            const int i0    = ti * IT_BLK;

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TEAM_COLS), [&](int tid) {
                const int j = j0 + (tid % JT);
                const int i = i0 + (tid / JT);
                if (j >= ny_l || i >= nx_l) {
                    s_col(0, tid) = 0.0;
                    s_col(1, tid) = 0.0;
                    return;
                }

                const int im = (i == 0) ? (nx_l - 1) : (i - 1);
                const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
                const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
                const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
                const bool has_e = per_x || (i < nx_l - 1);
                const bool has_w = per_x || (i > 0);
                const bool has_n = per_y || (j < ny_l - 1);
                const bool has_s = per_y || (j > 0);

                const bool ana   = v_zs.use_analytic;
                const float h1_c = ana ? v_zs.h1_2d(j, i)    : 0.0f;
                const float h2_c = ana ? v_zs.h2_2d(j, i)    : 0.0f;
                const float h1_e = (ana && has_e) ? v_zs.h1_2d(j, ip) : h1_c;
                const float h2_e = (ana && has_e) ? v_zs.h2_2d(j, ip) : h2_c;
                const float h1_w = (ana && has_w) ? v_zs.h1_2d(j, im) : h1_c;
                const float h2_w = (ana && has_w) ? v_zs.h2_2d(j, im) : h2_c;
                const float h1_n = (ana && has_n) ? v_zs.h1_2d(jp, i) : h1_c;
                const float h2_n = (ana && has_n) ? v_zs.h2_2d(jp, i) : h2_c;
                const float h1_s = (ana && has_s) ? v_zs.h1_2d(jm, i) : h1_c;
                const float h2_s = (ana && has_s) ? v_zs.h2_2d(jm, i) : h2_c;
                const float im2_c = ana ? v_wm.inv_m2_f(j, i) : 1.0f;
                const bool flat_e = ana && (h1_e == h1_c) && (h2_e == h2_c);
                const bool flat_w = ana && (h1_w == h1_c) && (h2_w == h2_c);
                const bool flat_n = ana && (h1_n == h1_c) && (h2_n == h2_c);
                const bool flat_s = ana && (h1_s == h1_c) && (h2_s == h2_c);
                const bool any_slope = (!ana) || (!flat_e && has_e) || (!flat_w && has_w) ||
                                       (!flat_n && has_n) || (!flat_s && has_s);
                const bool is_flat0  = flat0_ok && ana && !any_slope && (h1_c == 0.0f) && (h2_c == 0.0f);

                double col_bw = 0.0;
                double col_ww = 0.0;

                if (is_flat0) {
                    const double inv_dx2_d = inv_dx * inv_dx;
                    const double inv_dy2_d = inv_dy * inv_dy;
                    double val_prev = 0.0;
                    double u_prev   = 0.0;
                    for (int k = 0; k < nz_l; ++k) {
                        const double u_c   = u(j, i, k);
                        const double wm_d  = static_cast<double>(im2_c * wm_fl(k));
                        const double wxf_d = static_cast<double>(wxf_fl(k));
                        double lap_h = 0.0;
                        if (has_e) lap_h += (u_c - u(j, ip, k)) * inv_dx2_d;
                        if (has_w) lap_h += (u_c - u(j, im, k)) * inv_dx2_d;
                        if (has_n) lap_h += (u_c - u(jp, i, k)) * inv_dy2_d;
                        if (has_s) lap_h += (u_c - u(jm, i, k)) * inv_dy2_d;
                        const double base_k = wm_d * u_c + wxf_d * lap_h;

                        if (nz_l <= 1) {
                            w_f32(j, i, 0) = static_cast<float>(base_k);
                            col_bw += rhs(j, i, 0) * base_k;
                            col_ww += base_k * base_k;
                        } else if (k == 0) {
                            val_prev = base_k;
                        } else {
                            const int k_ch    = k - 1;
                            const double fv_lo = static_cast<double>(im2_c * wv_fl(k_ch)) * (u_c - u_prev);
                            const double w_lo  = val_prev - fv_lo;
                            w_f32(j, i, k_ch)  = static_cast<float>(w_lo);
                            col_bw += rhs(j, i, k_ch) * w_lo;
                            col_ww += w_lo * w_lo;

                            const double val_k = base_k + fv_lo;
                            if (k == nz_l - 1) {
                                w_f32(j, i, k) = static_cast<float>(val_k);
                                col_bw += rhs(j, i, k) * val_k;
                                col_ww += val_k * val_k;
                            }
                            val_prev = val_k;
                        }
                        u_prev = u_c;
                    }
                } else {
                    double val_prev = 0.0;
                    double f_prev   = 0.0;
                    double fv_prev  = 0.0;
                    double z_prev   = 0.0;
                    double z_cur    = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
                    double z_next   = (nz_l > 1)
                                          ? static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1))
                                          : z_cur;
                    double u_cur    = u(j, i, 0);
                    double u_next   = (nz_l > 1) ? u(j, i, 1) : 0.0;

                    for (int k = 0; k < nz_l; ++k) {
                        const double u_c  = u_cur;
                        const double gz_c = any_slope ? static_cast<double>(gz(j, i, k)) : 0.0;

                        double fx_e = 0.0, fx_w = 0.0, fy_n = 0.0, fy_s = 0.0;
                        double zx_e = 0.0, zx_w = 0.0, zy_n = 0.0, zy_s = 0.0;

                        if (has_e) {
                            double du_dx = (u(j, ip, k) - u_c) * inv_dx;
                            if (!flat_e) {
                                zx_e = (static_cast<double>(v_zs(j, ip, k)) - z_cur) * inv_dx;
                                du_dx -= zx_e * 0.5 * (gz_c + static_cast<double>(gz(j, ip, k)));
                            }
                            fx_e = static_cast<double>(v_wxf(j, i, k)) * du_dx;
                        }
                        if (has_w) {
                            double du_dx = (u_c - u(j, im, k)) * inv_dx;
                            if (!flat_w) {
                                zx_w = (z_cur - static_cast<double>(v_zs(j, im, k))) * inv_dx;
                                du_dx -= zx_w * 0.5 * (static_cast<double>(gz(j, im, k)) + gz_c);
                            }
                            fx_w = static_cast<double>(v_wxf(j, im, k)) * du_dx;
                        }
                        if (has_n) {
                            double du_dy = (u(jp, i, k) - u_c) * inv_dy;
                            if (!flat_n) {
                                zy_n = (static_cast<double>(v_zs(jp, i, k)) - z_cur) * inv_dy;
                                du_dy -= zy_n * 0.5 * (gz_c + static_cast<double>(gz(jp, i, k)));
                            }
                            fy_n = static_cast<double>(v_wyf(j, i, k)) * du_dy;
                        }
                        if (has_s) {
                            double du_dy = (u_c - u(jm, i, k)) * inv_dy;
                            if (!flat_s) {
                                zy_s = (z_cur - static_cast<double>(v_zs(jm, i, k))) * inv_dy;
                                du_dy -= zy_s * 0.5 * (static_cast<double>(gz(jm, i, k)) + gz_c);
                            }
                            fy_s = static_cast<double>(v_wyf(jm, i, k)) * du_dy;
                        }

                        const double base_k = static_cast<double>(v_wm(j, i, k)) * u_c +
                                              (fx_w - fx_e) * inv_dx +
                                              (fy_s - fy_n) * inv_dy;

                        if (nz_l <= 1) {
                            w_f32(j, i, 0) = static_cast<float>(base_k);
                            col_bw += rhs(j, i, 0) * base_k;
                            col_ww += base_k * base_k;
                            break;
                        }

                        double fk = 0.0;
                        if (any_slope) {
                            const double inv_dzc = (k == 0)
                                                       ? (1.0 / (z_next - z_cur))
                                                       : ((k == nz_l - 1) ? (1.0 / (z_cur - z_prev))
                                                                          : (1.0 / (z_next - z_prev)));
                            const double zf_k = -0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                            fk = zf_k * inv_dzc;
                        }
                        const double fv_cur = (k < nz_l - 1)
                                                  ? (static_cast<double>(v_wv(j, i, k)) * (u_next - u_c))
                                                  : 0.0;

                        double val_k = base_k + fv_prev - fv_cur;
                        if (k == 0) {
                            val_k -= fk;
                        } else {
                            const double w_prev = val_prev - fk;
                            w_f32(j, i, k - 1)  = static_cast<float>(w_prev);
                            col_bw += rhs(j, i, k - 1) * w_prev;
                            col_ww += w_prev * w_prev;
                            val_k += f_prev;
                            if (k == nz_l - 1) {
                                const double w_last = val_k + fk;
                                w_f32(j, i, k)      = static_cast<float>(w_last);
                                col_bw += rhs(j, i, k) * w_last;
                                col_ww += w_last * w_last;
                            }
                        }

                        val_prev = val_k;
                        f_prev   = fk;
                        fv_prev  = fv_cur;

                        z_prev = z_cur;
                        z_cur  = z_next;
                        if (k + 2 < nz_l) z_next = static_cast<double>(v_zs(j, i, k + 2));
                        u_cur = u_next;
                        if (k + 2 < nz_l) u_next = u(j, i, k + 2);
                    }
                }

                s_col(0, tid) = col_bw;
                s_col(1, tid) = col_ww;
            });
            team.team_barrier();

            if (team.team_rank() == 0) {
                double sbw = 0.0;
                double sww = 0.0;
                for (int tid = 0; tid < TEAM_COLS; ++tid) {
                    sbw += s_col(0, tid);
                    sww += s_col(1, tid);
                }
                d_tdot(t_idx, 0) = sbw;
                d_tdot(t_idx, 1) = sww;
            }
        });

    // Single-team 0-ULP deterministic reduction of d_tdot(0..n_teams-1) -> d_dot(0..1)
    constexpr int RED_THREADS = 256;
    using ScratchRed = Kokkos::View<double[2][RED_THREADS], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
    const size_t red_shmem = ScratchRed::shmem_size() + 64u;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    TeamPolicy red_policy(1, RED_THREADS);
#else
    TeamPolicy red_policy(1, 1);
#endif
    red_policy.set_scratch_size(0, Kokkos::PerTeam(red_shmem));
    Kokkos::parallel_for(
        "ffsl3d.warm_dot_reduce",
        red_policy,
        KOKKOS_LAMBDA(const TeamMember& team) {
            ScratchRed s_red(team.team_scratch(0));
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, RED_THREADS), [&](int r) {
                double lbw = 0.0;
                double lww = 0.0;
                for (int t = r; t < n_teams; t += RED_THREADS) {
                    lbw += d_tdot(t, 0);
                    lww += d_tdot(t, 1);
                }
                s_red(0, r) = lbw;
                s_red(1, r) = lww;
            });
            team.team_barrier();
            if (team.team_rank() == 0) {
                double tbw = 0.0;
                double tww = 0.0;
                for (int r = 0; r < RED_THREADS; ++r) {
                    tbw += s_red(0, r);
                    tww += s_red(1, r);
                }
                d_dot(0) = tbw;
                d_dot(1) = tww;
            }
        });
}

void Ffsl3DHelmholtz::apply_warm_alpha(const FfslView3D<double>& rhs,
                      const FfslView3D<double>& x_out,
                      const FfslView3D<float>& w_and_r_f32,
                      const View1D<double>& d_dot,
                      double damp_max) const {
    const int ny_l = ny, nx_l = nx, nz_l = nz;
    Kokkos::parallel_for(
        "ffsl3d.warm_apply_alpha",
        make_ffsl_policy_3d(ny_l, nx_l, nz_l),
        KOKKOS_LAMBDA(int j, int i, int k) {
            const double bw = d_dot(0);
            const double ww = d_dot(1);
            double alpha = (ww > 1.0e-30 && Kokkos::isfinite(bw) && Kokkos::isfinite(ww)) ? (bw / ww) : 0.0;
            if (alpha >  damp_max) alpha =  damp_max;
            if (alpha < -damp_max) alpha = -damp_max;
            if (!Kokkos::isfinite(alpha)) alpha = 0.0;
            x_out(j, i, k) *= alpha;
            w_and_r_f32(j, i, k) = static_cast<float>(rhs(j, i, k) - alpha * static_cast<double>(w_and_r_f32(j, i, k)));
        });
}

void Ffsl3DHelmholtz::snapshot_dphi_prev(const FfslView3D<double>& x_src,
                        const FfslView3D<BFloat16>& prev_dst) const {
    const int ny_l = ny, nx_l = nx, nz_l = nz;
    Kokkos::parallel_for(
        "ffsl3d.warm_snapshot_dphi",
        make_ffsl_policy_3d(ny_l, nx_l, nz_l),
        KOKKOS_LAMBDA(int j, int i, int k) {
            const float xf = static_cast<float>(x_src(j, i, k));
            prev_dst(j, i, k) = Kokkos::isfinite(xf) ? BFloat16(xf) : BFloat16(0.0f);
        });
}

void Ffsl3DHelmholtz::run_fused_chebyshev_body(const FfslView3D<double>& rhs,
                              const FfslView3D<double>& x_out,
                              const FfslView3D<float>& x32,
                              const FfslView3D<float>& r32,
                              int iters,
                              bool need_final_gz,
                              bool warm_active,
                              double warm_damp,
                              bool snapshot_warm) const {
    const int ny_l  = ny, nx_l = nx, nz_l = nz;
    const int n_loc = nz_l - m_split;
    const double d_c    = 0.5 * (cheb_lmax + cheb_lmin);
    const double c_c    = 0.5 * (cheb_lmax - cheb_lmin);
    const double inv_dc = 1.0 / d_c;

    FfslView3DUnmanaged<BFloat16> loc_rhs, loc_u;
    alias_bf16_loc_views(ny_l, nx_l, nz_l, n_loc, loc_rhs, loc_u);
    FfslView3DUnmanaged<float> fast_u_alt(s_tmp.data(), ny_l, nx_l, m_split);
    auto dx_f32 = s_xkm1;
    auto gz_f32 = s_gz;
    auto r_f32  = r32;

    const bool use_mixed_defect = (iters >= 4) && (x_out.data() != rhs.data()) &&
                                  (x32.data() != nullptr) && (r_f32.data() != nullptr);
    if (!use_mixed_defect) {
        auto xk = x_out;
        const bool need_dx0 = (iters > 1);
        const bool need_gz0 = (iters > 1) || need_final_gz;
        launch_P_fwd_sram(rhs, s_fast_rhs, loc_rhs);
        if (n_loc > 0) {
            launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
        }
        const auto fast_res0 = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);
        launch_P_bwd_fused_sram(fast_res0, loc_u, xk, xk, dx_f32, gz_f32, 1, inv_dc, 0.0, 0.0, need_dx0, need_gz0);

        double w_c = 0.0;
        for (int sw = 1; sw < iters; ++sw) {
            launch_H_res_P_fwd_sram(rhs, xk, gz_f32, s_fast_rhs, loc_rhs);
            if (n_loc > 0) {
                launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
            }
            const auto fast_res = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);
            if (sw == 1) {
                w_c = 1.0 / (d_c - 0.5 * c_c * c_c * inv_dc);
            } else {
                w_c = 1.0 / (d_c - 0.25 * c_c * c_c * w_c);
            }
            const double mom     = d_c * w_c - 1.0;
            const bool   need_dx = (sw + 1 < iters);
            const bool   need_gz = (sw + 1 < iters) || need_final_gz;
            launch_P_bwd_fused_sram(fast_res, loc_u, xk, xk, dx_f32, gz_f32, 2, inv_dc, w_c, mom, need_dx, need_gz);
        }
        if (snapshot_warm && dphi_prev_.data() != nullptr) {
            snapshot_dphi_prev(x_out, dphi_prev_);
        }
        return;
    }

    const bool do_warm = warm_active && (dphi_prev_.data() != nullptr) &&
                         (d_warm_dot_.extent(0) >= 2) && (d_warm_tdot_.data() != nullptr);
    if (do_warm) {
        // Device-optimal damped BF16 warm-start (ZERO host sync, 0-ULP deterministic, 100% CUDA Graph safe):
        //   x_0 = alpha* * BF16(dphi_prev_), r_0 = b - alpha* * H_64(BF16(dphi_prev_))
        //   where alpha* = clamp(dot(b, w) / dot(w, w), -warm_damp, +warm_damp) guarantees ||r_0||_2 <= ||b||_2!
        init_warm_start_x0(dphi_prev_, 1.0, x_out, gz_f32);
        compute_warm_Hx_dot(rhs, x_out, gz_f32, r_f32, d_warm_tdot_, d_warm_dot_);
        apply_warm_alpha(rhs, x_out, r_f32, d_warm_dot_, warm_damp);
    }

    // Steep-terrain continuous-Chebyshev mixed-precision fast path (kappa > 2.2, e.g. 5,000 m Rockies):
    //   - Preserves the FULL continuous degree-K Chebyshev polynomial T_K (avoiding the ~2x T_{K/2}^2
    //     restart penalty on high-kappa Rockies):
    //     cold: sw=0..iters-2 run in FP32, sw=iters-1 executes 1x exact FP64 H_64*x_out defect residual;
    //     warm: defect form x = x_0 + dx solves H*dx = r_0 (exact FP64 r_0 in r_f32) for sw=0..iters-2,
    //           accumulates x_{K-1} = x_0 + dx_{K-1} via mode=3 at penult, and executes exact FP64 H_64*x_out at last!
    //   - Smooth/flat (kappa <= 2.2) stays on 2-stage {2,3}/{3,3} FP64 defect correction so FP32 rounding
    //     is cleared mid-solve (achieving ~1e-6 accuracy even at 5 warm iters!).
    const bool steep_continuous = (iters >= 3 && iters <= 9) &&
                                  ((cheb_lmax / std::max(1.0e-6, cheb_lmin)) > 2.2);
    if (steep_continuous) {
        if (do_warm) {
            launch_P_fwd_sram<false>(r_f32, s_fast_rhs, loc_rhs);
        } else {
            launch_P_fwd_sram<true>(rhs, s_fast_rhs, loc_rhs, r_f32);
        }
        if (n_loc > 0) {
            launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
        }
        const auto fast_res0 = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);
        launch_P_bwd_fused_sram(fast_res0, loc_u, x32, x32, dx_f32, gz_f32, 1, inv_dc, 0.0, 0.0, true, true);

        double w_c = 0.0;
        for (int sw = 1; sw < iters; ++sw) {
            if (sw == 1) {
                w_c = 1.0 / (d_c - 0.5 * c_c * c_c * inv_dc);
            } else {
                w_c = 1.0 / (d_c - 0.25 * c_c * c_c * w_c);
            }
            const double mom = d_c * w_c - 1.0;

            const bool is_penult = (sw + 2 == iters);
            const bool is_last   = (sw + 1 == iters);
            if (!is_last) {
                launch_H_res_P_fwd_sram<false>(r_f32, x32, gz_f32, s_fast_rhs, loc_rhs);
            } else {
                launch_H_res_P_fwd_sram<false>(rhs, x_out, gz_f32, s_fast_rhs, loc_rhs);
            }
            if (n_loc > 0) {
                launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
            }
            const auto fast_res = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);

            if (is_penult) {
                launch_P_bwd_fused_sram(fast_res, loc_u, x32, x_out, dx_f32, gz_f32, do_warm ? 3 : 2, inv_dc, w_c, mom, true, true);
            } else if (is_last) {
                launch_P_bwd_fused_sram(fast_res, loc_u, x_out, x_out, dx_f32, gz_f32, 2, inv_dc, w_c, mom, false, need_final_gz);
            } else {
                launch_P_bwd_fused_sram(fast_res, loc_u, x32, x32, dx_f32, gz_f32, 2, inv_dc, w_c, mom, true, true);
            }
        }
        if (snapshot_warm && dphi_prev_.data() != nullptr) {
            snapshot_dphi_prev(x_out, dphi_prev_);
        }
        return;
    }

    // Partition total iters into stages of <= 4-5 FP32 sweeps separated by exact FP64 defect residuals:
    //   iters=6 -> {3,3}, iters=7 -> {3,4}, iters=8 -> {4,4}, iters=9 -> {4,5},
    //   iters=10 -> {4,3,3}, iters=12 -> {4,4,4}.
    const int n_stages = (iters <= 9) ? 2 : ((iters + 3) / 4);
    int rem = iters;
    for (int st = 0; st < n_stages; ++st) {
        const int stages_left = n_stages - st;
        const int ns = (st == 0 && iters == 8) ? 4 : (rem / stages_left);
        rem -= ns;

        const bool is_first_stage = (st == 0);
        const bool is_last_stage  = (st + 1 == n_stages);
        const bool from_zero      = is_first_stage && !do_warm;

        // Sweep 0 of stage st:
        // Cold P_fwd(rhs) + snapshot FP32 r_f32 = float(rhs)
        // Warm r_f32 ALREADY holds exact FP64 r_0 = b - alpha* H_64(x_prev) -> P_fwd(r_f32)
        //   - Stage st >= 1: EXACT FP64 defect residual r = rhs - H_64*x_out + snapshot r_f32 + P_fwd(r)
        if (is_first_stage) {
            if (do_warm) {
                launch_P_fwd_sram<false>(r_f32, s_fast_rhs, loc_rhs);
            } else {
                launch_P_fwd_sram<true>(rhs, s_fast_rhs, loc_rhs, r_f32);
            }
        } else {
            launch_H_res_P_fwd_sram<true>(rhs, x_out, gz_f32, s_fast_rhs, loc_rhs, r_f32);
        }
        if (n_loc > 0) {
            launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
        }
        const auto fast_res0 = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);

        if (ns == 1) {
            const bool need_gz = (!is_last_stage) || need_final_gz;
            launch_P_bwd_fused_sram(fast_res0, loc_u, x_out, x_out, dx_f32, gz_f32, from_zero ? 1 : 4, inv_dc, 0.0, 0.0, false, need_gz);
            continue;
        }

        launch_P_bwd_fused_sram(fast_res0, loc_u, x32, x32, dx_f32, gz_f32, 1, inv_dc, 0.0, 0.0, true, true);

        // Sweeps 1 .. ns - 1: 100% FP32 H*x32 + FP32 x32!
        double w_c = 0.0;
        for (int sw = 1; sw < ns; ++sw) {
            launch_H_res_P_fwd_sram<false>(r_f32, x32, gz_f32, s_fast_rhs, loc_rhs);
            if (n_loc > 0) {
                launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
            }
            const auto fast_res = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);

            if (sw == 1) {
                w_c = 1.0 / (d_c - 0.5 * c_c * c_c * inv_dc);
            } else {
                w_c = 1.0 / (d_c - 0.25 * c_c * c_c * w_c);
            }
            const double mom = d_c * w_c - 1.0;
            const bool is_stage_end = (sw + 1 == ns);

            if (!is_stage_end) {
                launch_P_bwd_fused_sram(fast_res, loc_u, x32, x32, dx_f32, gz_f32, 2, inv_dc, w_c, mom, true, true);
            } else {
                const bool need_gz = (!is_last_stage) || need_final_gz;
                launch_P_bwd_fused_sram(fast_res, loc_u, x32, x_out, dx_f32, gz_f32, from_zero ? 2 : 3, inv_dc, w_c, mom, false, need_gz);
            }
        }
    }
    if (snapshot_warm && dphi_prev_.data() != nullptr) {
        snapshot_dphi_prev(x_out, dphi_prev_);
    }
}

void Ffsl3DHelmholtz::run_defect_refinement_2(const FfslView3D<double>& rhs,
                             const FfslView3D<double>& x_out,
                             const FfslView3D<float>& x32,
                             const FfslView3D<float>& r32,
                             bool need_final_gz,
                             bool snapshot_warm) const {
    const int ny_l  = ny, nx_l = nx, nz_l = nz;
    const int n_loc = nz_l - m_split;
    const double d_c    = 0.5 * (cheb_lmax + cheb_lmin);
    const double c_c    = 0.5 * (cheb_lmax - cheb_lmin);
    const double inv_dc = 1.0 / d_c;
    const double w_c    = 1.0 / (d_c - 0.5 * c_c * c_c * inv_dc);
    const double mom    = d_c * w_c - 1.0;

    FfslView3DUnmanaged<BFloat16> loc_rhs, loc_u;
    alias_bf16_loc_views(ny_l, nx_l, nz_l, n_loc, loc_rhs, loc_u);
    FfslView3DUnmanaged<float> fast_u_alt(s_tmp.data(), ny_l, nx_l, m_split);
    auto dx_f32 = s_xkm1;
    auto gz_f32 = s_gz;

    // Sweep 0: exact FP64 defect residual r = rhs - H_64*x_out -> FP32 x32
    launch_H_res_P_fwd_sram<true>(rhs, x_out, gz_f32, s_fast_rhs, loc_rhs, r32);
    if (n_loc > 0) {
        launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
    }
    const auto fast_res0 = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);
    launch_P_bwd_fused_sram(fast_res0, loc_u, x32, x32, dx_f32, gz_f32, 1, inv_dc, 0.0, 0.0, true, true);

    // Sweep 1: second Chebyshev step + accumulate into FP64 x_out
    launch_H_res_P_fwd_sram<false>(r32, x32, gz_f32, s_fast_rhs, loc_rhs);
    if (n_loc > 0) {
        launch_fused_sram_cheb_loc<float, 32, BFloat16, true>(loc_rhs, loc_u);
    }
    const auto fast_res1 = mg2d.solve_batched_out(d_kappa2_f32, s_fast_rhs, s_fast_u, fast_u_alt, mg_vcycles);
    launch_P_bwd_fused_sram(fast_res1, loc_u, x32, x_out, dx_f32, gz_f32, 3, inv_dc, w_c, mom, false, need_final_gz);

    if (snapshot_warm && dphi_prev_.data() != nullptr) {
        snapshot_dphi_prev(x_out, dphi_prev_);
    }
}

double Ffsl3DHelmholtz::solve_fused_chebyshev(const FfslView3D<double>& rhs,
                             const FfslView3D<double>& x_out,
                             int n_iters,
                             bool fp16_local,
                             bool compute_final_res,
                             const FfslView3D<float>& ext_loc_u,
                             bool keep_final_gz,
                             const FfslView3D<float>& ext_r32) const {
    const int ny_l = ny, nx_l = nx, nz_l = nz;
    const int cold_iters = (n_iters > 0) ? n_iters : settings.cheb_outer_iters;

    double n0 = 1.0;
    if (compute_final_res) {
        n0 = norm3d(rhs);
        if (!std::isfinite(n0)) {
            reset_warm_start();
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (n0 == 0.0) {
            Kokkos::deep_copy(x_out, 0.0);
            if (keep_final_gz) Kokkos::deep_copy(s_gz, 0.0f);
            reset_warm_start();
            last_iters_used_ = 0;
            return 0.0;
        }
    }

    const double d_c = 0.5 * (cheb_lmax + cheb_lmin);
    const double c_c = 0.5 * (cheb_lmax - cheb_lmin);
    const double inv_dc = 1.0 / d_c;

    auto xk = x_out;

    if (fp16_local) {
        const bool need_final_gz = compute_final_res || keep_final_gz;
        const double kappa       = cheb_lmax / std::max(1.0e-6, cheb_lmin);
        const bool warm_enabled  = settings.helm_warm_start && warm_start_allowed_ &&
                                   (settings.helm_warm_damp > 0.0f) &&
                                   (cold_iters >= 4) && (x_out.data() != rhs.data()) &&
                                   (kappa <= 3.15);
        const float warm_damp    = std::max(0.0f, std::min(1.0f, settings.helm_warm_damp));
        bool warm_active         = false;
        bool snapshot_warm       = false;
        int  iters               = cold_iters;

        if (warm_enabled) {
            const void* cur_rhs_ptr  = static_cast<const void*>(rhs.data());
            const void* cur_x_ptr    = static_cast<const void*>(x_out.data());
            const bool  same_bufs    = (warm_rhs_ptr_ == cur_rhs_ptr) && (warm_x_ptr_ == cur_x_ptr);
            const bool  foreign_bufs = (warm_rhs_ptr_ != nullptr || warm_x_ptr_ != nullptr) && !same_bufs;

            if (foreign_bufs) {
                reset_warm_start();
            } else {
                const int n_warm_teams = ((ny_l + WARM_DOT_JT - 1) / WARM_DOT_JT) *
                                         ((nx_l + WARM_DOT_IT - 1) / WARM_DOT_IT);
                if (static_cast<int>(dphi_prev_.extent(0)) != ny_l ||
                    static_cast<int>(dphi_prev_.extent(1)) != nx_l ||
                    static_cast<int>(dphi_prev_.extent(2)) != nz_l ||
                    static_cast<int>(d_warm_tdot_.extent(0)) != n_warm_teams) {
                    dphi_prev_   = FfslView3D<BFloat16>("ffsl3d.dphi_prev", ny_l, nx_l, nz_l);
                    d_warm_tdot_ = View2D<double>("ffsl3d.d_warm_tdot", n_warm_teams, 2);
                    reset_warm_start();
                    reset_cuda_graph_cache();
                }

                bool jump_too_large = false;
                if (warm_valid_ && compute_final_res && warm_rhs_norm_ > 0.0) {
                    const double ratio = n0 / warm_rhs_norm_;
                    if (ratio < 0.25 || ratio > 4.0) {
                        jump_too_large = true;
                    }
                }

                if (warm_valid_ && same_bufs && !jump_too_large) {
                    warm_active = true;
                    if (settings.cheb_outer_iters_warm > 0) {
                        int wi = std::max(4, std::min(cold_iters, settings.cheb_outer_iters_warm));
                        if (kappa <= 2.2) {
                            // Smooth/flat (kappa <= 2.2) keeps 2-stage {3,3} (wi=6) FP64 defect correction so
                            // SM90 BF16 Tensor Core local modes maintain ~2e-6 accuracy even on 100 K/km inversions!
                            wi = std::min(cold_iters, std::max(6, wi));
                        } else {
                            // Steep Rockies (kappa > 2.2): 7 iters on first spin-up warm step,
                            // then 6 continuous Chebyshev iters in steady state (warm_streak_ >= 1)!
                            const int target_steep = (warm_streak_ >= 1) ? 6 : 7;
                            wi = std::max(wi, std::min(cold_iters, target_steep));
                        }
                        iters = wi;
                    }
                }
                snapshot_warm = true;
                warm_rhs_ptr_ = cur_rhs_ptr;
                warm_x_ptr_   = cur_x_ptr;
            }
        } else if (warm_valid_) {
            reset_warm_start();
        }

        FfslView3D<float> x32;
        const bool has_ext = (static_cast<int>(ext_loc_u.extent(0)) == ny_l) &&
                             (static_cast<int>(ext_loc_u.extent(1)) == nx_l) &&
                             (static_cast<int>(ext_loc_u.extent(2)) == nz_l);
        if (has_ext) {
            x32 = ext_loc_u;
        } else if (iters >= 4 && x_out.data() != rhs.data()) {
            if (static_cast<int>(s_x32_fb.extent(0)) != ny_l ||
                static_cast<int>(s_x32_fb.extent(1)) != nx_l ||
                static_cast<int>(s_x32_fb.extent(2)) != nz_l) {
                s_x32_fb = FfslView3D<float>("ffsl3d.s_x32_fb", ny_l, nx_l, nz_l);
                reset_cuda_graph_cache();
            }
            x32 = s_x32_fb;
        }

        FfslView3D<float> r32;
        const bool has_ext_r32 = (static_cast<int>(ext_r32.extent(0)) == ny_l) &&
                                 (static_cast<int>(ext_r32.extent(1)) == nx_l) &&
                                 (static_cast<int>(ext_r32.extent(2)) == nz_l) &&
                                 (ext_r32.data() != nullptr) &&
                                 (ext_r32.data() != x32.data());
        const bool has_bound_r32 = (!has_ext_r32) &&
                                   (static_cast<int>(ext_r32_bound_.extent(0)) == ny_l) &&
                                   (static_cast<int>(ext_r32_bound_.extent(1)) == nx_l) &&
                                   (static_cast<int>(ext_r32_bound_.extent(2)) == nz_l) &&
                                   (ext_r32_bound_.data() != nullptr) &&
                                   (ext_r32_bound_.data() != x32.data());
        if (has_ext_r32) {
            r32 = ext_r32;
        } else if (has_bound_r32) {
            r32 = ext_r32_bound_;
        } else if (iters >= 4 && x_out.data() != rhs.data()) {
            if (static_cast<int>(s_r32.extent(0)) != ny_l ||
                static_cast<int>(s_r32.extent(1)) != nx_l ||
                static_cast<int>(s_r32.extent(2)) != nz_l) {
                s_r32 = FfslView3D<float>("ffsl3d.s_r32", ny_l, nx_l, nz_l);
                reset_cuda_graph_cache();
            }
            r32 = s_r32;
        }

        last_iters_used_ = iters;
        bool launched_graph = false;

#if defined(KOKKOS_ENABLE_CUDA)
        static const bool graph_enabled = []() {
            const char* env = std::getenv("ECHO_HELM_NO_GRAPH");
            return !(env && env[0] == '1');
        }();
        // Capture steady-state path only (warm graph when warm_enabled, cold graph otherwise)
        // so rare one-off cold/post-DA steps never evict the cached warm CUDA Graph!
        const bool allow_graph = (!warm_enabled) || warm_active;
        if (graph_enabled && allow_graph && cuda_graph_cache_ && !cuda_graph_cache_->disabled) {
            auto& gc = *cuda_graph_cache_;
            cudaStream_t stream = ExecSpace().cuda_stream();
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            const bool outer_capturing =
                (stream != nullptr) &&
                (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess) &&
                (cap_st != cudaStreamCaptureStatusNone);
            if (stream != nullptr && !outer_capturing) {
                const void* dprev_ptr = snapshot_warm ? static_cast<const void*>(dphi_prev_.data()) : nullptr;
                const bool match = gc.captured &&
                                   gc.rhs_ptr       == static_cast<const void*>(rhs.data()) &&
                                   gc.x_out_ptr     == static_cast<const void*>(x_out.data()) &&
                                   gc.x32_ptr       == static_cast<const void*>(x32.data()) &&
                                   gc.r32_ptr       == static_cast<const void*>(r32.data()) &&
                                   gc.dphi_prev_ptr == dprev_ptr &&
                                   gc.iters         == iters &&
                                   gc.mg_vcycles    == mg_vcycles &&
                                   gc.cheb_lmin     == cheb_lmin &&
                                   gc.cheb_lmax     == cheb_lmax &&
                                   gc.need_gz       == need_final_gz &&
                                   gc.warm_active   == warm_active &&
                                   gc.warm_damp     == warm_damp &&
                                   gc.snapshot_warm == snapshot_warm;
                if (match) {
                    if (cudaGraphLaunch(gc.exec, stream) == cudaSuccess) {
                        launched_graph = true;
                    } else {
                        cudaGetLastError();
                        gc.reset();
                        gc.disabled = true;
                    }
                } else if (!gc.warmed_up || gc.warm_active != warm_active) {
                    // Warm up Kokkos TeamPolicy cudaFuncSetAttribute & scratch pools for this mode
                    // before stream capture (illegal to call cudaFuncSetAttribute inside capture!)
                    run_fused_chebyshev_body(rhs, x_out, x32, r32, iters, need_final_gz,
                                             warm_active, static_cast<double>(warm_damp), snapshot_warm);
                    gc.warm_active = warm_active;
                    gc.warmed_up   = true;
                    launched_graph = true;
                } else {
                    gc.reset();
                    Kokkos::fence();
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        run_fused_chebyshev_body(rhs, x_out, x32, r32, iters, need_final_gz,
                                                 warm_active, static_cast<double>(warm_damp), snapshot_warm);
                        cudaError_t end_err = cudaStreamEndCapture(stream, &gc.graph);
                        if (end_err == cudaSuccess && gc.graph != nullptr) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                            cudaError_t inst_err = cudaGraphInstantiate(&gc.exec, gc.graph, 0);
#else
                            cudaError_t inst_err = cudaGraphInstantiate(&gc.exec, gc.graph, nullptr, nullptr, 0);
#endif
                            if (inst_err == cudaSuccess && gc.exec != nullptr) {
                                gc.rhs_ptr       = static_cast<const void*>(rhs.data());
                                gc.x_out_ptr     = static_cast<const void*>(x_out.data());
                                gc.x32_ptr       = static_cast<const void*>(x32.data());
                                gc.r32_ptr       = static_cast<const void*>(r32.data());
                                gc.dphi_prev_ptr = dprev_ptr;
                                gc.iters         = iters;
                                gc.mg_vcycles    = mg_vcycles;
                                gc.cheb_lmin     = cheb_lmin;
                                gc.cheb_lmax     = cheb_lmax;
                                gc.need_gz       = need_final_gz;
                                gc.warm_active   = warm_active;
                                gc.warm_damp     = warm_damp;
                                gc.snapshot_warm = snapshot_warm;
                                gc.captured      = true;
                                if (cudaGraphLaunch(gc.exec, stream) == cudaSuccess) {
                                    launched_graph = true;
                                }
                            }
                        }
                        if (!launched_graph) {
                            cudaGetLastError();
                            gc.reset();
                            gc.disabled = true;
                        }
                    } else {
                        cudaGetLastError();
                        gc.disabled = true;
                    }
                }
            }
        }
#endif
        if (!launched_graph) {
            run_fused_chebyshev_body(rhs, x_out, x32, r32, iters, need_final_gz,
                                     warm_active, static_cast<double>(warm_damp), snapshot_warm);
        }

        if (snapshot_warm) {
            if (warm_active) {
                ++warm_streak_;
            } else {
                warm_streak_ = 0;
            }
            warm_valid_    = true;
            warm_rhs_norm_ = compute_final_res ? n0 : 0.0;
        }

        if (!compute_final_res) return 0.0;
        double rel = compute_H_res_norm_fused(rhs, x_out, s_gz) / n0;
        if (warm_active && std::isfinite(rel) && rel > 2.5e-4 &&
            x32.data() != nullptr && r32.data() != nullptr && x_out.data() != rhs.data()) {
            run_defect_refinement_2(rhs, x_out, x32, r32, need_final_gz, snapshot_warm);
            last_iters_used_ += 2;
            rel = compute_H_res_norm_fused(rhs, x_out, s_gz) / n0;
        }
        if (!std::isfinite(rel)) {
            reset_warm_start();
        }
        return rel;
    }

    // Exact FP64 local-mode Chebyshev path (fp16_local == false, diagnostic/test path)
    const int iters = cold_iters;
    last_iters_used_ = iters;
    FfslView3D<double> xkm1("ffsl3d.cheb_xkm1_d", ny_l, nx_l, nz_l);
    FfslView3D<double> tmp("ffsl3d.cheb_tmp_d", ny_l, nx_l, nz_l);
    apply_P_inv(rhs, tmp, false);
    Kokkos::parallel_for(
        "ffsl3d.cheb_init",
        make_ffsl_policy_3d(ny_l, nx_l, nz_l),
        KOKKOS_LAMBDA(int j, int i, int k) {
            xk(j, i, k)   = tmp(j, i, k) * inv_dc;
            xkm1(j, i, k) = 0.0;
        });

    double w_c = 0.0;
    for (int sw = 1; sw < iters; ++sw) {
        apply_H(xk, tmp);
        Kokkos::parallel_for(
            "ffsl3d.cheb_res",
            make_ffsl_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k) {
                tmp(j, i, k) = rhs(j, i, k) - tmp(j, i, k);
            });
        apply_P_inv(tmp, tmp, false);

        if (sw == 1) {
            w_c = 1.0 / (d_c - 0.5 * c_c * c_c * inv_dc);
        } else {
            w_c = 1.0 / (d_c - 0.25 * c_c * c_c * w_c);
        }
        const double mom = d_c * w_c - 1.0;

        Kokkos::parallel_for(
            "ffsl3d.cheb_update",
            make_ffsl_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k) {
                const double cur  = xk(j, i, k);
                const double prev = xkm1(j, i, k);
                xkm1(j, i, k) = cur;
                xk(j, i, k)   = cur + w_c * tmp(j, i, k) + mom * (cur - prev);
            });
    }

    if (keep_final_gz) apply_grad_z(x_out, s_gz);
    if (!compute_final_res) return 0.0;
    FfslView3D<double> gz_d("ffsl3d.cheb_gz_d", ny_l, nx_l, nz_l);
    apply_grad_z(x_out, gz_d);
    return compute_H_res_norm_fused(rhs, x_out, gz_d) / n0;
}

double Ffsl3DHelmholtz::solve_pcg_fp64(const FfslView3D<double>& rhs,
                      const FfslView3D<double>& x_out,
                      int max_iters,
                      double rel_tol,
                      bool fp16_local,
                      int* iters_out) const {
    const int ny_l = ny, nx_l = nx, nz_l = nz;
    const double n0 = norm3d(rhs);
    if (!std::isfinite(n0)) {
        if (iters_out) *iters_out = 0;
        return std::numeric_limits<double>::quiet_NaN();
    }
    Kokkos::deep_copy(x_out, 0.0);
    if (iters_out) *iters_out = 0;
    if (n0 == 0.0) return 0.0;

    FfslView3D<double> r("ffsl3d.pcg_r", ny_l, nx_l, nz_l);
    FfslView3D<double> q("ffsl3d.pcg_q", ny_l, nx_l, nz_l);
    auto z = q;
    FfslView3D<double> p("ffsl3d.pcg_p", ny_l, nx_l, nz_l);

    Kokkos::deep_copy(r, rhs);
    apply_P_inv(r, z, fp16_local);
    Kokkos::deep_copy(p, z);
    double rz = dot3d(r, z);

    int it_done = 0;
    for (int it = 0; it < max_iters; ++it) {
        ++it_done;
        apply_H(p, q);
        const double pq = dot3d(p, q);
        if (pq <= 0.0) break;
        const double alpha = rz / pq;

        Kokkos::parallel_for(
            "ffsl3d.pcg_upd",
            make_ffsl_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k) {
                x_out(j, i, k) += alpha * p(j, i, k);
                r(j, i, k)     -= alpha * q(j, i, k);
            });

        const double rel = norm3d(r) / n0;
        if (rel <= rel_tol) break;

        apply_P_inv(r, z, fp16_local);
        const double rz_new = dot3d(r, z);
        const double beta   = rz_new / std::max(1.0e-300, rz);
        Kokkos::parallel_for(
            "ffsl3d.pcg_p",
            make_ffsl_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k) {
                p(j, i, k) = z(j, i, k) + beta * p(j, i, k);
            });
        rz = rz_new;
    }
    if (iters_out) *iters_out = it_done;

    apply_H(x_out, q);
    Kokkos::parallel_for(
        "ffsl3d.pcg_true_res",
        make_ffsl_policy_3d(ny_l, nx_l, nz_l),
        KOKKOS_LAMBDA(int j, int i, int k) {
            q(j, i, k) = rhs(j, i, k) - q(j, i, k);
        });
    return norm3d(q) / n0;
}

void Ffsl3DHelmholtz::estimate_preconditioned_spectrum(double& lmin_out, double& lmax_out,
                                      int lanczos_steps,
                                      bool fp16_local,
                                      const FfslView3D<double>& ext_q_cur,
                                      const FfslView3D<double>& ext_hq_cur) const {
    const int ny_l = ny, nx_l = nx, nz_l = nz;
    const int64_t n_tot = static_cast<int64_t>(ny_l) * static_cast<int64_t>(nx_l) * static_cast<int64_t>(nz_l);
    const int m = static_cast<int>(std::min<int64_t>(n_tot, static_cast<int64_t>(std::max(4, lanczos_steps))));

    auto q_prev = s_xkm1;  // FP32 q_{s-1} keeps init VRAM lean (< 4 GiB temporary even on 491.5M cells!)
    const bool has_ext_q = (static_cast<int>(ext_q_cur.extent(0)) == ny_l &&
                            static_cast<int>(ext_q_cur.extent(1)) == nx_l &&
                            static_cast<int>(ext_q_cur.extent(2)) == nz_l);
    const bool has_ext_hq = (static_cast<int>(ext_hq_cur.extent(0)) == ny_l &&
                             static_cast<int>(ext_hq_cur.extent(1)) == nx_l &&
                             static_cast<int>(ext_hq_cur.extent(2)) == nz_l);
    FfslView3D<double> q_cur  = has_ext_q  ? ext_q_cur  : FfslView3D<double>("ffsl3d.lan_q", ny_l, nx_l, nz_l);
    FfslView3D<double> hq_cur = has_ext_hq ? ext_hq_cur : FfslView3D<double>("ffsl3d.lan_hq", ny_l, nx_l, nz_l);
    FfslView3D<double> w_vec("ffsl3d.lan_w", ny_l, nx_l, nz_l);

    // Deterministic on-device pseudo-random vector (zero 3D host allocation!)
    Kokkos::parallel_for(
        "ffsl3d.lan_seed",
        make_ffsl_policy_3d(ny_l, nx_l, nz_l),
        KOKKOS_LAMBDA(int j, int i, int k) {
            uint64_t x = (static_cast<uint64_t>(j) * static_cast<uint64_t>(nx_l) +
                          static_cast<uint64_t>(i)) * static_cast<uint64_t>(nz_l) +
                         static_cast<uint64_t>(k) + 20261215ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x = x ^ (x >> 31);
            const double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
            q_cur(j, i, k)  = 2.0 * u - 1.0;
            q_prev(j, i, k) = 0.0f;
        });

    apply_H_with_gz(q_cur, hq_cur, s_gz);
    const double hnorm0 = std::sqrt(std::max(1.0e-300, dot3d(q_cur, hq_cur)));
    const double inv_h0 = 1.0 / hnorm0;
    Kokkos::parallel_for(
        "ffsl3d.lan_norm0",
        make_ffsl_policy_3d(ny_l, nx_l, nz_l),
        KOKKOS_LAMBDA(int j, int i, int k) {
            q_cur(j, i, k)  *= inv_h0;
            hq_cur(j, i, k) *= inv_h0;
        });

    std::vector<double> alpha_l;
    std::vector<double> beta_l;
    double beta_prev = 0.0;

    for (int s = 0; s < m; ++s) {
        // Use exact FP32 Q_z/Q_z^T (use_bf16_wmma=false) in one-time init Lanczos to avoid
        // SM80+ BF16 WMMA non-symmetry ghost-eigenvalue drift with 0 B extra VRAM and 0 solver cost.
        apply_P_inv(hq_cur, w_vec, fp16_local, /*use_bf16_wmma=*/false);
        const double a_s = dot3d(w_vec, hq_cur);
        alpha_l.push_back(a_s);

        Kokkos::parallel_for(
            "ffsl3d.lan_orth",
            make_ffsl_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k) {
                w_vec(j, i, k) -= a_s * q_cur(j, i, k) + beta_prev * static_cast<double>(q_prev(j, i, k));
            });

        // Reuse hq_cur for H*w_vec (hq_cur is dead after dot3d above -> ZERO tmp_d allocation!)
        apply_H_with_gz(w_vec, hq_cur, s_gz);
        const double b2 = dot3d(w_vec, hq_cur);
        if (b2 <= 1.0e-26) break;
        const double b_s = std::sqrt(b2);
        beta_l.push_back(b_s);

        const double inv_b = 1.0 / b_s;
        Kokkos::parallel_for(
            "ffsl3d.lan_step",
            make_ffsl_policy_3d(ny_l, nx_l, nz_l),
            KOKKOS_LAMBDA(int j, int i, int k) {
                q_prev(j, i, k) = static_cast<float>(q_cur(j, i, k));
                q_cur(j, i, k)  = w_vec(j, i, k) * inv_b;
                hq_cur(j, i, k) *= inv_b;
            });
        beta_prev = b_s;
    }

    const int k_dim = static_cast<int>(alpha_l.size());
    std::vector<double> T(static_cast<size_t>(k_dim) * static_cast<size_t>(k_dim), 0.0);
    for (int s = 0; s < k_dim; ++s) {
        T[static_cast<size_t>(s) * k_dim + s] = alpha_l[static_cast<size_t>(s)];
        if (s < k_dim - 1) {
            T[static_cast<size_t>(s) * k_dim + (s + 1)] = beta_l[static_cast<size_t>(s)];
            T[static_cast<size_t>(s + 1) * k_dim + s]   = beta_l[static_cast<size_t>(s)];
        }
    }

    std::vector<double> evals, evecs;
    jacobi_symmetric_eigen(k_dim, T, evals, evecs);
    lmin_out = *std::min_element(evals.begin(), evals.end());
    lmax_out = *std::max_element(evals.begin(), evals.end());
}

double Ffsl3DHelmholtz::symmetry_error() const {
    const int ny_l = ny, nx_l = nx, nz_l = nz;
    FfslView3D<double> u("ffsl3d.sym_u", ny_l, nx_l, nz_l);
    FfslView3D<double> v("ffsl3d.sym_v", ny_l, nx_l, nz_l);
    FfslView3D<double> hu("ffsl3d.sym_hu", ny_l, nx_l, nz_l);
    FfslView3D<double> hv("ffsl3d.sym_hv", ny_l, nx_l, nz_l);

    std::mt19937_64 rng(424242ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    auto h_u = Kokkos::create_mirror_view(u);
    auto h_v = Kokkos::create_mirror_view(v);
    for (int j = 0; j < ny_l; ++j)
        for (int i = 0; i < nx_l; ++i)
            for (int k = 0; k < nz_l; ++k) {
                h_u(j, i, k) = nd(rng);
                h_v(j, i, k) = nd(rng);
            }
    Kokkos::deep_copy(u, h_u);
    Kokkos::deep_copy(v, h_v);

    apply_H(u, hu);
    apply_H(v, hv);
    const double u_hv = dot3d(u, hv);
    const double hu_v = dot3d(hu, v);
    const double denom = std::max(1.0e-30, norm3d(u) * norm3d(hv));
    return std::abs(u_hv - hu_v) / denom;
}

namespace {

template <typename GzView>
void apply_grad_z_impl(const Ffsl3DHelmholtz& self, const FfslView3D<double>& u, const GzView& gz) {
    const int ny_l = self.ny, nx_l = self.nx, nz_l = self.nz;
    using GzT = typename GzView::non_const_value_type;
    auto v_zs = self.z_s;
    Kokkos::parallel_for(
        "ffsl3d.grad_z",
        make_ffsl_policy_2d(ny_l, nx_l),
        KOKKOS_LAMBDA(int j, int i) {
            if (nz_l <= 1) {
                gz(j, i, 0) = GzT(0);
                return;
            }
            gz(j, i, 0) = static_cast<GzT>((u(j, i, 1) - u(j, i, 0)) * helm_inv_dz_c(v_zs, j, i, 0, nz_l));
            for (int k = 1; k < nz_l - 1; ++k) {
                gz(j, i, k) = static_cast<GzT>((u(j, i, k + 1) - u(j, i, k - 1)) * helm_inv_dz_c(v_zs, j, i, k, nz_l));
            }
            gz(j, i, nz_l - 1) = static_cast<GzT>((u(j, i, nz_l - 1) - u(j, i, nz_l - 2)) * helm_inv_dz_c(v_zs, j, i, nz_l - 1, nz_l));
        });
}

template <typename GzView>
void apply_H_with_gz_impl(const Ffsl3DHelmholtz& self, const FfslView3D<double>& u,
                          const FfslView3D<double>& out, const GzView& gz) {
    const int ny_l = self.ny, nx_l = self.nx, nz_l = self.nz;
    const bool per_x = self.periodic_x;
    const bool per_y = self.periodic_y;
    const double inv_dx = 1.0 / self.dx;
    const double inv_dy = 1.0 / self.dy;

    auto v_zs  = self.z_s;
    auto v_wm  = self.wm;
    auto v_wv  = self.wv;
    auto v_wxf = self.wxf;
    auto v_wyf = self.wyf;

    apply_grad_z_impl(self, u, gz);

    Kokkos::parallel_for(
        "ffsl3d.H_fused",
        make_ffsl_policy_2d(ny_l, nx_l),
        KOKKOS_LAMBDA(int j, int i) {
            const int im = (i == 0) ? (nx_l - 1) : (i - 1);
            const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
            const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
            const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
            const bool has_e = per_x || (i < nx_l - 1);
            const bool has_w = per_x || (i > 0);
            const bool has_n = per_y || (j < ny_l - 1);
            const bool has_s = per_y || (j > 0);

            double val_prev = 0.0;
            double f_prev   = 0.0;
            double fv_prev  = 0.0;

            for (int k = 0; k < nz_l; ++k) {
                const double u_c  = u(j, i, k);
                const double z_c  = static_cast<double>(v_zs(j, i, k));
                const double gz_c = static_cast<double>(gz(j, i, k));

                double fx_e = 0.0, fx_w = 0.0, fy_n = 0.0, fy_s = 0.0;
                double zx_e = 0.0, zx_w = 0.0, zy_n = 0.0, zy_s = 0.0;

                if (has_e) {
                    zx_e = (static_cast<double>(v_zs(j, ip, k)) - z_c) * inv_dx;
                    const double du_dx = (u(j, ip, k) - u_c) * inv_dx -
                                         zx_e * 0.5 * (gz_c + static_cast<double>(gz(j, ip, k)));
                    fx_e = static_cast<double>(v_wxf(j, i, k)) * du_dx;
                }
                if (has_w) {
                    zx_w = (z_c - static_cast<double>(v_zs(j, im, k))) * inv_dx;
                    const double du_dx = (u_c - u(j, im, k)) * inv_dx -
                                         zx_w * 0.5 * (static_cast<double>(gz(j, im, k)) + gz_c);
                    fx_w = static_cast<double>(v_wxf(j, im, k)) * du_dx;
                }
                if (has_n) {
                    zy_n = (static_cast<double>(v_zs(jp, i, k)) - z_c) * inv_dy;
                    const double du_dy = (u(jp, i, k) - u_c) * inv_dy -
                                         zy_n * 0.5 * (gz_c + static_cast<double>(gz(jp, i, k)));
                    fy_n = static_cast<double>(v_wyf(j, i, k)) * du_dy;
                }
                if (has_s) {
                    zy_s = (z_c - static_cast<double>(v_zs(jm, i, k))) * inv_dy;
                    const double du_dy = (u_c - u(jm, i, k)) * inv_dy -
                                         zy_s * 0.5 * (static_cast<double>(gz(jm, i, k)) + gz_c);
                    fy_s = static_cast<double>(v_wyf(jm, i, k)) * du_dy;
                }

                const double base_k = static_cast<double>(v_wm(j, i, k)) * u_c +
                                      (fx_w - fx_e) * inv_dx +
                                      (fy_s - fy_n) * inv_dy;

                if (nz_l <= 1) {
                    out(j, i, 0) = base_k;
                    return;
                }

                const double zf_k   = -0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                const double fk     = zf_k * helm_inv_dz_c(v_zs, j, i, k, nz_l);
                const double fv_cur = (k < nz_l - 1)
                                          ? (static_cast<double>(v_wv(j, i, k)) * (u(j, i, k + 1) - u_c))
                                          : 0.0;

                double val_k = base_k + fv_prev - fv_cur;
                if (k == 0) {
                    val_k -= fk;
                } else {
                    out(j, i, k - 1) = val_prev - fk;
                    val_k += f_prev;
                    if (k == nz_l - 1) {
                        out(j, i, k) = val_k + fk;
                    }
                }
                val_prev = val_k;
                f_prev   = fk;
                fv_prev  = fv_cur;
            }
        });
}

template <typename GzView>
double compute_H_res_norm_fused_impl(const Ffsl3DHelmholtz& self, const FfslView3D<double>& rhs,
                                     const FfslView3D<double>& u, const GzView& gz) {
    const int ny_l = self.ny, nx_l = self.nx, nz_l = self.nz;
    const bool per_x = self.periodic_x;
    const bool per_y = self.periodic_y;
    const double inv_dx = 1.0 / self.dx;
    const double inv_dy = 1.0 / self.dy;

    auto v_zs  = self.z_s;
    auto v_wm  = self.wm;
    auto v_wv  = self.wv;
    auto v_wxf = self.wxf;
    auto v_wyf = self.wyf;

    double sum_sq = 0.0;
    Kokkos::parallel_reduce(
        "ffsl3d.H_final_res_norm",
        make_ffsl_policy_2d(ny_l, nx_l),
        KOKKOS_LAMBDA(int j, int i, double& lsum) {
            const int im = (i == 0) ? (nx_l - 1) : (i - 1);
            const int ip = (i + 1 == nx_l) ? 0 : (i + 1);
            const int jm = (j == 0) ? (ny_l - 1) : (j - 1);
            const int jp = (j + 1 == ny_l) ? 0 : (j + 1);
            const bool has_e = per_x || (i < nx_l - 1);
            const bool has_w = per_x || (i > 0);
            const bool has_n = per_y || (j < ny_l - 1);
            const bool has_s = per_y || (j > 0);

            const bool ana = v_zs.use_analytic;
            const float h1_c = ana ? v_zs.h1_2d(j, i) : 0.0f;
            const float h2_c = ana ? v_zs.h2_2d(j, i) : 0.0f;
            const float h1_e = (ana && has_e) ? v_zs.h1_2d(j, ip) : h1_c;
            const float h2_e = (ana && has_e) ? v_zs.h2_2d(j, ip) : h2_c;
            const float h1_w = (ana && has_w) ? v_zs.h1_2d(j, im) : h1_c;
            const float h2_w = (ana && has_w) ? v_zs.h2_2d(j, im) : h2_c;
            const float h1_n = (ana && has_n) ? v_zs.h1_2d(jp, i) : h1_c;
            const float h2_n = (ana && has_n) ? v_zs.h2_2d(jp, i) : h2_c;
            const float h1_s = (ana && has_s) ? v_zs.h1_2d(jm, i) : h1_c;
            const float h2_s = (ana && has_s) ? v_zs.h2_2d(jm, i) : h2_c;
            const bool flat_e = ana && (h1_e == h1_c) && (h2_e == h2_c);
            const bool flat_w = ana && (h1_w == h1_c) && (h2_w == h2_c);
            const bool flat_n = ana && (h1_n == h1_c) && (h2_n == h2_c);
            const bool flat_s = ana && (h1_s == h1_c) && (h2_s == h2_c);
            const bool any_slope = (!ana) || (!flat_e && has_e) || (!flat_w && has_w) ||
                                   (!flat_n && has_n) || (!flat_s && has_s);

            double val_prev = 0.0;
            double f_prev   = 0.0;
            double fv_prev  = 0.0;

            double z_prev = 0.0;
            double z_cur  = static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 0) : v_zs.fallback(j, i, 0));
            double z_next = (nz_l > 1) ? static_cast<double>(ana ? v_zs.eval_col(h1_c, h2_c, 1) : v_zs.fallback(j, i, 1)) : z_cur;
            double u_cur  = u(j, i, 0);
            double u_next = (nz_l > 1) ? u(j, i, 1) : 0.0;

            for (int k = 0; k < nz_l; ++k) {
                const double u_c  = u_cur;
                const double gz_c = any_slope ? static_cast<double>(gz(j, i, k)) : 0.0;

                double fx_e = 0.0, fx_w = 0.0, fy_n = 0.0, fy_s = 0.0;
                double zx_e = 0.0, zx_w = 0.0, zy_n = 0.0, zy_s = 0.0;

                if (has_e) {
                    double du_dx = (u(j, ip, k) - u_c) * inv_dx;
                    if (!flat_e) {
                        zx_e = (static_cast<double>(v_zs(j, ip, k)) - z_cur) * inv_dx;
                        du_dx -= zx_e * 0.5 * (gz_c + static_cast<double>(gz(j, ip, k)));
                    }
                    fx_e = static_cast<double>(v_wxf(j, i, k)) * du_dx;
                }
                if (has_w) {
                    double du_dx = (u_c - u(j, im, k)) * inv_dx;
                    if (!flat_w) {
                        zx_w = (z_cur - static_cast<double>(v_zs(j, im, k))) * inv_dx;
                        du_dx -= zx_w * 0.5 * (static_cast<double>(gz(j, im, k)) + gz_c);
                    }
                    fx_w = static_cast<double>(v_wxf(j, im, k)) * du_dx;
                }
                if (has_n) {
                    double du_dy = (u(jp, i, k) - u_c) * inv_dy;
                    if (!flat_n) {
                        zy_n = (static_cast<double>(v_zs(jp, i, k)) - z_cur) * inv_dy;
                        du_dy -= zy_n * 0.5 * (gz_c + static_cast<double>(gz(jp, i, k)));
                    }
                    fy_n = static_cast<double>(v_wyf(j, i, k)) * du_dy;
                }
                if (has_s) {
                    double du_dy = (u_c - u(jm, i, k)) * inv_dy;
                    if (!flat_s) {
                        zy_s = (z_cur - static_cast<double>(v_zs(jm, i, k))) * inv_dy;
                        du_dy -= zy_s * 0.5 * (static_cast<double>(gz(jm, i, k)) + gz_c);
                    }
                    fy_s = static_cast<double>(v_wyf(jm, i, k)) * du_dy;
                }

                const double base_k = static_cast<double>(v_wm(j, i, k)) * u_c +
                                      (fx_w - fx_e) * inv_dx +
                                      (fy_s - fy_n) * inv_dy;

                if (nz_l <= 1) {
                    const double r0 = rhs(j, i, 0) - base_k;
                    lsum += r0 * r0;
                    return;
                }

                double fk = 0.0;
                if (any_slope) {
                    const double inv_dzc = (k == 0)
                                               ? (1.0 / (z_next - z_cur))
                                               : ((k == nz_l - 1) ? (1.0 / (z_cur - z_prev))
                                                                  : (1.0 / (z_next - z_prev)));
                    const double zf_k = -0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                    fk = zf_k * inv_dzc;
                }
                const double fv_cur = (k < nz_l - 1)
                                          ? (static_cast<double>(v_wv(j, i, k)) * (u_next - u_c))
                                          : 0.0;

                double val_k = base_k + fv_prev - fv_cur;
                if (k == 0) {
                    val_k -= fk;
                } else {
                    const double r_prev = rhs(j, i, k - 1) - (val_prev - fk);
                    lsum += r_prev * r_prev;
                    val_k += f_prev;
                    if (k == nz_l - 1) {
                        const double r_last = rhs(j, i, k) - (val_k + fk);
                        lsum += r_last * r_last;
                    }
                }

                val_prev = val_k;
                f_prev   = fk;
                fv_prev  = fv_cur;

                z_prev = z_cur;
                z_cur  = z_next;
                if (k + 2 < nz_l) z_next = static_cast<double>(v_zs(j, i, k + 2));
                u_cur = u_next;
                if (k + 2 < nz_l) u_next = u(j, i, k + 2);
            }
        },
        sum_sq);
    if (!std::isfinite(sum_sq)) return std::numeric_limits<double>::quiet_NaN();
    return std::sqrt(sum_sq > 0.0 ? sum_sq : 0.0);
}

}  // namespace

void Ffsl3DHelmholtz::apply_grad_z(const FfslView3D<double>& u, const FfslView3D<float>& gz) const {
    apply_grad_z_impl(*this, u, gz);
}

void Ffsl3DHelmholtz::apply_grad_z(const FfslView3D<double>& u, const FfslView3D<double>& gz) const {
    apply_grad_z_impl(*this, u, gz);
}

void Ffsl3DHelmholtz::apply_H_with_gz(const FfslView3D<double>& u, const FfslView3D<double>& out,
                                      const FfslView3D<float>& gz) const {
    apply_H_with_gz_impl(*this, u, out, gz);
}

void Ffsl3DHelmholtz::apply_H_with_gz(const FfslView3D<double>& u, const FfslView3D<double>& out,
                                      const FfslView3D<double>& gz) const {
    apply_H_with_gz_impl(*this, u, out, gz);
}

double Ffsl3DHelmholtz::compute_H_res_norm_fused(const FfslView3D<double>& rhs,
                                                 const FfslView3D<double>& u,
                                                 const FfslView3D<float>& gz) const {
    return compute_H_res_norm_fused_impl(*this, rhs, u, gz);
}

double Ffsl3DHelmholtz::compute_H_res_norm_fused(const FfslView3D<double>& rhs,
                                                 const FfslView3D<double>& u,
                                                 const FfslView3D<double>& gz) const {
    return compute_H_res_norm_fused_impl(*this, rhs, u, gz);
}

double Ffsl3DHelmholtz::dot3d(const FfslView3D<double>& a, const FfslView3D<double>& b) const {
    const int ny_l = ny, nx_l = nx, nz_l = nz;
    double sum = 0.0;
    Kokkos::parallel_reduce(
        "ffsl3d.dot",
        make_ffsl_policy_3d(ny_l, nx_l, nz_l),
        KOKKOS_LAMBDA(int j, int i, int k, double& lsum) {
            lsum += a(j, i, k) * b(j, i, k);
        },
        sum);
    return sum;
}

}  // namespace echo::ffsl
