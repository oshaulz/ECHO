#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_3d_line_ops.hpp"
#include "dynamics/boundary.hpp"

namespace echo::ffsl {

using namespace detail;

// =============================================================================
// Ffsl3DDycore Implementation
// =============================================================================
Ffsl3DDycore::Ffsl3DDycore(const Grid& grid, const ReferenceState& ref,
                           const ModelConfig& mcfg, const FfslSettings& gcfg)
    : grid_(grid), ref_(ref), mcfg_(mcfg), gcfg_(gcfg),
      spec_nudge_tau_s_((mcfg.spec_nudge_tau_s > Real(0.0) &&
                         std::abs(static_cast<double>(mcfg.spec_nudge_tau_s) - 3600.0) > 1.0e-6)
                            ? static_cast<double>(mcfg.spec_nudge_tau_s)
                            : ((mcfg.spectral_nudge_tau > 0.0) ? mcfg.spectral_nudge_tau
                                                               : static_cast<double>(mcfg.spec_nudge_tau_s))),
      spec_nudge_per_member_lbc_(!mcfg.spec_nudge_ens_mean_only) {
    init_metrics_and_workspace(mcfg_.dt);
}

void Ffsl3DDycore::configure_spp(const echo::ensemble::SPPConfig& spp_cfg) {
    mcfg_.enable_spp = spp_cfg.enable_spp;
    if (grid_.cfg.n_ens <= 1) return;
    if (spp_cfg.enable_spp) {
        if (!stoch_) {
            stoch_ = std::make_unique<echo::ensemble::StochasticEngine>(grid_.cfg, mcfg_.rng_seed, spp_cfg);
        } else {
            stoch_->configure_spp(grid_.cfg, spp_cfg);
        }
    } else if (stoch_) {
        stoch_->configure_spp(grid_.cfg, spp_cfg);
    }
}

void Ffsl3DDycore::init_metrics_and_workspace(double dt_init) {
    const int ne = grid_.cfg.n_ens;
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;

    davies_wt_ = View2D<double>("ffsl3d.davies_wt", ny, nx);
    coriolis_  = View2D<double>("ffsl3d.coriolis", ny, nx);

    // Coalesced i-stride-1 (ne, nz, ny, nx) matching State/Grid/Ref!
    rho_dry_ = View4D<double>("ffsl3d.rho_dry", ne, nz, ny, nx);

    // Allocate rhs_ and dphi_ first so rebuild_for_dt()'s Lanczos spectrum check runs BEFORE
    // allocating the 5 FP32 advection scratch views (eliminates any init VRAM spike on 491.5M cells!)
    rhs_     = FfslView3D<double>("ffsl3d.rhs", ny, nx, nz);
    dphi_    = FfslView3D<double>("ffsl3d.dphi", ny, nx, nz);

    rebuild_for_dt(dt_init);

    // Lean dynamics scratch: 5 FfslView3D<Real> + 2 FfslView3D<double> = 36 B/cell
    u_adv_   = FfslView3D<Real>("ffsl3d.u_adv", ny, nx + 1, nz);
    v_adv_   = FfslView3D<Real>("ffsl3d.v_adv", ny + 1, nx, nz);
    w_buf_   = FfslView3D<Real>("ffsl3d.w_buf", ny, nx, nz + 1);
    thp_buf_ = FfslView3D<Real>("ffsl3d.thp_buf", ny, nx, nz);
    phi_adv_ = FfslView3D<Real>("ffsl3d.phi_adv", ny, nx, nz);

    // Preallocate 2D boundary velocity staging planes (eliminates per-step cudaMalloc/cudaFree!)
    u_n_east_  = FfslView2D<float>("ffsl3d.u_n_east", ny, nz);
    v_n_north_ = FfslView2D<float>("ffsl3d.v_n_north", nx, nz);

    // Precompute coalesced FP32 map-scale factor m(j,i) and static 2D flat-terrain bitmask
    m_2d_          = FfslView2D<float>("ffsl3d.m_2d", ny, nx);
    flat_col_mask_ = FfslView2D<uint8_t>("ffsl3d.flat_col_mask", ny, nx);
    {
        auto m2d      = m_2d_;
        auto fmask    = flat_col_mask_;
        auto im2f     = helm_.inv_m2_f;
        auto h1_2d    = helm_.h1_2d;
        auto h2_2d    = helm_.h2_2d;
        auto h_topo1  = grid_.h_topo1;
        auto h_topo2  = grid_.h_topo2;
        const int nx_t = grid_.cfg.nx_tot();
        const int ny_t = grid_.cfg.ny_tot();
        const bool use_msf = grid_.cfg.enable_map_factors;
        const bool per_x   = (grid_.cfg.bc_x == BoundaryType::Periodic);
        const bool per_y   = (grid_.cfg.bc_y == BoundaryType::Periodic);
        const bool ana_zs  = helm_.z_s.use_analytic;
        Kokkos::parallel_for(
            "ffsl3d.init_m2d_and_flat_mask",
            make_ffsl_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                m2d(j, i) = use_msf
                                ? static_cast<float>(1.0 / Kokkos::sqrt(static_cast<double>(im2f(j, i))))
                                : 1.0f;
                if (!ana_zs) {
                    fmask(j, i) = static_cast<uint8_t>(
                        FLAT_SLOPE_E | FLAT_SLOPE_W | FLAT_SLOPE_N | FLAT_SLOPE_S |
                        FLAT_NEEDS_GZ | FLAT_HAS_GXYW);
                    return;
                }
                const int ip = (i + 1 == nx) ? 0 : (i + 1);
                const int im = (i == 0) ? (nx - 1) : (i - 1);
                const int jp = (j + 1 == ny) ? 0 : (j + 1);
                const int jm = (j == 0) ? (ny - 1) : (j - 1);
                const bool has_e = per_x || (i < nx - 1);
                const bool has_w = per_x || (i > 0);
                const bool has_n = per_y || (j < ny - 1);
                const bool has_s = per_y || (j > 0);
                const float h1c = h1_2d(j, i);
                const float h2c = h2_2d(j, i);
                uint8_t bits = 0u;
                if (has_e && (h1_2d(j, ip) != h1c || h2_2d(j, ip) != h2c)) bits |= FLAT_SLOPE_E;
                if (has_w && (h1_2d(j, im) != h1c || h2_2d(j, im) != h2c)) bits |= FLAT_SLOPE_W;
                if (has_n && (h1_2d(jp, i) != h1c || h2_2d(jp, i) != h2c)) bits |= FLAT_SLOPE_N;
                if (has_s && (h1_2d(jm, i) != h1c || h2_2d(jm, i) != h2c)) bits |= FLAT_SLOPE_S;
                if ((bits & (FLAT_SLOPE_E | FLAT_SLOPE_W | FLAT_SLOPE_N | FLAT_SLOPE_S)) != 0u) {
                    bits |= FLAT_NEEDS_GZ;
                }
                const int gj = ng + j, gi = ng + i;
                const int gim = (gi > 0) ? (gi - 1) : 0;
                const int gip = (gi < nx_t - 1) ? (gi + 1) : (nx_t - 1);
                const int gjm = (gj > 0) ? (gj - 1) : 0;
                const int gjp = (gj < ny_t - 1) ? (gj + 1) : (ny_t - 1);
                const bool gx_nz = (gip > gim) && (h_topo1(gj, gip) != h_topo1(gj, gim) ||
                                                   h_topo2(gj, gip) != h_topo2(gj, gim));
                const bool gy_nz = (gjp > gjm) && (h_topo1(gjp, gi) != h_topo1(gjm, gi) ||
                                                   h_topo2(gjp, gi) != h_topo2(gjm, gi));
                if (gx_nz || gy_nz) bits |= FLAT_HAS_GXYW;
                if (h1c == 0.0f && h2c == 0.0f) bits |= FLAT_IS_ZERO_H;
                fmask(j, i) = bits;
            });
    }
    halos_valid_          = false;
    last_halo_state_ptr_  = nullptr;
    last_halo_sim_time_s_ = -1.0e30;
    qcond_mask_valid_     = false;
    dphi_diab_pending_    = false;
    reset_ab2_history();

    // Auto-gated StorageReal post-physics wind history for 2nd-order AB2 trajectories (-1.83 GiB NA VRAM in BF16!)
    {
        const size_t ab2_req_bytes =
            static_cast<size_t>(ne) * static_cast<size_t>(nz) *
            (static_cast<size_t>(ny) * static_cast<size_t>(nx + 1) +
             static_cast<size_t>(ny + 1) * static_cast<size_t>(nx)) * sizeof(StorageReal);
        const double ab2_req_gib = static_cast<double>(ab2_req_bytes) / (1024.0 * 1024.0 * 1024.0);
        const bool cap_allows = (gcfg_.ab2_max_vram_gib < 0.0) || (ab2_req_gib <= gcfg_.ab2_max_vram_gib);
        ab2_enabled_ = gcfg_.enable_ab2_traj && cap_allows && (ne > 0) && (nz > 0) && (ny > 0) && (nx > 0);
        if (ab2_enabled_) {
            u_prev_post_ = View4D<StorageReal>("ffsl3d.u_prev_post", ne, nz, ny, nx + 1);
            v_prev_post_ = View4D<StorageReal>("ffsl3d.v_prev_post", ne, nz, ny + 1, nx);
        }
    }

    d_dyn_flags_ = View1D<int>("ffsl3d.d_dyn_flags", 8);
    h_dyn_flags_ = Kokkos::create_mirror_view(d_dyn_flags_);
    Kokkos::deep_copy(d_dyn_flags_, 0);
    reset_dyn_cuda_graphs();

    // Cache exact domain lat/lon bounds once on device for O(1) nocturnal cadence detection
    if (grid_.lat.size() > 0 && grid_.lon.size() > 0 && ny > 0 && nx > 0) {
        auto g_lat = grid_.lat;
        auto g_lon = grid_.lon;
        double lat_min = 90.0, lat_max = -90.0;
        double lon_min = 360.0, lon_max = -360.0;
        Kokkos::parallel_reduce(
            "ffsl3d.latlon_bounds",
            Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>({0, 0}, {ny, nx}),
            KOKKOS_LAMBDA(int j, int i, double& lmin_la, double& lmax_la, double& lmin_lo, double& lmax_lo) {
                const double la = static_cast<double>(g_lat(ng + j, ng + i));
                const double lo = static_cast<double>(g_lon(ng + j, ng + i));
                if (la < lmin_la) lmin_la = la;
                if (la > lmax_la) lmax_la = la;
                if (lo < lmin_lo) lmin_lo = lo;
                if (lo > lmax_lo) lmax_lo = lo;
            },
            Kokkos::Min<double>(lat_min), Kokkos::Max<double>(lat_max),
            Kokkos::Min<double>(lon_min), Kokkos::Max<double>(lon_max));
        if (std::isfinite(lat_min) && std::isfinite(lat_max) &&
            std::isfinite(lon_min) && std::isfinite(lon_max) &&
            lat_min <= lat_max && lon_min <= lon_max) {
            lat_min_deg_ = lat_min;
            lat_max_deg_ = lat_max;
            lon_min_deg_ = lon_min;
            lon_max_deg_ = lon_max;
            has_latlon_bounds_ = true;
        }
    }

    // For n_ens > 1, allocate 4D pre-physics snapshots (needed by SPPT & multi-member diabatic Exner).
    // For n_ens == 1, thp_buf_ and phi_adv_ hold the pre-physics snapshots during physics (0 extra B/cell!).
    const bool has_diabatic = mcfg_.enable_surface || mcfg_.enable_pbl_tke ||
                              mcfg_.enable_radiation || mcfg_.enable_microphysics ||
                              mcfg_.enable_spectral_nudging;
    const bool has_sppt     = mcfg_.enable_sppt && (ne > 1);
    if (ne > 1 && (has_diabatic || has_sppt)) {
        thp_pre_ = View4D<Real>("ffsl3d.thp_pre", ne, nz, grid_.cfg.ny_tot(), grid_.cfg.nx_tot());
        if (mcfg_.enable_microphysics || has_sppt) {
            qv_pre_ = View4D<Real>("ffsl3d.qv_pre", ne, nz, grid_.cfg.ny_tot(), grid_.cfg.nx_tot());
        }
    }
    if (has_diabatic || mcfg_.enable_smoke_tracer) {
        dphi_diab_ = View4D<Real>("ffsl3d.dphi_diab", ne, nz, ny, nx);
    }

    // Always allocate sparse column & 32-col warp-coherent strip scratch (C, sparse CFL, EOS repair)
    {
        const size_t n_cols = static_cast<size_t>(ne) * static_cast<size_t>(ny) * static_cast<size_t>(nx);
        const size_t n_strips_x = static_cast<size_t>((nx + 31) / 32);
        const size_t n_strips = static_cast<size_t>(ne) * static_cast<size_t>(ny) * n_strips_x;
        wet_col_flags_   = View1D<uint8_t>("ffsl3d.wet_col_flags", std::max<size_t>(1u, n_cols));
        wet_col_queue_   = View1D<int>("ffsl3d.wet_col_queue", std::max<size_t>(1u, n_cols));
        wet_strip_flags_ = View1D<uint8_t>("ffsl3d.wet_strip_flags", std::max<size_t>(1u, n_strips));
        wet_strip_queue_ = View1D<int>("ffsl3d.wet_strip_queue", std::max<size_t>(1u, n_strips));
        d_p3_counts_     = View1D<int>("ffsl3d.d_p3_counts", 2);
        h_p3_counts_     = Kokkos::create_mirror_view(d_p3_counts_);
        Kokkos::deep_copy(d_p3_counts_, 0);
        const size_t n_rad_quads = static_cast<size_t>(ne) * static_cast<size_t>(ny / 2) * static_cast<size_t>(nx / 2);
        rad_quad_smooth_ = View1D<uint8_t>("ffsl3d.rad_quad_smooth", std::max<size_t>(1u, n_rad_quads));
        Kokkos::deep_copy(rad_quad_smooth_, static_cast<uint8_t>(0u));
    }

    // Populate 2D Coriolis & Davies sponge weights on host (tiny 2D arrays)
    auto h_cor = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid_.coriolis);
    auto m_dav = Kokkos::create_mirror_view(davies_wt_);
    auto m_cor = Kokkos::create_mirror_view(coriolis_);

    const bool use_dx = (grid_.cfg.bc_x == BoundaryType::Davies);
    const bool use_dy = (grid_.cfg.bc_y == BoundaryType::Davies);
    const int w_dav   = mcfg_.davies_width;

    for (int j = 0; j < ny; ++j) {
        const int gj = ng + j;
        for (int i = 0; i < nx; ++i) {
            const int gi = ng + i;
            m_cor(j, i) = grid_.cfg.enable_coriolis ? static_cast<double>(h_cor(gj, gi)) : 0.0;

            double wt_x = 0.0;
            double wt_y = 0.0;
            if (w_dav > 0) {
                if (use_dx) {
                    const int dist = std::min(i, nx - 1 - i);
                    if (dist < w_dav) {
                        const double r = (dist <= 0) ? 1.0 : static_cast<double>(w_dav - dist) / static_cast<double>(w_dav);
                        const double s = std::sin(0.5 * phys::pi_num * r);
                        wt_x = s * s * r;
                    }
                }
                if (use_dy) {
                    const int dist = std::min(j, ny - 1 - j);
                    if (dist < w_dav) {
                        const double r = (dist <= 0) ? 1.0 : static_cast<double>(w_dav - dist) / static_cast<double>(w_dav);
                        const double s = std::sin(0.5 * phys::pi_num * r);
                        wt_y = s * s * r;
                    }
                }
            }
            m_dav(j, i) = wt_x + wt_y - wt_x * wt_y;
        }
    }

    Kokkos::deep_copy(davies_wt_, m_dav);
    Kokkos::deep_copy(coriolis_, m_cor);

    // Initialize rho_dry_ directly on device from ref_.rho_bar (0 host mirror allocation!)
    {
        auto rd     = rho_dry_;
        auto r_rhob = ref_.rho_bar;
        Kokkos::parallel_for(
            "ffsl3d.init_rho_dry",
            make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                rd(e, k, j, i) = static_cast<double>(r_rhob(k, ng + j, ng + i));
            });
    }

    nt_x_ = (nx + TILE_N - 1) / TILE_N;
    nt_y_ = (ny + TILE_N - 1) / TILE_N;
    const size_t n_tiles = static_cast<size_t>(nt_y_) * static_cast<size_t>(nt_x_);
    hydro_mask1_     = View2D<uint64_t>("ffsl3d.hydro_mask1", nt_y_, nt_x_);
    hydro_mask2_     = View2D<uint64_t>("ffsl3d.hydro_mask2", nt_y_, nt_x_);
    hydro_mask3_     = View2D<uint64_t>("ffsl3d.hydro_mask3", nt_y_, nt_x_);
    hydro_mask4_     = View2D<uint64_t>("ffsl3d.hydro_mask4", nt_y_, nt_x_);
    hydro_p2_1_      = View2D<uint64_t>("ffsl3d.hydro_p2_1", nt_y_, nt_x_);
    hydro_p2_2_      = View2D<uint64_t>("ffsl3d.hydro_p2_2", nt_y_, nt_x_);
    hydro_p2_3_      = View2D<uint64_t>("ffsl3d.hydro_p2_3", nt_y_, nt_x_);
    hydro_p2_4_      = View2D<uint64_t>("ffsl3d.hydro_p2_4", nt_y_, nt_x_);
    hydro_dil1_      = View2D<uint64_t>("ffsl3d.hydro_dil1", nt_y_, nt_x_);
    hydro_dil2_      = View2D<uint64_t>("ffsl3d.hydro_dil2", nt_y_, nt_x_);
    hydro_dil3_      = View2D<uint64_t>("ffsl3d.hydro_dil3", nt_y_, nt_x_);
    hydro_dil4_      = View2D<uint64_t>("ffsl3d.hydro_dil4", nt_y_, nt_x_);
    qcond_tile_mask_ = View2D<uint64_t>("ffsl3d.qcond_tile_mask", nt_y_, nt_x_);
    Kokkos::deep_copy(qcond_tile_mask_, ~uint64_t(0));
    tile_is_clear_.assign(n_tiles, 0u);
    tile_qdeim_.resize(n_tiles);

    d_tile_is_clear_  = View1D<uint8_t>("ffsl3d.d_tile_is_clear", n_tiles);
    d_qdeim_tile_ns_  = View1D<int>("ffsl3d.d_qdeim_tile_ns", n_tiles);
    d_qdeim_tile_off_ = View1D<int>("ffsl3d.d_qdeim_tile_off", n_tiles);
    d_qdeim_proj_off_ = View1D<int>("ffsl3d.d_qdeim_proj_off", n_tiles);
    Kokkos::deep_copy(d_tile_is_clear_, static_cast<uint8_t>(0u));
    Kokkos::deep_copy(d_qdeim_tile_ns_, 0);
    Kokkos::deep_copy(d_qdeim_tile_off_, 0);
    Kokkos::deep_copy(d_qdeim_proj_off_, 0);
    total_qdeim_samples_ = 0;
    total_qdeim_tiles_   = 0;

    // Cache computational zeta_s profile (upper bound on SLEVE z_agl for h >= 0) for fast spectral nudging gating
    z_center_host_.resize(static_cast<size_t>(nz));
    d_z_center_ = View1D<double>("ffsl3d.d_z_center", nz);
    {
        auto g_zetas = grid_.zeta_s;
        auto d_zc    = d_z_center_;
        Kokkos::parallel_for(
            "ffsl3d.extract_z_center",
            Kokkos::RangePolicy<ExecSpace>(0, nz),
            KOKKOS_LAMBDA(int k) {
                d_zc(k) = static_cast<double>(g_zetas(k));
            });
        auto hm_zc = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_z_center_);
        for (int k = 0; k < nz; ++k) {
            z_center_host_[static_cast<size_t>(k)] = hm_zc(k);
        }
        nudge_k_start_ = nz;
        for (int k = 0; k < nz; ++k) {
            if (z_center_host_[static_cast<size_t>(k)] > 1400.0) {
                nudge_k_start_ = k;
                break;
            }
        }
    }

    if (mcfg_.enable_spectral_nudging && mcfg_.spectral_nudge_wavelength_m > 0.0 && nx > 0 && ny > 0 && nz > 0) {
        const double Lx = static_cast<double>(nx) * grid_.cfg.dx;
        const double Ly = static_cast<double>(ny) * grid_.cfg.dy;
        const int kx_max = std::min(12, std::min(nx - 1, std::max(0, static_cast<int>(std::floor(2.0 * Lx / mcfg_.spectral_nudge_wavelength_m)))));
        const int ky_max = std::min(12, std::min(ny - 1, std::max(0, static_cast<int>(std::floor(2.0 * Ly / mcfg_.spectral_nudge_wavelength_m)))));
        nudge_nmx_ = kx_max + 1;
        nudge_nmy_ = ky_max + 1;
        ensure_dct2_tables(nudge_nmx_, nudge_nmy_, 3);
    }

    if ((mcfg_.enable_sppt || mcfg_.enable_skeb || mcfg_.enable_spp) && ne > 1) {
        echo::ensemble::SPPConfig spp_cfg{};
        spp_cfg.enable_spp = mcfg_.enable_spp;
        stoch_ = std::make_unique<echo::ensemble::StochasticEngine>(grid_.cfg, mcfg_.rng_seed, spp_cfg);
    }
}

void Ffsl3DDycore::reset_dyn_cuda_graphs() {
    if (dyn_graph_cache_) dyn_graph_cache_->reset();
}

void Ffsl3DDycore::rebuild_for_dt(double dt_new) {
    if (std::abs(dt_new - cached_dt_) < 1.0e-12) return;
    cached_dt_ = dt_new;
    reset_dyn_cuda_graphs();

    helm_.init_from_echo_grid(grid_, ref_, dt_new, mcfg_.rayleigh_depth, mcfg_.rayleigh_tau, gcfg_);

    // Pre-estimate fixed static spectral bounds [lmin, lmax] once via Lanczos,
    // borrowing idle rhs_ and dphi_ (and fp16_local_modes_=true for lean init VRAM!)
    // 22 Lanczos steps + steep-terrain relative padding prevents inflating Rockies kappa
    // while keeping the exact 0.02 safety margin on flat/smooth grids!
    double lmin = gcfg_.cheb_lmin;
    double lmax = gcfg_.cheb_lmax;
    helm_.estimate_preconditioned_spectrum(lmin, lmax, 22, fp16_local_modes_, rhs_, dphi_);
    const double spread = std::max(0.0, lmax - lmin);
    const double pad_lo = (spread > 0.25) ? std::max(0.010, std::min(0.025 * lmin, 0.035 * spread))
                                          : std::max(0.02, 0.06 * spread);
    const double pad_hi = (spread > 0.25) ? std::max(0.010, std::min(0.025 * lmax, 0.035 * spread))
                                          : std::max(0.02, 0.06 * spread);
    helm_.cheb_lmin = std::max(0.05, lmin - pad_lo);
    helm_.cheb_lmax = lmax + pad_hi;

    // Precompute 1D flat-column (h1==h2==0) reference & Rayleigh LUTs (< 4 KB, L1-resident; 0 sin on flat cols!)
    const int nz = grid_.cfg.nz;
    flat_lut_valid_ = helm_.z_s.use_analytic && (nz > 0);
    if (flat_lut_valid_) {
        if (static_cast<int>(flat_z_s_.extent(0)) != nz) {
            flat_z_s_      = View1D<float>("ffsl3d.flat_z_s", nz);
            flat_dz_s_     = View1D<float>("ffsl3d.flat_dz_s", nz);
            flat_thb_      = View1D<float>("ffsl3d.flat_thb", nz);
            flat_thvb_     = View1D<float>("ffsl3d.flat_thvb", nz);
            flat_qvb_      = View1D<float>("ffsl3d.flat_qvb", nz);
            flat_rhob_     = View1D<float>("ffsl3d.flat_rhob", nz);
            flat_dthdz_    = View1D<float>("ffsl3d.flat_dthdz", nz);
            flat_dz_span_  = View1D<float>("ffsl3d.flat_dz_span", nz);
            flat_dzm_      = View1D<float>("ffsl3d.flat_dzm", nz);
            flat_thvm_     = View1D<float>("ffsl3d.flat_thvm", nz);
            flat_rw_       = View1D<float>("ffsl3d.flat_rw", nz);
            flat_dwk_      = View1D<float>("ffsl3d.flat_dwk", nz);
        }
        auto f_zs    = flat_z_s_;
        auto f_dzs   = flat_dz_s_;
        auto f_thb   = flat_thb_;
        auto f_thvb  = flat_thvb_;
        auto f_qvb   = flat_qvb_;
        auto f_rhob  = flat_rhob_;
        auto f_dthdz = flat_dthdz_;
        auto f_dzsp  = flat_dz_span_;
        auto f_dzm   = flat_dzm_;
        auto f_thvm  = flat_thvm_;
        auto f_rw    = flat_rw_;
        auto f_dwk   = flat_dwk_;
        auto h_zs    = helm_.z_s;
        auto r_thb   = ref_.theta_bar;
        auto r_thvb  = ref_.thetav_bar;
        auto r_qvb   = ref_.qv_bar;
        auto r_rhob  = ref_.rho_bar;
        const DzGridAccessor dz_grid{grid_.dzeta_s, grid_.db1_s, grid_.db2_s, helm_.h1_2d, helm_.h2_2d};
        const double alpha    = gcfg_.alpha_si;
        const double adt      = alpha * dt_new;
        const double n2_floor = ffsl_shb_n2_floor(dt_new, alpha);
        const double ray_depth = mcfg_.rayleigh_depth;
        const double ray_z0    = grid_.cfg.z_top - ray_depth;
        const double ray_amp   = (ray_depth > 0.0 && mcfg_.rayleigh_tau > 0.0) ? (1.0 / mcfg_.rayleigh_tau) : 0.0;
        Kokkos::parallel_for(
            "ffsl3d.build_flat_lut",
            Kokkos::RangePolicy<ExecSpace>(0, nz),
            KOKKOS_LAMBDA(int k) {
                const Real zk = h_zs.eval_col(0.0f, 0.0f, k);
                const float dzk = dz_grid.eval_col_f32(0.0f, 0.0f, k);
                f_zs(k)   = static_cast<float>(zk);
                f_dzs(k)  = dzk;
                f_thb(k)  = static_cast<float>(r_thb.eval_at_z(zk));
                f_thvb(k) = static_cast<float>(r_thvb.eval_at_z(zk));
                f_qvb(k)  = static_cast<float>(r_qvb.eval_at_z(zk));
                f_rhob(k) = static_cast<float>(r_rhob.eval_at_z(zk));

                double dz_sp = static_cast<double>(dzk);
                double dthdz = 0.0;
                if (nz > 1) {
                    const int km = (k == 0) ? 0 : ((k == nz - 1) ? (nz - 2) : (k - 1));
                    const int kp = (k == 0) ? 1 : ((k == nz - 1) ? (nz - 1) : (k + 1));
                    const Real zm = h_zs.eval_col(0.0f, 0.0f, km);
                    const Real zp = h_zs.eval_col(0.0f, 0.0f, kp);
                    dz_sp = static_cast<double>(zp - zm);
                    dthdz = (static_cast<double>(r_thb.eval_at_z(zp)) -
                             static_cast<double>(r_thb.eval_at_z(zm))) / dz_sp;
                }
                f_dzsp(k)  = static_cast<float>(dz_sp);
                f_dthdz(k) = static_cast<float>(dthdz);

                if (k < nz - 1) {
                    double dzm = 0.0, thvm = 0.0, rw = 0.0, dwk = 1.0;
                    compute_ray_dw_hoisted(h_zs, r_thvb, 0.0f, 0.0f, k, adt, n2_floor,
                                           ray_z0, ray_depth, ray_amp, dzm, thvm, rw, dwk);
                    f_dzm(k)  = static_cast<float>(dzm);
                    f_thvm(k) = static_cast<float>(thvm);
                    f_rw(k)   = static_cast<float>(rw);
                    f_dwk(k)  = static_cast<float>(dwk);
                } else {
                    f_dzm(k)  = 1.0f;
                    f_thvm(k) = f_thvb(k);
                    f_rw(k)   = 0.0f;
                    f_dwk(k)  = 1.0f;
                }
            });
    }
}

void Ffsl3DDycore::import_from_state(const State& state) {
    const int ne = grid_.cfg.n_ens;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;
    const bool has_moist = mcfg_.enable_microphysics;
    auto rd     = rho_dry_;
    auto r_thb  = ref_.theta_bar;
    auto r_pib  = ref_.pi_bar;
    auto r_qvb  = ref_.qv_bar;
    auto s_thp  = state.theta_p;
    auto s_pip  = state.pi_p;
    auto s_qv   = state.qv;
    Kokkos::parallel_for(
        "ffsl3d.import_rho",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            const int gj = ng + j;
            const int gi = ng + i;
            const double th_t = static_cast<double>(r_thb(k, gj, gi)) + static_cast<double>(s_thp(e, k, gj, gi));
            const double pi_t = static_cast<double>(r_pib(k, gj, gi)) + static_cast<double>(s_pip(e, k, gj, gi));
            const double qv_t = has_moist ? static_cast<double>(s_qv(e, k, gj, gi))
                                          : static_cast<double>(r_qvb(k, gj, gi));
            rd(e, k, j, i) = compute_ideal_rho(th_t, pi_t, qv_t);
        });
    if (dphi_diab_.size() > 0) {
        Kokkos::deep_copy(dphi_diab_, Real(0.0));
    }
    dphi_diab_pending_ = false;
    qcond_mask_valid_  = false;
    reset_ab2_history();
    helm_.reset_warm_start();
    reset_dyn_cuda_graphs();
    reset_mass_baselines(state);
    invalidate_halos();
}

void Ffsl3DDycore::sync_rho_dry_after_iau(State& state) {
    const int ne = grid_.cfg.n_ens;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;
    const bool has_moist = mcfg_.enable_microphysics;
    const bool use_msf   = grid_.cfg.enable_map_factors;
    auto rd     = rho_dry_;
    auto r_thb  = ref_.theta_bar;
    auto r_pib  = ref_.pi_bar;
    auto r_qvb  = ref_.qv_bar;
    auto g_gxw  = grid_.gx_w;
    auto g_gyw  = grid_.gy_w;
    auto g_msf  = grid_.msf;
    auto s_u    = state.u;
    auto s_v    = state.v;
    auto s_w    = state.w;
    auto s_thp  = state.theta_p;
    auto s_pip  = state.pi_p;
    auto s_qv   = state.qv;

    // Single coalesced pass: resync conservative rho_dry_ to EOS + enforce bottom terrain-slip
    // w(0) = m * (u_s * gx_w(0) + v_s * gy_w(0)) & rigid-lid w(nz) = 0 after each IAU step.
    // Strictly NO dphi_diab_ injection (IAU applies balanced dpi_p) and preserves
    // initial mass baselines intact.
    Kokkos::parallel_for(
        "ffsl3d.sync_rho_after_iau",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            const int gj = ng + j;
            const int gi = ng + i;
            const double th_t = static_cast<double>(r_thb(k, gj, gi)) + static_cast<double>(s_thp(e, k, gj, gi));
            const double pi_t = static_cast<double>(r_pib(k, gj, gi)) + static_cast<double>(s_pip(e, k, gj, gi));
            const double qv_t = has_moist ? Kokkos::max(0.0, static_cast<double>(s_qv(e, k, gj, gi)))
                                          : static_cast<double>(r_qvb(k, gj, gi));
            rd(e, k, j, i) = compute_ideal_rho(th_t, pi_t, qv_t);
            if (k == 0) {
                const double mc = use_msf ? static_cast<double>(g_msf(gj, gi)) : 1.0;
                const double us = 0.5 * (static_cast<double>(s_u(e, 0, gj, gi)) +
                                         static_cast<double>(s_u(e, 0, gj, gi + 1)));
                const double vs = 0.5 * (static_cast<double>(s_v(e, 0, gj, gi)) +
                                         static_cast<double>(s_v(e, 0, gj + 1, gi)));
                s_w(e, 0, gj, gi)  = static_cast<Real>(mc * (us * static_cast<double>(g_gxw(0, gj, gi)) +
                                                             vs * static_cast<double>(g_gyw(0, gj, gi))));
                s_w(e, nz, gj, gi) = Real(0.0);
            }
        });
    reset_ab2_history();
    helm_.reset_warm_start();
    reset_dyn_cuda_graphs();
    qcond_mask_valid_ = false;
    invalidate_halos();
}

void Ffsl3DDycore::export_to_state(State& state) const {
    bc::fill_dynamics_halos(state, grid_.cfg);
    if (mcfg_.enable_microphysics) {
        bc::fill_scalar_halos(state.qv, grid_.cfg);
    }
}

void Ffsl3DDycore::reset_mass_baselines(const State& state) {
    compute_mass_stats(state);
    init_dry_mass_   = stats_.dry_mass_total;
    init_water_mass_ = stats_.water_mass_total + stats_.precip_mass_total;
    stats_.dry_mass_rel_drift = 0.0;
    stats_.water_rel_drift    = 0.0;
    baselines_set_ = true;
    invalidate_halos();
}

void Ffsl3DDycore::compute_mass_stats(const State& state) {
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;
    const double area = grid_.cfg.dx * grid_.cfg.dy;

    auto rd    = rho_dry_;
    auto g_dz  = grid_.dz_s;
    auto im2f  = helm_.inv_m2_f;
    const bool use_msf = grid_.cfg.enable_map_factors;
    auto qv    = state.qv;
    auto qc    = state.qc;
    auto qr    = state.qr;
    auto qi    = state.qi;
    auto qi2   = state.qi2;
    auto pr    = state.precip_rain;
    auto pi    = state.precip_ice;
    const bool has_moist = mcfg_.enable_microphysics;
    const bool has_2cat  = has_moist && mcfg_.enable_p3_ice && mcfg_.enable_p3_2cat_ice && state.has_p3_2cat();

    double dry_m = 0.0;
    double wat_m = 0.0;
    Kokkos::parallel_reduce(
        "ffsl3d.mass_reduce",
        make_policy_3d({0, 0, 0}, {nz, ny, nx}),
        KOKKOS_LAMBDA(int k, int j, int i, double& ldry, double& lwat) {
            const int gj = ng + j;
            const int gi = ng + i;
            const double im2 = use_msf ? static_cast<double>(im2f(j, i)) : 1.0;
            const double vol = area * im2 * static_cast<double>(g_dz(k, gj, gi));
            const double r   = rd(0, k, j, i);
            ldry += vol * r;
            if (has_moist) {
                double qt = static_cast<double>(qv(0, k, gj, gi)) +
                            static_cast<double>(qc(0, k, gj, gi)) +
                            static_cast<double>(qr(0, k, gj, gi)) +
                            static_cast<double>(qi(0, k, gj, gi));
                if (has_2cat) qt += static_cast<double>(qi2(0, k, gj, gi));
                lwat += vol * r * qt;
            }
        },
        dry_m, wat_m);

    double pr_m = 0.0;
    if (has_moist) {
        Kokkos::parallel_reduce(
            "ffsl3d.precip_reduce",
            make_ffsl_mixed_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i, double& lpr) {
                const double im2 = use_msf ? static_cast<double>(im2f(j, i)) : 1.0;
                lpr += area * im2 * (static_cast<double>(pr(0, ng + j, ng + i)) +
                                     static_cast<double>(pi(0, ng + j, ng + i)));
            },
            pr_m);
    }

    stats_.dry_mass_total    = dry_m;
    stats_.water_mass_total  = wat_m;
    stats_.precip_mass_total = pr_m;
    if (baselines_set_) {
        stats_.dry_mass_rel_drift = std::abs(dry_m - init_dry_mass_) / std::max(1.0, init_dry_mass_);
        const double w_tot = wat_m + pr_m;
        stats_.water_rel_drift = (init_water_mass_ > 1.0)
                                     ? (std::abs(w_tot - init_water_mass_) / init_water_mass_)
                                     : 0.0;
    }
}


}  // namespace echo::ffsl
