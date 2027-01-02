#include "io/dual_res_envar.hpp"

namespace echo::da {

double dot_field_set(const DualResFieldSet& a, const DualResFieldSet& b) {
    const int nz = a.nz(), ny = a.ny(), nx = a.nx();
    auto af = a.f3d; auto bf = b.f3d;
    auto ap = a.psfc; auto bp = b.psfc;
    double s3 = 0.0, s2 = 0.0;
    Kokkos::parallel_reduce(
        "dualres.dot_f3d",
        make_policy_4d({0, 0, 0, 0}, {kNumVars3D, nz, ny, nx}),
        KOKKOS_LAMBDA(int c, int k, int j, int i, double& acc) {
            acc += af(c, k, j, i) * bf(c, k, j, i);
        },
        s3);
    Kokkos::parallel_reduce(
        "dualres.dot_psfc",
        detail::make_dualres_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i, double& acc) {
            acc += ap(j, i) * bp(j, i);
        },
        s2);
    return s3 + s2;
}

double dot_ens_ctrl(const DualResEnsCtrl& a, const DualResEnsCtrl& b) {
    auto av = a.v; auto bv = b.v;
    double s = 0.0;
    Kokkos::parallel_reduce(
        "dualres.dot_ctrl",
        make_policy_4d({0, 0, 0, 0}, {a.n_ens(), a.nz(), a.ny_c(), a.nx_c()}),
        KOKKOS_LAMBDA(int m, int k, int j, int i, double& acc) {
            acc += av(m, k, j, i) * bv(m, k, j, i);
        },
        s);
    return s;
}

void DualResEnVarOp::initialize(const DualResConfig& cfg,
                const View1D<double>& z_levels_m,
                const View2D<Real>& land_mask_f,
                const View2D<Real>& h_topo_f,
                const View2D<Real>& land_mask_c,
                const View2D<Real>& h_topo_c) {
    cfg_ = cfg;
    nx_f_ = std::max(1, cfg.nx_f);
    ny_f_ = std::max(1, cfg.ny_f);
    nz_   = std::max(1, cfg.nz);
    const int sx = std::max(1, cfg.stride_x);
    const int sy = std::max(1, cfg.stride_y);
    nx_c_ = (cfg.nx_c > 0) ? cfg.nx_c : std::max(1, (nx_f_ + sx - 1) / sx);
    ny_c_ = (cfg.ny_c > 0) ? cfg.ny_c : std::max(1, (ny_f_ + sy - 1) / sy);
    dx_c_ = (static_cast<double>(nx_f_) * cfg.dx_f) / static_cast<double>(nx_c_);
    dy_c_ = (static_cast<double>(ny_f_) * cfg.dy_f) / static_cast<double>(ny_c_);
    n_passes_ = std::max(1, cfg.filter_passes);
    inv_dh2_  = 1.0 / std::max(1.0, cfg.elev_barrier_m * cfg.elev_barrier_m);

    // 1. Precompute exact 1D fine-index support intervals for atomic-free P^T gather
    fine_i_beg_ = View1D<int>("dualres.fi_beg", nx_c_);
    fine_i_end_ = View1D<int>("dualres.fi_end", nx_c_);
    fine_j_beg_ = View1D<int>("dualres.fj_beg", ny_c_);
    fine_j_end_ = View1D<int>("dualres.fj_end", ny_c_);
    build_support_ranges_1d_(nx_f_, nx_c_, fine_i_beg_, fine_i_end_);
    build_support_ranges_1d_(ny_f_, ny_c_, fine_j_beg_, fine_j_end_);

    // 2. Optional coastal mask & terrain height views (fine & coarse)
    const bool has_lm_f = (land_mask_f.size() > 0 &&
                           land_mask_f.extent_int(0) == ny_f_ &&
                           land_mask_f.extent_int(1) == nx_f_);
    const bool has_ht_f = (h_topo_f.size() > 0 &&
                           h_topo_f.extent_int(0) == ny_f_ &&
                           h_topo_f.extent_int(1) == nx_f_);
    use_coast_   = cfg.enable_coastal_mask && has_lm_f;
    use_terrain_ = cfg.enable_terrain_weights && has_ht_f;

    if (use_coast_) {
        land_mask_f_ = land_mask_f;
        if (land_mask_c.size() > 0 &&
            land_mask_c.extent_int(0) == ny_c_ &&
            land_mask_c.extent_int(1) == nx_c_) {
            land_mask_c_ = land_mask_c;
        } else {
            land_mask_c_ = View2D<Real>("dualres.lm_c", ny_c_, nx_c_);
            coarsen_2d_avg_(land_mask_f_, land_mask_c_, /*threshold_mask=*/true);
        }
    } else {
        land_mask_f_ = View2D<Real>("dualres.lm_f_dummy", 1, 1);
        land_mask_c_ = View2D<Real>("dualres.lm_c_dummy", 1, 1);
    }

    if (use_terrain_) {
        h_topo_f_ = h_topo_f;
        if (h_topo_c.size() > 0 &&
            h_topo_c.extent_int(0) == ny_c_ &&
            h_topo_c.extent_int(1) == nx_c_) {
            h_topo_c_ = h_topo_c;
        } else {
            h_topo_c_ = View2D<Real>("dualres.ht_c", ny_c_, nx_c_);
            coarsen_2d_avg_(h_topo_f_, h_topo_c_, /*threshold_mask=*/false);
        }
    } else {
        h_topo_f_ = View2D<Real>("dualres.ht_f_dummy", 1, 1);
        h_topo_c_ = View2D<Real>("dualres.ht_c_dummy", 1, 1);
    }

    // 3. Precompute coarse-grid Gaspari-Cohn-matched recursive filter L_c^{1/2}
    z_levels_ = View1D<double>("dualres.z_levels", nz_);
    if (z_levels_m.extent_int(0) >= nz_) {
        auto hz_src = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, z_levels_m);
        auto hz_dst = Kokkos::create_mirror_view(z_levels_);
        for (int k = 0; k < nz_; ++k) hz_dst(k) = hz_src(k);
        Kokkos::deep_copy(z_levels_, hz_dst);
    } else {
        auto hz_dst = Kokkos::create_mirror_view(z_levels_);
        for (int k = 0; k < nz_; ++k) hz_dst(k) = 500.0 * static_cast<double>(k);
        Kokkos::deep_copy(z_levels_, hz_dst);
    }
    build_coarse_localization_(z_levels_m);

    // 4. Allocate single-member streaming FP64 localization scratch slab & reset batch scratch
    alpha_1m_ = View3D<double>("dualres.alpha_1m", nz_, ny_c_, nx_c_);
    release_batch_scratch();
    xp_3d_seq_.clear();
    xp_psfc_seq_.clear();
    time_s_seq_.clear();
    xp_3d_t0_snap_ = View4D<StorageReal>{};
    xp_psfc_t0_snap_ = View3D<StorageReal>{};
    n_ens_t0_snap_ = 0;
    has_4d_window_ = false;
    initialized_ = true;
}

void DualResEnVarOp::build_perturbations(const CoarseEnsembleMembers& members) {
    const int ne = members.n_ens();
    n_ens_ = ne;
    if (ne < 2 || !initialized_) return;

    xp_3d_   = View4D<StorageReal>("dualres.xp_3d", ne * kNumVars3D, nz_, ny_c_, nx_c_);
    xp_psfc_ = View3D<StorageReal>("dualres.xp_psfc", ne, ny_c_, nx_c_);
    xp_3d_seq_.clear();
    xp_psfc_seq_.clear();
    time_s_seq_.clear();
    pert_scale_ = 1.0;

    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double norm_p = std::max(0.0, cfg_.infl_factor) /
                          std::sqrt(static_cast<double>(ne - 1));
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_;

    auto mT  = members.T;
    auto mQv = members.qv;
    auto mU  = members.u;
    auto mV  = members.v;
    auto mPs = members.psfc;
    auto xp3 = xp_3d_;
    auto xpp = xp_psfc_;

    Kokkos::parallel_for(
        "dualres.build_xp_3d",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int jc, int ic) {
            double sT = 0.0, sQ = 0.0, sU = 0.0, sV = 0.0;
            for (int m = 0; m < ne; ++m) {
                sT += static_cast<double>(mT(m, k, jc, ic));
                sQ += static_cast<double>(mQv(m, k, jc, ic));
                sU += static_cast<double>(mU(m, k, jc, ic));
                sV += static_cast<double>(mV(m, k, jc, ic));
            }
            const double muT = sT * inv_ne;
            const double muQ = sQ * inv_ne;
            const double muU = sU * inv_ne;
            const double muV = sV * inv_ne;
            for (int m = 0; m < ne; ++m) {
                const int b = m * kNumVars3D;
                xp3(b + kVarT,  k, jc, ic) = StorageReal(static_cast<float>((static_cast<double>(mT(m, k, jc, ic))  - muT) * norm_p));
                xp3(b + kVarQv, k, jc, ic) = StorageReal(static_cast<float>((static_cast<double>(mQv(m, k, jc, ic)) - muQ) * norm_p));
                xp3(b + kVarU,  k, jc, ic) = StorageReal(static_cast<float>((static_cast<double>(mU(m, k, jc, ic))  - muU) * norm_p));
                xp3(b + kVarV,  k, jc, ic) = StorageReal(static_cast<float>((static_cast<double>(mV(m, k, jc, ic))  - muV) * norm_p));
            }
        });

    Kokkos::parallel_for(
        "dualres.build_xp_psfc",
        detail::make_dualres_policy_2d(nyc, nxc),
        KOKKOS_LAMBDA(int jc, int ic) {
            double sP = 0.0;
            for (int m = 0; m < ne; ++m) {
                sP += static_cast<double>(mPs(m, jc, ic));
            }
            const double muP = sP * inv_ne;
            for (int m = 0; m < ne; ++m) {
                xpp(m, jc, ic) = StorageReal(static_cast<float>((static_cast<double>(mPs(m, jc, ic)) - muP) * norm_p));
            }
        });
}

void DualResEnVarOp::bind_coarse_perturbations(const View4D<StorageReal>& pert_3d,
                               const View3D<StorageReal>& pert_psfc,
                               int n_ens,
                               bool apply_norm_and_infl) {
    if (!initialized_ || n_ens < 2) return;
    if (pert_3d.extent_int(0) != n_ens * kNumVars3D ||
        pert_3d.extent_int(1) != nz_ ||
        pert_3d.extent_int(2) != ny_c_ ||
        pert_3d.extent_int(3) != nx_c_ ||
        pert_psfc.extent_int(0) != n_ens ||
        pert_psfc.extent_int(1) != ny_c_ ||
        pert_psfc.extent_int(2) != nx_c_) {
        return;
    }
    n_ens_      = n_ens;
    xp_3d_      = pert_3d;
    xp_psfc_    = pert_psfc;
    xp_3d_seq_.clear();
    xp_psfc_seq_.clear();
    time_s_seq_.clear();
    if (n_ens_t0_snap_ != n_ens) {
        xp_3d_t0_snap_   = View4D<StorageReal>{};
        xp_psfc_t0_snap_ = View3D<StorageReal>{};
        n_ens_t0_snap_   = 0;
    }
    pert_scale_ = apply_norm_and_infl
        ? (std::max(0.0, cfg_.infl_factor) / std::sqrt(static_cast<double>(n_ens - 1)))
        : 1.0;
}

bool DualResEnVarOp::load_ensemble_netcdf_streaming(const std::string& path,
                                    const Grid& grid,
                                    const ReferenceState& ref,
                                    int max_members,
                                    std::vector<double>& time_s_out) {
    time_s_out.clear();
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    if (!initialized_) return false;
    int ncid = -1;
    if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) return false;
    auto close_nc = [&]() {
        if (ncid >= 0) {
            nc_close(ncid);
            ncid = -1;
        }
    };

    auto read_global_str_attr = [&](const char* attr_name) -> std::string {
        nc_type xtype = NC_NAT;
        size_t len = 0;
        if (nc_inq_att(ncid, NC_GLOBAL, attr_name, &xtype, &len) != NC_NOERR || len == 0) {
            return std::string{};
        }
        if (xtype == NC_CHAR) {
            std::string s(len, '\0');
            if (nc_get_att_text(ncid, NC_GLOBAL, attr_name, s.data()) != NC_NOERR) {
                return std::string{};
            }
            while (!s.empty() && (s.back() == '\0' || s.back() == ' ')) s.pop_back();
            return s;
        }
        if (xtype == NC_STRING) {
            std::vector<char*> ptrs(len, nullptr);
            if (nc_get_att_string(ncid, NC_GLOBAL, attr_name, ptrs.data()) != NC_NOERR) {
                return std::string{};
            }
            std::string res = (ptrs[0] != nullptr) ? std::string(ptrs[0]) : std::string{};
            nc_free_string(len, ptrs.data());
            return res;
        }
        return std::string{};
    };

    int vT = -1, vQ = -1, vU = -1, vV = -1, vP = -1;
    bool var_T_is_T = false;
    if (nc_inq_varid(ncid, "T", &vT) == NC_NOERR) {
        var_T_is_T = true;
    } else if (nc_inq_varid(ncid, "theta", &vT) != NC_NOERR) {
        close_nc();
        return false;
    }
    if (nc_inq_varid(ncid, "qv", &vQ) != NC_NOERR ||
        nc_inq_varid(ncid, "u",  &vU) != NC_NOERR ||
        nc_inq_varid(ncid, "v",  &vV) != NC_NOERR) {
        close_nc();
        return false;
    }
    if (nc_inq_varid(ncid, "psfc", &vP) != NC_NOERR &&
        nc_inq_varid(ncid, "Psfc", &vP) != NC_NOERR) {
        close_nc();
        return false;
    }

    int ndims_T = 0;
    int dimids_T[5] = {-1, -1, -1, -1, -1};
    if (nc_inq_varndims(ncid, vT, &ndims_T) != NC_NOERR ||
        (ndims_T != 4 && ndims_T != 5) ||
        nc_inq_vardimid(ncid, vT, dimids_T) != NC_NOERR) {
        close_nc();
        return false;
    }
    size_t dims_T[5] = {0, 0, 0, 0, 0};
    for (int d = 0; d < ndims_T; ++d) {
        if (nc_inq_dimlen(ncid, dimids_T[d], &dims_T[d]) != NC_NOERR) {
            close_nc();
            return false;
        }
    }
    const bool is_5d = (ndims_T == 5);
    const int nt      = is_5d ? static_cast<int>(dims_T[0]) : 1;
    const int ne_file = static_cast<int>(dims_T[is_5d ? 1 : 0]);
    const int nz_nc   = static_cast<int>(dims_T[is_5d ? 2 : 1]);
    const int ny_nc   = static_cast<int>(dims_T[is_5d ? 3 : 2]);
    const int nx_nc   = static_cast<int>(dims_T[is_5d ? 4 : 3]);
    const int ne      = (max_members > 0) ? std::min(ne_file, max_members) : ne_file;

    if (nt < 1 || ne < 2 || nz_nc != nz_ || nz_nc != grid.cfg.nz || ny_nc < 1 || nx_nc < 1) {
        close_nc();
        return false;
    }

    // Verify matching shapes for qv, u, v, and psfc
    auto check_var_dims = [&](int vid, int exp_ndims, const size_t* exp_dims) -> bool {
        int nd = 0;
        int dids[5] = {-1, -1, -1, -1, -1};
        if (nc_inq_varndims(ncid, vid, &nd) != NC_NOERR || nd != exp_ndims ||
            nc_inq_vardimid(ncid, vid, dids) != NC_NOERR) {
            return false;
        }
        for (int d = 0; d < nd; ++d) {
            size_t dl = 0;
            if (nc_inq_dimlen(ncid, dids[d], &dl) != NC_NOERR || dl != exp_dims[d]) return false;
        }
        return true;
    };
    const size_t exp_p_dims[4] = {
        is_5d ? static_cast<size_t>(nt) : static_cast<size_t>(ne_file),
        is_5d ? static_cast<size_t>(ne_file) : static_cast<size_t>(ny_nc),
        is_5d ? static_cast<size_t>(ny_nc) : static_cast<size_t>(nx_nc),
        is_5d ? static_cast<size_t>(nx_nc) : 0u
    };
    if (!check_var_dims(vQ, ndims_T, dims_T) ||
        !check_var_dims(vU, ndims_T, dims_T) ||
        !check_var_dims(vV, ndims_T, dims_T) ||
        !check_var_dims(vP, is_5d ? 4 : 3, exp_p_dims)) {
        close_nc();
        return false;
    }

    // Read optional time_s coordinate [s]
    std::vector<double> t_seq(static_cast<size_t>(nt), 0.0);
    int vTime = -1;
    if (nc_inq_varid(ncid, "time_s", &vTime) == NC_NOERR) {
        int ndt = 0;
        int didt[1] = {-1};
        size_t len_t = 0;
        if (nc_inq_varndims(ncid, vTime, &ndt) == NC_NOERR && ndt == 1 &&
            nc_inq_vardimid(ncid, vTime, didt) == NC_NOERR &&
            nc_inq_dimlen(ncid, didt[0], &len_t) == NC_NOERR &&
            static_cast<int>(len_t) == nt) {
            if (nc_get_var_double(ncid, vTime, t_seq.data()) != NC_NOERR) {
                close_nc();
                return false;
            }
            for (int t = 0; t < nt; ++t) {
                if (!std::isfinite(t_seq[static_cast<size_t>(t)])) {
                    close_nc();
                    return false;
                }
            }
        } else {
            for (int t = 0; t < nt; ++t) t_seq[static_cast<size_t>(t)] = static_cast<double>(t);
        }
    } else {
        for (int t = 0; t < nt; ++t) t_seq[static_cast<size_t>(t)] = static_cast<double>(t);
    }

    // Parse optional conversion metadata attributes
    const std::string temp_var_attr   = read_global_str_attr("temp_var");
    const std::string wind_frame_attr = read_global_str_attr("wind_frame");
    const bool convert_T_to_theta =
        (temp_var_attr == "T") || (temp_var_attr.empty() && var_T_is_T);
    const bool do_rot_lcc =
        grid.cfg.enable_map_factors && (wind_frame_attr != "grid");

    // Auto-match coarse (ny_c, nx_c) if file stride differs from initial DualResConfig
    if (ny_nc != ny_c_ || nx_nc != nx_c_) {
        DualResConfig new_cfg = cfg_;
        new_cfg.nx_c = nx_nc;
        new_cfg.ny_c = ny_nc;
        View1D<double> z_copy = z_levels_;
        View2D<Real> lm_copy = use_coast_ ? land_mask_f_ : View2D<Real>{};
        View2D<Real> ht_copy = use_terrain_ ? h_topo_f_ : View2D<Real>{};
        initialize(new_cfg, z_copy, lm_copy, ht_copy);
    }

    // Single-member host & device staging slabs (freed immediately on function exit!)
    const size_t n3_m = static_cast<size_t>(nz_nc) * static_cast<size_t>(ny_nc) * static_cast<size_t>(nx_nc);
    const size_t n2_m = static_cast<size_t>(ny_nc) * static_cast<size_t>(nx_nc);
    std::vector<float> h_buf3(n3_m, 0.0f);
    std::vector<float> h_buf2(n2_m, 0.0f);

    View4D<float>  d_slab3("dualres.nc_slab3", kNumVars3D, nz_nc, ny_nc, nx_nc);
    View2D<float>  d_slabp("dualres.nc_slabp", ny_nc, nx_nc);
    auto h_slab3 = Kokkos::create_mirror_view(d_slab3);
    auto h_slabp = Kokkos::create_mirror_view(d_slabp);

    View4D<double> d_ref3("dualres.nc_ref3", kNumVars3D, nz_nc, ny_nc, nx_nc);
    View2D<double> d_refp("dualres.nc_refp", ny_nc, nx_nc);
    View4D<double> d_sum3("dualres.nc_sum3", kNumVars3D, nz_nc, ny_nc, nx_nc);
    View2D<double> d_sump("dualres.nc_sump", ny_nc, nx_nc);

    std::vector<View4D<StorageReal>> seq_3d(static_cast<size_t>(nt));
    std::vector<View3D<StorageReal>> seq_psfc(static_cast<size_t>(nt));

    const double norm_p = std::max(0.0, cfg_.infl_factor) /
                          std::sqrt(static_cast<double>(ne - 1));
    const double inv_ne = 1.0 / static_cast<double>(ne);

    auto read_3d_member = [&](int vid, int t_idx, int m_idx, int comp) -> bool {
        size_t start[5] = {0, 0, 0, 0, 0};
        size_t count[5] = {0, 0, 0, 0, 0};
        if (is_5d) {
            start[0] = static_cast<size_t>(t_idx); count[0] = 1;
            start[1] = static_cast<size_t>(m_idx); count[1] = 1;
            start[2] = 0; count[2] = static_cast<size_t>(nz_nc);
            start[3] = 0; count[3] = static_cast<size_t>(ny_nc);
            start[4] = 0; count[4] = static_cast<size_t>(nx_nc);
        } else {
            start[0] = static_cast<size_t>(m_idx); count[0] = 1;
            start[1] = 0; count[1] = static_cast<size_t>(nz_nc);
            start[2] = 0; count[2] = static_cast<size_t>(ny_nc);
            start[3] = 0; count[3] = static_cast<size_t>(nx_nc);
        }
        if (nc_get_vara_float(ncid, vid, start, count, h_buf3.data()) != NC_NOERR) return false;
        size_t idx = 0;
        for (int k = 0; k < nz_nc; ++k) {
            for (int j = 0; j < ny_nc; ++j) {
                for (int i = 0; i < nx_nc; ++i) {
                    const float val = h_buf3[idx++];
                    if (!std::isfinite(val)) return false;
                    h_slab3(comp, k, j, i) = val;
                }
            }
        }
        return true;
    };

    auto read_2d_member = [&](int vid, int t_idx, int m_idx, float& max_val_out) -> bool {
        size_t start[4] = {0, 0, 0, 0};
        size_t count[4] = {0, 0, 0, 0};
        if (is_5d) {
            start[0] = static_cast<size_t>(t_idx); count[0] = 1;
            start[1] = static_cast<size_t>(m_idx); count[1] = 1;
            start[2] = 0; count[2] = static_cast<size_t>(ny_nc);
            start[3] = 0; count[3] = static_cast<size_t>(nx_nc);
        } else {
            start[0] = static_cast<size_t>(m_idx); count[0] = 1;
            start[1] = 0; count[1] = static_cast<size_t>(ny_nc);
            start[2] = 0; count[2] = static_cast<size_t>(nx_nc);
        }
        if (nc_get_vara_float(ncid, vid, start, count, h_buf2.data()) != NC_NOERR) return false;
        size_t idx = 0;
        float vmax = -1.0e30f;
        for (int j = 0; j < ny_nc; ++j) {
            for (int i = 0; i < nx_nc; ++i) {
                const float val = h_buf2[idx++];
                if (!std::isfinite(val)) return false;
                if (val > vmax) vmax = val;
                h_slabp(j, i) = val;
            }
        }
        max_val_out = vmax;
        return true;
    };

    for (int t = 0; t < nt; ++t) {
        const std::string tag3 = "dualres.xp3_t" + std::to_string(t);
        const std::string tagp = "dualres.xpp_t" + std::to_string(t);
        seq_3d[static_cast<size_t>(t)]   = View4D<StorageReal>(tag3, ne * kNumVars3D, nz_nc, ny_nc, nx_nc);
        seq_psfc[static_cast<size_t>(t)] = View3D<StorageReal>(tagp, ne, ny_nc, nx_nc);
        Kokkos::deep_copy(d_sum3, 0.0);
        Kokkos::deep_copy(d_sump, 0.0);

        bool convert_ps_to_pi = false;
        for (int m = 0; m < ne; ++m) {
            float max_ps_m = 0.0f;
            if (!read_3d_member(vT, t, m, kVarT) ||
                !read_3d_member(vQ, t, m, kVarQv) ||
                !read_3d_member(vU, t, m, kVarU) ||
                !read_3d_member(vV, t, m, kVarV) ||
                !read_2d_member(vP, t, m, max_ps_m)) {
                close_nc();
                return false;
            }
            if (m == 0) convert_ps_to_pi = (max_ps_m > 1000.0f);

            Kokkos::deep_copy(d_slab3, h_slab3);
            Kokkos::deep_copy(d_slabp, h_slabp);
            stream_ingest_member_gpu_(
                grid, ref, m, convert_T_to_theta, convert_ps_to_pi, do_rot_lcc,
                d_slab3, d_slabp, d_ref3, d_refp, d_sum3, d_sump,
                seq_3d[static_cast<size_t>(t)], seq_psfc[static_cast<size_t>(t)]);
        }

        stream_finalize_center_gpu_(
            ne, inv_ne, norm_p, d_sum3, d_sump,
            seq_3d[static_cast<size_t>(t)], seq_psfc[static_cast<size_t>(t)]);
    }

    close_nc();

    // Commit loaded multi-time BF16 ensemble snapshots cleanly
    xp_3d_seq_       = std::move(seq_3d);
    xp_psfc_seq_     = std::move(seq_psfc);
    time_s_seq_      = t_seq;
    time_s_out       = t_seq;
    n_ens_           = ne;
    pert_scale_      = 1.0;
    xp_3d_           = xp_3d_seq_.back();
    xp_psfc_         = xp_psfc_seq_.back();
    xp_3d_t0_snap_   = View4D<StorageReal>{};
    xp_psfc_t0_snap_ = View3D<StorageReal>{};
    n_ens_t0_snap_   = 0;

    if (nt >= 2) {
        set_leg_4d_window(time_s_seq_.front(), time_s_seq_.back());
    } else {
        has_4d_window_ = false;
        t0_idx0_ = 0; t0_idx1_ = 0; t0_w0_ = 1.0; t0_w1_ = 0.0;
        t1_idx0_ = 0; t1_idx1_ = 0; t1_w0_ = 1.0; t1_w1_ = 0.0;
    }
    return true;
#else
    (void)path; (void)grid; (void)ref; (void)max_members;
    return false;
#endif
}

void DualResEnVarOp::snapshot_start_endpoint() {
    if (!has_ensemble()) return;
    xp_3d_t0_snap_   = View4D<StorageReal>("dualres.xp3_t0_snap", xp_3d_.extent_int(0), nz_, ny_c_, nx_c_);
    xp_psfc_t0_snap_ = View3D<StorageReal>("dualres.xpp_t0_snap", n_ens_, ny_c_, nx_c_);
    Kokkos::deep_copy(xp_3d_t0_snap_, xp_3d_);
    Kokkos::deep_copy(xp_psfc_t0_snap_, xp_psfc_);
    n_ens_t0_snap_      = n_ens_;
    pert_scale_t0_snap_ = pert_scale_;
    has_4d_window_      = true;
}

void DualResEnVarOp::set_leg_4d_window(double t_leg_start_s, double t_leg_end_s) {
    if (!initialized_ || n_ens_ < 2) {
        has_4d_window_ = false;
        return;
    }
    const int nt = static_cast<int>(time_s_seq_.size());
    if (nt >= 2 && static_cast<int>(xp_3d_seq_.size()) == nt) {
        auto compute_bracket = [&](double tq, int& i0, int& i1, double& w0, double& w1) {
            if (tq <= time_s_seq_.front()) {
                i0 = 0; i1 = 0; w0 = 1.0; w1 = 0.0;
                return;
            }
            if (tq >= time_s_seq_.back()) {
                i0 = nt - 1; i1 = nt - 1; w0 = 1.0; w1 = 0.0;
                return;
            }
            for (int s = 0; s < nt - 1; ++s) {
                const double ta = time_s_seq_[static_cast<size_t>(s)];
                const double tb = time_s_seq_[static_cast<size_t>(s + 1)];
                if (tq <= tb || s == nt - 2) {
                    const double dt = tb - ta;
                    const double alpha = (dt > 1.0e-12)
                        ? std::max(0.0, std::min(1.0, (tq - ta) / dt))
                        : 0.0;
                    i0 = s;
                    i1 = s + 1;
                    w0 = 1.0 - alpha;
                    w1 = alpha;
                    return;
                }
            }
            i0 = nt - 1; i1 = nt - 1; w0 = 1.0; w1 = 0.0;
        };
        compute_bracket(t_leg_start_s, t0_idx0_, t0_idx1_, t0_w0_, t0_w1_);
        compute_bracket(t_leg_end_s,   t1_idx0_, t1_idx1_, t1_w0_, t1_w1_);
        // Keep xp_3d_ / xp_psfc_ bound to nearest end-slot snapshot for 3D fallback callers
        const int end_near = (t1_w1_ >= 0.5) ? t1_idx1_ : t1_idx0_;
        xp_3d_   = xp_3d_seq_[static_cast<size_t>(end_near)];
        xp_psfc_ = xp_psfc_seq_[static_cast<size_t>(end_near)];
        has_4d_window_ = true;
    } else if (xp_3d_.size() > 0) {
        // Mode B (CoarseEnsembleStepper snapshot or stationary single-time fallback)
        t0_idx0_ = 0; t0_idx1_ = 0; t0_w0_ = 1.0; t0_w1_ = 0.0;
        t1_idx0_ = 0; t1_idx1_ = 0; t1_w0_ = 1.0; t1_w1_ = 0.0;
        has_4d_window_ = true;
    } else {
        has_4d_window_ = false;
    }
}

void DualResEnVarOp::prolongate_member_endpoint(int m, bool end_slot, const View4D<double>& dx_f5_out) const {
    if (!initialized_ || !has_ensemble() || m < 0 || m >= n_ens_ ||
        dx_f5_out.extent_int(0) < 5 || dx_f5_out.extent_int(1) != nz_ ||
        dx_f5_out.extent_int(2) != ny_f_ || dx_f5_out.extent_int(3) != nx_f_) {
        if (dx_f5_out.size() > 0) Kokkos::deep_copy(dx_f5_out, 0.0);
        return;
    }

    View4D<StorageReal> xp3_a, xp3_b;
    View3D<StorageReal> xpp_a, xpp_b;
    double wa = 1.0, wb = 0.0, psc = pert_scale_;
    resolve_endpoint_views_(end_slot, xp3_a, xp3_b, xpp_a, xpp_b, wa, wb, psc);

    const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
    const int b = m * kNumVars3D;
    const bool uc = use_coast_, ut = use_terrain_;
    const double idh2 = inv_dh2_;
    const double sa = psc * wa;
    const double sb = psc * wb;
    const bool has_b = (wb != 0.0);
    auto lmf = land_mask_f_; auto lmc = land_mask_c_;
    auto htf = h_topo_f_;    auto htc = h_topo_c_;

    Kokkos::parallel_for(
        "dualres.prolong_endpoint_1m",
        detail::make_dualres_policy_3d(nz, nyf, nxf),
        KOKKOS_LAMBDA(int k, int jf, int if_) {
            const detail::ProlongStencil st = detail::eval_prolong_stencil(
                jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, sp = 0.0;
            for (int c = 0; c < 4; ++c) {
                const double w = st.w[c];
                const int cj = st.jc[c], ci = st.ic[c];
                double v0 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 0, k, cj, ci)));
                double v1 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 1, k, cj, ci)));
                double v2 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 2, k, cj, ci)));
                double v3 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 3, k, cj, ci)));
                if (has_b) {
                    v0 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 0, k, cj, ci)));
                    v1 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 1, k, cj, ci)));
                    v2 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 2, k, cj, ci)));
                    v3 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 3, k, cj, ci)));
                }
                s0 += w * v0;
                s1 += w * v1;
                s2 += w * v2;
                s3 += w * v3;
                if (k == 0) {
                    double vp = sa * static_cast<double>(static_cast<float>(xpp_a(m, cj, ci)));
                    if (has_b) vp += sb * static_cast<double>(static_cast<float>(xpp_b(m, cj, ci)));
                    sp += w * vp;
                }
            }
            dx_f5_out(0, k, jf, if_) = (k == 0) ? sp : 0.0;
            dx_f5_out(1, k, jf, if_) = s0;
            dx_f5_out(2, k, jf, if_) = s1;
            dx_f5_out(3, k, jf, if_) = s2;
            dx_f5_out(4, k, jf, if_) = s3;
        });
}

void DualResEnVarOp::compute_col_loc_weights(const View2D<double>& w_raw,
                             View2D<double>& col_loc_w_out) const {
    const int n_obs = w_raw.extent_int(0);
    const int nz    = w_raw.extent_int(1);
    if (n_obs <= 0 || nz <= 0) {
        col_loc_w_out = View2D<double>{};
        return;
    }
    if (col_loc_w_out.extent_int(0) != n_obs || col_loc_w_out.extent_int(1) != nz) {
        col_loc_w_out = View2D<double>("dualres.col_loc_w", n_obs, nz);
    }

    const bool do_z = initialized_ && (nz == nz_) && (nz > 1) && (cfg_.vert_loc_m > 0.0);
    const int np = n_passes_;
    auto wz  = wz_;
    auto cpz = cp_z_;
    auto idz = id_z_;
    auto nzv = norm_z_;
    auto clw = col_loc_w_out;

    const int max_chunk = std::min(n_obs, 4096);
    View2D<double> tmp("dualres.clw_tmp", max_chunk, nz);

    for (int i0 = 0; i0 < n_obs; i0 += max_chunk) {
        const int cnt = std::min(max_chunk, n_obs - i0);
        Kokkos::parallel_for(
            "dualres.compute_col_loc_w",
            Kokkos::RangePolicy<ExecSpace>(0, cnt),
            KOKKOS_LAMBDA(int ci) {
                const int i = i0 + ci;
                double wsum = 0.0;
                for (int k = 0; k < nz; ++k) {
                    const double v = w_raw(i, k);
                    const double av = Kokkos::isfinite(v) ? Kokkos::abs(v) : 0.0;
                    wsum += av;
                }
                if (wsum <= 1.0e-30) {
                    for (int k = 0; k < nz; ++k) clw(i, k) = 0.0;
                    return;
                }
                const double inv_sum = 1.0 / wsum;
                for (int k = 0; k < nz; ++k) {
                    const double v = w_raw(i, k);
                    const double wk = (Kokkos::isfinite(v) ? Kokkos::abs(v) : 0.0) * inv_sum;
                    clw(i, k) = wk;
                    tmp(ci, k) = do_z ? (wk * nzv(k)) : wk;
                }
                if (do_z) {
                    for (int p = 0; p < np; ++p) {
                        tmp(ci, 0) *= idz(0);
                        for (int k = 1; k < nz; ++k) {
                            tmp(ci, k) = (tmp(ci, k) + wz(k - 1) * tmp(ci, k - 1)) * idz(k);
                        }
                        for (int k = nz - 2; k >= 0; --k) {
                            tmp(ci, k) -= cpz(k) * tmp(ci, k + 1);
                        }
                    }
                }
                double s2 = 0.0;
                for (int k = 0; k < nz; ++k) {
                    const double tv = tmp(ci, k);
                    s2 += tv * tv;
                }
                const double inv_nrm = (s2 > 1.0e-30) ? (1.0 / Kokkos::sqrt(s2)) : 1.0;
                for (int k = 0; k < nz; ++k) clw(i, k) *= inv_nrm;
            });
    }
}

void DualResEnVarOp::apply_B_ens_4d_dual(int n_obs,
                         const View1D<DualRes4DObsMeta>& d_meta,
                         const View2D<double>& yb_4d,
                         const View2D<double>& col_loc_w,
                         const View1D<double>& y_r,
                         const View1D<double>& y_out,
                         double scale,
                         double* v_norm2_out,
                         const View4D<double>* dx_f5_out) const {
    if (v_norm2_out != nullptr) *v_norm2_out = 0.0;
    if (!initialized_ || !has_ensemble() || n_obs <= 0 ||
        yb_4d.extent_int(0) < n_obs || yb_4d.extent_int(1) < n_ens_) {
        if (y_out.size() > 0) Kokkos::deep_copy(y_out, 0.0);
        if (dx_f5_out != nullptr && dx_f5_out->size() > 0) Kokkos::deep_copy(*dx_f5_out, 0.0);
        return;
    }

    const int bm_target = std::min(n_ens_, 8);
    ensure_batch_scratch_(bm_target);

    const bool alias_y = (y_out.data() == y_r.data());
    View1D<double> y_acc = alias_y ? View1D<double>("dualres.y4d_acc", n_obs) : y_out;
    Kokkos::deep_copy(y_acc, 0.0);

    const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
    const int bm = batch_m_;
    const double inv_nz = 1.0 / static_cast<double>(std::max(1, nz));
    const bool has_clw = (col_loc_w.extent_int(0) >= n_obs && col_loc_w.extent_int(1) >= nz);
    const bool do_primal = (dx_f5_out != nullptr &&
                            dx_f5_out->extent_int(0) >= 5 &&
                            dx_f5_out->extent_int(1) == nz_ &&
                            dx_f5_out->extent_int(2) == ny_f_ &&
                            dx_f5_out->extent_int(3) == nx_f_);

    View4D<StorageReal> xp3_a, xp3_b;
    View3D<StorageReal> xpp_a, xpp_b;
    double wa = 1.0, wb = 0.0, psc = pert_scale_;
    if (do_primal) {
        resolve_endpoint_views_(/*end_slot=*/true, xp3_a, xp3_b, xpp_a, xpp_b, wa, wb, psc);
    }
    const double sa = psc * wa;
    const double sb = psc * wb;
    const bool has_b = (wb != 0.0);

    auto ab   = alpha_bat_;
    auto dxc3 = work_dxc3_;
    auto dxcp = work_dxcp_;
    double total_v_norm2 = 0.0;

    for (int m0 = 0; m0 < n_ens_; m0 += bm) {
        const int b_cnt = std::min(bm, n_ens_ - m0);
        const bool first_batch = (m0 == 0);

        Kokkos::deep_copy(ab, 0.0);

        // 1. Adjoint scatter g_alpha = H_4D_dual^T y_r on coarse grid (nz, ny_c, nx_c, b_cnt)
        Kokkos::parallel_for(
            "dualres.h4d_adj_bat",
            Kokkos::RangePolicy<ExecSpace>(0, n_obs),
            KOKKOS_LAMBDA(int i) {
                const double yi = y_r(i);
                if (yi == 0.0) return;
                const DualRes4DObsMeta ob = d_meta(i);
                if (ob.type <= 3) return;
                const ObsType tp = static_cast<ObsType>(ob.type);
                const int jj[2] = {
                    Kokkos::max(0, Kokkos::min(nyc - 1, ob.jc0)),
                    Kokkos::max(0, Kokkos::min(nyc - 1, ob.jc1))
                };
                const int ii[2] = {
                    Kokkos::max(0, Kokkos::min(nxc - 1, ob.ic0)),
                    Kokkos::max(0, Kokkos::min(nxc - 1, ob.ic1))
                };
                const double wh[4] = {
                    (1.0 - ob.wyc) * (1.0 - ob.wxc),
                    (1.0 - ob.wyc) * ob.wxc,
                    ob.wyc * (1.0 - ob.wxc),
                    ob.wyc * ob.wxc
                };
                if (tp == ObsType::Psfc) {
                    for (int mb = 0; mb < b_cnt; ++mb) {
                        const double wm = yb_4d(i, m0 + mb) * yi;
                        if (wm == 0.0) continue;
                        for (int c = 0; c < 4; ++c) {
                            Kokkos::atomic_add(&ab(0, jj[c >> 1], ii[c & 1], mb), wh[c] * wm);
                        }
                    }
                } else if (tp == ObsType::IPW || is_col_jac_obs(tp)) {
                    for (int mb = 0; mb < b_cnt; ++mb) {
                        const double wm = yb_4d(i, m0 + mb) * yi;
                        if (wm == 0.0) continue;
                        for (int c = 0; c < 4; ++c) {
                            const int cj = jj[c >> 1], ci = ii[c & 1];
                            const double wc = wh[c] * wm;
                            if (has_clw) {
                                for (int k = 0; k < nz; ++k) {
                                    const double wk = col_loc_w(i, k);
                                    if (wk != 0.0) Kokkos::atomic_add(&ab(k, cj, ci, mb), wc * wk);
                                }
                            } else {
                                for (int k = 0; k < nz; ++k) {
                                    Kokkos::atomic_add(&ab(k, cj, ci, mb), wc * inv_nz);
                                }
                            }
                        }
                    }
                } else {
                    const int kk[2] = {
                        Kokkos::max(0, Kokkos::min(nz - 1, ob.k0)),
                        Kokkos::max(0, Kokkos::min(nz - 1, ob.k1))
                    };
                    const double wz_a[2] = {1.0 - ob.wz, ob.wz};
                    for (int mb = 0; mb < b_cnt; ++mb) {
                        const double wm = yb_4d(i, m0 + mb) * yi;
                        if (wm == 0.0) continue;
                        for (int kz = 0; kz < 2; ++kz) {
                            for (int c = 0; c < 4; ++c) {
                                Kokkos::atomic_add(
                                    &ab(kk[kz], jj[c >> 1], ii[c & 1], mb),
                                    wz_a[kz] * wh[c] * wm);
                            }
                        }
                    }
                }
            });

        // 2. Adjoint coarse localization v_c = L_c^{1/2 T} g_alpha
        smooth_scale_batch_z_(ab, b_cnt, true);
        smooth_scale_batch_y_(ab, b_cnt, true);
        smooth_scale_batch_x_(ab, b_cnt, true);

        if (v_norm2_out != nullptr) {
            double batch_v2 = 0.0;
            const int64_t n_tot = static_cast<int64_t>(nz) * nyc * nxc * b_cnt;
            Kokkos::parallel_reduce(
                "dualres.h4d_vnorm2_bat",
                Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_tot),
                KOKKOS_LAMBDA(int64_t tid, double& acc) {
                    const int mb = static_cast<int>(tid % b_cnt);
                    int64_t rem  = tid / b_cnt;
                    const int ic = static_cast<int>(rem % nxc);
                    rem /= nxc;
                    const int jc = static_cast<int>(rem % nyc);
                    const int k  = static_cast<int>(rem / nyc);
                    const double v = ab(k, jc, ic, mb);
                    acc += v * v;
                },
                batch_v2);
            total_v_norm2 += batch_v2;
        }

        // 3. Forward coarse localization alpha = L_c^{1/2} v_c
        smooth_scale_batch_x_(ab, b_cnt, false);
        smooth_scale_batch_y_(ab, b_cnt, false);
        smooth_scale_batch_z_(ab, b_cnt, false);

        // 4. Forward obs-space gather y_out += scale * H_4D_dual(alpha)
        Kokkos::parallel_for(
            "dualres.h4d_fwd_bat",
            Kokkos::RangePolicy<ExecSpace>(0, n_obs),
            KOKKOS_LAMBDA(int i) {
                const DualRes4DObsMeta ob = d_meta(i);
                if (ob.type <= 3) return;
                const ObsType tp = static_cast<ObsType>(ob.type);
                const int jj[2] = {
                    Kokkos::max(0, Kokkos::min(nyc - 1, ob.jc0)),
                    Kokkos::max(0, Kokkos::min(nyc - 1, ob.jc1))
                };
                const int ii[2] = {
                    Kokkos::max(0, Kokkos::min(nxc - 1, ob.ic0)),
                    Kokkos::max(0, Kokkos::min(nxc - 1, ob.ic1))
                };
                const double wh[4] = {
                    (1.0 - ob.wyc) * (1.0 - ob.wxc),
                    (1.0 - ob.wyc) * ob.wxc,
                    ob.wyc * (1.0 - ob.wxc),
                    ob.wyc * ob.wxc
                };
                double val = 0.0;
                if (tp == ObsType::Psfc) {
                    for (int mb = 0; mb < b_cnt; ++mb) {
                        double ae = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            ae += wh[c] * ab(0, jj[c >> 1], ii[c & 1], mb);
                        }
                        val += yb_4d(i, m0 + mb) * ae;
                    }
                } else if (tp == ObsType::IPW || is_col_jac_obs(tp)) {
                    for (int mb = 0; mb < b_cnt; ++mb) {
                        double ae = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            const int cj = jj[c >> 1], ci = ii[c & 1];
                            double col = 0.0;
                            if (has_clw) {
                                for (int k = 0; k < nz; ++k) {
                                    const double wk = col_loc_w(i, k);
                                    if (wk != 0.0) col += wk * ab(k, cj, ci, mb);
                                }
                            } else {
                                for (int k = 0; k < nz; ++k) col += inv_nz * ab(k, cj, ci, mb);
                            }
                            ae += wh[c] * col;
                        }
                        val += yb_4d(i, m0 + mb) * ae;
                    }
                } else {
                    const int kk[2] = {
                        Kokkos::max(0, Kokkos::min(nz - 1, ob.k0)),
                        Kokkos::max(0, Kokkos::min(nz - 1, ob.k1))
                    };
                    const double wz_a[2] = {1.0 - ob.wz, ob.wz};
                    for (int mb = 0; mb < b_cnt; ++mb) {
                        double ae = 0.0;
                        for (int kz = 0; kz < 2; ++kz) {
                            for (int c = 0; c < 4; ++c) {
                                ae += wz_a[kz] * wh[c] * ab(kk[kz], jj[c >> 1], ii[c & 1], mb);
                            }
                        }
                        val += yb_4d(i, m0 + mb) * ae;
                    }
                }
                y_acc(i) += scale * val;
            });

        // 5a. Optional primal recovery accumulation on coarse grid using t_a end-slot perturbations
        if (do_primal) {
            Kokkos::parallel_for(
                "dualres.h4d_primal_acc",
                detail::make_dualres_policy_3d(nz, nyc, nxc),
                KOKKOS_LAMBDA(int k, int jc, int ic) {
                    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, sp = 0.0;
                    for (int mb = 0; mb < b_cnt; ++mb) {
                        const int m = m0 + mb;
                        const int b = m * 4;
                        const double a_val = ab(k, jc, ic, mb);
                        double v0 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 0, k, jc, ic)));
                        double v1 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 1, k, jc, ic)));
                        double v2 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 2, k, jc, ic)));
                        double v3 = sa * static_cast<double>(static_cast<float>(xp3_a(b + 3, k, jc, ic)));
                        if (has_b) {
                            v0 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 0, k, jc, ic)));
                            v1 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 1, k, jc, ic)));
                            v2 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 2, k, jc, ic)));
                            v3 += sb * static_cast<double>(static_cast<float>(xp3_b(b + 3, k, jc, ic)));
                        }
                        s0 += a_val * v0;
                        s1 += a_val * v1;
                        s2 += a_val * v2;
                        s3 += a_val * v3;
                        if (k == 0) {
                            double vp = sa * static_cast<double>(static_cast<float>(xpp_a(m, jc, ic)));
                            if (has_b) vp += sb * static_cast<double>(static_cast<float>(xpp_b(m, jc, ic)));
                            sp += a_val * vp;
                        }
                    }
                    if (first_batch) {
                        dxc3(0, k, jc, ic) = s0;
                        dxc3(1, k, jc, ic) = s1;
                        dxc3(2, k, jc, ic) = s2;
                        dxc3(3, k, jc, ic) = s3;
                        if (k == 0) dxcp(jc, ic) = sp;
                    } else {
                        dxc3(0, k, jc, ic) += s0;
                        dxc3(1, k, jc, ic) += s1;
                        dxc3(2, k, jc, ic) += s2;
                        dxc3(3, k, jc, ic) += s3;
                        if (k == 0) dxcp(jc, ic) += sp;
                    }
                });
        }
    }

    if (alias_y) Kokkos::deep_copy(y_out, y_acc);
    if (v_norm2_out != nullptr) *v_norm2_out = total_v_norm2;

    // 5b. Hoisted prolongation P(dxc3, dxcp) -> *dx_f5_out ONCE at primal recovery
    if (do_primal) {
        const int nyf = ny_f_, nxf = nx_f_;
        const bool uc = use_coast_, ut = use_terrain_;
        const double idh2 = inv_dh2_;
        auto lmf = land_mask_f_; auto lmc = land_mask_c_;
        auto htf = h_topo_f_;    auto htc = h_topo_c_;
        auto dxf = *dx_f5_out;

        Kokkos::parallel_for(
            "dualres.h4d_primal_prolong",
            detail::make_dualres_policy_3d(nz, nyf, nxf),
            KOKKOS_LAMBDA(int k, int jf, int if_) {
                const detail::ProlongStencil st = detail::eval_prolong_stencil(
                    jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, sp = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const int cj = st.jc[c], ci = st.ic[c];
                    const double w = st.w[c];
                    s1 += w * dxc3(0, k, cj, ci);
                    s2 += w * dxc3(1, k, cj, ci);
                    s3 += w * dxc3(2, k, cj, ci);
                    s4 += w * dxc3(3, k, cj, ci);
                    if (k == 0) sp += w * dxcp(cj, ci);
                }
                dxf(0, k, jf, if_) = (k == 0) ? (scale * sp) : 0.0;
                dxf(1, k, jf, if_) = scale * s1;
                dxf(2, k, jf, if_) = scale * s2;
                dxf(3, k, jf, if_) = scale * s3;
                dxf(4, k, jf, if_) = scale * s4;
            });
    }
}

void DualResEnVarOp::build_perturbations_from_fine_state(const Grid& fine_grid,
                                         const ReferenceState& fine_ref,
                                         const State& fine_ens_state,
                                         bool use_temperature_k,
                                         bool use_psfc_pa) {
    const int ne = fine_ens_state.n_ens;
    if (ne < 2 || !initialized_) return;

    CoarseEnsembleMembers coarse("dualres.fine2coarse", ne, nz_, ny_c_, nx_c_);
    const int ng   = fine_grid.cfg.ng;
    const int nyf  = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_, nz = nz_;
    const double cp_rd = double(phys::cp) / double(phys::Rd);
    const double p0_d  = double(phys::p0);

    auto thb = fine_ref.theta_bar;
    auto pib = fine_ref.pi_bar;
    auto thp = fine_ens_state.theta_p;
    auto pip = fine_ens_state.pi_p;
    auto qv  = fine_ens_state.qv;
    auto u   = fine_ens_state.u;
    auto v   = fine_ens_state.v;

    auto cT  = coarse.T;
    auto cQv = coarse.qv;
    auto cU  = coarse.u;
    auto cV  = coarse.v;
    auto cPs = coarse.psfc;

    Kokkos::parallel_for(
        "dualres.restrict_fine_state_3d",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, nyc, nxc}),
        KOKKOS_LAMBDA(int m, int k, int jc, int ic) {
            const int jf0 = (jc * nyf) / nyc;
            const int jf1 = Kokkos::max(jf0 + 1, ((jc + 1) * nyf) / nyc);
            const int if0 = (ic * nxf) / nxc;
            const int if1 = Kokkos::max(if0 + 1, ((ic + 1) * nxf) / nxc);
            double sT = 0.0, sQ = 0.0, sU = 0.0, sV = 0.0;
            int cnt = 0;
            for (int jf = jf0; jf < jf1 && jf < nyf; ++jf) {
                const int gj = ng + jf;
                for (int if_ = if0; if_ < if1 && if_ < nxf; ++if_) {
                    const int gi = ng + if_;
                    const double th_tot = static_cast<double>(thb(k, gj, gi) + thp(m, k, gj, gi));
                    const double pi_tot = Kokkos::max(0.05, static_cast<double>(pib(k, gj, gi) + pip(m, k, gj, gi)));
                    sT += use_temperature_k ? (th_tot * pi_tot) : static_cast<double>(thp(m, k, gj, gi));
                    sQ += static_cast<double>(qv(m, k, gj, gi));
                    sU += 0.5 * static_cast<double>(u(m, k, gj, gi) + u(m, k, gj, gi + 1));
                    sV += 0.5 * static_cast<double>(v(m, k, gj, gi) + v(m, k, gj + 1, gi));
                    ++cnt;
                }
            }
            const double inv_cnt = 1.0 / static_cast<double>(Kokkos::max(1, cnt));
            cT(m, k, jc, ic)  = static_cast<Real>(sT * inv_cnt);
            cQv(m, k, jc, ic) = static_cast<Real>(sQ * inv_cnt);
            cU(m, k, jc, ic)  = static_cast<Real>(sU * inv_cnt);
            cV(m, k, jc, ic)  = static_cast<Real>(sV * inv_cnt);
        });

    Kokkos::parallel_for(
        "dualres.restrict_fine_state_psfc",
        detail::make_dualres_policy_3d(ne, nyc, nxc),
        KOKKOS_LAMBDA(int m, int jc, int ic) {
            const int jf0 = (jc * nyf) / nyc;
            const int jf1 = Kokkos::max(jf0 + 1, ((jc + 1) * nyf) / nyc);
            const int if0 = (ic * nxf) / nxc;
            const int if1 = Kokkos::max(if0 + 1, ((ic + 1) * nxf) / nxc);
            double sP = 0.0;
            int cnt = 0;
            for (int jf = jf0; jf < jf1 && jf < nyf; ++jf) {
                const int gj = ng + jf;
                for (int if_ = if0; if_ < if1 && if_ < nxf; ++if_) {
                    const int gi = ng + if_;
                    const double pi0 = Kokkos::max(0.05, static_cast<double>(pib(0, gj, gi) + pip(m, 0, gj, gi)));
                    sP += use_psfc_pa ? (p0_d * Kokkos::pow(pi0, cp_rd))
                                      : static_cast<double>(pip(m, 0, gj, gi));
                    ++cnt;
                }
            }
            cPs(m, jc, ic) = static_cast<Real>(sP / static_cast<double>(Kokkos::max(1, cnt)));
        });

    build_perturbations(coarse);
}

void DualResEnVarOp::prolongate_3d(const View3D<double>& x_c, const View3D<double>& x_f) const {
    const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
    const bool uc = use_coast_, ut = use_terrain_;
    const double idh2 = inv_dh2_;
    auto lmf = land_mask_f_; auto lmc = land_mask_c_;
    auto htf = h_topo_f_;    auto htc = h_topo_c_;

    Kokkos::parallel_for(
        "dualres.prolong_3d",
        detail::make_dualres_policy_3d(nz, nyf, nxf),
        KOKKOS_LAMBDA(int k, int jf, int if_) {
            const detail::ProlongStencil st = detail::eval_prolong_stencil(
                jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
            double val = 0.0;
            for (int c = 0; c < 4; ++c) {
                val += st.w[c] * x_c(k, st.jc[c], st.ic[c]);
            }
            x_f(k, jf, if_) = val;
        });
}

void DualResEnVarOp::prolongate_2d(const View2D<double>& x_c, const View2D<double>& x_f) const {
    const int nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
    const bool uc = use_coast_, ut = use_terrain_;
    const double idh2 = inv_dh2_;
    auto lmf = land_mask_f_; auto lmc = land_mask_c_;
    auto htf = h_topo_f_;    auto htc = h_topo_c_;

    Kokkos::parallel_for(
        "dualres.prolong_2d",
        detail::make_dualres_policy_2d(nyf, nxf),
        KOKKOS_LAMBDA(int jf, int if_) {
            const detail::ProlongStencil st = detail::eval_prolong_stencil(
                jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
            double val = 0.0;
            for (int c = 0; c < 4; ++c) {
                val += st.w[c] * x_c(st.jc[c], st.ic[c]);
            }
            x_f(jf, if_) = val;
        });
}

void DualResEnVarOp::restrict_adj_3d(const View3D<double>& y_f, const View3D<double>& y_c) const {
    const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
    const bool uc = use_coast_, ut = use_terrain_;
    const double idh2 = inv_dh2_;
    auto lmf = land_mask_f_; auto lmc = land_mask_c_;
    auto htf = h_topo_f_;    auto htc = h_topo_c_;
    auto jbeg = fine_j_beg_; auto jend = fine_j_end_;
    auto ibeg = fine_i_beg_; auto iend = fine_i_end_;

    Kokkos::parallel_for(
        "dualres.restrict_adj_3d",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int jc, int ic) {
            const int jf0 = jbeg(jc), jf1 = jend(jc);
            const int if0 = ibeg(ic), if1 = iend(ic);
            double acc = 0.0;
            for (int jf = jf0; jf < jf1; ++jf) {
                for (int if_ = if0; if_ < if1; ++if_) {
                    const detail::ProlongStencil st = detail::eval_prolong_stencil(
                        jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                    double w_hit = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                    }
                    if (w_hit != 0.0) acc += w_hit * y_f(k, jf, if_);
                }
            }
            y_c(k, jc, ic) = acc;
        });
}

void DualResEnVarOp::restrict_adj_2d(const View2D<double>& y_f, const View2D<double>& y_c) const {
    const int nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
    const bool uc = use_coast_, ut = use_terrain_;
    const double idh2 = inv_dh2_;
    auto lmf = land_mask_f_; auto lmc = land_mask_c_;
    auto htf = h_topo_f_;    auto htc = h_topo_c_;
    auto jbeg = fine_j_beg_; auto jend = fine_j_end_;
    auto ibeg = fine_i_beg_; auto iend = fine_i_end_;

    Kokkos::parallel_for(
        "dualres.restrict_adj_2d",
        detail::make_dualres_policy_2d(nyc, nxc),
        KOKKOS_LAMBDA(int jc, int ic) {
            const int jf0 = jbeg(jc), jf1 = jend(jc);
            const int if0 = ibeg(ic), if1 = iend(ic);
            double acc = 0.0;
            for (int jf = jf0; jf < jf1; ++jf) {
                for (int if_ = if0; if_ < if1; ++if_) {
                    const detail::ProlongStencil st = detail::eval_prolong_stencil(
                        jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                    double w_hit = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                    }
                    if (w_hit != 0.0) acc += w_hit * y_f(jf, if_);
                }
            }
            y_c(jc, ic) = acc;
        });
}

void DualResEnVarOp::prolongate_fields(const DualResFieldSet& x_c, DualResFieldSet& x_f,
                       double scale, bool accumulate) const {
    const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
    const bool uc = use_coast_, ut = use_terrain_;
    const double idh2 = inv_dh2_;
    auto lmf = land_mask_f_; auto lmc = land_mask_c_;
    auto htf = h_topo_f_;    auto htc = h_topo_c_;
    auto xc3 = x_c.f3d;      auto xf3 = x_f.f3d;
    auto xcp = x_c.psfc;     auto xfp = x_f.psfc;

    Kokkos::parallel_for(
        "dualres.prolong_fields_3d",
        detail::make_dualres_policy_3d(nz, nyf, nxf),
        KOKKOS_LAMBDA(int k, int jf, int if_) {
            const detail::ProlongStencil st = detail::eval_prolong_stencil(
                jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
            double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0;
            for (int c = 0; c < 4; ++c) {
                const double w = st.w[c];
                const int cj = st.jc[c], ci = st.ic[c];
                v0 += w * xc3(0, k, cj, ci);
                v1 += w * xc3(1, k, cj, ci);
                v2 += w * xc3(2, k, cj, ci);
                v3 += w * xc3(3, k, cj, ci);
            }
            if (accumulate) {
                xf3(0, k, jf, if_) += scale * v0;
                xf3(1, k, jf, if_) += scale * v1;
                xf3(2, k, jf, if_) += scale * v2;
                xf3(3, k, jf, if_) += scale * v3;
            } else {
                xf3(0, k, jf, if_) = scale * v0;
                xf3(1, k, jf, if_) = scale * v1;
                xf3(2, k, jf, if_) = scale * v2;
                xf3(3, k, jf, if_) = scale * v3;
            }
        });

    Kokkos::parallel_for(
        "dualres.prolong_fields_psfc",
        detail::make_dualres_policy_2d(nyf, nxf),
        KOKKOS_LAMBDA(int jf, int if_) {
            const detail::ProlongStencil st = detail::eval_prolong_stencil(
                jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
            double vp = 0.0;
            for (int c = 0; c < 4; ++c) vp += st.w[c] * xcp(st.jc[c], st.ic[c]);
            if (accumulate) xfp(jf, if_) += scale * vp;
            else            xfp(jf, if_)  = scale * vp;
        });
}

void DualResEnVarOp::restrict_adj_fields(const DualResFieldSet& y_f, DualResFieldSet& y_c) const {
    const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
    const bool uc = use_coast_, ut = use_terrain_;
    const double idh2 = inv_dh2_;
    auto lmf = land_mask_f_; auto lmc = land_mask_c_;
    auto htf = h_topo_f_;    auto htc = h_topo_c_;
    auto jbeg = fine_j_beg_; auto jend = fine_j_end_;
    auto ibeg = fine_i_beg_; auto iend = fine_i_end_;
    auto yf3 = y_f.f3d;      auto yc3 = y_c.f3d;
    auto yfp = y_f.psfc;     auto ycp = y_c.psfc;

    Kokkos::parallel_for(
        "dualres.restrict_fields_3d",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int jc, int ic) {
            const int jf0 = jbeg(jc), jf1 = jend(jc);
            const int if0 = ibeg(ic), if1 = iend(ic);
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            for (int jf = jf0; jf < jf1; ++jf) {
                for (int if_ = if0; if_ < if1; ++if_) {
                    const detail::ProlongStencil st = detail::eval_prolong_stencil(
                        jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                    double w_hit = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                    }
                    if (w_hit != 0.0) {
                        a0 += w_hit * yf3(0, k, jf, if_);
                        a1 += w_hit * yf3(1, k, jf, if_);
                        a2 += w_hit * yf3(2, k, jf, if_);
                        a3 += w_hit * yf3(3, k, jf, if_);
                    }
                }
            }
            yc3(0, k, jc, ic) = a0;
            yc3(1, k, jc, ic) = a1;
            yc3(2, k, jc, ic) = a2;
            yc3(3, k, jc, ic) = a3;
        });

    Kokkos::parallel_for(
        "dualres.restrict_fields_psfc",
        detail::make_dualres_policy_2d(nyc, nxc),
        KOKKOS_LAMBDA(int jc, int ic) {
            const int jf0 = jbeg(jc), jf1 = jend(jc);
            const int if0 = ibeg(ic), if1 = iend(ic);
            double ap = 0.0;
            for (int jf = jf0; jf < jf1; ++jf) {
                for (int if_ = if0; if_ < if1; ++if_) {
                    const detail::ProlongStencil st = detail::eval_prolong_stencil(
                        jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                    double w_hit = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                    }
                    if (w_hit != 0.0) ap += w_hit * yfp(jf, if_);
                }
            }
            ycp(jc, ic) = ap;
        });
}

void DualResEnVarOp::apply_L_half_2d_slice0_inplace(const View3D<double>& a) const {
    const int nyc = ny_c_, nxc = nx_c_;
    if (nxc > 1 && beta_x_ > 0.0) {
        auto cx = cx_; auto cpx = cp_x_; auto idx = id_x_;
        auto nx2d = norm_x_;
        for (int p = 0; p < n_passes_; ++p) {
            Kokkos::parallel_for(
                "dualres.smooth_x_2d_k0",
                Kokkos::RangePolicy<ExecSpace>(0, nyc),
                KOKKOS_LAMBDA(int j) {
                    a(0, j, 0) *= idx(j, 0);
                    for (int i = 1; i < nxc; ++i) {
                        a(0, j, i) = (a(0, j, i) + cx(j, i - 1) * a(0, j, i - 1)) * idx(j, i);
                    }
                    for (int i = nxc - 2; i >= 0; --i) {
                        a(0, j, i) -= cpx(j, i) * a(0, j, i + 1);
                    }
                });
        }
        Kokkos::parallel_for(
            "dualres.scale_x_2d_k0",
            detail::make_dualres_policy_2d(nyc, nxc),
            KOKKOS_LAMBDA(int j, int i) { a(0, j, i) *= nx2d(j, i); });
    }
    if (nyc > 1 && beta_y_ > 0.0) {
        auto cy = cy_; auto cpy = cp_y_; auto idy = id_y_;
        auto ny2d = norm_y_;
        for (int p = 0; p < n_passes_; ++p) {
            Kokkos::parallel_for(
                "dualres.smooth_y_2d_k0",
                Kokkos::RangePolicy<ExecSpace>(0, nxc),
                KOKKOS_LAMBDA(int i) {
                    a(0, 0, i) *= idy(0, i);
                    for (int j = 1; j < nyc; ++j) {
                        a(0, j, i) = (a(0, j, i) + cy(j - 1, i) * a(0, j - 1, i)) * idy(j, i);
                    }
                    for (int j = nyc - 2; j >= 0; --j) {
                        a(0, j, i) -= cpy(j, i) * a(0, j + 1, i);
                    }
                });
        }
        Kokkos::parallel_for(
            "dualres.scale_y_2d_k0",
            detail::make_dualres_policy_2d(nyc, nxc),
            KOKKOS_LAMBDA(int j, int i) { a(0, j, i) *= ny2d(j, i); });
    }
}

void DualResEnVarOp::apply_U_e_dual(const DualResEnsCtrl& v_ens, DualResFieldSet& dx_f,
                    double scale, bool accumulate) const {
    if (!accumulate) dx_f.zero();
    if (!initialized_ || n_ens_ < 2) return;

    for (int m = 0; m < n_ens_; ++m) {
        auto vm = Kokkos::subview(v_ens.v, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        Kokkos::deep_copy(alpha_1m_, vm);
        apply_L_half_1m_inplace(alpha_1m_);
        prolong_accumulate_member_(m, alpha_1m_, dx_f, scale);
    }
}

void DualResEnVarOp::apply_U_e_dual_adj(const DualResFieldSet& g_f, DualResEnsCtrl& v_ens_out) const {
    v_ens_out.zero();
    if (!initialized_ || n_ens_ < 2) return;

    for (int m = 0; m < n_ens_; ++m) {
        restrict_contract_member_(m, g_f, alpha_1m_);
        apply_L_half_adj_1m_inplace(alpha_1m_);
        auto vm = Kokkos::subview(v_ens_out.v, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        Kokkos::deep_copy(vm, alpha_1m_);
    }
}

void DualResEnVarOp::apply_B_ens_dual(const DualResFieldSet& g_f, DualResFieldSet& dx_f,
                      double scale, bool accumulate,
                      double* v_norm2_out) const {
    if (!accumulate) dx_f.zero();
    if (v_norm2_out != nullptr) *v_norm2_out = 0.0;
    if (!initialized_ || n_ens_ < 2) return;

    const int bm_target = std::min(n_ens_, 8);
    ensure_batch_scratch_(bm_target);

    const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
    const bool uc = use_coast_, ut = use_terrain_;
    const double idh2 = inv_dh2_;
    auto lmf  = land_mask_f_; auto lmc  = land_mask_c_;
    auto htf  = h_topo_f_;    auto htc  = h_topo_c_;
    auto jbeg = fine_j_beg_;  auto jend = fine_j_end_;
    auto ibeg = fine_i_beg_;  auto iend = fine_i_end_;
    auto gf3  = g_f.f3d;      auto gfp  = g_f.psfc;
    auto gc3  = work_gc3_;    auto gcp  = work_gcp_;
    auto dxc3 = work_dxc3_;   auto dxcp = work_dxcp_;

    // 1. Hoisted P^T(g_f) -> (gc3, gcp) ONCE
    Kokkos::parallel_for(
        "dualres.restrict_hoisted_3d",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int jc, int ic) {
            const int jf0 = jbeg(jc), jf1 = jend(jc);
            const int if0 = ibeg(ic), if1 = iend(ic);
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, ap = 0.0;
            for (int jf = jf0; jf < jf1; ++jf) {
                for (int if_ = if0; if_ < if1; ++if_) {
                    const detail::ProlongStencil st = detail::eval_prolong_stencil(
                        jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                    double w_hit = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                    }
                    if (w_hit != 0.0) {
                        a0 += w_hit * gf3(0, k, jf, if_);
                        a1 += w_hit * gf3(1, k, jf, if_);
                        a2 += w_hit * gf3(2, k, jf, if_);
                        a3 += w_hit * gf3(3, k, jf, if_);
                        if (k == 0) ap += w_hit * gfp(jf, if_);
                    }
                }
            }
            gc3(0, k, jc, ic) = a0;
            gc3(1, k, jc, ic) = a1;
            gc3(2, k, jc, ic) = a2;
            gc3(3, k, jc, ic) = a3;
            if (k == 0) gcp(jc, ic) = ap;
        });

    // 2. Batched coarse-grid contraction -> L_c^{1/2 T} -> L_c^{1/2} -> coarse accumulation
    const double total_v_norm2 = apply_coarse_B_batched_(gc3, gcp, dxc3, dxcp, v_norm2_out != nullptr);
    if (v_norm2_out != nullptr) *v_norm2_out = total_v_norm2;

    // 3. Hoisted P(dxc3, dxcp) -> dx_f ONCE
    auto xf3 = dx_f.f3d;
    auto xfp = dx_f.psfc;
    Kokkos::parallel_for(
        "dualres.prolong_hoisted_3d",
        detail::make_dualres_policy_3d(nz, nyf, nxf),
        KOKKOS_LAMBDA(int k, int jf, int if_) {
            const detail::ProlongStencil st = detail::eval_prolong_stencil(
                jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, sp = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int cj = st.jc[c], ci = st.ic[c];
                const double w = st.w[c];
                s0 += w * dxc3(0, k, cj, ci);
                s1 += w * dxc3(1, k, cj, ci);
                s2 += w * dxc3(2, k, cj, ci);
                s3 += w * dxc3(3, k, cj, ci);
                if (k == 0) sp += w * dxcp(cj, ci);
            }
            if (accumulate) {
                xf3(0, k, jf, if_) += scale * s0;
                xf3(1, k, jf, if_) += scale * s1;
                xf3(2, k, jf, if_) += scale * s2;
                xf3(3, k, jf, if_) += scale * s3;
                if (k == 0) xfp(jf, if_) += scale * sp;
            } else {
                xf3(0, k, jf, if_) = scale * s0;
                xf3(1, k, jf, if_) = scale * s1;
                xf3(2, k, jf, if_) = scale * s2;
                xf3(3, k, jf, if_) = scale * s3;
                if (k == 0) xfp(jf, if_) = scale * sp;
            }
        });
}

void DualResEnVarOp::apply_B_ens_dual_packed5(const View4D<double>& g_f5,
                              const View4D<double>& dx_f5,
                              double scale,
                              bool accumulate,
                              double* v_norm2_out) const {
    if (v_norm2_out != nullptr) *v_norm2_out = 0.0;
    if (!initialized_ || n_ens_ < 2) {
        if (!accumulate) Kokkos::deep_copy(dx_f5, 0.0);
        return;
    }

    const int bm_target = std::min(n_ens_, 8);
    ensure_batch_scratch_(bm_target);

    const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
    const bool uc = use_coast_, ut = use_terrain_;
    const double idh2 = inv_dh2_;
    auto lmf  = land_mask_f_; auto lmc  = land_mask_c_;
    auto htf  = h_topo_f_;    auto htc  = h_topo_c_;
    auto jbeg = fine_j_beg_;  auto jend = fine_j_end_;
    auto ibeg = fine_i_beg_;  auto iend = fine_i_end_;
    auto gc3  = work_gc3_;    auto gcp  = work_gcp_;
    auto dxc3 = work_dxc3_;   auto dxcp = work_dxcp_;

    // 1. Hoisted P^T(g_f5) -> (gc3, gcp) ONCE (eliminates M-1 redundant fine-grid reads)
    Kokkos::parallel_for(
        "dualres.restrict_hoisted_p5",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int jc, int ic) {
            const int jf0 = jbeg(jc), jf1 = jend(jc);
            const int if0 = ibeg(ic), if1 = iend(ic);
            double g1 = 0.0, g2 = 0.0, g3 = 0.0, g4 = 0.0, gp = 0.0;
            for (int jf = jf0; jf < jf1; ++jf) {
                for (int if_ = if0; if_ < if1; ++if_) {
                    const detail::ProlongStencil st = detail::eval_prolong_stencil(
                        jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                    double w_hit = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                    }
                    if (w_hit != 0.0) {
                        g1 += w_hit * g_f5(1, k, jf, if_);
                        g2 += w_hit * g_f5(2, k, jf, if_);
                        g3 += w_hit * g_f5(3, k, jf, if_);
                        g4 += w_hit * g_f5(4, k, jf, if_);
                        if (k == 0) gp += w_hit * g_f5(0, 0, jf, if_);
                    }
                }
            }
            gc3(0, k, jc, ic) = g1;
            gc3(1, k, jc, ic) = g2;
            gc3(2, k, jc, ic) = g3;
            gc3(3, k, jc, ic) = g4;
            if (k == 0) gcp(jc, ic) = gp;
        });

    // 2. Batched coarse-grid contraction -> L_c^{1/2 T} -> L_c^{1/2} -> coarse accumulation
    const double total_v_norm2 = apply_coarse_B_batched_(gc3, gcp, dxc3, dxcp, v_norm2_out != nullptr);
    if (v_norm2_out != nullptr) *v_norm2_out = total_v_norm2;

    // 3. Hoisted P(dxc3, dxcp) -> dx_f5 ONCE (eliminates M-1 fine-grid read-modify-writes)
    Kokkos::parallel_for(
        "dualres.prolong_hoisted_p5",
        detail::make_dualres_policy_3d(nz, nyf, nxf),
        KOKKOS_LAMBDA(int k, int jf, int if_) {
            const detail::ProlongStencil st = detail::eval_prolong_stencil(
                jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
            double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, sp = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int cj = st.jc[c], ci = st.ic[c];
                const double w = st.w[c];
                s1 += w * dxc3(0, k, cj, ci);
                s2 += w * dxc3(1, k, cj, ci);
                s3 += w * dxc3(2, k, cj, ci);
                s4 += w * dxc3(3, k, cj, ci);
                if (k == 0) sp += w * dxcp(cj, ci);
            }
            if (accumulate) {
                dx_f5(1, k, jf, if_) += scale * s1;
                dx_f5(2, k, jf, if_) += scale * s2;
                dx_f5(3, k, jf, if_) += scale * s3;
                dx_f5(4, k, jf, if_) += scale * s4;
                if (k == 0) dx_f5(0, 0, jf, if_) += scale * sp;
            } else {
                dx_f5(0, k, jf, if_) = (k == 0) ? (scale * sp) : 0.0;
                dx_f5(1, k, jf, if_) = scale * s1;
                dx_f5(2, k, jf, if_) = scale * s2;
                dx_f5(3, k, jf, if_) = scale * s3;
                dx_f5(4, k, jf, if_) = scale * s4;
            }
        });
}

void DualResEnVarOp::stream_ingest_member_gpu_(const Grid& grid,
                               const ReferenceState& ref,
                               int m,
                               bool convert_T_to_theta,
                               bool convert_ps_to_pi,
                               bool do_rot_lcc,
                               const View4D<float>& d_slab3,
                               const View2D<float>& d_slabp,
                               const View4D<double>& d_ref3,
                               const View2D<double>& d_refp,
                               const View4D<double>& d_sum3,
                               const View2D<double>& d_sump,
                               const View4D<StorageReal>& xp3_dst,
                               const View3D<StorageReal>& xpp_dst) const {
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
    const int ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int b = m * kNumVars3D;
    const double p0_d  = double(phys::p0);
    const double rd_cp = double(phys::Rd) / double(phys::cp);
    const auto proj = grid.proj;
    auto pib   = ref.pi_bar;
    auto lon_v = grid.lon;

    Kokkos::parallel_for(
        "dualres.stream_ingest_3d",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int jc, int ic) {
            const int gj = ng + Kokkos::min(ny - 1, (jc * ny) / nyc);
            const int gi = ng + Kokkos::min(nx - 1, (ic * nx) / nxc);
            double t_val = static_cast<double>(d_slab3(kVarT, k, jc, ic));
            if (convert_T_to_theta) {
                const double pi_k = Kokkos::max(0.05, static_cast<double>(pib(k, gj, gi)));
                t_val /= pi_k;
            }
            const double q_val = static_cast<double>(d_slab3(kVarQv, k, jc, ic));
            double u_val = static_cast<double>(d_slab3(kVarU, k, jc, ic));
            double v_val = static_cast<double>(d_slab3(kVarV, k, jc, ic));
            if (do_rot_lcc) {
                Real ug = Real(0.0), vg = Real(0.0);
                proj.earth_to_grid_wind(static_cast<Real>(u_val), static_cast<Real>(v_val),
                                        static_cast<double>(lon_v(gj, gi)), ug, vg);
                u_val = static_cast<double>(ug);
                v_val = static_cast<double>(vg);
            }
            if (m == 0) {
                d_ref3(0, k, jc, ic) = t_val;
                d_ref3(1, k, jc, ic) = q_val;
                d_ref3(2, k, jc, ic) = u_val;
                d_ref3(3, k, jc, ic) = v_val;
                xp3_dst(b + 0, k, jc, ic) = StorageReal(0.0f);
                xp3_dst(b + 1, k, jc, ic) = StorageReal(0.0f);
                xp3_dst(b + 2, k, jc, ic) = StorageReal(0.0f);
                xp3_dst(b + 3, k, jc, ic) = StorageReal(0.0f);
            } else {
                const double d0 = t_val - d_ref3(0, k, jc, ic);
                const double d1 = q_val - d_ref3(1, k, jc, ic);
                const double d2 = u_val - d_ref3(2, k, jc, ic);
                const double d3 = v_val - d_ref3(3, k, jc, ic);
                d_sum3(0, k, jc, ic) += d0;
                d_sum3(1, k, jc, ic) += d1;
                d_sum3(2, k, jc, ic) += d2;
                d_sum3(3, k, jc, ic) += d3;
                xp3_dst(b + 0, k, jc, ic) = StorageReal(static_cast<float>(d0));
                xp3_dst(b + 1, k, jc, ic) = StorageReal(static_cast<float>(d1));
                xp3_dst(b + 2, k, jc, ic) = StorageReal(static_cast<float>(d2));
                xp3_dst(b + 3, k, jc, ic) = StorageReal(static_cast<float>(d3));
            }
        });

    Kokkos::parallel_for(
        "dualres.stream_ingest_psfc",
        detail::make_dualres_policy_2d(nyc, nxc),
        KOKKOS_LAMBDA(int jc, int ic) {
            double p_val = static_cast<double>(d_slabp(jc, ic));
            if (convert_ps_to_pi) {
                p_val = Kokkos::pow(Kokkos::max(1000.0, p_val) / p0_d, rd_cp);
            }
            if (m == 0) {
                d_refp(jc, ic) = p_val;
                xpp_dst(0, jc, ic) = StorageReal(0.0f);
            } else {
                const double dp = p_val - d_refp(jc, ic);
                d_sump(jc, ic) += dp;
                xpp_dst(m, jc, ic) = StorageReal(static_cast<float>(dp));
            }
        });
}

void DualResEnVarOp::stream_finalize_center_gpu_(int ne,
                                 double inv_ne,
                                 double norm_p,
                                 const View4D<double>& d_sum3,
                                 const View2D<double>& d_sump,
                                 const View4D<StorageReal>& xp3_dst,
                                 const View3D<StorageReal>& xpp_dst) const {
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
    Kokkos::parallel_for(
        "dualres.stream_center_3d",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int jc, int ic) {
            const double mu0 = d_sum3(0, k, jc, ic) * inv_ne;
            const double mu1 = d_sum3(1, k, jc, ic) * inv_ne;
            const double mu2 = d_sum3(2, k, jc, ic) * inv_ne;
            const double mu3 = d_sum3(3, k, jc, ic) * inv_ne;
            for (int m = 0; m < ne; ++m) {
                const int b = m * 4;
                const double v0 = (static_cast<double>(static_cast<float>(xp3_dst(b + 0, k, jc, ic))) - mu0) * norm_p;
                const double v1 = (static_cast<double>(static_cast<float>(xp3_dst(b + 1, k, jc, ic))) - mu1) * norm_p;
                const double v2 = (static_cast<double>(static_cast<float>(xp3_dst(b + 2, k, jc, ic))) - mu2) * norm_p;
                const double v3 = (static_cast<double>(static_cast<float>(xp3_dst(b + 3, k, jc, ic))) - mu3) * norm_p;
                xp3_dst(b + 0, k, jc, ic) = StorageReal(static_cast<float>(v0));
                xp3_dst(b + 1, k, jc, ic) = StorageReal(static_cast<float>(v1));
                xp3_dst(b + 2, k, jc, ic) = StorageReal(static_cast<float>(v2));
                xp3_dst(b + 3, k, jc, ic) = StorageReal(static_cast<float>(v3));
            }
        });

    Kokkos::parallel_for(
        "dualres.stream_center_psfc",
        detail::make_dualres_policy_2d(nyc, nxc),
        KOKKOS_LAMBDA(int jc, int ic) {
            const double mup = d_sump(jc, ic) * inv_ne;
            for (int m = 0; m < ne; ++m) {
                const double vp = (static_cast<double>(static_cast<float>(xpp_dst(m, jc, ic))) - mup) * norm_p;
                xpp_dst(m, jc, ic) = StorageReal(static_cast<float>(vp));
            }
        });
}

void DualResEnVarOp::resolve_endpoint_views_(bool end_slot,
                             View4D<StorageReal>& xp3_a,
                             View4D<StorageReal>& xp3_b,
                             View3D<StorageReal>& xpp_a,
                             View3D<StorageReal>& xpp_b,
                             double& wa,
                             double& wb,
                             double& psc) const {
    if (xp_3d_seq_.size() >= 2 && has_4d_window_) {
        const int i0 = end_slot ? t1_idx0_ : t0_idx0_;
        const int i1 = end_slot ? t1_idx1_ : t0_idx1_;
        xp3_a = xp_3d_seq_[static_cast<size_t>(i0)];
        xp3_b = xp_3d_seq_[static_cast<size_t>(i1)];
        xpp_a = xp_psfc_seq_[static_cast<size_t>(i0)];
        xpp_b = xp_psfc_seq_[static_cast<size_t>(i1)];
        wa    = end_slot ? t1_w0_ : t0_w0_;
        wb    = end_slot ? t1_w1_ : t0_w1_;
        psc   = pert_scale_;
    } else if (!end_slot && xp_3d_t0_snap_.size() > 0 && n_ens_t0_snap_ == n_ens_) {
        xp3_a = xp_3d_t0_snap_;
        xp3_b = xp_3d_t0_snap_;
        xpp_a = xp_psfc_t0_snap_;
        xpp_b = xp_psfc_t0_snap_;
        wa    = 1.0;
        wb    = 0.0;
        psc   = pert_scale_t0_snap_;
    } else {
        xp3_a = xp_3d_;
        xp3_b = xp_3d_;
        xpp_a = xp_psfc_;
        xpp_b = xp_psfc_;
        wa    = 1.0;
        wb    = 0.0;
        psc   = pert_scale_;
    }
}

void DualResEnVarOp::coarsen_2d_avg_(const View2D<Real>& fine_v, View2D<Real>& coarse_v,
                     bool threshold_mask) const {
    const int nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
    Kokkos::parallel_for(
        "dualres.coarsen_2d",
        detail::make_dualres_policy_2d(nyc, nxc),
        KOKKOS_LAMBDA(int jc, int ic) {
            const int jf0 = (jc * nyf) / nyc;
            const int jf1 = Kokkos::max(jf0 + 1, ((jc + 1) * nyf) / nyc);
            const int if0 = (ic * nxf) / nxc;
            const int if1 = Kokkos::max(if0 + 1, ((ic + 1) * nxf) / nxc);
            double sum = 0.0;
            int cnt = 0;
            for (int jf = jf0; jf < jf1 && jf < nyf; ++jf) {
                for (int if_ = if0; if_ < if1 && if_ < nxf; ++if_) {
                    sum += static_cast<double>(fine_v(jf, if_));
                    ++cnt;
                }
            }
            const double avg = sum / static_cast<double>(Kokkos::max(1, cnt));
            coarse_v(jc, ic) = threshold_mask ? ((avg >= 0.5) ? Real(1.0) : Real(0.0))
                                              : static_cast<Real>(avg);
        });
}

void DualResEnVarOp::build_coarse_localization_(const View1D<double>& z_levels_m) {
    const double denom_p = 4.0 * static_cast<double>(n_passes_);
    const double lh = std::max(0.0, cfg_.horiz_loc_m);
    const double lz = std::max(0.0, cfg_.vert_loc_m);
    beta_x_ = (nx_c_ > 1 && lh > 0.0) ? ((lh * lh) / (denom_p * dx_c_ * dx_c_)) : 0.0;
    beta_y_ = (ny_c_ > 1 && lh > 0.0) ? ((lh * lh) / (denom_p * dy_c_ * dy_c_)) : 0.0;
    const double lz2 = (nz_ > 1 && lz > 0.0) ? ((lz * lz) / denom_p) : 0.0;

    // Restrict coast/terrain edge blocking strictly to z_agl <= 1000 m
    auto h_z = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, z_levels_);
    k_bl_max_ = -1;
    for (int k = 0; k < nz_; ++k) {
        if (h_z(k) <= 1000.0) k_bl_max_ = k;
    }

    // Unmasked 1D horizontal Thomas factors & per-node norms for aloft levels (z_agl > 1000 m)
    std::vector<double> wx_aloft_vec(static_cast<size_t>(std::max(0, nx_c_ - 1)), beta_x_);
    std::vector<double> wy_aloft_vec(static_cast<size_t>(std::max(0, ny_c_ - 1)), beta_y_);
    View1D<double> wx_aloft_tmp, wy_aloft_tmp;
    detail::precompute_thomas_1d(wx_aloft_vec, wx_aloft_tmp, cp_x_aloft_, id_x_aloft_);
    detail::precompute_thomas_1d(wy_aloft_vec, wy_aloft_tmp, cp_y_aloft_, id_y_aloft_);

    norm_x_aloft_ = View1D<double>("dualres.norm_x_aloft", std::max(1, nx_c_));
    norm_y_aloft_ = View1D<double>("dualres.norm_y_aloft", std::max(1, ny_c_));
    auto h_cpx_a = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cp_x_aloft_);
    auto h_idx_a = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, id_x_aloft_);
    auto h_cpy_a = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cp_y_aloft_);
    auto h_idy_a = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, id_y_aloft_);
    auto h_nx_a  = Kokkos::create_mirror_view(norm_x_aloft_);
    auto h_ny_a  = Kokkos::create_mirror_view(norm_y_aloft_);
    compute_1d_diag_norms_(nx_c_, wx_aloft_vec.data(), h_cpx_a.data(), h_idx_a.data(), n_passes_, h_nx_a.data());
    compute_1d_diag_norms_(ny_c_, wy_aloft_vec.data(), h_cpy_a.data(), h_idy_a.data(), n_passes_, h_ny_a.data());
    Kokkos::deep_copy(norm_x_aloft_, h_nx_a);
    Kokkos::deep_copy(norm_y_aloft_, h_ny_a);

    // Horizontal 2D symmetric edge conductances & precomputed Thomas factors (BL k <= k_bl_max_)
    cx_     = View2D<double>("dualres.cx",     ny_c_, std::max(1, nx_c_ - 1));
    cy_     = View2D<double>("dualres.cy",     std::max(1, ny_c_ - 1), nx_c_);
    cp_x_   = View2D<double>("dualres.cp_x",   ny_c_, nx_c_);
    id_x_   = View2D<double>("dualres.id_x",   ny_c_, nx_c_);
    cp_y_   = View2D<double>("dualres.cp_y",   ny_c_, nx_c_);
    id_y_   = View2D<double>("dualres.id_y",   ny_c_, nx_c_);
    norm_x_ = View2D<double>("dualres.norm_x", ny_c_, nx_c_);
    norm_y_ = View2D<double>("dualres.norm_y", ny_c_, nx_c_);

    const int nyc = ny_c_, nxc = nx_c_;
    const double bx = beta_x_, by = beta_y_, idh2 = inv_dh2_;
    const bool uc = use_coast_, ut = use_terrain_;
    auto lmc = land_mask_c_;
    auto htc = h_topo_c_;
    auto cx  = cx_;
    auto cy  = cy_;

    Kokkos::parallel_for(
        "dualres.loc_edges",
        detail::make_dualres_policy_2d(nyc, nxc),
        KOKKOS_LAMBDA(int j, int i) {
            const bool l0 = uc ? (static_cast<double>(lmc(j, i)) > 0.5) : false;
            const double h0 = ut ? static_cast<double>(htc(j, i)) : 0.0;
            if (i < nxc - 1) {
                double m = 1.0;
                if (uc && ((static_cast<double>(lmc(j, i + 1)) > 0.5) != l0)) m = 0.0;
                if (ut && m > 0.0) {
                    const double dh = static_cast<double>(htc(j, i + 1)) - h0;
                    m *= Kokkos::exp(-dh * dh * idh2);
                }
                cx(j, i) = bx * m;
            }
            if (j < nyc - 1) {
                double m = 1.0;
                if (uc && ((static_cast<double>(lmc(j + 1, i)) > 0.5) != l0)) m = 0.0;
                if (ut && m > 0.0) {
                    const double dh = static_cast<double>(htc(j + 1, i)) - h0;
                    m *= Kokkos::exp(-dh * dh * idh2);
                }
                cy(j, i) = by * m;
            }
        });

    // Precompute 2D Thomas factors along X (parallel over j) and Y (parallel over i)
    auto cpx = cp_x_; auto idx = id_x_;
    Kokkos::parallel_for("dualres.thomas_x_pre", nyc, KOKKOS_LAMBDA(int j) {
        if (nxc <= 1) {
            idx(j, 0) = 1.0;
            cpx(j, 0) = 0.0;
            return;
        }
        const double w0 = cx(j, 0);
        idx(j, 0) = 1.0 / (1.0 + w0);
        cpx(j, 0) = -w0 * idx(j, 0);
        for (int i = 1; i < nxc; ++i) {
            const double wl = cx(j, i - 1);
            const double wr = (i < nxc - 1) ? cx(j, i) : 0.0;
            idx(j, i) = 1.0 / (1.0 + wl + wr + wl * cpx(j, i - 1));
            cpx(j, i) = -wr * idx(j, i);
        }
    });

    auto cpy = cp_y_; auto idy = id_y_;
    Kokkos::parallel_for("dualres.thomas_y_pre", nxc, KOKKOS_LAMBDA(int i) {
        if (nyc <= 1) {
            idy(0, i) = 1.0;
            cpy(0, i) = 0.0;
            return;
        }
        const double w0 = cy(0, i);
        idy(0, i) = 1.0 / (1.0 + w0);
        cpy(0, i) = -w0 * idy(0, i);
        for (int j = 1; j < nyc; ++j) {
            const double wl = cy(j - 1, i);
            const double wr = (j < nyc - 1) ? cy(j, i) : 0.0;
            idy(j, i) = 1.0 / (1.0 + wl + wr + wl * cpy(j - 1, i));
            cpy(j, i) = -wr * idy(j, i);
        }
    });

    // Exact per-node 2D diagonal normalization norm_x_(j,i), norm_y_(j,i)
    auto h_cx  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cx_);
    auto h_cpx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cp_x_);
    auto h_idx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, id_x_);
    auto h_cy  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cy_);
    auto h_cpy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cp_y_);
    auto h_idy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, id_y_);
    auto h_nx  = Kokkos::create_mirror_view(norm_x_);
    auto h_ny  = Kokkos::create_mirror_view(norm_y_);

    {
        std::vector<double> w_row(static_cast<size_t>(std::max(1, nxc - 1)));
        std::vector<double> cp_row(static_cast<size_t>(std::max(1, nxc)));
        std::vector<double> id_row(static_cast<size_t>(std::max(1, nxc)));
        std::vector<double> nr_row(static_cast<size_t>(std::max(1, nxc)));
        for (int j = 0; j < nyc; ++j) {
            bool uniform = true;
            for (int i = 0; i < nxc - 1; ++i) {
                w_row[static_cast<size_t>(i)] = h_cx(j, i);
                if (std::abs(h_cx(j, i) - beta_x_) > 1.0e-12 * std::max(1.0, beta_x_)) uniform = false;
            }
            if (uniform) {
                for (int i = 0; i < nxc; ++i) h_nx(j, i) = h_nx_a(i);
            } else {
                for (int i = 0; i < nxc; ++i) {
                    cp_row[static_cast<size_t>(i)] = h_cpx(j, i);
                    id_row[static_cast<size_t>(i)] = h_idx(j, i);
                }
                compute_1d_diag_norms_(nxc, w_row.data(), cp_row.data(), id_row.data(), n_passes_, nr_row.data());
                for (int i = 0; i < nxc; ++i) h_nx(j, i) = nr_row[static_cast<size_t>(i)];
            }
        }
    }
    {
        std::vector<double> w_col(static_cast<size_t>(std::max(1, nyc - 1)));
        std::vector<double> cp_col(static_cast<size_t>(std::max(1, nyc)));
        std::vector<double> id_col(static_cast<size_t>(std::max(1, nyc)));
        std::vector<double> nr_col(static_cast<size_t>(std::max(1, nyc)));
        for (int i = 0; i < nxc; ++i) {
            bool uniform = true;
            for (int j = 0; j < nyc - 1; ++j) {
                w_col[static_cast<size_t>(j)] = h_cy(j, i);
                if (std::abs(h_cy(j, i) - beta_y_) > 1.0e-12 * std::max(1.0, beta_y_)) uniform = false;
            }
            if (uniform) {
                for (int j = 0; j < nyc; ++j) h_ny(j, i) = h_ny_a(j);
            } else {
                for (int j = 0; j < nyc; ++j) {
                    cp_col[static_cast<size_t>(j)] = h_cpy(j, i);
                    id_col[static_cast<size_t>(j)] = h_idy(j, i);
                }
                compute_1d_diag_norms_(nyc, w_col.data(), cp_col.data(), id_col.data(), n_passes_, nr_col.data());
                for (int j = 0; j < nyc; ++j) h_ny(j, i) = nr_col[static_cast<size_t>(j)];
            }
        }
    }
    Kokkos::deep_copy(norm_x_, h_nx);
    Kokkos::deep_copy(norm_y_, h_ny);

    // Vertical 1D symmetric Thomas factors & exact per-level 1/sqrt(diag(L_z)_k)
    std::vector<double> wz_vec(static_cast<size_t>(std::max(0, nz_ - 1)), 0.0);
    if (nz_ > 1 && lz2 > 0.0) {
        auto h_z_in = (z_levels_m.extent_int(0) >= nz_)
            ? Kokkos::create_mirror_view_and_copy(HostMemSpace{}, z_levels_m)
            : h_z;
        for (int k = 0; k < nz_ - 1; ++k) {
            const double dz_k = std::max(10.0, std::abs(h_z_in(k + 1) - h_z_in(k)));
            wz_vec[static_cast<size_t>(k)] = lz2 / (dz_k * dz_k);
        }
    }
    detail::precompute_thomas_1d(wz_vec, wz_, cp_z_, id_z_);

    norm_z_ = View1D<double>("dualres.norm_z", std::max(1, nz_));
    auto h_cpz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cp_z_);
    auto h_idz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, id_z_);
    auto h_nz  = Kokkos::create_mirror_view(norm_z_);
    compute_1d_diag_norms_(nz_, wz_vec.data(), h_cpz.data(), h_idz.data(), n_passes_, h_nz.data());
    Kokkos::deep_copy(norm_z_, h_nz);

    // Representative interior normalization scalar for diagnostics/accessors
    const double gx = (nx_c_ > 0) ? h_nx_a(nx_c_ / 2) : 1.0;
    const double gy = (ny_c_ > 0) ? h_ny_a(ny_c_ / 2) : 1.0;
    const double gz = (nz_ > 0)   ? h_nz(nz_ / 2)     : 1.0;
    scale_loc_ = gx * gy * gz;
}

void DualResEnVarOp::scale_1m_x_inplace_(const View3D<double>& a) const {
    if (nx_c_ <= 1 || beta_x_ <= 0.0) return;
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_, kbl = k_bl_max_;
    auto nx2d = norm_x_;
    auto nxa  = norm_x_aloft_;
    Kokkos::parallel_for(
        "dualres.scale_x_1m",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int j, int i) {
            a(k, j, i) *= (k <= kbl) ? nx2d(j, i) : nxa(i);
        });
}

void DualResEnVarOp::scale_1m_y_inplace_(const View3D<double>& a) const {
    if (ny_c_ <= 1 || beta_y_ <= 0.0) return;
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_, kbl = k_bl_max_;
    auto ny2d = norm_y_;
    auto nya  = norm_y_aloft_;
    Kokkos::parallel_for(
        "dualres.scale_y_1m",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int j, int i) {
            a(k, j, i) *= (k <= kbl) ? ny2d(j, i) : nya(j);
        });
}

void DualResEnVarOp::scale_1m_z_inplace_(const View3D<double>& a) const {
    if (nz_ <= 1 || cfg_.vert_loc_m <= 0.0) return;
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
    auto nzv = norm_z_;
    Kokkos::parallel_for(
        "dualres.scale_z_1m",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int j, int i) {
            a(k, j, i) *= nzv(k);
        });
}

void DualResEnVarOp::smooth_1m_x_inplace_(const View3D<double>& a) const {
    if (nx_c_ <= 1 || beta_x_ <= 0.0) return;
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_, kbl = k_bl_max_;
    const double bx = beta_x_;
    auto cx = cx_; auto cpx = cp_x_; auto idx = id_x_;
    auto cpxa = cp_x_aloft_; auto idxa = id_x_aloft_;
    for (int p = 0; p < n_passes_; ++p) {
        Kokkos::parallel_for(
            "dualres.smooth_x_1m",
            detail::make_dualres_policy_2d(nz, nyc),
            KOKKOS_LAMBDA(int k, int j) {
                if (k <= kbl) {
                    a(k, j, 0) *= idx(j, 0);
                    for (int i = 1; i < nxc; ++i) {
                        a(k, j, i) = (a(k, j, i) + cx(j, i - 1) * a(k, j, i - 1)) * idx(j, i);
                    }
                    for (int i = nxc - 2; i >= 0; --i) {
                        a(k, j, i) -= cpx(j, i) * a(k, j, i + 1);
                    }
                } else {
                    a(k, j, 0) *= idxa(0);
                    for (int i = 1; i < nxc; ++i) {
                        a(k, j, i) = (a(k, j, i) + bx * a(k, j, i - 1)) * idxa(i);
                    }
                    for (int i = nxc - 2; i >= 0; --i) {
                        a(k, j, i) -= cpxa(i) * a(k, j, i + 1);
                    }
                }
            });
    }
}

void DualResEnVarOp::smooth_1m_y_inplace_(const View3D<double>& a) const {
    if (ny_c_ <= 1 || beta_y_ <= 0.0) return;
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_, kbl = k_bl_max_;
    const double by = beta_y_;
    auto cy = cy_; auto cpy = cp_y_; auto idy = id_y_;
    auto cpya = cp_y_aloft_; auto idya = id_y_aloft_;
    for (int p = 0; p < n_passes_; ++p) {
        Kokkos::parallel_for(
            "dualres.smooth_y_1m",
            detail::make_dualres_policy_2d(nz, nxc),
            KOKKOS_LAMBDA(int k, int i) {
                if (k <= kbl) {
                    a(k, 0, i) *= idy(0, i);
                    for (int j = 1; j < nyc; ++j) {
                        a(k, j, i) = (a(k, j, i) + cy(j - 1, i) * a(k, j - 1, i)) * idy(j, i);
                    }
                    for (int j = nyc - 2; j >= 0; --j) {
                        a(k, j, i) -= cpy(j, i) * a(k, j + 1, i);
                    }
                } else {
                    a(k, 0, i) *= idya(0);
                    for (int j = 1; j < nyc; ++j) {
                        a(k, j, i) = (a(k, j, i) + by * a(k, j - 1, i)) * idya(j);
                    }
                    for (int j = nyc - 2; j >= 0; --j) {
                        a(k, j, i) -= cpya(j) * a(k, j + 1, i);
                    }
                }
            });
    }
}

void DualResEnVarOp::smooth_1m_z_inplace_(const View3D<double>& a) const {
    if (nz_ <= 1 || cfg_.vert_loc_m <= 0.0) return;
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
    auto wz = wz_; auto cpz = cp_z_; auto idz = id_z_;
    for (int p = 0; p < n_passes_; ++p) {
        Kokkos::parallel_for(
            "dualres.smooth_z_1m",
            detail::make_dualres_policy_2d(nyc, nxc),
            KOKKOS_LAMBDA(int j, int i) {
                a(0, j, i) *= idz(0);
                for (int k = 1; k < nz; ++k) {
                    a(k, j, i) = (a(k, j, i) + wz(k - 1) * a(k - 1, j, i)) * idz(k);
                }
                for (int k = nz - 2; k >= 0; --k) {
                    a(k, j, i) -= cpz(k) * a(k + 1, j, i);
                }
            });
    }
}

void DualResEnVarOp::restrict_contract_member_(int m, const DualResFieldSet& g_f,
                               const View3D<double>& alpha_out) const {
    const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
    const int b  = m * kNumVars3D;
    const bool uc = use_coast_, ut = use_terrain_;
    const double idh2 = inv_dh2_;
    const double psc  = pert_scale_;
    auto lmf  = land_mask_f_; auto lmc  = land_mask_c_;
    auto htf  = h_topo_f_;    auto htc  = h_topo_c_;
    auto jbeg = fine_j_beg_;  auto jend = fine_j_end_;
    auto ibeg = fine_i_beg_;  auto iend = fine_i_end_;
    auto gf3  = g_f.f3d;      auto gfp  = g_f.psfc;
    auto xp3  = xp_3d_;       auto xpp  = xp_psfc_;

    Kokkos::parallel_for(
        "dualres.restrict_contract_1m",
        detail::make_dualres_policy_3d(nz, nyc, nxc),
        KOKKOS_LAMBDA(int k, int jc, int ic) {
            const int jf0 = jbeg(jc), jf1 = jend(jc);
            const int if0 = ibeg(ic), if1 = iend(ic);
            double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0, gp = 0.0;
            for (int jf = jf0; jf < jf1; ++jf) {
                for (int if_ = if0; if_ < if1; ++if_) {
                    const detail::ProlongStencil st = detail::eval_prolong_stencil(
                        jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
                    double w_hit = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        if (st.jc[c] == jc && st.ic[c] == ic) w_hit += st.w[c];
                    }
                    if (w_hit != 0.0) {
                        g0 += w_hit * gf3(0, k, jf, if_);
                        g1 += w_hit * gf3(1, k, jf, if_);
                        g2 += w_hit * gf3(2, k, jf, if_);
                        g3 += w_hit * gf3(3, k, jf, if_);
                        if (k == 0) gp += w_hit * gfp(jf, if_);
                    }
                }
            }
            double val = static_cast<double>(static_cast<float>(xp3(b + 0, k, jc, ic))) * g0 +
                         static_cast<double>(static_cast<float>(xp3(b + 1, k, jc, ic))) * g1 +
                         static_cast<double>(static_cast<float>(xp3(b + 2, k, jc, ic))) * g2 +
                         static_cast<double>(static_cast<float>(xp3(b + 3, k, jc, ic))) * g3;
            if (k == 0) {
                val += static_cast<double>(static_cast<float>(xpp(m, jc, ic))) * gp;
            }
            alpha_out(k, jc, ic) = psc * val;
        });
}

void DualResEnVarOp::prolong_accumulate_member_(int m, const View3D<double>& alpha_in,
                                DualResFieldSet& dx_f, double scale) const {
    const int nz = nz_, nyf = ny_f_, nxf = nx_f_, nyc = ny_c_, nxc = nx_c_;
    const int b  = m * kNumVars3D;
    const bool uc = use_coast_, ut = use_terrain_;
    const double idh2 = inv_dh2_;
    const double eff_scale = scale * pert_scale_;
    auto lmf = land_mask_f_; auto lmc = land_mask_c_;
    auto htf = h_topo_f_;    auto htc = h_topo_c_;
    auto xf3 = dx_f.f3d;     auto xfp = dx_f.psfc;
    auto xp3 = xp_3d_;       auto xpp = xp_psfc_;

    Kokkos::parallel_for(
        "dualres.prolong_acc_3d_1m",
        detail::make_dualres_policy_3d(nz, nyf, nxf),
        KOKKOS_LAMBDA(int k, int jf, int if_) {
            const detail::ProlongStencil st = detail::eval_prolong_stencil(
                jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int cj = st.jc[c], ci = st.ic[c];
                const double wa = st.w[c] * alpha_in(k, cj, ci);
                s0 += wa * static_cast<double>(static_cast<float>(xp3(b + 0, k, cj, ci)));
                s1 += wa * static_cast<double>(static_cast<float>(xp3(b + 1, k, cj, ci)));
                s2 += wa * static_cast<double>(static_cast<float>(xp3(b + 2, k, cj, ci)));
                s3 += wa * static_cast<double>(static_cast<float>(xp3(b + 3, k, cj, ci)));
            }
            xf3(0, k, jf, if_) += eff_scale * s0;
            xf3(1, k, jf, if_) += eff_scale * s1;
            xf3(2, k, jf, if_) += eff_scale * s2;
            xf3(3, k, jf, if_) += eff_scale * s3;
        });

    Kokkos::parallel_for(
        "dualres.prolong_acc_psfc_1m",
        detail::make_dualres_policy_2d(nyf, nxf),
        KOKKOS_LAMBDA(int jf, int if_) {
            const detail::ProlongStencil st = detail::eval_prolong_stencil(
                jf, if_, nyf, nxf, nyc, nxc, uc, ut, idh2, lmf, lmc, htf, htc);
            double sp = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int cj = st.jc[c], ci = st.ic[c];
                sp += st.w[c] * alpha_in(0, cj, ci) *
                      static_cast<double>(static_cast<float>(xpp(m, cj, ci)));
            }
            xfp(jf, if_) += eff_scale * sp;
        });
}

void DualResEnVarOp::ensure_batch_scratch_(int bm_target) const {
    const int bm = std::max(1, bm_target);
    if (work_gc3_.extent_int(1) != nz_ || work_gc3_.extent_int(2) != ny_c_ || work_gc3_.extent_int(3) != nx_c_) {
        work_gc3_  = View4D<double>("dualres.work_gc3",  kNumVars3D, nz_, ny_c_, nx_c_);
        work_gcp_  = View2D<double>("dualres.work_gcp",  ny_c_, nx_c_);
        work_dxc3_ = View4D<double>("dualres.work_dxc3", kNumVars3D, nz_, ny_c_, nx_c_);
        work_dxcp_ = View2D<double>("dualres.work_dxcp", ny_c_, nx_c_);
    }
    if (alpha_bat_.extent_int(0) != nz_ || alpha_bat_.extent_int(1) != ny_c_ ||
        alpha_bat_.extent_int(2) != nx_c_ || alpha_bat_.extent_int(3) != bm) {
        alpha_bat_ = View4D<double>("dualres.alpha_bat", nz_, ny_c_, nx_c_, bm);
        batch_m_   = bm;
    }
}

void DualResEnVarOp::smooth_scale_batch_x_(const View4D<double>& a, int b_cnt, bool adj) const {
    if (nx_c_ <= 1 || beta_x_ <= 0.0) return;
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_, kbl = k_bl_max_, np = n_passes_;
    const double bx = beta_x_;
    auto cx = cx_; auto cpx = cp_x_; auto idx = id_x_;
    auto cpxa = cp_x_aloft_; auto idxa = id_x_aloft_;
    auto nx2d = norm_x_; auto nxa = norm_x_aloft_;
    const int64_t n_lines = static_cast<int64_t>(nz) * nyc * b_cnt;
    Kokkos::parallel_for(
        "dualres.sm_sc_x_bat",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_lines),
        KOKKOS_LAMBDA(int64_t tid) {
            const int mb  = static_cast<int>(tid % b_cnt);
            const int64_t rem = tid / b_cnt;
            const int j   = static_cast<int>(rem % nyc);
            const int k   = static_cast<int>(rem / nyc);
            const bool in_bl = (k <= kbl);
            if (adj) {
                if (in_bl) {
                    for (int i = 0; i < nxc; ++i) a(k, j, i, mb) *= nx2d(j, i);
                } else {
                    for (int i = 0; i < nxc; ++i) a(k, j, i, mb) *= nxa(i);
                }
            }
            for (int p = 0; p < np; ++p) {
                if (in_bl) {
                    a(k, j, 0, mb) *= idx(j, 0);
                    for (int i = 1; i < nxc; ++i) {
                        a(k, j, i, mb) = (a(k, j, i, mb) + cx(j, i - 1) * a(k, j, i - 1, mb)) * idx(j, i);
                    }
                    for (int i = nxc - 2; i >= 0; --i) {
                        a(k, j, i, mb) -= cpx(j, i) * a(k, j, i + 1, mb);
                    }
                } else {
                    a(k, j, 0, mb) *= idxa(0);
                    for (int i = 1; i < nxc; ++i) {
                        a(k, j, i, mb) = (a(k, j, i, mb) + bx * a(k, j, i - 1, mb)) * idxa(i);
                    }
                    for (int i = nxc - 2; i >= 0; --i) {
                        a(k, j, i, mb) -= cpxa(i) * a(k, j, i + 1, mb);
                    }
                }
            }
            if (!adj) {
                if (in_bl) {
                    for (int i = 0; i < nxc; ++i) a(k, j, i, mb) *= nx2d(j, i);
                } else {
                    for (int i = 0; i < nxc; ++i) a(k, j, i, mb) *= nxa(i);
                }
            }
        });
}

void DualResEnVarOp::smooth_scale_batch_y_(const View4D<double>& a, int b_cnt, bool adj) const {
    if (ny_c_ <= 1 || beta_y_ <= 0.0) return;
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_, kbl = k_bl_max_, np = n_passes_;
    const double by = beta_y_;
    auto cy = cy_; auto cpy = cp_y_; auto idy = id_y_;
    auto cpya = cp_y_aloft_; auto idya = id_y_aloft_;
    auto ny2d = norm_y_; auto nya = norm_y_aloft_;
    const int64_t n_lines = static_cast<int64_t>(nz) * nxc * b_cnt;
    Kokkos::parallel_for(
        "dualres.sm_sc_y_bat",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_lines),
        KOKKOS_LAMBDA(int64_t tid) {
            const int mb  = static_cast<int>(tid % b_cnt);
            const int64_t rem = tid / b_cnt;
            const int i   = static_cast<int>(rem % nxc);
            const int k   = static_cast<int>(rem / nxc);
            const bool in_bl = (k <= kbl);
            if (adj) {
                if (in_bl) {
                    for (int j = 0; j < nyc; ++j) a(k, j, i, mb) *= ny2d(j, i);
                } else {
                    for (int j = 0; j < nyc; ++j) a(k, j, i, mb) *= nya(j);
                }
            }
            for (int p = 0; p < np; ++p) {
                if (in_bl) {
                    a(k, 0, i, mb) *= idy(0, i);
                    for (int j = 1; j < nyc; ++j) {
                        a(k, j, i, mb) = (a(k, j, i, mb) + cy(j - 1, i) * a(k, j - 1, i, mb)) * idy(j, i);
                    }
                    for (int j = nyc - 2; j >= 0; --j) {
                        a(k, j, i, mb) -= cpy(j, i) * a(k, j + 1, i, mb);
                    }
                } else {
                    a(k, 0, i, mb) *= idya(0);
                    for (int j = 1; j < nyc; ++j) {
                        a(k, j, i, mb) = (a(k, j, i, mb) + by * a(k, j - 1, i, mb)) * idya(j);
                    }
                    for (int j = nyc - 2; j >= 0; --j) {
                        a(k, j, i, mb) -= cpya(j) * a(k, j + 1, i, mb);
                    }
                }
            }
            if (!adj) {
                if (in_bl) {
                    for (int j = 0; j < nyc; ++j) a(k, j, i, mb) *= ny2d(j, i);
                } else {
                    for (int j = 0; j < nyc; ++j) a(k, j, i, mb) *= nya(j);
                }
            }
        });
}

void DualResEnVarOp::smooth_scale_batch_z_(const View4D<double>& a, int b_cnt, bool adj) const {
    if (nz_ <= 1 || cfg_.vert_loc_m <= 0.0) return;
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_, np = n_passes_;
    auto wz = wz_; auto cpz = cp_z_; auto idz = id_z_; auto nzv = norm_z_;
    const int64_t n_lines = static_cast<int64_t>(nyc) * nxc * b_cnt;
    Kokkos::parallel_for(
        "dualres.sm_sc_z_bat",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_lines),
        KOKKOS_LAMBDA(int64_t tid) {
            const int mb  = static_cast<int>(tid % b_cnt);
            const int64_t rem = tid / b_cnt;
            const int i   = static_cast<int>(rem % nxc);
            const int j   = static_cast<int>(rem / nxc);
            if (adj) {
                for (int k = 0; k < nz; ++k) a(k, j, i, mb) *= nzv(k);
            }
            for (int p = 0; p < np; ++p) {
                a(0, j, i, mb) *= idz(0);
                for (int k = 1; k < nz; ++k) {
                    a(k, j, i, mb) = (a(k, j, i, mb) + wz(k - 1) * a(k - 1, j, i, mb)) * idz(k);
                }
                for (int k = nz - 2; k >= 0; --k) {
                    a(k, j, i, mb) -= cpz(k) * a(k + 1, j, i, mb);
                }
            }
            if (!adj) {
                for (int k = 0; k < nz; ++k) a(k, j, i, mb) *= nzv(k);
            }
        });
}

double DualResEnVarOp::apply_coarse_B_batched_(const View4D<double>& gc3,
                               const View2D<double>& gcp,
                               const View4D<double>& dxc3,
                               const View2D<double>& dxcp,
                               bool compute_v_norm2) const {
    const int nz = nz_, nyc = ny_c_, nxc = nx_c_;
    const int bm = batch_m_;
    const double psc = pert_scale_;
    auto xp3 = xp_3d_;
    auto xpp = xp_psfc_;
    auto ab  = alpha_bat_;
    double total_v_norm2 = 0.0;

    for (int m0 = 0; m0 < n_ens_; m0 += bm) {
        const int b_cnt = std::min(bm, n_ens_ - m0);
        const bool first_batch = (m0 == 0);

        // Contract coarse gradient gc3/gcp with members m0..m0+b_cnt-1 -> alpha_bat(k, jc, ic, mb)
        Kokkos::parallel_for(
            "dualres.contract_bat",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int jc, int ic) {
                const double g0 = gc3(0, k, jc, ic);
                const double g1 = gc3(1, k, jc, ic);
                const double g2 = gc3(2, k, jc, ic);
                const double g3 = gc3(3, k, jc, ic);
                const double gp = (k == 0) ? gcp(jc, ic) : 0.0;
                for (int mb = 0; mb < b_cnt; ++mb) {
                    const int m = m0 + mb;
                    const int b = m * 4;
                    double val = static_cast<double>(static_cast<float>(xp3(b + 0, k, jc, ic))) * g0 +
                                 static_cast<double>(static_cast<float>(xp3(b + 1, k, jc, ic))) * g1 +
                                 static_cast<double>(static_cast<float>(xp3(b + 2, k, jc, ic))) * g2 +
                                 static_cast<double>(static_cast<float>(xp3(b + 3, k, jc, ic))) * g3;
                    if (k == 0) {
                        val += static_cast<double>(static_cast<float>(xpp(m, jc, ic))) * gp;
                    }
                    ab(k, jc, ic, mb) = psc * val;
                }
            });

        // Adjoint localization L_c^{1/2 T}: (S_x D_x) (S_y D_y) (S_z D_z)
        smooth_scale_batch_z_(ab, b_cnt, true);
        smooth_scale_batch_y_(ab, b_cnt, true);
        smooth_scale_batch_x_(ab, b_cnt, true);

        if (compute_v_norm2) {
            double batch_v2 = 0.0;
            const int64_t n_tot = static_cast<int64_t>(nz) * nyc * nxc * b_cnt;
            Kokkos::parallel_reduce(
                "dualres.v_norm2_bat",
                Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_tot),
                KOKKOS_LAMBDA(int64_t tid, double& acc) {
                    const int mb = static_cast<int>(tid % b_cnt);
                    int64_t rem  = tid / b_cnt;
                    const int ic = static_cast<int>(rem % nxc);
                    rem /= nxc;
                    const int jc = static_cast<int>(rem % nyc);
                    const int k  = static_cast<int>(rem / nyc);
                    const double v = ab(k, jc, ic, mb);
                    acc += v * v;
                },
                batch_v2);
            total_v_norm2 += batch_v2;
        }

        // Forward localization L_c^{1/2}: (D_z S_z) (D_y S_y) (D_x S_x)
        smooth_scale_batch_x_(ab, b_cnt, false);
        smooth_scale_batch_y_(ab, b_cnt, false);
        smooth_scale_batch_z_(ab, b_cnt, false);

        // Accumulate coarse increments dxc3/dxcp across batch members m0..m0+b_cnt-1
        Kokkos::parallel_for(
            "dualres.expand_bat",
            detail::make_dualres_policy_3d(nz, nyc, nxc),
            KOKKOS_LAMBDA(int k, int jc, int ic) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, sp = 0.0;
                for (int mb = 0; mb < b_cnt; ++mb) {
                    const int m = m0 + mb;
                    const int b = m * 4;
                    const double a_val = ab(k, jc, ic, mb);
                    s0 += a_val * static_cast<double>(static_cast<float>(xp3(b + 0, k, jc, ic)));
                    s1 += a_val * static_cast<double>(static_cast<float>(xp3(b + 1, k, jc, ic)));
                    s2 += a_val * static_cast<double>(static_cast<float>(xp3(b + 2, k, jc, ic)));
                    s3 += a_val * static_cast<double>(static_cast<float>(xp3(b + 3, k, jc, ic)));
                    if (k == 0) {
                        sp += a_val * static_cast<double>(static_cast<float>(xpp(m, jc, ic)));
                    }
                }
                if (first_batch) {
                    dxc3(0, k, jc, ic) = psc * s0;
                    dxc3(1, k, jc, ic) = psc * s1;
                    dxc3(2, k, jc, ic) = psc * s2;
                    dxc3(3, k, jc, ic) = psc * s3;
                    if (k == 0) dxcp(jc, ic) = psc * sp;
                } else {
                    dxc3(0, k, jc, ic) += psc * s0;
                    dxc3(1, k, jc, ic) += psc * s1;
                    dxc3(2, k, jc, ic) += psc * s2;
                    dxc3(3, k, jc, ic) += psc * s3;
                    if (k == 0) dxcp(jc, ic) += psc * sp;
                }
            });
    }
    return total_v_norm2;
}

}  // namespace echo::da
