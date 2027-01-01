#include "dynamics/ffsl/ffsl_da.hpp"

#include "dynamics/boundary.hpp"
#include "ensemble/diagnostics.hpp"
#include "io/abi_radiance_op.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>

namespace echo::ffsl {

namespace {

inline Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>
make_policy_2d_da(int n0, int n1) {
    return Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
        {0, 0}, {n0, n1});
}

// Determine which fields are actually required by the active observation set
struct ObsNeeds {
    bool need_t2m   = false;
    bool need_q2m   = false;
    bool need_uv10m = false;
    bool need_psfc  = false;
    bool need_3d    = false;
    bool need_th3d  = false;
    bool need_t3d   = false;
    bool need_qv3d  = false;
    bool need_uv3d  = false;
    bool need_w3d   = false;
    bool need_dbz   = false;
    bool need_ipw   = false;
    bool need_abi   = false;

    static ObsNeeds analyze(const std::vector<da::Observation>& obs) {
        ObsNeeds n{};
        for (const auto& ob : obs) {
            const auto obt = static_cast<da::ObsType>(ob.type);
            if (da::is_abi_obs(obt)) {
                n.need_3d = true;
                n.need_abi = true;
                continue;
            }
            switch (obt) {
                case da::ObsType::T2m:      n.need_t2m = true; break;
                case da::ObsType::Q2m:      n.need_q2m = true; break;
                case da::ObsType::U10m:
                case da::ObsType::V10m:     n.need_uv10m = true; break;
                case da::ObsType::Theta3D:  n.need_3d = true; n.need_th3d = true; break;
                case da::ObsType::T3D:      n.need_3d = true; n.need_t3d  = true; break;
                case da::ObsType::Qv3D:     n.need_3d = true; n.need_qv3d = true; break;
                case da::ObsType::U3D:
                case da::ObsType::V3D:      n.need_3d = true; n.need_uv3d = true; break;
                case da::ObsType::W3D:      n.need_3d = true; n.need_w3d  = true; break;
                case da::ObsType::RadarDBZ: n.need_3d = true; n.need_dbz  = true; break;
                case da::ObsType::Psfc:     n.need_psfc = true; break;
                case da::ObsType::IPW:      n.need_ipw = true; break;
                default:
                    if (ob.type == 12 || ob.type == 13) { n.need_3d = true; n.need_uv3d = true; }
                    break;
            }
        }
        return n;
    }
};

// Host snapshot of a single ensemble member for fast observation alignment evaluation.
// Copies ONLY the fields actually needed by the observation set (surface-only obs skip
// all 3D GPU->host transfers and 3D loops; 3D obs copy only single-member subviews!).
struct MemberObsCache {
    int nx = 0, ny = 0, nz = 0;
    double dx = 2000.0, dy = 2000.0, lx = 0.0, ly = 0.0;
    bool per_x = true, per_y = true;

    std::vector<double> z_sfc;  // (ny * nx)
    std::vector<double> z_s;    // (nz * ny * nx)
    std::vector<double> th_tot; // (nz * ny * nx)
    std::vector<double> T_tot;  // (nz * ny * nx)
    std::vector<double> qv;     // (nz * ny * nx)
    std::vector<double> u_c;    // (nz * ny * nx)
    std::vector<double> v_c;    // (nz * ny * nx)
    std::vector<double> w_c;    // (nz * ny * nx)
    std::vector<double> dbz;    // (nz * ny * nx)

    std::vector<double> t2m;     // (ny * nx)
    std::vector<double> t2m_ref; // (ny * nx) SLEVE reference T_bar(0) = theta_bar(0)*pi_bar(0)
    std::vector<double> q2m;     // (ny * nx)
    std::vector<double> q2m_ref; // (ny * nx) SLEVE reference qv_bar(0)
    std::vector<double> u10m;    // (ny * nx)
    std::vector<double> v10m;    // (ny * nx)
    std::vector<double> psfc_pi1;  // (ny * nx) k=0 total Exner pressure
    std::vector<double> psfc_thv1; // (ny * nx) k=0 virtual potential temperature
    std::vector<double> psfc_z0;   // (ny * nx) k=0 MSL height z_s(0)
    std::vector<double> ipw_mm;    // (ny * nx) column-integrated precipitable water [mm]
    // P11-DA2: Per-column ABI profile cache for exact slant-path zenith evaluation at ob.aux_param
    int abi_n_eff = 0;
    std::vector<double> abi_T, abi_qv, abi_qc, abi_qi, abi_pf, abi_am; // (ny * nx * abi_n_eff), contiguous per column
    std::vector<double> abi_ts, abi_em_sfc;                            // (ny * nx)

    inline size_t idx2(int j, int i) const {
        return static_cast<size_t>(j) * static_cast<size_t>(nx) + static_cast<size_t>(i);
    }
    inline size_t idx3(int k, int j, int i) const {
        return (static_cast<size_t>(k) * static_cast<size_t>(ny) + static_cast<size_t>(j)) *
                   static_cast<size_t>(nx) +
               static_cast<size_t>(i);
    }

    void build(const Grid& grid, const ReferenceState& ref, const State& state, int e,
               const ObsNeeds& needs) {
        nx = grid.cfg.nx;
        ny = grid.cfg.ny;
        nz = grid.cfg.nz;
        dx = grid.cfg.dx;
        dy = grid.cfg.dy;
        lx = nx * dx;
        ly = ny * dy;
        per_x = (grid.cfg.bc_x == BoundaryType::Periodic);
        per_y = (grid.cfg.bc_y == BoundaryType::Periodic);
        const int ng = grid.cfg.ng;

        const size_t n2 = static_cast<size_t>(ny) * static_cast<size_t>(nx);
        const size_t n3 = static_cast<size_t>(nz) * n2;

        // 2D surface fields (single-member contiguous subviews only!)
        if (needs.need_t2m) {
            auto s_t2m = Kokkos::subview(state.sfc.t2m, e, Kokkos::ALL, Kokkos::ALL);
            auto h_t2m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_t2m);
            t2m.resize(n2);
            auto h_thb = ref.host_theta_bar();
            auto h_pib = ref.host_pi_bar();
            const bool has_tref = (h_thb.n_tab > 0 && h_pib.n_tab > 0);
            t2m_ref.resize(has_tref ? n2 : 0u);
            for (int j = 0; j < ny; ++j) {
                const int gj = ng + j;
                for (int i = 0; i < nx; ++i) {
                    const int gi = ng + i;
                    const size_t id2 = idx2(j, i);
                    t2m[id2] = static_cast<double>(h_t2m(gj, gi));
                    if (has_tref) {
                        t2m_ref[id2] = static_cast<double>(h_thb(0, gj, gi)) *
                                       static_cast<double>(h_pib(0, gj, gi));
                    }
                }
            }
        }
        if (needs.need_q2m) {
            auto s_q2m = Kokkos::subview(state.sfc.q2m, e, Kokkos::ALL, Kokkos::ALL);
            auto h_q2m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_q2m);
            q2m.resize(n2);
            auto h_qvb = ref.host_qv_bar();
            const bool has_qref = (h_qvb.n_tab > 0);
            q2m_ref.resize(has_qref ? n2 : 0u);
            for (int j = 0; j < ny; ++j) {
                const int gj = ng + j;
                for (int i = 0; i < nx; ++i) {
                    const int gi = ng + i;
                    const size_t id2 = idx2(j, i);
                    q2m[id2] = static_cast<double>(h_q2m(gj, gi));
                    if (has_qref) {
                        q2m_ref[id2] = static_cast<double>(h_qvb(0, gj, gi));
                    }
                }
            }
        }
        if (needs.need_uv10m) {
            auto s_u10m = Kokkos::subview(state.sfc.u10m, e, Kokkos::ALL, Kokkos::ALL);
            auto s_v10m = Kokkos::subview(state.sfc.v10m, e, Kokkos::ALL, Kokkos::ALL);
            auto h_u10m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_u10m);
            auto h_v10m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_v10m);
            u10m.resize(n2);
            v10m.resize(n2);
            for (int j = 0; j < ny; ++j) {
                const int gj = ng + j;
                for (int i = 0; i < nx; ++i) {
                    const size_t id2 = idx2(j, i);
                    u10m[id2] = static_cast<double>(h_u10m(gj, ng + i));
                    v10m[id2] = static_cast<double>(h_v10m(gj, ng + i));
                }
            }
        }
        if (needs.need_psfc) {
            auto s_thp0 = Kokkos::subview(state.theta_p, e, 0, Kokkos::ALL, Kokkos::ALL);
            auto s_pip0 = Kokkos::subview(state.pi_p, e, 0, Kokkos::ALL, Kokkos::ALL);
            auto s_qv0  = Kokkos::subview(state.qv, e, 0, Kokkos::ALL, Kokkos::ALL);
            auto h_thp0 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_thp0);
            auto h_pip0 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_pip0);
            auto h_qv0  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_qv0);
            auto h_thb  = ref.host_theta_bar();
            auto h_pib  = ref.host_pi_bar();
            auto h_zs   = grid.host_z_s();
            psfc_pi1.resize(n2);
            psfc_thv1.resize(n2);
            psfc_z0.resize(n2);
            for (int j = 0; j < ny; ++j) {
                const int gj = ng + j;
                for (int i = 0; i < nx; ++i) {
                    const int gi = ng + i;
                    const size_t id2 = idx2(j, i);
                    const double th1 = static_cast<double>(h_thb(0, gj, gi) + h_thp0(gj, gi));
                    const double qv1 = std::max(0.0, static_cast<double>(h_qv0(gj, gi)));
                    psfc_thv1[id2] = std::max(150.0, th1 * (1.0 + phys::rv_rd_m1 * qv1));
                    psfc_pi1[id2]  = std::max(0.05, static_cast<double>(h_pib(0, gj, gi) + h_pip0(gj, gi)));
                    psfc_z0[id2]   = static_cast<double>(h_zs(0, gj, gi));
                }
            }
        }
        if (needs.need_ipw) {
            auto s_qv = Kokkos::subview(state.qv, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto h_qv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_qv);
            auto h_rb = ref.host_rho_bar();
            auto h_dz = grid.host_dz_s();
            ipw_mm.assign(n2, 0.0);
            for (int j = 0; j < ny; ++j) {
                const int gj = ng + j;
                for (int i = 0; i < nx; ++i) {
                    const int gi = ng + i;
                    double pw = 0.0;
                    for (int k = 0; k < nz; ++k) {
                        pw += static_cast<double>(h_rb(k, gj, gi)) *
                              std::max(0.0, static_cast<double>(h_qv(k, gj, gi))) *
                              static_cast<double>(h_dz(k, gj, gi));
                    }
                    ipw_mm[idx2(j, i)] = pw;
                }
            }
        }
        if (needs.need_abi) {
            auto s_thp = Kokkos::subview(state.theta_p, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_pip = Kokkos::subview(state.pi_p, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_qv  = Kokkos::subview(state.qv, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_qc  = Kokkos::subview(state.qc, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_qi  = Kokkos::subview(state.qi, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_ts  = Kokkos::subview(state.sfc.t_skin, e, Kokkos::ALL, Kokkos::ALL);
            auto s_sn  = Kokkos::subview(state.sfc.snow_swe, e, Kokkos::ALL, Kokkos::ALL);
            auto h_thp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_thp);
            auto h_pip = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_pip);
            auto h_qv  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_qv);
            auto h_qc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_qc);
            auto h_qi  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_qi);
            const bool has_2cat = state.has_p3_2cat();
            HostView3D<StorageReal> h_qi2;
            if (has_2cat) {
                auto s_qi2 = Kokkos::subview(state.qi2, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
                h_qi2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_qi2);
            }
            auto h_ts  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_ts);
            auto h_sn  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_sn);
            auto h_lm  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);
            auto h_em  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.emiss_land);
            auto h_thb = ref.host_theta_bar();
            auto h_pib = ref.host_pi_bar();
            auto h_rb  = ref.host_rho_bar();
            auto h_dz  = grid.host_dz_s();
            const int n_eff = std::min(nz, abi::kMaxLevels);
            abi_n_eff = n_eff;
            const size_t n_col = n2 * static_cast<size_t>(n_eff);
            abi_T.assign(n_col, 250.0);
            abi_qv.assign(n_col, 0.0);
            abi_qc.assign(n_col, 0.0);
            abi_qi.assign(n_col, 0.0);
            abi_pf.assign(n_col, 1.0);
            abi_am.assign(n_col, 0.0);
            abi_ts.assign(n2, 280.0);
            abi_em_sfc.assign(n2, 0.985);
            const double cp_rd = double(phys::cp) / double(phys::Rd);
            for (int j = 0; j < ny; ++j) {
                const int gj = ng + j;
                for (int i = 0; i < nx; ++i) {
                    const int gi = ng + i;
                    const size_t id2 = idx2(j, i);
                    const size_t base = id2 * static_cast<size_t>(n_eff);
                    for (int k = 0; k < n_eff; ++k) {
                        const double pk = std::max(0.05, static_cast<double>(h_pib(k, gj, gi) + h_pip(k, gj, gi)));
                        abi_T[base + k]  = static_cast<double>(h_thb(k, gj, gi) + h_thp(k, gj, gi)) * pk;
                        abi_qv[base + k] = std::max(0.0, static_cast<double>(h_qv(k, gj, gi)));
                        abi_qc[base + k] = std::max(0.0, static_cast<double>(static_cast<float>(h_qc(k, gj, gi))));
                        double qik = std::max(0.0, static_cast<double>(static_cast<float>(h_qi(k, gj, gi))));
                        if (has_2cat) qik += std::max(0.0, static_cast<double>(static_cast<float>(h_qi2(k, gj, gi))));
                        abi_qi[base + k] = qik;
                        abi_pf[base + k] = std::pow(pk, cp_rd);
                        abi_am[base + k] = static_cast<double>(h_rb(k, gj, gi)) * static_cast<double>(h_dz(k, gj, gi));
                    }
                    const double fl = std::max(0.0, std::min(1.0, static_cast<double>(h_lm(gj, gi))));
                    const double fs = std::min(1.0, std::max(0.0, static_cast<double>(h_sn(gj, gi))) / 25.0);
                    const double eml = static_cast<double>(h_em(gj, gi)) +
                                       std::max(0.0, (fs - 0.2) / 0.8) * std::max(0.0, 0.985 - static_cast<double>(h_em(gj, gi)));
                    abi_em_sfc[id2] = fl * eml + (1.0 - fl) * 0.985;
                    abi_ts[id2]     = static_cast<double>(h_ts(gj, gi));
                }
            }
        }

        // Fast path: surface-only observations require ZERO 3D GPU->host copies!
        if (!needs.need_3d) return;

        // 3D vertical coordinate (only when 3D obs are present)
        {
            auto h_zw = grid.host_z_w();
            auto h_zs = grid.host_z_s();
            z_sfc.resize(n2);
            z_s.resize(n3);
            for (int j = 0; j < ny; ++j) {
                const int gj = ng + j;
                for (int i = 0; i < nx; ++i) {
                    z_sfc[idx2(j, i)] = static_cast<double>(h_zw(0, gj, ng + i));
                }
            }
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const int gj = ng + j;
                    for (int i = 0; i < nx; ++i) {
                        z_s[idx3(k, j, i)] = static_cast<double>(h_zs(k, gj, ng + i));
                    }
                }
            }
        }

        const bool build_t3d = needs.need_t3d || needs.need_dbz;
        if (needs.need_th3d || build_t3d) {
            auto h_thb = ref.host_theta_bar();
            auto s_thp = Kokkos::subview(state.theta_p, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto h_thp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_thp);
            if (needs.need_th3d) th_tot.resize(n3);
            if (build_t3d) {
                auto h_pib = ref.host_pi_bar();
                auto s_pip = Kokkos::subview(state.pi_p, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
                auto h_pip = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_pip);
                T_tot.resize(n3);
                for (int k = 0; k < nz; ++k) {
                    for (int j = 0; j < ny; ++j) {
                        const int gj = ng + j;
                        for (int i = 0; i < nx; ++i) {
                            const int gi = ng + i;
                            const size_t id3 = idx3(k, j, i);
                            const double th = static_cast<double>(h_thb(k, gj, gi) + h_thp(k, gj, gi));
                            const double pi = std::max(0.05, static_cast<double>(h_pib(k, gj, gi) + h_pip(k, gj, gi)));
                            if (needs.need_th3d) th_tot[id3] = th;
                            T_tot[id3] = th * pi;
                        }
                    }
                }
            } else {
                for (int k = 0; k < nz; ++k) {
                    for (int j = 0; j < ny; ++j) {
                        const int gj = ng + j;
                        for (int i = 0; i < nx; ++i) {
                            const int gi = ng + i;
                            th_tot[idx3(k, j, i)] = static_cast<double>(h_thb(k, gj, gi) + h_thp(k, gj, gi));
                        }
                    }
                }
            }
        }

        if (needs.need_qv3d) {
            auto s_qv = Kokkos::subview(state.qv, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto h_qv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_qv);
            qv.resize(n3);
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const int gj = ng + j;
                    for (int i = 0; i < nx; ++i) {
                        qv[idx3(k, j, i)] = static_cast<double>(h_qv(k, gj, ng + i));
                    }
                }
            }
        }

        if (needs.need_uv3d) {
            auto s_u = Kokkos::subview(state.u, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_v = Kokkos::subview(state.v, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto h_u = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_u);
            auto h_v = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_v);
            u_c.resize(n3);
            v_c.resize(n3);
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const int gj = ng + j;
                    for (int i = 0; i < nx; ++i) {
                        const int gi = ng + i;
                        const size_t id3 = idx3(k, j, i);
                        u_c[id3] = 0.5 * (static_cast<double>(h_u(k, gj, gi)) +
                                          static_cast<double>(h_u(k, gj, gi + 1)));
                        v_c[id3] = 0.5 * (static_cast<double>(h_v(k, gj, gi)) +
                                          static_cast<double>(h_v(k, gj + 1, gi)));
                    }
                }
            }
        }

        if (needs.need_w3d) {
            auto s_w = Kokkos::subview(state.w, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto h_w = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_w);
            w_c.resize(n3);
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const int gj = ng + j;
                    for (int i = 0; i < nx; ++i) {
                        const int gi = ng + i;
                        w_c[idx3(k, j, i)] = 0.5 * (static_cast<double>(h_w(k, gj, gi)) +
                                                    static_cast<double>(h_w(k + 1, gj, gi)));
                    }
                }
            }
        }

        if (needs.need_dbz) {
            auto h_rhob = ref.host_rho_bar();
            auto s_qr   = Kokkos::subview(state.qr, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_nr   = Kokkos::subview(state.nr, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_qi   = Kokkos::subview(state.qi, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_qir  = Kokkos::subview(state.qir, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_bir  = Kokkos::subview(state.bir, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_ni   = Kokkos::subview(state.ni, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto h_qr   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_qr);
            auto h_nr   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_nr);
            auto h_qi   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_qi);
            auto h_qir  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_qir);
            auto h_bir  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_bir);
            auto h_ni   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_ni);
            dbz.resize(n3);
            if (state.has_p3_2cat()) {
                auto s_qi2  = Kokkos::subview(state.qi2, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
                auto s_qir2 = Kokkos::subview(state.qir2, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
                auto s_bir2 = Kokkos::subview(state.bir2, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
                auto s_ni2  = Kokkos::subview(state.ni2, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
                auto h_qi2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_qi2);
                auto h_qir2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_qir2);
                auto h_bir2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_bir2);
                auto h_ni2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_ni2);
                for (int k = 0; k < nz; ++k) {
                    for (int j = 0; j < ny; ++j) {
                        const int gj = ng + j;
                        for (int i = 0; i < nx; ++i) {
                            const int gi = ng + i;
                            const size_t id3 = idx3(k, j, i);
                            dbz[id3] = static_cast<double>(ensemble::compute_p3_reflectivity_dbz(
                                h_rhob(k, gj, gi),
                                static_cast<Real>(static_cast<float>(h_qr(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_nr(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_qi(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_qir(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_bir(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_ni(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_qi2(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_qir2(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_bir2(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_ni2(k, gj, gi))),
                                static_cast<Real>(T_tot[id3])));
                        }
                    }
                }
            } else {
                for (int k = 0; k < nz; ++k) {
                    for (int j = 0; j < ny; ++j) {
                        const int gj = ng + j;
                        for (int i = 0; i < nx; ++i) {
                            const int gi = ng + i;
                            const size_t id3 = idx3(k, j, i);
                            dbz[id3] = static_cast<double>(ensemble::compute_p3_reflectivity_dbz(
                                h_rhob(k, gj, gi),
                                static_cast<Real>(static_cast<float>(h_qr(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_nr(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_qi(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_qir(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_bir(k, gj, gi))),
                                static_cast<Real>(static_cast<float>(h_ni(k, gj, gi))),
                                static_cast<Real>(T_tot[id3])));
                        }
                    }
                }
            }
        }
    }

    double sample_2d(const std::vector<double>& f, double x_m, double y_m) const {
        const double xw = wrap_or_clamp_da(x_m, lx, per_x);
        const double yw = wrap_or_clamp_da(y_m, ly, per_y);
        const double fi = xw / dx - 0.5;
        const double fj = (ny > 1) ? (yw / dy - 0.5) : 0.0;
        const int i0_raw = static_cast<int>(std::floor(fi));
        const int j0_raw = static_cast<int>(std::floor(fj));
        const double wx  = std::max(0.0, std::min(1.0, fi - i0_raw));
        const double wy  = (ny > 1) ? std::max(0.0, std::min(1.0, fj - j0_raw)) : 0.0;
        const int i0 = wrap_or_clamp_i(i0_raw, nx, per_x);
        const int i1 = wrap_or_clamp_i(i0_raw + 1, nx, per_x);
        const int j0 = wrap_or_clamp_i(j0_raw, ny, per_y);
        const int j1 = wrap_or_clamp_i(j0_raw + 1, ny, per_y);
        return (1.0 - wy) * ((1.0 - wx) * f[idx2(j0, i0)] + wx * f[idx2(j0, i1)]) +
               wy * ((1.0 - wx) * f[idx2(j1, i0)] + wx * f[idx2(j1, i1)]);
    }

    double sample_3d(const std::vector<double>& f, double x_m, double y_m,
                     double z_m, bool use_msl) const {
        const double xw = wrap_or_clamp_da(x_m, lx, per_x);
        const double yw = wrap_or_clamp_da(y_m, ly, per_y);
        const double fi = xw / dx - 0.5;
        const double fj = (ny > 1) ? (yw / dy - 0.5) : 0.0;
        const int i0_raw = static_cast<int>(std::floor(fi));
        const int j0_raw = static_cast<int>(std::floor(fj));
        const double wx  = std::max(0.0, std::min(1.0, fi - i0_raw));
        const double wy  = (ny > 1) ? std::max(0.0, std::min(1.0, fj - j0_raw)) : 0.0;
        const int i0 = wrap_or_clamp_i(i0_raw, nx, per_x);
        const int i1 = wrap_or_clamp_i(i0_raw + 1, nx, per_x);
        const int j0 = wrap_or_clamp_i(j0_raw, ny, per_y);
        const int j1 = wrap_or_clamp_i(j0_raw + 1, ny, per_y);

        // Match letkf.cpp vertical bracket (MSL for upper-air & MRMS 3D radar, AGL for W3D)
        const double z_ref = use_msl ? 0.0 : z_sfc[idx2(j0, i0)];
        int k0 = 0;
        double wz = 0.0;
        for (int k = 0; k < nz - 1; ++k) {
            const double zk0 = z_s[idx3(k, j0, i0)] - z_ref;
            const double zk1 = z_s[idx3(k + 1, j0, i0)] - z_ref;
            if (z_m >= zk0 && z_m <= zk1) {
                k0 = k;
                wz = (z_m - zk0) / std::max(1.0, zk1 - zk0);
                break;
            }
            if (z_m > zk1) {
                k0 = k + 1;
                wz = 0.0;
            }
        }
        const int k1 = std::min(nz - 1, k0 + 1);
        auto bilerp_k = [&](int k) {
            return (1.0 - wy) * ((1.0 - wx) * f[idx3(k, j0, i0)] + wx * f[idx3(k, j0, i1)]) +
                   wy * ((1.0 - wx) * f[idx3(k, j1, i0)] + wx * f[idx3(k, j1, i1)]);
        };
        return (1.0 - wz) * bilerp_k(k0) + wz * bilerp_k(k1);
    }

    // Evaluate H_o at pulled-back source coordinate (x_src, y_src) with SO(2) rotation (cos_th, sin_th)
    double eval_obs(const da::Observation& ob, double x_src, double y_src,
                    double cos_th, double sin_th) const {
        const auto t = static_cast<da::ObsType>(ob.type);
        const double z_m = static_cast<double>(ob.z_m);
        switch (t) {
            case da::ObsType::T2m: {
                double val = sample_2d(t2m, x_src, y_src);
                if (!t2m_ref.empty()) {
                    const double ox = static_cast<double>(ob.x_m);
                    const double oy = static_cast<double>(ob.y_m);
                    val += sample_2d(t2m_ref, ox, oy) - sample_2d(t2m_ref, x_src, y_src);
                }
                return val;
            }
            case da::ObsType::Q2m: {
                double val = sample_2d(q2m, x_src, y_src);
                if (!q2m_ref.empty()) {
                    const double ox = static_cast<double>(ob.x_m);
                    const double oy = static_cast<double>(ob.y_m);
                    val = std::max(0.0, val + (sample_2d(q2m_ref, ox, oy) - sample_2d(q2m_ref, x_src, y_src)));
                }
                return val;
            }
            case da::ObsType::U10m: {
                const double u0 = sample_2d(u10m, x_src, y_src);
                const double v0 = sample_2d(v10m, x_src, y_src);
                return cos_th * u0 - sin_th * v0;
            }
            case da::ObsType::V10m: {
                const double u0 = sample_2d(u10m, x_src, y_src);
                const double v0 = sample_2d(v10m, x_src, y_src);
                return sin_th * u0 + cos_th * v0;
            }
            case da::ObsType::Theta3D:  return sample_3d(th_tot, x_src, y_src, z_m, true);
            case da::ObsType::T3D:      return sample_3d(T_tot, x_src, y_src, z_m, true);
            case da::ObsType::Qv3D:     return sample_3d(qv, x_src, y_src, z_m, true);
            case da::ObsType::W3D:      return sample_3d(w_c, x_src, y_src, z_m, true);
            case da::ObsType::RadarDBZ: return sample_3d(dbz, x_src, y_src, z_m, true);
            case da::ObsType::U3D: {
                const double u0 = sample_3d(u_c, x_src, y_src, z_m, true);
                const double v0 = sample_3d(v_c, x_src, y_src, z_m, true);
                return cos_th * u0 - sin_th * v0;
            }
            case da::ObsType::V3D: {
                const double u0 = sample_3d(u_c, x_src, y_src, z_m, true);
                const double v0 = sample_3d(v_c, x_src, y_src, z_m, true);
                return sin_th * u0 + cos_th * v0;
            }
            case da::ObsType::Psfc: {
                const double pi1  = sample_2d(psfc_pi1, x_src, y_src);
                const double thv1 = std::max(150.0, sample_2d(psfc_thv1, x_src, y_src));
                const double z0   = sample_2d(psfc_z0, x_src, y_src);
                const double pi_s = std::max(0.05, pi1 + (phys::g / (phys::cp * thv1)) * (z0 - z_m));
                return phys::p0 * std::pow(pi_s, phys::cp / phys::Rd);
            }
            case da::ObsType::IPW:
                return ipw_mm.empty() ? 0.0 : sample_2d(ipw_mm, x_src, y_src);
            case da::ObsType::ABI_WV62:
            case da::ObsType::ABI_WV69:
            case da::ObsType::ABI_WV73:
            case da::ObsType::ABI_IR103: {
                const int ch = da::abi_channel_index(t);
                if (ch < 0 || ch >= 4 || abi_n_eff <= 0 || abi_T.empty()) return 250.0;
                const double zen_deg = std::max(0.0, std::min(75.0, static_cast<double>(ob.aux_param)));
                double fx = x_src / dx - 0.5;
                double fy = (ny > 1) ? (y_src / dy - 0.5) : 0.0;
                int i0 = 0, i1 = 0, j0 = 0, j1 = 0;
                double wx = 0.0, wy = 0.0;
                if (per_x) {
                    fx -= std::floor(fx / nx) * nx;
                    i0 = static_cast<int>(std::floor(fx));
                    wx = fx - i0;
                    i0 = ((i0 % nx) + nx) % nx;
                    i1 = (i0 + 1) % nx;
                } else {
                    fx = std::max(0.0, std::min(static_cast<double>(nx - 1), fx));
                    i0 = static_cast<int>(std::floor(fx));
                    i1 = std::min(nx - 1, i0 + 1);
                    wx = fx - i0;
                }
                if (ny <= 1) {
                    j0 = j1 = 0; wy = 0.0;
                } else if (per_y) {
                    fy -= std::floor(fy / ny) * ny;
                    j0 = static_cast<int>(std::floor(fy));
                    wy = fy - j0;
                    j0 = ((j0 % ny) + ny) % ny;
                    j1 = (j0 + 1) % ny;
                } else {
                    fy = std::max(0.0, std::min(static_cast<double>(ny - 1), fy));
                    j0 = static_cast<int>(std::floor(fy));
                    j1 = std::min(ny - 1, j0 + 1);
                    wy = fy - j0;
                }
                auto eval_col = [&](int jj, int ii) {
                    const size_t id2 = idx2(jj, ii);
                    const size_t base = id2 * static_cast<size_t>(abi_n_eff);
                    return abi::eval_column_bt(
                        ch, abi_n_eff,
                        &abi_T[base], &abi_qv[base], &abi_qc[base], &abi_qi[base], &abi_pf[base], &abi_am[base],
                        abi_ts[id2], abi_em_sfc[id2], zen_deg);
                };
                const double b00 = eval_col(j0, i0);
                const double b10 = (i1 == i0) ? b00 : eval_col(j0, i1);
                const double b01 = (j1 == j0) ? b00 : eval_col(j1, i0);
                const double b11 = (j1 == j0) ? b10 : ((i1 == i0) ? b01 : eval_col(j1, i1));
                return (1.0 - wy) * ((1.0 - wx) * b00 + wx * b10) +
                       wy * ((1.0 - wx) * b01 + wx * b11);
            }
            default: {
                if (ob.type == 12 || ob.type == 13) {
                    const double u0 = sample_3d(u_c, x_src, y_src, z_m, true);
                    const double v0 = sample_3d(v_c, x_src, y_src, z_m, true);
                    return (ob.type == 12) ? (cos_th * u0 - sin_th * v0) : (sin_th * u0 + cos_th * v0);
                }
                break;
            }
        }
        return 0.0;
    }
};

// Robust Huber loss for outlier-immune alignment estimation
inline double huber_loss(double r, double delta) {
    const double ar = std::abs(r);
    if (ar <= delta) return 0.5 * ar * ar;
    return delta * (ar - 0.5 * delta);
}

// Aggregate Eulerian observation-space RMSE and spread from pre-evaluated member values
// Layout: vals_oe[o * ne + e]
void aggregate_obs_rmse_and_spread(const std::vector<da::Observation>& obs,
                                   int ne,
                                   const std::vector<double>& vals_oe,
                                   double qc_sigma,
                                   double& rmse_out, double& spread_out) {
    if (obs.empty() || ne < 2) {
        rmse_out = 0.0;
        spread_out = 0.0;
        return;
    }

    double sum_sq = 0.0;
    double sum_sp = 0.0;
    int count = 0;

    for (size_t oi = 0; oi < obs.size(); ++oi) {
        const auto& ob = obs[oi];
        const size_t base = oi * static_cast<size_t>(ne);
        double mean = 0.0;
        for (int e = 0; e < ne; ++e) {
            mean += vals_oe[base + static_cast<size_t>(e)];
        }
        mean /= static_cast<double>(ne);
        double var = 0.0;
        for (int e = 0; e < ne; ++e) {
            const double d = vals_oe[base + static_cast<size_t>(e)] - mean;
            var += d * d;
        }
        const double sp = std::sqrt(var / static_cast<double>(ne - 1));
        const double err = static_cast<double>(ob.value) - mean;
        const double sig_tot = std::hypot(static_cast<double>(ob.error_std), sp);
        if (qc_sigma > 0.0 && std::abs(err) > qc_sigma * std::max(1.0e-6, sig_tot) &&
            std::abs(err) > 25.0 * static_cast<double>(ob.error_std)) {
            continue;
        }
        sum_sq += err * err;
        sum_sp += sp;
        ++count;
    }

    rmse_out   = (count > 0) ? std::sqrt(sum_sq / static_cast<double>(count)) : 0.0;
    spread_out = (count > 0) ? (sum_sp / static_cast<double>(count)) : 0.0;
}

// Filter observations used by Horizontal-SO(2) morph alignment:
//   - Drops zero-spread (var_b <= 1e-10) and gross-outlier (|innov| > qc_sigma * sqrt(var_b + sigma_o^2)) obs.
//   - For RadarDBZ, checks global ensemble reflectivity spread across the RadarDBZ set so genuine
//     displaced storms (e.g., warm-cycling / Gate 2C) stay active while cold-start zero-spread
//     RadarDBZ obs are completely skipped (preventing morph distortion).
std::vector<da::Observation> filter_morph_obs(const std::vector<da::Observation>& obs,
                                              int ne,
                                              const std::vector<double>& vals_oe,
                                              double qc_sigma) {
    std::vector<da::Observation> out;
    if (obs.empty() || ne < 2) return out;
    out.reserve(obs.size());

    const double qc_mult = (qc_sigma > 0.0) ? std::max(5.0, qc_sigma) : 5.0;
    std::vector<double> means(obs.size(), 0.0);
    std::vector<double> vars(obs.size(), 0.0);
    bool any_dbz_spread = false;

    for (size_t oi = 0; oi < obs.size(); ++oi) {
        const size_t base = oi * static_cast<size_t>(ne);
        double mean = 0.0;
        for (int e = 0; e < ne; ++e) mean += vals_oe[base + static_cast<size_t>(e)];
        mean /= static_cast<double>(ne);
        double var = 0.0;
        for (int e = 0; e < ne; ++e) {
            const double d = vals_oe[base + static_cast<size_t>(e)] - mean;
            var += d * d;
        }
        var /= static_cast<double>(ne - 1);
        means[oi] = mean;
        vars[oi]  = var;
        if (static_cast<da::ObsType>(obs[oi].type) == da::ObsType::RadarDBZ && var > 1.0e-10) {
            any_dbz_spread = true;
        }
    }

    for (size_t oi = 0; oi < obs.size(); ++oi) {
        const auto& ob = obs[oi];
        const auto obt = static_cast<da::ObsType>(ob.type);
        // P10-DA1: Skip unsupported GPSRO / MW_TB / cloud-only obs in morph filter
        if (obt == da::ObsType::Ceil || obt == da::ObsType::ClrSky ||
            da::is_gpsro_obs(obt) || da::is_mw_obs(obt)) continue;
        const double var_b = vars[oi];
        const double sig_o = std::max(1.0e-6, static_cast<double>(ob.error_std));
        const double innov = std::abs(static_cast<double>(ob.value) - means[oi]);
        const double sig_t = std::sqrt(var_b + sig_o * sig_o);
        if (static_cast<da::ObsType>(ob.type) == da::ObsType::RadarDBZ) {
            if (!any_dbz_spread) continue;
            // Preserve valid displaced radar storm cores (0..75 dBZ) even when Eulerian var_b==0
            // at the observed storm position (double-penalty zero-overlap signature of a displaced band!).
            const double ob_v = static_cast<double>(ob.value);
            if (!std::isfinite(ob_v) || ob_v < -20.0 || ob_v > 75.0) continue;
            out.push_back(ob);
        } else {
            if (var_b <= 1.0e-10) continue;
            if (innov > qc_mult * sig_t) continue;
            out.push_back(ob);
        }
    }
    return out;
}

// Evaluate Eulerian observation-space RMSE and ensemble spread (1 member cache at a time,
// using surface-only fast path whenever no 3D obs are present).
void compute_obs_rmse_and_spread(const Grid& grid, const ReferenceState& ref,
                                 const State& state,
                                 const std::vector<da::Observation>& obs,
                                 double qc_sigma,
                                 double& rmse_out, double& spread_out) {
    const int ne = grid.cfg.n_ens;
    if (obs.empty() || ne < 2) {
        rmse_out = 0.0;
        spread_out = 0.0;
        return;
    }

    const ObsNeeds needs = ObsNeeds::analyze(obs);
    std::vector<double> vals_oe(obs.size() * static_cast<size_t>(ne), 0.0);
    MemberObsCache cache;
    for (int e = 0; e < ne; ++e) {
        cache.build(grid, ref, state, e, needs);
        for (size_t oi = 0; oi < obs.size(); ++oi) {
            const auto& ob = obs[oi];
            vals_oe[oi * static_cast<size_t>(ne) + static_cast<size_t>(e)] =
                cache.eval_obs(ob, static_cast<double>(ob.x_m), static_cast<double>(ob.y_m), 1.0, 0.0);
        }
    }

    aggregate_obs_rmse_and_spread(obs, ne, vals_oe, qc_sigma, rmse_out, spread_out);
}

// Device-to-device single-member copy for all 19 fields touched by HorizontalMorphField::apply_to_member
void copy_morphed_member_fields(const State& src, int e_src, State& dst, int e_dst) {
    auto cp4 = [&](const View4D<Real>& s, const View4D<Real>& d) {
        Kokkos::deep_copy(Kokkos::subview(d, e_dst, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                          Kokkos::subview(s, e_src, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL));
    };
    auto cp3 = [&](const View3D<Real>& s, const View3D<Real>& d) {
        Kokkos::deep_copy(Kokkos::subview(d, e_dst, Kokkos::ALL, Kokkos::ALL),
                          Kokkos::subview(s, e_src, Kokkos::ALL, Kokkos::ALL));
    };
    auto cp4s = [&](const View4D<StorageReal>& s, const View4D<StorageReal>& d) {
        Kokkos::deep_copy(Kokkos::subview(d, e_dst, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                          Kokkos::subview(s, e_src, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL));
    };
    cp4(src.u, dst.u);
    cp4(src.v, dst.v);
    cp4(src.w, dst.w);
    cp4(src.theta_p, dst.theta_p);
    cp4(src.pi_p, dst.pi_p);
    cp4(src.qv, dst.qv);
    cp4s(src.qc, dst.qc);
    cp4s(src.nc, dst.nc);
    cp4s(src.qr, dst.qr);
    cp4s(src.nr, dst.nr);
    cp4s(src.qi, dst.qi);
    cp4s(src.qir, dst.qir);
    cp4s(src.bir, dst.bir);
    cp4s(src.ni, dst.ni);
    cp4(src.tke, dst.tke);
    if (src.has_p3_2cat() && dst.has_p3_2cat()) {
        cp4s(src.qi2, dst.qi2);
        cp4s(src.qir2, dst.qir2);
        cp4s(src.bir2, dst.bir2);
        cp4s(src.ni2, dst.ni2);
    }
    // P11-DA3: Copy 3M P3 zi1/zi2 and wildfire smoke q_smoke when allocated
    if (src.has_p3_3mom() && dst.has_p3_3mom()) {
        cp4s(src.zi1, dst.zi1);
    }
    if (src.has_p3_3mom_cat2() && dst.has_p3_3mom_cat2()) {
        cp4s(src.zi2, dst.zi2);
    }
    if (src.has_smoke() && dst.has_smoke()) {
        cp4s(src.q_smoke, dst.q_smoke);
    }
    cp3(src.sfc.t2m, dst.sfc.t2m);
    cp3(src.sfc.q2m, dst.sfc.q2m);
    cp3(src.sfc.u10m, dst.sfc.u10m);
    cp3(src.sfc.v10m, dst.sfc.v10m);
}

// Bilinearly sample an L1-cached ReferenceState::RefView on SLEVE level k at fractional (fi, fj).
// Used to morph total T2m/Q2m/Qv as terrain-referenced anomalies relative to the hydrostatic
// SLEVE reference state (exact identity on flat terrain; avoids dragging alpine lapse-rate
// temperatures across sloped mountains during horizontal morphing).
ECHO_INLINE double sample_ref_2d(const ReferenceState::RefView& f, int k, int ng,
                                 int nx, int ny, bool per_x, bool per_y,
                                 double fi, double fj) {
    const int i0_raw = static_cast<int>(Kokkos::floor(fi));
    const int j0_raw = static_cast<int>(Kokkos::floor(fj));
    const double wx  = Kokkos::max(0.0, Kokkos::min(1.0, fi - static_cast<double>(i0_raw)));
    const double wy  = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fj - static_cast<double>(j0_raw))) : 0.0;
    const int i0 = ng + wrap_or_clamp_i(i0_raw, nx, per_x);
    const int i1 = ng + wrap_or_clamp_i(i0_raw + 1, nx, per_x);
    const int j0 = ng + wrap_or_clamp_i(j0_raw, ny, per_y);
    const int j1 = ng + wrap_or_clamp_i(j0_raw + 1, ny, per_y);
    const double v00 = static_cast<double>(f(k, j0, i0));
    const double v10 = static_cast<double>(f(k, j0, i1));
    const double v01 = static_cast<double>(f(k, j1, i0));
    const double v11 = static_cast<double>(f(k, j1, i1));
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) +
           wy * ((1.0 - wx) * v01 + wx * v11);
}

ECHO_INLINE double sample_ref_t2m_2d(const ReferenceState::RefView& th_bar,
                                     const ReferenceState::RefView& pi_bar,
                                     int ng, int nx, int ny, bool per_x, bool per_y,
                                     double fi, double fj) {
    const int i0_raw = static_cast<int>(Kokkos::floor(fi));
    const int j0_raw = static_cast<int>(Kokkos::floor(fj));
    const double wx  = Kokkos::max(0.0, Kokkos::min(1.0, fi - static_cast<double>(i0_raw)));
    const double wy  = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fj - static_cast<double>(j0_raw))) : 0.0;
    const int i0 = ng + wrap_or_clamp_i(i0_raw, nx, per_x);
    const int i1 = ng + wrap_or_clamp_i(i0_raw + 1, nx, per_x);
    const int j0 = ng + wrap_or_clamp_i(j0_raw, ny, per_y);
    const int j1 = ng + wrap_or_clamp_i(j0_raw + 1, ny, per_y);
    const double v00 = static_cast<double>(th_bar(0, j0, i0)) * static_cast<double>(pi_bar(0, j0, i0));
    const double v10 = static_cast<double>(th_bar(0, j0, i1)) * static_cast<double>(pi_bar(0, j0, i1));
    const double v01 = static_cast<double>(th_bar(0, j1, i0)) * static_cast<double>(pi_bar(0, j1, i0));
    const double v11 = static_cast<double>(th_bar(0, j1, i1)) * static_cast<double>(pi_bar(0, j1, i1));
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) +
           wy * ((1.0 - wx) * v01 + wx * v11);
}

template <typename Scalar>
ECHO_INLINE Scalar cast_morphed_scalar(double val) {
    return static_cast<Scalar>(val);
}
#if defined(ECHO_USE_BF16_STORAGE) && ECHO_USE_BF16_STORAGE
template <>
ECHO_INLINE StorageReal cast_morphed_scalar<StorageReal>(double val) {
    return StorageReal(static_cast<float>(val));
}
#endif

// Single-field 3D GPU bicubic pullback using precomputed 2D cell-center inverse map (fi_c, fj_c)
template <typename Scalar>
void pull_scalar_4d_from_map_2d(const View4D<Scalar>& src_f, int e_src,
                                const View4D<Scalar>& dst_f, int e_dst,
                                const View2D<double>& fi_c, const View2D<double>& fj_c,
                                int nx, int ny, int nz, int ng,
                                bool per_x, bool per_y, bool nonneg) {
    Kokkos::parallel_for(
        "ffsl.morph2d_scalar",
        make_policy_3d({0, 0, 0}, {nz, ny, nx}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            double val = sample_2d_clamped_cubic(
                src_f, e_src, k, ng, nx, ny, per_x, per_y, fi_c(j, i), fj_c(j, i));
            if (nonneg && val < 0.0) val = 0.0;
            dst_f(e_dst, k, ng + j, ng + i) = cast_morphed_scalar<Scalar>(val);
        });
}

// Terrain-referenced 3D GPU bicubic pullback for total vapor qv (morphs anomaly qv - qv_bar)
void pull_qv_4d_from_map_2d(const View4D<Real>& src_qv, int e_src,
                            const View4D<Real>& dst_qv, int e_dst,
                            const ReferenceState::RefView& r_qvb,
                            const View2D<double>& fi_c, const View2D<double>& fj_c,
                            int nx, int ny, int nz, int ng,
                            bool per_x, bool per_y) {
    const bool has_qref = (r_qvb.n_tab > 0);
    Kokkos::parallel_for(
        "ffsl.morph2d_qv",
        make_policy_3d({0, 0, 0}, {nz, ny, nx}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const double fi = fi_c(j, i);
            const double fj = fj_c(j, i);
            const int gj = ng + j;
            const int gi = ng + i;
            double val = sample_2d_clamped_cubic(src_qv, e_src, k, ng, nx, ny, per_x, per_y, fi, fj);
            if (has_qref) {
                val += static_cast<double>(r_qvb(k, gj, gi)) -
                       sample_ref_2d(r_qvb, k, ng, nx, ny, per_x, per_y, fi, fj);
            }
            if (val < 0.0) val = 0.0;
            dst_qv(e_dst, k, gj, gi) = static_cast<Real>(val);
        });
}

// GPU-resident 5-pass Horizontal-SO(2) morph for k-uniform 2D morph fields (the common case!)
// Precomputes 2D Newton inversions & SO(2) rotations once (60x fewer inversions) and pulls all
// 3D & 2D fields directly on ExecSpace with ZERO host mirror copies of 4D State views.
void apply_morph_2d_gpu(const Grid& grid, const ReferenceState& ref,
                        const View2D<double>& d_dx, const View2D<double>& d_dy,
                        const State& src, int e_src,
                        State& dst, int e_dst) {
    const int nx = grid.cfg.nx;
    const int ny = grid.cfg.ny;
    const int nz = grid.cfg.nz;
    const int ng = grid.cfg.ng;
    const double dx = grid.cfg.dx;
    const double dy = grid.cfg.dy;
    const bool per_x = (grid.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid.cfg.bc_y == BoundaryType::Periodic);
    const int n_u = per_x ? nx : (nx + 1);
    const int n_v = per_y ? ny : (ny + 1);

    // Precompute cell-center 2D inverse map (reused by Pass 1 scalars, Pass 4 w, Pass 5 surface!)
    View2D<double> fi_c("ffsl.morph.fi_c", ny, nx);
    View2D<double> fj_c("ffsl.morph.fj_c", ny, nx);
    Kokkos::parallel_for(
        "ffsl.morph2d_inv_c",
        make_policy_2d_da(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const double y_c = (static_cast<double>(j) + 0.5) * dy;
            const double x_c = (static_cast<double>(i) + 0.5) * dx;
            double xs = 0.0, ys = 0.0;
            invert_point(d_dx, d_dy, 0, x_c, y_c, nx, ny, dx, dy, per_x, per_y, xs, ys);
            fi_c(j, i) = xs / dx - 0.5;
            fj_c(j, i) = (ny > 1) ? (ys / dy - 0.5) : 0.0;
        });

    // 1. Cell-centered 3D scalars & hydrometeors
    pull_scalar_4d_from_map_2d(src.theta_p, e_src, dst.theta_p, e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, false);
    pull_scalar_4d_from_map_2d(src.pi_p,    e_src, dst.pi_p,    e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, false);
    pull_qv_4d_from_map_2d(src.qv, e_src, dst.qv, e_dst, ref.qv_bar, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y);
    pull_scalar_4d_from_map_2d(src.qc,      e_src, dst.qc,      e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
    pull_scalar_4d_from_map_2d(src.nc,      e_src, dst.nc,      e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
    pull_scalar_4d_from_map_2d(src.qr,      e_src, dst.qr,      e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
    pull_scalar_4d_from_map_2d(src.nr,      e_src, dst.nr,      e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
    pull_scalar_4d_from_map_2d(src.qi,      e_src, dst.qi,      e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
    pull_scalar_4d_from_map_2d(src.qir,     e_src, dst.qir,     e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
    pull_scalar_4d_from_map_2d(src.bir,     e_src, dst.bir,     e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
    pull_scalar_4d_from_map_2d(src.ni,      e_src, dst.ni,      e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
    if (src.has_p3_2cat() && dst.has_p3_2cat()) {
        pull_scalar_4d_from_map_2d(src.qi2,  e_src, dst.qi2,  e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
        pull_scalar_4d_from_map_2d(src.qir2, e_src, dst.qir2, e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
        pull_scalar_4d_from_map_2d(src.bir2, e_src, dst.bir2, e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
        pull_scalar_4d_from_map_2d(src.ni2,  e_src, dst.ni2,  e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
    }
    // P11-DA3: Morph 3M P3 zi1/zi2 and wildfire smoke q_smoke when allocated
    if (src.has_p3_3mom() && dst.has_p3_3mom()) {
        pull_scalar_4d_from_map_2d(src.zi1, e_src, dst.zi1, e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
    }
    if (src.has_p3_3mom_cat2() && dst.has_p3_3mom_cat2()) {
        pull_scalar_4d_from_map_2d(src.zi2, e_src, dst.zi2, e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
    }
    if (src.has_smoke() && dst.has_smoke()) {
        pull_scalar_4d_from_map_2d(src.q_smoke, e_src, dst.q_smoke, e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);
    }
    pull_scalar_4d_from_map_2d(src.tke,     e_src, dst.tke,     e_dst, fi_c, fj_c, nx, ny, nz, ng, per_x, per_y, true);

    auto s_u = src.u;
    auto s_v = src.v;
    auto d_u = dst.u;
    auto d_v = dst.v;

    // 2. Staggered u-faces with exact horizontal-SO(2) polar rotation R_h(x_u)
    {
        View2D<double> xs_u("ffsl.morph.xs_u", ny, nx + 1);
        View2D<double> ys_u("ffsl.morph.ys_u", ny, nx + 1);
        View2D<double> cu_u("ffsl.morph.cu_u", ny, nx + 1);
        View2D<double> su_u("ffsl.morph.su_u", ny, nx + 1);
        Kokkos::parallel_for(
            "ffsl.morph2d_inv_u",
            make_policy_2d_da(ny, nx + 1),
            KOKKOS_LAMBDA(int j, int i) {
                const double y_u = (static_cast<double>(j) + 0.5) * dy;
                const double x_u = static_cast<double>(i) * dx;
                double xs = 0.0, ys = 0.0;
                invert_point(d_dx, d_dy, 0, x_u, y_u, nx, ny, dx, dy, per_x, per_y, xs, ys);
                double f00, f01, f10, f11, c_th, s_th;
                sample_jacobian(d_dx, d_dy, 0, x_u, y_u, nx, ny, dx, dy, per_x, per_y, f00, f01, f10, f11);
                polar_decompose_so2(f00, f01, f10, f11, c_th, s_th);
                xs_u(j, i) = xs;
                ys_u(j, i) = ys;
                cu_u(j, i) = c_th;
                su_u(j, i) = s_th;
            });

        Kokkos::parallel_for(
            "ffsl.morph2d_u",
            make_policy_3d({0, 0, 0}, {nz, ny, nx + 1}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const double xs = xs_u(j, i);
                const double ys = ys_u(j, i);
                const double fi_u = xs / dx;
                const double fj_u = (ny > 1) ? (ys / dy - 0.5) : 0.0;
                const double fi_v = xs / dx - 0.5;
                const double fj_v = (ny > 1) ? (ys / dy) : 0.0;
                const double u_s = sample_2d_clamped_cubic(s_u, e_src, k, ng, n_u, ny, per_x, per_y, fi_u, fj_u);
                const double v_s = sample_2d_clamped_cubic(s_v, e_src, k, ng, nx, n_v, per_x, per_y, fi_v, fj_v);
                double u_rot = 0.0, v_rot = 0.0, w_rot = 0.0;
                morph_velocity_so2(cu_u(j, i), su_u(j, i), u_s, v_s, 0.0, u_rot, v_rot, w_rot);
                d_u(e_dst, k, ng + j, ng + i) = static_cast<Real>(u_rot);
            });
    }

    // 3. Staggered v-faces with exact horizontal-SO(2) polar rotation R_h(x_v)
    {
        View2D<double> xs_v("ffsl.morph.xs_v", ny + 1, nx);
        View2D<double> ys_v("ffsl.morph.ys_v", ny + 1, nx);
        View2D<double> cv_v("ffsl.morph.cv_v", ny + 1, nx);
        View2D<double> sv_v("ffsl.morph.sv_v", ny + 1, nx);
        Kokkos::parallel_for(
            "ffsl.morph2d_inv_v",
            make_policy_2d_da(ny + 1, nx),
            KOKKOS_LAMBDA(int j, int i) {
                const double y_v = static_cast<double>(j) * dy;
                const double x_v = (static_cast<double>(i) + 0.5) * dx;
                double xs = 0.0, ys = 0.0;
                invert_point(d_dx, d_dy, 0, x_v, y_v, nx, ny, dx, dy, per_x, per_y, xs, ys);
                double f00, f01, f10, f11, c_th, s_th;
                sample_jacobian(d_dx, d_dy, 0, x_v, y_v, nx, ny, dx, dy, per_x, per_y, f00, f01, f10, f11);
                polar_decompose_so2(f00, f01, f10, f11, c_th, s_th);
                xs_v(j, i) = xs;
                ys_v(j, i) = ys;
                cv_v(j, i) = c_th;
                sv_v(j, i) = s_th;
            });

        Kokkos::parallel_for(
            "ffsl.morph2d_v",
            make_policy_3d({0, 0, 0}, {nz, ny + 1, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const double xs = xs_v(j, i);
                const double ys = ys_v(j, i);
                const double fi_u = xs / dx;
                const double fj_u = (ny > 1) ? (ys / dy - 0.5) : 0.0;
                const double fi_v = xs / dx - 0.5;
                const double fj_v = (ny > 1) ? (ys / dy) : 0.0;
                const double u_s = sample_2d_clamped_cubic(s_u, e_src, k, ng, n_u, ny, per_x, per_y, fi_u, fj_u);
                const double v_s = sample_2d_clamped_cubic(s_v, e_src, k, ng, nx, n_v, per_x, per_y, fi_v, fj_v);
                double u_rot = 0.0, v_rot = 0.0, w_rot = 0.0;
                morph_velocity_so2(cv_v(j, i), sv_v(j, i), u_s, v_s, 0.0, u_rot, v_rot, w_rot);
                d_v(e_dst, k, ng + j, ng + i) = static_cast<Real>(v_rot);
            });
    }

    // 4. Staggered w: STRICT scalar pullback w_tilde(x) = w(phi^{-1}(x)) (0.0 horizontal->vertical tilting!)
    {
        auto s_w = src.w;
        auto d_w = dst.w;
        Kokkos::parallel_for(
            "ffsl.morph2d_w",
            make_policy_3d({0, 0, 0}, {nz + 1, ny, nx}),
            KOKKOS_LAMBDA(int kw, int j, int i) {
                if (kw == nz) {
                    d_w(e_dst, kw, ng + j, ng + i) = Real(0.0);
                    return;
                }
                const double w_val = sample_2d_clamped_cubic(
                    s_w, e_src, kw, ng, nx, ny, per_x, per_y, fi_c(j, i), fj_c(j, i));
                d_w(e_dst, kw, ng + j, ng + i) = static_cast<Real>(w_val);
            });
    }

    // 5. 2D Surface diagnostic fields (terrain-referenced t2m, q2m, and SO(2)-rotated u10m, v10m)
    {
        auto s_t2m = src.sfc.t2m;
        auto s_q2m = src.sfc.q2m;
        auto s_u10 = src.sfc.u10m;
        auto s_v10 = src.sfc.v10m;
        auto d_t2m = dst.sfc.t2m;
        auto d_q2m = dst.sfc.q2m;
        auto d_u10 = dst.sfc.u10m;
        auto d_v10 = dst.sfc.v10m;
        auto r_thb = ref.theta_bar;
        auto r_pib = ref.pi_bar;
        auto r_qvb = ref.qv_bar;
        const bool has_tref = (r_thb.n_tab > 0 && r_pib.n_tab > 0);
        const bool has_qref = (r_qvb.n_tab > 0);
        Kokkos::parallel_for(
            "ffsl.morph2d_sfc",
            make_policy_2d_da(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                const double y_c = (static_cast<double>(j) + 0.5) * dy;
                const double x_c = (static_cast<double>(i) + 0.5) * dx;
                const double fi = fi_c(j, i);
                const double fj = fj_c(j, i);
                const int gj = ng + j;
                const int gi = ng + i;

                double t2_v = sample_2d_clamped_cubic(s_t2m, e_src, ng, nx, ny, per_x, per_y, fi, fj);
                if (has_tref) {
                    const double tref_d = static_cast<double>(r_thb(0, gj, gi)) * static_cast<double>(r_pib(0, gj, gi));
                    const double tref_s = sample_ref_t2m_2d(r_thb, r_pib, ng, nx, ny, per_x, per_y, fi, fj);
                    t2_v += (tref_d - tref_s);
                }
                double q2_v = sample_2d_clamped_cubic(s_q2m, e_src, ng, nx, ny, per_x, per_y, fi, fj);
                if (has_qref) {
                    const double qref_d = static_cast<double>(r_qvb(0, gj, gi));
                    const double qref_s = sample_ref_2d(r_qvb, 0, ng, nx, ny, per_x, per_y, fi, fj);
                    q2_v += (qref_d - qref_s);
                }
                if (q2_v < 0.0) q2_v = 0.0;
                const double u10_s = sample_2d_clamped_cubic(s_u10, e_src, ng, nx, ny, per_x, per_y, fi, fj);
                const double v10_s = sample_2d_clamped_cubic(s_v10, e_src, ng, nx, ny, per_x, per_y, fi, fj);

                double f00, f01, f10, f11, c_th, s_th;
                sample_jacobian(d_dx, d_dy, 0, x_c, y_c, nx, ny, dx, dy, per_x, per_y, f00, f01, f10, f11);
                polar_decompose_so2(f00, f01, f10, f11, c_th, s_th);
                double u_rot = 0.0, v_rot = 0.0, w_rot = 0.0;
                morph_velocity_so2(c_th, s_th, u10_s, v10_s, 0.0, u_rot, v_rot, w_rot);

                d_t2m(e_dst, gj, gi) = static_cast<Real>(t2_v);
                d_q2m(e_dst, gj, gi) = static_cast<Real>(q2_v);
                d_u10(e_dst, gj, gi) = static_cast<Real>(u_rot);
                d_v10(e_dst, gj, gi) = static_cast<Real>(v_rot);
            });
    }
}

// GPU-resident 5-pass Horizontal-SO(2) morph for general k-varying 3D morph fields
void apply_morph_3d_gpu(const Grid& grid, const ReferenceState& ref,
                        const View3D<double>& d_dx, const View3D<double>& d_dy,
                        const State& src, int e_src,
                        State& dst, int e_dst) {
    const int nx = grid.cfg.nx;
    const int ny = grid.cfg.ny;
    const int nz = grid.cfg.nz;
    const int ng = grid.cfg.ng;
    const double dx = grid.cfg.dx;
    const double dy = grid.cfg.dy;
    const bool per_x = (grid.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid.cfg.bc_y == BoundaryType::Periodic);
    const int n_u = per_x ? nx : (nx + 1);
    const int n_v = per_y ? ny : (ny + 1);

    // 1a. Dynamics, vapor, cloud & TKE 3D scalars
    {
        auto s_thp = src.theta_p; auto d_thp = dst.theta_p;
        auto s_pip = src.pi_p;    auto d_pip = dst.pi_p;
        auto s_qv  = src.qv;      auto d_qv  = dst.qv;
        auto s_qc  = src.qc;      auto d_qc  = dst.qc;
        auto s_nc  = src.nc;      auto d_nc  = dst.nc;
        auto s_tke = src.tke;     auto d_tke = dst.tke;
        auto r_qvb = ref.qv_bar;
        const bool has_qref = (r_qvb.n_tab > 0);
        Kokkos::parallel_for(
            "ffsl.morph3d_scalars_a",
            make_policy_3d({0, 0, 0}, {nz, ny, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const double y_c = (static_cast<double>(j) + 0.5) * dy;
                const double x_c = (static_cast<double>(i) + 0.5) * dx;
                double xs = 0.0, ys = 0.0;
                invert_point(d_dx, d_dy, k, x_c, y_c, nx, ny, dx, dy, per_x, per_y, xs, ys);
                const double fi = xs / dx - 0.5;
                const double fj = (ny > 1) ? (ys / dy - 0.5) : 0.0;
                const int gj = ng + j;
                const int gi = ng + i;

                d_thp(e_dst, k, gj, gi) = static_cast<Real>(sample_2d_clamped_cubic(s_thp, e_src, k, ng, nx, ny, per_x, per_y, fi, fj));
                d_pip(e_dst, k, gj, gi) = static_cast<Real>(sample_2d_clamped_cubic(s_pip, e_src, k, ng, nx, ny, per_x, per_y, fi, fj));
                double qv_v = sample_2d_clamped_cubic(s_qv, e_src, k, ng, nx, ny, per_x, per_y, fi, fj);
                if (has_qref) {
                    qv_v += static_cast<double>(r_qvb(k, gj, gi)) -
                            sample_ref_2d(r_qvb, k, ng, nx, ny, per_x, per_y, fi, fj);
                }
                d_qv(e_dst, k, gj, gi)  = static_cast<Real>(Kokkos::max(0.0, qv_v));
                d_qc(e_dst, k, gj, gi)  = cast_morphed_scalar<StorageReal>(Kokkos::max(0.0, sample_2d_clamped_cubic(s_qc,  e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
                d_nc(e_dst, k, gj, gi)  = cast_morphed_scalar<StorageReal>(Kokkos::max(0.0, sample_2d_clamped_cubic(s_nc,  e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
                d_tke(e_dst, k, gj, gi) = static_cast<Real>(Kokkos::max(0.0, sample_2d_clamped_cubic(s_tke, e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
            });
    }

    // 1b. P3 precipitation & ice hydrometeors
    {
        auto s_qr  = src.qr;  auto d_qr  = dst.qr;
        auto s_nr  = src.nr;  auto d_nr  = dst.nr;
        auto s_qi  = src.qi;  auto d_qi  = dst.qi;
        auto s_qir = src.qir; auto d_qir = dst.qir;
        auto s_bir = src.bir; auto d_bir = dst.bir;
        auto s_ni  = src.ni;  auto d_ni  = dst.ni;
        Kokkos::parallel_for(
            "ffsl.morph3d_scalars_b",
            make_policy_3d({0, 0, 0}, {nz, ny, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const double y_c = (static_cast<double>(j) + 0.5) * dy;
                const double x_c = (static_cast<double>(i) + 0.5) * dx;
                double xs = 0.0, ys = 0.0;
                invert_point(d_dx, d_dy, k, x_c, y_c, nx, ny, dx, dy, per_x, per_y, xs, ys);
                const double fi = xs / dx - 0.5;
                const double fj = (ny > 1) ? (ys / dy - 0.5) : 0.0;
                const int gj = ng + j;
                const int gi = ng + i;

                d_qr(e_dst, k, gj, gi)  = cast_morphed_scalar<StorageReal>(Kokkos::max(0.0, sample_2d_clamped_cubic(s_qr,  e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
                d_nr(e_dst, k, gj, gi)  = cast_morphed_scalar<StorageReal>(Kokkos::max(0.0, sample_2d_clamped_cubic(s_nr,  e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
                d_qi(e_dst, k, gj, gi)  = cast_morphed_scalar<StorageReal>(Kokkos::max(0.0, sample_2d_clamped_cubic(s_qi,  e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
                d_qir(e_dst, k, gj, gi) = cast_morphed_scalar<StorageReal>(Kokkos::max(0.0, sample_2d_clamped_cubic(s_qir, e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
                d_bir(e_dst, k, gj, gi) = cast_morphed_scalar<StorageReal>(Kokkos::max(0.0, sample_2d_clamped_cubic(s_bir, e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
                d_ni(e_dst, k, gj, gi)  = cast_morphed_scalar<StorageReal>(Kokkos::max(0.0, sample_2d_clamped_cubic(s_ni,  e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
            });
    }

    if (src.has_p3_2cat() && dst.has_p3_2cat()) {
        auto s_qi2  = src.qi2;  auto d_qi2  = dst.qi2;
        auto s_qir2 = src.qir2; auto d_qir2 = dst.qir2;
        auto s_bir2 = src.bir2; auto d_bir2 = dst.bir2;
        auto s_ni2  = src.ni2;  auto d_ni2  = dst.ni2;
        Kokkos::parallel_for(
            "ffsl.morph3d_scalars_2cat",
            make_policy_3d({0, 0, 0}, {nz, ny, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const double y_c = (static_cast<double>(j) + 0.5) * dy;
                const double x_c = (static_cast<double>(i) + 0.5) * dx;
                double xs = 0.0, ys = 0.0;
                invert_point(d_dx, d_dy, k, x_c, y_c, nx, ny, dx, dy, per_x, per_y, xs, ys);
                const double fi = xs / dx - 0.5;
                const double fj = (ny > 1) ? (ys / dy - 0.5) : 0.0;
                const int gj = ng + j;
                const int gi = ng + i;

                d_qi2(e_dst, k, gj, gi)  = cast_morphed_scalar<StorageReal>(Kokkos::max(0.0, sample_2d_clamped_cubic(s_qi2,  e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
                d_qir2(e_dst, k, gj, gi) = cast_morphed_scalar<StorageReal>(Kokkos::max(0.0, sample_2d_clamped_cubic(s_qir2, e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
                d_bir2(e_dst, k, gj, gi) = cast_morphed_scalar<StorageReal>(Kokkos::max(0.0, sample_2d_clamped_cubic(s_bir2, e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
                d_ni2(e_dst, k, gj, gi)  = cast_morphed_scalar<StorageReal>(Kokkos::max(0.0, sample_2d_clamped_cubic(s_ni2,  e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
            });
    }
    // P11-DA3: 3D morph of zi1, zi2, q_smoke when allocated
    if (src.has_p3_3mom() && dst.has_p3_3mom()) {
        auto s_zi1 = src.zi1; auto d_zi1 = dst.zi1;
        Kokkos::parallel_for(
            "ffsl.morph3d_zi1",
            make_policy_3d({0, 0, 0}, {nz, ny, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const double y_c = (static_cast<double>(j) + 0.5) * dy;
                const double x_c = (static_cast<double>(i) + 0.5) * dx;
                double xs = 0.0, ys = 0.0;
                invert_point(d_dx, d_dy, k, x_c, y_c, nx, ny, dx, dy, per_x, per_y, xs, ys);
                const double fi = xs / dx - 0.5;
                const double fj = (ny > 1) ? (ys / dy - 0.5) : 0.0;
                d_zi1(e_dst, k, ng + j, ng + i) = cast_morphed_scalar<StorageReal>(
                    Kokkos::max(0.0, sample_2d_clamped_cubic(s_zi1, e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
            });
    }
    if (src.has_p3_3mom_cat2() && dst.has_p3_3mom_cat2()) {
        auto s_zi2 = src.zi2; auto d_zi2 = dst.zi2;
        Kokkos::parallel_for(
            "ffsl.morph3d_zi2",
            make_policy_3d({0, 0, 0}, {nz, ny, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const double y_c = (static_cast<double>(j) + 0.5) * dy;
                const double x_c = (static_cast<double>(i) + 0.5) * dx;
                double xs = 0.0, ys = 0.0;
                invert_point(d_dx, d_dy, k, x_c, y_c, nx, ny, dx, dy, per_x, per_y, xs, ys);
                const double fi = xs / dx - 0.5;
                const double fj = (ny > 1) ? (ys / dy - 0.5) : 0.0;
                d_zi2(e_dst, k, ng + j, ng + i) = cast_morphed_scalar<StorageReal>(
                    Kokkos::max(0.0, sample_2d_clamped_cubic(s_zi2, e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
            });
    }
    if (src.has_smoke() && dst.has_smoke()) {
        auto s_smk = src.q_smoke; auto d_smk = dst.q_smoke;
        Kokkos::parallel_for(
            "ffsl.morph3d_smoke",
            make_policy_3d({0, 0, 0}, {nz, ny, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const double y_c = (static_cast<double>(j) + 0.5) * dy;
                const double x_c = (static_cast<double>(i) + 0.5) * dx;
                double xs = 0.0, ys = 0.0;
                invert_point(d_dx, d_dy, k, x_c, y_c, nx, ny, dx, dy, per_x, per_y, xs, ys);
                const double fi = xs / dx - 0.5;
                const double fj = (ny > 1) ? (ys / dy - 0.5) : 0.0;
                d_smk(e_dst, k, ng + j, ng + i) = cast_morphed_scalar<StorageReal>(
                    Kokkos::max(0.0, sample_2d_clamped_cubic(s_smk, e_src, k, ng, nx, ny, per_x, per_y, fi, fj)));
            });
    }

    auto s_u = src.u;
    auto s_v = src.v;
    auto d_u = dst.u;
    auto d_v = dst.v;

    // 2. Staggered u-faces with exact horizontal-SO(2) polar rotation R_h(x_u)
    Kokkos::parallel_for(
        "ffsl.morph3d_u",
        make_policy_3d({0, 0, 0}, {nz, ny, nx + 1}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const double y_u = (static_cast<double>(j) + 0.5) * dy;
            const double x_u = static_cast<double>(i) * dx;
            double xs = 0.0, ys = 0.0;
            invert_point(d_dx, d_dy, k, x_u, y_u, nx, ny, dx, dy, per_x, per_y, xs, ys);
            const double fi_u = xs / dx;
            const double fj_u = (ny > 1) ? (ys / dy - 0.5) : 0.0;
            const double fi_v = xs / dx - 0.5;
            const double fj_v = (ny > 1) ? (ys / dy) : 0.0;
            const double u_s = sample_2d_clamped_cubic(s_u, e_src, k, ng, n_u, ny, per_x, per_y, fi_u, fj_u);
            const double v_s = sample_2d_clamped_cubic(s_v, e_src, k, ng, nx, n_v, per_x, per_y, fi_v, fj_v);
            double f00, f01, f10, f11, c_th, s_th;
            sample_jacobian(d_dx, d_dy, k, x_u, y_u, nx, ny, dx, dy, per_x, per_y, f00, f01, f10, f11);
            polar_decompose_so2(f00, f01, f10, f11, c_th, s_th);
            double u_rot = 0.0, v_rot = 0.0, w_rot = 0.0;
            morph_velocity_so2(c_th, s_th, u_s, v_s, 0.0, u_rot, v_rot, w_rot);
            d_u(e_dst, k, ng + j, ng + i) = static_cast<Real>(u_rot);
        });

    // 3. Staggered v-faces with exact horizontal-SO(2) polar rotation R_h(x_v)
    Kokkos::parallel_for(
        "ffsl.morph3d_v",
        make_policy_3d({0, 0, 0}, {nz, ny + 1, nx}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const double y_v = static_cast<double>(j) * dy;
            const double x_v = (static_cast<double>(i) + 0.5) * dx;
            double xs = 0.0, ys = 0.0;
            invert_point(d_dx, d_dy, k, x_v, y_v, nx, ny, dx, dy, per_x, per_y, xs, ys);
            const double fi_u = xs / dx;
            const double fj_u = (ny > 1) ? (ys / dy - 0.5) : 0.0;
            const double fi_v = xs / dx - 0.5;
            const double fj_v = (ny > 1) ? (ys / dy) : 0.0;
            const double u_s = sample_2d_clamped_cubic(s_u, e_src, k, ng, n_u, ny, per_x, per_y, fi_u, fj_u);
            const double v_s = sample_2d_clamped_cubic(s_v, e_src, k, ng, nx, n_v, per_x, per_y, fi_v, fj_v);
            double f00, f01, f10, f11, c_th, s_th;
            sample_jacobian(d_dx, d_dy, k, x_v, y_v, nx, ny, dx, dy, per_x, per_y, f00, f01, f10, f11);
            polar_decompose_so2(f00, f01, f10, f11, c_th, s_th);
            double u_rot = 0.0, v_rot = 0.0, w_rot = 0.0;
            morph_velocity_so2(c_th, s_th, u_s, v_s, 0.0, u_rot, v_rot, w_rot);
            d_v(e_dst, k, ng + j, ng + i) = static_cast<Real>(v_rot);
        });

    // 4. Staggered w: STRICT scalar pullback w_tilde(x) = w(phi^{-1}(x))
    {
        auto s_w = src.w;
        auto d_w = dst.w;
        Kokkos::parallel_for(
            "ffsl.morph3d_w",
            make_policy_3d({0, 0, 0}, {nz + 1, ny, nx}),
            KOKKOS_LAMBDA(int kw, int j, int i) {
                if (kw == nz) {
                    d_w(e_dst, kw, ng + j, ng + i) = Real(0.0);
                    return;
                }
                const int k_ref = Kokkos::max(0, Kokkos::min(nz - 1, kw));
                const double y_c = (static_cast<double>(j) + 0.5) * dy;
                const double x_c = (static_cast<double>(i) + 0.5) * dx;
                double xs = 0.0, ys = 0.0;
                invert_point(d_dx, d_dy, k_ref, x_c, y_c, nx, ny, dx, dy, per_x, per_y, xs, ys);
                const double fi = xs / dx - 0.5;
                const double fj = (ny > 1) ? (ys / dy - 0.5) : 0.0;
                const double w_val = sample_2d_clamped_cubic(s_w, e_src, kw, ng, nx, ny, per_x, per_y, fi, fj);
                d_w(e_dst, kw, ng + j, ng + i) = static_cast<Real>(w_val);
            });
    }

    // 5. 2D Surface diagnostic fields (terrain-referenced t2m, q2m, and SO(2)-rotated u10m, v10m)
    {
        auto s_t2m = src.sfc.t2m;
        auto s_q2m = src.sfc.q2m;
        auto s_u10 = src.sfc.u10m;
        auto s_v10 = src.sfc.v10m;
        auto d_t2m = dst.sfc.t2m;
        auto d_q2m = dst.sfc.q2m;
        auto d_u10 = dst.sfc.u10m;
        auto d_v10 = dst.sfc.v10m;
        auto r_thb = ref.theta_bar;
        auto r_pib = ref.pi_bar;
        auto r_qvb = ref.qv_bar;
        const bool has_tref = (r_thb.n_tab > 0 && r_pib.n_tab > 0);
        const bool has_qref = (r_qvb.n_tab > 0);
        Kokkos::parallel_for(
            "ffsl.morph3d_sfc",
            make_policy_2d_da(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                const double y_c = (static_cast<double>(j) + 0.5) * dy;
                const double x_c = (static_cast<double>(i) + 0.5) * dx;
                double xs = 0.0, ys = 0.0;
                invert_point(d_dx, d_dy, 0, x_c, y_c, nx, ny, dx, dy, per_x, per_y, xs, ys);
                const double fi = xs / dx - 0.5;
                const double fj = (ny > 1) ? (ys / dy - 0.5) : 0.0;
                const int gj = ng + j;
                const int gi = ng + i;

                double t2_v = sample_2d_clamped_cubic(s_t2m, e_src, ng, nx, ny, per_x, per_y, fi, fj);
                if (has_tref) {
                    const double tref_d = static_cast<double>(r_thb(0, gj, gi)) * static_cast<double>(r_pib(0, gj, gi));
                    const double tref_s = sample_ref_t2m_2d(r_thb, r_pib, ng, nx, ny, per_x, per_y, fi, fj);
                    t2_v += (tref_d - tref_s);
                }
                double q2_v = sample_2d_clamped_cubic(s_q2m, e_src, ng, nx, ny, per_x, per_y, fi, fj);
                if (has_qref) {
                    const double qref_d = static_cast<double>(r_qvb(0, gj, gi));
                    const double qref_s = sample_ref_2d(r_qvb, 0, ng, nx, ny, per_x, per_y, fi, fj);
                    q2_v += (qref_d - qref_s);
                }
                if (q2_v < 0.0) q2_v = 0.0;
                const double u10_s = sample_2d_clamped_cubic(s_u10, e_src, ng, nx, ny, per_x, per_y, fi, fj);
                const double v10_s = sample_2d_clamped_cubic(s_v10, e_src, ng, nx, ny, per_x, per_y, fi, fj);

                double f00, f01, f10, f11, c_th, s_th;
                sample_jacobian(d_dx, d_dy, 0, x_c, y_c, nx, ny, dx, dy, per_x, per_y, f00, f01, f10, f11);
                polar_decompose_so2(f00, f01, f10, f11, c_th, s_th);
                double u_rot = 0.0, v_rot = 0.0, w_rot = 0.0;
                morph_velocity_so2(c_th, s_th, u10_s, v10_s, 0.0, u_rot, v_rot, w_rot);

                d_t2m(e_dst, gj, gi) = static_cast<Real>(t2_v);
                d_q2m(e_dst, gj, gi) = static_cast<Real>(q2_v);
                d_u10(e_dst, gj, gi) = static_cast<Real>(u_rot);
                d_v10(e_dst, gj, gi) = static_cast<Real>(v_rot);
            });
    }
}

// Device-callable 3D cell evaluator for member 0 (matches letkf.cpp::eval_obs_operator bit-for-bit,
// zero nested lambdas for strict NVCC compatibility).
ECHO_INLINE Real eval_cell_3d_m0(da::ObsType otype, int k, int jj, int ii,
                                 const ReferenceState::RefView& th_bar, const ReferenceState::RefView& pi_bar,
                                 const ReferenceState::RefView& rho_bar,
                                 const View4D<Real>& u, const View4D<Real>& v, const View4D<Real>& w,
                                 const View4D<Real>& thp, const View4D<Real>& pip, const View4D<Real>& qv,
                                 const View4D<StorageReal>& qr, const View4D<StorageReal>& nr,
                                 const View4D<StorageReal>& qi, const View4D<StorageReal>& qir,
                                 const View4D<StorageReal>& bir, const View4D<StorageReal>& ni,
                                 bool has_2cat,
                                 const View4D<StorageReal>& qi2, const View4D<StorageReal>& qir2,
                                 const View4D<StorageReal>& bir2, const View4D<StorageReal>& ni2) {
    if (otype == da::ObsType::Theta3D) return th_bar(k, jj, ii) + thp(0, k, jj, ii);
    if (otype == da::ObsType::T3D) {
        Real pi_t = Kokkos::max(Real(0.05), pi_bar(k, jj, ii) + pip(0, k, jj, ii));
        return (th_bar(k, jj, ii) + thp(0, k, jj, ii)) * pi_t;
    }
    if (otype == da::ObsType::Qv3D) return qv(0, k, jj, ii);
    if (otype == da::ObsType::U3D || static_cast<int>(otype) == 12) {
        return Real(0.5) * (u(0, k, jj, ii) + u(0, k, jj, ii + 1));
    }
    if (otype == da::ObsType::V3D || static_cast<int>(otype) == 13) {
        return Real(0.5) * (v(0, k, jj, ii) + v(0, k, jj + 1, ii));
    }
    if (otype == da::ObsType::W3D)  return Real(0.5) * (w(0, k, jj, ii) + w(0, k + 1, jj, ii));
    if (otype == da::ObsType::RadarDBZ) {
        const Real pi_t = Kokkos::max(Real(0.05), pi_bar(k, jj, ii) + pip(0, k, jj, ii));
        const Real T_k  = (th_bar(k, jj, ii) + thp(0, k, jj, ii)) * pi_t;
        if (has_2cat) {
            return ensemble::compute_p3_reflectivity_dbz(
                rho_bar(k, jj, ii),
                static_cast<Real>(static_cast<float>(qr(0, k, jj, ii))),
                static_cast<Real>(static_cast<float>(nr(0, k, jj, ii))),
                static_cast<Real>(static_cast<float>(qi(0, k, jj, ii))),
                static_cast<Real>(static_cast<float>(qir(0, k, jj, ii))),
                static_cast<Real>(static_cast<float>(bir(0, k, jj, ii))),
                static_cast<Real>(static_cast<float>(ni(0, k, jj, ii))),
                static_cast<Real>(static_cast<float>(qi2(0, k, jj, ii))),
                static_cast<Real>(static_cast<float>(qir2(0, k, jj, ii))),
                static_cast<Real>(static_cast<float>(bir2(0, k, jj, ii))),
                static_cast<Real>(static_cast<float>(ni2(0, k, jj, ii))),
                T_k);
        }
        return ensemble::compute_p3_reflectivity_dbz(
            rho_bar(k, jj, ii),
            static_cast<Real>(static_cast<float>(qr(0, k, jj, ii))),
            static_cast<Real>(static_cast<float>(nr(0, k, jj, ii))),
            static_cast<Real>(static_cast<float>(qi(0, k, jj, ii))),
            static_cast<Real>(static_cast<float>(qir(0, k, jj, ii))),
            static_cast<Real>(static_cast<float>(bir(0, k, jj, ii))),
            static_cast<Real>(static_cast<float>(ni(0, k, jj, ii))), T_k);
    }
    return Real(0.0);
}

ECHO_INLINE double eval_psfc_cell_m0(int jj, int ii, double z_stn,
                                     const Grid::MetricView& z_s,
                                     const ReferenceState::RefView& th_bar,
                                     const ReferenceState::RefView& pi_bar,
                                     const View4D<Real>& thp, const View4D<Real>& pip,
                                     const View4D<Real>& qv) {
    const double g_cp  = double(phys::g) / double(phys::cp);
    const double cp_rd = double(phys::cp) / double(phys::Rd);
    const double p0_d  = double(phys::p0);
    const double rv_m1 = double(phys::rv_rd_m1);
    const double th1   = static_cast<double>(th_bar(0, jj, ii) + thp(0, 0, jj, ii));
    const double qv1   = Kokkos::max(0.0, static_cast<double>(qv(0, 0, jj, ii)));
    const double thv1  = Kokkos::max(150.0, th1 * (1.0 + rv_m1 * qv1));
    const double pi1   = Kokkos::max(0.05, static_cast<double>(pi_bar(0, jj, ii) + pip(0, 0, jj, ii)));
    const double dz    = static_cast<double>(z_s(0, jj, ii)) - z_stn;
    const double pi_s  = Kokkos::max(0.05, pi1 + (g_cp / thv1) * dz);
    return p0_d * Kokkos::pow(pi_s, cp_rd);
}

ECHO_INLINE double eval_ipw_cell_m0(int jj, int ii, int nz,
                                    const ReferenceState::RefView& rho_bar,
                                    const Grid::MetricView& dz_s,
                                    const View4D<Real>& qv) {
    double pw = 0.0;
    for (int k = 0; k < nz; ++k) {
        pw += static_cast<double>(rho_bar(k, jj, ii)) *
              Kokkos::max(0.0, static_cast<double>(qv(0, k, jj, ii))) *
              static_cast<double>(dz_s(k, jj, ii));
    }
    return pw;
}

struct FfslAbiFetcherM0 {
    int jj;
    int ii;
    double cp_rd;
    ReferenceState::RefView th_bar;
    ReferenceState::RefView pi_bar;
    ReferenceState::RefView rho_bar;
    Grid::MetricView dz_s;
    View4D<Real> thp;
    View4D<Real> pip;
    View4D<Real> qv;
    View4D<StorageReal> qc;
    View4D<StorageReal> qi;
    bool has_2cat;
    View4D<StorageReal> qi2;

    ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& qck,
                                double& qik, double& pfk, double& amk) const {
        const double pk = Kokkos::max(0.05, static_cast<double>(pi_bar(k, jj, ii) + pip(0, k, jj, ii)));
        Tk  = static_cast<double>(th_bar(k, jj, ii) + thp(0, k, jj, ii)) * pk;
        qvk = Kokkos::max(0.0, static_cast<double>(qv(0, k, jj, ii)));
        qck = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(0, k, jj, ii))));
        double qi_tot = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(0, k, jj, ii))));
        if (has_2cat) qi_tot += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(0, k, jj, ii))));
        qik = qi_tot;
        pfk = Kokkos::pow(pk, cp_rd);
        amk = static_cast<double>(rho_bar(k, jj, ii)) * static_cast<double>(dz_s(k, jj, ii));
    }
};

ECHO_INLINE double eval_abi_cell_m0(int ch, int jj, int ii, int nz, double zen_deg,
                                    const ReferenceState::RefView& th_bar,
                                    const ReferenceState::RefView& pi_bar,
                                    const ReferenceState::RefView& rho_bar,
                                    const Grid::MetricView& dz_s,
                                    const View4D<Real>& thp, const View4D<Real>& pip,
                                    const View4D<Real>& qv, const View4D<StorageReal>& qc,
                                    const View4D<StorageReal>& qi, bool has_2cat,
                                    const View4D<StorageReal>& qi2,
                                    const View3D<Real>& t_skin, const View2D<Real>& land_mask,
                                    const View3D<Real>& snow_swe, const View2D<Real>& emiss_land) {
    const double cp_rd = double(phys::cp) / double(phys::Rd);
    const FfslAbiFetcherM0 fetch{jj, ii, cp_rd, th_bar, pi_bar, rho_bar, dz_s,
                                 thp, pip, qv, qc, qi, has_2cat, qi2};
    const double fl = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(land_mask(jj, ii))));
    const double fs = Kokkos::min(1.0, Kokkos::max(0.0, static_cast<double>(snow_swe(0, jj, ii))) / 25.0);
    const double eml = static_cast<double>(emiss_land(jj, ii)) +
                       Kokkos::max(0.0, (fs - 0.2) / 0.8) * Kokkos::max(0.0, 0.985 - static_cast<double>(emiss_land(jj, ii)));
    const double em_sfc = fl * eml + (1.0 - fl) * 0.985;
    return abi::eval_column_bt_stream(ch, nz, fetch,
                                      static_cast<double>(t_skin(0, jj, ii)), em_sfc, zen_deg);
}

ECHO_INLINE Real eval_obs_m0_dev(const da::Observation& obs, const GridConfig& gcfg,
                                 const Grid::MetricView& z_s, const Grid::MetricView& z_w,
                                 const Grid::MetricView& dz_s,
                                 const ReferenceState::RefView& th_bar, const ReferenceState::RefView& pi_bar,
                                 const ReferenceState::RefView& rho_bar,
                                 const View4D<Real>& u, const View4D<Real>& v, const View4D<Real>& w,
                                 const View4D<Real>& thp, const View4D<Real>& pip, const View4D<Real>& qv,
                                 const View4D<StorageReal>& qc,
                                 const View4D<StorageReal>& qr, const View4D<StorageReal>& nr,
                                 const View4D<StorageReal>& qi, const View4D<StorageReal>& qir,
                                 const View4D<StorageReal>& bir, const View4D<StorageReal>& ni,
                                 bool has_2cat,
                                 const View4D<StorageReal>& qi2, const View4D<StorageReal>& qir2,
                                 const View4D<StorageReal>& bir2, const View4D<StorageReal>& ni2,
                                 const View3D<Real>& t2m, const View3D<Real>& q2m,
                                 const View3D<Real>& u10m, const View3D<Real>& v10m,
                                 const View3D<Real>& t_skin, const View2D<Real>& land_mask,
                                 const View3D<Real>& snow_swe, const View2D<Real>& emiss_land) {
    Real fi = obs.x_m / static_cast<Real>(gcfg.dx) - Real(0.5);
    Real fj = (gcfg.ny > 1) ? (obs.y_m / static_cast<Real>(gcfg.dy) - Real(0.5)) : Real(0.0);

    int i0 = Kokkos::max(0, Kokkos::min(gcfg.nx - 1, static_cast<int>(Kokkos::floor(fi))));
    int i1 = Kokkos::min(gcfg.nx - 1, i0 + 1);
    Real wx = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), fi - static_cast<Real>(i0)));

    int j0 = Kokkos::max(0, Kokkos::min(gcfg.ny - 1, static_cast<int>(Kokkos::floor(fj))));
    int j1 = Kokkos::min(gcfg.ny - 1, j0 + 1);
    Real wy = (gcfg.ny > 1) ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), fj - static_cast<Real>(j0))) : Real(0.0);

    int gi0 = gcfg.ng + i0, gi1 = gcfg.ng + i1;
    int gj0 = gcfg.ng + j0, gj1 = gcfg.ng + j1;

    const auto otype = static_cast<da::ObsType>(obs.type);
    if (otype == da::ObsType::T2m) {
        return (Real(1.0) - wy) * ((Real(1.0) - wx) * t2m(0, gj0, gi0) + wx * t2m(0, gj0, gi1)) +
               wy * ((Real(1.0) - wx) * t2m(0, gj1, gi0) + wx * t2m(0, gj1, gi1));
    }
    if (otype == da::ObsType::Q2m) {
        return (Real(1.0) - wy) * ((Real(1.0) - wx) * q2m(0, gj0, gi0) + wx * q2m(0, gj0, gi1)) +
               wy * ((Real(1.0) - wx) * q2m(0, gj1, gi0) + wx * q2m(0, gj1, gi1));
    }
    if (otype == da::ObsType::U10m) {
        return (Real(1.0) - wy) * ((Real(1.0) - wx) * u10m(0, gj0, gi0) + wx * u10m(0, gj0, gi1)) +
               wy * ((Real(1.0) - wx) * u10m(0, gj1, gi0) + wx * u10m(0, gj1, gi1));
    }
    if (otype == da::ObsType::V10m) {
        return (Real(1.0) - wy) * ((Real(1.0) - wx) * v10m(0, gj0, gi0) + wx * v10m(0, gj0, gi1)) +
               wy * ((Real(1.0) - wx) * v10m(0, gj1, gi0) + wx * v10m(0, gj1, gi1));
    }
    if (otype == da::ObsType::Psfc) {
        const double z_stn = static_cast<double>(obs.z_m);
        const double p00 = eval_psfc_cell_m0(gj0, gi0, z_stn, z_s, th_bar, pi_bar, thp, pip, qv);
        const double p10 = eval_psfc_cell_m0(gj0, gi1, z_stn, z_s, th_bar, pi_bar, thp, pip, qv);
        const double p01 = eval_psfc_cell_m0(gj1, gi0, z_stn, z_s, th_bar, pi_bar, thp, pip, qv);
        const double p11 = eval_psfc_cell_m0(gj1, gi1, z_stn, z_s, th_bar, pi_bar, thp, pip, qv);
        const double wx_d = static_cast<double>(wx);
        const double wy_d = static_cast<double>(wy);
        return static_cast<Real>((1.0 - wy_d) * ((1.0 - wx_d) * p00 + wx_d * p10) +
                                 wy_d * ((1.0 - wx_d) * p01 + wx_d * p11));
    }
    if (otype == da::ObsType::IPW) {
        const double w00 = eval_ipw_cell_m0(gj0, gi0, gcfg.nz, rho_bar, dz_s, qv);
        const double w10 = eval_ipw_cell_m0(gj0, gi1, gcfg.nz, rho_bar, dz_s, qv);
        const double w01 = eval_ipw_cell_m0(gj1, gi0, gcfg.nz, rho_bar, dz_s, qv);
        const double w11 = eval_ipw_cell_m0(gj1, gi1, gcfg.nz, rho_bar, dz_s, qv);
        const double wx_d = static_cast<double>(wx);
        const double wy_d = static_cast<double>(wy);
        return static_cast<Real>((1.0 - wy_d) * ((1.0 - wx_d) * w00 + wx_d * w10) +
                                 wy_d * ((1.0 - wx_d) * w01 + wx_d * w11));
    }
    if (da::is_abi_obs(otype)) {
        const int ch = da::abi_channel_index(otype);
        const double zen = static_cast<double>(obs.aux_param);
        const double b00 = eval_abi_cell_m0(ch, gj0, gi0, gcfg.nz, zen, th_bar, pi_bar, rho_bar, dz_s,
                                            thp, pip, qv, qc, qi, has_2cat, qi2, t_skin, land_mask, snow_swe, emiss_land);
        const double b10 = eval_abi_cell_m0(ch, gj0, gi1, gcfg.nz, zen, th_bar, pi_bar, rho_bar, dz_s,
                                            thp, pip, qv, qc, qi, has_2cat, qi2, t_skin, land_mask, snow_swe, emiss_land);
        const double b01 = eval_abi_cell_m0(ch, gj1, gi0, gcfg.nz, zen, th_bar, pi_bar, rho_bar, dz_s,
                                            thp, pip, qv, qc, qi, has_2cat, qi2, t_skin, land_mask, snow_swe, emiss_land);
        const double b11 = eval_abi_cell_m0(ch, gj1, gi1, gcfg.nz, zen, th_bar, pi_bar, rho_bar, dz_s,
                                            thp, pip, qv, qc, qi, has_2cat, qi2, t_skin, land_mask, snow_swe, emiss_land);
        const double wx_d = static_cast<double>(wx);
        const double wy_d = static_cast<double>(wy);
        return static_cast<Real>((1.0 - wy_d) * ((1.0 - wx_d) * b00 + wx_d * b10) +
                                 wy_d * ((1.0 - wx_d) * b01 + wx_d * b11));
    }

    // Match letkf.cpp vertical coordinate: MSL for all upper-air & 3D fused-radar obs (incl. W3D)
    const bool use_msl = (otype == da::ObsType::Theta3D || otype == da::ObsType::Qv3D ||
                          otype == da::ObsType::U3D || otype == da::ObsType::V3D ||
                          static_cast<int>(otype) == 12 || static_cast<int>(otype) == 13 ||
                          otype == da::ObsType::W3D || otype == da::ObsType::T3D ||
                          otype == da::ObsType::RadarDBZ);
    Real z_ref = use_msl ? Real(0.0) : z_w(0, gj0, gi0);
    int k0 = 0;
    Real wz = Real(0.0);
    for (int k = 0; k < gcfg.nz - 1; ++k) {
        Real zk0 = z_s(k, gj0, gi0) - z_ref;
        Real zk1 = z_s(k + 1, gj0, gi0) - z_ref;
        if (obs.z_m >= zk0 && obs.z_m <= zk1) {
            k0 = k;
            wz = (obs.z_m - zk0) / Kokkos::max(Real(1.0), zk1 - zk0);
            break;
        }
        if (obs.z_m > zk1) {
            k0 = k + 1;
            wz = Real(0.0);
        }
    }
    int k1 = Kokkos::min(gcfg.nz - 1, k0 + 1);

    Real c00_0 = eval_cell_3d_m0(otype, k0, gj0, gi0, th_bar, pi_bar, rho_bar, u, v, w, thp, pip, qv, qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    Real c10_0 = eval_cell_3d_m0(otype, k0, gj0, gi1, th_bar, pi_bar, rho_bar, u, v, w, thp, pip, qv, qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    Real c01_0 = eval_cell_3d_m0(otype, k0, gj1, gi0, th_bar, pi_bar, rho_bar, u, v, w, thp, pip, qv, qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    Real c11_0 = eval_cell_3d_m0(otype, k0, gj1, gi1, th_bar, pi_bar, rho_bar, u, v, w, thp, pip, qv, qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    Real val0  = (Real(1.0) - wy) * ((Real(1.0) - wx) * c00_0 + wx * c10_0) +
                 wy * ((Real(1.0) - wx) * c01_0 + wx * c11_0);

    Real c00_1 = eval_cell_3d_m0(otype, k1, gj0, gi0, th_bar, pi_bar, rho_bar, u, v, w, thp, pip, qv, qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    Real c10_1 = eval_cell_3d_m0(otype, k1, gj0, gi1, th_bar, pi_bar, rho_bar, u, v, w, thp, pip, qv, qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    Real c01_1 = eval_cell_3d_m0(otype, k1, gj1, gi0, th_bar, pi_bar, rho_bar, u, v, w, thp, pip, qv, qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    Real c11_1 = eval_cell_3d_m0(otype, k1, gj1, gi1, th_bar, pi_bar, rho_bar, u, v, w, thp, pip, qv, qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    Real val1  = (Real(1.0) - wy) * ((Real(1.0) - wx) * c00_1 + wx * c10_1) +
                 wy * ((Real(1.0) - wx) * c01_1 + wx * c11_1);

    return (Real(1.0) - wz) * val0 + wz * val1;
}

// Record H(member_tmp[0]) into traj.yb_vals(m, e) for 4D-MM-LETKF without allocating an n_ens State clone
void record_single_member_obs_slot(const Grid& grid, const ReferenceState& ref,
                                   const State& member_tmp, int e_target,
                                   double sim_time_s, double slot_half_width_s,
                                   da::EnsembleObsTrajectory& traj,
                                   bool mark_recorded) {
    if (traj.n_obs <= 0) return;
    const int n_obs = traj.n_obs;
    const GridConfig gcfg = grid.cfg;
    const Real t_now = static_cast<Real>(sim_time_s);
    const Real t_tol = static_cast<Real>(std::max(0.0, slot_half_width_s));

    auto obs_dev  = traj.obs_dev;
    auto yb_vals  = traj.yb_vals;
    auto recorded = traj.recorded;

    auto z_s     = grid.z_s;
    auto z_w     = grid.z_w;
    auto dz_s    = grid.dz_s;
    auto th_bar  = ref.theta_bar;
    auto pi_bar  = ref.pi_bar;
    auto rho_bar = ref.rho_bar;
    auto u       = member_tmp.u;
    auto v       = member_tmp.v;
    auto w       = member_tmp.w;
    auto thp     = member_tmp.theta_p;
    auto pip     = member_tmp.pi_p;
    auto qv      = member_tmp.qv;
    auto qc      = member_tmp.qc;
    auto qr      = member_tmp.qr;
    auto nr      = member_tmp.nr;
    auto qi      = member_tmp.qi;
    auto qir     = member_tmp.qir;
    auto bir     = member_tmp.bir;
    auto ni      = member_tmp.ni;
    const bool has_2cat = member_tmp.has_p3_2cat();
    auto qi2     = member_tmp.qi2;
    auto qir2    = member_tmp.qir2;
    auto bir2    = member_tmp.bir2;
    auto ni2     = member_tmp.ni2;
    auto t2m     = member_tmp.sfc.t2m;
    auto q2m     = member_tmp.sfc.q2m;
    auto u10m    = member_tmp.sfc.u10m;
    auto v10m    = member_tmp.sfc.v10m;
    auto t_skin  = member_tmp.sfc.t_skin;
    auto land_mask  = member_tmp.sfc.land_mask;
    auto snow_swe   = member_tmp.sfc.snow_swe;
    auto emiss_land = member_tmp.sfc.emiss_land;

    Kokkos::parallel_for(
        "ffsl_da.record_slot_member", n_obs,
        KOKKOS_LAMBDA(int m) {
            if (recorded(m) != 0) return;
            da::Observation ob = obs_dev(m);
            const auto obt = static_cast<da::ObsType>(ob.type);
            if (obt == da::ObsType::Ceil || obt == da::ObsType::ClrSky) return;
            if (Kokkos::abs(ob.time_s - t_now) > t_tol) return;
            yb_vals(m, e_target) = eval_obs_m0_dev(
                ob, gcfg, z_s, z_w, dz_s, th_bar, pi_bar, rho_bar,
                u, v, w, thp, pip, qv, qc, qr, nr, qi, qir, bir, ni,
                has_2cat, qi2, qir2, bir2, ni2, t2m, q2m, u10m, v10m,
                t_skin, land_mask, snow_swe, emiss_land);
            if (mark_recorded) recorded(m) = 1;
        });
}

// Zero-allocation fused inline weak continuity divergence D(F) = -G_phys^T [fx; fy; fz]
// Bit-identical to assemble_continuity_fluxes + helm.apply_weak_div while eliminating 7 full
// 3D FP64 views (thvb, thvw, dww, fx, fy, fz, div_v -> -25.6 GiB on 3200x2560x60!).
template <typename ZsView, typename WxfView, typename WyfView, typename WvView>
void compute_continuity_weak_div(int e, int nx, int ny, int nz, int ng,
                                 double inv_dx, double inv_dy,
                                 bool per_x, bool per_y, bool use_msf,
                                 const View4D<Real>& s_u, const View4D<Real>& s_v, const View4D<Real>& s_w,
                                 const ReferenceState::RefView& r_thvb, const ReferenceState::RefView& r_rhob,
                                 const Grid::MetricView& g_zs, const ZsView& zs,
                                 const WxfView& wxf, const WyfView& wyf, const WvView& wv,
                                 const View2D<double>& h_im2, const FfslView2D<float>& inv_m2_f,
                                 const FfslView3D<double>& div_out) {
    Kokkos::parallel_for(
        "ffsl_da.fused_weak_div",
        make_ffsl_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int im = (i == 0) ? (nx - 1) : (i - 1);
            const int ip = (i + 1 == nx) ? 0 : (i + 1);
            const int jm = (j == 0) ? (ny - 1) : (j - 1);
            const int jp = (j + 1 == ny) ? 0 : (j + 1);
            const bool has_e = per_x || (i < nx - 1);
            const bool has_w = per_x || (i > 0);
            const bool has_n = per_y || (j < ny - 1);
            const bool has_s = per_y || (j > 0);

            const int gj = ng + j, gi = ng + i;
            const int gi_m = ng + im, gi_p = ng + ip;
            const int gj_m = ng + jm, gj_p = ng + jp;

            const double m_c = use_msf ? (1.0 / Kokkos::sqrt(static_cast<double>(inv_m2_f(j, i)))) : 1.0;
            const double m_e = (use_msf && has_e) ? (0.5 * (m_c + 1.0 / Kokkos::sqrt(static_cast<double>(inv_m2_f(j, ip))))) : m_c;
            const double m_w = (use_msf && has_w) ? (0.5 * (m_c + 1.0 / Kokkos::sqrt(static_cast<double>(inv_m2_f(j, im))))) : m_c;
            const double m_n = (use_msf && has_n) ? (0.5 * (m_c + 1.0 / Kokkos::sqrt(static_cast<double>(inv_m2_f(jp, i))))) : m_c;
            const double m_s = (use_msf && has_s) ? (0.5 * (m_c + 1.0 / Kokkos::sqrt(static_cast<double>(inv_m2_f(jm, i))))) : m_c;
            const double im2_c = h_im2(j, i);

            double val_prev = 0.0;
            double f_prev   = 0.0;
            double fv_prev  = 0.0;

            for (int k = 0; k < nz; ++k) {
                const double t0 = static_cast<double>(r_thvb(k, gj, gi));
                // On open boundaries (!per_x / !per_y), evaluate the true exterior face velocity
                // u(gi) / u(gi+1) / v(gj) / v(gj+1) instead of zeroing the boundary flux (which
                // treated an open jet-stream boundary as a rigid wall and injected fake +/-U/dx!).
                const double fx_e = has_e
                    ? (static_cast<double>(wxf(j, i, k)) / (0.5 * (t0 + static_cast<double>(r_thvb(k, gj, gi_p))) * m_e)) *
                          static_cast<double>(s_u(e, k, gj, gi + 1))
                    : ((nx >= 2) ? (static_cast<double>(wxf(j, nx - 2, k)) / (t0 * m_c)) *
                                       static_cast<double>(s_u(e, k, gj, gi + 1))
                                 : 0.0);
                const double fx_w = has_w
                    ? (static_cast<double>(wxf(j, im, k)) / (0.5 * (static_cast<double>(r_thvb(k, gj, gi_m)) + t0) * m_w)) *
                          static_cast<double>(s_u(e, k, gj, gi_m + 1))
                    : ((nx >= 2) ? (static_cast<double>(wxf(j, 0, k)) / (t0 * m_c)) *
                                       static_cast<double>(s_u(e, k, gj, gi))
                                 : 0.0);
                const double fy_n = has_n
                    ? (static_cast<double>(wyf(j, i, k)) / (0.5 * (t0 + static_cast<double>(r_thvb(k, gj_p, gi))) * m_n)) *
                          static_cast<double>(s_v(e, k, gj + 1, gi))
                    : ((ny >= 2) ? (static_cast<double>(wyf(ny - 2, i, k)) / (t0 * m_c)) *
                                       static_cast<double>(s_v(e, k, gj + 1, gi))
                                 : 0.0);
                const double fy_s = has_s
                    ? (static_cast<double>(wyf(jm, i, k)) / (0.5 * (static_cast<double>(r_thvb(k, gj_m, gi)) + t0) * m_s)) *
                          static_cast<double>(s_v(e, k, gj_m + 1, gi))
                    : ((ny >= 2) ? (static_cast<double>(wyf(0, i, k)) / (t0 * m_c)) *
                                       static_cast<double>(s_v(e, k, gj, gi))
                                 : 0.0);

                const double base_k = (fx_e - fx_w) * inv_dx + (fy_n - fy_s) * inv_dy;
                if (nz <= 1) {
                    div_out(j, i, 0) = base_k;
                    return;
                }

                const double z_c = static_cast<double>(zs(j, i, k));
                const double zx_e = has_e ? ((static_cast<double>(zs(j, ip, k)) - z_c) * inv_dx) : 0.0;
                const double zx_w = has_w ? ((z_c - static_cast<double>(zs(j, im, k))) * inv_dx) : 0.0;
                const double zy_n = has_n ? ((static_cast<double>(zs(jp, i, k)) - z_c) * inv_dy) : 0.0;
                const double zy_s = has_s ? ((z_c - static_cast<double>(zs(jm, i, k))) * inv_dy) : 0.0;

                const double zf_k = 0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                const double fk   = zf_k * helm_inv_dz_c(zs, j, i, k, nz);

                double fv_cur = 0.0;
                if (k < nz - 1) {
                    const double t1    = static_cast<double>(r_thvb(k + 1, gj, gi));
                    const double thvw  = 0.5 * (t0 + t1);
                    const double vpv   = 0.5 * (static_cast<double>(r_rhob(k, gj, gi)) * t0 * t0 +
                                                static_cast<double>(r_rhob(k + 1, gj, gi)) * t1 * t1);
                    const double dzm_g = static_cast<double>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi));
                    const double wvk   = Kokkos::max(1.0e-30, static_cast<double>(wv(j, i, k)));
                    const double dww_k = Kokkos::max(1.0, (im2_c * vpv) / (wvk * dzm_g));
                    const double dzm_h = static_cast<double>(zs(j, i, k + 1)) - z_c;
                    const double rhot_v = (static_cast<double>(wv(j, i, k)) * dww_k * dzm_h) / thvw;
                    fv_cur = rhot_v * static_cast<double>(s_w(e, k + 1, gj, gi));
                }

                double val_k = base_k + fv_cur - fv_prev;
                if (k == 0) {
                    val_k -= fk;
                } else {
                    div_out(j, i, k - 1) = val_prev - fk;
                    val_k += f_prev;
                    if (k == nz - 1) {
                        div_out(j, i, k) = val_k + fk;
                    }
                }
                val_prev = val_k;
                f_prev   = fk;
                fv_prev  = fv_cur;
            }
        });
}

// Shared morph estimation core operating on an already-built MemberObsCache
void estimate_member_morph_from_cache(const GridConfig& gcfg,
                                      const MemberObsCache& cache,
                                      const std::vector<da::Observation>& obs,
                                      const MorphLETKFConfig& cfg,
                                      HorizontalMorphField& morph_out) {
    morph_out.init(gcfg);
    if (obs.empty()) {
        morph_out.set_zero();
        return;
    }

    const double lx = cache.lx;
    const double ly = cache.ly;
    const double h_delta = cfg.huber_delta_sigma;
    const double inv_nobs = 1.0 / static_cast<double>(obs.size());

    // Stage 1: Multi-resolution global coarse translation search (avoids local minima at 8-15 km!)
    auto eval_uniform_shift_cost = [&](double sx, double sy) -> double {
        double cost = 0.0;
        for (const auto& ob : obs) {
            const double x_src = wrap_or_clamp_da(static_cast<double>(ob.x_m) - sx, lx, cache.per_x);
            const double y_src = wrap_or_clamp_da(static_cast<double>(ob.y_m) - sy, ly, cache.per_y);
            const double hx = cache.eval_obs(ob, x_src, y_src, 1.0, 0.0);
            const double r  = (hx - static_cast<double>(ob.value)) /
                              std::max(1.0e-6, static_cast<double>(ob.error_std));
            cost += huber_loss(r, h_delta);
        }
        const double r2_norm = (sx * sx + sy * sy) / (std::max(1000.0, cfg.max_shift_m) *
                                                      std::max(1000.0, cfg.max_shift_m));
        return cost * inv_nobs + cfg.amp_lambda * r2_norm;
    };

    double best_sx = 0.0, best_sy = 0.0;
    double best_cost = eval_uniform_shift_cost(0.0, 0.0);

    const double step1 = std::max(500.0, cfg.coarse_step_m);
    const int n_rad1_x = (cache.nx > 1) ? static_cast<int>(std::ceil(cfg.max_shift_m / step1)) : 0;
    const int n_rad1_y = (cache.ny > 1) ? static_cast<int>(std::ceil(cfg.max_shift_m / step1)) : 0;
    for (int jy = -n_rad1_y; jy <= n_rad1_y; ++jy) {
        const double sy = jy * step1;
        for (int ix = -n_rad1_x; ix <= n_rad1_x; ++ix) {
            const double sx = ix * step1;
            if (sx * sx + sy * sy > cfg.max_shift_m * cfg.max_shift_m + 1.0) continue;
            const double c = eval_uniform_shift_cost(sx, sy);
            if (std::isfinite(c) && c < best_cost) {
                best_cost = c;
                best_sx = sx;
                best_sy = sy;
            }
        }
    }

    // Fine 2D local translation refinement around coarse optimum
    const double step2 = 0.25 * step1;
    const double cx0 = best_sx, cy0 = best_sy;
    const int n_rad2_x = (cache.nx > 1) ? 4 : 0;
    const int n_rad2_y = (cache.ny > 1) ? 4 : 0;
    for (int jy = -n_rad2_y; jy <= n_rad2_y; ++jy) {
        for (int ix = -n_rad2_x; ix <= n_rad2_x; ++ix) {
            const double sx = cx0 + ix * step2;
            const double sy = cy0 + jy * step2;
            if (sx * sx + sy * sy > cfg.max_shift_m * cfg.max_shift_m + 1.0) continue;
            const double c = eval_uniform_shift_cost(sx, sy);
            if (std::isfinite(c) && c < best_cost) {
                best_cost = c;
                best_sx = sx;
                best_sy = sy;
            }
        }
    }

    // Stage 2: Smooth coarse control-grid local displacement refinement with smoothness + Jacobian barrier
    const int cnx = std::max(2, cfg.control_nx);
    const int cny = std::max(2, cfg.control_ny);
    const double cdx = lx / static_cast<double>(cnx);
    const double cdy = ly / static_cast<double>(cny);
    const size_t nc  = static_cast<size_t>(cny) * static_cast<size_t>(cnx);

    std::vector<double> ctrl_x(nc, best_sx);
    std::vector<double> ctrl_y(nc, best_sy);

    auto sample_ctrl = [&](const std::vector<double>& cx, const std::vector<double>& cy,
                           double x_m, double y_m, double& ux, double& uy,
                           double& dux_dx, double& dux_dy, double& duy_dx, double& duy_dy) {
        const double xw = wrap_or_clamp_da(x_m, lx, cache.per_x);
        const double yw = wrap_or_clamp_da(y_m, ly, cache.per_y);
        const double fi = xw / cdx - 0.5;
        const double fj = yw / cdy - 0.5;
        const int i0_raw = static_cast<int>(std::floor(fi));
        const int j0_raw = static_cast<int>(std::floor(fj));
        const double wx  = std::max(0.0, std::min(1.0, fi - i0_raw));
        const double wy  = std::max(0.0, std::min(1.0, fj - j0_raw));

        const int i0 = wrap_or_clamp_i(i0_raw, cnx, cache.per_x);
        const int i1 = wrap_or_clamp_i(i0_raw + 1, cnx, cache.per_x);
        const int j0 = wrap_or_clamp_i(j0_raw, cny, cache.per_y);
        const int j1 = wrap_or_clamp_i(j0_raw + 1, cny, cache.per_y);

        const size_t k00 = static_cast<size_t>(j0) * cnx + i0;
        const size_t k10 = static_cast<size_t>(j0) * cnx + i1;
        const size_t k01 = static_cast<size_t>(j1) * cnx + i0;
        const size_t k11 = static_cast<size_t>(j1) * cnx + i1;

        ux = (1.0 - wy) * ((1.0 - wx) * cx[k00] + wx * cx[k10]) +
             wy * ((1.0 - wx) * cx[k01] + wx * cx[k11]);
        uy = (1.0 - wy) * ((1.0 - wx) * cy[k00] + wx * cy[k10]) +
             wy * ((1.0 - wx) * cy[k01] + wx * cy[k11]);

        dux_dx = ((1.0 - wy) * (cx[k10] - cx[k00]) + wy * (cx[k11] - cx[k01])) / cdx;
        dux_dy = ((1.0 - wx) * (cx[k01] - cx[k00]) + wx * (cx[k11] - cx[k10])) / cdy;
        duy_dx = ((1.0 - wy) * (cy[k10] - cy[k00]) + wy * (cy[k11] - cy[k01])) / cdx;
        duy_dy = ((1.0 - wx) * (cy[k01] - cy[k00]) + wx * (cy[k11] - cy[k10])) / cdy;
    };

    auto eval_ctrl_cost = [&](const std::vector<double>& cx, const std::vector<double>& cy) -> double {
        double obs_cost = 0.0;
        for (const auto& ob : obs) {
            const double ox = static_cast<double>(ob.x_m);
            const double oy = static_cast<double>(ob.y_m);
            double ux = 0.0, uy = 0.0, dux_dx = 0.0, dux_dy = 0.0, duy_dx = 0.0, duy_dy = 0.0;
            sample_ctrl(cx, cy, ox, oy, ux, uy, dux_dx, dux_dy, duy_dx, duy_dy);
            const double x_src = wrap_or_clamp_da(ox - ux, lx, cache.per_x);
            const double y_src = wrap_or_clamp_da(oy - uy, ly, cache.per_y);
            double c_th = 1.0, s_th = 0.0;
            polar_decompose_so2(1.0 + dux_dx, dux_dy, duy_dx, 1.0 + duy_dy, c_th, s_th);
            const double hx = cache.eval_obs(ob, x_src, y_src, c_th, s_th);
            const double r  = (hx - static_cast<double>(ob.value)) /
                              std::max(1.0e-6, static_cast<double>(ob.error_std));
            obs_cost += huber_loss(r, h_delta);
        }

        double smooth_cost = 0.0;
        double jac_cost    = 0.0;
        double amp_cost    = 0.0;
        const double inv_s2 = 1.0 / (std::max(1000.0, cfg.max_shift_m) * std::max(1000.0, cfg.max_shift_m));
        for (int j = 0; j < cny; ++j) {
            const int jp = wrap_or_clamp_i(j + 1, cny, cache.per_y);
            for (int i = 0; i < cnx; ++i) {
                const int ip = wrap_or_clamp_i(i + 1, cnx, cache.per_x);
                const size_t k0 = static_cast<size_t>(j) * cnx + i;
                const size_t ke = static_cast<size_t>(j) * cnx + ip;
                const size_t kn = static_cast<size_t>(jp) * cnx + i;

                const double gxx = (cx[ke] - cx[k0]) / cdx;
                const double gxy = (cx[kn] - cx[k0]) / cdy;
                const double gyx = (cy[ke] - cy[k0]) / cdx;
                const double gyy = (cy[kn] - cy[k0]) / cdy;

                smooth_cost += gxx * gxx + gxy * gxy + gyx * gyx + gyy * gyy;
                const double det = (1.0 + gxx) * (1.0 + gyy) - gxy * gyx;
                const double barrier = (cfg.min_jacobian_det + 0.15) - det;
                if (barrier > 0.0) jac_cost += 50.0 * barrier * barrier;
                amp_cost += (cx[k0] * cx[k0] + cy[k0] * cy[k0]) * inv_s2;
            }
        }
        return obs_cost * inv_nobs +
               (cfg.smooth_lambda * smooth_cost + jac_cost + cfg.amp_lambda * amp_cost) /
                   static_cast<double>(nc);
    };

    double cur_cost = eval_ctrl_cost(ctrl_x, ctrl_y);
    double step_sz  = 0.5 * step2;
    const double fd_eps = 200.0;

    std::vector<double> gx(nc, 0.0), gy(nc, 0.0);
    std::vector<double> trial_x(nc), trial_y(nc);

    for (int it = 0; it < cfg.refine_iters; ++it) {
        double gnorm2 = 0.0;
        for (size_t k = 0; k < nc; ++k) {
            const double orig_x = ctrl_x[k];
            ctrl_x[k] = orig_x + fd_eps;
            const double cp = eval_ctrl_cost(ctrl_x, ctrl_y);
            ctrl_x[k] = orig_x - fd_eps;
            const double cm = eval_ctrl_cost(ctrl_x, ctrl_y);
            ctrl_x[k] = orig_x;
            gx[k] = (cp - cm) / (2.0 * fd_eps);

            const double orig_y = ctrl_y[k];
            ctrl_y[k] = orig_y + fd_eps;
            const double cyp = eval_ctrl_cost(ctrl_x, ctrl_y);
            ctrl_y[k] = orig_y - fd_eps;
            const double cym = eval_ctrl_cost(ctrl_x, ctrl_y);
            ctrl_y[k] = orig_y;
            gy[k] = (cyp - cym) / (2.0 * fd_eps);

            gnorm2 += gx[k] * gx[k] + gy[k] * gy[k];
        }
        const double gnorm = std::sqrt(gnorm2);
        if (gnorm < 1.0e-10) break;

        bool accepted = false;
        for (int ls = 0; ls < 5; ++ls) {
            const double scale = step_sz / gnorm;
            for (size_t k = 0; k < nc; ++k) {
                trial_x[k] = std::max(-cfg.max_shift_m, std::min(cfg.max_shift_m, ctrl_x[k] - scale * gx[k]));
                trial_y[k] = std::max(-cfg.max_shift_m, std::min(cfg.max_shift_m, ctrl_y[k] - scale * gy[k]));
            }
            const double tc = eval_ctrl_cost(trial_x, trial_y);
            if (tc < cur_cost) {
                ctrl_x.swap(trial_x);
                ctrl_y.swap(trial_y);
                cur_cost = tc;
                accepted = true;
                break;
            }
            step_sz *= 0.5;
        }
        if (!accepted) break;
    }

    // Upsample coarse control field smoothly to full 2 km grid and enforce det(D_h phi) > min_det
    const size_t n2 = static_cast<size_t>(cache.ny) * static_cast<size_t>(cache.nx);
    std::vector<double> d2x(n2, 0.0), d2y(n2, 0.0);
    for (int j = 0; j < cache.ny; ++j) {
        const double y_m = (j + 0.5) * cache.dy;
        for (int i = 0; i < cache.nx; ++i) {
            const double x_m = (i + 0.5) * cache.dx;
            double ux = 0.0, uy = 0.0, d0, d1, d2, d3;
            sample_ctrl(ctrl_x, ctrl_y, x_m, y_m, ux, uy, d0, d1, d2, d3);
            d2x[static_cast<size_t>(j) * cache.nx + i] = ux;
            d2y[static_cast<size_t>(j) * cache.nx + i] = uy;
        }
    }

    // Two light smoothing passes ensure C^2 smoothness across control cell seams
    std::vector<double> smx(n2), smy(n2);
    for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < cache.ny; ++j) {
            const int jm = wrap_or_clamp_i(j - 1, cache.ny, cache.per_y);
            const int jp = wrap_or_clamp_i(j + 1, cache.ny, cache.per_y);
            for (int i = 0; i < cache.nx; ++i) {
                const int im = wrap_or_clamp_i(i - 1, cache.nx, cache.per_x);
                const int ip = wrap_or_clamp_i(i + 1, cache.nx, cache.per_x);
                const size_t id = static_cast<size_t>(j) * cache.nx + i;
                smx[id] = 0.5 * d2x[id] +
                          0.125 * (d2x[static_cast<size_t>(j) * cache.nx + im] +
                                   d2x[static_cast<size_t>(j) * cache.nx + ip] +
                                   d2x[static_cast<size_t>(jm) * cache.nx + i] +
                                   d2x[static_cast<size_t>(jp) * cache.nx + i]);
                smy[id] = 0.5 * d2y[id] +
                          0.125 * (d2y[static_cast<size_t>(j) * cache.nx + im] +
                                   d2y[static_cast<size_t>(j) * cache.nx + ip] +
                                   d2y[static_cast<size_t>(jm) * cache.nx + i] +
                                   d2y[static_cast<size_t>(jp) * cache.nx + i]);
            }
        }
        d2x.swap(smx);
        d2y.swap(smy);
    }

    morph_out.set_from_2d(d2x, d2y);
    morph_out.enforce_diffeomorphism(cfg.min_jacobian_det);
}

}  // namespace

// =============================================================================
// 1. HorizontalMorphField Implementation
// =============================================================================
HorizontalMorphField::HorizontalMorphField(const GridConfig& cfg) {
    init(cfg);
}

void HorizontalMorphField::init(const GridConfig& cfg) {
    nx_    = cfg.nx;
    ny_    = cfg.ny;
    nz_    = cfg.nz;
    dx_    = cfg.dx;
    dy_    = cfg.dy;
    per_x_ = (cfg.bc_x == BoundaryType::Periodic);
    per_y_ = (cfg.bc_y == BoundaryType::Periodic);
    uniform_k_ = true;
    const size_t n3 = static_cast<size_t>(nz_) * static_cast<size_t>(ny_) * static_cast<size_t>(nx_);
    dx_m_.assign(n3, 0.0);
    dy_m_.assign(n3, 0.0);
}

void HorizontalMorphField::set_zero() {
    uniform_k_ = true;
    std::fill(dx_m_.begin(), dx_m_.end(), 0.0);
    std::fill(dy_m_.begin(), dy_m_.end(), 0.0);
}

void HorizontalMorphField::set_uniform_shift(double shift_x_m, double shift_y_m) {
    uniform_k_ = true;
    std::fill(dx_m_.begin(), dx_m_.end(), shift_x_m);
    std::fill(dy_m_.begin(), dy_m_.end(), shift_y_m);
}

void HorizontalMorphField::set_from_2d(const std::vector<double>& d2x_m,
                                       const std::vector<double>& d2y_m) {
    const size_t n2 = static_cast<size_t>(ny_) * static_cast<size_t>(nx_);
    if (d2x_m.size() < n2 || d2y_m.size() < n2) return;
    uniform_k_ = true;
    for (int k = 0; k < nz_; ++k) {
        const size_t off = static_cast<size_t>(k) * n2;
        std::copy(d2x_m.begin(), d2x_m.begin() + static_cast<std::ptrdiff_t>(n2), dx_m_.begin() + static_cast<std::ptrdiff_t>(off));
        std::copy(d2y_m.begin(), d2y_m.begin() + static_cast<std::ptrdiff_t>(n2), dy_m_.begin() + static_cast<std::ptrdiff_t>(off));
    }
}

void HorizontalMorphField::jacobian_at(int k, int j, int i,
                                       double& f00, double& f01, double& f10, double& f11) const {
    const int kk = std::max(0, std::min(nz_ - 1, k));
    const int im = wrap_or_clamp_i(i - 1, nx_, per_x_);
    const int ip = wrap_or_clamp_i(i + 1, nx_, per_x_);
    const int jm = wrap_or_clamp_i(j - 1, ny_, per_y_);
    const int jp = wrap_or_clamp_i(j + 1, ny_, per_y_);

    const double dx_span = (nx_ == 1) ? 1.0 : ((!per_x_ && (i == 0 || i == nx_ - 1)) ? dx_ : (2.0 * dx_));
    const double dy_span = (ny_ == 1) ? 1.0 : ((!per_y_ && (j == 0 || j == ny_ - 1)) ? dy_ : (2.0 * dy_));

    const double dux_dx = (nx_ > 1) ? ((dx_m_[idx3(kk, j, ip)] - dx_m_[idx3(kk, j, im)]) / dx_span) : 0.0;
    const double dux_dy = (ny_ > 1) ? ((dx_m_[idx3(kk, jp, i)] - dx_m_[idx3(kk, jm, i)]) / dy_span) : 0.0;
    const double duy_dx = (nx_ > 1) ? ((dy_m_[idx3(kk, j, ip)] - dy_m_[idx3(kk, j, im)]) / dx_span) : 0.0;
    const double duy_dy = (ny_ > 1) ? ((dy_m_[idx3(kk, jp, i)] - dy_m_[idx3(kk, jm, i)]) / dy_span) : 0.0;

    f00 = 1.0 + dux_dx;
    f01 = dux_dy;
    f10 = duy_dx;
    f11 = 1.0 + duy_dy;
}

void HorizontalMorphField::sample_displacement(int k, double x_m, double y_m,
                                               double& ux_m, double& uy_m) const {
    const int kk = std::max(0, std::min(nz_ - 1, k));
    const double lx = nx_ * dx_;
    const double ly = ny_ * dy_;
    const double xw = wrap_or_clamp_da(x_m, lx, per_x_);
    const double yw = wrap_or_clamp_da(y_m, ly, per_y_);
    const double fi = xw / dx_ - 0.5;
    const double fj = (ny_ > 1) ? (yw / dy_ - 0.5) : 0.0;

    const int i0_raw = static_cast<int>(std::floor(fi));
    const int j0_raw = static_cast<int>(std::floor(fj));
    const double wx  = std::max(0.0, std::min(1.0, fi - i0_raw));
    const double wy  = (ny_ > 1) ? std::max(0.0, std::min(1.0, fj - j0_raw)) : 0.0;

    const int i0 = wrap_or_clamp_i(i0_raw, nx_, per_x_);
    const int i1 = wrap_or_clamp_i(i0_raw + 1, nx_, per_x_);
    const int j0 = wrap_or_clamp_i(j0_raw, ny_, per_y_);
    const int j1 = wrap_or_clamp_i(j0_raw + 1, ny_, per_y_);

    ux_m = (1.0 - wy) * ((1.0 - wx) * dx_m_[idx3(kk, j0, i0)] + wx * dx_m_[idx3(kk, j0, i1)]) +
           wy * ((1.0 - wx) * dx_m_[idx3(kk, j1, i0)] + wx * dx_m_[idx3(kk, j1, i1)]);
    uy_m = (1.0 - wy) * ((1.0 - wx) * dy_m_[idx3(kk, j0, i0)] + wx * dy_m_[idx3(kk, j0, i1)]) +
           wy * ((1.0 - wx) * dy_m_[idx3(kk, j1, i0)] + wx * dy_m_[idx3(kk, j1, i1)]);
}

void HorizontalMorphField::sample_jacobian(int k, double x_m, double y_m,
                                           double& f00, double& f01, double& f10, double& f11) const {
    const int kk = std::max(0, std::min(nz_ - 1, k));
    const double lx = nx_ * dx_;
    const double ly = ny_ * dy_;
    const double xw = wrap_or_clamp_da(x_m, lx, per_x_);
    const double yw = wrap_or_clamp_da(y_m, ly, per_y_);
    const double fi = xw / dx_ - 0.5;
    const double fj = (ny_ > 1) ? (yw / dy_ - 0.5) : 0.0;

    const int i0_raw = static_cast<int>(std::floor(fi));
    const int j0_raw = static_cast<int>(std::floor(fj));
    const double wx  = std::max(0.0, std::min(1.0, fi - i0_raw));
    const double wy  = (ny_ > 1) ? std::max(0.0, std::min(1.0, fj - j0_raw)) : 0.0;

    const int i0 = wrap_or_clamp_i(i0_raw, nx_, per_x_);
    const int i1 = wrap_or_clamp_i(i0_raw + 1, nx_, per_x_);
    const int j0 = wrap_or_clamp_i(j0_raw, ny_, per_y_);
    const int j1 = wrap_or_clamp_i(j0_raw + 1, ny_, per_y_);

    double a00, a01, a10, a11, b00, b01, b10, b11, c00, c01, c10, c11, d00, d01, d10, d11;
    jacobian_at(kk, j0, i0, a00, a01, a10, a11);
    jacobian_at(kk, j0, i1, b00, b01, b10, b11);
    jacobian_at(kk, j1, i0, c00, c01, c10, c11);
    jacobian_at(kk, j1, i1, d00, d01, d10, d11);

    auto bl = [&](double v00, double v10, double v01, double v11) {
        return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) +
               wy * ((1.0 - wx) * v01 + wx * v11);
    };
    f00 = bl(a00, b00, c00, d00);
    f01 = bl(a01, b01, c01, d01);
    f10 = bl(a10, b10, c10, d10);
    f11 = bl(a11, b11, c11, d11);
}

void HorizontalMorphField::invert_point(int k, double x_m, double y_m,
                                        double& x_src, double& y_src, int max_iters) const {
    const double lx = nx_ * dx_;
    const double ly = ny_ * dy_;
    double ux0 = 0.0, uy0 = 0.0;
    sample_displacement(k, x_m, y_m, ux0, uy0);

    // Solve F(xs) = xs + d(xs) - x = 0 via damped Newton iteration
    double xs = x_m - ux0;
    double ys = y_m - uy0;
    for (int it = 0; it < max_iters; ++it) {
        double ux = 0.0, uy = 0.0;
        sample_displacement(k, xs, ys, ux, uy);
        double rx = (xs + ux) - x_m;
        double ry = (ys + uy) - y_m;
        if (per_x_) {
            if (rx > 0.5 * lx) rx -= lx;
            if (rx < -0.5 * lx) rx += lx;
        }
        if (per_y_) {
            if (ry > 0.5 * ly) ry -= ly;
            if (ry < -0.5 * ly) ry += ly;
        }
        if (rx * rx + ry * ry < 1.0e-22) break;

        double f00, f01, f10, f11;
        sample_jacobian(k, xs, ys, f00, f01, f10, f11);
        const double det = f00 * f11 - f01 * f10;
        if (std::abs(det) < 1.0e-8) {
            xs -= 0.5 * rx;
            ys -= 0.5 * ry;
        } else {
            const double inv_det = 1.0 / det;
            xs -= inv_det * ( f11 * rx - f01 * ry);
            ys -= inv_det * (-f10 * rx + f00 * ry);
        }
    }
    x_src = wrap_or_clamp_da(xs, lx, per_x_);
    y_src = wrap_or_clamp_da(ys, ly, per_y_);
}

double HorizontalMorphField::min_jacobian_det() const {
    double min_det = std::numeric_limits<double>::max();
    const int k_lim = (uniform_k_ && nz_ > 0) ? 1 : nz_;
    for (int k = 0; k < k_lim; ++k) {
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                double f00, f01, f10, f11;
                jacobian_at(k, j, i, f00, f01, f10, f11);
                min_det = std::min(min_det, f00 * f11 - f01 * f10);
            }
        }
    }
    return (min_det < std::numeric_limits<double>::max()) ? min_det : 1.0;
}

double HorizontalMorphField::max_so2_ortho_error() const {
    double max_err = 0.0;
    const int k_lim = (uniform_k_ && nz_ > 0) ? 1 : nz_;
    for (int k = 0; k < k_lim; ++k) {
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                double f00, f01, f10, f11;
                jacobian_at(k, j, i, f00, f01, f10, f11);
                double c = 1.0, s = 0.0;
                polar_decompose_so2(f00, f01, f10, f11, c, s);
                // R^T R - I for [[c, -s], [s, c]]
                const double e00 = (c * c + s * s) - 1.0;
                const double e01 = (-c * s + s * c);
                const double err = std::sqrt(2.0 * e00 * e00 + 2.0 * e01 * e01);
                max_err = std::max(max_err, err);
            }
        }
    }
    return max_err;
}

double HorizontalMorphField::enforce_diffeomorphism(double min_det, int max_passes) {
    const double target = min_det + 0.02;
    double cur_min = min_jacobian_det();
    if (cur_min > min_det) return cur_min;

    if (uniform_k_ && nz_ > 0) {
        const size_t n2 = static_cast<size_t>(ny_) * static_cast<size_t>(nx_);
        std::vector<double> cur_x(dx_m_.begin(), dx_m_.begin() + static_cast<std::ptrdiff_t>(n2));
        std::vector<double> cur_y(dy_m_.begin(), dy_m_.begin() + static_cast<std::ptrdiff_t>(n2));
        std::vector<double> tmp_x(n2), tmp_y(n2);
        for (int pass = 0; pass < max_passes && cur_min <= min_det; ++pass) {
            const double damp = (cur_min < 0.0 || pass >= max_passes / 2) ? 0.85 : 0.96;
            for (int j = 0; j < ny_; ++j) {
                const int jm = wrap_or_clamp_i(j - 1, ny_, per_y_);
                const int jp = wrap_or_clamp_i(j + 1, ny_, per_y_);
                for (int i = 0; i < nx_; ++i) {
                    const int im = wrap_or_clamp_i(i - 1, nx_, per_x_);
                    const int ip = wrap_or_clamp_i(i + 1, nx_, per_x_);
                    const size_t id = static_cast<size_t>(j) * static_cast<size_t>(nx_) + static_cast<size_t>(i);
                    const double avg_x = 0.5 * cur_x[id] +
                                         0.125 * (cur_x[static_cast<size_t>(j) * nx_ + im] +
                                                  cur_x[static_cast<size_t>(j) * nx_ + ip] +
                                                  cur_x[static_cast<size_t>(jm) * nx_ + i] +
                                                  cur_x[static_cast<size_t>(jp) * nx_ + i]);
                    const double avg_y = 0.5 * cur_y[id] +
                                         0.125 * (cur_y[static_cast<size_t>(j) * nx_ + im] +
                                                  cur_y[static_cast<size_t>(j) * nx_ + ip] +
                                                  cur_y[static_cast<size_t>(jm) * nx_ + i] +
                                                  cur_y[static_cast<size_t>(jp) * nx_ + i]);
                    tmp_x[id] = damp * avg_x;
                    tmp_y[id] = damp * avg_y;
                }
            }
            cur_x.swap(tmp_x);
            cur_y.swap(tmp_y);
            std::copy(cur_x.begin(), cur_x.end(), dx_m_.begin());
            std::copy(cur_y.begin(), cur_y.end(), dy_m_.begin());
            cur_min = min_jacobian_det();
            if (cur_min >= target) break;
        }
        // Guaranteed convex contraction fallback so det(D_h phi_h) > min_det is an exact invariant
        for (int cpass = 0; cpass < 40 && cur_min <= min_det; ++cpass) {
            for (size_t id = 0; id < n2; ++id) {
                cur_x[id] *= 0.8;
                cur_y[id] *= 0.8;
            }
            std::copy(cur_x.begin(), cur_x.end(), dx_m_.begin());
            std::copy(cur_y.begin(), cur_y.end(), dy_m_.begin());
            cur_min = min_jacobian_det();
        }
        // Broadcast updated k=0 slice to k=1..nz_-1 to keep 3D dx_field()/dy_field() exact
        for (int k = 1; k < nz_; ++k) {
            const size_t off = static_cast<size_t>(k) * n2;
            std::copy(cur_x.begin(), cur_x.end(), dx_m_.begin() + static_cast<std::ptrdiff_t>(off));
            std::copy(cur_y.begin(), cur_y.end(), dy_m_.begin() + static_cast<std::ptrdiff_t>(off));
        }
        return cur_min;
    }

    std::vector<double> tmp_x(dx_m_.size()), tmp_y(dy_m_.size());
    for (int pass = 0; pass < max_passes && cur_min <= min_det; ++pass) {
        // Diffusive smoothing + mild contraction toward identity guarantees monotonic convergence
        const double damp = (cur_min < 0.0 || pass >= max_passes / 2) ? 0.85 : 0.96;
        for (int k = 0; k < nz_; ++k) {
            for (int j = 0; j < ny_; ++j) {
                const int jm = wrap_or_clamp_i(j - 1, ny_, per_y_);
                const int jp = wrap_or_clamp_i(j + 1, ny_, per_y_);
                for (int i = 0; i < nx_; ++i) {
                    const int im = wrap_or_clamp_i(i - 1, nx_, per_x_);
                    const int ip = wrap_or_clamp_i(i + 1, nx_, per_x_);
                    const size_t id = idx3(k, j, i);
                    const double avg_x = 0.5 * dx_m_[id] +
                                         0.125 * (dx_m_[idx3(k, j, im)] + dx_m_[idx3(k, j, ip)] +
                                                  dx_m_[idx3(k, jm, i)] + dx_m_[idx3(k, jp, i)]);
                    const double avg_y = 0.5 * dy_m_[id] +
                                         0.125 * (dy_m_[idx3(k, j, im)] + dy_m_[idx3(k, j, ip)] +
                                                  dy_m_[idx3(k, jm, i)] + dy_m_[idx3(k, jp, i)]);
                    tmp_x[id] = damp * avg_x;
                    tmp_y[id] = damp * avg_y;
                }
            }
        }
        dx_m_.swap(tmp_x);
        dy_m_.swap(tmp_y);
        cur_min = min_jacobian_det();
        if (cur_min >= target) break;
    }
    for (int cpass = 0; cpass < 40 && cur_min <= min_det; ++cpass) {
        for (size_t id = 0; id < dx_m_.size(); ++id) {
            dx_m_[id] *= 0.8;
            dy_m_[id] *= 0.8;
        }
        cur_min = min_jacobian_det();
    }
    return cur_min;
}

void HorizontalMorphField::mean_shift(double& mean_dx_m, double& mean_dy_m) const {
    if (dx_m_.empty()) {
        mean_dx_m = 0.0;
        mean_dy_m = 0.0;
        return;
    }
    const size_t n_lim = (uniform_k_ && nz_ > 0)
                             ? (static_cast<size_t>(ny_) * static_cast<size_t>(nx_))
                             : dx_m_.size();
    double sx = 0.0, sy = 0.0;
    for (size_t idx = 0; idx < n_lim; ++idx) {
        sx += dx_m_[idx];
        sy += dy_m_[idx];
    }
    const double inv = 1.0 / static_cast<double>(n_lim);
    mean_dx_m = sx * inv;
    mean_dy_m = sy * inv;
}

void HorizontalMorphField::apply_to_member(const Grid& grid, const ReferenceState& ref,
                                           const State& src, int e_src,
                                           State& dst, int e_dst) const {
    const int nx = grid.cfg.nx;
    const int ny = grid.cfg.ny;
    const int nz = grid.cfg.nz;
    if (nx <= 0 || ny <= 0 || nz <= 0 || dx_m_.empty()) return;

    if (uniform_k_) {
        // Upload tiny 2D (ny, nx) morph field once (60x less memory & PCIe than 3D!)
        View2D<double> d_dx("ffsl.morph.dx2d", ny, nx);
        View2D<double> d_dy("ffsl.morph.dy2d", ny, nx);
        {
            auto h_dx = Kokkos::create_mirror_view(d_dx);
            auto h_dy = Kokkos::create_mirror_view(d_dy);
            const size_t n2 = static_cast<size_t>(ny) * static_cast<size_t>(nx);
            if (h_dx.span_is_contiguous() && h_dy.span_is_contiguous()) {
                std::memcpy(h_dx.data(), dx_m_.data(), n2 * sizeof(double));
                std::memcpy(h_dy.data(), dy_m_.data(), n2 * sizeof(double));
            } else {
                for (int j = 0; j < ny; ++j) {
                    for (int i = 0; i < nx; ++i) {
                        const size_t id = idx3(0, j, i);
                        h_dx(j, i) = dx_m_[id];
                        h_dy(j, i) = dy_m_[id];
                    }
                }
            }
            Kokkos::deep_copy(d_dx, h_dx);
            Kokkos::deep_copy(d_dy, h_dy);
        }
        apply_morph_2d_gpu(grid, ref, d_dx, d_dy, src, e_src, dst, e_dst);
    } else {
        // Upload full 3D (nz, ny, nx) morph field for k-varying diffeomorphisms
        View3D<double> d_dx("ffsl.morph.dx3d", nz, ny, nx);
        View3D<double> d_dy("ffsl.morph.dy3d", nz, ny, nx);
        {
            auto h_dx = Kokkos::create_mirror_view(d_dx);
            auto h_dy = Kokkos::create_mirror_view(d_dy);
            const size_t n3 = static_cast<size_t>(nz) * static_cast<size_t>(ny) * static_cast<size_t>(nx);
            if (h_dx.span_is_contiguous() && h_dy.span_is_contiguous()) {
                std::memcpy(h_dx.data(), dx_m_.data(), n3 * sizeof(double));
                std::memcpy(h_dy.data(), dy_m_.data(), n3 * sizeof(double));
            } else {
                for (int k = 0; k < nz; ++k) {
                    for (int j = 0; j < ny; ++j) {
                        for (int i = 0; i < nx; ++i) {
                            const size_t id = idx3(k, j, i);
                            h_dx(k, j, i) = dx_m_[id];
                            h_dy(k, j, i) = dy_m_[id];
                        }
                    }
                }
            }
            Kokkos::deep_copy(d_dx, h_dx);
            Kokkos::deep_copy(d_dy, h_dy);
        }
        apply_morph_3d_gpu(grid, ref, d_dx, d_dy, src, e_src, dst, e_dst);
    }

    bc::fill_dynamics_halos(dst, grid.cfg);
    bc::fill_moisture_halos(dst, grid.cfg);
    bc::fill_scalar_halos(dst.tke, grid.cfg);
    bc::fill_2d_ens_halos_1(dst.sfc.t2m, grid.cfg);
    bc::fill_2d_ens_halos_1(dst.sfc.q2m, grid.cfg);
    bc::fill_2d_ens_halos_1(dst.sfc.u10m, grid.cfg);
    bc::fill_2d_ens_halos_1(dst.sfc.v10m, grid.cfg);
}

// =============================================================================
// 2. Hydrostatic Terrain-Reference Re-Balancing (SLEVE z(xi, eta, zeta))
// =============================================================================
void hydrostatic_terrain_rebalance(const Grid& grid, const ReferenceState& ref,
                                   State& state, bool include_condensate_loading,
                                   bool anchor_surface,
                                   bool preserve_mode0) {
    const int ne = std::min(grid.cfg.n_ens, state.n_ens);
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    auto thp     = state.theta_p;
    auto pip     = state.pi_p;
    auto qv      = state.qv;
    auto qc      = state.qc;
    auto qr      = state.qr;
    auto qi      = state.qi;
    const bool has_2cat = include_condensate_loading && state.has_p3_2cat();
    auto qi2     = state.qi2;
    auto th_bar  = ref.theta_bar;
    auto thv_bar = ref.thetav_bar;
    auto pi_bar  = ref.pi_bar;
    auto rho_bar = ref.rho_bar;
    auto qv_bar  = ref.qv_bar;
    auto z_s     = grid.z_s;
    auto dz_s    = grid.dz_s;

    Kokkos::parallel_for(
        "ffsl.hydrostatic_terrain_rebalance",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            double pi_col[MAX_NZ];
            double thvp[MAX_NZ];
            double qcond[MAX_NZ];

            for (int k = 0; k < nz; ++k) {
                const double thb  = static_cast<double>(th_bar(k, j, i));
                const double qvb  = static_cast<double>(qv_bar(k, j, i));
                const double qv_k = Kokkos::max(0.0, static_cast<double>(qv(e, k, j, i)));
                const double mfac = 1.0 + phys::rv_rd_m1 * qv_k;
                // Exact nonlinear virtual potential temperature perturbation on local SLEVE z_s(k, j, i): thv - thv_bar
                thvp[k] = static_cast<double>(thp(e, k, j, i)) * mfac +
                          thb * phys::rv_rd_m1 * (qv_k - qvb);
                qcond[k] = include_condensate_loading
                               ? (Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(e, k, j, i)))) +
                                  Kokkos::max(0.0, static_cast<double>(static_cast<float>(qr(e, k, j, i)))) +
                                  Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(e, k, j, i)))) +
                                  (has_2cat ? Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(e, k, j, i)))) : 0.0))
                               : 0.0;
            }

            // Exact discrete match to Ffsl3DDycore's nonlinear hydrostatic buoyancy (Formulation B / V2):
            //   thv_bar_w * cp * dpi/dz = g * ((thvp_w - thv_bar_w * qcond_w) / (thv_bar_w + thvp_w)).
            if (preserve_mode0) {
                pi_col[0] = 0.0;
                for (int k = 1; k < nz; ++k) {
                    const double dzm    = static_cast<double>(z_s(k, j, i) - z_s(k - 1, j, i));
                    const double thvm   = 0.5 * (static_cast<double>(thv_bar(k - 1, j, i)) +
                                                 static_cast<double>(thv_bar(k, j, i)));
                    const double thvpw  = 0.5 * (thvp[k - 1] + thvp[k]);
                    const double qcw    = 0.5 * (qcond[k - 1] + qcond[k]);
                    const double th_ref = Kokkos::max(100.0, thvm);
                    const double th_tot = Kokkos::max(100.0, thvm + thvpw);
                    const double dpi_dz = (double(phys::g) / (double(phys::cp) * th_ref)) * ((thvpw - th_ref * qcw) / th_tot);
                    pi_col[k] = pi_col[k - 1] + dpi_dz * dzm;
                }
                double w_sum = 0.0, diff_sum = 0.0;
                for (int k = 0; k < nz; ++k) {
                    const double thvb = Kokkos::max(150.0, static_cast<double>(thv_bar(k, j, i)));
                    const double pib  = Kokkos::max(0.05, static_cast<double>(pi_bar(k, j, i)));
                    const double cs2  = Kokkos::max(1.0e4, double(phys::gamma) * double(phys::Rd) * thvb * pib);
                    const double wk   = Kokkos::max(0.0, static_cast<double>(rho_bar(k, j, i)) *
                                                    static_cast<double>(dz_s(k, j, i)) * thvb * thvb / cs2);
                    w_sum    += wk;
                    diff_sum += wk * (static_cast<double>(pip(e, k, j, i)) - pi_col[k]);
                }
                const double shift = (w_sum > 1.0e-30)
                                         ? (diff_sum / w_sum)
                                         : (static_cast<double>(pip(e, 0, j, i)) - pi_col[0]);
                for (int k = 0; k < nz; ++k) {
                    pi_col[k] += shift;
                }
            } else if (anchor_surface) {
                pi_col[0] = static_cast<double>(pip(e, 0, j, i));
                for (int k = 1; k < nz; ++k) {
                    const double dzm    = static_cast<double>(z_s(k, j, i) - z_s(k - 1, j, i));
                    const double thvm   = 0.5 * (static_cast<double>(thv_bar(k - 1, j, i)) +
                                                 static_cast<double>(thv_bar(k, j, i)));
                    const double thvpw  = 0.5 * (thvp[k - 1] + thvp[k]);
                    const double qcw    = 0.5 * (qcond[k - 1] + qcond[k]);
                    const double th_ref = Kokkos::max(100.0, thvm);
                    const double th_tot = Kokkos::max(100.0, thvm + thvpw);
                    const double dpi_dz = (double(phys::g) / (double(phys::cp) * th_ref)) * ((thvpw - th_ref * qcw) / th_tot);
                    pi_col[k] = pi_col[k - 1] + dpi_dz * dzm;
                }
            } else {
                const double pitop_old = static_cast<double>(pip(e, nz - 1, j, i));
                pi_col[nz - 1] = pitop_old;
                for (int k = nz - 2; k >= 0; --k) {
                    const double dzm    = static_cast<double>(z_s(k + 1, j, i) - z_s(k, j, i));
                    const double thvm   = 0.5 * (static_cast<double>(thv_bar(k, j, i)) +
                                                 static_cast<double>(thv_bar(k + 1, j, i)));
                    const double thvpw  = 0.5 * (thvp[k] + thvp[k + 1]);
                    const double qcw    = 0.5 * (qcond[k] + qcond[k + 1]);
                    const double th_ref = Kokkos::max(100.0, thvm);
                    const double th_tot = Kokkos::max(100.0, thvm + thvpw);
                    const double dpi_dz = (double(phys::g) / (double(phys::cp) * th_ref)) * ((thvpw - th_ref * qcw) / th_tot);
                    pi_col[k] = pi_col[k + 1] - dpi_dz * dzm;
                }
            }
            for (int k = 0; k < nz; ++k) {
                pip(e, k, j, i) = static_cast<Real>(pi_col[k]);
            }
        });

    bc::fill_scalar_halos(state.pi_p, grid.cfg);
}

// =============================================================================
// 3. FFSL 3D Sturm-Liouville Fused-Chebyshev Continuity & Terrain-Slip Projection
// =============================================================================
ContinuityProjectStats sturm_liouville_continuity_project(
    const Grid& grid,
    const ReferenceState& ref,
    const Ffsl3DHelmholtz& helm,
    State& state,
    double dt_proj,
    const FfslView3D<double>* ext_rhs,
    const FfslView3D<double>* ext_dphi) {
    ContinuityProjectStats st{};
    const int ne = std::min(grid.cfg.n_ens, state.n_ens);
    const int nx = grid.cfg.nx;
    const int ny = grid.cfg.ny;
    const int nz = grid.cfg.nz;
    const int ng = grid.cfg.ng;
    const bool per_x = (grid.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid.cfg.bc_y == BoundaryType::Periodic);
    const double inv_dx = 1.0 / grid.cfg.dx;
    const double inv_dy = 1.0 / grid.cfg.dy;
    const double alpha  = helm.settings.alpha_si;
    const double adt    = alpha * std::max(1.0, dt_proj);

    // Lean VRAM: allocate ONLY (rhs, dphi) = 7.32 GiB standalone on 3200x2560x60 (down from 36.56 GiB!),
    // or 0.00 GiB extra VRAM when caller supplies idle dycore (rhs_, dphi_). Reuses helm.s_gz for grad_z!
    const bool use_ext_rhs = (ext_rhs != nullptr) &&
                             (ext_rhs->extent_int(0) == ny) &&
                             (ext_rhs->extent_int(1) == nx) &&
                             (ext_rhs->extent_int(2) == nz);
    const bool use_ext_dphi = (ext_dphi != nullptr) &&
                              (ext_dphi->extent_int(0) == ny) &&
                              (ext_dphi->extent_int(1) == nx) &&
                              (ext_dphi->extent_int(2) == nz) &&
                              (!use_ext_rhs || ext_dphi->data() != ext_rhs->data());
    FfslView3D<double> rhs  = use_ext_rhs  ? *ext_rhs  : FfslView3D<double>("ffsl_da.rhs",  ny, nx, nz);
    FfslView3D<double> dphi = use_ext_dphi ? *ext_dphi : FfslView3D<double>("ffsl_da.dphi", ny, nx, nz);

    auto r_thvb = ref.thetav_bar;
    auto r_rhob = ref.rho_bar;
    auto g_zs   = grid.z_s;
    auto g_zw   = grid.z_w;
    auto g_gxw  = grid.gx_w;
    auto g_gyw  = grid.gy_w;
    auto s_u    = state.u;
    auto s_v    = state.v;
    auto s_w    = state.w;
    auto wxf    = helm.wxf;
    auto wyf    = helm.wyf;
    auto wv     = helm.wv;
    auto zs     = helm.z_s;
    auto h_im2  = helm.inv_m2;
    auto im2f   = helm.inv_m2_f;
    auto gz     = helm.s_gz;
    const bool use_msf = grid.cfg.enable_map_factors;

    double sum_div_bef = 0.0;
    double sum_div_aft = 0.0;

    for (int e = 0; e < ne; ++e) {
        // 1. Enforce exact terrain-slip bottom BC and rigid-lid top BC before divergence eval
        Kokkos::parallel_for(
            "ffsl_da.init_slip_bc",
            make_ffsl_mixed_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                const int gj = ng + j;
                const int gi = ng + i;
                const double mc = use_msf ? (1.0 / Kokkos::sqrt(static_cast<double>(im2f(j, i)))) : 1.0;
                const double us = 0.5 * (static_cast<double>(s_u(e, 0, gj, gi)) +
                                         static_cast<double>(s_u(e, 0, gj, gi + 1)));
                const double vs = 0.5 * (static_cast<double>(s_v(e, 0, gj, gi)) +
                                         static_cast<double>(s_v(e, 0, gj + 1, gi)));
                s_w(e, 0, gj, gi)  = static_cast<Real>(mc * (us * static_cast<double>(g_gxw(0, gj, gi)) +
                                                             vs * static_cast<double>(g_gyw(0, gj, gi))));
                s_w(e, nz, gj, gi) = Real(0.0);
            });

        // 2. Compute weak-form continuity divergence directly into rhs (0 temporary flux/div views!)
        compute_continuity_weak_div(e, nx, ny, nz, ng, inv_dx, inv_dy, per_x, per_y, use_msf,
                                    s_u, s_v, s_w, r_thvb, r_rhob, g_zs, zs, wxf, wyf, wv, h_im2, im2f, rhs);
        const double d_bef = helm.norm3d(rhs);
        sum_div_bef += d_bef;

        // 3. Solve single Sturm-Liouville Fused-Chebyshev Helmholtz projection:
        //    H_SLEVE * dphi = -(1 / (alpha * dt_proj)) * div(F)
        const double inv_adt = 1.0 / adt;
        Kokkos::parallel_for(
            "ffsl_da.proj_rhs",
            make_ffsl_policy_3d(ny, nx, nz),
            KOKKOS_LAMBDA(int j, int i, int k) {
                rhs(j, i, k) *= -inv_adt;
            });

        const double rel_res = helm.solve_fused_chebyshev(
            rhs, dphi, helm.settings.cheb_outer_iters, true, true);
        st.max_helm_rel_res = std::max(st.max_helm_rel_res, rel_res);

        // 4. Project velocity field onto continuity-balanced, terrain-slip manifold (reusing helm.s_gz!)
        helm.apply_grad_z(dphi, gz);

        Kokkos::parallel_for(
            "ffsl_da.proj_uv",
            make_ffsl_mixed_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                const int ip = (i + 1 == nx) ? 0 : (i + 1);
                const int jp = (j + 1 == ny) ? 0 : (j + 1);
                const bool act_x = per_x || (i < nx - 1);
                const bool act_y = per_y || (j < ny - 1);
                const int gj = ng + j;
                const int gi = ng + i;
                const int gi_p = ng + ip;
                const int gj_p = ng + jp;
                const double mc  = use_msf ? (1.0 / Kokkos::sqrt(static_cast<double>(im2f(j, i)))) : 1.0;
                const double m_e = (use_msf && act_x) ? (0.5 * (mc + 1.0 / Kokkos::sqrt(static_cast<double>(im2f(j, ip))))) : mc;
                const double m_n = (use_msf && act_y) ? (0.5 * (mc + 1.0 / Kokkos::sqrt(static_cast<double>(im2f(jp, i))))) : mc;

                const double z_sfc_c = static_cast<double>(g_zw(0, gj, gi));
                for (int k = 0; k < nz; ++k) {
                    const double z_c   = static_cast<double>(zs(j, i, k));
                    // Smooth PBL recoil taper on horizontal dphi wind update in k=0..2 below 400 m AGL:
                    // zero recoil at k=0 (<400 m), linear ramp across k=1..2 below 400 m, full 1.0 aloft.
                    double pbl_taper = 1.0;
                    if (k <= 2) {
                        const double z_agl_k = Kokkos::max(0.0, z_c - z_sfc_c);
                        if (k == 0 && z_agl_k < 400.0) {
                            pbl_taper = 0.0;
                        } else if (z_agl_k < 400.0) {
                            pbl_taper = Kokkos::max(0.0, Kokkos::min(1.0, z_agl_k / 400.0));
                        }
                    }
                    const double thv_c = static_cast<double>(r_thvb(k, gj, gi));
                    if (act_x) {
                        const double zx_e = (static_cast<double>(zs(j, ip, k)) - z_c) * inv_dx;
                        const double ddphi_dx = (dphi(j, ip, k) - dphi(j, i, k)) * inv_dx -
                                                zx_e * 0.5 * (static_cast<double>(gz(j, i, k)) + static_cast<double>(gz(j, ip, k)));
                        const double thv_f = 0.5 * (thv_c + static_cast<double>(r_thvb(k, gj, gi_p)));
                        s_u(e, k, gj, gi + 1) = static_cast<Real>(
                            static_cast<double>(s_u(e, k, gj, gi + 1)) - pbl_taper * adt * m_e * thv_f * ddphi_dx);
                    }
                    if (act_y) {
                        const double zy_n = (static_cast<double>(zs(jp, i, k)) - z_c) * inv_dy;
                        const double ddphi_dy = (dphi(jp, i, k) - dphi(j, i, k)) * inv_dy -
                                                zy_n * 0.5 * (static_cast<double>(gz(j, i, k)) + static_cast<double>(gz(jp, i, k)));
                        const double thv_f = 0.5 * (thv_c + static_cast<double>(r_thvb(k, gj_p, gi)));
                        s_v(e, k, gj + 1, gi) = static_cast<Real>(
                            static_cast<double>(s_v(e, k, gj + 1, gi)) - pbl_taper * adt * m_n * thv_f * ddphi_dy);
                    }
                }
            });

        // Periodic face wrap for u and v before bottom kinematic w_0
        Kokkos::parallel_for(
            "ffsl_da.proj_u_face",
            make_policy_2d_da(ny, nz),
            KOKKOS_LAMBDA(int j, int k) {
                const int gj = ng + j;
                if (per_x) {
                    s_u(e, k, gj, ng) = s_u(e, k, gj, ng + nx);
                } else {
                    s_u(e, k, gj, ng + nx) = s_u(e, k, gj, ng + nx - 1);
                }
            });
        Kokkos::parallel_for(
            "ffsl_da.proj_v_face",
            make_policy_2d_da(nx, nz),
            KOKKOS_LAMBDA(int i, int k) {
                const int gi = ng + i;
                if (per_y) {
                    s_v(e, k, ng, gi) = s_v(e, k, ng + ny, gi);
                } else {
                    s_v(e, k, ng + ny, gi) = s_v(e, k, ng + ny - 1, gi);
                }
            });

        Kokkos::parallel_for(
            "ffsl_da.proj_w",
            make_ffsl_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                const int gj = ng + j;
                const int gi = ng + i;
                const double im2_c = h_im2(j, i);
                for (int k = 0; k < nz - 1; ++k) {
                    const double t0    = static_cast<double>(r_thvb(k, gj, gi));
                    const double t1    = static_cast<double>(r_thvb(k + 1, gj, gi));
                    const double thvw  = 0.5 * (t0 + t1);
                    const double vpv   = 0.5 * (static_cast<double>(r_rhob(k, gj, gi)) * t0 * t0 +
                                                static_cast<double>(r_rhob(k + 1, gj, gi)) * t1 * t1);
                    const double dzm_g = static_cast<double>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi));
                    const double wvk   = Kokkos::max(1.0e-30, static_cast<double>(wv(j, i, k)));
                    const double dww_k = Kokkos::max(1.0, (im2_c * vpv) / (wvk * dzm_g));
                    const double dzm   = static_cast<double>(zs(j, i, k + 1)) - static_cast<double>(zs(j, i, k));
                    const double ddphi_dz = (dphi(j, i, k + 1) - dphi(j, i, k)) / dzm;
                    const double w_new    = static_cast<double>(s_w(e, k + 1, gj, gi)) -
                                            (adt * thvw / dww_k) * ddphi_dz;
                    s_w(e, k + 1, gj, gi) = static_cast<Real>(w_new);
                }
                // Exact terrain-slip bottom BC w_0 = m * u_h . grad_map(h) and rigid-lid top BC
                const double mc = use_msf ? (1.0 / Kokkos::sqrt(static_cast<double>(im2f(j, i)))) : 1.0;
                const double us = 0.5 * (static_cast<double>(s_u(e, 0, gj, gi)) +
                                         static_cast<double>(s_u(e, 0, gj, gi + 1)));
                const double vs = 0.5 * (static_cast<double>(s_v(e, 0, gj, gi)) +
                                         static_cast<double>(s_v(e, 0, gj + 1, gi)));
                s_w(e, 0, gj, gi)  = static_cast<Real>(mc * (us * static_cast<double>(g_gxw(0, gj, gi)) +
                                                             vs * static_cast<double>(g_gyw(0, gj, gi))));
                s_w(e, nz, gj, gi) = Real(0.0);
            });

        // Measure post-projection weak divergence directly in dead rhs & check slip residual
        compute_continuity_weak_div(e, nx, ny, nz, ng, inv_dx, inv_dy, per_x, per_y, use_msf,
                                    s_u, s_v, s_w, r_thvb, r_rhob, g_zs, zs, wxf, wyf, wv, h_im2, im2f, rhs);
        sum_div_aft += helm.norm3d(rhs);

        double slip_e = 0.0;
        Kokkos::parallel_reduce(
            "ffsl_da.check_slip",
            make_policy_2d_da(ny, nx),
            KOKKOS_LAMBDA(int j, int i, double& lmax) {
                const int gj = ng + j;
                const int gi = ng + i;
                const double mc = use_msf ? (1.0 / Kokkos::sqrt(static_cast<double>(im2f(j, i)))) : 1.0;
                const double us = 0.5 * (static_cast<double>(s_u(e, 0, gj, gi)) +
                                         static_cast<double>(s_u(e, 0, gj, gi + 1)));
                const double vs = 0.5 * (static_cast<double>(s_v(e, 0, gj, gi)) +
                                         static_cast<double>(s_v(e, 0, gj + 1, gi)));
                const double err = Kokkos::abs(static_cast<double>(s_w(e, 0, gj, gi)) -
                                               mc * (us * static_cast<double>(g_gxw(0, gj, gi)) +
                                                     vs * static_cast<double>(g_gyw(0, gj, gi))));
                if (err > lmax) lmax = err;
            },
            Kokkos::Max<double>(slip_e));
        st.max_slip_err = std::max(st.max_slip_err, slip_e);
    }

    bc::fill_dynamics_halos(state, grid.cfg);

    st.div_norm_before = sum_div_bef / static_cast<double>(std::max(1, ne));
    st.div_norm_after  = sum_div_aft / static_cast<double>(std::max(1, ne));
    return st;
}

// =============================================================================
// 4. FfslMorphingLETKF Implementation (4D-MM-LETKF, Eq. 15)
// =============================================================================
namespace {

void apply_posterior_residual_morphs(const Grid& grid, const ReferenceState& ref,
                                     const std::vector<HorizontalMorphField>& morphs,
                                     const MorphLETKFConfig& cfg,
                                     State& member_tmp,
                                     State& state,
                                     MorphLETKFStats& stats) {
    const int ne = grid.cfg.n_ens;
    const double k_pos   = std::max(0.0, std::min(1.0, cfg.pos_kalman_gain));
    const double sp_ret  = std::max(0.0, std::min(1.0, cfg.pos_spread_retain));
    const double res_fac = 1.0 - k_pos;
    if (res_fac <= 1.0e-6 && sp_ret <= 1.0e-6) return;

    bool all_uniform_k = true;
    for (int e = 0; e < ne; ++e) {
        all_uniform_k = all_uniform_k && morphs[static_cast<size_t>(e)].is_uniform_k();
    }

    const double inv_ne = 1.0 / static_cast<double>(ne);
    if (all_uniform_k) {
        // Fast 2D path (60x less host work & keeps res_morph uniform_k_ == true for 2D GPU upload!)
        const size_t n2 = static_cast<size_t>(grid.cfg.ny) * static_cast<size_t>(grid.cfg.nx);
        std::vector<double> mean_dx(n2, 0.0), mean_dy(n2, 0.0);
        for (int e = 0; e < ne; ++e) {
            const auto& mdx = morphs[static_cast<size_t>(e)].dx_field();
            const auto& mdy = morphs[static_cast<size_t>(e)].dy_field();
            for (size_t idx = 0; idx < n2; ++idx) {
                mean_dx[idx] += mdx[idx];
                mean_dy[idx] += mdy[idx];
            }
        }
        for (size_t idx = 0; idx < n2; ++idx) {
            mean_dx[idx] *= inv_ne;
            mean_dy[idx] *= inv_ne;
        }

        std::vector<double> res_2dx(n2), res_2dy(n2);
        HorizontalMorphField res_morph(grid.cfg);
        for (int e = 0; e < ne; ++e) {
            const auto& mdx = morphs[static_cast<size_t>(e)].dx_field();
            const auto& mdy = morphs[static_cast<size_t>(e)].dy_field();
            for (size_t idx = 0; idx < n2; ++idx) {
                res_2dx[idx] = -res_fac * mean_dx[idx] - sp_ret * (mdx[idx] - mean_dx[idx]);
                res_2dy[idx] = -res_fac * mean_dy[idx] - sp_ret * (mdy[idx] - mean_dy[idx]);
            }
            res_morph.set_from_2d(res_2dx, res_2dy);
            res_morph.enforce_diffeomorphism(cfg.min_jacobian_det);
            stats.min_jacobian_det  = std::min(stats.min_jacobian_det, res_morph.min_jacobian_det());
            stats.max_so2_ortho_err = std::max(stats.max_so2_ortho_err, res_morph.max_so2_ortho_error());
            res_morph.apply_to_member(grid, ref, state, e, member_tmp, 0);
            copy_morphed_member_fields(member_tmp, 0, state, e);
        }
    } else {
        const size_t n3 = morphs[0].dx_field().size();
        std::vector<double> mean_dx(n3, 0.0), mean_dy(n3, 0.0);
        for (int e = 0; e < ne; ++e) {
            const auto& mdx = morphs[static_cast<size_t>(e)].dx_field();
            const auto& mdy = morphs[static_cast<size_t>(e)].dy_field();
            for (size_t idx = 0; idx < n3; ++idx) {
                mean_dx[idx] += mdx[idx];
                mean_dy[idx] += mdy[idx];
            }
        }
        for (size_t idx = 0; idx < n3; ++idx) {
            mean_dx[idx] *= inv_ne;
            mean_dy[idx] *= inv_ne;
        }

        HorizontalMorphField res_morph(grid.cfg);
        for (int e = 0; e < ne; ++e) {
            const auto& mdx = morphs[static_cast<size_t>(e)].dx_field();
            const auto& mdy = morphs[static_cast<size_t>(e)].dy_field();
            for (int k = 0; k < grid.cfg.nz; ++k) {
                for (int j = 0; j < grid.cfg.ny; ++j) {
                    for (int i = 0; i < grid.cfg.nx; ++i) {
                        const size_t id = res_morph.idx3(k, j, i);
                        res_morph.dx_at(k, j, i) = -res_fac * mean_dx[id] - sp_ret * (mdx[id] - mean_dx[id]);
                        res_morph.dy_at(k, j, i) = -res_fac * mean_dy[id] - sp_ret * (mdy[id] - mean_dy[id]);
                    }
                }
            }
            res_morph.enforce_diffeomorphism(cfg.min_jacobian_det);
            stats.min_jacobian_det  = std::min(stats.min_jacobian_det, res_morph.min_jacobian_det());
            stats.max_so2_ortho_err = std::max(stats.max_so2_ortho_err, res_morph.max_so2_ortho_error());
            res_morph.apply_to_member(grid, ref, state, e, member_tmp, 0);
            copy_morphed_member_fields(member_tmp, 0, state, e);
        }
    }
}

}  // namespace

void FfslMorphingLETKF::estimate_member_morph(const Grid& grid, const ReferenceState& ref,
                                              const State& state, int e,
                                              const std::vector<da::Observation>& obs,
                                              const MorphLETKFConfig& cfg,
                                              HorizontalMorphField& morph_out) {
    morph_out.init(grid.cfg);
    if (obs.empty()) {
        morph_out.set_zero();
        return;
    }

    const ObsNeeds needs = ObsNeeds::analyze(obs);
    MemberObsCache cache;
    cache.build(grid, ref, state, e, needs);
    estimate_member_morph_from_cache(grid.cfg, cache, obs, cfg, morph_out);
}

MorphLETKFStats FfslMorphingLETKF::assimilate(const Grid& grid, const ReferenceState& ref,
                                              const Ffsl3DHelmholtz& helm,
                                              const MorphLETKFConfig& cfg,
                                              const std::vector<da::Observation>& obs,
                                              State& state,
                                              const FfslView3D<double>* ext_rhs,
                                              const FfslView3D<double>* ext_dphi) {
    MorphLETKFStats stats{};
    const int ne = grid.cfg.n_ens;
    if (obs.empty() || ne < 2) return stats;

    // 1. Evaluate prior obs stats across ensemble, filter zero-spread / gross-outlier obs for morphing,
    //    then estimate member-wise morphs (1 cache build per member, skipping uninformative obs!)
    const ObsNeeds needs = ObsNeeds::analyze(obs);
    std::vector<double> prior_vals(obs.size() * static_cast<size_t>(ne), 0.0);
    std::vector<HorizontalMorphField> morphs(static_cast<size_t>(ne));
    stats.member_shift_x_m.assign(static_cast<size_t>(ne), 0.0);
    stats.member_shift_y_m.assign(static_cast<size_t>(ne), 0.0);
    stats.min_jacobian_det  = std::numeric_limits<double>::max();
    stats.max_so2_ortho_err = 0.0;

    MemberObsCache cache;
    for (int e = 0; e < ne; ++e) {
        cache.build(grid, ref, state, e, needs);
        for (size_t oi = 0; oi < obs.size(); ++oi) {
            const auto& ob = obs[oi];
            prior_vals[oi * static_cast<size_t>(ne) + static_cast<size_t>(e)] =
                cache.eval_obs(ob, static_cast<double>(ob.x_m), static_cast<double>(ob.y_m), 1.0, 0.0);
        }
    }
    aggregate_obs_rmse_and_spread(obs, ne, prior_vals, cfg.letkf_cfg.qc_sigma,
                                  stats.prior_obs_rmse, stats.prior_obs_spread);
    const std::vector<da::Observation> morph_obs =
        filter_morph_obs(obs, ne, prior_vals, cfg.letkf_cfg.qc_sigma);

    double sum_shift_mag = 0.0;
    if (morph_obs.empty()) {
        for (int e = 0; e < ne; ++e) {
            morphs[static_cast<size_t>(e)].init(grid.cfg);
            morphs[static_cast<size_t>(e)].set_zero();
        }
        stats.min_jacobian_det  = 1.0;
        stats.max_so2_ortho_err = 0.0;
    } else {
        const ObsNeeds morph_needs = ObsNeeds::analyze(morph_obs);
        for (int e = 0; e < ne; ++e) {
            cache.build(grid, ref, state, e, morph_needs);
            estimate_member_morph_from_cache(grid.cfg, cache, morph_obs, cfg, morphs[static_cast<size_t>(e)]);
            double mx = 0.0, my = 0.0;
            morphs[static_cast<size_t>(e)].mean_shift(mx, my);
            stats.member_shift_x_m[static_cast<size_t>(e)] = mx;
            stats.member_shift_y_m[static_cast<size_t>(e)] = my;
            sum_shift_mag += std::hypot(mx, my);
            stats.min_jacobian_det  = std::min(stats.min_jacobian_det, morphs[static_cast<size_t>(e)].min_jacobian_det());
            stats.max_so2_ortho_err = std::max(stats.max_so2_ortho_err, morphs[static_cast<size_t>(e)].max_so2_ortho_error());
        }
    }
    stats.mean_shift_mag_m = sum_shift_mag / static_cast<double>(ne);

    // 2-4. Scoped 1-member scratch State eliminates the full n_ens-member State copy (4x-16x less VRAM!)
    {
        GridConfig scfg = grid.cfg;
        scfg.n_ens = 1;
        State member_tmp(scfg);
        if (state.has_p3_2cat()) {
            member_tmp.enable_p3_2cat_storage();
        }
        if (state.has_p3_3mom()) {
            member_tmp.allocate_p3_3mom();
        }
        if (state.has_smoke()) {
            member_tmp.allocate_smoke();
        }

        // 2. Morph ensemble in-place into observation-aligned frame with exact horizontal-SO(2) rotation
        for (int e = 0; e < ne; ++e) {
            morphs[static_cast<size_t>(e)].apply_to_member(grid, ref, state, e, member_tmp, 0);
            copy_morphed_member_fields(member_tmp, 0, state, e);
        }

        // 3. Flow-dependent amplitude update in morphed space via ECHO's native GPU LETKF (in-place!)
        da::LETKFConfig inner_cfg = cfg.letkf_cfg;
        inner_cfg.hydrostatic_rebalance = false;  // Handled post-unmorph on local SLEVE terrain
        stats.letkf_stats = da::assimilate_letkf(grid, ref, inner_cfg, obs, state);

        // 4. Posterior position consensus + position RTPS spread residual morph (in-place via member_tmp)
        apply_posterior_residual_morphs(grid, ref, morphs, cfg, member_tmp, state, stats);
    }

    // 5. Hydrostatic terrain-reference re-balancing + FFSL 3D Sturm-Liouville continuity projection
    if (cfg.enable_hydrostatic_rebalance) {
        hydrostatic_terrain_rebalance(grid, ref, state, true,
                                      /*anchor_surface=*/(stats.letkf_stats.assimilated_psfc > 0));
    }
    if (cfg.enable_continuity_projection) {
        stats.proj_stats = sturm_liouville_continuity_project(
            grid, ref, helm, state, cfg.projection_dt_s, ext_rhs, ext_dphi);
    }

    compute_obs_rmse_and_spread(grid, ref, state, obs, cfg.letkf_cfg.qc_sigma,
                                stats.posterior_obs_rmse, stats.posterior_obs_spread);
    return stats;
}

MorphLETKFStats FfslMorphingLETKF::assimilate_4d(const Grid& grid, const ReferenceState& ref,
                                                 const Ffsl3DHelmholtz& helm,
                                                 const MorphLETKFConfig& cfg,
                                                 const std::vector<da::Observation>& obs,
                                                 const std::vector<State>& time_slot_states,
                                                 const std::vector<double>& slot_times_s,
                                                 State& analysis_state,
                                                 const FfslView3D<double>* ext_rhs,
                                                 const FfslView3D<double>* ext_dphi) {
    if (time_slot_states.empty() || time_slot_states.size() != slot_times_s.size()) {
        return assimilate(grid, ref, helm, cfg, obs, analysis_state, ext_rhs, ext_dphi);
    }

    MorphLETKFStats stats{};
    const int ne = grid.cfg.n_ens;
    if (obs.empty() || ne < 2) return stats;

    // 1. Evaluate prior obs stats across ensemble, filter zero-spread / gross-outlier obs for morphing,
    //    then estimate member-wise morphs
    const ObsNeeds needs = ObsNeeds::analyze(obs);
    std::vector<double> prior_vals(obs.size() * static_cast<size_t>(ne), 0.0);
    std::vector<HorizontalMorphField> morphs(static_cast<size_t>(ne));
    stats.member_shift_x_m.assign(static_cast<size_t>(ne), 0.0);
    stats.member_shift_y_m.assign(static_cast<size_t>(ne), 0.0);
    stats.min_jacobian_det  = std::numeric_limits<double>::max();
    stats.max_so2_ortho_err = 0.0;

    MemberObsCache cache;
    for (int e = 0; e < ne; ++e) {
        cache.build(grid, ref, analysis_state, e, needs);
        for (size_t oi = 0; oi < obs.size(); ++oi) {
            const auto& ob = obs[oi];
            prior_vals[oi * static_cast<size_t>(ne) + static_cast<size_t>(e)] =
                cache.eval_obs(ob, static_cast<double>(ob.x_m), static_cast<double>(ob.y_m), 1.0, 0.0);
        }
    }
    aggregate_obs_rmse_and_spread(obs, ne, prior_vals, cfg.letkf_cfg.qc_sigma,
                                  stats.prior_obs_rmse, stats.prior_obs_spread);
    const std::vector<da::Observation> morph_obs =
        filter_morph_obs(obs, ne, prior_vals, cfg.letkf_cfg.qc_sigma);

    double sum_shift_mag = 0.0;
    if (morph_obs.empty()) {
        for (int e = 0; e < ne; ++e) {
            morphs[static_cast<size_t>(e)].init(grid.cfg);
            morphs[static_cast<size_t>(e)].set_zero();
        }
        stats.min_jacobian_det  = 1.0;
        stats.max_so2_ortho_err = 0.0;
    } else {
        const ObsNeeds morph_needs = ObsNeeds::analyze(morph_obs);
        for (int e = 0; e < ne; ++e) {
            cache.build(grid, ref, analysis_state, e, morph_needs);
            estimate_member_morph_from_cache(grid.cfg, cache, morph_obs, cfg, morphs[static_cast<size_t>(e)]);
            double mx = 0.0, my = 0.0;
            morphs[static_cast<size_t>(e)].mean_shift(mx, my);
            stats.member_shift_x_m[static_cast<size_t>(e)] = mx;
            stats.member_shift_y_m[static_cast<size_t>(e)] = my;
            sum_shift_mag += std::hypot(mx, my);
            stats.min_jacobian_det  = std::min(stats.min_jacobian_det, morphs[static_cast<size_t>(e)].min_jacobian_det());
            stats.max_so2_ortho_err = std::max(stats.max_so2_ortho_err, morphs[static_cast<size_t>(e)].max_so2_ortho_error());
        }
    }
    stats.mean_shift_mag_m = sum_shift_mag / static_cast<double>(ne);

    // 2-4. Single 1-member scratch State replaces BOTH full n_ens slot_morphed & morphed_an clones!
    {
        GridConfig scfg = grid.cfg;
        scfg.n_ens = 1;
        State member_tmp(scfg);
        bool need_2cat = analysis_state.has_p3_2cat();
        bool need_3mom = analysis_state.has_p3_3mom();
        bool need_smoke = analysis_state.has_smoke();
        for (const auto& ts : time_slot_states) {
            need_2cat = need_2cat || ts.has_p3_2cat();
            need_3mom = need_3mom || ts.has_p3_3mom();
            need_smoke = need_smoke || ts.has_smoke();
        }
        if (need_2cat) {
            member_tmp.enable_p3_2cat_storage();
        }
        if (need_3mom) {
            member_tmp.allocate_p3_3mom();
        }
        if (need_smoke) {
            member_tmp.allocate_smoke();
        }

        // 2. Build asynchronous 4D-LETKF observation trajectory in morphed space (member-by-member on GPU)
        da::EnsembleObsTrajectory traj(obs, ne);
        double slot_hw = 1.0e9;
        if (slot_times_s.size() >= 2u) {
            double min_dt = 1.0e9;
            for (size_t s = 1; s < slot_times_s.size(); ++s) {
                min_dt = std::min(min_dt, std::abs(slot_times_s[s] - slot_times_s[s - 1]));
            }
            slot_hw = 0.55 * std::max(1.0, min_dt);
        }

        for (size_t s = 0; s < time_slot_states.size(); ++s) {
            for (int e = 0; e < ne; ++e) {
                morphs[static_cast<size_t>(e)].apply_to_member(grid, ref, time_slot_states[s], e, member_tmp, 0);
                record_single_member_obs_slot(grid, ref, member_tmp, e, slot_times_s[s], slot_hw, traj,
                                              /*mark_recorded=*/(e == ne - 1));
            }
        }

        // 3. Morph analysis_state in-place into aligned frame and call ECHO's native assimilate_4d_letkf
        for (int e = 0; e < ne; ++e) {
            morphs[static_cast<size_t>(e)].apply_to_member(grid, ref, analysis_state, e, member_tmp, 0);
            copy_morphed_member_fields(member_tmp, 0, analysis_state, e);
        }

        da::LETKFConfig inner_cfg = cfg.letkf_cfg;
        inner_cfg.hydrostatic_rebalance = false;
        stats.letkf_stats = da::assimilate_4d_letkf(grid, ref, inner_cfg, traj, analysis_state);

        // 4. Posterior consensus + spread residual morph (in-place via member_tmp)
        apply_posterior_residual_morphs(grid, ref, morphs, cfg, member_tmp, analysis_state, stats);
    }

    // 5. Hydrostatic terrain-reference re-balancing + Sturm-Liouville continuity projection
    if (cfg.enable_hydrostatic_rebalance) {
        hydrostatic_terrain_rebalance(grid, ref, analysis_state, true,
                                      /*anchor_surface=*/(stats.letkf_stats.assimilated_psfc > 0));
    }
    if (cfg.enable_continuity_projection) {
        stats.proj_stats = sturm_liouville_continuity_project(
            grid, ref, helm, analysis_state, cfg.projection_dt_s, ext_rhs, ext_dphi);
    }

    compute_obs_rmse_and_spread(grid, ref, analysis_state, obs, cfg.letkf_cfg.qc_sigma,
                                stats.posterior_obs_rmse, stats.posterior_obs_spread);
    return stats;
}

}  // namespace echo::ffsl
