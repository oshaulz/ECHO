#include "io/var3d_internal.hpp"
#include "physics/microphysics/p3_column.hpp"
#include "physics/surface/surface_column.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace echo::io::det3dvar {

void eval_3dvar_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                        const Balanced3DVarConfig& cfg, int nz_act, int ny_s, int nx_s, double dx_s, double dy_s,
                        const View1D<da::Observation>& d_in, int n_in,
                        const View1D<VarObsItem>& d_out, const View1D<int>& d_status) {
    const int nz_full = grid.cfg.nz;
    const int nz = (nz_act > 0 && nz_act < nz_full) ? nz_act : nz_full;
    const int ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double lx = nx * dx, ly = ny * dy;
    const double g_cp = double(phys::g) / double(phys::cp);
    const double cp_rd = double(phys::cp) / double(phys::Rd);
    const double p0_d = double(phys::p0), rv_m1 = double(phys::rv_rd_m1);
    const double psfc_max_dz = cfg.psfc_max_dz_m;
    const bool coast_block = cfg.var_coast_block;
    const bool enable_mw_tb = cfg.enable_mw_tb;
    const bool pass2_meso = cfg.pass2_meso_mode;
    const double z_sponge_cap = grid.cfg.z_top - std::max(3000.0, 0.25 * grid.cfg.z_top);
    const double z_ro_max     = z_sponge_cap;

    auto z_s = grid.z_s; auto z_w = grid.z_w; auto dz_s = grid.dz_s;
    auto thbar = ref.theta_bar; auto pibar = ref.pi_bar; auto rhobar = ref.rho_bar;
    auto lm = state.sfc.land_mask;
    auto t2m = state.sfc.t2m; auto q2m = state.sfc.q2m; auto u10m = state.sfc.u10m; auto v10m = state.sfc.v10m;
    auto thp = state.theta_p; auto pip = state.pi_p; auto qv = state.qv; auto u = state.u; auto v = state.v;

    Kokkos::parallel_for("var3d.eval_obs", n_in, KOKKOS_LAMBDA(int m) {
        d_status(m) = 0;
        const da::Observation o = d_in(m);
        if (!Kokkos::isfinite(o.value) || !Kokkos::isfinite(o.x_m) || !Kokkos::isfinite(o.y_m)) return;
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        if (ox < 0.0 || ox >= lx || oy < 0.0 || oy >= ly) return; // Explicit out-of-domain guard

        const auto tp = static_cast<da::ObsType>(o.type);
        VarObsItem it{};
        it.type = o.type;
        const double sig_floor = (tp == da::ObsType::GPSRO) ? 1.0e-7 : 1.0e-5;
        const double sig_o = Kokkos::max(sig_floor, static_cast<double>(o.error_std));
        it.inv_r = 1.0 / (sig_o * sig_o);
        it.inv_sig = 1.0 / sig_o;

        if (o.type <= 3) {
            const double fif = ox / dx - 0.5;
            const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
            const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
            const int if1 = Kokkos::min(nx - 1, if0 + 1);
            const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
            const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
            const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
            const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;

            const bool o_land = (static_cast<double>(o.land_mask) >= 0.5);
            const bool m00 = (static_cast<double>(lm(ng + jf0, ng + if0)) >= 0.5);
            const bool m10 = (static_cast<double>(lm(ng + jf0, ng + if1)) >= 0.5);
            const bool m01 = (static_cast<double>(lm(ng + jf1, ng + if0)) >= 0.5);
            const bool m11 = (static_cast<double>(lm(ng + jf1, ng + if1)) >= 0.5);
            const bool corner_mismatch = (m00 != o_land || m10 != o_land || m01 != o_land || m11 != o_land);

            if (coast_block && corner_mismatch) {
                const int i_s = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(ox / dx))));
                const int j_s = (ny > 1)
                                    ? Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(oy / dy))))
                                    : 0;
                const int dj_lo = (ny > 1) ? -3 : 0;
                const int dj_hi = (ny > 1) ? 3 : 0;
                int best_d2 = 999999, bi = -1, bj = -1;
                for (int dj = dj_lo; dj <= dj_hi; ++dj) {
                    const int nj = j_s + dj;
                    if (nj < 0 || nj >= ny) continue;
                    for (int di = -3; di <= 3; ++di) {
                        const int ni = i_s + di;
                        if (ni < 0 || ni >= nx) continue;
                        if ((static_cast<double>(lm(ng + nj, ng + ni)) >= 0.5) == o_land) {
                            const int d2 = di * di + dj * dj;
                            if (d2 < best_d2) { best_d2 = d2; bi = ni; bj = nj; }
                        }
                    }
                }
                if (bi < 0) return;
                it.i0 = it.i1 = bi; it.j0 = it.j1 = bj; it.wx = it.wy = 0.0;
            } else {
                it.i0 = if0; it.i1 = if1; it.wx = wxf;
                it.j0 = jf0; it.j1 = jf1; it.wy = wyf;
            }
            const int jj[2] = {ng + it.j0, ng + it.j1}, ii[2] = {ng + it.i0, ng + it.i1};
            const double wh[4] = {(1.0 - it.wy) * (1.0 - it.wx), (1.0 - it.wy) * it.wx,
                                  it.wy * (1.0 - it.wx), it.wy * it.wx};
            double bg = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jj[c >> 1], gi = ii[c & 1];
                double bg_c = 0.0;
                if (tp == da::ObsType::T2m)       { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(t2m(e, gj, gi)); }
                else if (tp == da::ObsType::Q2m)  { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(q2m(e, gj, gi)); }
                else if (tp == da::ObsType::U10m) { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(u10m(e, gj, gi)); }
                else                              { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(v10m(e, gj, gi)); }
                bg += wh[c] * (bg_c * inv_ne);
            }
            const double d = static_cast<double>(o.value) - bg;
            const double max_d = (tp == da::ObsType::T2m) ? 25.0 : (tp == da::ObsType::Q2m) ? 0.015 : 40.0;
            if (!Kokkos::isfinite(d) || Kokkos::abs(d) > max_d) { d_status(m) = -1; return; }
            it.innov = d; d_out(m) = it; d_status(m) = 3;
            return;
        }

        // Synoptic grid interpolation indices for H/H^T + fine grid indices for exact background H(x_b)
        const double fis = ox / dx_s - 0.5;
        const double fjs = (ny_s > 1) ? (oy / dy_s - 0.5) : 0.0;
        it.i0 = Kokkos::max(0, Kokkos::min(nx_s - 1, static_cast<int>(Kokkos::floor(fis))));
        it.i1 = Kokkos::min(nx_s - 1, it.i0 + 1);
        it.wx = Kokkos::max(0.0, Kokkos::min(1.0, fis - static_cast<double>(it.i0)));
        it.j0 = Kokkos::max(0, Kokkos::min(ny_s - 1, static_cast<int>(Kokkos::floor(fjs))));
        it.j1 = Kokkos::min(ny_s - 1, it.j0 + 1);
        it.wy = (ny_s > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjs - static_cast<double>(it.j0))) : 0.0;

        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};

        if (tp == da::ObsType::Psfc) {
            if (pass2_meso) return;
            const double z_stn = static_cast<double>(o.z_m);
            if (!Kokkos::isfinite(z_stn) || z_stn < -500.0 ||
                o.value < Real(50000.0) || o.value > Real(110000.0)) { d_status(m) = -1; return; }
            double h_m = 0.0, p_bg = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                h_m += whf[c] * static_cast<double>(z_w(0, gj, gi));
                double thpm = 0.0, pipm = 0.0, qvm = 0.0;
                for (int e = 0; e < ne; ++e) {
                    thpm += static_cast<double>(thp(e, 0, gj, gi));
                    pipm += static_cast<double>(pip(e, 0, gj, gi));
                    qvm  += Kokkos::max(0.0, static_cast<double>(qv(e, 0, gj, gi)));
                }
                const double th1 = static_cast<double>(thbar(0, gj, gi)) + thpm * inv_ne;
                const double thv1 = Kokkos::max(150.0, th1 * (1.0 + rv_m1 * (qvm * inv_ne)));
                const double pi1 = Kokkos::max(0.05, static_cast<double>(pibar(0, gj, gi)) + pipm * inv_ne);
                const double dz  = static_cast<double>(z_s(0, gj, gi)) - z_stn;
                const double pi_s = Kokkos::max(0.05, pi1 + (g_cp / thv1) * dz);
                const double p_c  = p0_d * Kokkos::pow(pi_s, cp_rd);
                p_bg += whf[c] * p_c;
                const double dpdpi = cp_rd * p_c / pi_s;
                it.c_pi[c]  = dpdpi;
                it.c_thv[c] = -dpdpi * (g_cp * dz / (thv1 * thv1));
            }
            if (Kokkos::abs(z_stn - h_m) > psfc_max_dz) { d_status(m) = -1; return; }
            const double d = static_cast<double>(o.value) - p_bg;
            if (!Kokkos::isfinite(d) || Kokkos::abs(d) > 4000.0) { d_status(m) = -1; return; }
            it.innov = d; d_out(m) = it; d_status(m) = 1;
        } else if (tp == da::ObsType::T3D || tp == da::ObsType::Theta3D ||
                   tp == da::ObsType::Qv3D || tp == da::ObsType::U3D || tp == da::ObsType::V3D) {
            const double z_msl = static_cast<double>(o.z_m);
            double hm = 0.0;
            for (int c = 0; c < 4; ++c) hm += whf[c] * static_cast<double>(z_w(0, jjf[c >> 1], iif[c & 1]));
            if (!Kokkos::isfinite(z_msl) || z_msl < hm - 100.0 || z_msl > z_sponge_cap) return;
            if (nz < nz_full) {
                double zk_top = 0.0;
                for (int c = 0; c < 4; ++c) zk_top += whf[c] * static_cast<double>(z_s(nz - 1, jjf[c >> 1], iif[c & 1]));
                if (z_msl > zk_top) return;
            }

            // Bilinearly interpolated z_s(k) across all 4 corners
            int k0 = 0; double wz = 0.0;
            double zk0 = 0.0;
            for (int c = 0; c < 4; ++c) zk0 += whf[c] * static_cast<double>(z_s(0, jjf[c >> 1], iif[c & 1]));
            for (int k = 0; k < nz - 1; ++k) {
                double zk1 = 0.0;
                for (int c = 0; c < 4; ++c) zk1 += whf[c] * static_cast<double>(z_s(k + 1, jjf[c >> 1], iif[c & 1]));
                if (z_msl >= zk0 && z_msl <= zk1) { k0 = k; wz = (z_msl - zk0) / Kokkos::max(1.0, zk1 - zk0); break; }
                if (z_msl > zk1) { k0 = k + 1; wz = 0.0; }
                zk0 = zk1;
            }
            const int k1 = Kokkos::min(nz - 1, k0 + 1);
            it.k0 = k0; it.k1 = k1; it.wz = wz;
            const int kk[2] = {k0, k1};
            const double wzk[2] = {1.0 - wz, wz};

            double bg = 0.0;
            for (int kz = 0; kz < 2; ++kz) {
                const int ck = kk[kz];
                for (int c = 0; c < 4; ++c) {
                    const int gj = jjf[c >> 1], gi = iif[c & 1];
                    double val_c = 0.0;
                    if (tp == da::ObsType::Theta3D) {
                        for (int e = 0; e < ne; ++e) val_c += static_cast<double>(thp(e, ck, gj, gi));
                        val_c = static_cast<double>(thbar(ck, gj, gi)) + val_c * inv_ne;
                    } else if (tp == da::ObsType::T3D) {
                        double thm = 0.0, pim = 0.0;
                        for (int e = 0; e < ne; ++e) { thm += static_cast<double>(thp(e, ck, gj, gi)); pim += static_cast<double>(pip(e, ck, gj, gi)); }
                        const double th_c = static_cast<double>(thbar(ck, gj, gi)) + thm * inv_ne;
                        const double pi_c = Kokkos::max(0.05, static_cast<double>(pibar(ck, gj, gi)) + pim * inv_ne);
                        it.t3d_pi[kz * 4 + c] = pi_c; it.t3d_th[kz * 4 + c] = th_c;
                        val_c = th_c * pi_c;
                    } else if (tp == da::ObsType::Qv3D) {
                        for (int e = 0; e < ne; ++e) val_c += Kokkos::max(0.0, static_cast<double>(qv(e, ck, gj, gi)));
                        val_c *= inv_ne;
                    } else if (tp == da::ObsType::U3D) {
                        for (int e = 0; e < ne; ++e) val_c += 0.5 * static_cast<double>(u(e, ck, gj, gi) + u(e, ck, gj, gi + 1));
                        val_c *= inv_ne;
                    } else {
                        for (int e = 0; e < ne; ++e) val_c += 0.5 * static_cast<double>(v(e, ck, gj, gi) + v(e, ck, gj + 1, gi));
                        val_c *= inv_ne;
                    }
                    bg += wzk[kz] * whf[c] * val_c;
                }
            }
            const double d = static_cast<double>(o.value) - bg;
            const double max_d = (tp == da::ObsType::Qv3D) ? 0.015
                               : (tp == da::ObsType::T3D || tp == da::ObsType::Theta3D) ? 25.0 : 60.0;
            if (!Kokkos::isfinite(d) || Kokkos::abs(d) > max_d) { d_status(m) = -1; return; }
            it.innov = d; d_out(m) = it; d_status(m) = 2;
        } else if (tp == da::ObsType::IPW) {
            if (pass2_meso) return;
            if (!Kokkos::isfinite(o.value) || o.value < Real(0.0) || o.value > Real(120.0)) {
                d_status(m) = -1; return;
            }
            double pw_bg = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double col_pw = 0.0;
                for (int k = 0; k < nz; ++k) {
                    double qvm = 0.0;
                    for (int e = 0; e < ne; ++e) qvm += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                    col_pw += static_cast<double>(rhobar(k, gj, gi)) * (qvm * inv_ne) * static_cast<double>(dz_s(k, gj, gi));
                }
                pw_bg += whf[c] * col_pw;
            }
            const double d = static_cast<double>(o.value) - pw_bg;
            if (!Kokkos::isfinite(d) || Kokkos::abs(d) > 40.0) { d_status(m) = -1; return; }
            it.innov = d; d_out(m) = it; d_status(m) = 4;
        } else if (da::is_abi_obs(tp)) {
            if (pass2_meso) return;
            if (!Kokkos::isfinite(o.value) || o.value < Real(150.0) || o.value > Real(350.0)) {
                d_status(m) = -1; return;
            }
            it.i_sfc  = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(ox / dx))));
            it.j_sfc  = (ny > 1) ? Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(oy / dy)))) : 0;
            it.abi_ch = da::abi_channel_index(tp);
            d_out(m) = it;
            d_status(m) = 5;
        } else if (tp == da::ObsType::GPSRO) {
            if (pass2_meso) return;
            const double h_imp = static_cast<double>(o.z_m);
            if (!Kokkos::isfinite(o.value) || o.value <= Real(0.0) || o.value > Real(0.1) ||
                !Kokkos::isfinite(h_imp) || h_imp < 0.0 || h_imp > z_ro_max) {
                d_status(m) = -1; return;
            }
            it.abi_ch = -1;
            it.mw_ch  = -1;
            d_out(m) = it;
            d_status(m) = 6;
        } else if (tp == da::ObsType::MW_TB) {
            if (pass2_meso || !enable_mw_tb) {
                d_status(m) = 0; return;
            }
            const int mw_ch = static_cast<int>(Kokkos::floor(static_cast<double>(o.z_m) + 0.5));
            if (!Kokkos::isfinite(o.value) || o.value < Real(50.0) || o.value > Real(360.0) ||
                mw_ch < 0 || mw_ch >= sat::MicrowaveSounderOp::kNumChannels) {
                d_status(m) = -1; return;
            }
            it.i_sfc  = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(ox / dx))));
            it.j_sfc  = (ny > 1) ? Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(oy / dy)))) : 0;
            it.abi_ch = -1;
            it.mw_ch  = mw_ch;
            d_out(m) = it;
            d_status(m) = 7;
        }
    });
}

// Zero-stack-array GPU helpers for eval_abi_obs_gpu & eval_mw_obs_gpu (100% unit-stride coalesced in `a`!)
// 9-slot column layout: 0=T, 1=qv, 2=qc, 3=qi, 4=pf, 5=am, 6=th, 7=pi, 8=qr
struct VarAbiAllSkyColFetcher {
    int a;
    View3D<double> col;
    ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& qck,
                                double& qik, double& qrk, double& pfk, double& amk) const {
        Tk  = col(a, k, 0);
        qvk = col(a, k, 1);
        qck = col(a, k, 2);
        qik = col(a, k, 3);
        qrk = col(a, k, 8);
        pfk = col(a, k, 4);
        amk = col(a, k, 5);
    }
};

struct VarAbiAllSkyClrFetcher {
    int a;
    View3D<double> col;
    ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& qck,
                                double& qik, double& qrk, double& pfk, double& amk) const {
        Tk  = col(a, k, 0);
        qvk = col(a, k, 1);
        qck = 0.0;
        qik = 0.0;
        qrk = 0.0;
        pfk = col(a, k, 4);
        amk = col(a, k, 5);
    }
};

struct VarAbiRadBuf {
    int a;
    View2D<double> dn;
    View2D<double> up;
    ECHO_INLINE void   set_dn(int k, double v) const { dn(a, k) = v; }
    ECHO_INLINE void   set_up(int k, double v) const { up(a, k) = v; }
    ECHO_INLINE double get_dn(int k) const { return dn(a, k); }
    ECHO_INLINE double get_up(int k) const { return up(a, k); }
};

struct VarAbiAllSkyJacWriter {
    int col_a;
    int jac_a;
    View3D<double> col;
    View2D<double> jpi;
    View2D<double> jth;
    View2D<double> jqv;
    ECHO_INLINE void add(int k, double dT, double dqv, double /*dqc*/, double /*dqi*/, double /*dqr*/) const {
        jpi(jac_a, k) += dT * col(col_a, k, 6);
        jth(jac_a, k) += dT * col(col_a, k, 7);
        jqv(jac_a, k) += dqv;
    }
};

// Keep MW_TB Jacobians decoupled from j_pi so orbital-swath Tb biases never project onto Mode-0 dPsfc waves.
struct VarMwAllSkyJacWriter {
    int col_a;
    int jac_a;
    View3D<double> col;
    View2D<double> jth;
    View2D<double> jqv;
    ECHO_INLINE void add(int k, double dT, double dqv, double /*dqc*/, double /*dqi*/, double /*dqr*/) const {
        jth(jac_a, k) += dT * col(col_a, k, 7);
        jqv(jac_a, k) += dqv;
    }
};

// Zero-stack-array standalone ECHO_INLINE functors for GPU GPS-RO streaming operator (0 nested lambdas!)
struct VarGpsroColFetcher {
    int a;
    View3D<double> col; // (n_ro, nz, 7): 0=T, 1=qv, 2=P_pa, 3=z_m, 4=th (dT/dpi), 5=pi (dT/dth), 6=dP/dpi
    ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& Pk, double& zk) const {
        Tk  = col(a, k, 0);
        qvk = col(a, k, 1);
        Pk  = col(a, k, 2);
        zk  = col(a, k, 3);
    }
};

struct VarGpsroAdjWriter {
    int col_a;
    int jac_a;
    View3D<double> col;
    View2D<double> jpi;
    View2D<double> jth;
    View2D<double> jqv;
    ECHO_INLINE void add(int k, double aT, double aqv, double aP) const {
        jpi(jac_a, k) += aT * col(col_a, k, 4) + aP * col(col_a, k, 6);
        jth(jac_a, k) += aT * col(col_a, k, 5);
        jqv(jac_a, k) += aqv;
    }
};

struct VarBCBetaPod {
    double b[4][4];
};

struct VarBCMwBetaPod {
    double b[6][4];
};

// Dedicated GPU kernel for All-Sky GOES-16/18/19 ABI Radiances: computes exact background BT,
// analytical column Jacobians (dBT/d(pi, th, qv, T_skin)), and per-channel VarBC predictors
// with ZERO per-level stack arrays (~256 B/thread frame, 0 CUDA local-memory spill!).
void eval_abi_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                      const View1D<da::Observation>& d_in,
                      const View1D<int>& d_abi_orig_idx,
                      int n_abi_cand,
                      const VarBCState& vbc_bg,
                      bool do_varbc,
                      bool has_fgat_traj,
                      const View1D<VarObsItem>& d_out,
                      const View1D<int>& d_status,
                      const View2D<double>& d_jpi,
                      const View2D<double>& d_jth,
                      const View2D<double>& d_jqv) {
    if (n_abi_cand <= 0) return;
    VarBCBetaPod vbc_beta{};
    for (int c = 0; c < 4; ++c) {
        for (int p = 0; p < 4; ++p) {
            vbc_beta.b[c][p] = vbc_bg.beta[c][p];
        }
    }
    const bool b13_sym_guard = (!do_varbc) || has_fgat_traj || (std::abs(vbc_bg.beta[3][0]) > 1.0e-6);
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double cp_rd = double(phys::cp) / double(phys::Rd);

    // Compact temporary device scratch freed immediately on return (0 B stack arrays; dim0=a coalesced!)
    View3D<double> d_col("var3d.abicol", n_abi_cand, nz, 9);
    View2D<double> d_dn("var3d.abidn", n_abi_cand, nz);
    View2D<double> d_up("var3d.abiup", n_abi_cand, nz);

    auto dz_s   = grid.dz_s;
    auto thbar  = ref.theta_bar; auto pibar = ref.pi_bar; auto rhobar = ref.rho_bar;
    auto thp    = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;
    auto qc     = state.qc; auto qi = state.qi; auto qr = state.qr;
    const bool has_2cat = state.has_p3_2cat();
    auto qi2    = state.qi2;
    auto tskin  = state.sfc.t_skin; auto lm = state.sfc.land_mask;
    auto snow   = state.sfc.snow_swe; auto em_land = state.sfc.emiss_land;

    Kokkos::parallel_for("var3d.eval_abi", n_abi_cand, KOKKOS_LAMBDA(int a) {
        const int m = d_abi_orig_idx(a);
        const da::Observation o = d_in(m);
        VarObsItem it = d_out(m);
        const int ch = it.abi_ch;
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};

        double pw_col = 0.0;
        double lwp_iwp = 0.0;
        double t_mid_sum = 0.0, t_mid_w = 0.0;

        for (int k = 0; k < nz; ++k) {
            double th_m = 0.0, pi_m = 0.0, qv_m = 0.0, qc_m = 0.0, qi_m = 0.0, qr_m = 0.0, am_m = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double e_th = 0.0, e_pi = 0.0, e_qv = 0.0, e_qc = 0.0, e_qi = 0.0, e_qr = 0.0;
                for (int e = 0; e < ne; ++e) {
                    e_th += static_cast<double>(thp(e, k, gj, gi));
                    e_pi += static_cast<double>(pip(e, k, gj, gi));
                    e_qv += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                    e_qc += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(e, k, gj, gi))));
                    double qik = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(e, k, gj, gi))));
                    if (has_2cat) qik += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(e, k, gj, gi))));
                    e_qi += qik;
                    e_qr += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qr(e, k, gj, gi))));
                }
                const double w = whf[c];
                th_m += w * (static_cast<double>(thbar(k, gj, gi)) + e_th * inv_ne);
                pi_m += w * Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)) + e_pi * inv_ne);
                qv_m += w * (e_qv * inv_ne);
                qc_m += w * (e_qc * inv_ne);
                qi_m += w * (e_qi * inv_ne);
                qr_m += w * (e_qr * inv_ne);
                am_m += w * (static_cast<double>(rhobar(k, gj, gi)) * static_cast<double>(dz_s(k, gj, gi)));
            }
            const double T_k  = th_m * pi_m;
            const double pf_k = Kokkos::pow(pi_m, cp_rd);
            d_col(a, k, 0) = T_k;
            d_col(a, k, 1) = qv_m;
            d_col(a, k, 2) = qc_m;
            d_col(a, k, 3) = qi_m;
            d_col(a, k, 4) = pf_k;
            d_col(a, k, 5) = am_m;
            d_col(a, k, 6) = th_m;
            d_col(a, k, 7) = pi_m;
            d_col(a, k, 8) = qr_m;
            d_jpi(a, k) = 0.0;
            d_jth(a, k) = 0.0;
            d_jqv(a, k) = 0.0;
            pw_col  += qv_m * am_m;
            lwp_iwp += (qc_m + qi_m + qr_m) * am_m;
            if (pf_k >= 0.30 && pf_k <= 0.70) {
                t_mid_sum += T_k * am_m;
                t_mid_w   += am_m;
            }
        }

        const int gj_s = ng + it.j_sfc, gi_s = ng + it.i_sfc;
        double ts_m = 0.0, sn_m = 0.0;
        for (int e = 0; e < ne; ++e) {
            ts_m += static_cast<double>(tskin(e, gj_s, gi_s));
            sn_m += Kokkos::max(0.0, static_cast<double>(snow(e, gj_s, gi_s)));
        }
        ts_m *= inv_ne; sn_m *= inv_ne;
        const double zen_deg = static_cast<double>(o.aux_param);
        const double fl = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(lm(gj_s, gi_s))));
        const double fs = Kokkos::min(1.0, sn_m / 25.0);
        const double em_l = static_cast<double>(em_land(gj_s, gi_s)) +
                            Kokkos::max(0.0, (fs - 0.2) / 0.8) * Kokkos::max(0.0, 0.985 - static_cast<double>(em_land(gj_s, gi_s)));
        const double em_ocean = abi::ocean_ir103_emissivity(zen_deg);
        const double em_sfc = fl * em_l + (1.0 - fl) * em_ocean;

        const VarAbiAllSkyColFetcher fetch{a, d_col};
        const VarAbiRadBuf buf{a, d_dn, d_up};
        const VarAbiAllSkyJacWriter writer{a, a, d_col, d_jpi, d_jth, d_jqv};
        double dT_skin_k = 0.0;
        const double bt_bg = abi::eval_column_bt_and_jacobian_allsky_stream(
            ch, nz, fetch, ts_m, em_sfc, zen_deg, buf, writer, dT_skin_k);
        const double bt_clr = (lwp_iwp < 1.0e-6)
                                  ? bt_bg
                                  : abi::eval_column_bt_allsky_stream(
                                        ch, nz, VarAbiAllSkyClrFetcher{a, d_col}, ts_m, em_sfc, zen_deg);

        const double t_mid = (t_mid_w > 1.0e-6) ? (t_mid_sum / t_mid_w) : 255.0;
        it.abi_pred[0] = 1.0;
        it.abi_pred[1] = (ch == 3) ? 0.0 : ((pw_col - 20.0) / 20.0);
        it.abi_pred[2] = (ch == 3) ? 0.0 : ((t_mid - 255.0) / 15.0);
        it.abi_pred[3] = abi::zenith_deg_to_secant(zen_deg) - 1.0;

        double bias_bg = 0.0;
        if (do_varbc && ch >= 0 && ch < 4) {
            for (int p = 0; p < 4; ++p) {
                bias_bg += vbc_beta.b[ch][p] * it.abi_pred[p];
            }
        }
        const double bt_obs = static_cast<double>(o.value);
        const double d_raw  = bt_obs - bt_bg;
        const double d_bc   = d_raw - bias_bg;
        if (!Kokkos::isfinite(d_bc) || Kokkos::abs(d_bc) > 65.0) {
            d_status(m) = -1;
            return;
        }
        const double sig0  = Kokkos::max(1.0e-5, static_cast<double>(o.error_std));
        const double c_obs = Kokkos::max(0.0, bt_clr - (bt_obs - bias_bg));
        const double c_bg  = Kokkos::max(0.0, bt_clr - bt_bg);
        // Two-sided unobservable cloud-mismatch QC (after subtracting VarBC background bias):
        //   (1) Observed cloud over cloud-free model column (lwp+iwp < 1e-4 kg/m^2, d_bc < -3 K when VarBC active)
        //   (2) Spurious opaque model cloud/anvil over clear GOES sky (c_bg > 7 K, c_obs < 2 K, d_bc > +7 K)
        const double cold_cld_thr = do_varbc ? -3.0 : -8.0;
        if ((lwp_iwp < 1.0e-4 && d_bc < cold_cld_thr) || (c_bg > 7.0 && c_obs < 2.0 && d_bc > 7.0)) {
            d_status(m) = -1;
            return;
        }
        // Zero c_tskin for all WV channels (ch < 3) AND for ABI_IR103 over land
        // (fl > 0.01) or cold departures (d_bc < -2 K) so undetected thin cirrus never directly cools sfc(0) (T2m).
        const bool zero_tskin_sens = (ch < 3) || (fl > 0.01) || (d_bc < -2.0);
        // Land surface-window guard (ch == 3, fl > 0.01, dT_skin_k > 0.20 with c_tskin == 0):
        //   - Unmodeled translucent cirrus over warm land is strictly cold (d_bc < -2 K);
        //   - Apply strict symmetric |d_bc| > 2 K guard whenever VarBC is disabled, FGAT cycling is
        //     active, or IR103 VarBC bias has already spun up; on cold-start Leg 1 with beta=0,
        //     guard extreme warm bare-soil spikes (d_bc > +6 K, C^0 continuous) while keeping
        //     clear-sky cold-start Online VarBC spin-up unbiased across synoptic thermal waves.
        const double b13_pos_thr = b13_sym_guard ? 2.0 : 6.0;
        const bool land_win_guard = (ch == 3 && fl > 0.01 && dT_skin_k > 0.20 &&
                                     (d_bc < -2.0 || d_bc > b13_pos_thr));
        // Geer & Bauer (2011) symmetric cloud-error inflation + land window guard;
        // sig_ef already weights H*dx and P*dbeta consistently (vbc_w = 1.0).
        const double c_sym     = 0.5 * (c_obs + c_bg);
        const double d_lnd_exc = (d_bc < -2.0) ? (-2.0 - d_bc) : Kokkos::max(0.0, d_bc - b13_pos_thr);
        const double c_lnd     = land_win_guard ? (8.5 * d_lnd_exc) : 0.0;
        const double sig_ef = Kokkos::sqrt(sig0 * sig0 + c_sym * c_sym + c_lnd * c_lnd);
        it.inv_sig     = 1.0 / sig_ef;
        it.inv_r       = 1.0 / (sig_ef * sig_ef);
        it.vbc_w       = 1.0;

        it.c_tskin     = zero_tskin_sens ? 0.0 : (dT_skin_k * (0.8 * fl));
        it.abi_idx     = a;
        it.innov       = d_raw;
        d_out(m)       = it;
        d_status(m)    = 5;
    });
}

// Dedicated GPU kernel for GNSS Radio Occultation (COSMIC-2 / MetOp / Spire) bending angles:
// streaming Healy-Thepaut Abel forward + exact analytical column Jacobian (dalpha/d(pi, th, qv))
// with ZERO per-level stack arrays and ZERO nested lambdas.
void eval_gpsro_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                        const View1D<da::Observation>& d_in,
                        const View1D<int>& d_ro_orig_idx,
                        int n_ro_cand,
                        const View1D<VarObsItem>& d_out,
                        const View1D<int>& d_status,
                        const View2D<double>& d_jpi,
                        const View2D<double>& d_jth,
                        const View2D<double>& d_jqv) {
    if (n_ro_cand <= 0) return;
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double cp_rd = double(phys::cp) / double(phys::Rd);
    const double p0_d  = double(phys::p0);

    View3D<double> d_col("var3d.rocol", n_ro_cand, nz, 7);

    auto z_s   = grid.z_s;
    auto thbar = ref.theta_bar; auto pibar = ref.pi_bar;
    auto thp   = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;

    Kokkos::parallel_for("var3d.eval_gpsro", n_ro_cand, KOKKOS_LAMBDA(int a) {
        const int m = d_ro_orig_idx(a);
        const da::Observation o = d_in(m);
        VarObsItem it = d_out(m);
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};

        for (int k = 0; k < nz; ++k) {
            double th_m = 0.0, pi_m = 0.0, qv_m = 0.0, z_m = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double e_th = 0.0, e_pi = 0.0, e_qv = 0.0;
                for (int e = 0; e < ne; ++e) {
                    e_th += static_cast<double>(thp(e, k, gj, gi));
                    e_pi += static_cast<double>(pip(e, k, gj, gi));
                    e_qv += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                }
                const double w = whf[c];
                th_m += w * (static_cast<double>(thbar(k, gj, gi)) + e_th * inv_ne);
                pi_m += w * Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)) + e_pi * inv_ne);
                qv_m += w * (e_qv * inv_ne);
                z_m  += w * static_cast<double>(z_s(k, gj, gi));
            }
            const double T_k    = th_m * pi_m;
            const double P_k    = p0_d * Kokkos::pow(pi_m, cp_rd);
            const double dP_dpi = cp_rd * P_k / pi_m;
            d_col(a, k, 0) = T_k;
            d_col(a, k, 1) = qv_m;
            d_col(a, k, 2) = P_k;
            d_col(a, k, 3) = z_m;
            d_col(a, k, 4) = th_m;
            d_col(a, k, 5) = pi_m;
            d_col(a, k, 6) = dP_dpi;
            d_jpi(a, k) = 0.0;
            d_jth(a, k) = 0.0;
            d_jqv(a, k) = 0.0;
        }

        const double h_imp = static_cast<double>(o.z_m);
        const double a_tgt = sat::GPSROOperator::impact_height_to_param(h_imp);
        const VarGpsroColFetcher fetch{a, d_col};
        const VarGpsroAdjWriter writer{a, a, d_col, d_jpi, d_jth, d_jqv};
        const double alpha_bg = sat::GPSROOperator::eval_bending_angle_adj_stream(
            nz, fetch, a_tgt, 1.0, writer);

        const double alpha_obs = static_cast<double>(o.value);
        const double d = alpha_obs - alpha_bg;
        const double max_d = Kokkos::max(0.015, 0.5 * Kokkos::abs(alpha_bg) + 0.005);
        if (!Kokkos::isfinite(alpha_bg) || !Kokkos::isfinite(d) || Kokkos::abs(d) > max_d) {
            d_status(m) = -1;
            return;
        }
        // Per-occultation 3D vertical-correlation & FGAT R-inflation is applied in ro_r_inf
        const double sig_in = Kokkos::max(3.0e-6, static_cast<double>(o.error_std));
        it.inv_sig = 1.0 / sig_in;
        it.inv_r   = 1.0 / (sig_in * sig_in);
        it.c_tskin = 0.0;
        it.abi_idx = a;
        it.abi_ch  = -1;
        it.mw_ch   = -1;
        it.innov   = d;
        d_out(m)    = it;
        d_status(m) = 6;
    });
}

// Dedicated GPU kernel for All-Sky 6-ch Microwave Sounder/Imager radiances (ATMS / MHS / GMI):
// streaming 5-field (incl. qr) forward Tb + analytical column Jacobian + Geer-Bauer symmetric cloud
// obs error + per-channel MW VarBC predictors with consistent Geer-Bauer sig_ef weighting (0 B stack arrays!).
void eval_mw_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                     const View1D<da::Observation>& d_in,
                     const View1D<int>& d_mw_orig_idx,
                     int n_mw_cand,
                     const VarBCState& vbc_bg,
                     bool do_varbc,
                     const View1D<VarObsItem>& d_out,
                     const View1D<int>& d_status,
                     const View2D<double>& d_jpi,
                     const View2D<double>& d_jth,
                     const View2D<double>& d_jqv) {
    if (n_mw_cand <= 0) return;
    VarBCMwBetaPod vbc_mw_beta{};
    for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
            vbc_mw_beta.b[c][p] = vbc_bg.mw_beta[c][p];
        }
    }
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double cp_rd = double(phys::cp) / double(phys::Rd);

    View3D<double> d_col("var3d.mwcol", n_mw_cand, nz, 9);
    View2D<double> d_dn("var3d.mwdn", n_mw_cand, nz);
    View2D<double> d_up("var3d.mwup", n_mw_cand, nz);

    auto dz_s   = grid.dz_s;
    auto thbar  = ref.theta_bar; auto pibar = ref.pi_bar; auto rhobar = ref.rho_bar;
    auto thp    = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;
    auto qc     = state.qc; auto qi = state.qi; auto qr = state.qr;
    const bool has_2cat = state.has_p3_2cat();
    auto qi2    = state.qi2;
    auto tskin    = state.sfc.t_skin; auto lm = state.sfc.land_mask;
    auto u10m     = state.sfc.u10m;   auto v10m = state.sfc.v10m;
    auto ice_v    = state.sfc.ice_frac; auto snow_v = state.sfc.snow_swe;
    auto h_topo_v = grid.h_topo;

    Kokkos::parallel_for("var3d.eval_mw", n_mw_cand, KOKKOS_LAMBDA(int a) {
        const int m = d_mw_orig_idx(a);
        const da::Observation o = d_in(m);
        VarObsItem it = d_out(m);
        const int ch = it.mw_ch;
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};

        double pw_col = 0.0;
        double lwp_iwp = 0.0;
        double t_mid_sum = 0.0, t_mid_w = 0.0;
        for (int k = 0; k < nz; ++k) {
            double th_m = 0.0, pi_m = 0.0, qv_m = 0.0, qc_m = 0.0, qi_m = 0.0, qr_m = 0.0, am_m = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double e_th = 0.0, e_pi = 0.0, e_qv = 0.0, e_qc = 0.0, e_qi = 0.0, e_qr = 0.0;
                for (int e = 0; e < ne; ++e) {
                    e_th += static_cast<double>(thp(e, k, gj, gi));
                    e_pi += static_cast<double>(pip(e, k, gj, gi));
                    e_qv += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                    e_qc += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(e, k, gj, gi))));
                    double qik = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(e, k, gj, gi))));
                    if (has_2cat) qik += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(e, k, gj, gi))));
                    e_qi += qik;
                    e_qr += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qr(e, k, gj, gi))));
                }
                const double w = whf[c];
                th_m += w * (static_cast<double>(thbar(k, gj, gi)) + e_th * inv_ne);
                pi_m += w * Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)) + e_pi * inv_ne);
                qv_m += w * (e_qv * inv_ne);
                qc_m += w * (e_qc * inv_ne);
                qi_m += w * (e_qi * inv_ne);
                qr_m += w * (e_qr * inv_ne);
                am_m += w * (static_cast<double>(rhobar(k, gj, gi)) * static_cast<double>(dz_s(k, gj, gi)));
            }
            const double T_k  = th_m * pi_m;
            const double pf_k = Kokkos::pow(pi_m, cp_rd);
            d_col(a, k, 0) = T_k;
            d_col(a, k, 1) = qv_m;
            d_col(a, k, 2) = qc_m;
            d_col(a, k, 3) = qi_m;
            d_col(a, k, 4) = pf_k;
            d_col(a, k, 5) = am_m;
            d_col(a, k, 6) = th_m;
            d_col(a, k, 7) = pi_m;
            d_col(a, k, 8) = qr_m;
            d_jpi(a, k) = 0.0;
            d_jth(a, k) = 0.0;
            d_jqv(a, k) = 0.0;
            pw_col  += qv_m * am_m;
            lwp_iwp += (qc_m + qi_m + qr_m) * am_m;
            if (pf_k >= 0.30 && pf_k <= 0.70) {
                t_mid_sum += T_k * am_m;
                t_mid_w   += am_m;
            }
        }

        const int gj_s = ng + it.j_sfc, gi_s = ng + it.i_sfc;
        double ts_m = 0.0, u10_m = 0.0, v10_m = 0.0, swe_m = 0.0;
        for (int e = 0; e < ne; ++e) {
            ts_m  += static_cast<double>(tskin(e, gj_s, gi_s));
            u10_m += static_cast<double>(u10m(e, gj_s, gi_s));
            v10_m += static_cast<double>(v10m(e, gj_s, gi_s));
            swe_m += Kokkos::max(0.0, static_cast<double>(snow_v(e, gj_s, gi_s)));
        }
        ts_m  *= inv_ne;
        u10_m *= inv_ne;
        v10_m *= inv_ne;
        swe_m *= inv_ne;
        const double fl      = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(lm(gj_s, gi_s))));
        const double ice_f   = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(ice_v(gj_s, gi_s))));
        const double h_topo  = static_cast<double>(h_topo_v(gj_s, gi_s));
        // Reject surface-sensitive MW window channels (ch 0, 1, 2, 4) over sea-ice (>0.02),
        // snow (>1 mm), or land (>0.01) to prevent surface emissivity errors leaking into T2m/TPW.
        const bool is_mw_win = (ch == 0 || ch == 1 || ch == 2 || ch == 4);
        if (is_mw_win && (ice_f > 0.02 || swe_m > 1.0 || fl > 0.01)) {
            d_status(m) = -1;
            return;
        }
        // Screen mid-tropospheric O2 channel (ch 3, 53.6 GHz) over high terrain, snowpack, or sea ice
        // where reduced column O2 optical depth exposes surface emissivity uncertainty.
        if (ch == 3 && (h_topo > 1500.0 || swe_m > 5.0 || ice_f > 0.02)) {
            d_status(m) = -1;
            return;
        }
        const double wspd10  = Kokkos::sqrt(u10_m * u10_m + v10_m * v10_m);
        const double zen_deg = static_cast<double>(o.aux_param);
        const bool is_conical = (o.source_class == static_cast<int>(da::ObsSourceClass::MwConical));

        const VarAbiAllSkyColFetcher fetch{a, d_col};
        const VarAbiRadBuf buf{a, d_dn, d_up};
        const VarMwAllSkyJacWriter writer{a, a, d_col, d_jth, d_jqv};
        double dT_skin_k = 0.0;
        const double tb_bg = sat::MicrowaveSounderOp::eval_column_tb_and_jacobian_allsky_stream(
            ch, nz, fetch, ts_m, zen_deg, wspd10, fl, buf, writer, dT_skin_k, -1.0, is_conical);
        const double tb_clr = (lwp_iwp < 1.0e-6)
                                  ? tb_bg
                                  : sat::MicrowaveSounderOp::eval_column_tb_allsky_stream(
                                        ch, nz, VarAbiAllSkyClrFetcher{a, d_col}, ts_m, zen_deg, wspd10, fl, -1.0, is_conical);

        const double t_mid = (t_mid_w > 1.0e-6) ? (t_mid_sum / t_mid_w) : 255.0;
        it.abi_pred[0] = 1.0;
        it.abi_pred[1] = (pw_col - 20.0) / 20.0;
        it.abi_pred[2] = (t_mid - 255.0) / 15.0;
        it.abi_pred[3] = abi::zenith_deg_to_secant(zen_deg) - 1.0;

        double bias_bg = 0.0;
        if (do_varbc && ch >= 0 && ch < 6) {
            for (int p = 0; p < 4; ++p) {
                bias_bg += vbc_mw_beta.b[ch][p] * it.abi_pred[p];
            }
        }
        const double tb_obs = static_cast<double>(o.value);
        const double d_raw  = tb_obs - tb_bg;
        const double d_bc   = d_raw - bias_bg;
        if (!Kokkos::isfinite(tb_bg) || !Kokkos::isfinite(d_bc) || Kokkos::abs(d_bc) > 35.0) {
            d_status(m) = -1;
            return;
        }
        const double sig0   = Kokkos::max(1.0e-5, static_cast<double>(o.error_std));
        const double gb_sig = sat::MicrowaveSounderOp::geer_bauer_obs_error(ch, tb_obs - bias_bg, tb_bg, tb_clr);
        const double sig_ef = Kokkos::max(sig0, gb_sig);
        it.inv_sig = 1.0 / sig_ef;
        it.inv_r   = 1.0 / (sig_ef * sig_ef);
        it.vbc_w   = 1.0;
        it.c_tskin = (fl > 0.01) ? 0.0 : (dT_skin_k * (0.8 * fl));
        it.abi_idx = a;
        it.abi_ch  = -1;
        it.mw_ch   = ch;
        it.innov   = d_raw;
        d_out(m)    = it;
        d_status(m) = 7;
    });
}

// NVCC-safe device helper to sample synoptic increment dx_cur.f3 at a fine-grid bilinear corner
ECHO_INLINE double sample_dx_corner_dev(const View4D<double>& df3, int comp, int ck, int stride_syn,
                                        const int jjs[2], const int iis[2],
                                        const int jjf_int[2], const int iif_int[2], int c,
                                        double dx, double dy, int ny_s, int nx_s,
                                        double dx_s, double dy_s) {
    if (stride_syn == 1) return df3(comp, ck, jjs[c >> 1], iis[c & 1]);
    const double xm_c = (static_cast<double>(iif_int[c & 1]) + 0.5) * dx;
    const double ym_c = (static_cast<double>(jjf_int[c >> 1]) + 0.5) * dy;
    return sample_syn_2d(df3, comp, ck, xm_c, ym_c, ny_s, nx_s, dx_s, dy_s);
}

// Re-evaluate nonlinear forward operators H(x_b + dx_cur) & re-linearize tangent-linear
// coefficients around the updated trajectory x_k = x_b + dx_cur without mutating `state` (0 B x_b snapshot!).
void re_eval_accepted_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                              const VarAux& aux, const VarPhys& dx_cur,
                              const View1D<da::Observation>& d_in_acc,
                              const View1D<VarObsItem>& d_obs,
                              int n_obs) {
    if (n_obs <= 0) return;
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ny_s = aux.ny_s, nx_s = aux.nx_s, stride_syn = aux.stride_syn;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double dx_s = aux.dx_s, dy_s = aux.dy_s;
    const double g_cp = double(phys::g) / double(phys::cp);
    const double cp_rd = double(phys::cp) / double(phys::Rd);
    const double p0_d = double(phys::p0), rv_m1 = double(phys::rv_rd_m1);

    auto z_s = grid.z_s; auto dz_s = grid.dz_s;
    auto thbar = ref.theta_bar; auto pibar = ref.pi_bar; auto rhobar = ref.rho_bar;
    auto t2m = state.sfc.t2m; auto q2m = state.sfc.q2m; auto u10m = state.sfc.u10m; auto v10m = state.sfc.v10m;
    auto thp = state.theta_p; auto pip = state.pi_p; auto qv = state.qv; auto u = state.u; auto v = state.v;
    auto df3 = dx_cur.f3; auto dsfc = dx_cur.sfc;

    Kokkos::parallel_for("var3d.re_eval_obs", n_obs, KOKKOS_LAMBDA(int m) {
        VarObsItem it = d_obs(m);
        const auto tp = static_cast<da::ObsType>(it.type);
        if (da::is_col_jac_obs(tp)) return;  // Re-evaluated in dedicated ABI / GPSRO / MW GPU kernels
        const da::Observation o = d_in_acc(m);

        if (it.type <= 3) {
            const int jj[2] = {it.j0, it.j1}, ii[2] = {it.i0, it.i1};
            const double wh[4] = {(1.0 - it.wy) * (1.0 - it.wx), (1.0 - it.wy) * it.wx,
                                  it.wy * (1.0 - it.wx), it.wy * it.wx};
            double val = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int js = jj[c >> 1], is = ii[c & 1];
                const int gj = ng + js, gi = ng + is;
                double bg_c = 0.0;
                if (tp == da::ObsType::T2m)       { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(t2m(e, gj, gi)); }
                else if (tp == da::ObsType::Q2m)  { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(q2m(e, gj, gi)); }
                else if (tp == da::ObsType::U10m) { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(u10m(e, gj, gi)); }
                else                              { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(v10m(e, gj, gi)); }
                double vc = bg_c * inv_ne + dsfc(it.type, js, is);
                if (tp == da::ObsType::Q2m) vc = Kokkos::max(0.0, vc);
                val += wh[c] * vc;
            }
            it.innov = static_cast<double>(o.value) - val;
            d_obs(m) = it;
            return;
        }

        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const int jjf_int[2] = {jf0, jf1}, iif_int[2] = {if0, if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};
        const int jjs[2] = {it.j0, it.j1}, iis[2] = {it.i0, it.i1};

        if (tp == da::ObsType::Psfc) {
            const double z_stn = static_cast<double>(o.z_m);
            double p_cur = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double thpm = 0.0, pipm = 0.0, qvm = 0.0;
                for (int e = 0; e < ne; ++e) {
                    thpm += static_cast<double>(thp(e, 0, gj, gi));
                    pipm += static_cast<double>(pip(e, 0, gj, gi));
                    qvm  += Kokkos::max(0.0, static_cast<double>(qv(e, 0, gj, gi)));
                }
                const double dth0 = sample_dx_corner_dev(df3, 1, 0, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                const double dqv0 = sample_dx_corner_dev(df3, 2, 0, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                const double dpi0 = sample_dx_corner_dev(df3, 0, 0, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                const double th1  = Kokkos::max(150.0, static_cast<double>(thbar(0, gj, gi)) + thpm * inv_ne + dth0);
                const double qv1  = Kokkos::max(0.0, qvm * inv_ne + dqv0);
                const double thv1 = Kokkos::max(150.0, th1 * (1.0 + rv_m1 * qv1));
                const double pi1  = Kokkos::max(0.05, static_cast<double>(pibar(0, gj, gi)) + pipm * inv_ne + dpi0);
                const double dz   = static_cast<double>(z_s(0, gj, gi)) - z_stn;
                const double pi_s = Kokkos::max(0.05, pi1 + (g_cp / thv1) * dz);
                const double p_c  = p0_d * Kokkos::pow(pi_s, cp_rd);
                p_cur += whf[c] * p_c;
                const double dpdpi = cp_rd * p_c / pi_s;
                it.c_pi[c]  = dpdpi;
                it.c_thv[c] = -dpdpi * (g_cp * dz / (thv1 * thv1));
            }
            it.innov = static_cast<double>(o.value) - p_cur;
        } else if (tp == da::ObsType::IPW) {
            double pw_cur = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double col_pw = 0.0;
                for (int k = 0; k < nz; ++k) {
                    double qvm = 0.0;
                    for (int e = 0; e < ne; ++e) {
                        qvm += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                    }
                    const double qv_o = qvm * inv_ne;
                    const double dqv  = sample_dx_corner_dev(df3, 2, k, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                    const double qv_n = Kokkos::max(0.0, qv_o + dqv);
                    col_pw += static_cast<double>(rhobar(k, gj, gi)) * qv_n * static_cast<double>(dz_s(k, gj, gi));
                }
                pw_cur += whf[c] * col_pw;
            }
            it.innov = static_cast<double>(o.value) - pw_cur;
        } else {
            const int kk[2] = {it.k0, it.k1};
            const double wzk[2] = {1.0 - it.wz, it.wz};
            double cur = 0.0;
            for (int kz = 0; kz < 2; ++kz) {
                const int ck = kk[kz];
                for (int c = 0; c < 4; ++c) {
                    const int gj = jjf[c >> 1], gi = iif[c & 1];
                    double val_c = 0.0;
                    if (tp == da::ObsType::Theta3D) {
                        for (int e = 0; e < ne; ++e) val_c += static_cast<double>(thp(e, ck, gj, gi));
                        val_c = static_cast<double>(thbar(ck, gj, gi)) + val_c * inv_ne +
                                sample_dx_corner_dev(df3, 1, ck, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                    } else if (tp == da::ObsType::T3D) {
                        double thm = 0.0, pim = 0.0;
                        for (int e = 0; e < ne; ++e) {
                            thm += static_cast<double>(thp(e, ck, gj, gi));
                            pim += static_cast<double>(pip(e, ck, gj, gi));
                        }
                        const double dth_c = sample_dx_corner_dev(df3, 1, ck, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                        const double dpi_c = sample_dx_corner_dev(df3, 0, ck, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                        const double th_c  = Kokkos::max(150.0, static_cast<double>(thbar(ck, gj, gi)) + thm * inv_ne + dth_c);
                        const double pi_c  = Kokkos::max(0.05, static_cast<double>(pibar(ck, gj, gi)) + pim * inv_ne + dpi_c);
                        it.t3d_pi[kz * 4 + c] = pi_c;
                        it.t3d_th[kz * 4 + c] = th_c;
                        val_c = th_c * pi_c;
                    } else if (tp == da::ObsType::Qv3D) {
                        double qvm = 0.0;
                        for (int e = 0; e < ne; ++e) {
                            qvm += Kokkos::max(0.0, static_cast<double>(qv(e, ck, gj, gi)));
                        }
                        const double qv_o = qvm * inv_ne;
                        const double dqv  = sample_dx_corner_dev(df3, 2, ck, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                        val_c = Kokkos::max(0.0, qv_o + dqv);
                    } else if (tp == da::ObsType::U3D) {
                        for (int e = 0; e < ne; ++e) val_c += 0.5 * static_cast<double>(u(e, ck, gj, gi) + u(e, ck, gj, gi + 1));
                        val_c = val_c * inv_ne +
                                sample_dx_corner_dev(df3, 3, ck, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                    } else {
                        for (int e = 0; e < ne; ++e) val_c += 0.5 * static_cast<double>(v(e, ck, gj, gi) + v(e, ck, gj + 1, gi));
                        val_c = val_c * inv_ne +
                                sample_dx_corner_dev(df3, 4, ck, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                    }
                    cur += wzk[kz] * whf[c] * val_c;
                }
            }
            it.innov = static_cast<double>(o.value) - cur;
        }
        d_obs(m) = it;
    });
}

// Re-evaluate nonlinear All-Sky GOES ABI radiative transfer & re-linearize column Jacobians
// around updated state x_k = x_b + dx_cur (0 B per-level stack arrays!).
void re_eval_accepted_abi_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                              const VarPhys& dx_cur,
                              const View1D<da::Observation>& d_in_acc,
                              const View1D<int>& d_abi_acc_idx,
                              int n_abi,
                              const View1D<VarObsItem>& d_obs,
                              const View2D<double>& d_jpi,
                              const View2D<double>& d_jth,
                              const View2D<double>& d_jqv) {
    if (n_abi <= 0) return;
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double cp_rd = double(phys::cp) / double(phys::Rd);

    View3D<double> d_col("var3d.abicol_re", n_abi, nz, 9);
    View2D<double> d_dn("var3d.abidn_re", n_abi, nz);
    View2D<double> d_up("var3d.abiup_re", n_abi, nz);

    auto dz_s   = grid.dz_s;
    auto thbar  = ref.theta_bar; auto pibar = ref.pi_bar; auto rhobar = ref.rho_bar;
    auto thp    = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;
    auto qc     = state.qc; auto qi = state.qi; auto qr = state.qr;
    const bool has_2cat = state.has_p3_2cat();
    auto qi2    = state.qi2;
    auto tskin  = state.sfc.t_skin; auto lm = state.sfc.land_mask;
    auto snow   = state.sfc.snow_swe; auto em_land = state.sfc.emiss_land;
    auto df3    = dx_cur.f3; auto dsfc = dx_cur.sfc;

    Kokkos::parallel_for("var3d.re_eval_abi", n_abi, KOKKOS_LAMBDA(int a) {
        const int m = d_abi_acc_idx(a);
        const da::Observation o = d_in_acc(m);
        VarObsItem it = d_obs(m);
        const int ch = it.abi_ch;
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};
        const int jjs[2] = {it.j0, it.j1}, iis[2] = {it.i0, it.i1};
        const double whs[4] = {(1.0 - it.wy) * (1.0 - it.wx), (1.0 - it.wy) * it.wx,
                               it.wy * (1.0 - it.wx), it.wy * it.wx};

        double pw_col = 0.0;
        double t_mid_sum = 0.0, t_mid_w = 0.0;

        for (int k = 0; k < nz; ++k) {
            double th_m = 0.0, pi_m = 0.0, qv_m = 0.0, qc_m = 0.0, qi_m = 0.0, qr_m = 0.0, am_m = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double e_th = 0.0, e_pi = 0.0, e_qv = 0.0, e_qc = 0.0, e_qi = 0.0, e_qr = 0.0;
                for (int e = 0; e < ne; ++e) {
                    e_th += static_cast<double>(thp(e, k, gj, gi));
                    e_pi += static_cast<double>(pip(e, k, gj, gi));
                    e_qv += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                    e_qc += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(e, k, gj, gi))));
                    double qik = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(e, k, gj, gi))));
                    if (has_2cat) qik += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(e, k, gj, gi))));
                    e_qi += qik;
                    e_qr += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qr(e, k, gj, gi))));
                }
                const double w = whf[c];
                th_m += w * (static_cast<double>(thbar(k, gj, gi)) + e_th * inv_ne);
                pi_m += w * Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)) + e_pi * inv_ne);
                qv_m += w * (e_qv * inv_ne);
                qc_m += w * (e_qc * inv_ne);
                qi_m += w * (e_qi * inv_ne);
                qr_m += w * (e_qr * inv_ne);
                am_m += w * (static_cast<double>(rhobar(k, gj, gi)) * static_cast<double>(dz_s(k, gj, gi)));
            }
            // Add exact synoptic column increment matching apply_H
            double dpi_k = 0.0, dth_k = 0.0, dqv_k = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int cj = jjs[c >> 1], ci = iis[c & 1];
                dpi_k += whs[c] * df3(0, k, cj, ci);
                dth_k += whs[c] * df3(1, k, cj, ci);
                dqv_k += whs[c] * df3(2, k, cj, ci);
            }
            const double qv_o = qv_m;
            pi_m = Kokkos::max(0.05, pi_m + dpi_k);
            th_m = Kokkos::max(150.0, th_m + dth_k);
            const double T_k  = th_m * pi_m;
            const double pf_k = Kokkos::pow(pi_m, cp_rd);
            qv_m = Kokkos::max(0.0, qv_o + dqv_k);
            d_col(a, k, 0) = T_k;
            d_col(a, k, 1) = qv_m;
            d_col(a, k, 2) = qc_m;
            d_col(a, k, 3) = qi_m;
            d_col(a, k, 4) = pf_k;
            d_col(a, k, 5) = am_m;
            d_col(a, k, 6) = th_m;
            d_col(a, k, 7) = pi_m;
            d_col(a, k, 8) = qr_m;
            const int jac_a = it.abi_idx;
            d_jpi(jac_a, k) = 0.0;
            d_jth(jac_a, k) = 0.0;
            d_jqv(jac_a, k) = 0.0;
            pw_col += qv_m * am_m;
            if (pf_k >= 0.30 && pf_k <= 0.70) {
                t_mid_sum += T_k * am_m;
                t_mid_w   += am_m;
            }
        }

        const int gj_s = ng + it.j_sfc, gi_s = ng + it.i_sfc;
        double ts_m = 0.0, sn_m = 0.0;
        for (int e = 0; e < ne; ++e) {
            ts_m += static_cast<double>(tskin(e, gj_s, gi_s));
            sn_m += Kokkos::max(0.0, static_cast<double>(snow(e, gj_s, gi_s)));
        }
        ts_m *= inv_ne; sn_m *= inv_ne;
        const double zen_deg = static_cast<double>(o.aux_param);
        const double fl = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(lm(gj_s, gi_s))));
        const bool had_tskin_sens = (ch == 3) && (it.c_tskin != 0.0);
        if (had_tskin_sens) {
            ts_m = Kokkos::max(200.0, Kokkos::min(340.0, ts_m + 0.8 * fl * dsfc(0, it.j_sfc, it.i_sfc)));
        }
        const double fs = Kokkos::min(1.0, sn_m / 25.0);
        const double em_l = static_cast<double>(em_land(gj_s, gi_s)) +
                            Kokkos::max(0.0, (fs - 0.2) / 0.8) * Kokkos::max(0.0, 0.985 - static_cast<double>(em_land(gj_s, gi_s)));
        const double em_ocean = abi::ocean_ir103_emissivity(zen_deg);
        const double em_sfc = fl * em_l + (1.0 - fl) * em_ocean;

        const VarAbiAllSkyColFetcher fetch{a, d_col};
        const VarAbiRadBuf buf{a, d_dn, d_up};
        const VarAbiAllSkyJacWriter writer{a, it.abi_idx, d_col, d_jpi, d_jth, d_jqv};
        double dT_skin_k = 0.0;
        const double bt_cur = abi::eval_column_bt_and_jacobian_allsky_stream(
            ch, nz, fetch, ts_m, em_sfc, zen_deg, buf, writer, dT_skin_k);

        const double bt_obs = static_cast<double>(o.value);
        const double t_mid = (t_mid_w > 1.0e-6) ? (t_mid_sum / t_mid_w) : 255.0;
        it.c_tskin     = had_tskin_sens ? (dT_skin_k * (0.8 * fl)) : 0.0;
        it.abi_pred[0] = 1.0;
        it.abi_pred[1] = (ch == 3) ? 0.0 : ((pw_col - 20.0) / 20.0);
        it.abi_pred[2] = (ch == 3) ? 0.0 : ((t_mid - 255.0) / 15.0);
        it.abi_pred[3] = abi::zenith_deg_to_secant(zen_deg) - 1.0;
        it.innov       = bt_obs - bt_cur;
        d_obs(m)       = it;
    });
}

// Re-evaluate nonlinear GPS-RO bending angle & re-linearize column Jacobians
// around updated trajectory x_k = x_b + dx_cur (0 B per-level stack arrays!).
void re_eval_accepted_gpsro_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                                const VarPhys& dx_cur,
                                const View1D<da::Observation>& d_in_acc,
                                const View1D<int>& d_ro_acc_idx,
                                int n_ro,
                                const View1D<VarObsItem>& d_obs,
                                const View2D<double>& d_jpi,
                                const View2D<double>& d_jth,
                                const View2D<double>& d_jqv) {
    if (n_ro <= 0) return;
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double cp_rd = double(phys::cp) / double(phys::Rd);
    const double p0_d  = double(phys::p0);

    View3D<double> d_col("var3d.rocol_re", n_ro, nz, 7);

    auto z_s   = grid.z_s;
    auto thbar = ref.theta_bar; auto pibar = ref.pi_bar;
    auto thp   = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;
    auto df3   = dx_cur.f3;

    Kokkos::parallel_for("var3d.re_eval_gpsro", n_ro, KOKKOS_LAMBDA(int a) {
        const int m = d_ro_acc_idx(a);
        const da::Observation o = d_in_acc(m);
        VarObsItem it = d_obs(m);
        const int jac_a = it.abi_idx;
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};
        const int jjs[2] = {it.j0, it.j1}, iis[2] = {it.i0, it.i1};
        const double whs[4] = {(1.0 - it.wy) * (1.0 - it.wx), (1.0 - it.wy) * it.wx,
                               it.wy * (1.0 - it.wx), it.wy * it.wx};

        for (int k = 0; k < nz; ++k) {
            double th_m = 0.0, pi_m = 0.0, qv_m = 0.0, z_m = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double e_th = 0.0, e_pi = 0.0, e_qv = 0.0;
                for (int e = 0; e < ne; ++e) {
                    e_th += static_cast<double>(thp(e, k, gj, gi));
                    e_pi += static_cast<double>(pip(e, k, gj, gi));
                    e_qv += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                }
                const double w = whf[c];
                th_m += w * (static_cast<double>(thbar(k, gj, gi)) + e_th * inv_ne);
                pi_m += w * Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)) + e_pi * inv_ne);
                qv_m += w * (e_qv * inv_ne);
                z_m  += w * static_cast<double>(z_s(k, gj, gi));
            }
            double dpi_k = 0.0, dth_k = 0.0, dqv_k = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int cj = jjs[c >> 1], ci = iis[c & 1];
                dpi_k += whs[c] * df3(0, k, cj, ci);
                dth_k += whs[c] * df3(1, k, cj, ci);
                dqv_k += whs[c] * df3(2, k, cj, ci);
            }
            pi_m = Kokkos::max(0.05, pi_m + dpi_k);
            th_m = Kokkos::max(150.0, th_m + dth_k);
            qv_m = Kokkos::max(0.0, qv_m + dqv_k);
            const double T_k    = th_m * pi_m;
            const double P_k    = p0_d * Kokkos::pow(pi_m, cp_rd);
            const double dP_dpi = cp_rd * P_k / pi_m;
            d_col(a, k, 0) = T_k;
            d_col(a, k, 1) = qv_m;
            d_col(a, k, 2) = P_k;
            d_col(a, k, 3) = z_m;
            d_col(a, k, 4) = th_m;
            d_col(a, k, 5) = pi_m;
            d_col(a, k, 6) = dP_dpi;
            d_jpi(jac_a, k) = 0.0;
            d_jth(jac_a, k) = 0.0;
            d_jqv(jac_a, k) = 0.0;
        }

        const double a_tgt = sat::GPSROOperator::impact_height_to_param(static_cast<double>(o.z_m));
        const VarGpsroColFetcher fetch{a, d_col};
        const VarGpsroAdjWriter writer{a, jac_a, d_col, d_jpi, d_jth, d_jqv};
        const double alpha_cur = sat::GPSROOperator::eval_bending_angle_adj_stream(
            nz, fetch, a_tgt, 1.0, writer);
        it.innov = static_cast<double>(o.value) - alpha_cur;
        d_obs(m) = it;
    });
}

// Re-evaluate nonlinear All-Sky Microwave Tb & re-linearize column Jacobians
// around updated trajectory x_k = x_b + dx_cur (0 B per-level stack arrays!).
void re_eval_accepted_mw_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                             const VarPhys& dx_cur,
                             const View1D<da::Observation>& d_in_acc,
                             const View1D<int>& d_mw_acc_idx,
                             int n_mw,
                             const View1D<VarObsItem>& d_obs,
                             const View2D<double>& d_jpi,
                             const View2D<double>& d_jth,
                             const View2D<double>& d_jqv) {
    if (n_mw <= 0) return;
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double cp_rd = double(phys::cp) / double(phys::Rd);

    View3D<double> d_col("var3d.mwcol_re", n_mw, nz, 9);
    View2D<double> d_dn("var3d.mwdn_re", n_mw, nz);
    View2D<double> d_up("var3d.mwup_re", n_mw, nz);

    auto dz_s   = grid.dz_s;
    auto thbar  = ref.theta_bar; auto pibar = ref.pi_bar; auto rhobar = ref.rho_bar;
    auto thp    = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;
    auto qc     = state.qc; auto qi = state.qi; auto qr = state.qr;
    const bool has_2cat = state.has_p3_2cat();
    auto qi2    = state.qi2;
    auto tskin  = state.sfc.t_skin; auto lm = state.sfc.land_mask;
    auto u10m   = state.sfc.u10m;   auto v10m = state.sfc.v10m;
    auto ice_v  = state.sfc.ice_frac; auto snow_v = state.sfc.snow_swe;
    auto df3    = dx_cur.f3; auto dsfc = dx_cur.sfc;

    Kokkos::parallel_for("var3d.re_eval_mw", n_mw, KOKKOS_LAMBDA(int a) {
        const int m = d_mw_acc_idx(a);
        const da::Observation o = d_in_acc(m);
        VarObsItem it = d_obs(m);
        const int ch = it.mw_ch;
        const int jac_a = it.abi_idx;
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};
        const int jjs[2] = {it.j0, it.j1}, iis[2] = {it.i0, it.i1};
        const double whs[4] = {(1.0 - it.wy) * (1.0 - it.wx), (1.0 - it.wy) * it.wx,
                               it.wy * (1.0 - it.wx), it.wy * it.wx};

        double pw_col = 0.0;
        double t_mid_sum = 0.0, t_mid_w = 0.0;
        for (int k = 0; k < nz; ++k) {
            double th_m = 0.0, pi_m = 0.0, qv_m = 0.0, qc_m = 0.0, qi_m = 0.0, qr_m = 0.0, am_m = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double e_th = 0.0, e_pi = 0.0, e_qv = 0.0, e_qc = 0.0, e_qi = 0.0, e_qr = 0.0;
                for (int e = 0; e < ne; ++e) {
                    e_th += static_cast<double>(thp(e, k, gj, gi));
                    e_pi += static_cast<double>(pip(e, k, gj, gi));
                    e_qv += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                    e_qc += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(e, k, gj, gi))));
                    double qik = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(e, k, gj, gi))));
                    if (has_2cat) qik += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(e, k, gj, gi))));
                    e_qi += qik;
                    e_qr += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qr(e, k, gj, gi))));
                }
                const double w = whf[c];
                th_m += w * (static_cast<double>(thbar(k, gj, gi)) + e_th * inv_ne);
                pi_m += w * Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)) + e_pi * inv_ne);
                qv_m += w * (e_qv * inv_ne);
                qc_m += w * (e_qc * inv_ne);
                qi_m += w * (e_qi * inv_ne);
                qr_m += w * (e_qr * inv_ne);
                am_m += w * (static_cast<double>(rhobar(k, gj, gi)) * static_cast<double>(dz_s(k, gj, gi)));
            }
            double dpi_k = 0.0, dth_k = 0.0, dqv_k = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int cj = jjs[c >> 1], ci = iis[c & 1];
                dpi_k += whs[c] * df3(0, k, cj, ci);
                dth_k += whs[c] * df3(1, k, cj, ci);
                dqv_k += whs[c] * df3(2, k, cj, ci);
            }
            pi_m = Kokkos::max(0.05, pi_m + dpi_k);
            th_m = Kokkos::max(150.0, th_m + dth_k);
            qv_m = Kokkos::max(0.0, qv_m + dqv_k);
            const double T_k  = th_m * pi_m;
            const double pf_k = Kokkos::pow(pi_m, cp_rd);
            d_col(a, k, 0) = T_k;
            d_col(a, k, 1) = qv_m;
            d_col(a, k, 2) = qc_m;
            d_col(a, k, 3) = qi_m;
            d_col(a, k, 4) = pf_k;
            d_col(a, k, 5) = am_m;
            d_col(a, k, 6) = th_m;
            d_col(a, k, 7) = pi_m;
            d_col(a, k, 8) = qr_m;
            d_jpi(jac_a, k) = 0.0;
            d_jth(jac_a, k) = 0.0;
            d_jqv(jac_a, k) = 0.0;
            pw_col += qv_m * am_m;
            if (pf_k >= 0.30 && pf_k <= 0.70) {
                t_mid_sum += T_k * am_m;
                t_mid_w   += am_m;
            }
        }

        const int gj_s = ng + it.j_sfc, gi_s = ng + it.i_sfc;
        double ts_m = 0.0, u10_m = 0.0, v10_m = 0.0;
        for (int e = 0; e < ne; ++e) {
            ts_m  += static_cast<double>(tskin(e, gj_s, gi_s));
            u10_m += static_cast<double>(u10m(e, gj_s, gi_s));
            v10_m += static_cast<double>(v10m(e, gj_s, gi_s));
        }
        ts_m  *= inv_ne;
        u10_m *= inv_ne;
        v10_m *= inv_ne;
        const double fl      = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(lm(gj_s, gi_s))));
        const double wspd10  = Kokkos::sqrt(u10_m * u10_m + v10_m * v10_m);
        const double zen_deg = static_cast<double>(o.aux_param);
        const bool is_conical = (o.source_class == static_cast<int>(da::ObsSourceClass::MwConical));
        if (fl <= 0.01) {
            ts_m = Kokkos::max(200.0, Kokkos::min(340.0, ts_m + 0.8 * fl * dsfc(0, it.j_sfc, it.i_sfc)));
        }

        const VarAbiAllSkyColFetcher fetch{a, d_col};
        const VarAbiRadBuf buf{a, d_dn, d_up};
        const VarMwAllSkyJacWriter writer{a, jac_a, d_col, d_jth, d_jqv};
        double dT_skin_k = 0.0;
        const double tb_cur = sat::MicrowaveSounderOp::eval_column_tb_and_jacobian_allsky_stream(
            ch, nz, fetch, ts_m, zen_deg, wspd10, fl, buf, writer, dT_skin_k, -1.0, is_conical);

        const double t_mid = (t_mid_w > 1.0e-6) ? (t_mid_sum / t_mid_w) : 255.0;
        it.c_tskin     = (fl > 0.01) ? 0.0 : (dT_skin_k * (0.8 * fl));
        it.abi_pred[0] = 1.0;
        it.abi_pred[1] = (pw_col - 20.0) / 20.0;
        it.abi_pred[2] = (t_mid - 255.0) / 15.0;
        it.abi_pred[3] = abi::zenith_deg_to_secant(zen_deg) - 1.0;
        it.innov       = static_cast<double>(o.value) - tb_cur;
        d_obs(m)       = it;
    });
}

// Unified staggered velocity increment kernel (Axis 0 = u-faces, Axis 1 = v-faces; periodic-aware & mask-isolated)
template <int Axis>
void apply_staggered_vel_gpu(const Grid& grid, const ReferenceState& ref, const VarAux& aux,
                             const VarPhys& dx, bool has_syn, bool has_sfc, State& state,
                             const View2D<float>& d_inv_u10_fac,
                             int e_limit = -1, bool taper_syn_wind = true, bool coast_block = true) {
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int nz_act = (aux.nz > 0 && aux.nz < nz) ? aux.nz : nz;
    const bool do_top_taper = (aux.pass2_meso_mode && nz_act < nz);
    const int k_taper_start = (nz_act > 5) ? (nz_act - 5) : 0;
    const double inv_taper_span = 1.0 / static_cast<double>(std::max(1, (nz_act - 1) - k_taper_start));
    const int ne = state.n_ens;
    const int ne_apply = (e_limit > 0 && e_limit < ne) ? e_limit : ne;
    const float inv_ne_f = 1.0f / static_cast<float>(std::max(1, ne));
    const int ny_s = aux.ny_s, nx_s = aux.nx_s;
    const double dx_f = aux.dx, dy_f = aux.dy, dx_s = aux.dx_s, dy_s = aux.dy_s;
    const bool per = (Axis == 0) ? (grid.cfg.bc_x == BoundaryType::Periodic)
                                 : (grid.cfg.bc_y == BoundaryType::Periodic);
    const bool open_x = (grid.cfg.bc_x != BoundaryType::Periodic) && (nx >= 40);
    const bool open_y = (grid.cfg.bc_y != BoundaryType::Periodic) && (ny >= 40);
    const int n0 = (Axis == 0) ? ny : (ny + 1);
    const int n1 = (Axis == 0) ? (nx + 1) : nx;
    constexpr int syn_comp = (Axis == 0) ? 3 : 4;
    constexpr int pbl_comp = (Axis == 0) ? 2 : 3;

    auto z_s = grid.z_s; auto z_w = grid.z_w; auto thbar = ref.theta_bar;
    auto lm = state.sfc.land_mask; auto z0l = state.sfc.z0_land; auto thp = state.theta_p;
    auto vel = (Axis == 0) ? state.u : state.v;
    auto d_f3 = dx.f3; auto d_sfc = dx.sfc;
    auto lm_syn = aux.lm_syn;

    Kokkos::parallel_for(
        (Axis == 0) ? "var3d.apply_u" : "var3d.apply_v",
        make_policy_2d(n0, n1),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            int jl, jr, il, ir;
            if (Axis == 0) {
                jl = jr = j;
                il = (i > 0) ? (i - 1) : (per ? (nx - 1) : 0);
                ir = (i < nx) ? i : (per ? 0 : (nx - 1));
            } else {
                il = ir = i;
                jl = (j > 0) ? (j - 1) : (per ? (ny - 1) : 0);
                jr = (j < ny) ? j : (per ? 0 : (ny - 1));
            }
            const int gjl = ng + jl, gjr = ng + jr, gil = ng + il, gir = ng + ir;
            const double xm_l = (static_cast<double>(il) + 0.5) * dx_f;
            const double xm_r = (static_cast<double>(ir) + 0.5) * dx_f;
            const double ym_l = (static_cast<double>(jl) + 0.5) * dy_f;
            const double ym_r = (static_cast<double>(jr) + 0.5) * dy_f;
            const int lnd_l   = (static_cast<double>(lm(gjl, gil)) >= 0.5) ? 1 : 0;
            const int lnd_r   = (static_cast<double>(lm(gjr, gir)) >= 0.5) ? 1 : 0;

            const bool same_mask = (!coast_block) || (lnd_l == lnd_r);
            const double t_f = (has_sfc && same_mask)
                                   ? (0.5 * (d_sfc(pbl_comp, jl, il) + d_sfc(pbl_comp, jr, ir)))
                                   : 0.0;
            const bool do_pbl = (Kokkos::abs(t_f) > 1.0e-12);
            const float z_pbl = do_pbl ? oi_compute_zpbl_eff(nz, ne, gjl, gil, inv_ne_f, z_s, z_w, thbar, thp) : 400.0f;
            const float inv_z2 = 1.0f / (z_pbl * z_pbl);
            const float z_cut  = 3.0f * z_pbl;
            const bool has_inv_u10 = (d_inv_u10_fac.extent_int(0) == ny && d_inv_u10_fac.extent_int(1) == nx);
            const float inv_u10_face = has_inv_u10
                                           ? (0.5f * (d_inv_u10_fac(jl, il) + d_inv_u10_fac(jr, ir)))
                                           : 0.0f;

            double w_lbc = 1.0;
            if (open_x) {
                const int d_x = Kokkos::min(il, (nx - 1) - ir);
                if (d_x < 8) {
                    const double s = Kokkos::sin(0.5 * 3.14159265358979323846 * (static_cast<double>(d_x) / 8.0));
                    w_lbc = Kokkos::min(w_lbc, s * s);
                }
            }
            if (open_y) {
                const int d_y = Kokkos::min(jl, (ny - 1) - jr);
                if (d_y < 8) {
                    const double s = Kokkos::sin(0.5 * 3.14159265358979323846 * (static_cast<double>(d_y) / 8.0));
                    w_lbc = Kokkos::min(w_lbc, s * s);
                }
            }
            if (w_lbc <= 0.0) return;

            for (int k = 0; k < nz; ++k) {
                const float z_agl = Kokkos::max(0.0f, 0.5f * static_cast<float>(
                    (z_s(k, gjl, gil) - z_w(0, gjl, gil)) + (z_s(k, gjr, gir) - z_w(0, gjr, gir))));
                const double z_agl_d = static_cast<double>(z_agl);
                // Smoothly taper synoptic upper-air wind increments to 0 below 100 m AGL (smoothstep 100..600 m)
                // so nocturnal VAD/RAOB LLJ obs constrain 100-400 m while protecting the surface layer (k=0).
                const double t_syn = Kokkos::max(0.0, Kokkos::min(1.0, (z_agl_d - 100.0) / 500.0));
                const double w_syn_pbl = taper_syn_wind ? (t_syn * t_syn * (3.0 - 2.0 * t_syn)) : 1.0;
                double w_face_coast = 1.0;
                if (!same_mask && coast_block) {
                    if (z_agl_d <= 1000.0) {
                        w_face_coast = 0.0;
                    } else if (z_agl_d < 1500.0) {
                        const double tc = (z_agl_d - 1000.0) / 500.0;
                        w_face_coast = tc * tc * (3.0 - 2.0 * tc);
                    }
                }
                double w_top = (k < nz_act) ? 1.0 : 0.0;
                if (do_top_taper && k >= k_taper_start && k < nz_act) {
                    const double ft = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(k - k_taper_start) * inv_taper_span));
                    const double ct = Kokkos::cos(0.5 * 3.14159265358979323846 * ft);
                    w_top = ct * ct;
                }
                const double dv_syn_k = (has_syn && w_top > 0.0 && w_face_coast > 0.0)
                    ? (w_top * w_face_coast * w_syn_pbl * 0.5 *
                       (sample_syn_2d_masked(d_f3, syn_comp, k, xm_l, ym_l, ny_s, nx_s, dx_s, dy_s,
                                             lm_syn, lnd_l, z_agl_d, coast_block) +
                        sample_syn_2d_masked(d_f3, syn_comp, k, xm_r, ym_r, ny_s, nx_s, dx_s, dy_s,
                                             lm_syn, lnd_r, z_agl_d, coast_block)))
                    : 0.0;
                double dv_f = dv_syn_k;
                if (do_pbl && z_agl <= z_cut) {
                    const float sc = oi_most_wind_scale(gjl, gil, z_agl, lm, z0l, (k == 0) ? inv_u10_face : 0.0f);
                    const double dv_pbl_k = static_cast<double>(Kokkos::exp(-(z_agl * z_agl) * inv_z2) * sc) * t_f;
                    dv_f += pbl_overlap_resid(dv_pbl_k, dv_syn_k);
                }
                dv_f = Kokkos::max(-20.0, Kokkos::min(20.0, w_lbc * dv_f));
                if (dv_f != 0.0) {
                    for (int e = 0; e < ne_apply; ++e) vel(e, k, gj, gi) += static_cast<Real>(dv_f);
                }
            }
        });
}

// NVCC-safe device smoothstep helper (avoids nested lambda inside KOKKOS_LAMBDA)
ECHO_INLINE double smoothstep01_dev(double lo, double hi, double x) {
    const double t = Kokkos::max(0.0, Kokkos::min(1.0, (x - lo) / Kokkos::max(1.0e-6, hi - lo)));
    return t * t * (3.0 - 2.0 * t);
}

// Apply converged 3D-Var increments (spread-preserving, stability-aware z_pbl, coastal f_land, zero tail cancellation)
void apply_3dvar_increments_gpu(const Grid& grid, const ReferenceState& ref, const VarAux& aux,
                                const VarPhys& dx, bool has_syn, bool has_sfc, State& state,
                                bool wind_inc_member0_only, bool taper_syn_wind,
                                bool coast_block, bool taper_syn_pbl) {
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int nz_act = (aux.nz > 0 && aux.nz < nz) ? aux.nz : nz;
    const bool do_top_taper = (aux.pass2_meso_mode && nz_act < nz);
    const int k_taper_start = (nz_act > 5) ? (nz_act - 5) : 0;
    const double inv_taper_span = 1.0 / static_cast<double>(std::max(1, (nz_act - 1) - k_taper_start));
    const int ne = state.n_ens;
    const float inv_ne_f = 1.0f / static_cast<float>(std::max(1, ne));
    const int ny_s = aux.ny_s, nx_s = aux.nx_s;
    const double dx_f = aux.dx, dy_f = aux.dy, dx_s = aux.dx_s, dy_s = aux.dy_s;
    const double p0_d = double(phys::p0), cp_rd_d = double(phys::cp) / double(phys::Rd);
    const Real T0_r = Real(phys::T0);
    const bool update_sfc_diag = (has_sfc || has_syn);
    const bool open_x = (grid.cfg.bc_x != BoundaryType::Periodic) && (nx >= 40);
    const bool open_y = (grid.cfg.bc_y != BoundaryType::Periodic) && (ny >= 40);

    auto z_s = grid.z_s; auto z_w = grid.z_w;
    auto thbar = ref.theta_bar; auto pibar = ref.pi_bar;
    auto lm = state.sfc.land_mask; auto snow = state.sfc.snow_swe; auto pblh_sfc = state.sfc.pblh;
    auto t2m = state.sfc.t2m; auto q2m = state.sfc.q2m; auto u10m = state.sfc.u10m; auto v10m = state.sfc.v10m;
    auto tskin = state.sfc.t_skin; auto tsoil = state.sfc.t_soil; auto tveg = state.sfc.t_veg;
    auto tsnow0 = state.sfc.t_snow0; auto tsnow1 = state.sfc.t_snow1;
    auto thp = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;
    auto d_f3 = dx.f3; auto d_sfc = dx.sfc;
    auto lm_syn = aux.lm_syn;
    auto sfc_cov = aux.sfc_obs_cov;
    const bool has_sfc_cov = (taper_syn_pbl && sfc_cov.extent_int(0) == 2 &&
                              sfc_cov.extent_int(1) == ny && sfc_cov.extent_int(2) == nx);

    // Precompute exact reciprocal of step_surface's effective u10_fac = spd10 / spd_k0
    // BEFORE u10m/v10m or u/v are modified so u & v share identical isotropic MOST wind scaling.
    View2D<float> d_inv_u10_fac;
    if (has_sfc) {
        d_inv_u10_fac = View2D<float>("var3d.inv_u10_fac", ny, nx);
        auto u_bg = state.u;
        auto v_bg = state.v;
        Kokkos::parallel_for(
            "var3d.precompute_inv_u10_fac", make_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                const int gj = ng + j, gi = ng + i;
                float u10_m = 0.0f, v10_m = 0.0f, u0_m = 0.0f, v0_m = 0.0f;
                for (int e = 0; e < ne; ++e) {
                    u10_m += static_cast<float>(u10m(e, gj, gi));
                    v10_m += static_cast<float>(v10m(e, gj, gi));
                    u0_m  += 0.5f * static_cast<float>(u_bg(e, 0, gj, gi) + u_bg(e, 0, gj, gi + 1));
                    v0_m  += 0.5f * static_cast<float>(v_bg(e, 0, gj, gi) + v_bg(e, 0, gj + 1, gi));
                }
                u10_m *= inv_ne_f; v10_m *= inv_ne_f;
                u0_m  *= inv_ne_f; v0_m  *= inv_ne_f;
                const float spd10 = Kokkos::sqrt(u10_m * u10_m + v10_m * v10_m);
                const float spd0  = Kokkos::sqrt(u0_m * u0_m + v0_m * v0_m);
                d_inv_u10_fac(j, i) = (spd10 >= 0.5f && spd0 >= 0.5f)
                                          ? Kokkos::max(1.0f, Kokkos::min(2.2f, spd0 / spd10))
                                          : 0.0f;
            });
    }

    Kokkos::parallel_for(
        "var3d.apply_scalars", make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            double w_lbc = 1.0;
            if (open_x) {
                const int d_x = Kokkos::min(i, (nx - 1) - i);
                if (d_x < 8) {
                    const double s = Kokkos::sin(0.5 * 3.14159265358979323846 * (static_cast<double>(d_x) / 8.0));
                    w_lbc = Kokkos::min(w_lbc, s * s);
                }
            }
            if (open_y) {
                const int d_y = Kokkos::min(j, (ny - 1) - j);
                if (d_y < 8) {
                    const double s = Kokkos::sin(0.5 * 3.14159265358979323846 * (static_cast<double>(d_y) / 8.0));
                    w_lbc = Kokkos::min(w_lbc, s * s);
                }
            }
            if (w_lbc <= 0.0) return;

            const int gj = ng + j, gi = ng + i;
            const double xm = (static_cast<double>(i) + 0.5) * dx_f;
            const double ym = (static_cast<double>(j) + 0.5) * dy_f;
            const double z0_w = static_cast<double>(z_w(0, gj, gi));
            const int cell_is_land = (static_cast<double>(lm(gj, gi)) >= 0.5) ? 1 : 0;
            const double cov_t = has_sfc_cov ? sfc_cov(0, j, i) : 0.0;
            const double cov_q = has_sfc_cov ? sfc_cov(1, j, i) : 0.0;
            const double z_agl_0 = Kokkos::max(0.0, static_cast<double>(z_s(0, gj, gi)) - z0_w);
            // Screen-level (z = 2 m <= 40 m -> ws_screen == 0) synoptic weight: exact 1:1 apply_H match
            // at assimilated T2m/Q2m stations & over water (cov==1), full synoptic coupling in data-voids (cov==0).
            const double w_syn_t0 = 1.0 - cov_t;
            const double w_syn_q0 = 1.0 - cov_q;

            double dth0_s = 0.0, dqv0_s = 0.0, s_t = 0.0;
            if (has_syn) {
                dth0_s = Kokkos::max(-12.0, Kokkos::min(12.0, w_lbc * w_syn_t0 *
                    sample_syn_2d_masked(d_f3, 1, 0, xm, ym, ny_s, nx_s, dx_s, dy_s, lm_syn, cell_is_land, z_agl_0, coast_block)));
                dqv0_s = Kokkos::max(-0.006, Kokkos::min(0.006, w_lbc * w_syn_q0 *
                    sample_syn_2d_masked(d_f3, 2, 0, xm, ym, ny_s, nx_s, dx_s, dy_s, lm_syn, cell_is_land, z_agl_0, coast_block)));
                double pim0 = 0.0;
                for (int e = 0; e < ne; ++e) pim0 += static_cast<double>(pip(e, 0, gj, gi));
                const double pi0_m = Kokkos::max(0.05, static_cast<double>(pibar(0, gj, gi)) + pim0 * static_cast<double>(inv_ne_f));
                s_t = pi0_m * dth0_s;
            }
            const double t_t = has_sfc ? Kokkos::max(-8.0, Kokkos::min(8.0, w_lbc * d_sfc(0, j, i))) : 0.0;
            const double t_q = has_sfc ? Kokkos::max(-0.004, Kokkos::min(0.004, w_lbc * d_sfc(1, j, i))) : 0.0;
            const double t_u = has_sfc ? Kokkos::max(-12.0, Kokkos::min(12.0, w_lbc * d_sfc(2, j, i))) : 0.0;
            const double t_v = has_sfc ? Kokkos::max(-12.0, Kokkos::min(12.0, w_lbc * d_sfc(3, j, i))) : 0.0;

            // Overlap-free PBL residual (0 for co-located agreement & distant tails -> zero double-count / cancellation!)
            // When taper_syn_pbl is active (n_sfc > 0), w_syn_0 == 0 below 250 m AGL so dt2 == t_t and dq2 == t_q (exact 1:1 apply_H match!).
            const double dt_pbl = pbl_overlap_resid(t_t, s_t);
            const double dq_pbl = pbl_overlap_resid(t_q, dqv0_s);
            const double dt2    = Kokkos::max(-8.0, Kokkos::min(8.0, s_t + dt_pbl));
            const double dq2    = Kokkos::max(-0.004, Kokkos::min(0.004, dqv0_s + dq_pbl));
            const double du10   = t_u;
            const double dv10   = t_v;

            const bool do_pbl_sc = (Kokkos::abs(dt_pbl) > 1.0e-12 || Kokkos::abs(dq_pbl) > 1.0e-14);
            const double z_pbl = static_cast<double>(
                do_pbl_sc ? oi_compute_zpbl_eff(nz, ne, gj, gi, inv_ne_f, z_s, z_w, thbar, thp) : 400.0f);

            // DA-PBL1 (with Leg-1 f_rl guard): Lid-guarded PBL & residual-layer thermodynamic coupling
            double pblh_sum = 0.0;
            for (int e = 0; e < ne; ++e) pblh_sum += static_cast<double>(pblh_sfc(e, gj, gi));
            const double pblh_m = Kokkos::max(120.0, Kokkos::min(1200.0, pblh_sum * static_cast<double>(inv_ne_f)));

            double z_lid = 1150.0;
            double z_lid_aloft = 1150.0;
            double th_0 = 0.0, th_150 = 0.0, th_250 = 0.0;
            bool got_150 = false, got_250 = false;
            double z_prev = 0.0, th_prev = 0.0;
            for (int k = 0; k < nz; ++k) {
                const double z_k = Kokkos::max(0.0, static_cast<double>(z_s(k, gj, gi)) - z0_w);
                double thp_k = 0.0;
                for (int e = 0; e < ne; ++e) thp_k += static_cast<double>(thp(e, k, gj, gi));
                const double th_k = static_cast<double>(thbar(k, gj, gi)) + thp_k * static_cast<double>(inv_ne_f);
                if (k == 0) {
                    th_0 = th_k;
                    th_150 = th_k;
                    th_250 = th_k;
                } else {
                    if (!got_150 && z_k >= 150.0) {
                        const double f = (z_k > z_prev + 1.0e-3) ? ((150.0 - z_prev) / (z_k - z_prev)) : 1.0;
                        th_150 = th_prev + Kokkos::max(0.0, Kokkos::min(1.0, f)) * (th_k - th_prev);
                        got_150 = true;
                    }
                    if (!got_250 && z_k >= 250.0) {
                        const double f = (z_k > z_prev + 1.0e-3) ? ((250.0 - z_prev) / (z_k - z_prev)) : 1.0;
                        th_250 = th_prev + Kokkos::max(0.0, Kokkos::min(1.0, f)) * (th_k - th_prev);
                        got_250 = true;
                    }
                    if (z_k >= 180.0 && z_k <= 1300.0 && z_lid >= 1150.0) {
                        const double dth_dz = (th_k - th_prev) / Kokkos::max(10.0, z_k - z_prev);
                        if (dth_dz >= 0.0085 && (th_k - th_150) >= 2.2) {
                            z_lid = z_k;
                        }
                    }
                    if (z_k >= 350.0 && z_k <= 1300.0 && z_lid_aloft >= 1150.0) {
                        const double dth_dz = (th_k - th_prev) / Kokkos::max(10.0, z_k - z_prev);
                        if (dth_dz >= 0.0085 && (th_k - th_250) >= 2.2) {
                            z_lid_aloft = z_k;
                        }
                    }
                }
                z_prev = z_k;
                th_prev = th_k;
                if (z_k > 1350.0) break;
            }
            const double dth_sbl = th_250 - th_0;
            const double w_sfc_rad_inv = (cell_is_land != 0) ? smoothstep01_dev(1.0, 2.5, th_150 - th_0) : 0.0;
            const double z_lid_q = z_lid + w_sfc_rad_inv * Kokkos::max(0.0, z_lid_aloft - z_lid);
            const double f_rl = (cell_is_land != 0) ? (1.0 - smoothstep01_dev(3.0, 6.5, dth_sbl)) : 0.0;
            const double h_t_raw   = z_pbl + f_rl * Kokkos::max(0.0, 0.85 * pblh_m - z_pbl);
            const double h_t_eff   = Kokkos::min(0.82 * z_lid, Kokkos::max(240.0, Kokkos::min(820.0, h_t_raw)));
            // Decouple nocturnal land moisture projection depth from shallow radiative thermal inversions
            // (retaining a 420 m residual-layer floor below the elevated synoptic subsidence lid z_lid_q).
            const double h_q_floor = (cell_is_land != 0) ? Kokkos::max(h_t_eff, 420.0) : h_t_eff;
            const double h_q_rl    = Kokkos::max(420.0, Kokkos::min(720.0, 1.35 * pblh_m));
            const double h_q_eff   = Kokkos::min(0.82 * z_lid_q, h_q_floor + f_rl * Kokkos::max(0.0, h_q_rl - h_q_floor));
            const double z_top_t = Kokkos::min(z_lid, Kokkos::max(450.0, Kokkos::min(960.0, 2.2 * h_t_eff)));
            const double z_top_q = Kokkos::min(z_lid_q, Kokkos::max(450.0, Kokkos::min(1080.0, 1.55 * h_q_eff)));
            const double z_lo_t  = Kokkos::max(40.0, Kokkos::min(180.0, 0.35 * z_top_t));
            const double z_lo_q  = Kokkos::max(40.0, Kokkos::min(220.0, 0.40 * z_top_q));

            const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), lm(gj, gi)));
            const bool has_land_tile = (f_land > Real(0.01));

            for (int e = 0; e < ne; ++e) {
                if (update_sfc_diag) {
                    if (dt2 != 0.0) {
                        t2m(e, gj, gi) += static_cast<Real>(dt2);
                        if (has_land_tile) {
                            const bool has_snow = (snow(e, gj, gi) > Real(1.0));
                            // Fractional snow melting cap matching load_init_netcdf
                            const Real f_sn = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), snow(e, gj, gi) / Real(25.0)));
                            const Real t_snow_cap = (f_sn >= Real(0.999)) ? T0_r : (T0_r + (Real(1.0) - f_sn) * Real(66.85));
                            const Real t_soil_cap = has_snow ? t_snow_cap : Real(340.0);
                            const Real t_skin_cap = (f_land > Real(0.99)) ? t_soil_cap : Real(340.0);
                            const Real dts_da = static_cast<Real>((has_snow ? 0.95 : 0.75) * dt2);
                            const Real dts_s0 = static_cast<Real>((has_snow ? 0.75 : 0.60) * dt2);
                            tskin(e, gj, gi) = Kokkos::max(
                                Real(200.0), Kokkos::min(t_skin_cap, tskin(e, gj, gi) + f_land * dts_da));
                            tsoil(e, 0, gj, gi) = Kokkos::max(
                                Real(200.0), Kokkos::min(t_soil_cap, tsoil(e, 0, gj, gi) + dts_s0));
                            if (has_snow) {
                                if (tsnow0(e, gj, gi) > Real(150.0)) {
                                    tsnow0(e, gj, gi) = Kokkos::max(
                                        Real(200.0), Kokkos::min(T0_r, tsnow0(e, gj, gi) + dts_da));
                                }
                                if (tsnow1(e, gj, gi) > Real(150.0)) {
                                    tsnow1(e, gj, gi) = Kokkos::max(
                                        Real(200.0), Kokkos::min(T0_r, tsnow1(e, gj, gi) + Real(0.5) * dts_da));
                                }
                            }
                            if (tveg(e, gj, gi) > Real(150.0)) {
                                tveg(e, gj, gi) = Kokkos::max(
                                    Real(200.0), Kokkos::min(Real(340.0), tveg(e, gj, gi) + dts_da));
                            }
                        }
                    }
                    if (dq2 != 0.0) {
                        const double q2_o = Kokkos::max(0.0, static_cast<double>(q2m(e, gj, gi)));
                        double q2_n = Kokkos::max(0.0, q2_o + dq2);
                        if (dq2 > 0.0) {
                            const double pi0_e = Kokkos::max(0.05, static_cast<double>(pibar(0, gj, gi) + pip(e, 0, gj, gi)));
                            const double t2_e  = Kokkos::max(180.0, Kokkos::min(340.0, static_cast<double>(t2m(e, gj, gi))));
                            const double qcap2 = 0.98 * calc_qsat_eff_dev(t2_e, p0_d * Kokkos::pow(pi0_e, cp_rd_d));
                            if (q2_n > qcap2) q2_n = Kokkos::max(q2_o, qcap2);
                        }
                        q2m(e, gj, gi) = static_cast<Real>(q2_n);
                    }
                    if (du10 != 0.0) u10m(e, gj, gi) += static_cast<Real>(du10);
                    if (dv10 != 0.0) v10m(e, gj, gi) += static_cast<Real>(dv10);
                }

                for (int k = 0; k < nz; ++k) {
                    const double z_agl_d = Kokkos::max(0.0, static_cast<double>(z_s(k, gj, gi)) - z0_w);
                    const double lid_gate_t = (z_agl_d >= z_lid) ? 0.0 : (1.0 - smoothstep01_dev(0.80 * z_lid, z_lid, z_agl_d));
                    const double lid_gate_q = (z_agl_d >= z_lid_q) ? 0.0 : (1.0 - smoothstep01_dev(0.80 * z_lid_q, z_lid_q, z_agl_d));
                    const double rt_p = z_agl_d / h_t_eff;
                    const double rq_p = z_agl_d / h_q_eff;
                    const double pbl_wt = (do_pbl_sc && lid_gate_t > 0.0) ? (lid_gate_t * Kokkos::exp(-(rt_p * rt_p))) : 0.0;
                    const double pbl_wq = (do_pbl_sc && lid_gate_q > 0.0) ? (lid_gate_q * Kokkos::exp(-(rq_p * rq_p))) : 0.0;
                    const double wsk_t = (z_agl_d <= 40.0) ? 0.0 : smoothstep01_dev(z_lo_t, z_top_t, z_agl_d);
                    const double wsk_q = (z_agl_d <= 40.0) ? 0.0 : smoothstep01_dev(z_lo_q, z_top_q, z_agl_d);
                    const double w_syn_tk = 1.0 - cov_t * (1.0 - wsk_t);
                    const double w_syn_qk = 1.0 - cov_q * (1.0 - wsk_q);
                    const double pi_k = Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi) + pip(e, k, gj, gi)));
                    double w_top = (k < nz_act) ? 1.0 : 0.0;
                    if (do_top_taper && k >= k_taper_start && k < nz_act) {
                        const double ft = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(k - k_taper_start) * inv_taper_span));
                        const double ct = Kokkos::cos(0.5 * 3.14159265358979323846 * ft);
                        w_top = ct * ct;
                    }
                    const double dth_s = (has_syn && w_top > 0.0)
                        ? Kokkos::max(-12.0, Kokkos::min(12.0, w_top * w_lbc * w_syn_tk *
                              sample_syn_2d_masked(d_f3, 1, k, xm, ym, ny_s, nx_s, dx_s, dy_s, lm_syn, cell_is_land, z_agl_d, coast_block)))
                        : 0.0;
                    const double dpi_s = (has_syn && w_top > 0.0)
                        ? Kokkos::max(-0.003, Kokkos::min(0.003, w_top * w_lbc *
                              sample_syn_2d_masked(d_f3, 0, k, xm, ym, ny_s, nx_s, dx_s, dy_s, lm_syn, cell_is_land, z_agl_d, coast_block)))
                        : 0.0;
                    const double dqv_s = (has_syn && w_top > 0.0)
                        ? Kokkos::max(-0.006, Kokkos::min(0.006, w_top * w_lbc * w_syn_qk *
                              sample_syn_2d_masked(d_f3, 2, k, xm, ym, ny_s, nx_s, dx_s, dy_s, lm_syn, cell_is_land, z_agl_d, coast_block)))
                        : 0.0;
                    const double dth_k = dth_s + pbl_wt * dt_pbl / pi_k;
                    const double dqv_k = dqv_s + pbl_wq * dq_pbl;

                    if (dth_k != 0.0) thp(e, k, gj, gi) += static_cast<Real>(dth_k);
                    if (dpi_s != 0.0) pip(e, k, gj, gi) += static_cast<Real>(dpi_s);
                    if (dqv_k != 0.0) {
                        const double pi_n = Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi) + pip(e, k, gj, gi)));
                        const double T_n  = static_cast<double>(thbar(k, gj, gi) + thp(e, k, gj, gi)) * pi_n;
                        const double qcap_rh = (k == 0) ? 0.975 : ((z_agl_d < 400.0) ? 0.97 : 0.94);
                        const double qcap = qcap_rh * calc_qsat_eff_dev(T_n, p0_d * Kokkos::pow(pi_n, cp_rd_d));
                        const double qv_o = Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                        double qv_n = Kokkos::max(0.0, qv_o + dqv_k);
                        if (dqv_k > 0.0 && qv_n > qcap) qv_n = Kokkos::max(qv_o, qcap);
                        qv(e, k, gj, gi) = static_cast<Real>(qv_n);
                    }
                }
            }
        });

    const int vel_e_lim = wind_inc_member0_only ? 1 : -1;
    apply_staggered_vel_gpu<0>(grid, ref, aux, dx, has_syn, has_sfc, state, d_inv_u10_fac, vel_e_lim, taper_syn_wind, coast_block);
    apply_staggered_vel_gpu<1>(grid, ref, aux, dx, has_syn, has_sfc, state, d_inv_u10_fac, vel_e_lim, taper_syn_wind, coast_block);
}


}  // namespace echo::io::det3dvar
