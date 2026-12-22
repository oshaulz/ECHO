#include "dynamics/gale/gale_hazards.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

namespace echo::gale {

static_assert(std::is_trivial_v<detail::HailSeedCandidate> &&
                  std::is_standard_layout_v<detail::HailSeedCandidate>,
              "HailSeedCandidate must be a trivial standard-layout POD for GPU Views");
static_assert(std::is_trivial_v<detail::HailParticleDev> &&
                  std::is_standard_layout_v<detail::HailParticleDev>,
              "HailParticleDev must be a trivial standard-layout POD for GPU Views");
static_assert(std::is_trivial_v<detail::HailStepOutput> &&
                  std::is_standard_layout_v<detail::HailStepOutput>,
              "HailStepOutput must be a trivial standard-layout POD for GPU Views");

namespace {

ECHO_INLINE double wrap_or_clamp_dev(double coord, double length, bool periodic) {
    if (length <= 0.0) return 0.0;
    if (periodic) {
        double r = coord - length * Kokkos::floor(coord / length);
        if (r < 0.0) r += length;
        if (r >= length) r = 0.0;
        return r;
    }
    return Kokkos::fmax(0.0, Kokkos::fmin(length - 1.0e-6, coord));
}

ECHO_INLINE int wrap_or_clamp_idx_dev(int idx, int n, bool periodic) {
    if (n <= 1) return 0;
    if (periodic) {
        int r = idx % n;
        return (r < 0) ? (r + n) : r;
    }
    return (idx < 0) ? 0 : ((idx > n - 1) ? (n - 1) : idx);
}

inline Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>
make_haz_policy_2d(int ny, int nx) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    const int ty = (ny < 4) ? ((ny > 0) ? ny : 1) : 4;
    const int tx = (nx < 32) ? ((nx > 0) ? nx : 1) : 32;
    return Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
        {0, 0}, {ny, nx}, {ty, tx});
#else
    return Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
        {0, 0}, {ny, nx});
#endif
}

inline Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>
make_haz_policy_3d(int nz, int ny, int nx) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    const int ty = (ny < 4) ? ((ny > 0) ? ny : 1) : 4;
    const int tx = (nx < 32) ? ((nx > 0) ? nx : 1) : 32;
    return Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
        {0, 0, 0}, {nz, ny, nx}, {1, ty, tx});
#else
    return Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
        {0, 0, 0}, {nz, ny, nx});
#endif
}

struct DevSampledState {
    double u;
    double v;
    double w;
    double T;
    double p;
    double rho;
    double qv;
    double qc;
    double qr;
    double qi;
};

ECHO_INLINE double sample_z_sfc_dev(
    double x_m, double y_m,
    int nx, int ny, int ng,
    double dx, double dy, double lx, double ly,
    bool per_x, bool per_y,
    const Grid::MetricView& z_w) {
    const double xw = wrap_or_clamp_dev(x_m, lx, per_x);
    const double yw = wrap_or_clamp_dev(y_m, ly, per_y);
    const double fi = xw / dx - 0.5;
    const double fj = (ny > 1) ? (yw / dy - 0.5) : 0.0;
    const int i0_raw = static_cast<int>(Kokkos::floor(fi));
    const int j0_raw = static_cast<int>(Kokkos::floor(fj));
    const double wx  = Kokkos::fmax(0.0, Kokkos::fmin(1.0, fi - i0_raw));
    const double wy  = (ny > 1) ? Kokkos::fmax(0.0, Kokkos::fmin(1.0, fj - j0_raw)) : 0.0;

    const int gi0 = ng + wrap_or_clamp_idx_dev(i0_raw, nx, per_x);
    const int gi1 = ng + wrap_or_clamp_idx_dev(i0_raw + 1, nx, per_x);
    const int gj0 = ng + wrap_or_clamp_idx_dev(j0_raw, ny, per_y);
    const int gj1 = ng + wrap_or_clamp_idx_dev(j0_raw + 1, ny, per_y);

    const double v00 = static_cast<double>(z_w(0, gj0, gi0));
    const double v10 = static_cast<double>(z_w(0, gj0, gi1));
    const double v01 = static_cast<double>(z_w(0, gj1, gi0));
    const double v11 = static_cast<double>(z_w(0, gj1, gi1));
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) +
           wy * ((1.0 - wx) * v01 + wx * v11);
}

ECHO_INLINE void accum_cell_dev(
    int e, int k, int gj, int gi, double wgt,
    const ReferenceState::RefView& theta_bar,
    const ReferenceState::RefView& pi_bar,
    const View4D<Real>& u,
    const View4D<Real>& v,
    const View4D<Real>& w,
    const View4D<Real>& theta_p,
    const View4D<Real>& pi_p,
    const View4D<Real>& qv,
    const View4D<StorageReal>& qc,
    const View4D<StorageReal>& qr,
    const View4D<StorageReal>& qi,
    bool has_2cat,
    const View4D<StorageReal>& qi2,
    DevSampledState& out) {
    const double uc = 0.5 * (static_cast<double>(u(e, k, gj, gi)) +
                             static_cast<double>(u(e, k, gj, gi + 1)));
    const double vc = 0.5 * (static_cast<double>(v(e, k, gj, gi)) +
                             static_cast<double>(v(e, k, gj + 1, gi)));
    const double wc = 0.5 * (static_cast<double>(w(e, k, gj, gi)) +
                             static_cast<double>(w(e, k + 1, gj, gi)));
    const double th_tot = static_cast<double>(theta_bar(k, gj, gi)) +
                          static_cast<double>(theta_p(e, k, gj, gi));
    const double pi_tot = Kokkos::fmax(0.05, static_cast<double>(pi_bar(k, gj, gi)) +
                                                 static_cast<double>(pi_p(e, k, gj, gi)));
    const double qv_val = Kokkos::fmax(0.0, static_cast<double>(qv(e, k, gj, gi)));
    const double t_val  = th_tot * pi_tot;
    const double p_val  = phys::p0 * Kokkos::pow(pi_tot, phys::cp / phys::Rd);
    const double tv_val = t_val * (1.0 + phys::rv_rd_m1 * qv_val);
    const double rho_val = p_val / (phys::Rd * Kokkos::fmax(100.0, tv_val));
    const double qc_val = Kokkos::fmax(0.0, static_cast<double>(static_cast<float>(qc(e, k, gj, gi))));
    const double qr_val = Kokkos::fmax(0.0, static_cast<double>(static_cast<float>(qr(e, k, gj, gi))));
    const double qi_val = Kokkos::fmax(0.0, static_cast<double>(static_cast<float>(qi(e, k, gj, gi)))) +
                          (has_2cat ? Kokkos::fmax(0.0, static_cast<double>(static_cast<float>(qi2(e, k, gj, gi)))) : 0.0);

    out.u   += wgt * uc;
    out.v   += wgt * vc;
    out.w   += wgt * wc;
    out.T   += wgt * t_val;
    out.p   += wgt * p_val;
    out.rho += wgt * rho_val;
    out.qv  += wgt * qv_val;
    out.qc  += wgt * qc_val;
    out.qr  += wgt * qr_val;
    out.qi  += wgt * qi_val;
}

ECHO_INLINE DevSampledState sample_env_dev(
    double x_m, double y_m, double z_m,
    int nx, int ny, int nz, int ng, int e,
    double dx, double dy, double lx, double ly,
    bool per_x, bool per_y,
    const Grid::MetricView& z_s,
    const ReferenceState::RefView& theta_bar,
    const ReferenceState::RefView& pi_bar,
    const View4D<Real>& u,
    const View4D<Real>& v,
    const View4D<Real>& w,
    const View4D<Real>& theta_p,
    const View4D<Real>& pi_p,
    const View4D<Real>& qv,
    const View4D<StorageReal>& qc,
    const View4D<StorageReal>& qr,
    const View4D<StorageReal>& qi,
    bool has_2cat,
    const View4D<StorageReal>& qi2) {
    const double xw = wrap_or_clamp_dev(x_m, lx, per_x);
    const double yw = wrap_or_clamp_dev(y_m, ly, per_y);
    const double fi = xw / dx - 0.5;
    const double fj = (ny > 1) ? (yw / dy - 0.5) : 0.0;
    const int i0_raw = static_cast<int>(Kokkos::floor(fi));
    const int j0_raw = static_cast<int>(Kokkos::floor(fj));
    const double wx  = Kokkos::fmax(0.0, Kokkos::fmin(1.0, fi - i0_raw));
    const double wy  = (ny > 1) ? Kokkos::fmax(0.0, Kokkos::fmin(1.0, fj - j0_raw)) : 0.0;

    const int i0 = wrap_or_clamp_idx_dev(i0_raw, nx, per_x);
    const int i1 = wrap_or_clamp_idx_dev(i0_raw + 1, nx, per_x);
    const int j0 = wrap_or_clamp_idx_dev(j0_raw, ny, per_y);
    const int j1 = wrap_or_clamp_idx_dev(j0_raw + 1, ny, per_y);

    const int gis[4]   = {ng + i0, ng + i1, ng + i0, ng + i1};
    const int gjs[4]   = {ng + j0, ng + j0, ng + j1, ng + j1};
    const double wt[4] = {(1.0 - wx) * (1.0 - wy), wx * (1.0 - wy),
                          (1.0 - wx) * wy,         wx * wy};

    DevSampledState out = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int c = 0; c < 4; ++c) {
        if (wt[c] <= 0.0) continue;
        const int gj = gjs[c];
        const int gi = gis[c];
        int k0 = 0;
        int k1 = 0;
        double wz = 0.0;
        if (nz > 1) {
            const double z_bot = static_cast<double>(z_s(0, gj, gi));
            const double z_top = static_cast<double>(z_s(nz - 1, gj, gi));
            if (z_m <= z_bot) {
                k0 = 0;
                k1 = 0;
                wz = 0.0;
            } else if (z_m >= z_top) {
                k0 = nz - 1;
                k1 = nz - 1;
                wz = 0.0;
            } else {
                int lo = 0;
                int hi = nz - 1;
                while (hi - lo > 1) {
                    const int mid = (lo + hi) >> 1;
                    if (static_cast<double>(z_s(mid, gj, gi)) <= z_m) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                k0 = lo;
                k1 = lo + 1;
                const double zk0 = static_cast<double>(z_s(k0, gj, gi));
                const double zk1 = static_cast<double>(z_s(k1, gj, gi));
                wz = (z_m - zk0) / Kokkos::fmax(1.0e-6, zk1 - zk0);
            }
        }
        if (k0 == k1) {
            accum_cell_dev(e, k0, gj, gi, wt[c],
                           theta_bar, pi_bar, u, v, w, theta_p, pi_p, qv, qc, qr, qi, has_2cat, qi2, out);
        } else {
            accum_cell_dev(e, k0, gj, gi, wt[c] * (1.0 - wz),
                           theta_bar, pi_bar, u, v, w, theta_p, pi_p, qv, qc, qr, qi, has_2cat, qi2, out);
            accum_cell_dev(e, k1, gj, gi, wt[c] * wz,
                           theta_bar, pi_bar, u, v, w, theta_p, pi_p, qv, qc, qr, qi, has_2cat, qi2, out);
        }
    }
    return out;
}

void launch_compute_convective_2d(
    const Grid& grid, const ReferenceState& ref, const State& state,
    int ens_idx, double dx, double dy, bool per_x, bool per_y,
    const View2D<float>& d_uh, const View2D<float>& d_of) {
    const int nx = grid.cfg.nx;
    const int ny = grid.cfg.ny;
    const int nz = grid.cfg.nz;
    const int ng = grid.cfg.ng;
    const double inv_2dx = 1.0 / (2.0 * dx);
    const double inv_2dy = 1.0 / (2.0 * dy);

    const auto z_s     = grid.z_s;
    const auto z_w     = grid.z_w;
    const auto dz_s    = grid.dz_s;
    const auto msf     = grid.msf;
    const auto rho_bar = ref.rho_bar;
    const View4D<Real> u       = state.u;
    const View4D<Real> v       = state.v;
    const View4D<Real> w       = state.w;

    Kokkos::parallel_for(
        "gale.haz.convective_2d",
        make_haz_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj  = ng + j;
            const int gjm = ng + wrap_or_clamp_idx_dev(j - 1, ny, per_y);
            const int gjp = ng + wrap_or_clamp_idx_dev(j + 1, ny, per_y);
            const int gi  = ng + i;
            const int gim = ng + wrap_or_clamp_idx_dev(i - 1, nx, per_x);
            const int gip = ng + wrap_or_clamp_idx_dev(i + 1, nx, per_x);
            const double z0 = static_cast<double>(z_w(0, gj, gi));

            double uh_sum = 0.0;
            double max_of = 0.0;
            for (int k = 0; k < nz; ++k) {
                const double zagl = static_cast<double>(z_s(k, gj, gi)) - z0;
                if (zagl > 5000.0) break;

                const double wc = 0.5 * (static_cast<double>(w(ens_idx, k, gj, gi)) +
                                         static_cast<double>(w(ens_idx, k + 1, gj, gi)));

                if (zagl >= 2000.0 && wc > 0.0) {
                    const double ve = 0.5 * (static_cast<double>(v(ens_idx, k, gj, gip)) +
                                             static_cast<double>(v(ens_idx, k, gj + 1, gip)));
                    const double vw = 0.5 * (static_cast<double>(v(ens_idx, k, gj, gim)) +
                                             static_cast<double>(v(ens_idx, k, gj + 1, gim)));
                    const double un = 0.5 * (static_cast<double>(u(ens_idx, k, gjp, gi)) +
                                             static_cast<double>(u(ens_idx, k, gjp, gi + 1)));
                    const double us = 0.5 * (static_cast<double>(u(ens_idx, k, gjm, gi)) +
                                             static_cast<double>(u(ens_idx, k, gjm, gi + 1)));
                    const double zeta = static_cast<double>(msf(gj, gi)) *
                                        ((ve - vw) * inv_2dx - (un - us) * inv_2dy);
                    uh_sum += wc * zeta * static_cast<double>(dz_s(k, gj, gi));
                }

                if (zagl <= 3000.0 && wc < 0.0) {
                    const double uc = 0.5 * (static_cast<double>(u(ens_idx, k, gj, gi)) +
                                             static_cast<double>(u(ens_idx, k, gj, gi + 1)));
                    const double vc = 0.5 * (static_cast<double>(v(ens_idx, k, gj, gi)) +
                                             static_cast<double>(v(ens_idx, k, gj + 1, gi)));
                    const double w_dn  = -wc;
                    const double spd_h = Kokkos::sqrt(uc * uc + vc * vc);
                    const double flux  = static_cast<double>(rho_bar(k, gj, gi)) * w_dn * spd_h;
                    max_of = Kokkos::fmax(max_of, flux);
                }
            }
            d_uh(j, i) = static_cast<float>(Kokkos::fmax(0.0, uh_sum));
            d_of(j, i) = static_cast<float>(max_of);
        });
}

int launch_scan_active_tiles(
    int nx, int ny, int ntx, int nty,
    float uh_thresh, float outflow_thresh,
    const View2D<float>& d_uh, const View2D<float>& d_of,
    const View1D<uint8_t>& d_tile_active) {
    const int n_tiles = nty * ntx;
    int active_count = 0;
    Kokkos::parallel_reduce(
        "gale.haz.scan_tiles",
        Kokkos::RangePolicy<ExecSpace>(0, n_tiles),
        KOKKOS_LAMBDA(int tid, int& lcount) {
            const int ty = tid / ntx;
            const int tx = tid - ty * ntx;
            const int j_beg = ty * TILE_N;
            const int j_end = (j_beg + TILE_N < ny) ? (j_beg + TILE_N) : ny;
            const int i_beg = tx * TILE_N;
            const int i_end = (i_beg + TILE_N < nx) ? (i_beg + TILE_N) : nx;

            uint8_t active = 0u;
            for (int j = j_beg; j < j_end && !active; ++j) {
                for (int i = i_beg; i < i_end; ++i) {
                    if (d_uh(j, i) >= uh_thresh || d_of(j, i) >= outflow_thresh) {
                        active = 1u;
                        break;
                    }
                }
            }
            d_tile_active(tid) = active;
            if (active) lcount += 1;
        },
        active_count);
    return active_count;
}

void launch_interp_active_tiles(
    int chunk_n, int nx, int ny, int ntx,
    double dx, double dy, double sub_dx, double sub_dy,
    bool per_x, bool per_y,
    const View1D<int>& d_active_ids,
    const View2D<float>& d_uh, const View2D<float>& d_of,
    const View2D<float>& d_tile_uh, const View2D<float>& d_tile_of) {
    const int total_pts = chunk_n * HazardTile500m::SUB_N2;
    Kokkos::parallel_for(
        "gale.haz.interp_active_tiles",
        Kokkos::RangePolicy<ExecSpace>(0, total_pts),
        KOKKOS_LAMBDA(int idx) {
            const int m    = idx / HazardTile500m::SUB_N2;
            const int lidx = idx - m * HazardTile500m::SUB_N2;
            const int ly   = lidx / HazardTile500m::SUB_N;
            const int lx   = lidx - ly * HazardTile500m::SUB_N;

            const int tid   = d_active_ids(m);
            const int ty    = tid / ntx;
            const int tx    = tid - ty * ntx;
            const int j_beg = ty * TILE_N;
            const int j_end = (j_beg + TILE_N < ny) ? (j_beg + TILE_N) : ny;
            const int i_beg = tx * TILE_N;
            const int i_end = (i_beg + TILE_N < nx) ? (i_beg + TILE_N) : nx;

            const int ly_max = (j_end - j_beg) * HazardTile500m::SUB_FACTOR;
            const int lx_max = (i_end - i_beg) * HazardTile500m::SUB_FACTOR;
            if (ly >= ly_max || lx >= lx_max) {
                d_tile_uh(m, lidx) = 0.0f;
                d_tile_of(m, lidx) = 0.0f;
                return;
            }

            const double y_m = (j_beg * HazardTile500m::SUB_FACTOR + ly + 0.5) * sub_dy;
            const double fj  = y_m / dy - 0.5;
            const int j0_raw = static_cast<int>(Kokkos::floor(fj));
            const double wy  = Kokkos::fmax(0.0, Kokkos::fmin(1.0, fj - j0_raw));
            const int j0     = wrap_or_clamp_idx_dev(j0_raw, ny, per_y);
            const int j1     = wrap_or_clamp_idx_dev(j0_raw + 1, ny, per_y);

            const double x_m = (i_beg * HazardTile500m::SUB_FACTOR + lx + 0.5) * sub_dx;
            const double fi  = x_m / dx - 0.5;
            const int i0_raw = static_cast<int>(Kokkos::floor(fi));
            const double wx  = Kokkos::fmax(0.0, Kokkos::fmin(1.0, fi - i0_raw));
            const int i0     = wrap_or_clamp_idx_dev(i0_raw, nx, per_x);
            const int i1     = wrap_or_clamp_idx_dev(i0_raw + 1, nx, per_x);

            const double u00 = static_cast<double>(d_uh(j0, i0));
            const double u10 = static_cast<double>(d_uh(j0, i1));
            const double u01 = static_cast<double>(d_uh(j1, i0));
            const double u11 = static_cast<double>(d_uh(j1, i1));
            d_tile_uh(m, lidx) = static_cast<float>(
                (1.0 - wy) * ((1.0 - wx) * u00 + wx * u10) +
                wy * ((1.0 - wx) * u01 + wx * u11));

            const double o00 = static_cast<double>(d_of(j0, i0));
            const double o10 = static_cast<double>(d_of(j0, i1));
            const double o01 = static_cast<double>(d_of(j1, i0));
            const double o11 = static_cast<double>(d_of(j1, i1));
            d_tile_of(m, lidx) = static_cast<float>(
                (1.0 - wy) * ((1.0 - wx) * o00 + wx * o10) +
                wy * ((1.0 - wx) * o01 + wx * o11));
        });
}

void launch_find_seed_candidates(
    const Grid& grid, const ReferenceState& ref, const State& state,
    int ens_idx, double seed_w_min_ms, double seed_T_min_k,
    double seed_T_max_k, double seed_ql_min_kgkg,
    const View1D<int>& d_count,
    const View1D<detail::HailSeedCandidate>& d_cands,
    int cap) {
    const int nx = grid.cfg.nx;
    const int ny = grid.cfg.ny;
    const int nz = grid.cfg.nz;
    const int ng = grid.cfg.ng;

    const auto z_s       = grid.z_s;
    const auto z_w       = grid.z_w;
    const auto theta_bar = ref.theta_bar;
    const auto pi_bar    = ref.pi_bar;
    const View4D<Real> w         = state.w;
    const View4D<Real> theta_p   = state.theta_p;
    const View4D<Real> pi_p      = state.pi_p;
    const View4D<StorageReal> qc = state.qc;
    const View4D<StorageReal> qr = state.qr;

    Kokkos::deep_copy(d_count, 0);
    Kokkos::parallel_for(
        "gale.hail.find_seeds",
        make_haz_policy_3d(nz, ny, nx),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const int gj = ng + j;
            const int gi = ng + i;

            const double w_val = 0.5 * (static_cast<double>(w(ens_idx, k, gj, gi)) +
                                        static_cast<double>(w(ens_idx, k + 1, gj, gi)));
            if (w_val <= seed_w_min_ms) return;

            const double qc_val = Kokkos::fmax(0.0, static_cast<double>(static_cast<float>(qc(ens_idx, k, gj, gi))));
            const double qr_val = Kokkos::fmax(0.0, static_cast<double>(static_cast<float>(qr(ens_idx, k, gj, gi))));
            if (qc_val + qr_val <= seed_ql_min_kgkg) return;

            const double th_tot = static_cast<double>(theta_bar(k, gj, gi)) +
                                  static_cast<double>(theta_p(ens_idx, k, gj, gi));
            const double pi_tot = Kokkos::fmax(0.05, static_cast<double>(pi_bar(k, gj, gi)) +
                                                         static_cast<double>(pi_p(ens_idx, k, gj, gi)));
            const double T_val = th_tot * pi_tot;
            if (T_val >= seed_T_max_k || T_val <= seed_T_min_k) return;

            const int slot = Kokkos::atomic_fetch_add(&d_count(0), 1);
            if (slot < cap) {
                const double zs_cur = static_cast<double>(z_s(k, gj, gi));
                const double dz_loc =
                    (nz > 1) ? ((k < nz - 1) ? (static_cast<double>(z_s(k + 1, gj, gi)) - zs_cur)
                                             : (zs_cur - static_cast<double>(z_s(k - 1, gj, gi))))
                             : 500.0;
                detail::HailSeedCandidate cand;
                cand.z_s    = zs_cur;
                cand.z_sfc  = static_cast<double>(z_w(0, gj, gi));
                cand.dz_loc = dz_loc;
                cand.k      = k;
                cand.j      = j;
                cand.i      = i;
                d_cands(slot) = cand;
            }
        });
}

void launch_step_hail_rk2(
    const Grid& grid, const ReferenceState& ref, const State& state,
    int ens_idx, int np, int n_sub, double h_dt, double d_min_m, double z_lid,
    const View1D<detail::HailParticleDev>& d_particles,
    const View1D<detail::HailStepOutput>& d_step_out) {
    const int nx = grid.cfg.nx;
    const int ny = grid.cfg.ny;
    const int nz = grid.cfg.nz;
    const int ng = grid.cfg.ng;
    const double dx = grid.cfg.dx;
    const double dy = grid.cfg.dy;
    const double lx = nx * dx;
    const double ly = ny * dy;
    const bool per_x = (grid.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid.cfg.bc_y == BoundaryType::Periodic);

    const auto z_s       = grid.z_s;
    const auto z_w       = grid.z_w;
    const auto theta_bar = ref.theta_bar;
    const auto pi_bar    = ref.pi_bar;
    const View4D<Real> u         = state.u;
    const View4D<Real> v         = state.v;
    const View4D<Real> w         = state.w;
    const View4D<Real> theta_p   = state.theta_p;
    const View4D<Real> pi_p      = state.pi_p;
    const View4D<Real> qv        = state.qv;
    const View4D<StorageReal> qc = state.qc;
    const View4D<StorageReal> qr = state.qr;
    const View4D<StorageReal> qi = state.qi;
    const bool has_2cat          = state.has_p3_2cat();
    const View4D<StorageReal> qi2 = state.qi2;

    Kokkos::parallel_for(
        "gale.hail_rk2",
        Kokkos::RangePolicy<ExecSpace>(0, np),
        KOKKOS_LAMBDA(int idx) {
            detail::HailStepOutput out;
            out.x_m           = 0.0;
            out.y_m           = 0.0;
            out.seed_x_m      = 0.0;
            out.seed_y_m      = 0.0;
            out.diam_mm       = 0.0;
            out.max_diam_mm   = 0.0;
            out.vt_sfc        = 0.0;
            out.ke_j          = 0.0;
            out.flight_time_s = 0.0;
            out.max_d_mm      = 0.0;
            out.wet_cnt       = 0u;
            out.fell_flag     = 0u;
            out.melted_flag   = 0u;

            detail::HailParticleDev p = d_particles(idx);
            if (!p.active) {
                d_step_out(idx) = out;
                return;
            }

            double   local_max_d = 1.0e3 * p.max_diam_m;
            uint32_t local_wet   = 0u;

            for (int sub = 0; sub < n_sub && p.active; ++sub) {
                // RK2 Stage 1: evaluate at current state (x_n, D_n)
                const DevSampledState s1 = sample_env_dev(
                    p.x_m, p.y_m, p.z_m, nx, ny, nz, ng, ens_idx, dx, dy, lx, ly, per_x, per_y,
                    z_s, theta_bar, pi_bar, u, v, w, theta_p, pi_p, qv, qc, qr, qi, has_2cat, qi2);
                double re1 = 0.0;
                const double vt1 = hail_phys::hail_terminal_velocity(p.diam_m, s1.rho, s1.T, re1);
                bool wet1 = false;
                const double dD1 = hail_phys::total_hail_dD_dt(
                    p.diam_m, s1.T, s1.p, s1.rho, s1.qv, s1.qc, s1.qr, s1.qi, wet1);

                const double x_mid = wrap_or_clamp_dev(p.x_m + 0.5 * h_dt * s1.u, lx, per_x);
                const double y_mid = wrap_or_clamp_dev(p.y_m + 0.5 * h_dt * s1.v, ly, per_y);
                const double z_mid = Kokkos::fmin(z_lid, p.z_m + 0.5 * h_dt * (s1.w - vt1));
                const double d_mid = Kokkos::fmax(d_min_m * 0.5, p.diam_m + 0.5 * h_dt * dD1);

                // RK2 Stage 2: evaluate at midpoint (x_mid, D_mid)
                const DevSampledState s2 = sample_env_dev(
                    x_mid, y_mid, Kokkos::fmax(0.0, z_mid),
                    nx, ny, nz, ng, ens_idx, dx, dy, lx, ly, per_x, per_y,
                    z_s, theta_bar, pi_bar, u, v, w, theta_p, pi_p, qv, qc, qr, qi, has_2cat, qi2);
                double re2 = 0.0;
                const double vt2 = hail_phys::hail_terminal_velocity(d_mid, s2.rho, s2.T, re2);
                bool wet2 = false;
                const double dD2 = hail_phys::total_hail_dD_dt(
                    d_mid, s2.T, s2.p, s2.rho, s2.qv, s2.qc, s2.qr, s2.qi, wet2);

                const double z_old = p.z_m;
                const double x_old = p.x_m;
                const double y_old = p.y_m;
                const double d_old = p.diam_m;

                const double x_new = wrap_or_clamp_dev(x_old + h_dt * s2.u, lx, per_x);
                const double y_new = wrap_or_clamp_dev(y_old + h_dt * s2.v, ly, per_y);
                const double z_new = Kokkos::fmin(z_lid, z_old + h_dt * (s2.w - vt2));
                const double d_new = d_old + h_dt * dD2;

                p.age_s += h_dt;
                p.wet_growth = wet2 ? 1u : 0u;
                if (wet2) ++local_wet;

                // Check surface impact z_new <= z_sfc
                const double z_ground = sample_z_sfc_dev(
                    x_new, y_new, nx, ny, ng, dx, dy, lx, ly, per_x, per_y, z_w);
                if (z_new <= z_ground) {
                    const double denom = Kokkos::fmax(1.0e-6, z_old - z_new);
                    const double frac  = Kokkos::fmax(0.0, Kokkos::fmin(1.0, (z_old - z_ground) / denom));
                    const double d_sfc = d_old + frac * (d_new - d_old);
                    if (d_sfc > d_min_m) {
                        const double x_sfc = wrap_or_clamp_dev(x_old + frac * h_dt * s2.u, lx, per_x);
                        const double y_sfc = wrap_or_clamp_dev(y_old + frac * h_dt * s2.v, ly, per_y);
                        const DevSampledState s_sfc = sample_env_dev(
                            x_sfc, y_sfc, z_ground, nx, ny, nz, ng, ens_idx, dx, dy, lx, ly, per_x, per_y,
                            z_s, theta_bar, pi_bar, u, v, w, theta_p, pi_p, qv, qc, qr, qi, has_2cat, qi2);
                        double re_sfc = 0.0;
                        const double vt_sfc = hail_phys::hail_terminal_velocity(d_sfc, s_sfc.rho, s_sfc.T, re_sfc);
                        const double ke_j   = hail_phys::oblique_impact_ke_j(d_sfc, vt_sfc, s_sfc.u, s_sfc.v);

                        out.x_m           = x_sfc;
                        out.y_m           = y_sfc;
                        out.seed_x_m      = static_cast<double>(p.seed_x_m);
                        out.seed_y_m      = static_cast<double>(p.seed_y_m);
                        out.diam_mm       = 1.0e3 * d_sfc;
                        out.max_diam_mm   = 1.0e3 * Kokkos::fmax(p.max_diam_m, d_sfc);
                        out.vt_sfc        = vt_sfc;
                        out.ke_j          = ke_j;
                        out.flight_time_s = p.age_s - (1.0 - frac) * h_dt;
                        out.fell_flag     = 1u;
                    } else {
                        out.melted_flag = 1u;
                    }
                    p.x_m    = x_new;
                    p.y_m    = y_new;
                    p.z_m    = z_ground;
                    p.diam_m = Kokkos::fmax(0.0, d_sfc);
                    p.active = 0u;
                    break;
                }

                if (d_new <= d_min_m) {
                    p.diam_m        = 0.0;
                    p.active        = 0u;
                    out.melted_flag = 1u;
                    break;
                }

                p.x_m        = x_new;
                p.y_m        = y_new;
                p.z_m        = z_new;
                p.diam_m     = d_new;
                p.max_diam_m = Kokkos::fmax(p.max_diam_m, d_new);
                local_max_d  = Kokkos::fmax(local_max_d, 1.0e3 * p.max_diam_m);
            }

            out.wet_cnt      = local_wet;
            out.max_d_mm     = local_max_d;
            d_particles(idx) = p;
            d_step_out(idx)  = out;
        });
}

inline double wrap_or_clamp(double coord, double length, bool periodic) {
    if (length <= 0.0) return 0.0;
    if (periodic) {
        double r = std::fmod(coord, length);
        if (r < 0.0) r += length;
        if (r >= length) r = 0.0;
        return r;
    }
    return std::max(0.0, std::min(length - 1.0e-6, coord));
}

inline int wrap_or_clamp_idx(int idx, int n, bool periodic) {
    if (n <= 1) return 0;
    if (periodic) {
        int r = idx % n;
        return (r < 0) ? (r + n) : r;
    }
    return std::max(0, std::min(n - 1, idx));
}

// Deterministic splitmix64 hash in [0, 1) for reproducible embryo seeding
inline double hash_unit(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

// Lightweight host snapshot of 3D interior atmospheric fields for fast particle interpolation
struct HostEnv3D {
    int nx = 0, ny = 0, nz = 0;
    double dx = 2000.0, dy = 2000.0;
    double lx = 0.0, ly = 0.0;
    bool per_x = true, per_y = true;

    std::vector<double> z_sfc;  // (ny * nx)
    std::vector<double> z_s;    // (nz * ny * nx)
    std::vector<double> u_c;    // (nz * ny * nx)
    std::vector<double> v_c;    // (nz * ny * nx)
    std::vector<double> w_c;    // (nz * ny * nx)
    std::vector<double> T;      // (nz * ny * nx)
    std::vector<double> p;      // (nz * ny * nx)
    std::vector<double> rho;    // (nz * ny * nx)
    std::vector<double> qv;     // (nz * ny * nx)
    std::vector<double> qc;     // (nz * ny * nx)
    std::vector<double> qr;     // (nz * ny * nx)
    std::vector<double> qi;     // (nz * ny * nx)

    inline size_t idx2(int j, int i) const {
        return static_cast<size_t>(j) * static_cast<size_t>(nx) + static_cast<size_t>(i);
    }

    inline size_t idx3(int k, int j, int i) const {
        return (static_cast<size_t>(k) * static_cast<size_t>(ny) + static_cast<size_t>(j)) *
                   static_cast<size_t>(nx) +
               static_cast<size_t>(i);
    }

    void build(const Grid& grid, const ReferenceState& ref, const State& state, int e) {
        nx    = grid.cfg.nx;
        ny    = grid.cfg.ny;
        nz    = grid.cfg.nz;
        dx    = grid.cfg.dx;
        dy    = grid.cfg.dy;
        lx    = nx * dx;
        ly    = ny * dy;
        per_x = (grid.cfg.bc_x == BoundaryType::Periodic);
        per_y = (grid.cfg.bc_y == BoundaryType::Periodic);
        const int ng = grid.cfg.ng;

        auto h_zs   = grid.host_z_s();
        auto h_zw   = grid.host_z_w();
        auto h_thb  = ref.host_theta_bar();
        auto h_pib  = ref.host_pi_bar();
        auto h_u    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.u);
        auto h_v    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.v);
        auto h_w    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.w);
        auto h_thp  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
        auto h_pip  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.pi_p);
        auto h_qv   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qv);
        auto h_qc   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qc);
        auto h_qr   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qr);
        auto h_qi   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi);
        const bool has_2cat = state.has_p3_2cat();
        View4D<StorageReal>::host_mirror_type h_qi2;
        if (has_2cat) {
            h_qi2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi2);
        }

        const size_t n2 = static_cast<size_t>(ny) * static_cast<size_t>(nx);
        const size_t n3 = static_cast<size_t>(nz) * n2;
        z_sfc.resize(n2);
        z_s.resize(n3);
        u_c.resize(n3);
        v_c.resize(n3);
        w_c.resize(n3);
        T.resize(n3);
        p.resize(n3);
        rho.resize(n3);
        qv.resize(n3);
        qc.resize(n3);
        qr.resize(n3);
        qi.resize(n3);

        for (int j = 0; j < ny; ++j) {
            const int gj = ng + j;
            for (int i = 0; i < nx; ++i) {
                const int gi = ng + i;
                z_sfc[idx2(j, i)] = static_cast<double>(h_zw(0, gj, gi));
                for (int k = 0; k < nz; ++k) {
                    const size_t id = idx3(k, j, i);
                    z_s[id] = static_cast<double>(h_zs(k, gj, gi));
                    u_c[id] = 0.5 * (static_cast<double>(h_u(e, k, gj, gi)) +
                                     static_cast<double>(h_u(e, k, gj, gi + 1)));
                    v_c[id] = 0.5 * (static_cast<double>(h_v(e, k, gj, gi)) +
                                     static_cast<double>(h_v(e, k, gj + 1, gi)));
                    w_c[id] = 0.5 * (static_cast<double>(h_w(e, k, gj, gi)) +
                                     static_cast<double>(h_w(e, k + 1, gj, gi)));

                    const double th_tot = static_cast<double>(h_thb(k, gj, gi)) +
                                          static_cast<double>(h_thp(e, k, gj, gi));
                    const double pi_tot = std::max(0.05, static_cast<double>(h_pib(k, gj, gi)) +
                                                             static_cast<double>(h_pip(e, k, gj, gi)));
                    const double qv_val = std::max(0.0, static_cast<double>(h_qv(e, k, gj, gi)));
                    const double t_val  = th_tot * pi_tot;
                    const double p_val  = phys::p0 * std::pow(pi_tot, phys::cp / phys::Rd);
                    const double tv_val = t_val * (1.0 + phys::rv_rd_m1 * qv_val);

                    T[id]   = t_val;
                    p[id]   = p_val;
                    rho[id] = p_val / (phys::Rd * std::max(100.0, tv_val));
                    qv[id]  = qv_val;
                    qc[id]  = std::max(0.0, static_cast<double>(h_qc(e, k, gj, gi)));
                    qr[id]  = std::max(0.0, static_cast<double>(h_qr(e, k, gj, gi)));
                    qi[id]  = std::max(0.0, static_cast<double>(h_qi(e, k, gj, gi))) +
                              (has_2cat ? std::max(0.0, static_cast<double>(static_cast<float>(h_qi2(e, k, gj, gi)))) : 0.0);
                }
            }
        }
    }

    double sample_z_sfc(double x_m, double y_m) const {
        const double xw = wrap_or_clamp(x_m, lx, per_x);
        const double yw = wrap_or_clamp(y_m, ly, per_y);
        const double fi = xw / dx - 0.5;
        const double fj = (ny > 1) ? (yw / dy - 0.5) : 0.0;
        const int i0_raw = static_cast<int>(std::floor(fi));
        const int j0_raw = static_cast<int>(std::floor(fj));
        const double wx  = std::max(0.0, std::min(1.0, fi - i0_raw));
        const double wy  = (ny > 1) ? std::max(0.0, std::min(1.0, fj - j0_raw)) : 0.0;

        const int i0 = wrap_or_clamp_idx(i0_raw, nx, per_x);
        const int i1 = wrap_or_clamp_idx(i0_raw + 1, nx, per_x);
        const int j0 = wrap_or_clamp_idx(j0_raw, ny, per_y);
        const int j1 = wrap_or_clamp_idx(j0_raw + 1, ny, per_y);

        const double v00 = z_sfc[idx2(j0, i0)];
        const double v10 = z_sfc[idx2(j0, i1)];
        const double v01 = z_sfc[idx2(j1, i0)];
        const double v11 = z_sfc[idx2(j1, i1)];
        return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) +
               wy * ((1.0 - wx) * v01 + wx * v11);
    }

    struct SampledState {
        double u, v, w, T, p, rho, qv, qc, qr, qi;
    };

    // Bilinear horizontally + linear in physical height z along each of the 4 surrounding columns
    SampledState sample(double x_m, double y_m, double z_m) const {
        const double xw = wrap_or_clamp(x_m, lx, per_x);
        const double yw = wrap_or_clamp(y_m, ly, per_y);
        const double fi = xw / dx - 0.5;
        const double fj = (ny > 1) ? (yw / dy - 0.5) : 0.0;
        const int i0_raw = static_cast<int>(std::floor(fi));
        const int j0_raw = static_cast<int>(std::floor(fj));
        const double wx  = std::max(0.0, std::min(1.0, fi - i0_raw));
        const double wy  = (ny > 1) ? std::max(0.0, std::min(1.0, fj - j0_raw)) : 0.0;

        const int i0 = wrap_or_clamp_idx(i0_raw, nx, per_x);
        const int i1 = wrap_or_clamp_idx(i0_raw + 1, nx, per_x);
        const int j0 = wrap_or_clamp_idx(j0_raw, ny, per_y);
        const int j1 = wrap_or_clamp_idx(j0_raw + 1, ny, per_y);

        const int is[4]    = {i0, i1, i0, i1};
        const int js[4]    = {j0, j0, j1, j1};
        const double wt[4] = {(1.0 - wx) * (1.0 - wy), wx * (1.0 - wy),
                              (1.0 - wx) * wy,         wx * wy};

        SampledState out{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (int c = 0; c < 4; ++c) {
            const int jj = js[c];
            const int ii = is[c];
            int k0 = 0;
            int k1 = 0;
            double wz = 0.0;
            if (nz > 1) {
                const double z_bot = z_s[idx3(0, jj, ii)];
                const double z_top = z_s[idx3(nz - 1, jj, ii)];
                if (z_m <= z_bot) {
                    k0 = 0;
                    k1 = 0;
                    wz = 0.0;
                } else if (z_m >= z_top) {
                    k0 = nz - 1;
                    k1 = nz - 1;
                    wz = 0.0;
                } else {
                    for (int k = 0; k < nz - 1; ++k) {
                        const double zk0 = z_s[idx3(k, jj, ii)];
                        const double zk1 = z_s[idx3(k + 1, jj, ii)];
                        if (z_m >= zk0 && z_m <= zk1) {
                            k0 = k;
                            k1 = k + 1;
                            wz = (z_m - zk0) / std::max(1.0e-6, zk1 - zk0);
                            break;
                        }
                    }
                }
            }
            const size_t id0 = idx3(k0, jj, ii);
            const size_t id1 = idx3(k1, jj, ii);
            const double w0  = wt[c] * (1.0 - wz);
            const double w1  = wt[c] * wz;

            out.u   += w0 * u_c[id0] + w1 * u_c[id1];
            out.v   += w0 * v_c[id0] + w1 * v_c[id1];
            out.w   += w0 * w_c[id0] + w1 * w_c[id1];
            out.T   += w0 * T[id0]   + w1 * T[id1];
            out.p   += w0 * p[id0]   + w1 * p[id1];
            out.rho += w0 * rho[id0] + w1 * rho[id1];
            out.qv  += w0 * qv[id0]  + w1 * qv[id1];
            out.qc  += w0 * qc[id0]  + w1 * qc[id1];
            out.qr  += w0 * qr[id0]  + w1 * qr[id1];
            out.qi  += w0 * qi[id0]  + w1 * qi[id1];
        }
        return out;
    }

    // Trilinearly sample an arbitrary 3D scalar array laid out as (k * ny + j) * nx + i
    double sample_field(const std::vector<double>& f, double x_m, double y_m, double z_m) const {
        const double xw = wrap_or_clamp(x_m, lx, per_x);
        const double yw = wrap_or_clamp(y_m, ly, per_y);
        const double fi = xw / dx - 0.5;
        const double fj = (ny > 1) ? (yw / dy - 0.5) : 0.0;
        const int i0_raw = static_cast<int>(std::floor(fi));
        const int j0_raw = static_cast<int>(std::floor(fj));
        const double wx  = std::max(0.0, std::min(1.0, fi - i0_raw));
        const double wy  = (ny > 1) ? std::max(0.0, std::min(1.0, fj - j0_raw)) : 0.0;

        const int i0 = wrap_or_clamp_idx(i0_raw, nx, per_x);
        const int i1 = wrap_or_clamp_idx(i0_raw + 1, nx, per_x);
        const int j0 = wrap_or_clamp_idx(j0_raw, ny, per_y);
        const int j1 = wrap_or_clamp_idx(j0_raw + 1, ny, per_y);

        const int is[4]    = {i0, i1, i0, i1};
        const int js[4]    = {j0, j0, j1, j1};
        const double wt[4] = {(1.0 - wx) * (1.0 - wy), wx * (1.0 - wy),
                              (1.0 - wx) * wy,         wx * wy};

        double val = 0.0;
        for (int c = 0; c < 4; ++c) {
            const int jj = js[c];
            const int ii = is[c];
            int k0 = 0;
            int k1 = 0;
            double wz = 0.0;
            if (nz > 1) {
                const double z_bot = z_s[idx3(0, jj, ii)];
                const double z_top = z_s[idx3(nz - 1, jj, ii)];
                if (z_m <= z_bot) {
                    k0 = 0;
                    k1 = 0;
                } else if (z_m >= z_top) {
                    k0 = nz - 1;
                    k1 = nz - 1;
                } else {
                    for (int k = 0; k < nz - 1; ++k) {
                        const double zk0 = z_s[idx3(k, jj, ii)];
                        const double zk1 = z_s[idx3(k + 1, jj, ii)];
                        if (z_m >= zk0 && z_m <= zk1) {
                            k0 = k;
                            k1 = k + 1;
                            wz = (z_m - zk0) / std::max(1.0e-6, zk1 - zk0);
                            break;
                        }
                    }
                }
            }
            val += wt[c] * ((1.0 - wz) * f[idx3(k0, jj, ii)] + wz * f[idx3(k1, jj, ii)]);
        }
        return val;
    }
};

// Physical-space centered gradient (df/dx|_z, df/dy|_z, df/dz) over SLEVE terrain
void compute_physical_grad(const HostEnv3D& env, const std::vector<double>& f,
                           std::vector<double>& df_dx,
                           std::vector<double>& df_dy,
                           std::vector<double>& df_dz) {
    const int nx = env.nx, ny = env.ny, nz = env.nz;
    const size_t n3 = static_cast<size_t>(nz) * static_cast<size_t>(ny) * static_cast<size_t>(nx);
    df_dx.assign(n3, 0.0);
    df_dy.assign(n3, 0.0);
    df_dz.assign(n3, 0.0);

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const int jm = wrap_or_clamp_idx(j - 1, ny, env.per_y);
            const int jp = wrap_or_clamp_idx(j + 1, ny, env.per_y);
            const double dy_span = (ny == 1) ? 1.0
                                             : ((!env.per_y && (j == 0 || j == ny - 1)) ? env.dy : (2.0 * env.dy));
            for (int i = 0; i < nx; ++i) {
                const int im = wrap_or_clamp_idx(i - 1, nx, env.per_x);
                const int ip = wrap_or_clamp_idx(i + 1, nx, env.per_x);
                const double dx_span = (nx == 1) ? 1.0
                                                 : ((!env.per_x && (i == 0 || i == nx - 1)) ? env.dx : (2.0 * env.dx));
                const size_t id = env.idx3(k, j, i);

                double gz = 0.0;
                if (nz > 1) {
                    if (k == 0) {
                        const size_t id1 = env.idx3(1, j, i);
                        gz = (f[id1] - f[id]) / std::max(1.0e-6, env.z_s[id1] - env.z_s[id]);
                    } else if (k == nz - 1) {
                        const size_t idm = env.idx3(nz - 2, j, i);
                        gz = (f[id] - f[idm]) / std::max(1.0e-6, env.z_s[id] - env.z_s[idm]);
                    } else {
                        const size_t idm = env.idx3(k - 1, j, i);
                        const size_t idp = env.idx3(k + 1, j, i);
                        gz = (f[idp] - f[idm]) / std::max(1.0e-6, env.z_s[idp] - env.z_s[idm]);
                    }
                }
                df_dz[id] = gz;

                if (nx > 1) {
                    const size_t id_w = env.idx3(k, j, im);
                    const size_t id_e = env.idx3(k, j, ip);
                    const double df_dxi = (f[id_e] - f[id_w]) / dx_span;
                    const double dz_dxi = (env.z_s[id_e] - env.z_s[id_w]) / dx_span;
                    df_dx[id] = df_dxi - dz_dxi * gz;
                }
                if (ny > 1) {
                    const size_t id_s = env.idx3(k, jm, i);
                    const size_t id_n = env.idx3(k, jp, i);
                    const double df_deta = (f[id_n] - f[id_s]) / dy_span;
                    const double dz_deta = (env.z_s[id_n] - env.z_s[id_s]) / dy_span;
                    df_dy[id] = df_deta - dz_deta * gz;
                }
            }
        }
    }
}

void compute_physical_curl(const HostEnv3D& env,
                           const std::vector<double>& fx,
                           const std::vector<double>& fy,
                           const std::vector<double>& fz,
                           std::vector<double>& cx,
                           std::vector<double>& cy,
                           std::vector<double>& cz) {
    std::vector<double> dfx_dx, dfx_dy, dfx_dz;
    std::vector<double> dfy_dx, dfy_dy, dfy_dz;
    std::vector<double> dfz_dx, dfz_dy, dfz_dz;
    compute_physical_grad(env, fx, dfx_dx, dfx_dy, dfx_dz);
    compute_physical_grad(env, fy, dfy_dx, dfy_dy, dfy_dz);
    compute_physical_grad(env, fz, dfz_dx, dfz_dy, dfz_dz);

    const size_t n3 = fx.size();
    cx.resize(n3);
    cy.resize(n3);
    cz.resize(n3);
    for (size_t id = 0; id < n3; ++id) {
        cx[id] = dfz_dy[id] - dfy_dz[id];
        cy[id] = dfx_dz[id] - dfz_dx[id];
        cz[id] = dfy_dx[id] - dfx_dy[id];
    }
}

}  // namespace

// =============================================================================
// 1. SparseHazardCanvas500m Implementation
// =============================================================================
SparseHazardCanvas500m::SparseHazardCanvas500m(int nx, int ny, double dx, double dy,
                                               bool periodic_x, bool periodic_y) {
    init(nx, ny, dx, dy, periodic_x, periodic_y);
}

void SparseHazardCanvas500m::init(int nx, int ny, double dx, double dy,
                                  bool periodic_x, bool periodic_y) {
    nx_         = nx;
    ny_         = ny;
    dx_         = dx;
    dy_         = dy;
    ntx_        = (nx + TILE_N - 1) / TILE_N;
    nty_        = (ny + TILE_N - 1) / TILE_N;
    sub_dx_     = dx / static_cast<double>(HazardTile500m::SUB_FACTOR);
    sub_dy_     = dy / static_cast<double>(HazardTile500m::SUB_FACTOR);
    periodic_x_ = periodic_x;
    periodic_y_ = periodic_y;
    tiles_.clear();
}

void SparseHazardCanvas500m::clear() {
    tiles_.clear();
}

bool SparseHazardCanvas500m::map_coords(double x_m, double y_m,
                                        uint64_t& key, int& local_idx) const {
    if (nx_ <= 0 || ny_ <= 0 || sub_dx_ <= 0.0 || sub_dy_ <= 0.0) return false;
    const double lx = nx_ * dx_;
    const double ly = ny_ * dy_;
    const double xw = wrap_or_clamp(x_m, lx, periodic_x_);
    const double yw = wrap_or_clamp(y_m, ly, periodic_y_);

    const int sub_nx = nx_ * HazardTile500m::SUB_FACTOR;
    const int sub_ny = ny_ * HazardTile500m::SUB_FACTOR;
    int sx = static_cast<int>(std::floor(xw / sub_dx_));
    int sy = static_cast<int>(std::floor(yw / sub_dy_));
    sx = std::max(0, std::min(sub_nx - 1, sx));
    sy = std::max(0, std::min(sub_ny - 1, sy));

    const int tx = sx / HazardTile500m::SUB_N;
    const int ty = sy / HazardTile500m::SUB_N;
    const int lx_i = sx % HazardTile500m::SUB_N;
    const int ly_i = sy % HazardTile500m::SUB_N;

    key = static_cast<uint64_t>(ty) * static_cast<uint64_t>(ntx_) + static_cast<uint64_t>(tx);
    local_idx = ly_i * HazardTile500m::SUB_N + lx_i;
    return true;
}

void SparseHazardCanvas500m::deposit_hail(double x_m, double y_m, float diam_mm, float ke_j) {
    if (diam_mm <= 0.0f && ke_j <= 0.0f) return;
    uint64_t key = 0;
    int lidx = 0;
    if (!map_coords(x_m, y_m, key, lidx)) return;
    HazardTile500m& tile = tiles_[key];
    tile.max_hail_diam_mm[static_cast<size_t>(lidx)] =
        std::max(tile.max_hail_diam_mm[static_cast<size_t>(lidx)], diam_mm);
    tile.max_hail_ke[static_cast<size_t>(lidx)] =
        std::max(tile.max_hail_ke[static_cast<size_t>(lidx)], ke_j);
}

void SparseHazardCanvas500m::deposit_convective(double x_m, double y_m,
                                                float uh_2_5, float outflow_flux_pa,
                                                float uh_thresh, float outflow_thresh) {
    if (uh_2_5 < uh_thresh && outflow_flux_pa < outflow_thresh) return;
    uint64_t key = 0;
    int lidx = 0;
    if (!map_coords(x_m, y_m, key, lidx)) return;
    HazardTile500m& tile = tiles_[key];
    tile.max_uh_2_5[static_cast<size_t>(lidx)] =
        std::max(tile.max_uh_2_5[static_cast<size_t>(lidx)], uh_2_5);
    tile.max_outflow_mom_flux[static_cast<size_t>(lidx)] =
        std::max(tile.max_outflow_mom_flux[static_cast<size_t>(lidx)], outflow_flux_pa);
}

void SparseHazardCanvas500m::update_convective_swaths(const Grid& grid, const ReferenceState& ref,
                                                      const State& state, int ens_idx,
                                                      float uh_thresh, float outflow_thresh) {
    const int nx = grid.cfg.nx;
    const int ny = grid.cfg.ny;
    const int nz = grid.cfg.nz;
    if (nx != nx_ || ny != ny_) {
        init(nx, ny, grid.cfg.dx, grid.cfg.dy,
             grid.cfg.bc_x == BoundaryType::Periodic,
             grid.cfg.bc_y == BoundaryType::Periodic);
    }
    if (nx_ <= 0 || ny_ <= 0 || nz <= 0) return;

    // Lazily allocate reusable 2D device views & compact tile-activity mask (ZERO 3D host copies!)
    if (static_cast<int>(d_uh_2d_.extent(0)) != ny_ ||
        static_cast<int>(d_uh_2d_.extent(1)) != nx_) {
        d_uh_2d_ = View2D<float>("gale.haz.uh_2d", ny_, nx_);
        d_of_2d_ = View2D<float>("gale.haz.of_2d", ny_, nx_);
    }
    const int n_tiles = nty_ * ntx_;
    if (static_cast<int>(d_tile_active_.extent(0)) != n_tiles) {
        d_tile_active_ = View1D<uint8_t>("gale.haz.tile_active", n_tiles);
        h_tile_active_ = Kokkos::create_mirror_view(d_tile_active_);
    }

    // 1. Compute 2-5 km UH and downdraft outflow momentum flux directly on ExecSpace
    launch_compute_convective_2d(grid, ref, state, ens_idx, dx_, dy_,
                                 periodic_x_, periodic_y_, d_uh_2d_, d_of_2d_);

    // 2. Scan 16x16 coarse tiles on ExecSpace; if zero tiles exceed thresholds, exit immediately!
    const int active_count = launch_scan_active_tiles(
        nx_, ny_, ntx_, nty_, uh_thresh, outflow_thresh,
        d_uh_2d_, d_of_2d_, d_tile_active_);
    if (active_count == 0) return;

    // 3. Copy ONLY the tiny 1-byte-per-tile activity mask to host
    Kokkos::deep_copy(h_tile_active_, d_tile_active_);
    std::vector<int> active_tids;
    active_tids.reserve(static_cast<size_t>(active_count));
    for (int tid = 0; tid < n_tiles; ++tid) {
        if (h_tile_active_(tid)) active_tids.push_back(tid);
    }

    // 4. Interpolate ONLY active 500 m sub-tiles on ExecSpace in bounded chunks and merge on host
    constexpr int MAX_CHUNK = 512;
    const int n_active = static_cast<int>(active_tids.size());
    for (int offset = 0; offset < n_active; offset += MAX_CHUNK) {
        const int chunk_n = std::min(MAX_CHUNK, n_active - offset);
        if (static_cast<int>(d_active_ids_.extent(0)) < chunk_n) {
            const int new_cap = std::min(MAX_CHUNK, std::max(chunk_n, std::max(16, static_cast<int>(d_active_ids_.extent(0)) * 2)));
            d_active_ids_ = View1D<int>("gale.haz.active_ids", new_cap);
            h_active_ids_ = Kokkos::create_mirror_view(d_active_ids_);
            d_tile_uh_    = View2D<float>("gale.haz.tile_uh", new_cap, HazardTile500m::SUB_N2);
            h_tile_uh_    = Kokkos::create_mirror_view(d_tile_uh_);
            d_tile_of_    = View2D<float>("gale.haz.tile_of", new_cap, HazardTile500m::SUB_N2);
            h_tile_of_    = Kokkos::create_mirror_view(d_tile_of_);
        }

        for (int m = 0; m < chunk_n; ++m) {
            h_active_ids_(m) = active_tids[static_cast<size_t>(offset + m)];
        }
        const Kokkos::pair<int, int> range(0, chunk_n);
        Kokkos::deep_copy(Kokkos::subview(d_active_ids_, range),
                          Kokkos::subview(h_active_ids_, range));

        launch_interp_active_tiles(
            chunk_n, nx_, ny_, ntx_, dx_, dy_, sub_dx_, sub_dy_,
            periodic_x_, periodic_y_, d_active_ids_,
            d_uh_2d_, d_of_2d_, d_tile_uh_, d_tile_of_);

        Kokkos::deep_copy(Kokkos::subview(h_tile_uh_, range, Kokkos::ALL),
                          Kokkos::subview(d_tile_uh_, range, Kokkos::ALL));
        Kokkos::deep_copy(Kokkos::subview(h_tile_of_, range, Kokkos::ALL),
                          Kokkos::subview(d_tile_of_, range, Kokkos::ALL));

        for (int m = 0; m < chunk_n; ++m) {
            const int tid = active_tids[static_cast<size_t>(offset + m)];
            const int ty  = tid / ntx_;
            const int tx  = tid - ty * ntx_;
            const uint64_t key = static_cast<uint64_t>(ty) * static_cast<uint64_t>(ntx_) +
                                 static_cast<uint64_t>(tx);
            HazardTile500m& tile = tiles_[key];

            const int j_beg = ty * TILE_N;
            const int j_end = std::min(ny_, j_beg + TILE_N);
            const int i_beg = tx * TILE_N;
            const int i_end = std::min(nx_, i_beg + TILE_N);
            const int ly_max = (j_end - j_beg) * HazardTile500m::SUB_FACTOR;
            const int lx_max = (i_end - i_beg) * HazardTile500m::SUB_FACTOR;

            for (int ly = 0; ly < ly_max; ++ly) {
                const size_t row = static_cast<size_t>(ly) * HazardTile500m::SUB_N;
                for (int lx = 0; lx < lx_max; ++lx) {
                    const size_t lidx = row + static_cast<size_t>(lx);
                    tile.max_uh_2_5[lidx] =
                        std::max(tile.max_uh_2_5[lidx], h_tile_uh_(m, static_cast<int>(lidx)));
                    tile.max_outflow_mom_flux[lidx] =
                        std::max(tile.max_outflow_mom_flux[lidx], h_tile_of_(m, static_cast<int>(lidx)));
                }
            }
        }
    }
}

float SparseHazardCanvas500m::query_hail_mm(double x_m, double y_m) const {
    uint64_t key = 0;
    int lidx = 0;
    if (!map_coords(x_m, y_m, key, lidx)) return 0.0f;
    const auto it = tiles_.find(key);
    return (it == tiles_.end()) ? 0.0f : it->second.max_hail_diam_mm[static_cast<size_t>(lidx)];
}

float SparseHazardCanvas500m::query_hail_ke(double x_m, double y_m) const {
    uint64_t key = 0;
    int lidx = 0;
    if (!map_coords(x_m, y_m, key, lidx)) return 0.0f;
    const auto it = tiles_.find(key);
    return (it == tiles_.end()) ? 0.0f : it->second.max_hail_ke[static_cast<size_t>(lidx)];
}

float SparseHazardCanvas500m::query_uh_2_5(double x_m, double y_m) const {
    uint64_t key = 0;
    int lidx = 0;
    if (!map_coords(x_m, y_m, key, lidx)) return 0.0f;
    const auto it = tiles_.find(key);
    return (it == tiles_.end()) ? 0.0f : it->second.max_uh_2_5[static_cast<size_t>(lidx)];
}

float SparseHazardCanvas500m::query_outflow_flux(double x_m, double y_m) const {
    uint64_t key = 0;
    int lidx = 0;
    if (!map_coords(x_m, y_m, key, lidx)) return 0.0f;
    const auto it = tiles_.find(key);
    return (it == tiles_.end()) ? 0.0f : it->second.max_outflow_mom_flux[static_cast<size_t>(lidx)];
}

float SparseHazardCanvas500m::max_hail_diam_mm() const {
    float mx = 0.0f;
    for (const auto& kv : tiles_) {
        for (float v : kv.second.max_hail_diam_mm) mx = std::max(mx, v);
    }
    return mx;
}

float SparseHazardCanvas500m::max_hail_ke() const {
    float mx = 0.0f;
    for (const auto& kv : tiles_) {
        for (float v : kv.second.max_hail_ke) mx = std::max(mx, v);
    }
    return mx;
}

float SparseHazardCanvas500m::max_uh_2_5() const {
    float mx = 0.0f;
    for (const auto& kv : tiles_) {
        for (float v : kv.second.max_uh_2_5) mx = std::max(mx, v);
    }
    return mx;
}

float SparseHazardCanvas500m::max_outflow_flux() const {
    float mx = 0.0f;
    for (const auto& kv : tiles_) {
        for (float v : kv.second.max_outflow_mom_flux) mx = std::max(mx, v);
    }
    return mx;
}

HazardCanvasMemoryReport SparseHazardCanvas500m::memory_report() const {
    HazardCanvasMemoryReport rep;
    rep.active_tiles           = tiles_.size();
    rep.total_tiles            = static_cast<size_t>(ntx_) * static_cast<size_t>(nty_);
    rep.allocated_bytes        = rep.active_tiles * sizeof(HazardTile500m);
    rep.dense_equivalent_bytes = rep.total_tiles * sizeof(HazardTile500m);
    rep.active_fraction = (rep.total_tiles > 0u)
                              ? (static_cast<double>(rep.active_tiles) / static_cast<double>(rep.total_tiles))
                              : 0.0;
    rep.memory_savings_ratio = (rep.allocated_bytes > 0u)
                                   ? (static_cast<double>(rep.dense_equivalent_bytes) /
                                      static_cast<double>(rep.allocated_bytes))
                                   : static_cast<double>(std::max<size_t>(1u, rep.total_tiles));
    return rep;
}

// =============================================================================
// 2. GaleHailTracker Implementation
// =============================================================================
GaleHailTracker::GaleHailTracker(const HailTrackerConfig& cfg) : cfg_(cfg) {}

void GaleHailTracker::clear() {
    particles_.clear();
    fallen_.clear();
    seed_counter_      = 0;
    total_seeded_      = 0;
    total_melted_      = 0;
    wet_growth_events_ = 0;
    max_aloft_diam_mm_ = 0.0;
    max_sfc_diam_mm_   = 0.0;
}

void GaleHailTracker::add_embryo(double x_m, double y_m, double z_m, double diam_mm) {
    if (particles_.size() >= cfg_.max_particles) return;
    HailParticle p;
    p.x_m        = x_m;
    p.y_m        = y_m;
    p.z_m        = z_m;
    p.diam_m     = 1.0e-3 * diam_mm;
    p.max_diam_m = p.diam_m;
    p.age_s      = 0.0;
    p.seed_x_m   = static_cast<float>(x_m);
    p.seed_y_m   = static_cast<float>(y_m);
    p.active     = 1u;
    p.wet_growth = 0u;
    particles_.push_back(p);
    ++total_seeded_;
    max_aloft_diam_mm_ = std::max(max_aloft_diam_mm_, diam_mm);
}

size_t GaleHailTracker::seed_embryos(const Grid& grid, const ReferenceState& ref,
                                     const State& state, int ens_idx) {
    if (particles_.size() >= cfg_.max_particles) return 0;
    const int nx = grid.cfg.nx;
    const int ny = grid.cfg.ny;
    const int nz = grid.cfg.nz;
    if (nx <= 0 || ny <= 0 || nz <= 0) return 0;

    const int n_per = std::max(1, cfg_.embryos_per_cell);
    const size_t remaining = cfg_.max_particles - particles_.size();
    const int max_cells_needed = static_cast<int>(
        std::min<size_t>(remaining, (remaining + static_cast<size_t>(n_per) - 1u) /
                                        static_cast<size_t>(n_per)));
    if (max_cells_needed <= 0) return 0;

    if (d_seed_count_.extent(0) != 1) {
        d_seed_count_ = View1D<int>("gale.hail.seed_count", 1);
        h_seed_count_ = Kokkos::create_mirror_view(d_seed_count_);
    }
    const int init_cap = std::min(4096, max_cells_needed);
    if (static_cast<int>(d_seed_cands_.extent(0)) < init_cap) {
        d_seed_cands_ = View1D<detail::HailSeedCandidate>("gale.hail.seed_cands", init_cap);
        h_seed_cands_ = Kokkos::create_mirror_view(d_seed_cands_);
    }

    int cap = static_cast<int>(d_seed_cands_.extent(0));
    launch_find_seed_candidates(
        grid, ref, state, ens_idx,
        cfg_.seed_w_min_ms, cfg_.seed_T_min_k, cfg_.seed_T_max_k, cfg_.seed_ql_min_kgkg,
        d_seed_count_, d_seed_cands_, cap);

    // Copy ONLY 4 bytes (candidate count) to host; zero 3D copies!
    Kokkos::deep_copy(h_seed_count_, d_seed_count_);
    int total_found = h_seed_count_(0);
    if (total_found <= 0) return 0;

    // Grow compact candidate buffer once if active storm exceeds initial 4096-cell capacity
    if (total_found > cap && cap < max_cells_needed) {
        const int new_cap = std::min(total_found, max_cells_needed);
        d_seed_cands_ = View1D<detail::HailSeedCandidate>("gale.hail.seed_cands", new_cap);
        h_seed_cands_ = Kokkos::create_mirror_view(d_seed_cands_);
        cap = new_cap;
        launch_find_seed_candidates(
            grid, ref, state, ens_idx,
            cfg_.seed_w_min_ms, cfg_.seed_T_min_k, cfg_.seed_T_max_k, cfg_.seed_ql_min_kgkg,
            d_seed_count_, d_seed_cands_, cap);
        Kokkos::deep_copy(h_seed_count_, d_seed_count_);
        total_found = h_seed_count_(0);
        if (total_found <= 0) return 0;
    }

    const int n_copy = std::min(total_found, cap);
    const Kokkos::pair<int, int> range(0, n_copy);
    Kokkos::deep_copy(Kokkos::subview(h_seed_cands_, range),
                      Kokkos::subview(d_seed_cands_, range));

    // Sort sparse candidates by (k, j, i) for deterministic seeding order across CPU/GPU
    std::sort(h_seed_cands_.data(), h_seed_cands_.data() + n_copy,
              [](const detail::HailSeedCandidate& a, const detail::HailSeedCandidate& b) {
                  if (a.k != b.k) return a.k < b.k;
                  if (a.j != b.j) return a.j < b.j;
                  return a.i < b.i;
              });

    const double dx = grid.cfg.dx;
    const double dy = grid.cfg.dy;
    const double lx = nx * dx;
    const double ly = ny * dy;
    const bool per_x = (grid.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid.cfg.bc_y == BoundaryType::Periodic);

    size_t newly_seeded = 0;
    for (int c_idx = 0; c_idx < n_copy; ++c_idx) {
        if (particles_.size() >= cfg_.max_particles) break;
        const auto& cand = h_seed_cands_(c_idx);
        const int k = cand.k;
        const int j = cand.j;
        const int i = cand.i;
        const double dz_loc = cand.dz_loc;

        for (int s = 0; s < n_per; ++s) {
            if (particles_.size() >= cfg_.max_particles) break;
            const uint64_t h0 = (static_cast<uint64_t>(seed_counter_++) << 20) ^
                                (static_cast<uint64_t>(k) << 12) ^
                                (static_cast<uint64_t>(j) << 6) ^
                                static_cast<uint64_t>(i);
            const double ox = (hash_unit(h0 + 1ULL) - 0.5) * 0.8 * dx;
            const double oy = (hash_unit(h0 + 2ULL) - 0.5) * 0.8 * dy;
            const double oz = (hash_unit(h0 + 3ULL) - 0.5) * 0.6 * dz_loc;
            const double fd = (n_per > 1)
                                  ? (static_cast<double>(s) / static_cast<double>(n_per - 1))
                                  : hash_unit(h0 + 4ULL);
            const double d0_mm = cfg_.embryo_d_min_mm +
                                 fd * (cfg_.embryo_d_max_mm - cfg_.embryo_d_min_mm);

            HailParticle p;
            p.x_m        = wrap_or_clamp((i + 0.5) * dx + ox, lx, per_x);
            p.y_m        = wrap_or_clamp((j + 0.5) * dy + oy, ly, per_y);
            p.z_m        = std::max(cand.z_sfc + 50.0, cand.z_s + oz);
            p.diam_m     = 1.0e-3 * d0_mm;
            p.max_diam_m = p.diam_m;
            p.age_s      = 0.0;
            p.seed_x_m   = static_cast<float>(p.x_m);
            p.seed_y_m   = static_cast<float>(p.y_m);
            p.active     = 1u;
            p.wet_growth = 0u;
            particles_.push_back(p);
            ++newly_seeded;
            ++total_seeded_;
            max_aloft_diam_mm_ = std::max(max_aloft_diam_mm_, d0_mm);
        }
    }
    return newly_seeded;
}

size_t GaleHailTracker::step(const Grid& grid, const ReferenceState& ref, const State& state,
                             double dt, SparseHazardCanvas500m& canvas, int ens_idx) {
    if (particles_.empty() || dt <= 0.0) return 0;

    bool any_active = false;
    for (const auto& p : particles_) {
        if (p.active) {
            any_active = true;
            break;
        }
    }
    if (!any_active) return 0;

    const int n_sub = std::max(1, static_cast<int>(std::ceil(dt / std::max(0.5, cfg_.max_sub_dt_s))));
    const double h_dt = dt / static_cast<double>(n_sub);
    const double d_min_m = 1.0e-3 * cfg_.min_alive_diam_mm;
    const double z_lid = grid.cfg.z_top - 100.0;

    const size_t np = particles_.size();
    const int np_i  = static_cast<int>(np);
    if (d_particles_.extent(0) < np) {
        const size_t new_cap = std::max(np, std::max<size_t>(256u, d_particles_.extent(0) * 2u));
        d_particles_ = View1D<detail::HailParticleDev>("gale.hail.particles", new_cap);
        h_particles_ = Kokkos::create_mirror_view(d_particles_);
        d_step_out_  = View1D<detail::HailStepOutput>("gale.hail.step_out", new_cap);
        h_step_out_  = Kokkos::create_mirror_view(d_step_out_);
    }

    for (size_t i = 0; i < np; ++i) {
        const HailParticle& src = particles_[i];
        detail::HailParticleDev dst;
        dst.x_m        = src.x_m;
        dst.y_m        = src.y_m;
        dst.z_m        = src.z_m;
        dst.diam_m     = src.diam_m;
        dst.max_diam_m = src.max_diam_m;
        dst.age_s      = src.age_s;
        dst.seed_x_m   = src.seed_x_m;
        dst.seed_y_m   = src.seed_y_m;
        dst.active     = src.active;
        dst.wet_growth = src.wet_growth;
        h_particles_(static_cast<int>(i)) = dst;
    }

    const Kokkos::pair<int, int> range(0, np_i);
    Kokkos::deep_copy(Kokkos::subview(d_particles_, range),
                      Kokkos::subview(h_particles_, range));

    // Advance all hailstone trajectories directly on ExecSpace sampling GPU 3D fields in-place
    launch_step_hail_rk2(grid, ref, state, ens_idx, np_i, n_sub, h_dt, d_min_m, z_lid,
                         d_particles_, d_step_out_);

    // Copy back ONLY the compact particle & step-output arrays (a few KB; ZERO 3D host copies!)
    Kokkos::deep_copy(Kokkos::subview(h_particles_, range),
                      Kokkos::subview(d_particles_, range));
    Kokkos::deep_copy(Kokkos::subview(h_step_out_, range),
                      Kokkos::subview(d_step_out_, range));

    size_t step_fallen = 0;
    for (size_t i = 0; i < np; ++i) {
        const detail::HailParticleDev& dp = h_particles_(static_cast<int>(i));
        HailParticle& p = particles_[i];
        p.x_m        = dp.x_m;
        p.y_m        = dp.y_m;
        p.z_m        = dp.z_m;
        p.diam_m     = dp.diam_m;
        p.max_diam_m = dp.max_diam_m;
        p.age_s      = dp.age_s;
        p.seed_x_m   = dp.seed_x_m;
        p.seed_y_m   = dp.seed_y_m;
        p.active     = dp.active;
        p.wet_growth = dp.wet_growth;

        const detail::HailStepOutput& out = h_step_out_(static_cast<int>(i));
        wet_growth_events_ += static_cast<size_t>(out.wet_cnt);
        max_aloft_diam_mm_ = std::max(max_aloft_diam_mm_, out.max_d_mm);
        if (out.melted_flag) ++total_melted_;
        if (out.fell_flag) {
            FallenHailstone fh;
            fh.x_m           = out.x_m;
            fh.y_m           = out.y_m;
            fh.seed_x_m      = out.seed_x_m;
            fh.seed_y_m      = out.seed_y_m;
            fh.diam_mm       = out.diam_mm;
            fh.max_diam_mm   = out.max_diam_mm;
            fh.vt_sfc        = out.vt_sfc;
            fh.ke_j          = out.ke_j;
            fh.flight_time_s = out.flight_time_s;
            canvas.deposit_hail(fh.x_m, fh.y_m,
                                static_cast<float>(fh.diam_mm),
                                static_cast<float>(fh.ke_j));
            fallen_.push_back(fh);
            max_sfc_diam_mm_ = std::max(max_sfc_diam_mm_, fh.diam_mm);
            ++step_fallen;
        }
    }

    // Compact inactive particles once inactive fraction grows large to keep memory lean
    if (particles_.size() > 1024u) {
        const size_t n_act = active_count();
        if (n_act * 2u < particles_.size()) {
            std::vector<HailParticle> compact;
            compact.reserve(n_act);
            for (const auto& p : particles_) {
                if (p.active) compact.push_back(p);
            }
            particles_.swap(compact);
        }
    }

    return step_fallen;
}

size_t GaleHailTracker::active_count() const {
    size_t c = 0;
    for (const auto& p : particles_) {
        if (p.active) ++c;
    }
    return c;
}

// =============================================================================
// 3. Swirling Strength & Resolved-Velocity Vorticity Budgets (Eq. 14)
// =============================================================================
void compute_swirling_strength_field(const Grid& grid, const State& state,
                                     int ens_idx, std::vector<double>& lambda_ci_3d) {
    const int nx = grid.cfg.nx;
    const int ny = grid.cfg.ny;
    const int nz = grid.cfg.nz;
    const int ng = grid.cfg.ng;
    const bool per_x = (grid.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid.cfg.bc_y == BoundaryType::Periodic);
    const double dx = grid.cfg.dx;
    const double dy = grid.cfg.dy;

    auto h_u = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.u);
    auto h_v = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.v);

    lambda_ci_3d.assign(static_cast<size_t>(nz) * static_cast<size_t>(ny) * static_cast<size_t>(nx), 0.0);

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const int gj  = ng + j;
            const int gjm = ng + wrap_or_clamp_idx(j - 1, ny, per_y);
            const int gjp = ng + wrap_or_clamp_idx(j + 1, ny, per_y);
            const double dy_span = (ny == 1) ? 1.0 : ((!per_y && (j == 0 || j == ny - 1)) ? dy : (2.0 * dy));
            for (int i = 0; i < nx; ++i) {
                const int gi  = ng + i;
                const int gim = ng + wrap_or_clamp_idx(i - 1, nx, per_x);
                const int gip = ng + wrap_or_clamp_idx(i + 1, nx, per_x);
                const double dx_span = (nx == 1) ? 1.0 : ((!per_x && (i == 0 || i == nx - 1)) ? dx : (2.0 * dx));

                // Exact C-grid normal derivatives at cell center + centered cross derivatives
                const double du_dx = (static_cast<double>(h_u(ens_idx, k, gj, gi + 1)) -
                                      static_cast<double>(h_u(ens_idx, k, gj, gi))) / dx;
                const double dv_dy = (static_cast<double>(h_v(ens_idx, k, gj + 1, gi)) -
                                      static_cast<double>(h_v(ens_idx, k, gj, gi))) / dy;

                const double u_n = 0.5 * (static_cast<double>(h_u(ens_idx, k, gjp, gi)) +
                                          static_cast<double>(h_u(ens_idx, k, gjp, gi + 1)));
                const double u_s = 0.5 * (static_cast<double>(h_u(ens_idx, k, gjm, gi)) +
                                          static_cast<double>(h_u(ens_idx, k, gjm, gi + 1)));
                const double v_e = 0.5 * (static_cast<double>(h_v(ens_idx, k, gj, gip)) +
                                          static_cast<double>(h_v(ens_idx, k, gj + 1, gip)));
                const double v_w = 0.5 * (static_cast<double>(h_v(ens_idx, k, gj, gim)) +
                                          static_cast<double>(h_v(ens_idx, k, gj + 1, gim)));

                const double du_dy = (ny > 1) ? ((u_n - u_s) / dy_span) : 0.0;
                const double dv_dx = (nx > 1) ? ((v_e - v_w) / dx_span) : 0.0;

                const size_t id = (static_cast<size_t>(k) * ny + j) * nx + i;
                lambda_ci_3d[id] = compute_okubo_weiss_lambda_ci(du_dx, du_dy, dv_dx, dv_dy);
            }
        }
    }
}

void compute_streamwise_ingestion_0_1km(const Grid& grid, const ReferenceState& ref,
                                        const State& state, int ens_idx,
                                        double u_storm, double v_storm,
                                        std::vector<double>& srh_0_1_out,
                                        std::vector<double>& omega_s_0_1_out) {
    HostEnv3D env;
    env.build(grid, ref, state, ens_idx);

    std::vector<double> du_dx, du_dy, du_dz;
    std::vector<double> dv_dx, dv_dy, dv_dz;
    std::vector<double> dw_dx, dw_dy, dw_dz;
    compute_physical_grad(env, env.u_c, du_dx, du_dy, du_dz);
    compute_physical_grad(env, env.v_c, dv_dx, dv_dy, dv_dz);
    compute_physical_grad(env, env.w_c, dw_dx, dw_dy, dw_dz);

    auto h_dzs = grid.host_dz_s();
    const int ng = grid.cfg.ng;

    const size_t n2 = static_cast<size_t>(env.ny) * static_cast<size_t>(env.nx);
    srh_0_1_out.assign(n2, 0.0);
    omega_s_0_1_out.assign(n2, 0.0);

    for (int j = 0; j < env.ny; ++j) {
        for (int i = 0; i < env.nx; ++i) {
            const double z0 = env.z_sfc[env.idx2(j, i)];
            double srh_acc  = 0.0;
            double oms_acc  = 0.0;
            double dz_acc   = 0.0;

            for (int k = 0; k < env.nz; ++k) {
                const size_t id = env.idx3(k, j, i);
                const double zagl = env.z_s[id] - z0;
                if (zagl > 1000.0) continue;

                const double dz  = static_cast<double>(h_dzs(k, ng + j, ng + i));
                const double ox  = dw_dy[id] - dv_dz[id];
                const double oy  = du_dz[id] - dw_dx[id];
                const double usr = env.u_c[id] - u_storm;
                const double vsr = env.v_c[id] - v_storm;
                const double spd = std::hypot(usr, vsr);
                const double hel = ox * usr + oy * vsr;
                const double oms = (spd > 1.0e-6) ? (hel / spd) : 0.0;

                srh_acc += hel * dz;
                oms_acc += oms * dz;
                dz_acc  += dz;
            }

            const size_t id2 = env.idx2(j, i);
            srh_0_1_out[id2]     = srh_acc;
            omega_s_0_1_out[id2] = (dz_acc > 0.0) ? (oms_acc / dz_acc) : 0.0;
        }
    }
}

void GaleVorticityBudget::clear() {
    parcels_.clear();
}

void GaleVorticityBudget::seed_parcels(const std::vector<std::array<double, 3>>& xyz_list,
                                       const Grid& grid, const ReferenceState& ref,
                                       const State& state, double u_storm, double v_storm,
                                       int ens_idx) {
    HostEnv3D env;
    env.build(grid, ref, state, ens_idx);

    std::vector<double> du_dx, du_dy, du_dz;
    std::vector<double> dv_dx, dv_dy, dv_dz;
    std::vector<double> dw_dx, dw_dy, dw_dz;
    compute_physical_grad(env, env.u_c, du_dx, du_dy, du_dz);
    compute_physical_grad(env, env.v_c, dv_dx, dv_dy, dv_dz);
    compute_physical_grad(env, env.w_c, dw_dx, dw_dy, dw_dz);

    auto h_cor = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.coriolis);
    const int ng = grid.cfg.ng;

    const size_t n3 = env.u_c.size();
    std::vector<double> ox(n3), oy(n3), oz(n3), lci(n3);
    for (int k = 0; k < env.nz; ++k) {
        for (int j = 0; j < env.ny; ++j) {
            for (int i = 0; i < env.nx; ++i) {
                const size_t id = env.idx3(k, j, i);
                const double f_cor = grid.cfg.enable_coriolis
                                         ? static_cast<double>(h_cor(ng + j, ng + i))
                                         : 0.0;
                ox[id]  = dw_dy[id] - dv_dz[id];
                oy[id]  = du_dz[id] - dw_dx[id];
                oz[id]  = dv_dx[id] - du_dy[id] + f_cor;
                lci[id] = compute_okubo_weiss_lambda_ci(du_dx[id], du_dy[id], dv_dx[id], dv_dy[id]);
            }
        }
    }

    for (const auto& pt : xyz_list) {
        VorticityParcel vp;
        vp.x_m = wrap_or_clamp(pt[0], env.lx, env.per_x);
        vp.y_m = wrap_or_clamp(pt[1], env.ly, env.per_y);
        vp.z_m = std::max(env.sample_z_sfc(vp.x_m, vp.y_m) + 10.0, pt[2]);

        vp.omega_init[0] = env.sample_field(ox, vp.x_m, vp.y_m, vp.z_m);
        vp.omega_init[1] = env.sample_field(oy, vp.x_m, vp.y_m, vp.z_m);
        vp.omega_init[2] = env.sample_field(oz, vp.x_m, vp.y_m, vp.z_m);
        vp.omega_resolved = vp.omega_init;

        const auto st = env.sample(vp.x_m, vp.y_m, vp.z_m);
        const double usr = st.u - u_storm;
        const double vsr = st.v - v_storm;
        const double spd = std::hypot(usr, vsr);
        vp.streamwise_vort_init = (spd > 1.0e-6)
                                      ? ((vp.omega_init[0] * usr + vp.omega_init[1] * vsr) / spd)
                                      : 0.0;
        vp.streamwise_vort_cur = vp.streamwise_vort_init;
        vp.max_abs_lambda_ci   = std::abs(env.sample_field(lci, vp.x_m, vp.y_m, vp.z_m));
        vp.active              = 1u;
        parcels_.push_back(vp);
    }
}

void GaleVorticityBudget::seed_box(const Grid& grid, const ReferenceState& ref, const State& state,
                                   double x_min_m, double x_max_m,
                                   double y_min_m, double y_max_m,
                                   double z_min_m, double z_max_m,
                                   int nx_p, int ny_p, int nz_p,
                                   double u_storm, double v_storm, int ens_idx) {
    std::vector<std::array<double, 3>> pts;
    pts.reserve(static_cast<size_t>(nx_p) * static_cast<size_t>(ny_p) * static_cast<size_t>(nz_p));
    for (int kz = 0; kz < nz_p; ++kz) {
        const double fz = (nz_p > 1) ? (static_cast<double>(kz) / static_cast<double>(nz_p - 1)) : 0.5;
        const double z = z_min_m + fz * (z_max_m - z_min_m);
        for (int jy = 0; jy < ny_p; ++jy) {
            const double fy = (ny_p > 1) ? (static_cast<double>(jy) / static_cast<double>(ny_p - 1)) : 0.5;
            const double y = y_min_m + fy * (y_max_m - y_min_m);
            for (int ix = 0; ix < nx_p; ++ix) {
                const double fx = (nx_p > 1) ? (static_cast<double>(ix) / static_cast<double>(nx_p - 1)) : 0.5;
                const double x = x_min_m + fx * (x_max_m - x_min_m);
                pts.push_back({x, y, z});
            }
        }
    }
    seed_parcels(pts, grid, ref, state, u_storm, v_storm, ens_idx);
}

void GaleVorticityBudget::step(const Grid& grid, const ReferenceState& ref, const ModelConfig& mcfg,
                               const State& state, double dt,
                               double u_storm, double v_storm, int ens_idx) {
    if (parcels_.empty() || dt <= 0.0) return;

    HostEnv3D env;
    env.build(grid, ref, state, ens_idx);

    const int nx = env.nx, ny = env.ny, nz = env.nz;
    const int ng = grid.cfg.ng;
    const size_t n3 = env.u_c.size();

    // 1. Velocity, density, and pressure gradients in physical SLEVE coordinates
    std::vector<double> du_dx, du_dy, du_dz;
    std::vector<double> dv_dx, dv_dy, dv_dz;
    std::vector<double> dw_dx, dw_dy, dw_dz;
    std::vector<double> drho_dx, drho_dy, drho_dz;
    std::vector<double> dp_dx, dp_dy, dp_dz;

    compute_physical_grad(env, env.u_c, du_dx, du_dy, du_dz);
    compute_physical_grad(env, env.v_c, dv_dx, dv_dy, dv_dz);
    compute_physical_grad(env, env.w_c, dw_dx, dw_dy, dw_dz);
    compute_physical_grad(env, env.rho, drho_dx, drho_dy, drho_dz);
    compute_physical_grad(env, env.p, dp_dx, dp_dy, dp_dz);

    auto h_cor   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.coriolis);
    auto h_dzs   = grid.host_dz_s();
    auto h_km    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.km);
    auto h_tke   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.tke);
    auto h_ustar = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.ustar);
    auto h_z0    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.z0_land);

    // 2. Resolved absolute vorticity omega_a, swirling strength, stretching/tilting,
    //    compressibility, and baroclinic RHS fields
    std::vector<double> ox(n3), oy(n3), oz(n3), lci(n3);
    std::vector<double> st_x(n3), st_y(n3), st_z(n3), tilt_z(n3), stretch_z(n3);
    std::vector<double> cmp_x(n3), cmp_y(n3), cmp_z(n3);
    std::vector<double> bar_x(n3), bar_y(n3), bar_z(n3);

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const size_t id = env.idx3(k, j, i);
                const double f_cor = grid.cfg.enable_coriolis
                                         ? static_cast<double>(h_cor(ng + j, ng + i))
                                         : 0.0;
                const double wax = dw_dy[id] - dv_dz[id];
                const double way = du_dz[id] - dw_dx[id];
                const double waz = dv_dx[id] - du_dy[id] + f_cor;
                ox[id] = wax;
                oy[id] = way;
                oz[id] = waz;

                lci[id] = compute_okubo_weiss_lambda_ci(du_dx[id], du_dy[id], dv_dx[id], dv_dy[id]);

                // Term 1: (omega_a . grad) u
                st_x[id]      = wax * du_dx[id] + way * du_dy[id] + waz * du_dz[id];
                st_y[id]      = wax * dv_dx[id] + way * dv_dy[id] + waz * dv_dz[id];
                tilt_z[id]    = wax * dw_dx[id] + way * dw_dy[id];
                stretch_z[id] = waz * dw_dz[id];
                st_z[id]      = tilt_z[id] + stretch_z[id];

                // Term 2: -omega_a (div u)
                const double div_u = du_dx[id] + dv_dy[id] + dw_dz[id];
                cmp_x[id] = -wax * div_u;
                cmp_y[id] = -way * div_u;
                cmp_z[id] = -waz * div_u;

                // Term 3: (grad rho x grad p) / rho^2
                const double inv_r2 = 1.0 / std::max(1.0e-8, env.rho[id] * env.rho[id]);
                bar_x[id] = (drho_dy[id] * dp_dz[id] - drho_dz[id] * dp_dy[id]) * inv_r2;
                bar_y[id] = (drho_dz[id] * dp_dx[id] - drho_dx[id] * dp_dz[id]) * inv_r2;
                bar_z[id] = (drho_dx[id] * dp_dy[id] - drho_dy[id] * dp_dx[id]) * inv_r2;
            }
        }
    }

    // 3. Term 4: Vertical PBL momentum tendency F_PBL = (1/rho) d/dz(rho K_mv du/dz) + surface drag
    std::vector<double> f_pbl_x(n3, 0.0), f_pbl_y(n3, 0.0), f_pbl_z(n3, 0.0);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int gj = ng + j;
            const int gi = ng + i;
            const double z0_sfc = std::max(1.0e-3, static_cast<double>(h_z0(gj, gi)));
            const double z_sfc0 = env.z_sfc[env.idx2(j, i)];

            // Compute vertical eddy viscosity profile K_mv(k) [m^2 s^-1]
            std::vector<double> km_v(static_cast<size_t>(nz), 0.0);
            for (int k = 0; k < nz; ++k) {
                const size_t id = env.idx3(k, j, i);
                const double zagl = std::max(10.0, env.z_s[id] - z_sfc0);
                const double l_mix = 1.0 / (1.0 / (0.4 * zagl) + 1.0 / 150.0);
                const double tke_k = std::max(0.05, static_cast<double>(h_tke(ens_idx, k, gj, gi)));
                const double km_diag = 0.25 * l_mix * std::sqrt(tke_k);
                const double km_st   = std::max(0.0, static_cast<double>(h_km(ens_idx, k, gj, gi)));
                // Cap vertical PBL viscosity to realistic boundary-layer scale (decays aloft)
                const double pbl_env = std::exp(-zagl / 2500.0);
                km_v[static_cast<size_t>(k)] = std::max(km_diag * pbl_env, std::min(km_st, 200.0) * pbl_env);
            }

            // Surface stress at bottom face k = 0 (quadratic drag law + MOST ustar)
            const size_t id0 = env.idx3(0, j, i);
            const double z1_agl = std::max(10.0, env.z_s[id0] - z_sfc0);
            const double cd_sfc = std::pow(0.4 / std::log(std::max(2.0, z1_agl / z0_sfc)), 2);
            const double spd0   = std::hypot(env.u_c[id0], env.v_c[id0]);
            const double us_val = static_cast<double>(h_ustar(ens_idx, gj, gi));
            const double cd_eff = std::max(cd_sfc, (spd0 > 0.5) ? ((us_val * us_val) / (spd0 * spd0)) : cd_sfc);

            const double tau0_x = -env.rho[id0] * cd_eff * spd0 * env.u_c[id0];
            const double tau0_y = -env.rho[id0] * cd_eff * spd0 * env.v_c[id0];

            // Vertical flux divergence (1/rho) * (tau_{k+1/2} - tau_{k-1/2}) / dz_k
            for (int k = 0; k < nz; ++k) {
                const size_t id = env.idx3(k, j, i);
                const double dz_k = std::max(1.0, static_cast<double>(h_dzs(k, gj, gi)));

                double flux_bot_x = 0.0, flux_bot_y = 0.0, flux_bot_z = 0.0;
                if (k == 0) {
                    flux_bot_x = tau0_x;
                    flux_bot_y = tau0_y;
                } else {
                    const size_t idm = env.idx3(k - 1, j, i);
                    const double dzm = std::max(1.0, env.z_s[id] - env.z_s[idm]);
                    const double rk  = 0.5 * (env.rho[idm] * km_v[static_cast<size_t>(k - 1)] +
                                              env.rho[id]  * km_v[static_cast<size_t>(k)]);
                    flux_bot_x = rk * (env.u_c[id] - env.u_c[idm]) / dzm;
                    flux_bot_y = rk * (env.v_c[id] - env.v_c[idm]) / dzm;
                    flux_bot_z = rk * (env.w_c[id] - env.w_c[idm]) / dzm;
                }

                double flux_top_x = 0.0, flux_top_y = 0.0, flux_top_z = 0.0;
                if (k < nz - 1) {
                    const size_t idp = env.idx3(k + 1, j, i);
                    const double dzp = std::max(1.0, env.z_s[idp] - env.z_s[id]);
                    const double rk  = 0.5 * (env.rho[id]  * km_v[static_cast<size_t>(k)] +
                                              env.rho[idp] * km_v[static_cast<size_t>(k + 1)]);
                    flux_top_x = rk * (env.u_c[idp] - env.u_c[id]) / dzp;
                    flux_top_y = rk * (env.v_c[idp] - env.v_c[id]) / dzp;
                    flux_top_z = rk * (env.w_c[idp] - env.w_c[id]) / dzp;
                }

                const double inv_rdz = 1.0 / (std::max(1.0e-4, env.rho[id]) * dz_k);
                f_pbl_x[id] = (flux_top_x - flux_bot_x) * inv_rdz;
                f_pbl_y[id] = (flux_top_y - flux_bot_y) * inv_rdz;
                f_pbl_z[id] = (flux_top_z - flux_bot_z) * inv_rdz;
            }
        }
    }

    std::vector<double> pbl_cx, pbl_cy, pbl_cz;
    compute_physical_curl(env, f_pbl_x, f_pbl_y, f_pbl_z, pbl_cx, pbl_cy, pbl_cz);

    // 4. Term 5: Conservative flux-form horizontal Smagorinsky SGS diffusion
    //    F_smag = (1/rho) div_h(rho * nu_h * grad_h u)
    const double cs_d2 = (mcfg.smag_cs * std::sqrt(env.dx * env.dy)) *
                         (mcfg.smag_cs * std::sqrt(env.dx * env.dy));
    std::vector<double> rho_nuh(n3, 0.0);
    for (size_t id = 0; id < n3; ++id) {
        const double d11 = du_dx[id];
        const double d22 = dv_dy[id];
        const double d12 = du_dy[id] + dv_dx[id];
        const double def = std::sqrt(2.0 * d11 * d11 + 2.0 * d22 * d22 + d12 * d12);
        const double nuh = std::max(mcfg.k_min, cs_d2 * def);
        rho_nuh[id] = env.rho[id] * nuh;
    }

    std::vector<double> f_smg_x(n3, 0.0), f_smg_y(n3, 0.0), f_smg_z(n3, 0.0);
    const double inv_dx2 = 1.0 / (env.dx * env.dx);
    const double inv_dy2 = 1.0 / (env.dy * env.dy);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const int jm = wrap_or_clamp_idx(j - 1, ny, env.per_y);
            const int jp = wrap_or_clamp_idx(j + 1, ny, env.per_y);
            for (int i = 0; i < nx; ++i) {
                const int im = wrap_or_clamp_idx(i - 1, nx, env.per_x);
                const int ip = wrap_or_clamp_idx(i + 1, nx, env.per_x);
                const size_t id  = env.idx3(k, j, i);
                const size_t idw = env.idx3(k, j, im);
                const size_t ide = env.idx3(k, j, ip);
                const size_t ids = env.idx3(k, jm, i);
                const size_t idn = env.idx3(k, jp, i);

                const double ke = 0.5 * (rho_nuh[id] + rho_nuh[ide]);
                const double kw = 0.5 * (rho_nuh[id] + rho_nuh[idw]);
                const double kn = 0.5 * (rho_nuh[id] + rho_nuh[idn]);
                const double ks = 0.5 * (rho_nuh[id] + rho_nuh[ids]);

                const double inv_r = 1.0 / std::max(1.0e-4, env.rho[id]);
                auto flux_div = [&](const std::vector<double>& fld) {
                    const double fx = (ke * (fld[ide] - fld[id]) - kw * (fld[id] - fld[idw])) * inv_dx2;
                    const double fy = (kn * (fld[idn] - fld[id]) - ks * (fld[id] - fld[ids])) * inv_dy2;
                    return (fx + fy) * inv_r;
                };
                f_smg_x[id] = flux_div(env.u_c);
                f_smg_y[id] = flux_div(env.v_c);
                f_smg_z[id] = flux_div(env.w_c);
            }
        }
    }

    std::vector<double> smg_cx, smg_cy, smg_cz;
    compute_physical_curl(env, f_smg_x, f_smg_y, f_smg_z, smg_cx, smg_cy, smg_cz);

    // 5. RK2 parcel advection + midpoint resolved-velocity cumulative budget integration (Eq. 14)
    const double z_lid = grid.cfg.z_top - 100.0;
    const int n_sub = std::max(1, static_cast<int>(std::ceil(dt / 5.0)));
    const double h_dt = dt / static_cast<double>(n_sub);

    Kokkos::parallel_for(
        "gale.vort_budget_rk2",
        Kokkos::RangePolicy<HostExecSpace>(0, static_cast<int>(parcels_.size())),
        [&](int idx) {
            VorticityParcel& vp = parcels_[static_cast<size_t>(idx)];
            if (!vp.active) return;

            for (int sub = 0; sub < n_sub; ++sub) {
                const auto v1 = env.sample(vp.x_m, vp.y_m, vp.z_m);
                const double x_mid = wrap_or_clamp(vp.x_m + 0.5 * h_dt * v1.u, env.lx, env.per_x);
                const double y_mid = wrap_or_clamp(vp.y_m + 0.5 * h_dt * v1.v, env.ly, env.per_y);
                const double z_sfc_m = env.sample_z_sfc(x_mid, y_mid);
                const double z_mid = std::max(z_sfc_m + 10.0, std::min(z_lid, vp.z_m + 0.5 * h_dt * v1.w));

                const auto v2 = env.sample(x_mid, y_mid, z_mid);

                // Evaluate all 5 resolved-velocity RHS terms at midpoint (x_mid, y_mid, z_mid)
                const double dst[3] = {
                    env.sample_field(st_x, x_mid, y_mid, z_mid),
                    env.sample_field(st_y, x_mid, y_mid, z_mid),
                    env.sample_field(st_z, x_mid, y_mid, z_mid)
                };
                const double dcmp[3] = {
                    env.sample_field(cmp_x, x_mid, y_mid, z_mid),
                    env.sample_field(cmp_y, x_mid, y_mid, z_mid),
                    env.sample_field(cmp_z, x_mid, y_mid, z_mid)
                };
                const double dbar[3] = {
                    env.sample_field(bar_x, x_mid, y_mid, z_mid),
                    env.sample_field(bar_y, x_mid, y_mid, z_mid),
                    env.sample_field(bar_z, x_mid, y_mid, z_mid)
                };
                const double dpbl[3] = {
                    env.sample_field(pbl_cx, x_mid, y_mid, z_mid),
                    env.sample_field(pbl_cy, x_mid, y_mid, z_mid),
                    env.sample_field(pbl_cz, x_mid, y_mid, z_mid)
                };
                const double dsmg[3] = {
                    env.sample_field(smg_cx, x_mid, y_mid, z_mid),
                    env.sample_field(smg_cy, x_mid, y_mid, z_mid),
                    env.sample_field(smg_cz, x_mid, y_mid, z_mid)
                };

                for (int c = 0; c < 3; ++c) {
                    vp.domega_stretch_tilt[c] += h_dt * dst[c];
                    vp.domega_compress[c]     += h_dt * dcmp[c];
                    vp.domega_baroclinic[c]   += h_dt * dbar[c];
                    vp.domega_pbl[c]          += h_dt * dpbl[c];
                    vp.domega_smag[c]         += h_dt * dsmg[c];
                    vp.domega_total[c]        += h_dt * (dst[c] + dcmp[c] + dbar[c] + dpbl[c] + dsmg[c]);
                }

                vp.domega_z_tilting    += h_dt * env.sample_field(tilt_z, x_mid, y_mid, z_mid);
                vp.domega_z_stretching += h_dt * env.sample_field(stretch_z, x_mid, y_mid, z_mid);

                const double usr_m = v2.u - u_storm;
                const double vsr_m = v2.v - v_storm;
                const double spd_m = std::hypot(usr_m, vsr_m);
                if (spd_m > 1.0e-6) {
                    vp.streamwise_baro_accum += h_dt * ((dbar[0] * usr_m + dbar[1] * vsr_m) / spd_m);
                }

                // Advance parcel position
                vp.x_m = wrap_or_clamp(vp.x_m + h_dt * v2.u, env.lx, env.per_x);
                vp.y_m = wrap_or_clamp(vp.y_m + h_dt * v2.v, env.ly, env.per_y);
                const double z_sfc_n = env.sample_z_sfc(vp.x_m, vp.y_m);
                vp.z_m = std::max(z_sfc_n + 10.0, std::min(z_lid, vp.z_m + h_dt * v2.w));
                vp.time_integrated_s += h_dt;
            }

            // Update current resolved vorticity, streamwise vorticity, and peak |lambda_ci|
            vp.omega_resolved[0] = env.sample_field(ox, vp.x_m, vp.y_m, vp.z_m);
            vp.omega_resolved[1] = env.sample_field(oy, vp.x_m, vp.y_m, vp.z_m);
            vp.omega_resolved[2] = env.sample_field(oz, vp.x_m, vp.y_m, vp.z_m);

            const auto vf = env.sample(vp.x_m, vp.y_m, vp.z_m);
            const double usr = vf.u - u_storm;
            const double vsr = vf.v - v_storm;
            const double spd = std::hypot(usr, vsr);
            vp.streamwise_vort_cur = (spd > 1.0e-6)
                                         ? ((vp.omega_resolved[0] * usr + vp.omega_resolved[1] * vsr) / spd)
                                         : 0.0;
            const double cur_lci = std::abs(env.sample_field(lci, vp.x_m, vp.y_m, vp.z_m));
            vp.max_abs_lambda_ci = std::max(vp.max_abs_lambda_ci, cur_lci);
        });
}

}  // namespace echo::gale
