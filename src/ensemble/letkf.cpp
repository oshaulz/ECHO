#include "ensemble/letkf.hpp"
#include "dynamics/boundary.hpp"
#include "ensemble/diagnostics.hpp"
#include "io/abi_radiance_op.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace echo::da {

namespace detail {
struct DesrAccum {
    double sum_d2;
    double sum_sp;
    double d2_n[4];
    double b2_n[4];
    double chi2[4];
    int    cnt[4];

    ECHO_INLINE DesrAccum() : sum_d2(0.0), sum_sp(0.0) {
        for (int c = 0; c < 4; ++c) {
            d2_n[c] = 0.0;
            b2_n[c] = 0.0;
            chi2[c] = 0.0;
            cnt[c]  = 0;
        }
    }
    KOKKOS_DEFAULTED_FUNCTION DesrAccum(const DesrAccum&) = default;
    KOKKOS_DEFAULTED_FUNCTION DesrAccum& operator=(const DesrAccum&) = default;

    ECHO_INLINE void operator+=(const DesrAccum& o) {
        sum_d2 += o.sum_d2;
        sum_sp += o.sum_sp;
        for (int c = 0; c < 4; ++c) {
            d2_n[c] += o.d2_n[c];
            b2_n[c] += o.b2_n[c];
            chi2[c] += o.chi2[c];
            cnt[c]  += o.cnt[c];
        }
    }
};
}  // namespace detail

namespace {

using detail::DesrAccum;

constexpr int MAX_ENS = 64;

// Gaspari & Cohn (1999) 5th-order piecewise rational compact correlation function.
// r = distance / L_half; vanishes identically for r >= 2.0.
ECHO_INLINE SolverReal gaspari_cohn(SolverReal r) {
    if (r >= SolverReal(2.0)) return SolverReal(0.0);
    if (r <= SolverReal(0.0)) return SolverReal(1.0);
    SolverReal r2 = r * r;
    SolverReal r3 = r2 * r;
    SolverReal r4 = r2 * r2;
    SolverReal r5 = r4 * r;
    if (r <= SolverReal(1.0)) {
        return SolverReal(1.0) - SolverReal(0.25) * r5 + SolverReal(0.5) * r4 +
               SolverReal(0.625) * r3 - SolverReal(5.0 / 3.0) * r2;
    } else {
        return (SolverReal(1.0 / 12.0) * r5 - SolverReal(0.5) * r4 +
                SolverReal(0.625) * r3 + SolverReal(5.0 / 3.0) * r2 -
                SolverReal(5.0) * r + SolverReal(4.0) -
                SolverReal(2.0 / 3.0) / r);
    }
}

using TeamPolicy    = Kokkos::TeamPolicy<ExecSpace>;
using MemberType    = TeamPolicy::member_type;
using ScratchView2D = Kokkos::View<SolverReal**, Kokkos::LayoutRight,
                                   ExecSpace::scratch_memory_space,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using ScratchView1D = Kokkos::View<SolverReal*,
                                   ExecSpace::scratch_memory_space,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

// Self-contained team-parallel symmetric Jacobi eigensolver operating in Kokkos shared scratchpad.
// Input: symmetric A(n, n) (destroyed). Output: eigenvalues eval(n), orthonormal eigenvectors V(n, n).
ECHO_INLINE void jacobi_eigen_sym_team(const MemberType& team, int n,
                                       const ScratchView2D& A,
                                       const ScratchView1D& eval,
                                       const ScratchView2D& V) {
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n), [&](int i) {
        for (int j = 0; j < n; ++j) {
            V(i, j) = (i == j) ? SolverReal(1.0) : SolverReal(0.0);
        }
    });
    team.team_barrier();

    constexpr int max_sweeps = 12;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        SolverReal off_norm = SolverReal(0.0);
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, n),
            [&](int p, SolverReal& lsum) {
                for (int q = p + 1; q < n; ++q) {
                    SolverReal apq = A(p, q);
                    lsum += apq * apq;
                }
            },
            off_norm);
        if (off_norm < SolverReal(1.0e-18)) break;

        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                SolverReal apq = A(p, q);
                if (Kokkos::abs(apq) < SolverReal(1.0e-15)) continue;

                SolverReal app = A(p, p);
                SolverReal aqq = A(q, q);
                SolverReal tau = (aqq - app) / (SolverReal(2.0) * apq);
                SolverReal t = (tau >= SolverReal(0.0))
                                   ? (SolverReal(1.0) / (tau + Kokkos::sqrt(SolverReal(1.0) + tau * tau)))
                                   : (-SolverReal(1.0) / (-tau + Kokkos::sqrt(SolverReal(1.0) + tau * tau)));
                SolverReal c = SolverReal(1.0) / Kokkos::sqrt(SolverReal(1.0) + t * t);
                SolverReal s = t * c;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n), [&](int r) {
                    if (r != p && r != q) {
                        SolverReal arp = A(r, p);
                        SolverReal arq = A(r, q);
                        SolverReal nrp = c * arp - s * arq;
                        SolverReal nrq = s * arp + c * arq;
                        A(r, p) = nrp;
                        A(p, r) = nrp;
                        A(r, q) = nrq;
                        A(q, r) = nrq;
                    }
                    SolverReal vrp = V(r, p);
                    SolverReal vrq = V(r, q);
                    V(r, p) = c * vrp - s * vrq;
                    V(r, q) = s * vrp + c * vrq;
                });
                team.team_barrier();

                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    A(p, p) = app - t * apq;
                    A(q, q) = aqq + t * apq;
                    A(p, q) = SolverReal(0.0);
                    A(q, p) = SolverReal(0.0);
                });
                team.team_barrier();
            }
        }
    }

    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n), [&](int i) {
        eval(i) = A(i, i);
    });
    team.team_barrier();
}

ECHO_INLINE Real eval_obs_interp2d(int e, int gj0, int gj1, int gi0, int gi1,
                                   Real wx, Real wy, const View3D<Real>& f) {
    const Real v00 = f(e, gj0, gi0), v10 = f(e, gj0, gi1);
    const Real v01 = f(e, gj1, gi0), v11 = f(e, gj1, gi1);
    return (Real(1.0) - wy) * ((Real(1.0) - wx) * v00 + wx * v10) +
           wy * ((Real(1.0) - wx) * v01 + wx * v11);
}

ECHO_INLINE double eval_obs_psfc_at(int e, int jj, int ii, double z_stn,
                                    const ReferenceState::RefView& th_bar,
                                    const ReferenceState::RefView& pi_bar,
                                    const Grid::MetricView& z_s,
                                    const View4D<Real>& thp,
                                    const View4D<Real>& pip,
                                    const View4D<Real>& qv) {
    const double g_cp  = double(phys::g) / double(phys::cp);
    const double cp_rd = double(phys::cp) / double(phys::Rd);
    const double p0_d  = double(phys::p0);
    const double rv_m1 = double(phys::rv_rd_m1);
    const double th1  = static_cast<double>(th_bar(0, jj, ii) + thp(e, 0, jj, ii));
    const double qv1  = Kokkos::max(0.0, static_cast<double>(qv(e, 0, jj, ii)));
    const double thv1 = Kokkos::max(150.0, th1 * (1.0 + rv_m1 * qv1));
    const double pi1  = Kokkos::max(0.05, static_cast<double>(pi_bar(0, jj, ii) + pip(e, 0, jj, ii)));
    const double dz   = static_cast<double>(z_s(0, jj, ii)) - z_stn;
    const double pi_s = Kokkos::max(0.05, pi1 + (g_cp / thv1) * dz);
    return p0_d * Kokkos::pow(pi_s, cp_rd);
}

// Exact vertical column-integrated water vapor H_IPW(x) = sum_k rho_k * qv_k * dz_k [mm == kg m^-2]
ECHO_INLINE double eval_obs_ipw_at(int e, int jj, int ii, int nz,
                                   const ReferenceState::RefView& rho_bar,
                                   const Grid::MetricView& dz_s,
                                   const View4D<Real>& qv) {
    double ipw = 0.0;
    for (int k = 0; k < nz; ++k) {
        const double qvk = Kokkos::max(0.0, static_cast<double>(qv(e, k, jj, ii)));
        ipw += static_cast<double>(rho_bar(k, jj, ii)) * qvk * static_cast<double>(dz_s(k, jj, ii));
    }
    return ipw;
}

// All-sky GOES-18/19 ABI brightness temperature H_BT(x) [K] via ECHO native correlated-k RT:
// Single bilinear column fetcher (5-field incl. qr, 0 B stack arrays) eliminating cloud-edge
// Jensen mismatch vs eval_abi_obs_gpu and providing 4x faster FGAT ABI evaluation.
struct LetkfAbiBilinearFetcher {
    int e;
    int gj0, gj1, gi0, gi1;
    double w00, w10, w01, w11;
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
    View4D<StorageReal> qr;
    bool has_2cat;
    View4D<StorageReal> qi2;

    ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& qck,
                                double& qik, double& qrk, double& pfk, double& amk) const {
        const int jj[2] = {gj0, gj1};
        const int ii[2] = {gi0, gi1};
        const double wh[4] = {w00, w10, w01, w11};
        double th_m = 0.0, pi_m = 0.0, qv_m = 0.0, qc_m = 0.0, qi_m = 0.0, qr_m = 0.0, am_m = 0.0;
        for (int c = 0; c < 4; ++c) {
            const int gj = jj[c >> 1], gi = ii[c & 1];
            const double w = wh[c];
            th_m += w * static_cast<double>(th_bar(k, gj, gi) + thp(e, k, gj, gi));
            pi_m += w * Kokkos::max(0.05, static_cast<double>(pi_bar(k, gj, gi) + pip(e, k, gj, gi)));
            qv_m += w * Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
            qc_m += w * Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(e, k, gj, gi))));
            double qi_c = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(e, k, gj, gi))));
            if (has_2cat) qi_c += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(e, k, gj, gi))));
            qi_m += w * qi_c;
            qr_m += w * Kokkos::max(0.0, static_cast<double>(static_cast<float>(qr(e, k, gj, gi))));
            am_m += w * (static_cast<double>(rho_bar(k, gj, gi)) * static_cast<double>(dz_s(k, gj, gi)));
        }
        Tk  = th_m * pi_m;
        qvk = qv_m;
        qck = qc_m;
        qik = qi_m;
        qrk = qr_m;
        pfk = Kokkos::pow(pi_m, cp_rd);
        amk = am_m;
    }
};

ECHO_INLINE double eval_obs_abi_bilinear(int ch, int e,
                                         int gj0, int gj1, int gi0, int gi1,
                                         double wx, double wy,
                                         int gj_s, int gi_s,
                                         int nz, double zen_deg,
                                         const ReferenceState::RefView& th_bar,
                                         const ReferenceState::RefView& pi_bar,
                                         const ReferenceState::RefView& rho_bar,
                                         const Grid::MetricView& dz_s,
                                         const View4D<Real>& thp,
                                         const View4D<Real>& pip,
                                         const View4D<Real>& qv,
                                         const View4D<StorageReal>& qc,
                                         const View4D<StorageReal>& qi,
                                         const View4D<StorageReal>& qr,
                                         bool has_2cat,
                                         const View4D<StorageReal>& qi2,
                                         const View3D<Real>& t_skin,
                                         const View2D<Real>& land_mask,
                                         const View3D<Real>& snow_swe,
                                         const View2D<Real>& emiss_land) {
    const double cp_rd = double(phys::cp) / double(phys::Rd);
    const double w00 = (1.0 - wy) * (1.0 - wx);
    const double w10 = (1.0 - wy) * wx;
    const double w01 = wy * (1.0 - wx);
    const double w11 = wy * wx;
    const LetkfAbiBilinearFetcher fetch{e, gj0, gj1, gi0, gi1, w00, w10, w01, w11, cp_rd,
                                        th_bar, pi_bar, rho_bar, dz_s,
                                        thp, pip, qv, qc, qi, qr, has_2cat, qi2};
    const double fl = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(land_mask(gj_s, gi_s))));
    const double fs = Kokkos::min(1.0, Kokkos::max(0.0, static_cast<double>(snow_swe(e, gj_s, gi_s))) / 25.0);
    const double em_l = static_cast<double>(emiss_land(gj_s, gi_s)) +
                        Kokkos::max(0.0, (fs - 0.2) / 0.8) * Kokkos::max(0.0, 0.985 - static_cast<double>(emiss_land(gj_s, gi_s)));
    const double em_oc = abi::ocean_ir103_emissivity(zen_deg);
    const double em_sfc = fl * em_l + (1.0 - fl) * em_oc;
    const double ts = static_cast<double>(t_skin(e, gj_s, gi_s));
    return abi::eval_column_bt_allsky_stream(ch, nz, fetch, ts, em_sfc, zen_deg);
}

ECHO_INLINE Real eval_obs_cell_3d(ObsType otype, int e, int k, int jj, int ii,
                                  const ReferenceState::RefView& th_bar,
                                  const ReferenceState::RefView& pi_bar,
                                  const ReferenceState::RefView& rho_bar,
                                  const View4D<Real>& u,
                                  const View4D<Real>& v,
                                  const View4D<Real>& w,
                                  const View4D<Real>& thp,
                                  const View4D<Real>& pip,
                                  const View4D<Real>& qv,
                                  const View4D<StorageReal>& qr,
                                  const View4D<StorageReal>& nr,
                                  const View4D<StorageReal>& qi,
                                  const View4D<StorageReal>& qir,
                                  const View4D<StorageReal>& bir,
                                  const View4D<StorageReal>& ni,
                                  bool has_2cat,
                                  const View4D<StorageReal>& qi2,
                                  const View4D<StorageReal>& qir2,
                                  const View4D<StorageReal>& bir2,
                                  const View4D<StorageReal>& ni2) {
    if (otype == ObsType::Theta3D) return th_bar(k, jj, ii) + thp(e, k, jj, ii);
    if (otype == ObsType::T3D) {
        const Real pi_t = Kokkos::max(Real(0.05), pi_bar(k, jj, ii) + pip(e, k, jj, ii));
        return (th_bar(k, jj, ii) + thp(e, k, jj, ii)) * pi_t;
    }
    if (otype == ObsType::Qv3D) return qv(e, k, jj, ii);
    if (otype == ObsType::U3D || otype == ObsType::RadarU3D)
        return Real(0.5) * (u(e, k, jj, ii) + u(e, k, jj, ii + 1));
    if (otype == ObsType::V3D || otype == ObsType::RadarV3D)
        return Real(0.5) * (v(e, k, jj, ii) + v(e, k, jj + 1, ii));
    if (otype == ObsType::W3D) return Real(0.5) * (w(e, k, jj, ii) + w(e, k + 1, jj, ii));
    if (otype == ObsType::RadarDBZ) {
        const Real pi_t = Kokkos::max(Real(0.05), pi_bar(k, jj, ii) + pip(e, k, jj, ii));
        const Real T_k  = (th_bar(k, jj, ii) + thp(e, k, jj, ii)) * pi_t;
        if (has_2cat) {
            return ensemble::compute_p3_reflectivity_dbz(
                rho_bar(k, jj, ii),
                static_cast<Real>(qr(e, k, jj, ii)), static_cast<Real>(nr(e, k, jj, ii)),
                static_cast<Real>(qi(e, k, jj, ii)), static_cast<Real>(qir(e, k, jj, ii)),
                static_cast<Real>(bir(e, k, jj, ii)), static_cast<Real>(ni(e, k, jj, ii)),
                static_cast<Real>(qi2(e, k, jj, ii)), static_cast<Real>(qir2(e, k, jj, ii)),
                static_cast<Real>(bir2(e, k, jj, ii)), static_cast<Real>(ni2(e, k, jj, ii)), T_k);
        }
        return ensemble::compute_p3_reflectivity_dbz(
            rho_bar(k, jj, ii),
            static_cast<Real>(qr(e, k, jj, ii)), static_cast<Real>(nr(e, k, jj, ii)),
            static_cast<Real>(qi(e, k, jj, ii)), static_cast<Real>(qir(e, k, jj, ii)),
            static_cast<Real>(bir(e, k, jj, ii)), static_cast<Real>(ni(e, k, jj, ii)), T_k);
    }
    return Real(0.0);
}

ECHO_INLINE Real eval_obs_interp3d_level(ObsType otype, int e, int k,
                                         int gj0, int gj1, int gi0, int gi1, Real wx, Real wy,
                                         const ReferenceState::RefView& th_bar,
                                         const ReferenceState::RefView& pi_bar,
                                         const ReferenceState::RefView& rho_bar,
                                         const View4D<Real>& u,
                                         const View4D<Real>& v,
                                         const View4D<Real>& w,
                                         const View4D<Real>& thp,
                                         const View4D<Real>& pip,
                                         const View4D<Real>& qv,
                                         const View4D<StorageReal>& qr,
                                         const View4D<StorageReal>& nr,
                                         const View4D<StorageReal>& qi,
                                         const View4D<StorageReal>& qir,
                                         const View4D<StorageReal>& bir,
                                         const View4D<StorageReal>& ni,
                                         bool has_2cat,
                                         const View4D<StorageReal>& qi2,
                                         const View4D<StorageReal>& qir2,
                                         const View4D<StorageReal>& bir2,
                                         const View4D<StorageReal>& ni2) {
    const Real c00 = eval_obs_cell_3d(otype, e, k, gj0, gi0, th_bar, pi_bar, rho_bar,
                                      u, v, w, thp, pip, qv, qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    const Real c10 = eval_obs_cell_3d(otype, e, k, gj0, gi1, th_bar, pi_bar, rho_bar,
                                      u, v, w, thp, pip, qv, qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    const Real c01 = eval_obs_cell_3d(otype, e, k, gj1, gi0, th_bar, pi_bar, rho_bar,
                                      u, v, w, thp, pip, qv, qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    const Real c11 = eval_obs_cell_3d(otype, e, k, gj1, gi1, th_bar, pi_bar, rho_bar,
                                      u, v, w, thp, pip, qv, qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    return (Real(1.0) - wy) * ((Real(1.0) - wx) * c00 + wx * c10) +
           wy * ((Real(1.0) - wx) * c01 + wx * c11);
}

// NVCC-safe hoisted team-parallel RTPS field updaters (handles both Real and StorageReal views)
template <typename MemberT, typename ScalarT>
ECHO_INLINE void letkf_update_var_at(const MemberT& team, int ne,
                                     const ScratchView1D& w_bar,
                                     const ScratchView2D& C,
                                     const ScratchView1D& tmp1,
                                     const ScratchView1D& tmp2,
                                     SolverReal rtps_a,
                                     const View4D<ScalarT>& f,
                                     int k, int jj, int ii, bool clamp_nonneg) {
    SolverReal mean_b = SolverReal(0.0);
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, ne),
        [&](int e, SolverReal& lsum) {
            SolverReal ve = static_cast<SolverReal>(static_cast<Real>(f(e, k, jj, ii)));
            tmp1(e) = ve;
            lsum += ve;
        },
        mean_b);
    mean_b /= static_cast<SolverReal>(ne);

    SolverReal var_b = SolverReal(0.0), dmean = SolverReal(0.0);
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, ne),
        [&](int e, SolverReal& lvar, SolverReal& ldm) {
            SolverReal p = tmp1(e) - mean_b;
            tmp1(e) = p;
            lvar += p * p;
            ldm += p * w_bar(e);
        },
        var_b, dmean);
    team.team_barrier();
    SolverReal std_b  = Kokkos::sqrt(var_b / static_cast<SolverReal>(ne - 1));
    SolverReal mean_a = mean_b + dmean;

    SolverReal var_a = SolverReal(0.0);
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, ne),
        [&](int b, SolverReal& lvar) {
            SolverReal p = SolverReal(0.0);
            for (int a = 0; a < ne; ++a) p += tmp1(a) * C(a, b);
            tmp2(b) = p;
            lvar += p * p;
        },
        var_a);
    SolverReal std_a = Kokkos::sqrt(var_a / static_cast<SolverReal>(ne - 1));
    SolverReal inf   = (std_a > SolverReal(1.0e-10))
                           ? Kokkos::min(SolverReal(2.5),
                                         ((SolverReal(1.0) - rtps_a) * std_a + rtps_a * std_b) / std_a)
                           : SolverReal(1.0);
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ne), [&](int e) {
        SolverReal val = mean_a + inf * tmp2(e);
        if (clamp_nonneg && val < SolverReal(0.0)) val = SolverReal(0.0);
        f(e, k, jj, ii) = ScalarT(static_cast<Real>(val));
    });
    team.team_barrier();
}

template <typename MemberT>
ECHO_INLINE void letkf_update_sfc(const MemberT& team, int ne,
                                  const ScratchView1D& w_bar,
                                  const ScratchView2D& C,
                                  const ScratchView1D& tmp1,
                                  const ScratchView1D& tmp2,
                                  SolverReal rtps_a,
                                  const View3D<Real>& f,
                                  int j, int i, bool clamp_nonneg) {
    SolverReal mean_b = SolverReal(0.0);
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, ne),
        [&](int e, SolverReal& lsum) {
            SolverReal ve = static_cast<SolverReal>(f(e, j, i));
            tmp1(e) = ve;
            lsum += ve;
        },
        mean_b);
    mean_b /= static_cast<SolverReal>(ne);

    SolverReal var_b = SolverReal(0.0), dmean = SolverReal(0.0);
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, ne),
        [&](int e, SolverReal& lvar, SolverReal& ldm) {
            SolverReal p = tmp1(e) - mean_b;
            tmp1(e) = p;
            lvar += p * p;
            ldm += p * w_bar(e);
        },
        var_b, dmean);
    team.team_barrier();
    SolverReal std_b  = Kokkos::sqrt(var_b / static_cast<SolverReal>(ne - 1));
    SolverReal mean_a = mean_b + dmean;

    SolverReal var_a = SolverReal(0.0);
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, ne),
        [&](int b, SolverReal& lvar) {
            SolverReal p = SolverReal(0.0);
            for (int a = 0; a < ne; ++a) p += tmp1(a) * C(a, b);
            tmp2(b) = p;
            lvar += p * p;
        },
        var_a);
    SolverReal std_a = Kokkos::sqrt(var_a / static_cast<SolverReal>(ne - 1));
    SolverReal inf   = (std_a > SolverReal(1.0e-10))
                           ? Kokkos::min(SolverReal(2.5),
                                         ((SolverReal(1.0) - rtps_a) * std_a + rtps_a * std_b) / std_a)
                           : SolverReal(1.0);
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ne), [&](int e) {
        SolverReal val = mean_a + inf * tmp2(e);
        if (clamp_nonneg && val < SolverReal(0.0)) val = SolverReal(0.0);
        f(e, j, i) = static_cast<Real>(val);
    });
    team.team_barrier();
}

// Device-inline observation forward operator H(x_e) evaluated at continuous grid coords
ECHO_INLINE Real eval_obs_operator(const Observation& obs, int e,
                                   const GridConfig& gcfg,
                                   const Grid::MetricView& z_s,
                                   const Grid::MetricView& z_w,
                                   const Grid::MetricView& dz_s,
                                   const ReferenceState::RefView& th_bar,
                                   const ReferenceState::RefView& pi_bar,
                                   const ReferenceState::RefView& rho_bar,
                                   const View4D<Real>& u,
                                   const View4D<Real>& v,
                                   const View4D<Real>& w,
                                   const View4D<Real>& thp,
                                   const View4D<Real>& pip,
                                   const View4D<Real>& qv,
                                   const View4D<StorageReal>& qc,
                                   const View4D<StorageReal>& qr,
                                   const View4D<StorageReal>& nr,
                                   const View4D<StorageReal>& qi,
                                   const View4D<StorageReal>& qir,
                                   const View4D<StorageReal>& bir,
                                   const View4D<StorageReal>& ni,
                                   bool has_2cat,
                                   const View4D<StorageReal>& qi2,
                                   const View4D<StorageReal>& qir2,
                                   const View4D<StorageReal>& bir2,
                                   const View4D<StorageReal>& ni2,
                                   const View3D<Real>& t2m,
                                   const View3D<Real>& q2m,
                                   const View3D<Real>& u10m,
                                   const View3D<Real>& v10m,
                                   const View3D<Real>& t_skin,
                                   const View2D<Real>& land_mask,
                                   const View3D<Real>& snow_swe,
                                   const View2D<Real>& emiss_land) {
    // Continuous interior cell index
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

    const auto otype = static_cast<ObsType>(obs.type);
    if (otype == ObsType::T2m || otype == ObsType::Q2m ||
        otype == ObsType::U10m || otype == ObsType::V10m) {
        // Coastal mask-aware snap: exact 0-ULP bilinear on open water (>4 km) & uniform masks;
        // prevents cross-coast land/water leak on coastal METARs & piers (matches eval_3dvar_obs_gpu).
        const bool o_land = (static_cast<double>(obs.land_mask) >= 0.5);
        const bool m00 = (static_cast<double>(land_mask(gj0, gi0)) >= 0.5);
        const bool m10 = (static_cast<double>(land_mask(gj0, gi1)) >= 0.5);
        const bool m01 = (static_cast<double>(land_mask(gj1, gi0)) >= 0.5);
        const bool m11 = (static_cast<double>(land_mask(gj1, gi1)) >= 0.5);
        if (m00 != o_land || m10 != o_land || m01 != o_land || m11 != o_land) {
            const int i_s = Kokkos::max(0, Kokkos::min(gcfg.nx - 1,
                                static_cast<int>(Kokkos::floor(obs.x_m / static_cast<Real>(gcfg.dx)))));
            const int j_s = (gcfg.ny > 1)
                                ? Kokkos::max(0, Kokkos::min(gcfg.ny - 1,
                                      static_cast<int>(Kokkos::floor(obs.y_m / static_cast<Real>(gcfg.dy)))))
                                : 0;
            int best_d2 = 999999, bi = -1, bj = -1;
            const int dj_lo = (gcfg.ny > 1) ? -3 : 0;
            const int dj_hi = (gcfg.ny > 1) ? 3 : 0;
            for (int dj = dj_lo; dj <= dj_hi; ++dj) {
                const int nj = j_s + dj;
                if (nj < 0 || nj >= gcfg.ny) continue;
                for (int di = -3; di <= 3; ++di) {
                    const int ni = i_s + di;
                    if (ni < 0 || ni >= gcfg.nx) continue;
                    if ((static_cast<double>(land_mask(gcfg.ng + nj, gcfg.ng + ni)) >= 0.5) == o_land) {
                        const int d2 = di * di + dj * dj;
                        if (d2 < best_d2) { best_d2 = d2; bi = ni; bj = nj; }
                    }
                }
            }
            if (bi >= 0) {
                const int gjs = gcfg.ng + bj;
                const int gis = gcfg.ng + bi;
                if (otype == ObsType::T2m)  return t2m(e, gjs, gis);
                if (otype == ObsType::Q2m)  return q2m(e, gjs, gis);
                if (otype == ObsType::U10m) return u10m(e, gjs, gis);
                return v10m(e, gjs, gis);
            }
        }
        if (otype == ObsType::T2m)  return eval_obs_interp2d(e, gj0, gj1, gi0, gi1, wx, wy, t2m);
        if (otype == ObsType::Q2m)  return eval_obs_interp2d(e, gj0, gj1, gi0, gi1, wx, wy, q2m);
        if (otype == ObsType::U10m) return eval_obs_interp2d(e, gj0, gj1, gi0, gi1, wx, wy, u10m);
        return eval_obs_interp2d(e, gj0, gj1, gi0, gi1, wx, wy, v10m);
    }
    if (otype == ObsType::Psfc) {
        // Hydrostatic station pressure at obs.z_m [m MSL], matching surface_column.hpp:81
        const double z_stn = static_cast<double>(obs.z_m);
        const double p00 = eval_obs_psfc_at(e, gj0, gi0, z_stn, th_bar, pi_bar, z_s, thp, pip, qv);
        const double p10 = eval_obs_psfc_at(e, gj0, gi1, z_stn, th_bar, pi_bar, z_s, thp, pip, qv);
        const double p01 = eval_obs_psfc_at(e, gj1, gi0, z_stn, th_bar, pi_bar, z_s, thp, pip, qv);
        const double p11 = eval_obs_psfc_at(e, gj1, gi1, z_stn, th_bar, pi_bar, z_s, thp, pip, qv);
        const double wx_d = static_cast<double>(wx);
        const double wy_d = static_cast<double>(wy);
        return static_cast<Real>((1.0 - wy_d) * ((1.0 - wx_d) * p00 + wx_d * p10) +
                                 wy_d * ((1.0 - wx_d) * p01 + wx_d * p11));
    }
    if (otype == ObsType::IPW) {
        const double w00 = eval_obs_ipw_at(e, gj0, gi0, gcfg.nz, rho_bar, dz_s, qv);
        const double w10 = eval_obs_ipw_at(e, gj0, gi1, gcfg.nz, rho_bar, dz_s, qv);
        const double w01 = eval_obs_ipw_at(e, gj1, gi0, gcfg.nz, rho_bar, dz_s, qv);
        const double w11 = eval_obs_ipw_at(e, gj1, gi1, gcfg.nz, rho_bar, dz_s, qv);
        const double wx_d = static_cast<double>(wx);
        const double wy_d = static_cast<double>(wy);
        return static_cast<Real>((1.0 - wy_d) * ((1.0 - wx_d) * w00 + wx_d * w10) +
                                 wy_d * ((1.0 - wx_d) * w01 + wx_d * w11));
    }
    if (is_abi_obs(otype)) {
        const int ch = abi_channel_index(otype);
        const double zen = static_cast<double>(obs.aux_param);
        const int i_s = Kokkos::max(0, Kokkos::min(gcfg.nx - 1,
                            static_cast<int>(Kokkos::floor(static_cast<double>(obs.x_m) / gcfg.dx))));
        const int j_s = (gcfg.ny > 1)
                            ? Kokkos::max(0, Kokkos::min(gcfg.ny - 1,
                                  static_cast<int>(Kokkos::floor(static_cast<double>(obs.y_m) / gcfg.dy))))
                            : 0;
        const double wx_d = static_cast<double>(wx);
        const double wy_d = static_cast<double>(wy);
        return static_cast<Real>(eval_obs_abi_bilinear(
            ch, e, gj0, gj1, gi0, gi1, wx_d, wy_d, gcfg.ng + j_s, gcfg.ng + i_s,
            gcfg.nz, zen, th_bar, pi_bar, rho_bar, dz_s,
            thp, pip, qv, qc, qi, qr, has_2cat, qi2, t_skin, land_mask, snow_swe, emiss_land));
    }

    // 3D observation: match upper-air RAOB/AMDAR and fused 3D radar obs (U3D/V3D/W3D/RadarDBZ/RadarU3D/RadarV3D)
    // against true MSL z_s(k) (consistent with apply_surface_obs_oi and prep/ingest_fused_radar.py).
    const bool use_msl = (otype == ObsType::Theta3D || otype == ObsType::Qv3D ||
                          otype == ObsType::U3D || otype == ObsType::V3D ||
                          otype == ObsType::W3D || otype == ObsType::T3D ||
                          otype == ObsType::RadarDBZ ||
                          otype == ObsType::RadarU3D || otype == ObsType::RadarV3D);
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

    const Real v_k0 = eval_obs_interp3d_level(otype, e, k0, gj0, gj1, gi0, gi1, wx, wy,
                                              th_bar, pi_bar, rho_bar, u, v, w, thp, pip, qv,
                                              qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    const Real v_k1 = eval_obs_interp3d_level(otype, e, k1, gj0, gj1, gi0, gi1, wx, wy,
                                              th_bar, pi_bar, rho_bar, u, v, w, thp, pip, qv,
                                              qr, nr, qi, qir, bir, ni, has_2cat, qi2, qir2, bir2, ni2);
    return (Real(1.0) - wz) * v_k0 + wz * v_k1;
}

// Bilinearly interpolated model terrain elevation [m MSL] at observation location (for Psfc QC)
ECHO_INLINE double eval_obs_topo_m(const Observation& obs, const GridConfig& gcfg,
                                   const Grid::MetricView& z_w) {
    const double fi = static_cast<double>(obs.x_m) / gcfg.dx - 0.5;
    const double fj = (gcfg.ny > 1) ? (static_cast<double>(obs.y_m) / gcfg.dy - 0.5) : 0.0;
    const int i0 = Kokkos::max(0, Kokkos::min(gcfg.nx - 1, static_cast<int>(Kokkos::floor(fi))));
    const int i1 = Kokkos::min(gcfg.nx - 1, i0 + 1);
    const double wx = Kokkos::max(0.0, Kokkos::min(1.0, fi - static_cast<double>(i0)));
    const int j0 = Kokkos::max(0, Kokkos::min(gcfg.ny - 1, static_cast<int>(Kokkos::floor(fj))));
    const int j1 = Kokkos::min(gcfg.ny - 1, j0 + 1);
    const double wy = (gcfg.ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fj - static_cast<double>(j0))) : 0.0;
    const int gi0 = gcfg.ng + i0, gi1 = gcfg.ng + i1;
    const int gj0 = gcfg.ng + j0, gj1 = gcfg.ng + j1;
    const double z00 = static_cast<double>(z_w(0, gj0, gi0));
    const double z10 = static_cast<double>(z_w(0, gj0, gi1));
    const double z01 = static_cast<double>(z_w(0, gj1, gi0));
    const double z11 = static_cast<double>(z_w(0, gj1, gi1));
    return (1.0 - wy) * ((1.0 - wx) * z00 + wx * z10) + wy * ((1.0 - wx) * z01 + wx * z11);
}

struct ObsLocRadii {
    SolverReal inv_rh;
    SolverReal cutoff_h2;
    SolverReal inv_rz;
};

ECHO_INLINE bool is_cloud_only_obs(ObsType obt) {
    return obt == ObsType::Ceil || obt == ObsType::ClrSky;
}

// P10-DA1: Filter unsupported satellite obs types (GPSRO/MW_TB) from LETKF so they never
// fall through to H=0 and corrupt Desroziers inflation / chi^2 / RTPS.
ECHO_INLINE bool is_letkf_unsupported_obs(ObsType obt) {
    return is_cloud_only_obs(obt) || is_gpsro_obs(obt) || is_mw_obs(obt);
}

ECHO_INLINE bool is_radar_obs(ObsType obt) {
    return obt == ObsType::RadarDBZ || obt == ObsType::W3D ||
           obt == ObsType::RadarU3D || obt == ObsType::RadarV3D;
}

// 4-class Desroziers/chi^2 partition: 0=Sfc, 1=Psfc, 2=UpperAir, 3=Radar
ECHO_INLINE int obs_class_index(ObsType obt) {
    if (obt == ObsType::T2m || obt == ObsType::Q2m ||
        obt == ObsType::U10m || obt == ObsType::V10m) return 0;
    if (obt == ObsType::Psfc) return 1;
    if (is_radar_obs(obt))    return 3;
    return 2;
}

inline double macro_avg_chi2(const DesrAccum& acc) {
    double sum_ge10 = 0.0, sum_any = 0.0;
    int n_ge10 = 0, n_any = 0;
    for (int c = 0; c < 4; ++c) {
        if (acc.cnt[c] > 0) {
            const double avg_c = acc.chi2[c] / static_cast<double>(acc.cnt[c]);
            sum_any += avg_c;
            ++n_any;
            if (acc.cnt[c] >= 10) {
                sum_ge10 += avg_c;
                ++n_ge10;
            }
        }
    }
    if (n_ge10 > 0) return sum_ge10 / static_cast<double>(n_ge10);
    return (n_any > 0) ? (sum_any / static_cast<double>(n_any)) : 0.0;
}

ECHO_INLINE ObsLocRadii get_obs_loc_radii(ObsType obt, bool adaptive_obs_loc,
                                          SolverReal base_inv_rh, SolverReal base_cut2, SolverReal base_inv_rz,
                                          SolverReal rad_inv_rh, SolverReal rad_cut2, SolverReal rad_inv_rz,
                                          SolverReal sfc_inv_rh, SolverReal sfc_cut2, SolverReal sfc_inv_rz,
                                          SolverReal ua_inv_rh,  SolverReal ua_cut2,  SolverReal ua_inv_rz) {
    if (!adaptive_obs_loc) {
        return ObsLocRadii{base_inv_rh, base_cut2, base_inv_rz};
    }
    if (is_radar_obs(obt)) {
        return ObsLocRadii{rad_inv_rh, rad_cut2, rad_inv_rz};
    }
    if (obt == ObsType::T2m || obt == ObsType::Q2m ||
        obt == ObsType::U10m || obt == ObsType::V10m) {
        return ObsLocRadii{sfc_inv_rh, sfc_cut2, sfc_inv_rz};
    }
    return ObsLocRadii{ua_inv_rh, ua_cut2, ua_inv_rz};
}

ECHO_INLINE SolverReal eval_obs_loc_weight(
    const Observation& ob,
    SolverReal gx, SolverReal gy, SolverReal gz_msl, SolverReal gz_agl, SolverReal g_land,
    bool has_y, bool mask_aware, bool adaptive_loc,
    SolverReal inv_rh, SolverReal cutoff_h2, SolverReal inv_rz,
    SolverReal rad_inv_rh, SolverReal rad_cut2, SolverReal rad_inv_rz,
    SolverReal sfc_inv_rh, SolverReal sfc_cut2, SolverReal sfc_inv_rz,
    SolverReal ua_inv_rh,  SolverReal ua_cut2,  SolverReal ua_inv_rz) {
    const auto obt = static_cast<ObsType>(ob.type);
    const ObsLocRadii loc = get_obs_loc_radii(
        obt, adaptive_loc,
        inv_rh, cutoff_h2, inv_rz,
        rad_inv_rh, rad_cut2, rad_inv_rz,
        sfc_inv_rh, sfc_cut2, sfc_inv_rz,
        ua_inv_rh, ua_cut2, ua_inv_rz);
    const SolverReal dx_o = gx - static_cast<SolverReal>(ob.x_m);
    const SolverReal dy_o = has_y ? (gy - static_cast<SolverReal>(ob.y_m)) : SolverReal(0.0);
    const SolverReal dh2  = dx_o * dx_o + dy_o * dy_o;
    if (dh2 >= loc.cutoff_h2) return SolverReal(0.0);
    const bool is_ua_msl = (obt == ObsType::Theta3D || obt == ObsType::Qv3D ||
                            obt == ObsType::U3D || obt == ObsType::V3D ||
                            obt == ObsType::W3D || obt == ObsType::T3D ||
                            obt == ObsType::RadarDBZ ||
                            obt == ObsType::RadarU3D || obt == ObsType::RadarV3D);
    SolverReal dz_o = SolverReal(0.0);
    if (obt == ObsType::Psfc) {
        dz_o = Kokkos::max(SolverReal(0.0), gz_agl);
    } else if (obt == ObsType::IPW) {
        // Column-integrated water vapor peaks in lower-to-mid troposphere (0..6 km AGL)
        dz_o = Kokkos::max(SolverReal(0.0), gz_agl - SolverReal(2500.0)) * SolverReal(0.5);
    } else if (obt == ObsType::ABI_WV62) {
        dz_o = Kokkos::abs(gz_msl - SolverReal(8000.0)) * SolverReal(0.75);
    } else if (obt == ObsType::ABI_WV69) {
        dz_o = Kokkos::abs(gz_msl - SolverReal(5500.0)) * SolverReal(0.75);
    } else if (obt == ObsType::ABI_WV73) {
        dz_o = Kokkos::abs(gz_msl - SolverReal(3500.0)) * SolverReal(0.75);
    } else if (obt == ObsType::ABI_IR103) {
        // All-sky clean IR window senses surface + cloud top across full troposphere
        dz_o = Kokkos::max(SolverReal(0.0), gz_agl - SolverReal(6000.0)) * SolverReal(0.5);
    } else {
        dz_o = Kokkos::abs((is_ua_msl ? gz_msl : gz_agl) -
                           static_cast<SolverReal>(ob.z_m));
    }
    const SolverReal rz = dz_o * loc.inv_rz;
    if (rz >= SolverReal(2.0)) return SolverReal(0.0);

    SolverReal w_loc = gaspari_cohn(Kokkos::sqrt(dh2) * loc.inv_rh) * gaspari_cohn(rz);
    const SolverReal ob_z_agl = static_cast<SolverReal>(ob.z_m) - (gz_msl - gz_agl);
    const bool mask_pbl_cross =
        (ob.type <= 3) ||
        (is_ua_msl && !is_radar_obs(obt) &&
         gz_agl < SolverReal(800.0) && ob_z_agl < SolverReal(1000.0));
    if (mask_aware && mask_pbl_cross) {
        if (Kokkos::abs(g_land - static_cast<SolverReal>(ob.land_mask)) > SolverReal(0.5)) {
            w_loc *= SolverReal(0.02);
        }
    }
    return (w_loc < SolverReal(1.0e-5)) ? SolverReal(0.0) : w_loc;
}

// Count radar observations in the 3x3 CSR tile neighborhood with w_loc > 0 (for Fisher R-inflation)
ECHO_INLINE int count_local_radar_obs(
    int tx_lo, int tx_hi, int ty_lo, int ty_hi, int n_tx,
    const View1D<int>& tile_offsets, const View1D<int>& qc_ok, const View1D<Observation>& obs_dev,
    SolverReal gx, SolverReal gy, SolverReal gz_msl, SolverReal gz_agl, SolverReal g_land,
    bool has_y, bool mask_aware, bool adaptive_loc,
    SolverReal inv_rh, SolverReal cutoff_h2, SolverReal inv_rz,
    SolverReal rad_inv_rh, SolverReal rad_cut2, SolverReal rad_inv_rz,
    SolverReal sfc_inv_rh, SolverReal sfc_cut2, SolverReal sfc_inv_rz,
    SolverReal ua_inv_rh,  SolverReal ua_cut2,  SolverReal ua_inv_rz) {
    int n_rad = 0;
    for (int ty = ty_lo; ty <= ty_hi; ++ty) {
        for (int tx = tx_lo; tx <= tx_hi; ++tx) {
            const int tid   = ty * n_tx + tx;
            const int m_beg = tile_offsets(tid);
            const int m_end = tile_offsets(tid + 1);
            for (int m = m_beg; m < m_end; ++m) {
                if (qc_ok(m) == 0) continue;
                const Observation ob = obs_dev(m);
                if (!is_radar_obs(static_cast<ObsType>(ob.type))) continue;
                if (eval_obs_loc_weight(ob, gx, gy, gz_msl, gz_agl, g_land,
                                        has_y, mask_aware, adaptive_loc,
                                        inv_rh, cutoff_h2, inv_rz,
                                        rad_inv_rh, rad_cut2, rad_inv_rz,
                                        sfc_inv_rh, sfc_cut2, sfc_inv_rz,
                                        ua_inv_rh, ua_cut2, ua_inv_rz) > SolverReal(0.0)) {
                    ++n_rad;
                }
            }
        }
    }
    return n_rad;
}

// Compute RMSE, mean spread, and dimensionless macro-averaged chi^2 in observation space
void evaluate_obs_space_stats(const Grid& grid, const ReferenceState& ref,
                              const View1D<Observation>& obs_dev,
                              const View1D<int>& qc_ok,
                              const State& state,
                              double& rmse_out, double& spread_out, double& chi2_out) {
    const int n_obs = obs_dev.extent_int(0);
    const int ne = grid.cfg.n_ens;
    const GridConfig gcfg = grid.cfg;

    auto z_s = grid.z_s;
    auto z_w = grid.z_w;
    auto dz_s = grid.dz_s;
    auto th_bar = ref.theta_bar;
    auto pi_bar = ref.pi_bar;
    auto rho_bar = ref.rho_bar;
    auto u = state.u;
    auto v = state.v;
    auto w = state.w;
    auto thp = state.theta_p;
    auto pip = state.pi_p;
    auto qv = state.qv;
    auto qc = state.qc;
    auto qr = state.qr;
    auto nr = state.nr;
    auto qi = state.qi;
    auto qir = state.qir;
    auto bir = state.bir;
    auto ni = state.ni;
    const bool has_2cat = state.has_p3_2cat();
    auto qi2 = state.qi2;
    auto qir2 = state.qir2;
    auto bir2 = state.bir2;
    auto ni2 = state.ni2;
    auto t2m = state.sfc.t2m;
    auto q2m = state.sfc.q2m;
    auto u10m = state.sfc.u10m;
    auto v10m = state.sfc.v10m;
    auto t_skin = state.sfc.t_skin;
    auto land_mask = state.sfc.land_mask;
    auto snow_swe = state.sfc.snow_swe;
    auto emiss_land = state.sfc.emiss_land;

    DesrAccum acc{};
    Kokkos::parallel_reduce(
        "letkf.obs_stats", n_obs,
        KOKKOS_LAMBDA(int m, DesrAccum& lacc) {
            if (qc_ok(m) == 0) return;
            Observation ob = obs_dev(m);
            double mean = 0.0;
            double vals[MAX_ENS];
            for (int e = 0; e < ne; ++e) {
                vals[e] = static_cast<double>(eval_obs_operator(
                    ob, e, gcfg, z_s, z_w, dz_s, th_bar, pi_bar, rho_bar,
                    u, v, w, thp, pip, qv, qc, qr, nr, qi, qir, bir, ni,
                    has_2cat, qi2, qir2, bir2, ni2, t2m, q2m, u10m, v10m,
                    t_skin, land_mask, snow_swe, emiss_land));
                mean += vals[e];
            }
            mean /= static_cast<double>(ne);
            double var = 0.0;
            for (int e = 0; e < ne; ++e) {
                double d = vals[e] - mean;
                var += d * d;
            }
            const double vb    = var / static_cast<double>(ne - 1);
            const double sp    = Kokkos::sqrt(vb);
            const double err   = static_cast<double>(ob.value) - mean;
            const double sig_o = Kokkos::max(1.0e-6, static_cast<double>(ob.error_std));
            const int    cls   = obs_class_index(static_cast<ObsType>(ob.type));
            lacc.sum_d2    += err * err;
            lacc.sum_sp    += sp;
            lacc.chi2[cls] += (err * err) / (vb + sig_o * sig_o);
            lacc.cnt[cls]  += 1;
        },
        acc);

    const int count = acc.cnt[0] + acc.cnt[1] + acc.cnt[2] + acc.cnt[3];
    if (count > 0) {
        rmse_out   = std::sqrt(acc.sum_d2 / static_cast<double>(count));
        spread_out = acc.sum_sp / static_cast<double>(count);
        chi2_out   = macro_avg_chi2(acc);
    } else {
        rmse_out   = 0.0;
        spread_out = 0.0;
        chi2_out   = 0.0;
    }
}

LETKFStats assimilate_letkf_impl(const Grid& grid, const ReferenceState& ref,
                                 const LETKFConfig& cfg,
                                 const std::vector<Observation>& obs_host,
                                 const View2D<Real>* precomputed_yb,
                                 const View1D<int>* precomputed_rec,
                                 State& state) {
    LETKFStats stats{};
    const int n_total_in = static_cast<int>(obs_host.size());
    const int ne = grid.cfg.n_ens;
    if (n_total_in == 0 || ne < 2 || ne > MAX_ENS) {
        return stats;
    }

    const bool use_4d = (precomputed_yb != nullptr && precomputed_rec != nullptr);
    std::vector<Observation> obs_storage;
    const std::vector<Observation>* obs_src = &obs_host;
    std::vector<int> active_orig_idx;
    active_orig_idx.reserve(obs_host.size());
    int n_eligible = 0;
    if (use_4d) {
        auto h_rec = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, *precomputed_rec);
        for (int m = 0; m < n_total_in; ++m) {
            if (is_letkf_unsupported_obs(static_cast<ObsType>(obs_host[m].type))) continue;
            ++n_eligible;
            if (h_rec(m) != 0) active_orig_idx.push_back(m);
        }
    } else {
        // P14-PREP1 (DA-R1): Deduplicate / superob co-located identical-type obs (within 500 m
        // horiz & 20 m vert) so duplicate METAR/HFMETAR/SWOB records never collapse LETKF spread.
        struct SuperobAccum {
            Observation ob{};
            double sum_val = 0.0;
            double sum_x = 0.0;
            double sum_y = 0.0;
            double sum_z = 0.0;
            int count = 0;
        };
        std::unordered_map<int64_t, size_t> cell_map;
        cell_map.reserve(obs_host.size());
        std::vector<SuperobAccum> accs;
        accs.reserve(obs_host.size());
        for (int m = 0; m < n_total_in; ++m) {
            const Observation& ob = obs_host[m];
            const ObsType obt = static_cast<ObsType>(ob.type);
            if (is_letkf_unsupported_obs(obt)) continue;
            const bool is_sfc_like =
                (obt == ObsType::T2m || obt == ObsType::Q2m ||
                 obt == ObsType::U10m || obt == ObsType::V10m || obt == ObsType::Psfc);
            if (is_sfc_like) {
                const int64_t ix = static_cast<int64_t>(std::llround(static_cast<double>(ob.x_m) / 500.0));
                const int64_t iy = static_cast<int64_t>(std::llround(static_cast<double>(ob.y_m) / 500.0));
                const int64_t iz = static_cast<int64_t>(std::llround(static_cast<double>(ob.z_m) / 20.0));
                const int64_t lm_b = (ob.land_mask > Real(0.5)) ? 1 : 0;
                const int64_t key =
                    (static_cast<int64_t>(ob.type) & 0x3FLL) |
                    (lm_b << 6) |
                    ((ix & 0x3FFFFLL) << 7) |
                    ((iy & 0x3FFFFLL) << 25) |
                    ((iz & 0xFFFFLL) << 43);
                auto it = cell_map.find(key);
                if (it == cell_map.end()) {
                    cell_map.emplace(key, accs.size());
                    SuperobAccum a;
                    a.ob = ob;
                    a.sum_val = static_cast<double>(ob.value);
                    a.sum_x   = static_cast<double>(ob.x_m);
                    a.sum_y   = static_cast<double>(ob.y_m);
                    a.sum_z   = static_cast<double>(ob.z_m);
                    a.count   = 1;
                    accs.push_back(a);
                } else {
                    SuperobAccum& a = accs[it->second];
                    a.sum_val += static_cast<double>(ob.value);
                    a.sum_x   += static_cast<double>(ob.x_m);
                    a.sum_y   += static_cast<double>(ob.y_m);
                    a.sum_z   += static_cast<double>(ob.z_m);
                    a.ob.error_std = Kokkos::max(a.ob.error_std, ob.error_std);
                    a.count += 1;
                }
            } else {
                SuperobAccum a;
                a.ob = ob;
                a.sum_val = static_cast<double>(ob.value);
                a.sum_x   = static_cast<double>(ob.x_m);
                a.sum_y   = static_cast<double>(ob.y_m);
                a.sum_z   = static_cast<double>(ob.z_m);
                a.count   = 1;
                accs.push_back(a);
            }
        }
        obs_storage.reserve(accs.size());
        for (size_t i = 0; i < accs.size(); ++i) {
            Observation ob = accs[i].ob;
            if (accs[i].count > 1) {
                const double inv_c = 1.0 / static_cast<double>(accs[i].count);
                ob.value = static_cast<Real>(accs[i].sum_val * inv_c);
                ob.x_m   = static_cast<Real>(accs[i].sum_x * inv_c);
                ob.y_m   = static_cast<Real>(accs[i].sum_y * inv_c);
                ob.z_m   = static_cast<Real>(accs[i].sum_z * inv_c);
            }
            active_orig_idx.push_back(static_cast<int>(obs_storage.size()));
            obs_storage.push_back(ob);
        }
        obs_src = &obs_storage;
        n_eligible = static_cast<int>(obs_storage.size());
    }
    stats.total_obs = n_eligible;

    const int n_obs = static_cast<int>(active_orig_idx.size());
    if (n_obs == 0) return stats;

    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const GridConfig gcfg = grid.cfg;

    // 1. Build 2D spatial hash CSR index (tile width = max active cutoff_h) and upload tile-ordered obs
    double max_rh_active = std::max(1.0, cfg.horiz_loc_m);
    bool has_any_radar = false;
    if (cfg.adaptive_obs_loc) {
        max_rh_active = 1.0;
        for (int k_obs = 0; k_obs < n_obs; ++k_obs) {
            const auto obt = static_cast<ObsType>((*obs_src)[active_orig_idx[k_obs]].type);
            if (is_radar_obs(obt)) {
                has_any_radar = true;
                max_rh_active = std::max(max_rh_active, cfg.radar_horiz_loc_m);
            } else if (obt == ObsType::T2m || obt == ObsType::Q2m ||
                       obt == ObsType::U10m || obt == ObsType::V10m) {
                max_rh_active = std::max(max_rh_active, cfg.sfc_horiz_loc_m);
            } else {
                max_rh_active = std::max(max_rh_active, cfg.ua_horiz_loc_m);
            }
        }
    } else {
        for (int k_obs = 0; k_obs < n_obs; ++k_obs) {
            if (is_radar_obs(static_cast<ObsType>((*obs_src)[active_orig_idx[k_obs]].type))) {
                has_any_radar = true;
                break;
            }
        }
    }
    const double cutoff_h  = 2.0 * std::max(1.0, cfg.horiz_loc_m);
    const double tile_size = std::max(std::max(grid.cfg.dx, grid.cfg.dy), 2.0 * max_rh_active);
    const double inv_tile  = 1.0 / tile_size;
    const double lx = (grid.domain_lx > 0.0) ? grid.domain_lx : (nx * grid.cfg.dx);
    const double ly = (grid.domain_ly > 0.0) ? grid.domain_ly : (ny * grid.cfg.dy);
    const int n_tx = std::max(1, static_cast<int>(std::ceil(lx * inv_tile)));
    const int n_ty = (ny > 1) ? std::max(1, static_cast<int>(std::ceil(ly * inv_tile))) : 1;
    const int n_tiles = n_tx * n_ty;

    std::vector<int> tile_counts(n_tiles, 0);
    std::vector<int> obs_tile(n_obs, 0);
    for (int k_obs = 0; k_obs < n_obs; ++k_obs) {
        const Observation& ob = (*obs_src)[active_orig_idx[k_obs]];
        int tx = std::max(0, std::min(n_tx - 1, static_cast<int>(std::floor(static_cast<double>(ob.x_m) * inv_tile))));
        int ty = (ny > 1) ? std::max(0, std::min(n_ty - 1, static_cast<int>(std::floor(static_cast<double>(ob.y_m) * inv_tile)))) : 0;
        int tid = ty * n_tx + tx;
        obs_tile[k_obs] = tid;
        tile_counts[tid] += 1;
    }

    View1D<int> tile_offsets("letkf.tile_offsets", n_tiles + 1);
    auto h_offsets = Kokkos::create_mirror_view(tile_offsets);
    h_offsets(0) = 0;
    for (int t = 0; t < n_tiles; ++t) {
        h_offsets(t + 1) = h_offsets(t) + tile_counts[t];
    }
    Kokkos::deep_copy(tile_offsets, h_offsets);

    std::vector<int> write_pos(n_tiles, 0);
    for (int t = 0; t < n_tiles; ++t) write_pos[t] = h_offsets(t);

    View1D<Observation> obs_dev("letkf.obs", n_obs);
    auto h_obs = Kokkos::create_mirror_view(obs_dev);
    std::vector<Observation> obs_ordered(n_obs);
    std::vector<int> perm_orig(n_obs, 0);
    for (int k_obs = 0; k_obs < n_obs; ++k_obs) {
        int dst = write_pos[obs_tile[k_obs]]++;
        int orig_m = active_orig_idx[k_obs];
        h_obs(dst) = (*obs_src)[orig_m];
        obs_ordered[dst] = (*obs_src)[orig_m];
        perm_orig[dst] = orig_m;
    }
    Kokkos::deep_copy(obs_dev, h_obs);

    // 2. Forward observation operator H(x^b_e) -> Yb(n_obs, ne), innovation d_y(n_obs), pre-QC flag
    View2D<Real> yb_pert("letkf.yb_pert", n_obs, ne);
    View1D<Real> innov("letkf.innov", n_obs);
    View1D<double> bg_mean_dev("letkf.bg_mean", n_obs);
    View1D<double> sig_b_dev("letkf.sig_b", n_obs);
    View1D<int> qc_ok("letkf.qc_ok", n_obs);
    View1D<Real> huber_w_dev("letkf.huber_w", n_obs);

    auto z_s = grid.z_s;
    auto z_w = grid.z_w;
    auto dz_s = grid.dz_s;
    auto th_bar = ref.theta_bar;
    auto pi_bar = ref.pi_bar;
    auto rho_bar = ref.rho_bar;
    auto u = state.u;
    auto v = state.v;
    auto w = state.w;
    auto thp = state.theta_p;
    auto pip = state.pi_p;
    auto qv = state.qv;
    auto qc = state.qc;
    auto nc = state.nc;
    auto qr = state.qr;
    auto nr = state.nr;
    auto qi = state.qi;
    auto qir = state.qir;
    auto bir = state.bir;
    auto ni = state.ni;
    const bool has_2cat = state.has_p3_2cat();
    const bool has_3mom = state.has_p3_3mom();
    const bool has_3mom_cat2 = state.has_p3_3mom_cat2();
    auto qi2 = state.qi2;
    auto qir2 = state.qir2;
    auto bir2 = state.bir2;
    auto ni2 = state.ni2;
    auto zi1 = state.zi1;
    auto zi2 = state.zi2;
    auto t2m = state.sfc.t2m;
    auto q2m = state.sfc.q2m;
    auto u10m = state.sfc.u10m;
    auto v10m = state.sfc.v10m;
    auto t_skin = state.sfc.t_skin;
    auto land_mask = state.sfc.land_mask;
    auto snow_swe = state.sfc.snow_swe;
    auto emiss_land = state.sfc.emiss_land;

    const double qc_sig = cfg.qc_sigma;
    const double psfc_max_dz = std::max(1.0, cfg.psfc_max_dz_m);

    if (use_4d) {
        // Reorder precomputed 4D trajectory H(x^b_e(t_m)) into tile order on device
        View1D<int> perm_dev("letkf.perm_orig", n_obs);
        auto h_perm = Kokkos::create_mirror_view(perm_dev);
        for (int m = 0; m < n_obs; ++m) h_perm(m) = perm_orig[m];
        Kokkos::deep_copy(perm_dev, h_perm);

        auto yb_4d = *precomputed_yb;
        Kokkos::parallel_for(
            "letkf.forward_obs_4d", n_obs,
            KOKKOS_LAMBDA(int m) {
                Observation ob = obs_dev(m);
                if (static_cast<ObsType>(ob.type) == ObsType::Psfc) {
                    const double h_m = eval_obs_topo_m(ob, gcfg, z_w);
                    if (!Kokkos::isfinite(ob.value) || ob.value < Real(50000.0) || ob.value > Real(110000.0) ||
                        Kokkos::abs(static_cast<double>(ob.z_m) - h_m) > psfc_max_dz) {
                        qc_ok(m) = 0;
                        bg_mean_dev(m) = 0.0;
                        sig_b_dev(m) = 0.0;
                        innov(m) = Real(0.0);
                        return;
                    }
                }
                int orig_m = perm_dev(m);
                SolverReal vals[MAX_ENS];
                SolverReal mean = SolverReal(0.0);
                for (int e = 0; e < ne; ++e) {
                    vals[e] = static_cast<SolverReal>(yb_4d(orig_m, e));
                    mean += vals[e];
                }
                mean /= static_cast<SolverReal>(ne);

                SolverReal var_b = SolverReal(0.0);
                for (int e = 0; e < ne; ++e) {
                    SolverReal p = vals[e] - mean;
                    yb_pert(m, e) = static_cast<Real>(p);
                    var_b += p * p;
                }
                var_b /= static_cast<SolverReal>(ne - 1);

                SolverReal d = static_cast<SolverReal>(ob.value) - mean;
                innov(m) = static_cast<Real>(d);
                bg_mean_dev(m) = static_cast<double>(mean);
                sig_b_dev(m) = Kokkos::sqrt(Kokkos::max(0.0, static_cast<double>(var_b)));
                qc_ok(m) = Kokkos::isfinite(d) ? 1 : 0;
            });
    } else {
        Kokkos::parallel_for(
            "letkf.forward_obs", n_obs,
            KOKKOS_LAMBDA(int m) {
                Observation ob = obs_dev(m);
                if (static_cast<ObsType>(ob.type) == ObsType::Psfc) {
                    const double h_m = eval_obs_topo_m(ob, gcfg, z_w);
                    if (!Kokkos::isfinite(ob.value) || ob.value < Real(50000.0) || ob.value > Real(110000.0) ||
                        Kokkos::abs(static_cast<double>(ob.z_m) - h_m) > psfc_max_dz) {
                        qc_ok(m) = 0;
                        bg_mean_dev(m) = 0.0;
                        sig_b_dev(m) = 0.0;
                        innov(m) = Real(0.0);
                        return;
                    }
                }
                SolverReal vals[MAX_ENS];
                SolverReal mean = SolverReal(0.0);
                for (int e = 0; e < ne; ++e) {
                    vals[e] = static_cast<SolverReal>(eval_obs_operator(
                        ob, e, gcfg, z_s, z_w, dz_s, th_bar, pi_bar, rho_bar,
                        u, v, w, thp, pip, qv, qc, qr, nr, qi, qir, bir, ni,
                        has_2cat, qi2, qir2, bir2, ni2, t2m, q2m, u10m, v10m,
                        t_skin, land_mask, snow_swe, emiss_land));
                    mean += vals[e];
                }
                mean /= static_cast<SolverReal>(ne);

                SolverReal var_b = SolverReal(0.0);
                for (int e = 0; e < ne; ++e) {
                    SolverReal p = vals[e] - mean;
                    yb_pert(m, e) = static_cast<Real>(p);
                    var_b += p * p;
                }
                var_b /= static_cast<SolverReal>(ne - 1);

                SolverReal d = static_cast<SolverReal>(ob.value) - mean;
                innov(m) = static_cast<Real>(d);
                bg_mean_dev(m) = static_cast<double>(mean);
                sig_b_dev(m) = Kokkos::sqrt(Kokkos::max(0.0, static_cast<double>(var_b)));
                qc_ok(m) = Kokkos::isfinite(d) ? 1 : 0;
            });
    }

    // 2A. Suspect-only spatial buddy check + SPD-preserving Huber VarQC (shared with 3D-Var)
    int n_passed = 0;
    {
        auto h_bg  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, bg_mean_dev);
        auto h_sb  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, sig_b_dev);
        auto h_qc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, qc_ok);
        std::vector<double>  bg_vals(n_obs), sig_b_vals(n_obs), w_huber(n_obs, 1.0);
        std::vector<uint8_t> qc_u8(n_obs, 0u);
        for (int m = 0; m < n_obs; ++m) {
            bg_vals[m]    = h_bg(m);
            sig_b_vals[m] = h_sb(m);
            qc_u8[m]      = (h_qc(m) != 0) ? static_cast<uint8_t>(1u) : static_cast<uint8_t>(0u);
        }
        const double c_huber_eff   = std::min(2.5, std::max(0.5, qc_sig));
        const double c_gross_resc  = std::max(qc_sig, 8.0);
        n_passed = apply_buddy_and_huber_qc(obs_ordered, bg_vals, sig_b_vals, grid, land_mask,
                                            qc_u8, w_huber, c_huber_eff, c_gross_resc, qc_sig);
        auto h_hw = Kokkos::create_mirror_view(huber_w_dev);
        for (int m = 0; m < n_obs; ++m) {
            h_qc(m) = (qc_u8[m] != 0u) ? 1 : 0;
            h_hw(m) = static_cast<Real>(w_huber[m]);
        }
        Kokkos::deep_copy(qc_ok, h_qc);
        Kokkos::deep_copy(huber_w_dev, h_hw);
    }

    stats.assimilated_obs = n_passed;
    stats.rejected_qc = stats.total_obs - n_passed;
    if (n_passed == 0) return stats;

    // 2B. Per-Class (Sfc / Psfc / UpperAir / Radar) Desroziers Adaptive Inflation & chi^2 Consistency:
    //     Macro-averages across populated classes (cnt >= 10, fallback > 0) so dense radar obs never
    //     dilute surface/Psfc diagnostics or destabilize multiplicative inflation.
    DesrAccum prior_acc{};
    Kokkos::parallel_reduce(
        "letkf.desroziers_prior", n_obs,
        KOKKOS_LAMBDA(int m, DesrAccum& lacc) {
            if (qc_ok(m) == 0) return;
            const double d = static_cast<double>(innov(m));
            double vb = 0.0;
            for (int e = 0; e < ne; ++e) {
                const double p = static_cast<double>(yb_pert(m, e));
                vb += p * p;
            }
            vb /= static_cast<double>(ne - 1);
            const Observation ob_m = obs_dev(m);
            const double sig_o     = Kokkos::max(1.0e-6, static_cast<double>(ob_m.error_std));
            const double w_h       = Kokkos::max(1.0e-6, static_cast<double>(huber_w_dev(m)));
            const double r_var_eff = (sig_o * sig_o) / w_h;
            const double inv_r_eff = 1.0 / r_var_eff;
            const int cls          = obs_class_index(static_cast<ObsType>(ob_m.type));
            lacc.sum_d2    += d * d;
            lacc.sum_sp    += Kokkos::sqrt(vb);
            lacc.d2_n[cls] += d * d * inv_r_eff;
            lacc.b2_n[cls] += vb * inv_r_eff;
            lacc.chi2[cls] += (d * d) / (vb + r_var_eff);
            lacc.cnt[cls]  += 1;
        },
        prior_acc);

    const int cnt_desr = prior_acc.cnt[0] + prior_acc.cnt[1] + prior_acc.cnt[2] + prior_acc.cnt[3];
    const int n_psfc_passed = prior_acc.cnt[1];
    stats.assimilated_psfc = n_psfc_passed;

    if (cnt_desr > 0) {
        stats.prior_rmse        = std::sqrt(prior_acc.sum_d2 / static_cast<double>(cnt_desr));
        stats.mean_prior_spread = prior_acc.sum_sp / static_cast<double>(cnt_desr);
        stats.prior_chi2        = macro_avg_chi2(prior_acc);
    }

    double applied_rho = std::max(1.0, cfg.mult_inflation);
    if (cfg.adaptive_inflation && cnt_desr > 0) {
        double rho_sum_ge10 = 0.0, rho_sum_any = 0.0;
        int n_rho_ge10 = 0, n_rho_any = 0;
        for (int c = 0; c < 4; ++c) {
            if (prior_acc.cnt[c] <= 0) continue;
            const double inv_nc    = 1.0 / static_cast<double>(prior_acc.cnt[c]);
            const double mean_d2_c = prior_acc.d2_n[c] * inv_nc;
            const double mean_b2_c = prior_acc.b2_n[c] * inv_nc;
            if (mean_b2_c > 1.0e-6) {
                const double rho_c = std::max(1.0, std::min(cfg.max_adaptive_inflation,
                                                            (mean_d2_c - 1.0) / mean_b2_c));
                rho_sum_any += rho_c;
                ++n_rho_any;
                if (prior_acc.cnt[c] >= 10) {
                    rho_sum_ge10 += rho_c;
                    ++n_rho_ge10;
                }
            }
        }
        if (n_rho_any > 0) {
            const double rho_desr = (n_rho_ge10 > 0)
                                        ? (rho_sum_ge10 / static_cast<double>(n_rho_ge10))
                                        : (rho_sum_any / static_cast<double>(n_rho_any));
            const double blend = std::max(0.0, std::min(1.0, cfg.adaptive_blend));
            applied_rho = (1.0 - blend) * applied_rho + blend * rho_desr;
            applied_rho = std::max(1.0, std::min(cfg.max_adaptive_inflation, applied_rho));
        }
    }
    stats.applied_inflation = applied_rho;

    // Spread-skill-adapted RTPS alpha in [0.50, 0.95] (Whitaker & Hamill 2012 + Ying & Zhang 2015);
    // honors explicit rtps_alpha <= 0 disable.
    double eff_rtps = std::max(0.0, std::min(1.0, cfg.rtps_alpha));
    if (eff_rtps > 0.0 && cfg.adaptive_inflation && stats.prior_chi2 > 0.0) {
        eff_rtps = std::max(0.50, std::min(0.95, eff_rtps + 0.15 * std::log(std::max(0.5, stats.prior_chi2))));
    }
    stats.applied_rtps_alpha = eff_rtps;

    // 3. Per-Gridpoint Team-Parallel LETKF Analysis Kernel (Hunt et al. 2007)
    //    - 2D spatial tile lookup (3x3 tiles of width 2*R_h) eliminates O(N_grid * N_obs) scan
    //    - Kokkos shared-memory scratchpad sized dynamically to (ne x ne) eliminates 96 KB/thread stack
    //    - Reuses C matrix for Wa, hoists 1/sqrt(eval) to O(ne), and updates u/v in-place (zero 4D copy)
    const SolverReal inv_rh     = SolverReal(1.0 / std::max(1.0, cfg.horiz_loc_m));
    const SolverReal cutoff_h2  = static_cast<SolverReal>(cutoff_h * cutoff_h);
    const SolverReal inv_rz     = SolverReal(1.0 / std::max(1.0, cfg.vert_loc_m));
    const bool adaptive_loc     = cfg.adaptive_obs_loc;
    const double rad_rh         = std::max(1.0, cfg.radar_horiz_loc_m);
    const SolverReal rad_inv_rh = SolverReal(1.0 / rad_rh);
    const SolverReal rad_cut2   = static_cast<SolverReal>(4.0 * rad_rh * rad_rh);
    const SolverReal rad_inv_rz = SolverReal(1.0 / std::max(1.0, cfg.radar_vert_loc_m));
    const double sfc_rh         = std::max(1.0, cfg.sfc_horiz_loc_m);
    const SolverReal sfc_inv_rh = SolverReal(1.0 / sfc_rh);
    const SolverReal sfc_cut2   = static_cast<SolverReal>(4.0 * sfc_rh * sfc_rh);
    const SolverReal sfc_inv_rz = SolverReal(1.0 / std::max(1.0, cfg.sfc_vert_loc_m));
    const double ua_rh          = std::max(1.0, cfg.ua_horiz_loc_m);
    const SolverReal ua_inv_rh  = SolverReal(1.0 / ua_rh);
    const SolverReal ua_cut2    = static_cast<SolverReal>(4.0 * ua_rh * ua_rh);
    const SolverReal ua_inv_rz  = SolverReal(1.0 / std::max(1.0, cfg.ua_vert_loc_m));
    const SolverReal inv_tile_s = static_cast<SolverReal>(inv_tile);
    const SolverReal diag_reg   = static_cast<SolverReal>((ne - 1.0) / applied_rho);
    const SolverReal rtps_a     = static_cast<SolverReal>(eff_rtps);
    const bool mask_aware = cfg.mask_aware_surface;
    const bool has_y      = (ny > 1);
    const bool upd_hydro  = cfg.assimilate_hydrometeors;
    const bool upd_w      = cfg.assimilate_w;
    const bool open_bc_x  = (gcfg.bc_x != BoundaryType::Periodic);
    const bool open_bc_y  = (gcfg.bc_y != BoundaryType::Periodic);

    const int64_t n_pts = static_cast<int64_t>(nz) * ny * nx;
    const int64_t nx64 = nx;
    const int64_t ny64 = ny;
    using TeamPolicy64 = Kokkos::TeamPolicy<ExecSpace, Kokkos::IndexType<int64_t>>;
    using MemberType64 = TeamPolicy64::member_type;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    const int team_size = std::min(32, std::max(1, ne));
#else
    const int team_size = 1;
#endif
    const size_t shmem_bytes = 2 * ScratchView2D::shmem_size(ne, ne) +
                               5 * ScratchView1D::shmem_size(ne) + 512u;
    const int scratch_lvl = (shmem_bytes <= 44000) ? 0 : 1;

    const int sxy = std::max(1, cfg.weight_stride_xy);
    const int sz  = std::max(1, cfg.weight_stride_z);

    if (sxy > 1 || sz > 1) {
        // Coarse-Grid LETKF Weight Interpolation (Yang et al. 2009 / operational NICAM-LETKF):
        // Solves Jacobi eigendecomposition only on (nk_c x nj_c x ni_c) lattice (up to 32x fewer solves),
        // then trilinearly interpolates weights (w_bar, Wa) onto every fine cell respecting land/water mask!
        const int ni_c = (nx <= 1) ? 1 : ((nx - 1 + sxy - 1) / sxy + 1);
        const int nj_c = (ny <= 1) ? 1 : ((ny - 1 + sxy - 1) / sxy + 1);
        const int nk_c = (nz <= 1) ? 1 : ((nz - 1 + sz - 1) / sz + 1);
        const int n_coarse = nk_c * nj_c * ni_c;

        View2D<Real> wbar_c("letkf.wbar_c", n_coarse, ne);
        View3D<Real> wa_c("letkf.wa_c", n_coarse, ne, ne);
        View1D<int>  has_obs_c("letkf.has_obs_c", n_coarse);

        TeamPolicy c_policy(n_coarse, team_size);
        c_policy.set_scratch_size(scratch_lvl, Kokkos::PerTeam(shmem_bytes));

        Kokkos::parallel_for(
            "letkf.coarse_weights", c_policy,
            KOKKOS_LAMBDA(const MemberType& team) {
                const int cidx = team.league_rank();
                const int ic = cidx % ni_c;
                const int jc = (cidx / ni_c) % nj_c;
                const int kc = cidx / (ni_c * nj_c);

                const int i_loc = Kokkos::min(nx - 1, ic * sxy);
                const int j_loc = has_y ? Kokkos::min(ny - 1, jc * sxy) : 0;
                const int k     = Kokkos::min(nz - 1, kc * sz);
                const int j     = ng + j_loc;
                const int i     = ng + i_loc;

                ScratchView2D C(team.team_scratch(scratch_lvl), ne, ne);
                ScratchView2D V(team.team_scratch(scratch_lvl), ne, ne);
                ScratchView1D rhs(team.team_scratch(scratch_lvl), ne);
                ScratchView1D eval(team.team_scratch(scratch_lvl), ne);
                ScratchView1D w_bar(team.team_scratch(scratch_lvl), ne);
                ScratchView1D tmp1(team.team_scratch(scratch_lvl), ne);
                ScratchView1D tmp2(team.team_scratch(scratch_lvl), ne);

                SolverReal gx = (static_cast<SolverReal>(i_loc) + SolverReal(0.5)) * static_cast<SolverReal>(gcfg.dx);
                SolverReal gy = has_y ? ((static_cast<SolverReal>(j_loc) + SolverReal(0.5)) * static_cast<SolverReal>(gcfg.dy))
                                      : SolverReal(0.0);
                SolverReal gz_msl = static_cast<SolverReal>(z_s(k, j, i));
                SolverReal gz_agl = static_cast<SolverReal>(z_s(k, j, i) - z_w(0, j, i));
                SolverReal g_land = static_cast<SolverReal>(land_mask(j, i));

                for (int a = team.team_rank(); a < ne; a += team.team_size()) {
                    rhs(a) = SolverReal(0.0);
                    for (int b = 0; b < ne; ++b) C(a, b) = (a == b) ? diag_reg : SolverReal(0.0);
                }

                int tx0 = Kokkos::max(0, Kokkos::min(n_tx - 1, static_cast<int>(Kokkos::floor(gx * inv_tile_s))));
                int ty0 = has_y ? Kokkos::max(0, Kokkos::min(n_ty - 1, static_cast<int>(Kokkos::floor(gy * inv_tile_s)))) : 0;
                int tx_lo = Kokkos::max(0, tx0 - 1), tx_hi = Kokkos::min(n_tx - 1, tx0 + 1);
                int ty_lo = has_y ? Kokkos::max(0, ty0 - 1) : 0, ty_hi = has_y ? Kokkos::min(n_ty - 1, ty0 + 1) : 0;

                const int n_rad_loc = has_any_radar
                    ? count_local_radar_obs(tx_lo, tx_hi, ty_lo, ty_hi, n_tx,
                                            tile_offsets, qc_ok, obs_dev,
                                            gx, gy, gz_msl, gz_agl, g_land,
                                            has_y, mask_aware, adaptive_loc,
                                            inv_rh, cutoff_h2, inv_rz,
                                            rad_inv_rh, rad_cut2, rad_inv_rz,
                                            sfc_inv_rh, sfc_cut2, sfc_inv_rz,
                                            ua_inv_rh, ua_cut2, ua_inv_rz)
                    : 0;
                const SolverReal rad_r_scale = (n_rad_loc > 8)
                                                   ? (SolverReal(8.0) / static_cast<SolverReal>(n_rad_loc))
                                                   : SolverReal(1.0);

                int n_local = 0;
                for (int ty = ty_lo; ty <= ty_hi; ++ty) {
                    for (int tx = tx_lo; tx <= tx_hi; ++tx) {
                        int tid = ty * n_tx + tx;
                        int m_beg = tile_offsets(tid), m_end = tile_offsets(tid + 1);
                        for (int m = m_beg; m < m_end; ++m) {
                            if (qc_ok(m) == 0) continue;
                            Observation ob = obs_dev(m);
                            const SolverReal w_loc = eval_obs_loc_weight(
                                ob, gx, gy, gz_msl, gz_agl, g_land,
                                has_y, mask_aware, adaptive_loc,
                                inv_rh, cutoff_h2, inv_rz,
                                rad_inv_rh, rad_cut2, rad_inv_rz,
                                sfc_inv_rh, sfc_cut2, sfc_inv_rz,
                                ua_inv_rh, ua_cut2, ua_inv_rz);
                            if (w_loc <= SolverReal(0.0)) continue;

                            ++n_local;
                            SolverReal sig_o = Kokkos::max(SolverReal(1.0e-6), static_cast<SolverReal>(ob.error_std));
                            SolverReal r_inv = (w_loc * static_cast<SolverReal>(huber_w_dev(m))) / (sig_o * sig_o);
                            if (is_radar_obs(static_cast<ObsType>(ob.type))) r_inv *= rad_r_scale;
                            SolverReal d_m = static_cast<SolverReal>(innov(m));

                            for (int a = team.team_rank(); a < ne; a += team.team_size()) {
                                SolverReal r_ya = r_inv * static_cast<SolverReal>(yb_pert(m, a));
                                rhs(a) += r_ya * d_m;
                                for (int b = a; b < ne; ++b) {
                                    C(a, b) += r_ya * static_cast<SolverReal>(yb_pert(m, b));
                                }
                            }
                        }
                    }
                }

                if (n_local == 0) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() { has_obs_c(cidx) = 0; });
                    for (int a = team.team_rank(); a < ne; a += team.team_size()) {
                        wbar_c(cidx, a) = Real(0.0);
                        for (int b = 0; b < ne; ++b) wa_c(cidx, a, b) = (a == b) ? Real(1.0) : Real(0.0);
                    }
                    return;
                }
                team.team_barrier();
                Kokkos::single(Kokkos::PerTeam(team), [&]() { has_obs_c(cidx) = 1; });

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ne), [&](int a) {
                    for (int b = 0; b < a; ++b) C(a, b) = C(b, a);
                });
                team.team_barrier();

                jacobi_eigen_sym_team(team, ne, C, eval, V);

                SolverReal sqrt_m1 = Kokkos::sqrt(static_cast<SolverReal>(ne - 1));
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ne), [&](int r) {
                    SolverReal s = SolverReal(0.0);
                    for (int a = 0; a < ne; ++a) s += V(a, r) * rhs(a);
                    SolverReal ev = Kokkos::max(SolverReal(1.0e-12), eval(r));
                    tmp1(r) = s / ev;
                    tmp2(r) = sqrt_m1 / Kokkos::sqrt(ev);
                });
                team.team_barrier();

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ne), [&](int a) {
                    SolverReal sw = SolverReal(0.0);
                    for (int r = 0; r < ne; ++r) sw += V(a, r) * tmp1(r);
                    wbar_c(cidx, a) = static_cast<Real>(sw);
                    for (int b = a; b < ne; ++b) {
                        SolverReal s = SolverReal(0.0);
                        for (int r = 0; r < ne; ++r) s += V(a, r) * tmp2(r) * V(b, r);
                        wa_c(cidx, a, b) = static_cast<Real>(s);
                    }
                });
                team.team_barrier();
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ne), [&](int a) {
                    for (int b = 0; b < a; ++b) wa_c(cidx, a, b) = wa_c(cidx, b, a);
                });
            });

        // Fine-grid weight interpolation & ensemble update (100% coalesced across i, zero eigensolves!)
        const size_t f_shmem = ScratchView2D::shmem_size(ne, ne) + 3 * ScratchView1D::shmem_size(ne) + 512u;
        const int f_lvl = (f_shmem <= 44000) ? 0 : 1;
        TeamPolicy64 f_policy(n_pts, team_size);
        f_policy.set_scratch_size(f_lvl, Kokkos::PerTeam(f_shmem));

        Kokkos::parallel_for(
            "letkf.interp_apply", f_policy,
            KOKKOS_LAMBDA(const MemberType64& team) {
                const int64_t idx = team.league_rank();
                const int i_loc   = static_cast<int>(idx % nx64);
                const int j_loc   = static_cast<int>((idx / nx64) % ny64);
                const int k       = static_cast<int>(idx / (nx64 * ny64));
                const int j     = ng + j_loc;
                const int i     = ng + i_loc;

                int ic0 = Kokkos::min(ni_c - 1, i_loc / sxy);
                int ic1 = Kokkos::min(ni_c - 1, ic0 + 1);
                int jc0 = has_y ? Kokkos::min(nj_c - 1, j_loc / sxy) : 0;
                int jc1 = has_y ? Kokkos::min(nj_c - 1, jc0 + 1) : 0;
                int kc0 = Kokkos::min(nk_c - 1, k / sz);
                int kc1 = Kokkos::min(nk_c - 1, kc0 + 1);

                int i0_g = Kokkos::min(nx - 1, ic0 * sxy), i1_g = Kokkos::min(nx - 1, ic1 * sxy);
                int j0_g = has_y ? Kokkos::min(ny - 1, jc0 * sxy) : 0;
                int j1_g = has_y ? Kokkos::min(ny - 1, jc1 * sxy) : 0;
                int k0_g = Kokkos::min(nz - 1, kc0 * sz),  k1_g = Kokkos::min(nz - 1, kc1 * sz);

                SolverReal wx = (i1_g > i0_g) ? static_cast<SolverReal>(i_loc - i0_g) / static_cast<SolverReal>(i1_g - i0_g) : SolverReal(0.0);
                SolverReal wy = (has_y && j1_g > j0_g) ? static_cast<SolverReal>(j_loc - j0_g) / static_cast<SolverReal>(j1_g - j0_g) : SolverReal(0.0);
                SolverReal wz = (k1_g > k0_g) ? static_cast<SolverReal>(k - k0_g) / static_cast<SolverReal>(k1_g - k0_g) : SolverReal(0.0);

                int c_ids[8];
                SolverReal c_w[8];
                SolverReal g_land = static_cast<SolverReal>(land_mask(j, i));
                SolverReal gz_agl = static_cast<SolverReal>(z_s(k, j, i) - z_w(0, j, i));
                const bool apply_mask_interp = mask_aware && (gz_agl < SolverReal(800.0));
                int any_active = 0;
                SolverReal wsum_match = SolverReal(0.0);
                SolverReal wsum_all   = SolverReal(0.0);
                int idx8 = 0;
                for (int dk = 0; dk < 2; ++dk) {
                    int kk = dk ? kc1 : kc0;
                    SolverReal wk = dk ? wz : (SolverReal(1.0) - wz);
                    for (int dj = 0; dj < 2; ++dj) {
                        int jj = dj ? jc1 : jc0;
                        int jg = ng + (dj ? j1_g : j0_g);
                        SolverReal wj = dj ? wy : (SolverReal(1.0) - wy);
                        for (int di = 0; di < 2; ++di) {
                            int ii = di ? ic1 : ic0;
                            int ig = ng + (di ? i1_g : i0_g);
                            SolverReal wi = di ? wx : (SolverReal(1.0) - wx);
                            int cid = (kk * nj_c + jj) * ni_c + ii;
                            c_ids[idx8] = cid;
                            SolverReal wt = wk * wj * wi;
                            wsum_all += wt;
                            if (has_obs_c(cid)) any_active = 1;
                            if (apply_mask_interp && Kokkos::abs(g_land - static_cast<SolverReal>(land_mask(jg, ig))) > SolverReal(0.5)) {
                                c_w[idx8] = SolverReal(0.0);
                            } else {
                                c_w[idx8] = wt;
                                wsum_match += wt;
                            }
                            ++idx8;
                        }
                    }
                }
                if (!any_active) return;

                if (wsum_match > SolverReal(1.0e-6)) {
                    SolverReal inv_w = SolverReal(1.0) / wsum_match;
                    for (int q = 0; q < 8; ++q) c_w[q] *= inv_w;
                } else {
                    SolverReal inv_w = SolverReal(1.0) / Kokkos::max(SolverReal(1.0e-6), wsum_all);
                    idx8 = 0;
                    for (int dk = 0; dk < 2; ++dk) {
                        SolverReal wk = dk ? wz : (SolverReal(1.0) - wz);
                        for (int dj = 0; dj < 2; ++dj) {
                            SolverReal wj = dj ? wy : (SolverReal(1.0) - wy);
                            for (int di = 0; di < 2; ++di) {
                                SolverReal wi = di ? wx : (SolverReal(1.0) - wx);
                                c_w[idx8++] = wk * wj * wi * inv_w;
                            }
                        }
                    }
                }

                ScratchView2D C(team.team_scratch(f_lvl), ne, ne);
                ScratchView1D w_bar(team.team_scratch(f_lvl), ne);
                ScratchView1D tmp1(team.team_scratch(f_lvl), ne);
                ScratchView1D tmp2(team.team_scratch(f_lvl), ne);

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ne), [&](int a) {
                    SolverReal wb = SolverReal(0.0);
                    for (int q = 0; q < 8; ++q) {
                        if (c_w[q] > SolverReal(0.0)) wb += c_w[q] * static_cast<SolverReal>(wbar_c(c_ids[q], a));
                    }
                    w_bar(a) = wb;
                    for (int b = 0; b < ne; ++b) {
                        SolverReal wa = SolverReal(0.0);
                        for (int q = 0; q < 8; ++q) {
                            if (c_w[q] > SolverReal(0.0)) wa += c_w[q] * static_cast<SolverReal>(wa_c(c_ids[q], a, b));
                        }
                        C(a, b) = wa;
                    }
                });
                team.team_barrier();

                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, thp, k, j, i, false);
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, pip, k, j, i, false);
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qv,  k, j, i, true);
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, u,   k, j, i, false);
                if (open_bc_x && i_loc == nx - 1) {
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, u, k, j, i + 1, false);
                }
                if (has_y) {
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, v, k, j, i, false);
                    if (open_bc_y && j_loc == ny - 1) {
                        letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, v, k, j + 1, i, false);
                    }
                }
                if (upd_w && k > 0) {
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, w, k, j, i, false);
                }
                if (upd_hydro) {
                    // P11-DA1: Transform all companion P3 moments with identical (w_bar, Wa) weights
                    // and enforce post-update P3 invariants so DSDs/rime/3M shape stay consistent.
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qc,  k, j, i, true);
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, nc,  k, j, i, true);
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qr,  k, j, i, true);
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, nr,  k, j, i, true);
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qi,  k, j, i, true);
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qir, k, j, i, true);
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, bir, k, j, i, true);
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, ni,  k, j, i, true);
                    if (has_3mom) {
                        letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, zi1, k, j, i, true);
                    }
                    if (has_2cat) {
                        letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qi2,  k, j, i, true);
                        letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qir2, k, j, i, true);
                        letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, bir2, k, j, i, true);
                        letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, ni2,  k, j, i, true);
                        if (has_3mom_cat2) {
                            letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, zi2, k, j, i, true);
                        }
                    }
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ne), [&](int e) {
                        if (static_cast<Real>(qc(e, k, j, i)) <= Real(1.0e-10)) {
                            qc(e, k, j, i) = StorageReal(0.0f);
                            nc(e, k, j, i) = StorageReal(0.0f);
                        } else if (static_cast<Real>(nc(e, k, j, i)) < Real(1.0)) {
                            nc(e, k, j, i) = StorageReal(1.0f);
                        }
                        if (static_cast<Real>(qr(e, k, j, i)) <= Real(1.0e-10)) {
                            qr(e, k, j, i) = StorageReal(0.0f);
                            nr(e, k, j, i) = StorageReal(0.0f);
                        } else if (static_cast<Real>(nr(e, k, j, i)) < Real(1.0)) {
                            nr(e, k, j, i) = StorageReal(1.0f);
                        }
                        const Real qi1_v = static_cast<Real>(qi(e, k, j, i));
                        if (qi1_v <= Real(1.0e-10)) {
                            qi(e, k, j, i) = StorageReal(0.0f); qir(e, k, j, i) = StorageReal(0.0f);
                            bir(e, k, j, i) = StorageReal(0.0f); ni(e, k, j, i) = StorageReal(0.0f);
                            if (has_3mom) zi1(e, k, j, i) = StorageReal(0.0f);
                        } else {
                            const Real qir1_v = Kokkos::min(qi1_v, Kokkos::max(Real(0.0), static_cast<Real>(qir(e, k, j, i))));
                            qir(e, k, j, i) = StorageReal(qir1_v);
                            if (qir1_v <= Real(1.0e-10)) {
                                qir(e, k, j, i) = StorageReal(0.0f);
                                bir(e, k, j, i) = StorageReal(0.0f);
                            } else {
                                const Real b1 = Kokkos::max(qir1_v / Real(900.0), Kokkos::min(qir1_v / Real(50.0), static_cast<Real>(bir(e, k, j, i))));
                                bir(e, k, j, i) = StorageReal(b1);
                            }
                            if (static_cast<Real>(ni(e, k, j, i)) < Real(1.0)) ni(e, k, j, i) = StorageReal(1.0f);
                        }
                        if (has_2cat) {
                            const Real qi2_v = static_cast<Real>(qi2(e, k, j, i));
                            if (qi2_v <= Real(1.0e-10)) {
                                qi2(e, k, j, i) = StorageReal(0.0f); qir2(e, k, j, i) = StorageReal(0.0f);
                                bir2(e, k, j, i) = StorageReal(0.0f); ni2(e, k, j, i) = StorageReal(0.0f);
                                if (has_3mom_cat2) zi2(e, k, j, i) = StorageReal(0.0f);
                            } else {
                                const Real qir2_v = Kokkos::min(qi2_v, Kokkos::max(Real(0.0), static_cast<Real>(qir2(e, k, j, i))));
                                qir2(e, k, j, i) = StorageReal(qir2_v);
                                if (qir2_v <= Real(1.0e-10)) {
                                    qir2(e, k, j, i) = StorageReal(0.0f);
                                    bir2(e, k, j, i) = StorageReal(0.0f);
                                } else {
                                    const Real b2 = Kokkos::max(qir2_v / Real(900.0), Kokkos::min(qir2_v / Real(50.0), static_cast<Real>(bir2(e, k, j, i))));
                                    bir2(e, k, j, i) = StorageReal(b2);
                                }
                                if (static_cast<Real>(ni2(e, k, j, i)) < Real(1.0)) ni2(e, k, j, i) = StorageReal(1.0f);
                            }
                        }
                    });
                    team.team_barrier();
                }

                if (k == 0) {
                    letkf_update_sfc(team, ne, w_bar, C, tmp1, tmp2, rtps_a, t2m,  j, i, false);
                    letkf_update_sfc(team, ne, w_bar, C, tmp1, tmp2, rtps_a, q2m,  j, i, true);
                    letkf_update_sfc(team, ne, w_bar, C, tmp1, tmp2, rtps_a, u10m, j, i, false);
                    letkf_update_sfc(team, ne, w_bar, C, tmp1, tmp2, rtps_a, v10m, j, i, false);
                }
            });
    } else {
    TeamPolicy64 policy(n_pts, team_size);
    policy.set_scratch_size(scratch_lvl, Kokkos::PerTeam(shmem_bytes));

    Kokkos::parallel_for(
        "letkf.local_analysis", policy,
        KOKKOS_LAMBDA(const MemberType64& team) {
            const int64_t idx = team.league_rank();
            const int i_loc   = static_cast<int>(idx % nx64);
            const int j_loc   = static_cast<int>((idx / nx64) % ny64);
            const int k       = static_cast<int>(idx / (nx64 * ny64));
            const int j     = ng + j_loc;
            const int i     = ng + i_loc;

            ScratchView2D C(team.team_scratch(scratch_lvl), ne, ne);
            ScratchView2D V(team.team_scratch(scratch_lvl), ne, ne);
            ScratchView1D rhs(team.team_scratch(scratch_lvl), ne);
            ScratchView1D eval(team.team_scratch(scratch_lvl), ne);
            ScratchView1D w_bar(team.team_scratch(scratch_lvl), ne);
            ScratchView1D tmp1(team.team_scratch(scratch_lvl), ne);
            ScratchView1D tmp2(team.team_scratch(scratch_lvl), ne);

            SolverReal gx = (static_cast<SolverReal>(i_loc) + SolverReal(0.5)) * static_cast<SolverReal>(gcfg.dx);
            SolverReal gy = has_y ? ((static_cast<SolverReal>(j_loc) + SolverReal(0.5)) * static_cast<SolverReal>(gcfg.dy))
                                  : SolverReal(0.0);
            SolverReal gz_msl = static_cast<SolverReal>(z_s(k, j, i));
            SolverReal gz_agl = static_cast<SolverReal>(z_s(k, j, i) - z_w(0, j, i));
            SolverReal g_land = static_cast<SolverReal>(land_mask(j, i));

            // Initialize C = (ne-1)/rho * I and rhs = 0
            for (int a = team.team_rank(); a < ne; a += team.team_size()) {
                rhs(a) = SolverReal(0.0);
                for (int b = 0; b < ne; ++b) {
                    C(a, b) = (a == b) ? diag_reg : SolverReal(0.0);
                }
            }

            // Determine 3x3 (or 3x1 for 2D) spatial hash tile neighborhood
            int tx0 = static_cast<int>(Kokkos::floor(gx * inv_tile_s));
            int ty0 = has_y ? static_cast<int>(Kokkos::floor(gy * inv_tile_s)) : 0;
            tx0 = Kokkos::max(0, Kokkos::min(n_tx - 1, tx0));
            ty0 = Kokkos::max(0, Kokkos::min(n_ty - 1, ty0));
            int tx_lo = Kokkos::max(0, tx0 - 1);
            int tx_hi = Kokkos::min(n_tx - 1, tx0 + 1);
            int ty_lo = has_y ? Kokkos::max(0, ty0 - 1) : 0;
            int ty_hi = has_y ? Kokkos::min(n_ty - 1, ty0 + 1) : 0;

            const int n_rad_loc = has_any_radar
                ? count_local_radar_obs(tx_lo, tx_hi, ty_lo, ty_hi, n_tx,
                                        tile_offsets, qc_ok, obs_dev,
                                        gx, gy, gz_msl, gz_agl, g_land,
                                        has_y, mask_aware, adaptive_loc,
                                        inv_rh, cutoff_h2, inv_rz,
                                        rad_inv_rh, rad_cut2, rad_inv_rz,
                                        sfc_inv_rh, sfc_cut2, sfc_inv_rz,
                                        ua_inv_rh, ua_cut2, ua_inv_rz)
                : 0;
            const SolverReal rad_r_scale = (n_rad_loc > 8)
                                               ? (SolverReal(8.0) / static_cast<SolverReal>(n_rad_loc))
                                               : SolverReal(1.0);

            int n_local = 0;
            for (int ty = ty_lo; ty <= ty_hi; ++ty) {
                for (int tx = tx_lo; tx <= tx_hi; ++tx) {
                    int tid = ty * n_tx + tx;
                    int m_beg = tile_offsets(tid);
                    int m_end = tile_offsets(tid + 1);
                    for (int m = m_beg; m < m_end; ++m) {
                        if (qc_ok(m) == 0) continue;
                        Observation ob = obs_dev(m);
                        const SolverReal w_loc = eval_obs_loc_weight(
                            ob, gx, gy, gz_msl, gz_agl, g_land,
                            has_y, mask_aware, adaptive_loc,
                            inv_rh, cutoff_h2, inv_rz,
                            rad_inv_rh, rad_cut2, rad_inv_rz,
                            sfc_inv_rh, sfc_cut2, sfc_inv_rz,
                            ua_inv_rh, ua_cut2, ua_inv_rz);
                        if (w_loc <= SolverReal(0.0)) continue;

                        ++n_local;
                        SolverReal sig_o = Kokkos::max(SolverReal(1.0e-6), static_cast<SolverReal>(ob.error_std));
                        SolverReal r_inv = (w_loc * static_cast<SolverReal>(huber_w_dev(m))) / (sig_o * sig_o);
                        if (is_radar_obs(static_cast<ObsType>(ob.type))) r_inv *= rad_r_scale;
                        SolverReal d_m = static_cast<SolverReal>(innov(m));

                        for (int a = team.team_rank(); a < ne; a += team.team_size()) {
                            SolverReal ya = static_cast<SolverReal>(yb_pert(m, a));
                            SolverReal r_ya = r_inv * ya;
                            rhs(a) += r_ya * d_m;
                            for (int b = a; b < ne; ++b) {
                                C(a, b) += r_ya * static_cast<SolverReal>(yb_pert(m, b));
                            }
                        }
                    }
                }
            }

            if (n_local == 0) return;
            team.team_barrier();

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ne), [&](int a) {
                for (int b = 0; b < a; ++b) {
                    C(a, b) = C(b, a);
                }
            });
            team.team_barrier();

            // Eigendecompose symmetric positive-definite C = V * diag(eval) * V^T
            jacobi_eigen_sym_team(team, ne, C, eval, V);

            // Compute vt_rhs(r) = (V^T rhs)_r / eval_r and hoisted inv_sqrt(r) = sqrt(ne-1)/sqrt(eval_r)
            SolverReal sqrt_m1 = Kokkos::sqrt(static_cast<SolverReal>(ne - 1));
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ne), [&](int r) {
                SolverReal s = SolverReal(0.0);
                for (int a = 0; a < ne; ++a) s += V(a, r) * rhs(a);
                SolverReal ev = Kokkos::max(SolverReal(1.0e-12), eval(r));
                tmp1(r) = s / ev;                     // vt_rhs
                tmp2(r) = sqrt_m1 / Kokkos::sqrt(ev); // hoisted inv_sqrt_eval
            });
            team.team_barrier();

            // Compute w_bar = V * vt_rhs and overwrite C with symmetric Wa = V * diag(inv_sqrt) * V^T
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ne), [&](int a) {
                SolverReal sw = SolverReal(0.0);
                for (int r = 0; r < ne; ++r) sw += V(a, r) * tmp1(r);
                w_bar(a) = sw;

                for (int b = a; b < ne; ++b) {
                    SolverReal s = SolverReal(0.0);
                    for (int r = 0; r < ne; ++r) {
                        s += V(a, r) * tmp2(r) * V(b, r);
                    }
                    C(a, b) = s;
                }
            });
            team.team_barrier();

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ne), [&](int a) {
                for (int b = 0; b < a; ++b) {
                    C(a, b) = C(b, a);
                }
            });
            team.team_barrier();

            letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, thp, k, j, i, false);
            letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, pip, k, j, i, false);
            letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qv,  k, j, i, true);
            letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, u,   k, j, i, false);
            if (open_bc_x && i_loc == nx - 1) {
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, u, k, j, i + 1, false);
            }
            if (has_y) {
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, v, k, j, i, false);
                if (open_bc_y && j_loc == ny - 1) {
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, v, k, j + 1, i, false);
                }
            }
            if (upd_w && k > 0) {
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, w, k, j, i, false);
            }
            if (upd_hydro) {
                // P11-DA1: Transform all companion P3 moments with identical (w_bar, Wa) weights
                // and enforce post-update P3 invariants so DSDs/rime/3M shape stay consistent.
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qc,  k, j, i, true);
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, nc,  k, j, i, true);
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qr,  k, j, i, true);
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, nr,  k, j, i, true);
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qi,  k, j, i, true);
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qir, k, j, i, true);
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, bir, k, j, i, true);
                letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, ni,  k, j, i, true);
                if (has_3mom) {
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, zi1, k, j, i, true);
                }
                if (has_2cat) {
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qi2,  k, j, i, true);
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, qir2, k, j, i, true);
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, bir2, k, j, i, true);
                    letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, ni2,  k, j, i, true);
                    if (has_3mom_cat2) {
                        letkf_update_var_at(team, ne, w_bar, C, tmp1, tmp2, rtps_a, zi2, k, j, i, true);
                    }
                }
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ne), [&](int e) {
                    if (static_cast<Real>(qc(e, k, j, i)) <= Real(1.0e-10)) {
                        qc(e, k, j, i) = StorageReal(0.0f);
                        nc(e, k, j, i) = StorageReal(0.0f);
                    } else if (static_cast<Real>(nc(e, k, j, i)) < Real(1.0)) {
                        nc(e, k, j, i) = StorageReal(1.0f);
                    }
                    if (static_cast<Real>(qr(e, k, j, i)) <= Real(1.0e-10)) {
                        qr(e, k, j, i) = StorageReal(0.0f);
                        nr(e, k, j, i) = StorageReal(0.0f);
                    } else if (static_cast<Real>(nr(e, k, j, i)) < Real(1.0)) {
                        nr(e, k, j, i) = StorageReal(1.0f);
                    }
                    const Real qi1_v = static_cast<Real>(qi(e, k, j, i));
                    if (qi1_v <= Real(1.0e-10)) {
                        qi(e, k, j, i) = StorageReal(0.0f); qir(e, k, j, i) = StorageReal(0.0f);
                        bir(e, k, j, i) = StorageReal(0.0f); ni(e, k, j, i) = StorageReal(0.0f);
                        if (has_3mom) zi1(e, k, j, i) = StorageReal(0.0f);
                    } else {
                        const Real qir1_v = Kokkos::min(qi1_v, Kokkos::max(Real(0.0), static_cast<Real>(qir(e, k, j, i))));
                        qir(e, k, j, i) = StorageReal(qir1_v);
                        if (qir1_v <= Real(1.0e-10)) {
                            qir(e, k, j, i) = StorageReal(0.0f);
                            bir(e, k, j, i) = StorageReal(0.0f);
                        } else {
                            const Real b1 = Kokkos::max(qir1_v / Real(900.0), Kokkos::min(qir1_v / Real(50.0), static_cast<Real>(bir(e, k, j, i))));
                            bir(e, k, j, i) = StorageReal(b1);
                        }
                        if (static_cast<Real>(ni(e, k, j, i)) < Real(1.0)) ni(e, k, j, i) = StorageReal(1.0f);
                    }
                    if (has_2cat) {
                        const Real qi2_v = static_cast<Real>(qi2(e, k, j, i));
                        if (qi2_v <= Real(1.0e-10)) {
                            qi2(e, k, j, i) = StorageReal(0.0f); qir2(e, k, j, i) = StorageReal(0.0f);
                            bir2(e, k, j, i) = StorageReal(0.0f); ni2(e, k, j, i) = StorageReal(0.0f);
                            if (has_3mom_cat2) zi2(e, k, j, i) = StorageReal(0.0f);
                        } else {
                            const Real qir2_v = Kokkos::min(qi2_v, Kokkos::max(Real(0.0), static_cast<Real>(qir2(e, k, j, i))));
                            qir2(e, k, j, i) = StorageReal(qir2_v);
                            if (qir2_v <= Real(1.0e-10)) {
                                qir2(e, k, j, i) = StorageReal(0.0f);
                                bir2(e, k, j, i) = StorageReal(0.0f);
                            } else {
                                const Real b2 = Kokkos::max(qir2_v / Real(900.0), Kokkos::min(qir2_v / Real(50.0), static_cast<Real>(bir2(e, k, j, i))));
                                bir2(e, k, j, i) = StorageReal(b2);
                            }
                            if (static_cast<Real>(ni2(e, k, j, i)) < Real(1.0)) ni2(e, k, j, i) = StorageReal(1.0f);
                        }
                    }
                });
                team.team_barrier();
            }

            if (k == 0) {
                letkf_update_sfc(team, ne, w_bar, C, tmp1, tmp2, rtps_a, t2m,  j, i, false);
                letkf_update_sfc(team, ne, w_bar, C, tmp1, tmp2, rtps_a, q2m,  j, i, true);
                letkf_update_sfc(team, ne, w_bar, C, tmp1, tmp2, rtps_a, u10m, j, i, false);
                letkf_update_sfc(team, ne, w_bar, C, tmp1, tmp2, rtps_a, v10m, j, i, false);
            }
        });
    }  // end exact vs coarse-grid LETKF

    // 4. Discrete Hydrostatic Rebalance on pi_p (anchor at k=0 when Psfc obs were assimilated
    //    so barotropic surface-pressure increments survive rebalancing intact)
    if (cfg.hydrostatic_rebalance) {
        hydrostatic_rebalance(grid, ref, state, /*anchor_surface=*/(n_psfc_passed > 0));
    }

    bc::fill_dynamics_halos(state, grid.cfg);
    bc::fill_moisture_halos(state, grid.cfg);

    // 5. Evaluate posterior observation-space RMSE, spread, & dimensionless chi^2
    evaluate_obs_space_stats(grid, ref, obs_dev, qc_ok, state,
                             stats.posterior_rmse, stats.mean_posterior_spread, stats.posterior_chi2);

    return stats;
}

}  // namespace

int apply_buddy_and_huber_qc(const std::vector<Observation>& obs,
                             const std::vector<double>& bg_vals,
                             const std::vector<double>& sig_b,
                             const Grid& grid,
                             const View2D<Real>& land_mask,
                             std::vector<uint8_t>& qc_ok,
                             std::vector<double>& huber_weight,
                             double c_huber,
                             double c_gross_rescued,
                             double c_gross_isolated) {
    (void)land_mask;
    const size_t n = obs.size();
    const bool respect_pre = (qc_ok.size() == n);
    if (!respect_pre) qc_ok.assign(n, static_cast<uint8_t>(1u));
    huber_weight.assign(n, 0.0);
    if (n == 0 || bg_vals.size() != n || sig_b.size() != n) return 0;

    const double ch = std::max(0.5, c_huber);
    const double cg_iso = std::max(ch, c_gross_isolated);
    const double cg_res = std::max(cg_iso, c_gross_rescued);

    std::vector<double> d(n, 0.0), sig_tot(n, 1.0), z(n, 0.0);
    std::vector<uint8_t> valid_pre(n, 0u);
    int n_suspect = 0;
    for (size_t m = 0; m < n; ++m) {
        const auto obt = static_cast<ObsType>(obs[m].type);
        if ((respect_pre && qc_ok[m] == 0u) || is_cloud_only_obs(obt) ||
            !std::isfinite(static_cast<double>(obs[m].value)) ||
            !std::isfinite(bg_vals[m]) || !std::isfinite(sig_b[m])) {
            qc_ok[m] = 0u;
            continue;
        }
        const double sig_o = std::max(1.0e-6, static_cast<double>(obs[m].error_std));
        const double sb    = std::max(0.0, sig_b[m]);
        d[m]       = static_cast<double>(obs[m].value) - bg_vals[m];
        sig_tot[m] = std::sqrt(sig_o * sig_o + sb * sb);
        z[m]       = std::abs(d[m]) / sig_tot[m];
        valid_pre[m] = 1u;
        if (z[m] > ch && !is_radar_obs(obt)) ++n_suspect;
    }

    // Build O(N_obs) 2D host spatial hash (120 km tiles) ONLY when >= 1 non-radar obs is suspect
    constexpr double kBudTile = 120000.0;
    const double inv_bt = 1.0 / kBudTile;
    const double lx = (grid.domain_lx > 0.0) ? grid.domain_lx : (grid.cfg.nx * grid.cfg.dx);
    const double ly = (grid.domain_ly > 0.0) ? grid.domain_ly : (grid.cfg.ny * grid.cfg.dy);
    const bool has_y = (grid.cfg.ny > 1);
    const int ntx = std::max(1, static_cast<int>(std::ceil(lx * inv_bt)));
    const int nty = has_y ? std::max(1, static_cast<int>(std::ceil(ly * inv_bt))) : 1;
    std::vector<std::vector<int>> buckets;
    if (n_suspect > 0) {
        buckets.resize(static_cast<size_t>(ntx) * static_cast<size_t>(nty));
        for (size_t m = 0; m < n; ++m) {
            if (!valid_pre[m] || z[m] > cg_res) continue;
            const auto obt = static_cast<ObsType>(obs[m].type);
            if (is_radar_obs(obt)) continue;
            const int tx = std::max(0, std::min(ntx - 1, static_cast<int>(std::floor(static_cast<double>(obs[m].x_m) * inv_bt))));
            const int ty = has_y ? std::max(0, std::min(nty - 1, static_cast<int>(std::floor(static_cast<double>(obs[m].y_m) * inv_bt)))) : 0;
            buckets[static_cast<size_t>(ty) * ntx + tx].push_back(static_cast<int>(m));
        }
    }

    auto median_sorted = [](const std::vector<double>& v) -> double {
        const size_t k = v.size();
        return (k & 1u) ? v[k / 2] : 0.5 * (v[k / 2 - 1] + v[k / 2]);
    };

    std::vector<double> bud_d, bud_dev;
    int n_passed = 0;
    for (size_t m = 0; m < n; ++m) {
        if (!valid_pre[m]) {
            qc_ok[m] = 0u;
            huber_weight[m] = 0.0;
            continue;
        }
        if (z[m] <= ch) {
            qc_ok[m] = 1u;
            huber_weight[m] = 1.0;
            ++n_passed;
            continue;
        }
        const auto obt = static_cast<ObsType>(obs[m].type);
        bool pass = false;
        if (is_radar_obs(obt)) {
            pass = (z[m] <= cg_iso);
        } else {
            const bool is_sfc = (obt == ObsType::T2m || obt == ObsType::Q2m ||
                                 obt == ObsType::U10m || obt == ObsType::V10m);
            const double r_bud2 = is_sfc ? (60000.0 * 60000.0) : (120000.0 * 120000.0);
            const int tx0 = std::max(0, std::min(ntx - 1, static_cast<int>(std::floor(static_cast<double>(obs[m].x_m) * inv_bt))));
            const int ty0 = has_y ? std::max(0, std::min(nty - 1, static_cast<int>(std::floor(static_cast<double>(obs[m].y_m) * inv_bt)))) : 0;
            const int tx_lo = std::max(0, tx0 - 1), tx_hi = std::min(ntx - 1, tx0 + 1);
            const int ty_lo = has_y ? std::max(0, ty0 - 1) : 0, ty_hi = has_y ? std::min(nty - 1, ty0 + 1) : 0;
            bud_d.clear();
            for (int ty = ty_lo; ty <= ty_hi; ++ty) {
                for (int tx = tx_lo; tx <= tx_hi; ++tx) {
                    for (int nb : buckets[static_cast<size_t>(ty) * ntx + tx]) {
                        if (nb == static_cast<int>(m)) continue;
                        if (obs[nb].type != obs[m].type) continue;
                        if (is_sfc && std::abs(static_cast<double>(obs[nb].land_mask) -
                                               static_cast<double>(obs[m].land_mask)) > 0.5) continue;
                        if (std::abs(static_cast<double>(obs[nb].z_m) -
                                     static_cast<double>(obs[m].z_m)) > (obt == ObsType::MW_TB ? 0.5 : 500.0)) continue;
                        const double dxo = static_cast<double>(obs[nb].x_m) - static_cast<double>(obs[m].x_m);
                        const double dyo = has_y ? (static_cast<double>(obs[nb].y_m) - static_cast<double>(obs[m].y_m)) : 0.0;
                        if (dxo * dxo + dyo * dyo <= r_bud2) bud_d.push_back(d[nb]);
                    }
                }
            }
            if (bud_d.size() >= 2u) {
                std::sort(bud_d.begin(), bud_d.end());
                const double d_med = median_sorted(bud_d);
                bud_dev.resize(bud_d.size());
                for (size_t q = 0; q < bud_d.size(); ++q) bud_dev[q] = std::abs(bud_d[q] - d_med);
                std::sort(bud_dev.begin(), bud_dev.end());
                const double s_bud = std::max(sig_tot[m], 1.4826 * median_sorted(bud_dev));
                pass = (std::abs(d[m] - d_med) <= 3.5 * s_bud) && (z[m] <= cg_res);
            } else {
                pass = (z[m] <= cg_iso);
            }
        }
        if (pass) {
            qc_ok[m] = 1u;
            huber_weight[m] = ch / z[m];
            ++n_passed;
        } else {
            qc_ok[m] = 0u;
            huber_weight[m] = 0.0;
        }
    }
    return n_passed;
}

LETKFStats assimilate_letkf(const Grid& grid, const ReferenceState& ref,
                            const LETKFConfig& cfg,
                            const std::vector<Observation>& obs_host,
                            State& state) {
    return assimilate_letkf_impl(grid, ref, cfg, obs_host, nullptr, nullptr, state);
}

EnsembleObsTrajectory::EnsembleObsTrajectory(const std::vector<Observation>& obs,
                                             int ensemble_members)
    : obs_host(obs),
      n_obs(static_cast<int>(obs.size())),
      n_ens(ensemble_members) {
    if (n_obs > 0 && n_ens > 0) {
        obs_dev  = View1D<Observation>("letkf4d.obs", n_obs);
        yb_vals  = View2D<Real>("letkf4d.yb_vals", n_obs, n_ens);
        recorded = View1D<int>("letkf4d.recorded", n_obs);
        auto h_obs = Kokkos::create_mirror_view(obs_dev);
        for (int m = 0; m < n_obs; ++m) h_obs(m) = obs_host[m];
        Kokkos::deep_copy(obs_dev, h_obs);
        Kokkos::deep_copy(yb_vals, Real(0.0));
        Kokkos::deep_copy(recorded, 0);
    }
}

int EnsembleObsTrajectory::count_recorded() const {
    if (n_obs <= 0) return 0;
    auto rec = recorded;
    int total = 0;
    Kokkos::parallel_reduce(
        "letkf4d.count_rec", n_obs,
        KOKKOS_LAMBDA(int m, int& lsum) { lsum += (rec(m) != 0) ? 1 : 0; },
        total);
    return total;
}

int record_obs_slot(const Grid& grid, const ReferenceState& ref,
                    const State& state, double sim_time_s,
                    double slot_half_width_s,
                    EnsembleObsTrajectory& traj) {
    if (traj.n_obs <= 0 || traj.n_ens != grid.cfg.n_ens) return 0;

    const int n_obs = traj.n_obs;
    const int ne    = grid.cfg.n_ens;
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
    auto u       = state.u;
    auto v       = state.v;
    auto w       = state.w;
    auto thp     = state.theta_p;
    auto pip     = state.pi_p;
    auto qv      = state.qv;
    auto qc      = state.qc;
    auto qr      = state.qr;
    auto nr      = state.nr;
    auto qi      = state.qi;
    auto qir     = state.qir;
    auto bir     = state.bir;
    auto ni      = state.ni;
    const bool has_2cat = state.has_p3_2cat();
    auto qi2     = state.qi2;
    auto qir2    = state.qir2;
    auto bir2    = state.bir2;
    auto ni2     = state.ni2;
    auto t2m     = state.sfc.t2m;
    auto q2m     = state.sfc.q2m;
    auto u10m    = state.sfc.u10m;
    auto v10m    = state.sfc.v10m;
    auto t_skin  = state.sfc.t_skin;
    auto land_mask  = state.sfc.land_mask;
    auto snow_swe   = state.sfc.snow_swe;
    auto emiss_land = state.sfc.emiss_land;

    int newly_recorded = 0;
    Kokkos::parallel_reduce(
        "letkf4d.record_slot", n_obs,
        KOKKOS_LAMBDA(int m, int& lcnt) {
            if (recorded(m) != 0) return;
            Observation ob = obs_dev(m);
            if (is_letkf_unsupported_obs(static_cast<ObsType>(ob.type))) return;
            if (Kokkos::abs(ob.time_s - t_now) > t_tol) return;
            for (int e = 0; e < ne; ++e) {
                yb_vals(m, e) = eval_obs_operator(
                    ob, e, gcfg, z_s, z_w, dz_s, th_bar, pi_bar, rho_bar,
                    u, v, w, thp, pip, qv, qc, qr, nr, qi, qir, bir, ni,
                    has_2cat, qi2, qir2, bir2, ni2, t2m, q2m, u10m, v10m,
                    t_skin, land_mask, snow_swe, emiss_land);
            }
            recorded(m) = 1;
            lcnt += 1;
        },
        newly_recorded);

    return newly_recorded;
}

LETKFStats assimilate_4d_letkf(const Grid& grid, const ReferenceState& ref,
                               const LETKFConfig& cfg,
                               const EnsembleObsTrajectory& traj,
                               State& state) {
    if (traj.n_obs <= 0 || traj.n_ens != grid.cfg.n_ens) {
        return LETKFStats{};
    }
    return assimilate_letkf_impl(grid, ref, cfg, traj.obs_host,
                                 &traj.yb_vals, &traj.recorded, state);
}

void hydrostatic_rebalance(const Grid& grid, const ReferenceState& ref, State& state,
                           bool anchor_surface) {
    const int ne = std::min(grid.cfg.n_ens, state.n_ens);
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    auto thp = state.theta_p;
    auto pip = state.pi_p;
    auto qv  = state.qv;
    auto th_bar  = ref.theta_bar;
    auto thv_bar = ref.thetav_bar;
    auto dz_w    = grid.dz_w;

    constexpr int MAX_NZ_DA = 128;
    Kokkos::parallel_for(
        "letkf.hydrostatic_rebalance",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            SolverReal pi_hyd[MAX_NZ_DA];
            const SolverReal pi0_old   = static_cast<SolverReal>(pip(e, 0, j, i));
            const SolverReal pitop_old = static_cast<SolverReal>(pip(e, nz - 1, j, i));

            // Integrate exact nonlinear perturbation hydrostatic balance upward from 0:
            //   d(pi_p)/dz = (g / cp) * (1 / thv_bar - 1 / thv_tot)
            pi_hyd[0] = SolverReal(0.0);
            for (int k = 1; k < nz; ++k) {
                SolverReal th_tot0 = static_cast<SolverReal>(th_bar(k - 1, j, i) + thp(e, k - 1, j, i));
                SolverReal th_tot1 = static_cast<SolverReal>(th_bar(k, j, i) + thp(e, k, j, i));
                SolverReal qv0 = Kokkos::max(SolverReal(0.0), static_cast<SolverReal>(qv(e, k - 1, j, i)));
                SolverReal qv1 = Kokkos::max(SolverReal(0.0), static_cast<SolverReal>(qv(e, k, j, i)));
                SolverReal thv0 = th_tot0 * (SolverReal(1.0) + static_cast<SolverReal>(phys::rv_rd_m1) * qv0);
                SolverReal thv1 = th_tot1 * (SolverReal(1.0) + static_cast<SolverReal>(phys::rv_rd_m1) * qv1);
                SolverReal thv_bar_mid = Kokkos::max(
                    SolverReal(100.0),
                    SolverReal(0.5) * (static_cast<SolverReal>(thv_bar(k - 1, j, i)) +
                                       static_cast<SolverReal>(thv_bar(k, j, i))));
                SolverReal thv_tot_mid = Kokkos::max(SolverReal(100.0), SolverReal(0.5) * (thv0 + thv1));
                SolverReal dpi_dz = (static_cast<SolverReal>(phys::g) / static_cast<SolverReal>(phys::cp)) *
                                    (SolverReal(1.0) / thv_bar_mid - SolverReal(1.0) / thv_tot_mid);
                pi_hyd[k] = pi_hyd[k - 1] + dpi_dz * static_cast<SolverReal>(dz_w(k, j, i));
            }

            // When Psfc observations were assimilated (anchor_surface == true), preserve the
            // surface-pressure anchor pi0_old so barotropic Psfc increments survive rebalancing.
            // Otherwise prefer top-down anchoring to pitop_old (zero free-tropospheric pressure
            // domes for PBL thermal increments), falling back to pi0_old when pitop_old == 0.
            SolverReal shift = SolverReal(0.0);
            if (anchor_surface) {
                shift = pi0_old - pi_hyd[0];
            } else if (Kokkos::abs(pitop_old) > SolverReal(1.0e-8)) {
                shift = pitop_old - pi_hyd[nz - 1];
            } else if (Kokkos::abs(pi0_old) > SolverReal(1.0e-8)) {
                shift = pi0_old - pi_hyd[0];
            } else {
                shift = -pi_hyd[nz - 1];
            }
            for (int k = 0; k < nz; ++k) {
                pip(e, k, j, i) = static_cast<Real>(pi_hyd[k] + shift);
            }
        });
    bc::fill_scalar_halos(state.pi_p, grid.cfg);
}

double iau_hann_weight(int step_1based, int n_steps) {
    if (n_steps <= 1) return (step_1based == 1) ? 1.0 : 0.0;
    if (step_1based < 1 || step_1based > n_steps) return 0.0;
    const double s = std::sin(phys::pi_num * (static_cast<double>(step_1based) - 0.5) /
                              static_cast<double>(n_steps));
    return (2.0 / static_cast<double>(n_steps)) * s * s;
}

IAUIncrement::IAUIncrement(const GridConfig& cfg, int steps)
    : n_steps(std::max(1, steps)), stores_total_increment(false), applied_steps(0) {
    const int ne = cfg.n_ens;
    const int nz = cfg.nz;
    const int ny = cfg.ny_tot();
    const int nx = cfg.nx_tot();
    du       = View4D<Real>("iau.du", ne, nz, ny, nx + 1);
    dv       = View4D<Real>("iau.dv", ne, nz, ny + 1, nx);
    dw       = View4D<Real>("iau.dw", ne, nz + 1, ny, nx);
    dtheta_p = View4D<Real>("iau.dthp", ne, nz, ny, nx);
    dpi_p    = View4D<Real>("iau.dpip", ne, nz, ny, nx);
    dqv      = View4D<Real>("iau.dqv", ne, nz, ny, nx);
}

void compute_iau_increment(const State& bg, const State& analysis, IAUIncrement& inc) {
    const int ne = bg.n_ens;
    const int nz = bg.nz;
    const int ny = bg.ny_tot;
    const int nx = bg.nx_tot;

    auto du = inc.du;   auto u_b = bg.u;       auto u_a = analysis.u;
    auto dv = inc.dv;   auto v_b = bg.v;       auto v_a = analysis.v;
    auto dw = inc.dw;   auto w_b = bg.w;       auto w_a = analysis.w;
    auto dt = inc.dtheta_p; auto t_b = bg.theta_p; auto t_a = analysis.theta_p;
    auto dp = inc.dpi_p;    auto p_b = bg.pi_p;    auto p_a = analysis.pi_p;
    auto dq = inc.dqv;      auto q_b = bg.qv;      auto q_a = analysis.qv;

    Kokkos::parallel_for(
        "iau.diff_u",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx + 1}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) { du(e, k, j, i) = u_a(e, k, j, i) - u_b(e, k, j, i); });

    Kokkos::parallel_for(
        "iau.diff_v",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, ny + 1, nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) { dv(e, k, j, i) = v_a(e, k, j, i) - v_b(e, k, j, i); });

    Kokkos::parallel_for(
        "iau.diff_w",
        make_policy_4d({0, 0, 0, 0}, {ne, nz + 1, ny, nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            dw(e, k, j, i) = (k > 0 && k < nz) ? (w_a(e, k, j, i) - w_b(e, k, j, i)) : Real(0.0);
        });

    Kokkos::parallel_for(
        "iau.diff_scalars",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            dt(e, k, j, i) = t_a(e, k, j, i) - t_b(e, k, j, i);
            dp(e, k, j, i) = p_a(e, k, j, i) - p_b(e, k, j, i);
            dq(e, k, j, i) = q_a(e, k, j, i) - q_b(e, k, j, i);
        });
    inc.stores_total_increment = true;
    inc.applied_steps = 0;
}

void init_iau_from_analysis(const Grid& grid, State& state, IAUIncrement& inc) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny_tot();
    const int nx = grid.cfg.nx_tot();

    auto du = inc.du;       auto s_u = state.u;
    auto dv = inc.dv;       auto s_v = state.v;
    auto dw = inc.dw;       auto s_w = state.w;
    auto dt = inc.dtheta_p; auto s_t = state.theta_p;
    auto dp = inc.dpi_p;    auto s_p = state.pi_p;
    auto dq = inc.dqv;      auto s_q = state.qv;

    Kokkos::parallel_for(
        "iau.swap_u",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx + 1}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            const Real bg = du(e, k, j, i);
            du(e, k, j, i) = s_u(e, k, j, i) - bg;
            s_u(e, k, j, i) = bg;
        });

    Kokkos::parallel_for(
        "iau.swap_v",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, ny + 1, nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            const Real bg = dv(e, k, j, i);
            dv(e, k, j, i) = s_v(e, k, j, i) - bg;
            s_v(e, k, j, i) = bg;
        });

    Kokkos::parallel_for(
        "iau.swap_w",
        make_policy_4d({0, 0, 0, 0}, {ne, nz + 1, ny, nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            const Real bg = dw(e, k, j, i);
            dw(e, k, j, i) = (k > 0 && k < nz) ? (s_w(e, k, j, i) - bg) : Real(0.0);
            s_w(e, k, j, i) = bg;
        });

    Kokkos::parallel_for(
        "iau.swap_scalars",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            const Real bg_t = dt(e, k, j, i);
            const Real bg_p = dp(e, k, j, i);
            const Real bg_q = dq(e, k, j, i);
            dt(e, k, j, i) = s_t(e, k, j, i) - bg_t;
            dp(e, k, j, i) = s_p(e, k, j, i) - bg_p;
            dq(e, k, j, i) = s_q(e, k, j, i) - bg_q;
            s_t(e, k, j, i) = bg_t;
            s_p(e, k, j, i) = bg_p;
            s_q(e, k, j, i) = bg_q;
        });
    inc.stores_total_increment = true;
    inc.applied_steps = 0;
}

void apply_iau_step(const Grid& grid, const IAUIncrement& inc, State& state, int step_1based) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    double w_d = 1.0;
    if (step_1based >= 1) {
        w_d = iau_hann_weight(step_1based, inc.n_steps);
        if (!inc.stores_total_increment) w_d *= static_cast<double>(std::max(1, inc.n_steps));
    } else if (inc.stores_total_increment) {
        const int s = ++inc.applied_steps;
        w_d = iau_hann_weight(s, inc.n_steps);
    }
    const Real w = static_cast<Real>(w_d);
    if (w == Real(0.0)) return;

    auto du = inc.du;       auto u = state.u;
    auto dv = inc.dv;       auto v = state.v;
    auto dw = inc.dw;       auto wv = state.w;
    auto dt = inc.dtheta_p; auto t = state.theta_p;
    auto dp = inc.dpi_p;    auto p = state.pi_p;
    auto dq = inc.dqv;      auto q = state.qv;

    Kokkos::parallel_for(
        "iau.add_u",
        make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx + 1}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) { u(e, k, j, i) += w * du(e, k, j, i); });

    if (ny > 1) {
        Kokkos::parallel_for(
            "iau.add_v",
            make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny + 1, ng + nx}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) { v(e, k, j, i) += w * dv(e, k, j, i); });
    }

    Kokkos::parallel_for(
        "iau.add_w",
        make_policy_4d({0, 1, ng, ng}, {ne, nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) { wv(e, k, j, i) += w * dw(e, k, j, i); });

    Kokkos::parallel_for(
        "iau.add_scalars",
        make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            t(e, k, j, i) += w * dt(e, k, j, i);
            p(e, k, j, i) += w * dp(e, k, j, i);
            q(e, k, j, i) = Kokkos::max(Real(0.0), q(e, k, j, i) + w * dq(e, k, j, i));
        });
}

}  // namespace echo::da
