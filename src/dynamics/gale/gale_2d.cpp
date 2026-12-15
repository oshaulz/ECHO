#include "dynamics/gale/gale_2d.hpp"
#include "physics/microphysics/p3.hpp"
#include "physics/microphysics/p3_column.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace echo::gale {

namespace {

inline double dot_vec(int n, const double* a, const double* b) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline double norm2_vec(int n, const double* a) {
    return std::sqrt(dot_vec(n, a, a));
}

// Monotone Central (MC) slope limiter for TVD positivity-preserving FFSL
inline double mc_slope(double qm, double q0, double qp) {
    const double dl = q0 - qm;
    const double dr = qp - q0;
    if (dl * dr <= 0.0) return 0.0;
    const double dc = 0.5 * (qp - qm);
    const double sgn = (dc >= 0.0) ? 1.0 : -1.0;
    return sgn * std::min(std::abs(dc), 2.0 * std::min(std::abs(dl), std::abs(dr)));
}

// 1D periodic conservative mass-consistent FFSL sweep along x for a single vertical level.
//   rho[i]   : density (updated conservatively in place)
//   dz[i]    : cell thickness (static metric weight)
//   u_f[i]   : face velocity at face i+1/2 (between cell i and (i+1)%nx)
//   scalars  : list of scalar pointers q[i] advected consistently with the exact same mass fluxes
//   nonneg   : whether each scalar requires strict positivity (guaranteed by monotone MC flux)
void ffsl_sweep_x_periodic(int nx, double dx, double dt,
                           const double* dz, const double* u_f,
                           std::vector<double>& rho,
                           const std::vector<double*>& scalars,
                           const std::vector<bool>& is_nonneg) {
    const int ns = static_cast<int>(scalars.size());
    std::vector<double> m_old(static_cast<size_t>(nx));
    std::vector<double> rho_slope(static_cast<size_t>(nx));
    std::vector<std::vector<double>> q_old(static_cast<size_t>(ns), std::vector<double>(static_cast<size_t>(nx)));
    std::vector<std::vector<double>> q_slope(static_cast<size_t>(ns), std::vector<double>(static_cast<size_t>(nx)));

    for (int i = 0; i < nx; ++i) {
        m_old[static_cast<size_t>(i)] = rho[static_cast<size_t>(i)] * dz[static_cast<size_t>(i)];
    }
    for (int i = 0; i < nx; ++i) {
        const int im = (i - 1 + nx) % nx;
        const int ip = (i + 1) % nx;
        rho_slope[static_cast<size_t>(i)] = mc_slope(m_old[static_cast<size_t>(im)],
                                                     m_old[static_cast<size_t>(i)],
                                                     m_old[static_cast<size_t>(ip)]);
    }
    for (int s = 0; s < ns; ++s) {
        for (int i = 0; i < nx; ++i) {
            q_old[static_cast<size_t>(s)][static_cast<size_t>(i)] = scalars[static_cast<size_t>(s)][i];
        }
        for (int i = 0; i < nx; ++i) {
            const int im = (i - 1 + nx) % nx;
            const int ip = (i + 1) % nx;
            q_slope[static_cast<size_t>(s)][static_cast<size_t>(i)] =
                mc_slope(q_old[static_cast<size_t>(s)][static_cast<size_t>(im)],
                         q_old[static_cast<size_t>(s)][static_cast<size_t>(i)],
                         q_old[static_cast<size_t>(s)][static_cast<size_t>(ip)]);
        }
    }

    // Face fluxes F_rho[i] and F_q[s][i] across face i+1/2 (integrated over dt, divided by dx)
    std::vector<double> f_rho(static_cast<size_t>(nx), 0.0);
    std::vector<std::vector<double>> f_q(static_cast<size_t>(ns), std::vector<double>(static_cast<size_t>(nx), 0.0));

    for (int i = 0; i < nx; ++i) {
        const double cfl = u_f[i] * dt / dx;
        if (cfl == 0.0) continue;

        if (cfl > 0.0) {
            const int k_int = static_cast<int>(std::floor(cfl));
            const double alpha = cfl - static_cast<double>(k_int);

            double fm = 0.0;
            for (int m = 0; m < k_int; ++m) {
                const int j = ((i - m) % nx + nx) % nx;
                const double dm = m_old[static_cast<size_t>(j)];
                fm += dm;
                for (int s = 0; s < ns; ++s) {
                    f_q[static_cast<size_t>(s)][static_cast<size_t>(i)] +=
                        dm * q_old[static_cast<size_t>(s)][static_cast<size_t>(j)];
                }
            }
            if (alpha > 0.0) {
                const int jf = ((i - k_int) % nx + nx) % nx;
                const double mf = std::max(0.0, m_old[static_cast<size_t>(jf)] +
                                                    0.5 * (1.0 - alpha) * rho_slope[static_cast<size_t>(jf)]);
                const double dm = alpha * mf;
                fm += dm;
                for (int s = 0; s < ns; ++s) {
                    double qf = q_old[static_cast<size_t>(s)][static_cast<size_t>(jf)] +
                                0.5 * (1.0 - alpha) * q_slope[static_cast<size_t>(s)][static_cast<size_t>(jf)];
                    if (is_nonneg[static_cast<size_t>(s)]) qf = std::max(0.0, qf);
                    f_q[static_cast<size_t>(s)][static_cast<size_t>(i)] += dm * qf;
                }
            }
            f_rho[static_cast<size_t>(i)] = fm;
        } else {
            const double acfl = -cfl;
            const int k_int = static_cast<int>(std::floor(acfl));
            const double alpha = acfl - static_cast<double>(k_int);

            double fm = 0.0;
            for (int m = 0; m < k_int; ++m) {
                const int j = (i + 1 + m) % nx;
                const double dm = m_old[static_cast<size_t>(j)];
                fm -= dm;
                for (int s = 0; s < ns; ++s) {
                    f_q[static_cast<size_t>(s)][static_cast<size_t>(i)] -=
                        dm * q_old[static_cast<size_t>(s)][static_cast<size_t>(j)];
                }
            }
            if (alpha > 0.0) {
                const int jf = (i + 1 + k_int) % nx;
                const double mf = std::max(0.0, m_old[static_cast<size_t>(jf)] -
                                                    0.5 * (1.0 - alpha) * rho_slope[static_cast<size_t>(jf)]);
                const double dm = alpha * mf;
                fm -= dm;
                for (int s = 0; s < ns; ++s) {
                    double qf = q_old[static_cast<size_t>(s)][static_cast<size_t>(jf)] -
                                0.5 * (1.0 - alpha) * q_slope[static_cast<size_t>(s)][static_cast<size_t>(jf)];
                    if (is_nonneg[static_cast<size_t>(s)]) qf = std::max(0.0, qf);
                    f_q[static_cast<size_t>(s)][static_cast<size_t>(i)] -= dm * qf;
                }
            }
            f_rho[static_cast<size_t>(i)] = fm;
        }
    }

    // Conservative flux-form update (exact telescoping sum!)
    for (int i = 0; i < nx; ++i) {
        const int im = (i - 1 + nx) % nx;
        const double m_new = m_old[static_cast<size_t>(i)] -
                             (f_rho[static_cast<size_t>(i)] - f_rho[static_cast<size_t>(im)]);
        const double m_safe = std::max(1.0e-12 * dz[static_cast<size_t>(i)], m_new);
        rho[static_cast<size_t>(i)] = m_safe / dz[static_cast<size_t>(i)];

        for (int s = 0; s < ns; ++s) {
            const double mq_old = m_old[static_cast<size_t>(i)] * q_old[static_cast<size_t>(s)][static_cast<size_t>(i)];
            const double mq_new = mq_old - (f_q[static_cast<size_t>(s)][static_cast<size_t>(i)] -
                                            f_q[static_cast<size_t>(s)][static_cast<size_t>(im)]);
            double q_new = mq_new / m_safe;
            if (is_nonneg[static_cast<size_t>(s)]) q_new = std::max(0.0, q_new);
            scalars[static_cast<size_t>(s)][i] = q_new;
        }
    }
}

// 1D bounded conservative mass-consistent FFSL sweep along z for a single column.
//   omega[0..nz] : contravariant vertical velocity (omega[0] = omega[nz] = 0 identically)
//   dz[0..nz-1]  : non-uniform physical cell thickness [m]
void ffsl_sweep_z_bounded(int nz, double dt,
                          const double* dz, const double* omega,
                          double* rho,
                          const std::vector<double*>& scalars,
                          const std::vector<bool>& is_nonneg) {
    const int ns = static_cast<int>(scalars.size());
    std::vector<double> rho_old(static_cast<size_t>(nz));
    std::vector<double> rho_slope(static_cast<size_t>(nz), 0.0);
    std::vector<std::vector<double>> q_old(static_cast<size_t>(ns), std::vector<double>(static_cast<size_t>(nz)));
    std::vector<std::vector<double>> q_slope(static_cast<size_t>(ns), std::vector<double>(static_cast<size_t>(nz), 0.0));

    for (int k = 0; k < nz; ++k) rho_old[static_cast<size_t>(k)] = rho[k];
    for (int k = 1; k < nz - 1; ++k) {
        rho_slope[static_cast<size_t>(k)] = mc_slope(rho_old[static_cast<size_t>(k - 1)],
                                                     rho_old[static_cast<size_t>(k)],
                                                     rho_old[static_cast<size_t>(k + 1)]);
    }
    for (int s = 0; s < ns; ++s) {
        for (int k = 0; k < nz; ++k) q_old[static_cast<size_t>(s)][static_cast<size_t>(k)] = scalars[static_cast<size_t>(s)][k];
        for (int k = 1; k < nz - 1; ++k) {
            q_slope[static_cast<size_t>(s)][static_cast<size_t>(k)] =
                mc_slope(q_old[static_cast<size_t>(s)][static_cast<size_t>(k - 1)],
                         q_old[static_cast<size_t>(s)][static_cast<size_t>(k)],
                         q_old[static_cast<size_t>(s)][static_cast<size_t>(k + 1)]);
        }
    }

    // Face fluxes across half-level k (k = 0..nz; f[0] = f[nz] = 0)
    std::vector<double> f_rho(static_cast<size_t>(nz + 1), 0.0);
    std::vector<std::vector<double>> f_q(static_cast<size_t>(ns), std::vector<double>(static_cast<size_t>(nz + 1), 0.0));

    for (int k = 1; k < nz; ++k) {
        const double dv = omega[k] * dt;
        if (dv == 0.0) continue;

        if (dv > 0.0) {
            double rem = dv;
            int j = k - 1;
            double fm = 0.0;
            while (rem > dz[j] && j > 0) {
                const double dm = rho_old[static_cast<size_t>(j)] * dz[j];
                fm += dm;
                for (int s = 0; s < ns; ++s) {
                    f_q[static_cast<size_t>(s)][static_cast<size_t>(k)] +=
                        dm * q_old[static_cast<size_t>(s)][static_cast<size_t>(j)];
                }
                rem -= dz[j];
                --j;
            }
            const double alpha = std::min(1.0, rem / dz[j]);
            const double rf = std::max(0.0, rho_old[static_cast<size_t>(j)] +
                                                0.5 * (1.0 - alpha) * rho_slope[static_cast<size_t>(j)]);
            const double dm = alpha * dz[j] * rf;
            fm += dm;
            for (int s = 0; s < ns; ++s) {
                double qf = q_old[static_cast<size_t>(s)][static_cast<size_t>(j)] +
                            0.5 * (1.0 - alpha) * q_slope[static_cast<size_t>(s)][static_cast<size_t>(j)];
                if (is_nonneg[static_cast<size_t>(s)]) qf = std::max(0.0, qf);
                f_q[static_cast<size_t>(s)][static_cast<size_t>(k)] += dm * qf;
            }
            f_rho[static_cast<size_t>(k)] = fm;
        } else {
            double rem = -dv;
            int j = k;
            double fm = 0.0;
            while (rem > dz[j] && j < nz - 1) {
                const double dm = rho_old[static_cast<size_t>(j)] * dz[j];
                fm -= dm;
                for (int s = 0; s < ns; ++s) {
                    f_q[static_cast<size_t>(s)][static_cast<size_t>(k)] -=
                        dm * q_old[static_cast<size_t>(s)][static_cast<size_t>(j)];
                }
                rem -= dz[j];
                ++j;
            }
            const double alpha = std::min(1.0, rem / dz[j]);
            const double rf = std::max(0.0, rho_old[static_cast<size_t>(j)] -
                                                0.5 * (1.0 - alpha) * rho_slope[static_cast<size_t>(j)]);
            const double dm = alpha * dz[j] * rf;
            fm -= dm;
            for (int s = 0; s < ns; ++s) {
                double qf = q_old[static_cast<size_t>(s)][static_cast<size_t>(j)] -
                            0.5 * (1.0 - alpha) * q_slope[static_cast<size_t>(s)][static_cast<size_t>(j)];
                if (is_nonneg[static_cast<size_t>(s)]) qf = std::max(0.0, qf);
                f_q[static_cast<size_t>(s)][static_cast<size_t>(k)] -= dm * qf;
            }
            f_rho[static_cast<size_t>(k)] = fm;
        }
    }

    for (int k = 0; k < nz; ++k) {
        const double m_old_k = rho_old[static_cast<size_t>(k)] * dz[k];
        const double m_new_k = m_old_k - (f_rho[static_cast<size_t>(k + 1)] - f_rho[static_cast<size_t>(k)]);
        const double m_safe  = std::max(1.0e-12 * dz[k], m_new_k);
        rho[k] = m_safe / dz[k];

        for (int s = 0; s < ns; ++s) {
            const double mq_old = m_old_k * q_old[static_cast<size_t>(s)][static_cast<size_t>(k)];
            const double mq_new = mq_old - (f_q[static_cast<size_t>(s)][static_cast<size_t>(k + 1)] -
                                            f_q[static_cast<size_t>(s)][static_cast<size_t>(k)]);
            double q_new = mq_new / m_safe;
            if (is_nonneg[static_cast<size_t>(s)]) q_new = std::max(0.0, q_new);
            scalars[static_cast<size_t>(s)][k] = q_new;
        }
    }
}

// Column accessor binding Gale2DState column i directly to ECHO's shared ECHO_INLINE step_p3_column
struct Gale2DP3Column {
    int nz;
    int col_offset;
    int w_offset;
    int col_i;
    Real land_f;

    Real* v_thp;
    const double* v_pip;
    const double* v_w;
    Real* v_qv;
    Real* v_qc;
    Real* v_nc;
    Real* v_qr;
    Real* v_nr;
    Real* v_qi;
    Real* v_qir;
    Real* v_bir;
    Real* v_ni;
    Real* v_pr_rain;
    Real* v_pr_ice;

    const double* v_th_bar;
    const double* v_pi_bar;
    const double* v_rho;
    const double* v_dz_s;

    ECHO_INLINE Real& thp(int k) { return v_thp[k]; }
    ECHO_INLINE Real  pip(int k) const { return static_cast<Real>(v_pip[col_offset + k]); }
    ECHO_INLINE Real  w_half(int k) const { return static_cast<Real>(v_w[w_offset + k]); }

    ECHO_INLINE Real& qv(int k)  { return v_qv[col_offset + k]; }
    ECHO_INLINE Real& qc(int k)  { return v_qc[col_offset + k]; }
    ECHO_INLINE Real& nc(int k)  { return v_nc[col_offset + k]; }
    ECHO_INLINE Real& qr(int k)  { return v_qr[col_offset + k]; }
    ECHO_INLINE Real& nr(int k)  { return v_nr[col_offset + k]; }
    ECHO_INLINE Real& qi(int k)  { return v_qi[col_offset + k]; }
    ECHO_INLINE Real& qir(int k) { return v_qir[col_offset + k]; }
    ECHO_INLINE Real& bir(int k) { return v_bir[col_offset + k]; }
    ECHO_INLINE Real& ni(int k)  { return v_ni[col_offset + k]; }

    ECHO_INLINE Real th_bar(int k) const  { return static_cast<Real>(v_th_bar[col_offset + k]); }
    ECHO_INLINE Real pi_bar(int k) const  { return static_cast<Real>(v_pi_bar[col_offset + k]); }
    ECHO_INLINE Real rho_bar(int k) const { return static_cast<Real>(v_rho[col_offset + k]); }
    ECHO_INLINE Real dz_s(int k) const    { return static_cast<Real>(v_dz_s[col_offset + k]); }

    ECHO_INLINE Real land_frac() const { return land_f; }
    ECHO_INLINE void add_precip_rain(Real dmm) { v_pr_rain[col_i] += dmm; }
    ECHO_INLINE void add_precip_ice(Real dmm)  { v_pr_ice[col_i]  += dmm; }
};

}  // namespace

// =============================================================================
// Gale2DHelmholtz Implementation
// =============================================================================
void Gale2DHelmholtz::init_isa_mountain(int nx_in, int nz_in, double dx_in, double z_top,
                                        double dt_in, double s1,
                                        const std::vector<double>& h_topo,
                                        const GaleSettings& cfg_in) {
    std::vector<double> zh, zs, dz;
    VerticalEigenspace flat_eig;
    flat_eig.build_isa_1976(nz_in, z_top, cfg_in.alpha_si, dt_in, &zh, &zs, &dz);

    const double inv_sinh1 = 1.0 / std::sinh(z_top / s1);
    std::vector<double> z_2d(static_cast<size_t>(nx_in) * static_cast<size_t>(nz_in));
    std::vector<double> dz_2d(static_cast<size_t>(nx_in) * static_cast<size_t>(nz_in));
    std::vector<double> vp_2d(static_cast<size_t>(nx_in) * static_cast<size_t>(nz_in));
    std::vector<double> cs2_2d(static_cast<size_t>(nx_in) * static_cast<size_t>(nz_in));
    std::vector<double> vp_v(static_cast<size_t>(nx_in) * static_cast<size_t>(std::max(1, nz_in - 1)));
    std::vector<double> dw_v(static_cast<size_t>(nx_in) * static_cast<size_t>(std::max(1, nz_in - 1)));

    std::vector<double> zh_col(static_cast<size_t>(nz_in + 1));
    for (int i = 0; i < nx_in; ++i) {
        const double hi = h_topo[static_cast<size_t>(i)];
        for (int k = 0; k <= nz_in; ++k) {
            zh_col[static_cast<size_t>(k)] =
                zh[static_cast<size_t>(k)] + hi * std::sinh((z_top - zh[static_cast<size_t>(k)]) / s1) * inv_sinh1;
        }
        for (int k = 0; k < nz_in; ++k) {
            const double zk  = 0.5 * (zh_col[static_cast<size_t>(k)] + zh_col[static_cast<size_t>(k + 1)]);
            const double dzk = zh_col[static_cast<size_t>(k + 1)] - zh_col[static_cast<size_t>(k)];
            const size_t idx = static_cast<size_t>(i) * nz_in + k;
            z_2d[idx]  = zk;
            dz_2d[idx] = dzk;
            double dw_dummy = 1.0;
            eval_isa_1976_props(zk, z_top, cfg_in.alpha_si, dt_in, vp_2d[idx], cs2_2d[idx], dw_dummy);
        }
        for (int k = 0; k < nz_in - 1; ++k) {
            const double zm = 0.5 * (z_2d[static_cast<size_t>(i) * nz_in + k] +
                                     z_2d[static_cast<size_t>(i) * nz_in + k + 1]);
            const size_t vidx = static_cast<size_t>(i) * (nz_in - 1) + k;
            double cs2_dummy = 0.0;
            eval_isa_1976_props(zm, z_top, cfg_in.alpha_si, dt_in, vp_v[vidx], cs2_dummy, dw_v[vidx]);
        }
    }

    // Flat reference profiles for VerticalEigenspace
    std::vector<double> flat_vp(static_cast<size_t>(nz_in));
    std::vector<double> flat_cs2(static_cast<size_t>(nz_in));
    std::vector<double> flat_wv(static_cast<size_t>(std::max(0, nz_in - 1)));
    for (int k = 0; k < nz_in; ++k) {
        double dw_dummy = 1.0;
        eval_isa_1976_props(zs[static_cast<size_t>(k)], z_top, cfg_in.alpha_si, dt_in,
                            flat_vp[static_cast<size_t>(k)], flat_cs2[static_cast<size_t>(k)], dw_dummy);
    }
    for (int k = 0; k < nz_in - 1; ++k) {
        const double zm  = 0.5 * (zs[static_cast<size_t>(k)] + zs[static_cast<size_t>(k + 1)]);
        const double dzm = zs[static_cast<size_t>(k + 1)] - zs[static_cast<size_t>(k)];
        double vpm = 0.0, cs2m = 0.0, dwm = 1.0;
        eval_isa_1976_props(zm, z_top, cfg_in.alpha_si, dt_in, vpm, cs2m, dwm);
        flat_wv[static_cast<size_t>(k)] = vpm / (dwm * dzm);
    }

    init_from_2d_ref(nx_in, nz_in, dx_in, dt_in,
                     z_2d, dz_2d, vp_2d, cs2_2d, vp_v, dw_v,
                     dz, flat_vp, flat_cs2, flat_wv, cfg_in);
}

void Gale2DHelmholtz::init_from_2d_ref(int nx_in, int nz_in, double dx_in, double dt_in,
                                       const std::vector<double>& z_s_in,
                                       const std::vector<double>& dz_s_in,
                                       const std::vector<double>& varpi_in,
                                       const std::vector<double>& cs2_in,
                                       const std::vector<double>& varpi_v_in,
                                       const std::vector<double>& Dw_v_in,
                                       const std::vector<double>& flat_dz,
                                       const std::vector<double>& flat_varpi,
                                       const std::vector<double>& flat_cs2,
                                       const std::vector<double>& flat_wv_face,
                                       const GaleSettings& cfg_in) {
    nx = nx_in;
    nz = nz_in;
    dx = dx_in;
    dt = dt_in;
    settings = cfg_in;
    cheb_lmin = cfg_in.cheb_lmin;
    cheb_lmax = cfg_in.cheb_lmax;

    eig.build(nz, settings.alpha_si, dt, flat_dz, flat_varpi, flat_cs2, flat_wv_face);
    m_split = std::min(nz, std::max(1, settings.n_fast_modes));

    const size_t n2d = static_cast<size_t>(nx) * static_cast<size_t>(nz);
    const size_t nv  = static_cast<size_t>(nx) * static_cast<size_t>(std::max(1, nz - 1));
    const double adt2 = (settings.alpha_si * dt) * (settings.alpha_si * dt);

    z_s = z_s_in;
    dz_s = dz_s_in;
    inv_dz_c.assign(n2d, 0.0);
    wm.assign(n2d, 0.0);
    wv.assign(nv, 0.0);
    wv_g2.assign(nv, 0.0);
    zx_xf.assign(n2d, 0.0);
    wxf.assign(n2d, 0.0);

    for (int i = 0; i < nx; ++i) {
        const int ip = (i + 1) % nx;
        for (int k = 0; k < nz; ++k) {
            const size_t idx  = static_cast<size_t>(i) * nz + k;
            const size_t idxp = static_cast<size_t>(ip) * nz + k;
            wm[idx] = dz_s[idx] * varpi_in[idx] / (adt2 * cs2_in[idx]);

            if (k == 0) {
                inv_dz_c[idx] = 1.0 / (z_s[static_cast<size_t>(i) * nz + 1] - z_s[idx]);
            } else if (k == nz - 1) {
                inv_dz_c[idx] = 1.0 / (z_s[idx] - z_s[static_cast<size_t>(i) * nz + (nz - 2)]);
            } else {
                inv_dz_c[idx] = 1.0 / (z_s[static_cast<size_t>(i) * nz + (k + 1)] -
                                       z_s[static_cast<size_t>(i) * nz + (k - 1)]);
            }

            const double dz_f = 0.5 * (dz_s[idx] + dz_s[idxp]);
            const double vp_f = 0.5 * (varpi_in[idx] + varpi_in[idxp]);
            zx_xf[idx] = (z_s[idxp] - z_s[idx]) / dx;
            wxf[idx]   = dz_f * vp_f;
        }
    }

    // Vertical face stiffness wv and |G|^2-augmented stiffness wv_g2 (for on-the-fly L_S)
    for (int i = 0; i < nx; ++i) {
        const int im = (i - 1 + nx) % nx;
        for (int k = 0; k < nz - 1; ++k) {
            const size_t idx0 = static_cast<size_t>(i) * nz + k;
            const size_t idx1 = idx0 + 1;
            const size_t im0  = static_cast<size_t>(im) * nz + k;
            const size_t im1  = im0 + 1;
            const size_t vidx = static_cast<size_t>(i) * (nz - 1) + k;

            const double dzm = z_s[idx1] - z_s[idx0];
            const double gx0 = 0.5 * (zx_xf[idx0] + zx_xf[im0]);
            const double gx1 = 0.5 * (zx_xf[idx1] + zx_xf[im1]);
            const double gx2_m = 0.5 * (gx0 * gx0 + gx1 * gx1);

            wv[vidx]    = varpi_v_in[vidx] / (Dw_v_in[vidx] * dzm);
            wv_g2[vidx] = varpi_v_in[vidx] * (1.0 / Dw_v_in[vidx] + gx2_m) / dzm;
        }
    }
}

void Gale2DHelmholtz::apply_grad_z(const double* u, double* gz) const {
    for (int i = 0; i < nx; ++i) {
        const int base = i * nz;
        gz[base] = (u[base + 1] - u[base]) * inv_dz_c[static_cast<size_t>(base)];
        for (int k = 1; k < nz - 1; ++k) {
            gz[base + k] = (u[base + k + 1] - u[base + k - 1]) * inv_dz_c[static_cast<size_t>(base + k)];
        }
        gz[base + nz - 1] = (u[base + nz - 1] - u[base + nz - 2]) * inv_dz_c[static_cast<size_t>(base + nz - 1)];
    }
}

void Gale2DHelmholtz::apply_grad_z_adj(const double* f, double* out) const {
    for (int i = 0; i < nx; ++i) {
        const int base = i * nz;
        const double f0 = f[base] * inv_dz_c[static_cast<size_t>(base)];
        out[base + 1] += f0;
        out[base]     -= f0;
        for (int k = 1; k < nz - 1; ++k) {
            const double fk = f[base + k] * inv_dz_c[static_cast<size_t>(base + k)];
            out[base + k + 1] += fk;
            out[base + k - 1] -= fk;
        }
        const double fl = f[base + nz - 1] * inv_dz_c[static_cast<size_t>(base + nz - 1)];
        out[base + nz - 1] += fl;
        out[base + nz - 2] -= fl;
    }
}

void Gale2DHelmholtz::apply_H(const double* u, double* out) const {
    const size_t n2d = static_cast<size_t>(nx) * static_cast<size_t>(nz);
    std::vector<double> gz(n2d, 0.0);
    std::vector<double> fx(n2d, 0.0);
    std::vector<double> zf(n2d, 0.0);

    // 1. Mass diagonal + vertical elliptic term
    for (int i = 0; i < nx; ++i) {
        const int base = i * nz;
        for (int k = 0; k < nz; ++k) {
            out[base + k] = wm[static_cast<size_t>(base + k)] * u[base + k];
        }
        const int vbase = i * (nz - 1);
        for (int k = 0; k < nz - 1; ++k) {
            const double fv = wv[static_cast<size_t>(vbase + k)] * (u[base + k + 1] - u[base + k]);
            out[base + k + 1] += fv;
            out[base + k]     -= fv;
        }
    }

    // 2. Exact-adjoint horizontal + SLEVE non-orthogonal cross-term
    apply_grad_z(u, gz.data());
    const double inv_dx = 1.0 / dx;
    for (int i = 0; i < nx; ++i) {
        const int ip = (i + 1) % nx;
        const int base  = i * nz;
        const int basep = ip * nz;
        for (int k = 0; k < nz; ++k) {
            const size_t idx = static_cast<size_t>(base + k);
            const double du_dx = (u[basep + k] - u[base + k]) * inv_dx -
                                 zx_xf[idx] * 0.5 * (gz[static_cast<size_t>(base + k)] + gz[static_cast<size_t>(basep + k)]);
            fx[idx] = wxf[idx] * du_dx;
        }
    }

    for (int i = 0; i < nx; ++i) {
        const int im = (i - 1 + nx) % nx;
        const int base  = i * nz;
        const int basem = im * nz;
        for (int k = 0; k < nz; ++k) {
            const size_t idx  = static_cast<size_t>(base + k);
            const size_t idxm = static_cast<size_t>(basem + k);
            out[base + k] += (fx[idxm] - fx[idx]) * inv_dx;
            zf[idx] = -0.5 * (zx_xf[idx] * fx[idx] + zx_xf[idxm] * fx[idxm]);
        }
    }
    apply_grad_z_adj(zf.data(), out);
}

void Gale2DHelmholtz::apply_weak_div(const double* fx, const double* fz, double* out) const {
    const size_t n2d = static_cast<size_t>(nx) * static_cast<size_t>(nz);
    std::vector<double> zf(n2d, 0.0);
    const double inv_dx = 1.0 / dx;

    for (int i = 0; i < nx; ++i) {
        const int im = (i - 1 + nx) % nx;
        const int base  = i * nz;
        const int basem = im * nz;
        for (int k = 0; k < nz; ++k) {
            const size_t idx  = static_cast<size_t>(base + k);
            const size_t idxm = static_cast<size_t>(basem + k);
            out[base + k] = (fx[idx] - fx[idxm]) * inv_dx;
            zf[idx] = 0.5 * (zx_xf[idx] * fx[idx] + zx_xf[idxm] * fx[idxm]);
        }
        const int vbase = i * (nz - 1);
        for (int k = 0; k < nz - 1; ++k) {
            const double fvk = fz[vbase + k];
            out[base + k]     += fvk;
            out[base + k + 1] -= fvk;
        }
    }
    apply_grad_z_adj(zf.data(), out);
}

void Gale2DHelmholtz::apply_P_inv(const double* v, double* out, bool fp16_local) const {
    const size_t n2d = static_cast<size_t>(nx) * static_cast<size_t>(nz);
    std::vector<double> W(n2d, 0.0);
    std::vector<double> r_hat(n2d, 0.0);  // mode-major [m * nx + i] for contiguous 1D horizontal solves!
    std::vector<double> u_hat(n2d, 0.0);

    // Step 1: On-the-fly |G|^2-augmented forward congruence W = L_F * L_S^{-1} * v (zero L_S storage!)
    const double* lfd = eig.LF_diag.data();
    const double* lfs = (nz > 1) ? eig.LF_sub.data() : nullptr;
    for (int i = 0; i < nx; ++i) {
        const double* m_col = wm.data() + static_cast<size_t>(i) * nz;
        const double* c_col = (nz > 1) ? (wv_g2.data() + static_cast<size_t>(i) * (nz - 1)) : nullptr;
        apply_LF_LS_inv_col(nz, m_col, c_col, lfd, lfs,
                            v + static_cast<size_t>(i) * nz,
                            W.data() + static_cast<size_t>(i) * nz);
    }

    // Step 2: Forward vertical normal-mode projection r_hat(m, i) = sum_k W(i, k) * Ez(k, m)
    const double* Ez = eig.Ez.data();
    for (int i = 0; i < nx; ++i) {
        const double* wi = W.data() + static_cast<size_t>(i) * nz;
        for (int m = 0; m < nz; ++m) {
            double acc = 0.0;
            for (int k = 0; k < nz; ++k) {
                acc += wi[k] * Ez[static_cast<size_t>(k) * nz + m];
            }
            r_hat[static_cast<size_t>(m) * nx + i] = acc;
        }
    }

    // Optional per-mode scaled IEEE-754 FP16 materialization for local modes m >= m_split
    if (fp16_local) {
        for (int m = m_split; m < nz; ++m) {
            double* rm = r_hat.data() + static_cast<size_t>(m) * nx;
            double sc = 0.0;
            for (int i = 0; i < nx; ++i) sc = std::max(sc, std::abs(rm[i]));
            if (sc > 0.0) {
                const double inv_sc = 1.0 / sc;
                for (int i = 0; i < nx; ++i) {
                    const Float16 h(static_cast<float>(rm[i] * inv_sc));
                    rm[i] = static_cast<double>(static_cast<float>(h)) * sc;
                }
            }
        }
    }

    // Step 3A: Exact O(nx) cyclic tridiagonal solve on global fast modes m = 0 .. m_split - 1
    std::vector<double> buf1(static_cast<size_t>(nx));
    std::vector<double> buf2(static_cast<size_t>(nx));
    std::vector<double> buf3(static_cast<size_t>(nx));
    for (int m = 0; m < m_split; ++m) {
        solve_1d_yukawa_periodic(nx, eig.kappa2[static_cast<size_t>(m)], dx,
                                 r_hat.data() + static_cast<size_t>(m) * nx,
                                 u_hat.data() + static_cast<size_t>(m) * nx,
                                 buf1.data(), buf2.data(), buf3.data());
    }

    // Step 3B: Optimal fixed-sweep Chebyshev on strictly local modes m = m_split .. nz - 1
    for (int m = m_split; m < nz; ++m) {
        cheb_local_1d_periodic(nx, eig.kappa2[static_cast<size_t>(m)], dx,
                               settings.cheb_local_sweeps,
                               r_hat.data() + static_cast<size_t>(m) * nx,
                               u_hat.data() + static_cast<size_t>(m) * nx,
                               buf1.data(), buf2.data());
    }

    // Step 4: Inverse vertical projection U(i, k) = sum_m Ez(k, m) * u_hat(m, i)
    //         followed immediately by on-the-fly backward congruence out = L_S^{-T} * L_F^T * U
    double u_col[MAX_NZ];
    for (int i = 0; i < nx; ++i) {
        for (int k = 0; k < nz; ++k) {
            double acc = 0.0;
            const double* ez_row = Ez + static_cast<size_t>(k) * nz;
            for (int m = 0; m < nz; ++m) {
                acc += ez_row[m] * u_hat[static_cast<size_t>(m) * nx + i];
            }
            u_col[k] = acc;
        }
        const double* m_col = wm.data() + static_cast<size_t>(i) * nz;
        const double* c_col = (nz > 1) ? (wv_g2.data() + static_cast<size_t>(i) * (nz - 1)) : nullptr;
        apply_LS_invT_LFT_col(nz, m_col, c_col, lfd, lfs,
                              u_col, out + static_cast<size_t>(i) * nz);
    }
}

double Gale2DHelmholtz::solve_fused_chebyshev(const double* rhs, double* x_out,
                                              int n_iters,
                                              bool fp16_local,
                                              bool quantize_fp32_x,
                                              std::vector<double>* res_hist) const {
    const int n = nx * nz;
    if (n <= 0) return 0.0;
    const int iters = (n_iters > 0) ? n_iters : settings.cheb_outer_iters;
    const double n0 = norm2_vec(n, rhs);
    if (res_hist) {
        res_hist->clear();
        res_hist->push_back(1.0);
    }
    if (n0 == 0.0) {
        std::fill(x_out, x_out + n, 0.0);
        return 0.0;
    }

    const double d_c = 0.5 * (cheb_lmax + cheb_lmin);
    const double c_c = 0.5 * (cheb_lmax - cheb_lmin);

    std::vector<double> xk(static_cast<size_t>(n), 0.0);
    std::vector<double> xkm1(static_cast<size_t>(n), 0.0);
    std::vector<double> tmp(static_cast<size_t>(n), 0.0);
    std::vector<double> z(static_cast<size_t>(n), 0.0);

    // Iteration 1: x_1 = P^{-1} b / d_c (zero dot products, zero Allreduce)
    apply_P_inv(rhs, z.data(), fp16_local);
    for (int idx = 0; idx < n; ++idx) {
        double v = z[static_cast<size_t>(idx)] / d_c;
        if (quantize_fp32_x) v = static_cast<double>(static_cast<float>(v));
        xk[static_cast<size_t>(idx)] = v;
    }

    if (res_hist) {
        apply_H(xk.data(), tmp.data());
        for (int idx = 0; idx < n; ++idx) tmp[static_cast<size_t>(idx)] = rhs[idx] - tmp[static_cast<size_t>(idx)];
        res_hist->push_back(norm2_vec(n, tmp.data()) / n0);
    }

    // Iterations 2..iters: 3-term static Chebyshev recurrence overwriting x_{k-1}
    double w_c = 0.0;
    for (int sw = 1; sw < iters; ++sw) {
        apply_H(xk.data(), tmp.data());
        for (int idx = 0; idx < n; ++idx) tmp[static_cast<size_t>(idx)] = rhs[idx] - tmp[static_cast<size_t>(idx)];
        apply_P_inv(tmp.data(), z.data(), fp16_local);

        if (sw == 1) {
            w_c = 1.0 / (d_c - 0.5 * c_c * c_c / d_c);
        } else {
            w_c = 1.0 / (d_c - 0.25 * c_c * c_c * w_c);
        }
        const double mom = d_c * w_c - 1.0;

        for (int idx = 0; idx < n; ++idx) {
            const double cur  = xk[static_cast<size_t>(idx)];
            const double prev = xkm1[static_cast<size_t>(idx)];
            double nxt = cur + w_c * z[static_cast<size_t>(idx)] + mom * (cur - prev);
            if (quantize_fp32_x) nxt = static_cast<double>(static_cast<float>(nxt));
            xkm1[static_cast<size_t>(idx)] = cur;
            xk[static_cast<size_t>(idx)]   = nxt;
        }

        if (res_hist) {
            apply_H(xk.data(), tmp.data());
            for (int idx = 0; idx < n; ++idx) tmp[static_cast<size_t>(idx)] = rhs[idx] - tmp[static_cast<size_t>(idx)];
            res_hist->push_back(norm2_vec(n, tmp.data()) / n0);
        }
    }

    std::copy(xk.begin(), xk.end(), x_out);
    apply_H(x_out, tmp.data());
    for (int idx = 0; idx < n; ++idx) tmp[static_cast<size_t>(idx)] = rhs[idx] - tmp[static_cast<size_t>(idx)];
    return norm2_vec(n, tmp.data()) / n0;
}

double Gale2DHelmholtz::solve_pcg_fp64(const double* rhs, double* x_out,
                                       int max_iters, double rel_tol,
                                       bool fp16_local,
                                       std::vector<double>* res_hist) const {
    const int n = nx * nz;
    if (n <= 0) return 0.0;
    const double n0 = norm2_vec(n, rhs);
    if (res_hist) {
        res_hist->clear();
        res_hist->push_back(1.0);
    }
    std::fill(x_out, x_out + n, 0.0);
    if (n0 == 0.0) return 0.0;

    std::vector<double> r(rhs, rhs + n);
    std::vector<double> z(static_cast<size_t>(n), 0.0);
    std::vector<double> p(static_cast<size_t>(n), 0.0);
    std::vector<double> q(static_cast<size_t>(n), 0.0);

    apply_P_inv(r.data(), z.data(), fp16_local);
    p = z;
    double rz = dot_vec(n, r.data(), z.data());
    double rel = 1.0;

    for (int it = 0; it < max_iters; ++it) {
        apply_H(p.data(), q.data());
        const double pq = dot_vec(n, p.data(), q.data());
        if (pq <= 0.0) break;
        const double alpha = rz / pq;
        for (int idx = 0; idx < n; ++idx) {
            x_out[idx] += alpha * p[static_cast<size_t>(idx)];
            r[static_cast<size_t>(idx)] -= alpha * q[static_cast<size_t>(idx)];
        }
        rel = norm2_vec(n, r.data()) / n0;
        if (res_hist) res_hist->push_back(rel);
        if (rel <= rel_tol) break;

        apply_P_inv(r.data(), z.data(), fp16_local);
        const double rz_new = dot_vec(n, r.data(), z.data());
        const double beta = rz_new / std::max(1.0e-300, rz);
        for (int idx = 0; idx < n; ++idx) {
            p[static_cast<size_t>(idx)] = z[static_cast<size_t>(idx)] + beta * p[static_cast<size_t>(idx)];
        }
        rz = rz_new;
    }

    // True residual check
    apply_H(x_out, q.data());
    for (int idx = 0; idx < n; ++idx) q[static_cast<size_t>(idx)] = rhs[idx] - q[static_cast<size_t>(idx)];
    return norm2_vec(n, q.data()) / n0;
}

void Gale2DHelmholtz::estimate_preconditioned_spectrum(double& lmin_out, double& lmax_out,
                                                       int lanczos_steps,
                                                       bool fp16_local) const {
    const int n = nx * nz;
    const int m = std::min(n, std::max(4, lanczos_steps));

    std::mt19937_64 rng(20261215ULL);
    std::normal_distribution<double> nd(0.0, 1.0);

    std::vector<std::vector<double>> Q;
    std::vector<std::vector<double>> HQ;
    Q.reserve(static_cast<size_t>(m + 1));
    HQ.reserve(static_cast<size_t>(m + 1));

    std::vector<double> q0(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) q0[static_cast<size_t>(i)] = nd(rng);
    std::vector<double> p0(static_cast<size_t>(n), 0.0);
    apply_H(q0.data(), p0.data());
    const double nrm0 = std::sqrt(std::max(1.0e-300, dot_vec(n, q0.data(), p0.data())));
    for (int i = 0; i < n; ++i) {
        q0[static_cast<size_t>(i)] /= nrm0;
        p0[static_cast<size_t>(i)] /= nrm0;
    }
    Q.push_back(std::move(q0));
    HQ.push_back(std::move(p0));

    std::vector<double> alphas;
    std::vector<double> betas;
    std::vector<double> z(static_cast<size_t>(n), 0.0);
    std::vector<double> w(static_cast<size_t>(n), 0.0);
    std::vector<double> hw(static_cast<size_t>(n), 0.0);

    for (int j = 0; j < m; ++j) {
        apply_P_inv(HQ[static_cast<size_t>(j)].data(), z.data(), fp16_local);
        const double aj = dot_vec(n, z.data(), HQ[static_cast<size_t>(j)].data());
        alphas.push_back(aj);

        for (int i = 0; i < n; ++i) {
            double val = z[static_cast<size_t>(i)] - aj * Q[static_cast<size_t>(j)][static_cast<size_t>(i)];
            if (j > 0) val -= betas[static_cast<size_t>(j - 1)] * Q[static_cast<size_t>(j - 1)][static_cast<size_t>(i)];
            w[static_cast<size_t>(i)] = val;
        }

        // Full H-inner-product reorthogonalization for bulletproof eigenvalue accuracy
        for (int prev = 0; prev <= j; ++prev) {
            const double c = dot_vec(n, w.data(), HQ[static_cast<size_t>(prev)].data());
            for (int i = 0; i < n; ++i) {
                w[static_cast<size_t>(i)] -= c * Q[static_cast<size_t>(prev)][static_cast<size_t>(i)];
            }
        }

        apply_H(w.data(), hw.data());
        const double bj = std::sqrt(std::max(0.0, dot_vec(n, w.data(), hw.data())));
        if (bj < 1.0e-12) break;
        betas.push_back(bj);

        std::vector<double> qn(static_cast<size_t>(n));
        std::vector<double> pn(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            qn[static_cast<size_t>(i)] = w[static_cast<size_t>(i)] / bj;
            pn[static_cast<size_t>(i)] = hw[static_cast<size_t>(i)] / bj;
        }
        Q.push_back(std::move(qn));
        HQ.push_back(std::move(pn));
    }

    const int k = static_cast<int>(alphas.size());
    std::vector<double> T(static_cast<size_t>(k) * static_cast<size_t>(k), 0.0);
    for (int i = 0; i < k; ++i) {
        T[static_cast<size_t>(i) * k + i] = alphas[static_cast<size_t>(i)];
        if (i + 1 < k) {
            T[static_cast<size_t>(i) * k + (i + 1)] = betas[static_cast<size_t>(i)];
            T[static_cast<size_t>(i + 1) * k + i]   = betas[static_cast<size_t>(i)];
        }
    }

    std::vector<double> evals, evecs;
    jacobi_symmetric_eigen(k, T, evals, evecs);
    lmin_out = *std::min_element(evals.begin(), evals.end());
    lmax_out = *std::max_element(evals.begin(), evals.end());
}

double Gale2DHelmholtz::symmetry_error() const {
    const int n = nx * nz;
    std::mt19937_64 rng(99ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> u(static_cast<size_t>(n)), v(static_cast<size_t>(n));
    std::vector<double> Hu(static_cast<size_t>(n)), Hv(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        u[static_cast<size_t>(i)] = nd(rng);
        v[static_cast<size_t>(i)] = nd(rng);
    }
    apply_H(u.data(), Hu.data());
    apply_H(v.data(), Hv.data());
    const double lhs = dot_vec(n, u.data(), Hv.data());
    const double rhs = dot_vec(n, Hu.data(), v.data());
    const double denom = std::max(1.0e-30, norm2_vec(n, u.data()) * norm2_vec(n, Hv.data()));
    return std::abs(lhs - rhs) / denom;
}

// =============================================================================
// Gale2DState Implementation
// =============================================================================
void Gale2DState::allocate(int nx_in, int nz_in) {
    nx = nx_in;
    nz = nz_in;
    const size_t n2d = static_cast<size_t>(nx) * static_cast<size_t>(nz);
    const size_t nw  = static_cast<size_t>(nx) * static_cast<size_t>(nz + 1);

    u.assign(n2d, 0.0);
    w.assign(nw, 0.0);
    thp.assign(n2d, 0.0);
    pip.assign(n2d, 0.0);
    rho.assign(n2d, 0.0);

    qv.assign(n2d, Real(0.0));
    qc.assign(n2d, Real(0.0));
    nc.assign(n2d, Real(0.0));
    qr.assign(n2d, Real(0.0));
    nr.assign(n2d, Real(0.0));
    qi.assign(n2d, Real(0.0));
    qir.assign(n2d, Real(0.0));
    bir.assign(n2d, Real(0.0));
    ni.assign(n2d, Real(0.0));

    precip_rain.assign(static_cast<size_t>(nx), Real(0.0));
    precip_ice.assign(static_cast<size_t>(nx), Real(0.0));
}

// =============================================================================
// Gale2DDycore Implementation
// =============================================================================
Gale2DDycore::Gale2DDycore(const Gale2DConfig& config) : cfg(config) {
    const int nx = cfg.nx;
    const int nz = cfg.nz;

    zeta_w.resize(static_cast<size_t>(nz + 1));
    zeta_s.resize(static_cast<size_t>(nz));
    dzeta_s.resize(static_cast<size_t>(nz));

    for (int k = 0; k <= nz; ++k) {
        const double s = static_cast<double>(k) / static_cast<double>(nz);
        zeta_w[static_cast<size_t>(k)] = cfg.use_gale_stretch
                                             ? (cfg.z_top * (0.45 * s + 0.55 * s * s))
                                             : (cfg.z_top * s);
    }
    for (int k = 0; k < nz; ++k) {
        zeta_s[static_cast<size_t>(k)]  = 0.5 * (zeta_w[static_cast<size_t>(k)] + zeta_w[static_cast<size_t>(k + 1)]);
        dzeta_s[static_cast<size_t>(k)] = zeta_w[static_cast<size_t>(k + 1)] - zeta_w[static_cast<size_t>(k)];
    }

    h_topo.assign(static_cast<size_t>(nx), 0.0);
    h_topo1.assign(static_cast<size_t>(nx), 0.0);
    h_topo2.assign(static_cast<size_t>(nx), 0.0);
    rebuild_geometry();
    init_reference_constant_N(300.0, 0.01, phys::p0);
}

void Gale2DDycore::set_terrain(const std::vector<double>& h_in) {
    h_topo = h_in;
    // 6-pass 1D periodic binomial filter decomposes h into smooth h1 and residual h2 (SLEVE)
    h_topo1 = h_topo;
    std::vector<double> tmp(static_cast<size_t>(cfg.nx), 0.0);
    for (int pass = 0; pass < 6; ++pass) {
        for (int i = 0; i < cfg.nx; ++i) {
            const int im = (i - 1 + cfg.nx) % cfg.nx;
            const int ip = (i + 1) % cfg.nx;
            tmp[static_cast<size_t>(i)] =
                0.5 * h_topo1[static_cast<size_t>(i)] +
                0.25 * (h_topo1[static_cast<size_t>(im)] + h_topo1[static_cast<size_t>(ip)]);
        }
        h_topo1.swap(tmp);
    }
    for (int i = 0; i < cfg.nx; ++i) {
        h_topo2[static_cast<size_t>(i)] = h_topo[static_cast<size_t>(i)] - h_topo1[static_cast<size_t>(i)];
    }
    rebuild_geometry();
}

void Gale2DDycore::rebuild_geometry() {
    const int nx = cfg.nx;
    const int nz = cfg.nz;
    const size_t n2d = static_cast<size_t>(nx) * static_cast<size_t>(nz);
    const size_t nw  = static_cast<size_t>(nx) * static_cast<size_t>(nz + 1);

    z_w.assign(nw, 0.0);
    z_s.assign(n2d, 0.0);
    dz_s.assign(n2d, 0.0);
    dz_w.assign(nw, 0.0);
    gx_w.assign(nw, 0.0);

    const double inv_sinh1 = 1.0 / std::sinh(cfg.z_top / cfg.sleve_s1);
    const double inv_sinh2 = 1.0 / std::sinh(cfg.z_top / cfg.sleve_s2);

    for (int i = 0; i < nx; ++i) {
        const double h1 = h_topo1[static_cast<size_t>(i)];
        const double h2 = h_topo2[static_cast<size_t>(i)];
        for (int k = 0; k <= nz; ++k) {
            const double zk = zeta_w[static_cast<size_t>(k)];
            const double b1 = std::sinh((cfg.z_top - zk) / cfg.sleve_s1) * inv_sinh1;
            const double b2 = std::sinh((cfg.z_top - zk) / cfg.sleve_s2) * inv_sinh2;
            z_w[static_cast<size_t>(i) * (nz + 1) + k] = zk + h1 * b1 + h2 * b2;
        }
        for (int k = 0; k < nz; ++k) {
            const double z0 = z_w[static_cast<size_t>(i) * (nz + 1) + k];
            const double z1 = z_w[static_cast<size_t>(i) * (nz + 1) + k + 1];
            z_s[static_cast<size_t>(i) * nz + k]  = 0.5 * (z0 + z1);
            dz_s[static_cast<size_t>(i) * nz + k] = z1 - z0;
        }
        dz_w[static_cast<size_t>(i) * (nz + 1)] = dz_s[static_cast<size_t>(i) * nz];
        for (int k = 1; k < nz; ++k) {
            dz_w[static_cast<size_t>(i) * (nz + 1) + k] =
                z_s[static_cast<size_t>(i) * nz + k] - z_s[static_cast<size_t>(i) * nz + k - 1];
        }
        dz_w[static_cast<size_t>(i) * (nz + 1) + nz] = dz_s[static_cast<size_t>(i) * nz + nz - 1];
    }

    for (int i = 0; i < nx; ++i) {
        const int im = (i - 1 + nx) % nx;
        const int ip = (i + 1) % nx;
        for (int k = 0; k <= nz; ++k) {
            gx_w[static_cast<size_t>(i) * (nz + 1) + k] =
                (z_w[static_cast<size_t>(ip) * (nz + 1) + k] - z_w[static_cast<size_t>(im) * (nz + 1) + k]) /
                (2.0 * cfg.dx);
        }
    }
}

void Gale2DDycore::init_reference_from_profile(const std::function<double(double)>& theta_prof,
                                               const std::function<double(double)>& qv_prof,
                                               double p_sfc) {
    const int nx = cfg.nx;
    const int nz = cfg.nz;
    const size_t n2d = static_cast<size_t>(nx) * static_cast<size_t>(nz);
    const size_t nv  = static_cast<size_t>(nx) * static_cast<size_t>(std::max(1, nz - 1));

    // Exact FP64 RK4 integration of d(pi)/dz = -g / (cp * theta_v(z))
    const double z_max = cfg.z_top + 1000.0;
    const int n_tab = 40000;
    const double dz_tab = z_max / static_cast<double>(n_tab);
    std::vector<double> pi_tab(static_cast<size_t>(n_tab + 1));
    pi_tab[0] = std::pow(p_sfc / phys::p0, phys::Rd_cp);

    auto eval_thv = [&](double z) {
        const double th = theta_prof(z);
        const double qv = qv_prof(z);
        return th * (1.0 + phys::rv_rd_m1 * qv);
    };
    for (int m = 0; m < n_tab; ++m) {
        const double z0 = static_cast<double>(m) * dz_tab;
        const double k1 = -phys::g / (phys::cp * eval_thv(z0));
        const double k2 = -phys::g / (phys::cp * eval_thv(z0 + 0.5 * dz_tab));
        const double k3 = -phys::g / (phys::cp * eval_thv(z0 + 0.5 * dz_tab));
        const double k4 = -phys::g / (phys::cp * eval_thv(z0 + dz_tab));
        pi_tab[static_cast<size_t>(m + 1)] = pi_tab[static_cast<size_t>(m)] +
                                             (dz_tab / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    auto interp_pi = [&](double z) {
        const double zc = std::max(0.0, std::min(z, z_max));
        const double fi = zc / dz_tab;
        const int idx = std::min(n_tab - 1, static_cast<int>(fi));
        const double fr = fi - static_cast<double>(idx);
        return (1.0 - fr) * pi_tab[static_cast<size_t>(idx)] + fr * pi_tab[static_cast<size_t>(idx + 1)];
    };

    theta_bar.assign(n2d, 0.0);
    thetav_bar.assign(n2d, 0.0);
    pi_bar.assign(n2d, 0.0);
    rho_bar.assign(n2d, 0.0);
    cs2_bar.assign(n2d, 0.0);
    qv_bar.assign(n2d, 0.0);
    dth_dz_s.assign(n2d, 0.0);
    N2_w.assign(nv, 0.0);
    ray_w.assign(nv, 0.0);
    Dw_w.assign(nv, 1.0);
    thv_w.assign(nv, 0.0);
    rhot_w.assign(nv, 0.0);

    const double adt = cfg.settings.alpha_si * cfg.dt;
    const double ray_z0 = cfg.z_top - cfg.rayleigh_depth;

    auto eval_ray = [&](double z) {
        if (cfg.rayleigh_depth <= 0.0 || z <= ray_z0) return 0.0;
        const double s = std::sin(0.5 * phys::pi_num * (z - ray_z0) / cfg.rayleigh_depth);
        return cfg.rayleigh_amp * s * s;
    };

    for (int i = 0; i < nx; ++i) {
        for (int k = 0; k < nz; ++k) {
            const size_t idx = static_cast<size_t>(i) * nz + k;
            const double z   = z_s[idx];
            const double th  = theta_prof(z);
            const double qv  = qv_prof(z);
            const double thv = th * (1.0 + phys::rv_rd_m1 * qv);
            const double pi  = interp_pi(z);
            const double rho = (phys::p0 / phys::Rd) * std::pow(pi, phys::cv_Rd) / thv;
            const double cs2 = phys::gamma * phys::Rd * thv * pi;

            theta_bar[idx]  = th;
            thetav_bar[idx] = thv;
            pi_bar[idx]     = pi;
            rho_bar[idx]    = rho;
            cs2_bar[idx]    = cs2;
            qv_bar[idx]     = qv;
        }
        for (int k = 0; k < nz; ++k) {
            const size_t idx = static_cast<size_t>(i) * nz + k;
            if (k == 0) {
                dth_dz_s[idx] = (theta_bar[idx + 1] - theta_bar[idx]) / (z_s[idx + 1] - z_s[idx]);
            } else if (k == nz - 1) {
                dth_dz_s[idx] = (theta_bar[idx] - theta_bar[idx - 1]) / (z_s[idx] - z_s[idx - 1]);
            } else {
                dth_dz_s[idx] = (theta_bar[idx + 1] - theta_bar[idx - 1]) / (z_s[idx + 1] - z_s[idx - 1]);
            }
        }
        for (int k = 0; k < nz - 1; ++k) {
            const size_t idx0 = static_cast<size_t>(i) * nz + k;
            const size_t idx1 = idx0 + 1;
            const size_t vidx = static_cast<size_t>(i) * (nz - 1) + k;
            const double zm   = 0.5 * (z_s[idx0] + z_s[idx1]);
            const double dzm  = z_s[idx1] - z_s[idx0];
            const double thvm = 0.5 * (thetav_bar[idx0] + thetav_bar[idx1]);
            const double rhom = 0.5 * (rho_bar[idx0] + rho_bar[idx1]);
            const double n2   = std::max(0.0, (phys::g / thvm) * ((thetav_bar[idx1] - thetav_bar[idx0]) / dzm));
            const double rw   = eval_ray(zm);

            thv_w[vidx]  = thvm;
            rhot_w[vidx] = rhom * thvm;
            N2_w[vidx]   = n2;
            ray_w[vidx]  = rw;
            Dw_w[vidx]   = 1.0 + adt * rw + adt * adt * n2;
        }
    }

    rebuild_helmholtz();
}

void Gale2DDycore::init_reference_constant_N(double theta0, double N, double p_sfc) {
    const double N2_g = (N * N) / phys::g;
    init_reference_from_profile(
        [theta0, N2_g](double z) { return theta0 * std::exp(N2_g * z); },
        [](double) { return 0.0; },
        p_sfc);
}

void Gale2DDycore::init_reference_isentropic(double theta0, double p_sfc) {
    init_reference_from_profile(
        [theta0](double) { return theta0; },
        [](double) { return 0.0; },
        p_sfc);
}

void Gale2DDycore::rebuild_helmholtz() {
    const int nx = cfg.nx;
    const int nz = cfg.nz;
    const size_t n2d = static_cast<size_t>(nx) * static_cast<size_t>(nz);
    const size_t nv  = static_cast<size_t>(nx) * static_cast<size_t>(std::max(1, nz - 1));

    std::vector<double> vp_2d(n2d);
    std::vector<double> vp_v(nv);
    for (size_t idx = 0; idx < n2d; ++idx) {
        vp_2d[idx] = rho_bar[idx] * thetav_bar[idx] * thetav_bar[idx];
    }
    for (int i = 0; i < nx; ++i) {
        for (int k = 0; k < nz - 1; ++k) {
            const size_t idx0 = static_cast<size_t>(i) * nz + k;
            const size_t vidx = static_cast<size_t>(i) * (nz - 1) + k;
            vp_v[vidx] = 0.5 * (vp_2d[idx0] + vp_2d[idx0 + 1]);
        }
    }

    // Flat reference column: pick column with minimum terrain height (sea-level reference)
    int i_flat = 0;
    for (int i = 1; i < nx; ++i) {
        if (h_topo[static_cast<size_t>(i)] < h_topo[static_cast<size_t>(i_flat)]) i_flat = i;
    }

    std::vector<double> flat_dz(static_cast<size_t>(nz));
    std::vector<double> flat_vp(static_cast<size_t>(nz));
    std::vector<double> flat_cs2(static_cast<size_t>(nz));
    std::vector<double> flat_wv(static_cast<size_t>(std::max(0, nz - 1)));
    for (int k = 0; k < nz; ++k) {
        const size_t idx = static_cast<size_t>(i_flat) * nz + k;
        flat_dz[static_cast<size_t>(k)]  = dz_s[idx];
        flat_vp[static_cast<size_t>(k)]  = vp_2d[idx];
        flat_cs2[static_cast<size_t>(k)] = cs2_bar[idx];
    }
    for (int k = 0; k < nz - 1; ++k) {
        const size_t idx0 = static_cast<size_t>(i_flat) * nz + k;
        const size_t vidx = static_cast<size_t>(i_flat) * (nz - 1) + k;
        const double dzm  = z_s[idx0 + 1] - z_s[idx0];
        flat_wv[static_cast<size_t>(k)] = vp_v[vidx] / (Dw_w[vidx] * dzm);
    }

    helm.init_from_2d_ref(nx, nz, cfg.dx, cfg.dt,
                          z_s, dz_s, vp_2d, cs2_bar, vp_v, Dw_w,
                          flat_dz, flat_vp, flat_cs2, flat_wv, cfg.settings);

    // Ensure local modes have <= 1e-3 Chebyshev contraction bound on the active dx
    int m_req = std::min(nz, std::max(1, cfg.settings.n_fast_modes));
    while (m_req < nz && helm.eig.cheb_local_bound(m_req, cfg.dx, cfg.settings.cheb_local_sweeps, 1) > 1.0e-3) {
        ++m_req;
    }
    helm.m_split = m_req;

    // Pre-estimate fixed static spectral bounds [lmin, lmax] once at initialization
    if (cfg.auto_spectral_bounds) {
        double lmin = 0.48, lmax = 1.26;
        helm.estimate_preconditioned_spectrum(lmin, lmax, 24, false);
        const double pad = std::max(0.02, 0.06 * (lmax - lmin));
        helm.cheb_lmin = std::max(0.05, lmin - pad);
        helm.cheb_lmax = lmax + pad;
    }
}

void Gale2DDycore::init_state_rest(Gale2DState& st) const {
    st.allocate(cfg.nx, cfg.nz);
    st.rho = rho_bar;
    for (size_t idx = 0; idx < qv_bar.size(); ++idx) {
        st.qv[idx] = static_cast<Real>(qv_bar[idx]);
    }
}

void Gale2DDycore::apply_diffusion(Gale2DState& st,
                                   std::vector<double>& u_adv,
                                   std::vector<double>& w_adv,
                                   std::vector<double>& thp_adv) const {
    if (cfg.k_diff <= 0.0 && cfg.smag_cs <= 0.0) return;

    const int nx = cfg.nx;
    const int nz = cfg.nz;
    const size_t n2d = static_cast<size_t>(nx) * static_cast<size_t>(nz);
    const double inv_dx2 = 1.0 / (cfg.dx * cfg.dx);

    // Compute cell-centered eddy viscosity K = k_diff + (cs * Delta)^2 * |S|
    std::vector<double> K_cell(n2d, cfg.k_diff);
    if (cfg.smag_cs > 0.0) {
        for (int i = 0; i < nx; ++i) {
            const int im = (i - 1 + nx) % nx;
            const int ip = (i + 1) % nx;
            for (int k = 0; k < nz; ++k) {
                const size_t idx = static_cast<size_t>(i) * nz + k;
                const double dz  = dz_s[idx];
                const double dudx = (st.u[idx] - st.u[static_cast<size_t>(im) * nz + k]) / cfg.dx;
                const double dwdz = (st.w[static_cast<size_t>(i) * (nz + 1) + k + 1] -
                                     st.w[static_cast<size_t>(i) * (nz + 1) + k]) / dz;
                const int km = std::max(0, k - 1);
                const int kp = std::min(nz - 1, k + 1);
                const double uc_kp = 0.5 * (st.u[static_cast<size_t>(i) * nz + kp] + st.u[static_cast<size_t>(im) * nz + kp]);
                const double uc_km = 0.5 * (st.u[static_cast<size_t>(i) * nz + km] + st.u[static_cast<size_t>(im) * nz + km]);
                const double dudz = (kp > km) ? (uc_kp - uc_km) / (z_s[static_cast<size_t>(i) * nz + kp] - z_s[static_cast<size_t>(i) * nz + km]) : 0.0;
                const double wc_ip = 0.5 * (st.w[static_cast<size_t>(ip) * (nz + 1) + k] + st.w[static_cast<size_t>(ip) * (nz + 1) + k + 1]);
                const double wc_im = 0.5 * (st.w[static_cast<size_t>(im) * (nz + 1) + k] + st.w[static_cast<size_t>(im) * (nz + 1) + k + 1]);
                const double dwdx = (wc_ip - wc_im) / (2.0 * cfg.dx);

                const double s2 = 2.0 * (dudx * dudx + dwdz * dwdz) + (dudz + dwdx) * (dudz + dwdx);
                const double delta = std::sqrt(cfg.dx * dz);
                const double k_sgs = (cfg.smag_cs * delta) * (cfg.smag_cs * delta) * std::sqrt(s2);
                const double k_max = 0.20 * std::min(cfg.dx * cfg.dx, dz * dz) / cfg.dt;
                K_cell[idx] = std::min(k_max, cfg.k_diff + k_sgs);
            }
        }
    }

    // Subcycle explicit Laplacian diffusion if K * dt / min(dx^2, dz^2) > 0.20
    double max_r = 0.0;
    for (size_t idx = 0; idx < n2d; ++idx) {
        const double dmin2 = std::min(cfg.dx * cfg.dx, dz_s[idx] * dz_s[idx]);
        max_r = std::max(max_r, K_cell[idx] * cfg.dt / dmin2);
    }
    const int nsub = std::max(1, static_cast<int>(std::ceil(max_r / 0.18)));
    const double dts = cfg.dt / static_cast<double>(nsub);

    std::vector<double> du(n2d), dw(static_cast<size_t>(nx) * static_cast<size_t>(nz + 1)), dth(n2d);

    for (int sub = 0; sub < nsub; ++sub) {
        std::fill(du.begin(), du.end(), 0.0);
        std::fill(dw.begin(), dw.end(), 0.0);
        std::fill(dth.begin(), dth.end(), 0.0);

        for (int i = 0; i < nx; ++i) {
            const int im = (i - 1 + nx) % nx;
            const int ip = (i + 1) % nx;
            for (int k = 0; k < nz; ++k) {
                const size_t idx  = static_cast<size_t>(i) * nz + k;
                const size_t idxm = static_cast<size_t>(im) * nz + k;
                const size_t idxp = static_cast<size_t>(ip) * nz + k;

                const double K = K_cell[idx];
                const double dz = dz_s[idx];

                // theta' diffusion (homogeneous Neumann top/bottom)
                const double th_xx = (thp_adv[idxp] - 2.0 * thp_adv[idx] + thp_adv[idxm]) * inv_dx2;
                double th_zz = 0.0;
                if (k > 0) {
                    const double dz_b = z_s[idx] - z_s[idx - 1];
                    th_zz += (thp_adv[idx - 1] - thp_adv[idx]) / (dz * dz_b);
                }
                if (k < nz - 1) {
                    const double dz_t = z_s[idx + 1] - z_s[idx];
                    th_zz += (thp_adv[idx + 1] - thp_adv[idx]) / (dz * dz_t);
                }
                dth[idx] = K * (th_xx + th_zz);

                // u diffusion (at face i+1/2, free-slip top/bottom)
                const double Ku = 0.5 * (K_cell[idx] + K_cell[idxp]);
                const double u_xx = (u_adv[idxp] - 2.0 * u_adv[idx] + u_adv[idxm]) * inv_dx2;
                double u_zz = 0.0;
                if (k > 0) {
                    const double dz_b = 0.5 * ((z_s[idx] - z_s[idx - 1]) + (z_s[idxp] - z_s[idxp - 1]));
                    u_zz += (u_adv[idx - 1] - u_adv[idx]) / (dz * dz_b);
                }
                if (k < nz - 1) {
                    const double dz_t = 0.5 * ((z_s[idx + 1] - z_s[idx]) + (z_s[idxp + 1] - z_s[idxp]));
                    u_zz += (u_adv[idx + 1] - u_adv[idx]) / (dz * dz_t);
                }
                du[idx] = Ku * (u_xx + u_zz);
            }

            // w diffusion at interior half-levels k = 1 .. nz - 1
            for (int k = 1; k < nz; ++k) {
                const size_t widx  = static_cast<size_t>(i) * (nz + 1) + k;
                const size_t widxm = static_cast<size_t>(im) * (nz + 1) + k;
                const size_t widxp = static_cast<size_t>(ip) * (nz + 1) + k;
                const size_t idx0  = static_cast<size_t>(i) * nz + (k - 1);
                const double Kw    = 0.5 * (K_cell[idx0] + K_cell[idx0 + 1]);
                const double dzw   = dz_w[widx];
                const double w_xx  = (w_adv[widxp] - 2.0 * w_adv[widx] + w_adv[widxm]) * inv_dx2;
                const double w_zz  = ((w_adv[widx + 1] - w_adv[widx]) / dz_s[idx0 + 1] -
                                      (w_adv[widx] - w_adv[widx - 1]) / dz_s[idx0]) / dzw;
                dw[widx] = Kw * (w_xx + w_zz);
            }
        }

        for (size_t idx = 0; idx < n2d; ++idx) {
            u_adv[idx]   += dts * du[idx];
            thp_adv[idx] += dts * dth[idx];
        }
        for (size_t widx = 0; widx < dw.size(); ++widx) {
            w_adv[widx] += dts * dw[widx];
        }
    }
}

void Gale2DDycore::step_microphysics(Gale2DState& st) const {
    if (!cfg.enable_microphysics) return;
    const int nx = cfg.nx;
    const int nz = cfg.nz;
    const Real nc0 = static_cast<Real>(cfg.p3_nc0);
    const Real lf  = static_cast<Real>(cfg.land_frac);

    std::vector<Real> thp_col(static_cast<size_t>(nz));
    for (int i = 0; i < nx; ++i) {
        const int base = i * nz;
        for (int k = 0; k < nz; ++k) {
            thp_col[static_cast<size_t>(k)] = static_cast<Real>(st.thp[static_cast<size_t>(base + k)]);
        }
        std::vector<Real> thp_before = thp_col;

        Gale2DP3Column col{
            nz, base, i * (nz + 1), i, lf,
            thp_col.data(), st.pip.data(), st.w.data(),
            st.qv.data(), st.qc.data(), st.nc.data(),
            st.qr.data(), st.nr.data(),
            st.qi.data(), st.qir.data(), st.bir.data(), st.ni.data(),
            st.precip_rain.data(), st.precip_ice.data(),
            theta_bar.data(), pi_bar.data(), st.rho.data(), dz_s.data()
        };
        echo::microphysics::step_p3_column(col, nz, cfg.dt, cfg.enable_p3_ice, nc0, 1);

        for (int k = 0; k < nz; ++k) {
            st.thp[static_cast<size_t>(base + k)] +=
                static_cast<double>(thp_col[static_cast<size_t>(k)] - thp_before[static_cast<size_t>(k)]);
        }
    }
}

void Gale2DDycore::step(Gale2DState& st) {
    const int nx = cfg.nx;
    const int nz = cfg.nz;
    const size_t n2d = static_cast<size_t>(nx) * static_cast<size_t>(nz);
    const size_t nw  = static_cast<size_t>(nx) * static_cast<size_t>(nz + 1);
    const size_t nv  = static_cast<size_t>(nx) * static_cast<size_t>(std::max(1, nz - 1));

    const double dt    = cfg.dt;
    const double alpha = cfg.settings.alpha_si;
    const double beta  = 1.0 - alpha;
    const double inv_dx = 1.0 / cfg.dx;

    // -------------------------------------------------------------------------
    // Step 1: Contravariant vertical velocity Omega^n = w^n - u_w^n * G_{x,w}
    //         (with Omega_0 = Omega_nz = 0 identically by kinematic BCs)
    // -------------------------------------------------------------------------
    std::vector<double> omega_n(nw, 0.0);
    for (int i = 0; i < nx; ++i) {
        const int im = (i - 1 + nx) % nx;
        const int wb = i * (nz + 1);
        omega_n[static_cast<size_t>(wb)]      = 0.0;
        omega_n[static_cast<size_t>(wb + nz)] = 0.0;
        for (int k = 1; k < nz; ++k) {
            const double u_lo = 0.5 * (st.u[static_cast<size_t>(i) * nz + (k - 1)] +
                                       st.u[static_cast<size_t>(im) * nz + (k - 1)]);
            const double u_hi = 0.5 * (st.u[static_cast<size_t>(i) * nz + k] +
                                       st.u[static_cast<size_t>(im) * nz + k]);
            const double u_w  = 0.5 * (u_lo + u_hi);
            omega_n[static_cast<size_t>(wb + k)] =
                st.w[static_cast<size_t>(wb + k)] - u_w * gx_w[static_cast<size_t>(wb + k)];
        }
    }

    // Save time-level n arrays
    const std::vector<double> u_n   = st.u;
    const std::vector<double> w_n   = st.w;
    const std::vector<double> thp_n = st.thp;
    std::vector<double> phi_n(n2d);
    for (size_t idx = 0; idx < n2d; ++idx) phi_n[idx] = phys::cp * st.pip[idx];

    // -------------------------------------------------------------------------
    // Step 2: Explicit 2D Strang-split conservative FFSL advection of
    //         (thp, phi, u, w) + optional explicit diffusion
    // -------------------------------------------------------------------------
    std::vector<double> thp_adv = thp_n;
    std::vector<double> phi_adv = phi_n;
    std::vector<double> u_adv   = u_n;
    std::vector<double> w_adv   = w_n;

    // 2A. Advect cell-centered (thp, phi) using Z(dt/2) -> X(dt) -> Z(dt/2)
    {
        std::vector<double> rho_tmp = st.rho;
        const std::vector<bool> nn2 = {false, false};

        // Z(dt/2)
        for (int i = 0; i < nx; ++i) {
            std::vector<double*> sc = {thp_adv.data() + static_cast<size_t>(i) * nz,
                                       phi_adv.data() + static_cast<size_t>(i) * nz};
            ffsl_sweep_z_bounded(nz, 0.5 * dt,
                                 dz_s.data() + static_cast<size_t>(i) * nz,
                                 omega_n.data() + static_cast<size_t>(i) * (nz + 1),
                                 rho_tmp.data() + static_cast<size_t>(i) * nz,
                                 sc, nn2);
        }
        // X(dt)
        std::vector<double> dz_row(static_cast<size_t>(nx));
        std::vector<double> u_row(static_cast<size_t>(nx));
        std::vector<double> rho_row(static_cast<size_t>(nx));
        std::vector<double> th_row(static_cast<size_t>(nx));
        std::vector<double> ph_row(static_cast<size_t>(nx));
        for (int k = 0; k < nz; ++k) {
            for (int i = 0; i < nx; ++i) {
                const size_t idx = static_cast<size_t>(i) * nz + k;
                dz_row[static_cast<size_t>(i)]  = dz_s[idx];
                u_row[static_cast<size_t>(i)]   = u_n[idx];
                rho_row[static_cast<size_t>(i)] = rho_tmp[idx];
                th_row[static_cast<size_t>(i)]  = thp_adv[idx];
                ph_row[static_cast<size_t>(i)]  = phi_adv[idx];
            }
            std::vector<double*> sc = {th_row.data(), ph_row.data()};
            ffsl_sweep_x_periodic(nx, cfg.dx, dt, dz_row.data(), u_row.data(), rho_row, sc, nn2);
            for (int i = 0; i < nx; ++i) {
                const size_t idx = static_cast<size_t>(i) * nz + k;
                rho_tmp[idx] = rho_row[static_cast<size_t>(i)];
                thp_adv[idx] = th_row[static_cast<size_t>(i)];
                phi_adv[idx] = ph_row[static_cast<size_t>(i)];
            }
        }
        // Z(dt/2)
        for (int i = 0; i < nx; ++i) {
            std::vector<double*> sc = {thp_adv.data() + static_cast<size_t>(i) * nz,
                                       phi_adv.data() + static_cast<size_t>(i) * nz};
            ffsl_sweep_z_bounded(nz, 0.5 * dt,
                                 dz_s.data() + static_cast<size_t>(i) * nz,
                                 omega_n.data() + static_cast<size_t>(i) * (nz + 1),
                                 rho_tmp.data() + static_cast<size_t>(i) * nz,
                                 sc, nn2);
        }
    }

    // 2B. Advect u (at u-faces i+1/2) via Strang-split FFSL Z(dt/2) -> X(dt) -> Z(dt/2)
    {
        std::vector<double> rho_u(n2d);
        std::vector<double> dz_u(n2d);
        std::vector<double> om_u(nw, 0.0);
        for (int i = 0; i < nx; ++i) {
            const int ip = (i + 1) % nx;
            for (int k = 0; k < nz; ++k) {
                const size_t idx  = static_cast<size_t>(i) * nz + k;
                const size_t idxp = static_cast<size_t>(ip) * nz + k;
                rho_u[idx] = 0.5 * (st.rho[idx] + st.rho[idxp]);
                dz_u[idx]  = 0.5 * (dz_s[idx] + dz_s[idxp]);
            }
            for (int k = 1; k < nz; ++k) {
                om_u[static_cast<size_t>(i) * (nz + 1) + k] =
                    0.5 * (omega_n[static_cast<size_t>(i) * (nz + 1) + k] +
                           omega_n[static_cast<size_t>(ip) * (nz + 1) + k]);
            }
        }
        const std::vector<bool> nn1 = {false};
        for (int i = 0; i < nx; ++i) {
            std::vector<double*> sc = {u_adv.data() + static_cast<size_t>(i) * nz};
            ffsl_sweep_z_bounded(nz, 0.5 * dt,
                                 dz_u.data() + static_cast<size_t>(i) * nz,
                                 om_u.data() + static_cast<size_t>(i) * (nz + 1),
                                 rho_u.data() + static_cast<size_t>(i) * nz, sc, nn1);
        }
        std::vector<double> dz_row(static_cast<size_t>(nx));
        std::vector<double> uc_row(static_cast<size_t>(nx));
        std::vector<double> rho_row(static_cast<size_t>(nx));
        std::vector<double> u_row(static_cast<size_t>(nx));
        for (int k = 0; k < nz; ++k) {
            for (int i = 0; i < nx; ++i) {
                const int ip = (i + 1) % nx;
                const size_t idx  = static_cast<size_t>(i) * nz + k;
                const size_t idxp = static_cast<size_t>(ip) * nz + k;
                dz_row[static_cast<size_t>(i)]  = dz_u[idx];
                // Face i+1/2 of u-control-volume sits at cell center ip!
                uc_row[static_cast<size_t>(i)]  = 0.5 * (u_n[idx] + u_n[idxp]);
                rho_row[static_cast<size_t>(i)] = rho_u[idx];
                u_row[static_cast<size_t>(i)]   = u_adv[idx];
            }
            std::vector<double*> sc = {u_row.data()};
            ffsl_sweep_x_periodic(nx, cfg.dx, dt, dz_row.data(), uc_row.data(), rho_row, sc, nn1);
            for (int i = 0; i < nx; ++i) {
                const size_t idx = static_cast<size_t>(i) * nz + k;
                rho_u[idx] = rho_row[static_cast<size_t>(i)];
                u_adv[idx] = u_row[static_cast<size_t>(i)];
            }
        }
        for (int i = 0; i < nx; ++i) {
            std::vector<double*> sc = {u_adv.data() + static_cast<size_t>(i) * nz};
            ffsl_sweep_z_bounded(nz, 0.5 * dt,
                                 dz_u.data() + static_cast<size_t>(i) * nz,
                                 om_u.data() + static_cast<size_t>(i) * (nz + 1),
                                 rho_u.data() + static_cast<size_t>(i) * nz, sc, nn1);
        }
    }

    // 2C. Advect interior w (levels k = 1 .. nz - 1) via Strang-split FFSL
    if (nz > 1) {
        const int nwi = nz - 1;
        std::vector<double> rho_wi(nv);
        std::vector<double> dz_wi(nv);
        std::vector<double> wi_val(nv);
        std::vector<double> om_wi(static_cast<size_t>(nx) * static_cast<size_t>(nwi + 1), 0.0);
        for (int i = 0; i < nx; ++i) {
            for (int k = 0; k < nwi; ++k) {
                const size_t idx0 = static_cast<size_t>(i) * nz + k;
                const size_t vidx = static_cast<size_t>(i) * nwi + k;
                rho_wi[vidx] = 0.5 * (st.rho[idx0] + st.rho[idx0 + 1]);
                dz_wi[vidx]  = dz_w[static_cast<size_t>(i) * (nz + 1) + (k + 1)];
                wi_val[vidx] = w_n[static_cast<size_t>(i) * (nz + 1) + (k + 1)];
            }
            for (int k = 1; k < nwi; ++k) {
                om_wi[static_cast<size_t>(i) * (nwi + 1) + k] =
                    0.5 * (omega_n[static_cast<size_t>(i) * (nz + 1) + k] +
                           omega_n[static_cast<size_t>(i) * (nz + 1) + k + 1]);
            }
        }
        const std::vector<bool> nn1 = {false};
        for (int i = 0; i < nx; ++i) {
            std::vector<double*> sc = {wi_val.data() + static_cast<size_t>(i) * nwi};
            ffsl_sweep_z_bounded(nwi, 0.5 * dt,
                                 dz_wi.data() + static_cast<size_t>(i) * nwi,
                                 om_wi.data() + static_cast<size_t>(i) * (nwi + 1),
                                 rho_wi.data() + static_cast<size_t>(i) * nwi, sc, nn1);
        }
        std::vector<double> dz_row(static_cast<size_t>(nx));
        std::vector<double> uw_row(static_cast<size_t>(nx));
        std::vector<double> rho_row(static_cast<size_t>(nx));
        std::vector<double> w_row(static_cast<size_t>(nx));
        for (int k = 0; k < nwi; ++k) {
            for (int i = 0; i < nx; ++i) {
                const size_t idx0 = static_cast<size_t>(i) * nz + k;
                const size_t vidx = static_cast<size_t>(i) * nwi + k;
                dz_row[static_cast<size_t>(i)]  = dz_wi[vidx];
                uw_row[static_cast<size_t>(i)]  = 0.5 * (u_n[idx0] + u_n[idx0 + 1]);
                rho_row[static_cast<size_t>(i)] = rho_wi[vidx];
                w_row[static_cast<size_t>(i)]   = wi_val[vidx];
            }
            std::vector<double*> sc = {w_row.data()};
            ffsl_sweep_x_periodic(nx, cfg.dx, dt, dz_row.data(), uw_row.data(), rho_row, sc, nn1);
            for (int i = 0; i < nx; ++i) {
                const size_t vidx = static_cast<size_t>(i) * nwi + k;
                rho_wi[vidx] = rho_row[static_cast<size_t>(i)];
                wi_val[vidx] = w_row[static_cast<size_t>(i)];
            }
        }
        for (int i = 0; i < nx; ++i) {
            std::vector<double*> sc = {wi_val.data() + static_cast<size_t>(i) * nwi};
            ffsl_sweep_z_bounded(nwi, 0.5 * dt,
                                 dz_wi.data() + static_cast<size_t>(i) * nwi,
                                 om_wi.data() + static_cast<size_t>(i) * (nwi + 1),
                                 rho_wi.data() + static_cast<size_t>(i) * nwi, sc, nn1);
            for (int k = 0; k < nwi; ++k) {
                w_adv[static_cast<size_t>(i) * (nz + 1) + (k + 1)] =
                    wi_val[static_cast<size_t>(i) * nwi + k];
            }
        }
    }

    // 2D. Optional explicit viscous / Smagorinsky diffusion
    apply_diffusion(st, u_adv, w_adv, thp_adv);

    // -------------------------------------------------------------------------
    // Step 3: Semi-Implicit Off-Centered Crank-Nicolson Provisional Fields &
    //         Exact-Adjoint Weak-Form SLEVE Helmholtz RHS Assembly
    // -------------------------------------------------------------------------
    std::vector<double> gz_phin(n2d, 0.0);
    helm.apply_grad_z(phi_n.data(), gz_phin.data());

    // Provisional theta'^\dagger = thp_adv - beta * dt * w_c^n * d(theta_bar)/dz
    std::vector<double> thp_dag(n2d, 0.0);
    std::vector<double> thvp_n(n2d, 0.0);
    std::vector<double> thvp_dag(n2d, 0.0);
    for (int i = 0; i < nx; ++i) {
        const int base = i * nz;
        const int wb   = i * (nz + 1);
        for (int k = 0; k < nz; ++k) {
            const size_t idx = static_cast<size_t>(base + k);
            const double wc_n = 0.5 * (w_n[static_cast<size_t>(wb + k)] + w_n[static_cast<size_t>(wb + k + 1)]);
            thp_dag[idx] = thp_adv[idx] - beta * dt * wc_n * dth_dz_s[idx];

            const double dqv = static_cast<double>(st.qv[idx]) - qv_bar[idx];
            const double mfac = 1.0 + phys::rv_rd_m1 * qv_bar[idx];
            thvp_n[idx]   = thp_n[idx] * mfac + theta_bar[idx] * phys::rv_rd_m1 * dqv;
            thvp_dag[idx] = thp_dag[idx] * mfac + theta_bar[idx] * phys::rv_rd_m1 * dqv;
        }
    }

    // Provisional u^\dagger and fluxes F^n, F^\dagger
    std::vector<double> u_dag(n2d, 0.0);
    std::vector<double> w_dag(nv, 0.0);
    std::vector<double> fx_n(n2d, 0.0);
    std::vector<double> fx_dag(n2d, 0.0);
    std::vector<double> fz_n(nv, 0.0);
    std::vector<double> fz_dag(nv, 0.0);

    for (int i = 0; i < nx; ++i) {
        const int ip = (i + 1) % nx;
        const int base  = i * nz;
        const int basep = ip * nz;
        for (int k = 0; k < nz; ++k) {
            const size_t idx  = static_cast<size_t>(base + k);
            const size_t idxp = static_cast<size_t>(basep + k);
            const double dphi_dx = (phi_n[idxp] - phi_n[idx]) * inv_dx -
                                   helm.zx_xf[idx] * 0.5 * (gz_phin[idx] + gz_phin[idxp]);
            const double thv_f  = 0.5 * (thetav_bar[idx] + thetav_bar[idxp]);
            const double thvp_f = 0.5 * (thvp_dag[idx] + thvp_dag[idxp]);
            u_dag[idx] = u_adv[idx] - dt * (thv_f + thvp_f) * dphi_dx;

            // Horizontal mass*theta_v flux consistent with H_SLEVE wxf = dz_xf * varpi_xf:
            // Since varpi_xf = rho_bar * thv_bar^2 and u_n+1 = u_dag - alpha*dt * thv_f * d(dphi)/dx,
            // wxf / thv_f = dz_xf * (rho_bar * thv_bar) EXACTLY!
            const double rhot_dz = helm.wxf[idx] / thv_f;
            fx_n[idx]   = rhot_dz * u_n[idx];
            fx_dag[idx] = rhot_dz * u_dag[idx];
        }

        const int wb = i * (nz + 1);
        for (int k = 0; k < nz - 1; ++k) {
            const size_t idx0 = static_cast<size_t>(base + k);
            const size_t idx1 = idx0 + 1;
            const size_t vidx = static_cast<size_t>(i) * (nz - 1) + k;
            const double dzm  = z_s[idx1] - z_s[idx0];
            const double dphi_dz = (phi_n[idx1] - phi_n[idx0]) / dzm;

            const double thvm  = thv_w[vidx];
            const double thvpn = 0.5 * (thvp_n[idx0] + thvp_n[idx1]);
            const double thvpd = 0.5 * (thvp_dag[idx0] + thvp_dag[idx1]);
            const double qcond = 0.5 * (static_cast<double>(st.qc[idx0] + st.qr[idx0] + st.qi[idx0]) +
                                        static_cast<double>(st.qc[idx1] + st.qr[idx1] + st.qi[idx1]));
            const double wn_k  = w_n[static_cast<size_t>(wb + k + 1)];
            const double wa_k  = w_adv[static_cast<size_t>(wb + k + 1)];

            w_dag[vidx] = wa_k - dt * (thvm + thvpd) * dphi_dz +
                          dt * phys::g * ((beta * thvpn + alpha * thvpd) / thvm - qcond) -
                          beta * dt * ray_w[vidx] * wn_k;

            // Consistent vertical flux weight matching H_SLEVE wv = varpi_v / (Dw * dzm):
            // rhot_v = (wv * Dw * dzm) / thvm
            const double rhot_v = (helm.wv[vidx] * Dw_w[vidx] * dzm) / thvm;
            fz_n[vidx]   = rhot_v * wn_k;
            fz_dag[vidx] = rhot_v * (w_dag[vidx] / Dw_w[vidx]);
        }
    }

    // Weak divergence D(beta * F^n + alpha * F^\dagger)
    std::vector<double> fx_comb(n2d);
    std::vector<double> fz_comb(nv);
    for (size_t idx = 0; idx < n2d; ++idx) fx_comb[idx] = beta * fx_n[idx] + alpha * fx_dag[idx];
    for (size_t vidx = 0; vidx < nv; ++vidx) fz_comb[vidx] = beta * fz_n[vidx] + alpha * fz_dag[vidx];

    std::vector<double> div_comb(n2d, 0.0);
    helm.apply_weak_div(fx_comb.data(), fz_comb.data(), div_comb.data());

    // Assemble Helmholtz RHS: R = wm * (phi_adv - phi_n) - (1 / (alpha^2 * dt)) * div_comb
    std::vector<double> rhs(n2d, 0.0);
    const double inv_a2dt = 1.0 / (alpha * alpha * dt);
    for (size_t idx = 0; idx < n2d; ++idx) {
        rhs[idx] = helm.wm[idx] * (phi_adv[idx] - phi_n[idx]) - inv_a2dt * div_comb[idx];
    }

    // -------------------------------------------------------------------------
    // Step 4: Solve H_SLEVE * dphi = rhs via Zero-Allreduce Fused Chebyshev
    //         (or exact FP64 PCG reference)
    // -------------------------------------------------------------------------
    std::vector<double> dphi(n2d, 0.0);
    if (cfg.use_pcg_reference) {
        std::vector<double> hist;
        last_helm_rel_res = helm.solve_pcg_fp64(rhs.data(), dphi.data(), 24, 1.0e-10, false, &hist);
        last_helm_iters = std::max(0, static_cast<int>(hist.size()) - 1);
    } else {
        last_helm_rel_res = helm.solve_fused_chebyshev(rhs.data(), dphi.data(),
                                                       cfg.settings.cheb_outer_iters,
                                                       cfg.fp16_local_modes, false, nullptr);
        last_helm_iters = cfg.settings.cheb_outer_iters;
    }
    max_helm_rel_res = std::max(max_helm_rel_res, last_helm_rel_res);

    // -------------------------------------------------------------------------
    // Step 5: Exact Semi-Implicit Back-Substitution for (pi', u, w, theta')
    // -------------------------------------------------------------------------
    std::vector<double> gz_dphi(n2d, 0.0);
    helm.apply_grad_z(dphi.data(), gz_dphi.data());

    for (int i = 0; i < nx; ++i) {
        const int ip = (i + 1) % nx;
        const int base  = i * nz;
        const int basep = ip * nz;
        for (int k = 0; k < nz; ++k) {
            const size_t idx  = static_cast<size_t>(base + k);
            const size_t idxp = static_cast<size_t>(basep + k);
            st.pip[idx] = (phi_n[idx] + dphi[idx]) / phys::cp;

            const double ddphi_dx = (dphi[idxp] - dphi[idx]) * inv_dx -
                                    helm.zx_xf[idx] * 0.5 * (gz_dphi[idx] + gz_dphi[idxp]);
            const double thv_f = 0.5 * (thetav_bar[idx] + thetav_bar[idxp]);
            st.u[idx] = u_dag[idx] - alpha * dt * thv_f * ddphi_dx;
        }
    }

    for (int i = 0; i < nx; ++i) {
        const int im = (i - 1 + nx) % nx;
        const int base = i * nz;
        const int wb   = i * (nz + 1);
        for (int k = 0; k < nz - 1; ++k) {
            const size_t idx0 = static_cast<size_t>(base + k);
            const size_t idx1 = idx0 + 1;
            const size_t vidx = static_cast<size_t>(i) * (nz - 1) + k;
            const double dzm  = z_s[idx1] - z_s[idx0];
            const double ddphi_dz = (dphi[idx1] - dphi[idx0]) / dzm;
            st.w[static_cast<size_t>(wb + k + 1)] =
                (w_dag[vidx] - alpha * dt * thv_w[vidx] * ddphi_dz) / Dw_w[vidx];
        }
        // Kinematic terrain-following bottom BC and rigid lid top BC
        const double u_sfc = 0.5 * (st.u[static_cast<size_t>(base)] + st.u[static_cast<size_t>(im * nz)]);
        st.w[static_cast<size_t>(wb)]      = u_sfc * gx_w[static_cast<size_t>(wb)];
        st.w[static_cast<size_t>(wb + nz)] = 0.0;

        for (int k = 0; k < nz; ++k) {
            const size_t idx = static_cast<size_t>(base + k);
            const double wc_np1 = 0.5 * (st.w[static_cast<size_t>(wb + k)] + st.w[static_cast<size_t>(wb + k + 1)]);
            st.thp[idx] = thp_dag[idx] - alpha * dt * wc_np1 * dth_dz_s[idx];
        }
    }

    // -------------------------------------------------------------------------
    // Step 6: Conservative 2D Strang-Split FFSL Transport of Dry Air Density rho
    //         and All Moisture / P3 Species using Time-Centered Velocity u^{n+1/2}
    //         (Guarantees < 1e-12 dry mass conservation & min q_x >= 0 strictly!)
    // -------------------------------------------------------------------------
    std::vector<double> u_mid(n2d);
    std::vector<double> om_mid(nw, 0.0);
    for (size_t idx = 0; idx < n2d; ++idx) u_mid[idx] = 0.5 * (u_n[idx] + st.u[idx]);
    for (int i = 0; i < nx; ++i) {
        const int im = (i - 1 + nx) % nx;
        const int wb = i * (nz + 1);
        for (int k = 1; k < nz; ++k) {
            const double u_lo = 0.5 * (u_mid[static_cast<size_t>(i) * nz + (k - 1)] +
                                       u_mid[static_cast<size_t>(im) * nz + (k - 1)]);
            const double u_hi = 0.5 * (u_mid[static_cast<size_t>(i) * nz + k] +
                                       u_mid[static_cast<size_t>(im) * nz + k]);
            const double w_m  = 0.5 * (w_n[static_cast<size_t>(wb + k)] + st.w[static_cast<size_t>(wb + k)]);
            om_mid[static_cast<size_t>(wb + k)] = w_m - 0.5 * (u_lo + u_hi) * gx_w[static_cast<size_t>(wb + k)];
        }
    }

    if (cfg.enable_microphysics) {
        // Pack all 9 moisture/P3 species into FP64 buffers for exact mass-consistent FFSL
        std::vector<std::vector<double>> q_buf(9, std::vector<double>(n2d));
        for (size_t idx = 0; idx < n2d; ++idx) {
            q_buf[0][idx] = static_cast<double>(st.qv[idx]);
            q_buf[1][idx] = static_cast<double>(st.qc[idx]);
            q_buf[2][idx] = static_cast<double>(st.nc[idx]);
            q_buf[3][idx] = static_cast<double>(st.qr[idx]);
            q_buf[4][idx] = static_cast<double>(st.nr[idx]);
            q_buf[5][idx] = static_cast<double>(st.qi[idx]);
            q_buf[6][idx] = static_cast<double>(st.qir[idx]);
            q_buf[7][idx] = static_cast<double>(st.bir[idx]);
            q_buf[8][idx] = static_cast<double>(st.ni[idx]);
        }
        const std::vector<bool> nn9(9, true);

        // Z(dt/2)
        for (int i = 0; i < nx; ++i) {
            std::vector<double*> sc(9);
            for (int s = 0; s < 9; ++s) sc[static_cast<size_t>(s)] = q_buf[static_cast<size_t>(s)].data() + static_cast<size_t>(i) * nz;
            ffsl_sweep_z_bounded(nz, 0.5 * dt,
                                 dz_s.data() + static_cast<size_t>(i) * nz,
                                 om_mid.data() + static_cast<size_t>(i) * (nz + 1),
                                 st.rho.data() + static_cast<size_t>(i) * nz, sc, nn9);
        }
        // X(dt)
        std::vector<double> dz_row(static_cast<size_t>(nx));
        std::vector<double> u_row(static_cast<size_t>(nx));
        std::vector<double> rho_row(static_cast<size_t>(nx));
        std::vector<std::vector<double>> q_row(9, std::vector<double>(static_cast<size_t>(nx)));
        for (int k = 0; k < nz; ++k) {
            for (int i = 0; i < nx; ++i) {
                const size_t idx = static_cast<size_t>(i) * nz + k;
                dz_row[static_cast<size_t>(i)]  = dz_s[idx];
                u_row[static_cast<size_t>(i)]   = u_mid[idx];
                rho_row[static_cast<size_t>(i)] = st.rho[idx];
                for (int s = 0; s < 9; ++s) q_row[static_cast<size_t>(s)][static_cast<size_t>(i)] = q_buf[static_cast<size_t>(s)][idx];
            }
            std::vector<double*> sc(9);
            for (int s = 0; s < 9; ++s) sc[static_cast<size_t>(s)] = q_row[static_cast<size_t>(s)].data();
            ffsl_sweep_x_periodic(nx, cfg.dx, dt, dz_row.data(), u_row.data(), rho_row, sc, nn9);
            for (int i = 0; i < nx; ++i) {
                const size_t idx = static_cast<size_t>(i) * nz + k;
                st.rho[idx] = rho_row[static_cast<size_t>(i)];
                for (int s = 0; s < 9; ++s) q_buf[static_cast<size_t>(s)][idx] = q_row[static_cast<size_t>(s)][static_cast<size_t>(i)];
            }
        }
        // Z(dt/2)
        for (int i = 0; i < nx; ++i) {
            std::vector<double*> sc(9);
            for (int s = 0; s < 9; ++s) sc[static_cast<size_t>(s)] = q_buf[static_cast<size_t>(s)].data() + static_cast<size_t>(i) * nz;
            ffsl_sweep_z_bounded(nz, 0.5 * dt,
                                 dz_s.data() + static_cast<size_t>(i) * nz,
                                 om_mid.data() + static_cast<size_t>(i) * (nz + 1),
                                 st.rho.data() + static_cast<size_t>(i) * nz, sc, nn9);
        }

        for (size_t idx = 0; idx < n2d; ++idx) {
            st.qv[idx]  = static_cast<Real>(std::max(0.0, q_buf[0][idx]));
            st.qc[idx]  = static_cast<Real>(std::max(0.0, q_buf[1][idx]));
            st.nc[idx]  = static_cast<Real>(std::max(0.0, q_buf[2][idx]));
            st.qr[idx]  = static_cast<Real>(std::max(0.0, q_buf[3][idx]));
            st.nr[idx]  = static_cast<Real>(std::max(0.0, q_buf[4][idx]));
            st.qi[idx]  = static_cast<Real>(std::max(0.0, q_buf[5][idx]));
            st.qir[idx] = static_cast<Real>(std::max(0.0, q_buf[6][idx]));
            st.bir[idx] = static_cast<Real>(std::max(0.0, q_buf[7][idx]));
            st.ni[idx]  = static_cast<Real>(std::max(0.0, q_buf[8][idx]));
        }
    } else {
        // Dry-only conservative Strang-split FFSL for dry air density rho
        const std::vector<double*> empty_sc;
        const std::vector<bool> empty_nn;
        for (int i = 0; i < nx; ++i) {
            ffsl_sweep_z_bounded(nz, 0.5 * dt,
                                 dz_s.data() + static_cast<size_t>(i) * nz,
                                 om_mid.data() + static_cast<size_t>(i) * (nz + 1),
                                 st.rho.data() + static_cast<size_t>(i) * nz, empty_sc, empty_nn);
        }
        std::vector<double> dz_row(static_cast<size_t>(nx));
        std::vector<double> u_row(static_cast<size_t>(nx));
        std::vector<double> rho_row(static_cast<size_t>(nx));
        for (int k = 0; k < nz; ++k) {
            for (int i = 0; i < nx; ++i) {
                const size_t idx = static_cast<size_t>(i) * nz + k;
                dz_row[static_cast<size_t>(i)]  = dz_s[idx];
                u_row[static_cast<size_t>(i)]   = u_mid[idx];
                rho_row[static_cast<size_t>(i)] = st.rho[idx];
            }
            ffsl_sweep_x_periodic(nx, cfg.dx, dt, dz_row.data(), u_row.data(), rho_row, empty_sc, empty_nn);
            for (int i = 0; i < nx; ++i) {
                st.rho[static_cast<size_t>(i) * nz + k] = rho_row[static_cast<size_t>(i)];
            }
        }
        for (int i = 0; i < nx; ++i) {
            ffsl_sweep_z_bounded(nz, 0.5 * dt,
                                 dz_s.data() + static_cast<size_t>(i) * nz,
                                 om_mid.data() + static_cast<size_t>(i) * (nz + 1),
                                 st.rho.data() + static_cast<size_t>(i) * nz, empty_sc, empty_nn);
        }
    }

    // -------------------------------------------------------------------------
    // Step 7: Shared 2M P3 Microphysics (echo::microphysics::step_p3_column)
    // -------------------------------------------------------------------------
    step_microphysics(st);
}

void Gale2DDycore::advance(Gale2DState& st, int n_steps) {
    for (int s = 0; s < n_steps; ++s) {
        step(st);
    }
}

Gale2DDiagnostics Gale2DDycore::compute_diagnostics(const Gale2DState& st) const {
    Gale2DDiagnostics d;
    d.min_theta_p = std::numeric_limits<double>::max();
    d.max_theta_p = std::numeric_limits<double>::lowest();
    d.min_q_all   = std::numeric_limits<double>::max();

    const int nx = cfg.nx;
    const int nz = cfg.nz;

    for (int i = 0; i < nx; ++i) {
        d.total_precip_mass += cfg.dx * (static_cast<double>(st.precip_rain[static_cast<size_t>(i)]) +
                                         static_cast<double>(st.precip_ice[static_cast<size_t>(i)]));
        for (int k = 0; k <= nz; ++k) {
            const double wk = st.w[static_cast<size_t>(i) * (nz + 1) + k];
            d.max_abs_w = std::max(d.max_abs_w, std::abs(wk));
            d.max_w     = std::max(d.max_w, wk);
        }
        for (int k = 0; k < nz; ++k) {
            const size_t idx = static_cast<size_t>(i) * nz + k;
            const double vol = cfg.dx * dz_s[idx];
            d.max_abs_u   = std::max(d.max_abs_u, std::abs(st.u[idx]));
            d.min_theta_p = std::min(d.min_theta_p, st.thp[idx]);
            d.max_theta_p = std::max(d.max_theta_p, st.thp[idx]);
            d.total_dry_mass += vol * st.rho[idx];

            const double qv = static_cast<double>(st.qv[idx]);
            const double qc = static_cast<double>(st.qc[idx]);
            const double qr = static_cast<double>(st.qr[idx]);
            const double qi = static_cast<double>(st.qi[idx]);
            d.total_water_mass += vol * st.rho[idx] * (qv + qc + qr + qi);
            d.max_qc = std::max(d.max_qc, qc);
            d.max_qr = std::max(d.max_qr, qr);
            d.max_qi = std::max(d.max_qi, qi);
            d.min_q_all = std::min({d.min_q_all, qv, qc, qr, qi,
                                    static_cast<double>(st.nc[idx]),
                                    static_cast<double>(st.nr[idx]),
                                    static_cast<double>(st.qir[idx]),
                                    static_cast<double>(st.bir[idx]),
                                    static_cast<double>(st.ni[idx])});
        }
    }

    d.last_helm_rel_res = last_helm_rel_res;
    d.max_helm_rel_res  = max_helm_rel_res;
    d.last_helm_iters   = last_helm_iters;
    return d;
}

}  // namespace echo::gale
