#pragma once

#include "core/types.hpp"
#include "dynamics/gale/gale_types.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace echo::gale {

// =============================================================================
// 1. ISA 1976 Reference Column Helper (Matches GALE_ARCHITECTURE Section 2.1)
// =============================================================================
inline void eval_isa_1976_props(double z, double z_top, double alpha_si, double dt,
                                double& varpi, double& cs2, double& Dw,
                                double ray_z0 = 24000.0, double ray_amp = 0.02) {
    constexpr double g     = phys::g;
    constexpr double Rd    = phys::Rd;
    constexpr double cp    = phys::cp;
    constexpr double gamma = phys::gamma;

    double T = 0.0;
    double dTdz = 0.0;
    if (z <= 11000.0) {
        T = 288.15 - 0.0065 * z;
        dTdz = -0.0065;
    } else if (z <= 20000.0) {
        T = 216.65;
        dTdz = 0.0;
    } else {
        T = 216.65 + 0.001 * (z - 20000.0);
        dTdz = 0.001;
    }

    const double p11 = 101325.0 * std::pow(216.65 / 288.15, g / (Rd * 0.0065));
    const double p20 = p11 * std::exp(-g * 9000.0 / (Rd * 216.65));
    double p = 0.0;
    if (z <= 11000.0) {
        p = 101325.0 * std::pow(T / 288.15, g / (Rd * 0.0065));
    } else if (z <= 20000.0) {
        p = p11 * std::exp(-g * (z - 11000.0) / (Rd * 216.65));
    } else {
        p = p20 * std::pow(T / 216.65, -g / (Rd * 0.001));
    }

    const double rho = p / (Rd * T);
    const double theta = T * std::pow(100000.0 / p, Rd / cp);
    cs2 = gamma * Rd * T;
    varpi = rho * theta * theta;

    const double N2 = std::max(0.0, (g / T) * (dTdz + g / cp));
    double ray = 0.0;
    if (z > ray_z0 && z_top > ray_z0) {
        const double s = std::sin(0.5 * phys::pi_num * (z - ray_z0) / (z_top - ray_z0));
        ray = ray_amp * s * s;
    }
    const double adt = alpha_si * dt;
    Dw = 1.0 + adt * ray + adt * adt * N2;
}

// =============================================================================
// 2. Pure C++20 FP64 Symmetric Jacobi Eigensolver (Zero External LAPACK!)
// =============================================================================
inline void jacobi_symmetric_eigen(int n, std::vector<double>& A,
                                   std::vector<double>& evals,
                                   std::vector<double>& evecs,
                                   int max_sweeps = 100,
                                   double tol = 1.0e-15) {
    evecs.assign(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        evecs[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(i)] = 1.0;
    }

    double diag_scale = 0.0;
    for (int i = 0; i < n; ++i) {
        diag_scale = std::max(diag_scale, std::abs(A[static_cast<size_t>(i) * n + i]));
    }
    const double abs_tol = tol * std::max(1.0, diag_scale);

    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[static_cast<size_t>(p) * n + q];
                max_off = std::max(max_off, std::abs(apq));
            }
        }
        if (max_off <= abs_tol) {
            break;
        }

        // Threshold for early sweeps speeds convergence
        const double thresh = (sweep < 3) ? (0.2 * max_off / static_cast<double>(n)) : 0.0;

        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[static_cast<size_t>(p) * n + q];
                if (std::abs(apq) <= thresh) continue;
                if (std::abs(apq) <= 1.0e-300) continue;

                const double app = A[static_cast<size_t>(p) * n + p];
                const double aqq = A[static_cast<size_t>(q) * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                                     ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                     : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                const double rho = s / (1.0 + c);

                A[static_cast<size_t>(p) * n + p] = app - t * apq;
                A[static_cast<size_t>(q) * n + q] = aqq + t * apq;
                A[static_cast<size_t>(p) * n + q] = 0.0;
                A[static_cast<size_t>(q) * n + p] = 0.0;

                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A[static_cast<size_t>(r) * n + p];
                    const double arq = A[static_cast<size_t>(r) * n + q];
                    const double nrp = arp - s * (arq + rho * arp);
                    const double nrq = arq + s * (arp - rho * arq);
                    A[static_cast<size_t>(r) * n + p] = nrp;
                    A[static_cast<size_t>(p) * n + r] = nrp;
                    A[static_cast<size_t>(r) * n + q] = nrq;
                    A[static_cast<size_t>(q) * n + r] = nrq;
                }

                for (int r = 0; r < n; ++r) {
                    const double vrp = evecs[static_cast<size_t>(r) * n + p];
                    const double vrq = evecs[static_cast<size_t>(r) * n + q];
                    evecs[static_cast<size_t>(r) * n + p] = vrp - s * (vrq + rho * vrp);
                    evecs[static_cast<size_t>(r) * n + q] = vrq + s * (vrp - rho * vrq);
                }
            }
        }
    }

    evals.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        evals[static_cast<size_t>(i)] = A[static_cast<size_t>(i) * n + i];
    }
}

// =============================================================================
// 3. On-the-Fly |G|^2-Augmented Bidiagonal Cholesky & Congruence Helpers
//    (Zero 3D Matrix Storage — Runs Directly in Registers on CPU & GPU!)
// =============================================================================

// Cancellation-free M-matrix Cholesky factorization of symmetric tridiagonal A_z:
//   (A_z)_{k,k}   = m_col[k] + (k > 0 ? c_col[k-1] : 0) + (k < nz-1 ? c_col[k] : 0)
//   (A_z)_{k,k+1} = -c_col[k]
// Produces lower bidiagonal L such that L * L^T = A_z with L_{k,k} = LS_diag[k] > 0
// and L_{k+1,k} = LS_sub[k] <= 0.
template <typename T>
ECHO_INLINE void factor_sleve_bidiag_cholesky(int nz, const T* m_col, const T* c_col,
                                              T* LS_diag, T* LS_sub) {
    if (nz <= 0 || nz > MAX_NZ) return;
    T delta = m_col[0];
    for (int k = 0; k < nz - 1; ++k) {
        const T ck = c_col[k];
        const T d2 = delta + ck;
        const T dk = Kokkos::sqrt(d2);
        LS_diag[k] = dk;
        LS_sub[k]  = -ck / dk;
        delta = m_col[k + 1] + ck * (delta / d2);
    }
    LS_diag[nz - 1] = Kokkos::sqrt(delta);
}

// Forward congruence operator w = L_F * L_S^{-1} * v computed ON-THE-FLY in O(1) registers
// (zero array storage for L_S!).
template <typename T>
ECHO_INLINE void apply_LF_LS_inv_col(int nz, const T* m_col, const T* c_col,
                                     const T* LF_diag, const T* LF_sub,
                                     const T* v_in, T* w_out) {
    if (nz <= 0 || nz > MAX_NZ) return;
    T delta = m_col[0];
    T y_prev = T(0);
    T s_prev = T(0);
    for (int k = 0; k < nz; ++k) {
        T dk = T(0);
        T sk = T(0);
        if (k < nz - 1) {
            const T ck = c_col[k];
            const T d2 = delta + ck;
            dk = Kokkos::sqrt(d2);
            sk = -ck / dk;
            delta = m_col[k + 1] + ck * (delta / d2);
        } else {
            dk = Kokkos::sqrt(delta);
        }

        const T yk = (k == 0) ? (v_in[0] / dk) : ((v_in[k] - s_prev * y_prev) / dk);
        w_out[k] = (k == 0) ? (LF_diag[0] * yk)
                            : (LF_diag[k] * yk + LF_sub[k - 1] * y_prev);
        y_prev = yk;
        s_prev = sk;
    }
}

// Pre-factored overload of w = L_F * L_S^{-1} * v
template <typename T>
ECHO_INLINE void apply_LF_LS_inv_col_factored(int nz, const T* LS_diag, const T* LS_sub,
                                              const T* LF_diag, const T* LF_sub,
                                              const T* v_in, T* w_out) {
    if (nz <= 0 || nz > MAX_NZ) return;
    T y_prev = v_in[0] / LS_diag[0];
    w_out[0] = LF_diag[0] * y_prev;
    for (int k = 1; k < nz; ++k) {
        const T yk = (v_in[k] - LS_sub[k - 1] * y_prev) / LS_diag[k];
        w_out[k] = LF_diag[k] * yk + LF_sub[k - 1] * y_prev;
        y_prev = yk;
    }
}

// Backward congruence operator out = L_S^{-T} * L_F^T * u computed ON-THE-FLY in registers
// (uses static register buffers d_buf[MAX_NZ], s_buf[MAX_NZ] — zero 3D HBM matrix storage!).
template <typename T>
ECHO_INLINE void apply_LS_invT_LFT_col(int nz, const T* m_col, const T* c_col,
                                       const T* LF_diag, const T* LF_sub,
                                       const T* u_in, T* out) {
    if (nz <= 0 || nz > MAX_NZ) return;
    T d_buf[MAX_NZ];
    T s_buf[MAX_NZ];
    factor_sleve_bidiag_cholesky(nz, m_col, c_col, d_buf, s_buf);

    T out_next = (LF_diag[nz - 1] * u_in[nz - 1]) / d_buf[nz - 1];
    out[nz - 1] = out_next;
    for (int k = nz - 2; k >= 0; --k) {
        const T zk = LF_diag[k] * u_in[k] + LF_sub[k] * u_in[k + 1];
        out_next = (zk - s_buf[k] * out_next) / d_buf[k];
        out[k] = out_next;
    }
}

// Pre-factored overload of out = L_S^{-T} * L_F^T * u
template <typename T>
ECHO_INLINE void apply_LS_invT_LFT_col_factored(int nz, const T* LS_diag, const T* LS_sub,
                                                const T* LF_diag, const T* LF_sub,
                                                const T* u_in, T* out) {
    if (nz <= 0 || nz > MAX_NZ) return;
    T out_next = (LF_diag[nz - 1] * u_in[nz - 1]) / LS_diag[nz - 1];
    out[nz - 1] = out_next;
    for (int k = nz - 2; k >= 0; --k) {
        const T zk = LF_diag[k] * u_in[k] + LF_sub[k] * u_in[k + 1];
        out_next = (zk - LS_sub[k] * out_next) / LS_diag[k];
        out[k] = out_next;
    }
}

// =============================================================================
// 4. Optimal Fixed-Sweep Chebyshev Solver for Strictly Local Baroclinic Modes
// =============================================================================
inline double chebyshev_poly_T(int k, double x) {
    if (x >= 1.0) {
        return std::cosh(static_cast<double>(k) * std::acosh(x));
    }
    if (x <= -1.0) {
        const double val = std::cosh(static_cast<double>(k) * std::acosh(-x));
        return (k % 2 == 0) ? val : -val;
    }
    return std::cos(static_cast<double>(k) * std::acos(x));
}

// 1D periodic optimal Chebyshev solver for (kappa2 - d^2/dx^2) u = r on [0, nx-1].
// Strictly SPD symmetric polynomial from x_0 = 0, exact match to Eq. (4) / Fig. 1.
template <typename T>
ECHO_INLINE void cheb_local_1d_periodic(int nx, T kappa2, T dx, int n_sweeps,
                                        const T* r_in, T* x_cur,
                                        T* x_prev, T* x_next) {
    const T a_m = T(1) / (kappa2 * dx * dx);
    const T d_c = T(1) + T(2) * a_m;
    const T c_c = T(2) * a_m;
    const T inv_kap2 = T(1) / kappa2;
    const T inv_dc   = T(1) / d_c;

    // Sweep 0: x^{(1)} = b / d_c, x^{(0)} = 0
    for (int i = 0; i < nx; ++i) {
        x_cur[i]  = (r_in[i] * inv_kap2) * inv_dc;
        x_prev[i] = T(0);
    }

    T w = T(0);
    for (int sw = 1; sw < n_sweeps; ++sw) {
        if (sw == 1) {
            w = T(1) / (d_c - T(0.5) * c_c * c_c * inv_dc);
        } else {
            w = T(1) / (d_c - T(0.25) * c_c * c_c * w);
        }
        const T mom = d_c * w - T(1);

        for (int i = 0; i < nx; ++i) {
            const int im = (i == 0) ? (nx - 1) : (i - 1);
            const int ip = (i == nx - 1) ? 0 : (i + 1);
            const T xi = x_cur[i];
            const T Mx = xi - a_m * (x_cur[ip] - T(2) * xi + x_cur[im]);
            const T bm = r_in[i] * inv_kap2;
            x_next[i] = xi + w * (bm - Mx) + mom * (xi - x_prev[i]);
        }

        for (int i = 0; i < nx; ++i) {
            x_prev[i] = x_cur[i];
            x_cur[i]  = x_next[i];
        }
    }
}

// 1D exact cyclic tridiagonal solver (Sherman-Morrison + Thomas) for fast modes m < m_split:
// Solves (kappa2 + 2/dx^2) u_i - (1/dx^2) (u_{i-1} + u_{i+1}) = r_i with periodic BCs.
// Exact O(nx) FP64 inverse matching 1D FFT (kappa2 + 2/dx^2 (1 - cos k_x)) to machine precision!
template <typename T>
ECHO_INLINE void solve_1d_yukawa_periodic(int nx, T kappa2, T dx,
                                          const T* r_in, T* u_out,
                                          T* c_prime, T* d_prime, T* q_buf) {
    if (nx <= 0) return;
    const T off  = -T(1) / (dx * dx);
    const T diag = kappa2 + T(2) / (dx * dx);

    if (nx == 1) {
        u_out[0] = r_in[0] / kappa2;
        return;
    }
    if (nx == 2) {
        // [diag, 2*off; 2*off, diag]
        const T a = diag;
        const T b = T(2) * off;
        const T det = a * a - b * b;
        u_out[0] = (a * r_in[0] - b * r_in[1]) / det;
        u_out[1] = (a * r_in[1] - b * r_in[0]) / det;
        return;
    }

    // Sherman-Morrison perturbation: A = A_tilde + u * v^T with gamma = -diag
    // u = [gamma, 0, ..., 0, off]^T, v = [1, 0, ..., 0, off / gamma]^T
    // A_tilde has modified corners: diag_0 = diag - gamma = 2*diag, diag_{n-1} = diag - off^2 / gamma
    const T gamma = -diag;
    const T d0    = diag - gamma;              // 2 * diag
    const T dn1   = diag - (off * off) / gamma;

    // Forward Thomas sweep simultaneously on r_in (in d_prime) and u_vec (in q_buf)
    T denom = d0;
    c_prime[0] = off / denom;
    d_prime[0] = r_in[0] / denom;
    q_buf[0]   = gamma / denom;

    for (int i = 1; i < nx - 1; ++i) {
        denom = diag - off * c_prime[i - 1];
        c_prime[i] = off / denom;
        d_prime[i] = (r_in[i] - off * d_prime[i - 1]) / denom;
        q_buf[i]   = (-off * q_buf[i - 1]) / denom;
    }

    denom = dn1 - off * c_prime[nx - 2];
    d_prime[nx - 1] = (r_in[nx - 1] - off * d_prime[nx - 2]) / denom;
    q_buf[nx - 1]   = (off - off * q_buf[nx - 2]) / denom;

    // Back-substitution for y = A_tilde^{-1} r and z = A_tilde^{-1} u
    u_out[nx - 1] = d_prime[nx - 1];
    for (int i = nx - 2; i >= 0; --i) {
        u_out[i] = d_prime[i] - c_prime[i] * u_out[i + 1];
        q_buf[i] = q_buf[i] - c_prime[i] * q_buf[i + 1];
    }

    // Sherman-Morrison correction: x = y - ((v^T y) / (1 + v^T z)) * z
    const T v_last = off / gamma;
    const T vty = u_out[0] + v_last * u_out[nx - 1];
    const T vtz = q_buf[0] + v_last * q_buf[nx - 1];
    const T fac = vty / (T(1) + vtz);
    for (int i = 0; i < nx; ++i) {
        u_out[i] -= fac * q_buf[i];
    }
}

// =============================================================================
// 5. VerticalEigenspace: Exact Flat-Reference Sturm-Liouville Diagonalization
// =============================================================================
struct VerticalEigenspace {
    int    nz       = 0;
    double alpha_si = 0.55;
    double dt       = 60.0;

    // Host FP64 eigenspace & flat-reference bidiagonal Cholesky factors
    std::vector<double> kappa2;   // [nz] ascending eigenvalues kappa_m^2
    std::vector<double> lambda;   // [nz] horizontal Yukawa screening lengths 1 / sqrt(kappa_m^2) [m]
    std::vector<double> c_eff;    // [nz] effective modal phase speeds lambda_m / (alpha * dt) [m/s]
    std::vector<double> Ez;       // [nz * nz] row-major Ez(k, m) = Ez[k * nz + m], Ez^T Dh Ez = I
    std::vector<double> Qz;       // [nz * nz] row-major orthonormal Qz = L_F^T Ez diag(1/kappa), Qz^T Qz = I
    std::vector<double> Dh;       // [nz] diagonal weight matrix dz_k * varpi_k
    std::vector<double> LF_diag;  // [nz] lower bidiagonal Cholesky diagonal of A_z^{flat}
    std::vector<double> LF_sub;   // [nz - 1] lower bidiagonal Cholesky sub-diagonal of A_z^{flat}
    std::vector<double> Az_m;     // [nz] flat-reference mass diagonal
    std::vector<double> Az_c;     // [nz - 1] flat-reference vertical face stiffness

    // Kokkos device views of the same eigenspace arrays
    View1D<double> d_kappa2;
    View1D<double> d_lambda;
    View1D<double> d_c_eff;
    View2D<double> d_Ez;
    View2D<double> d_Qz;
    View1D<double> d_Dh;
    View1D<double> d_LF_diag;
    View1D<double> d_LF_sub;

    // Build exact flat-reference Sturm-Liouville eigenspace from 1D column profiles:
    //   dz[k]      : cell thickness [m]
    //   varpi[k]   : symmetrizing weight rho_bar * theta_v_bar^2 at cell center k
    //   cs2[k]     : sound speed squared at cell center k
    //   wv_face[k] : face vertical stiffness (varpi / (D_w * dz))_{k+1/2} for k = 0..nz-2
    void build(int nz_in, double alpha_in, double dt_in,
               const std::vector<double>& dz,
               const std::vector<double>& varpi,
               const std::vector<double>& cs2,
               const std::vector<double>& wv_face) {
        nz = nz_in;
        alpha_si = alpha_in;
        dt = dt_in;

        const double adt2 = (alpha_si * dt) * (alpha_si * dt);

        Dh.resize(static_cast<size_t>(nz));
        Az_m.resize(static_cast<size_t>(nz));
        Az_c.resize(static_cast<size_t>(std::max(0, nz - 1)));

        for (int k = 0; k < nz; ++k) {
            Dh[static_cast<size_t>(k)]   = dz[static_cast<size_t>(k)] * varpi[static_cast<size_t>(k)];
            Az_m[static_cast<size_t>(k)] = Dh[static_cast<size_t>(k)] / (adt2 * cs2[static_cast<size_t>(k)]);
        }
        for (int k = 0; k < nz - 1; ++k) {
            Az_c[static_cast<size_t>(k)] = wv_face[static_cast<size_t>(k)];
        }

        // Compute exact 1D bidiagonal Cholesky A_z^{flat} = L_F L_F^T
        LF_diag.assign(static_cast<size_t>(nz), 0.0);
        LF_sub.assign(static_cast<size_t>(std::max(0, nz - 1)), 0.0);
        if (nz > 0) {
            factor_sleve_bidiag_cholesky(nz, Az_m.data(),
                                         (nz > 1) ? Az_c.data() : nullptr,
                                         LF_diag.data(),
                                         (nz > 1) ? LF_sub.data() : nullptr);
        }

        // Form symmetric standard eigenproblem M = D_h^{-1/2} A_z^{flat} D_h^{-1/2}
        std::vector<double> inv_sDh(static_cast<size_t>(nz));
        for (int k = 0; k < nz; ++k) {
            inv_sDh[static_cast<size_t>(k)] = 1.0 / std::sqrt(Dh[static_cast<size_t>(k)]);
        }

        std::vector<double> M(static_cast<size_t>(nz) * static_cast<size_t>(nz), 0.0);
        for (int k = 0; k < nz; ++k) {
            double diag = Az_m[static_cast<size_t>(k)];
            if (k > 0) diag += Az_c[static_cast<size_t>(k - 1)];
            if (k < nz - 1) diag += Az_c[static_cast<size_t>(k)];
            M[static_cast<size_t>(k) * nz + k] = diag * inv_sDh[static_cast<size_t>(k)] * inv_sDh[static_cast<size_t>(k)];
            if (k < nz - 1) {
                const double off = -Az_c[static_cast<size_t>(k)] * inv_sDh[static_cast<size_t>(k)] * inv_sDh[static_cast<size_t>(k + 1)];
                M[static_cast<size_t>(k) * nz + (k + 1)] = off;
                M[static_cast<size_t>(k + 1) * nz + k]   = off;
            }
        }

        std::vector<double> raw_evals;
        std::vector<double> raw_evecs;
        jacobi_symmetric_eigen(nz, M, raw_evals, raw_evecs);

        // Sort ascending in kappa_m^2
        std::vector<int> perm(static_cast<size_t>(nz));
        std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(), [&](int a, int b) {
            return raw_evals[static_cast<size_t>(a)] < raw_evals[static_cast<size_t>(b)];
        });

        kappa2.resize(static_cast<size_t>(nz));
        lambda.resize(static_cast<size_t>(nz));
        c_eff.resize(static_cast<size_t>(nz));
        Ez.resize(static_cast<size_t>(nz) * static_cast<size_t>(nz));
        Qz.resize(static_cast<size_t>(nz) * static_cast<size_t>(nz));

        for (int m = 0; m < nz; ++m) {
            const int src = perm[static_cast<size_t>(m)];
            const double ev = std::max(raw_evals[static_cast<size_t>(src)], 1.0e-18);
            kappa2[static_cast<size_t>(m)] = ev;
            lambda[static_cast<size_t>(m)] = 1.0 / std::sqrt(ev);
            c_eff[static_cast<size_t>(m)]  = lambda[static_cast<size_t>(m)] / (alpha_si * dt);

            // Deterministic sign convention: Ez(0, m) >= 0
            const double sign = (raw_evecs[static_cast<size_t>(src)] < 0.0) ? -1.0 : 1.0;
            for (int k = 0; k < nz; ++k) {
                Ez[static_cast<size_t>(k) * nz + m] =
                    sign * inv_sDh[static_cast<size_t>(k)] * raw_evecs[static_cast<size_t>(k) * nz + src];
            }
        }

        // Exact orthonormal vertical-congruence transform Q_z = L_F^T E_z diag(1 / kappa_m):
        //   Q_z^T Q_z = diag(1/kappa) E_z^T (L_F L_F^T) E_z diag(1/kappa) = I  (cond(Q_z) === 1.0!)
        // Eliminates L_F / L_F^T multiplication and kappa(L_F) ~ 170 cancellation amplification.
        for (int m = 0; m < nz; ++m) {
            const double inv_kap = lambda[static_cast<size_t>(m)];  // 1 / sqrt(kappa_m^2)
            for (int k = 0; k < nz; ++k) {
                double val = LF_diag[static_cast<size_t>(k)] * Ez[static_cast<size_t>(k) * nz + m];
                if (k < nz - 1) {
                    val += LF_sub[static_cast<size_t>(k)] * Ez[static_cast<size_t>(k + 1) * nz + m];
                }
                Qz[static_cast<size_t>(k) * nz + m] = val * inv_kap;
            }
        }

        sync_to_device();
    }

    // Convenience builder for the canonical 60-level stretched ISA 1976 column (0..z_top)
    void build_isa_1976(int nz_in, double z_top, double alpha_in, double dt_in,
                        std::vector<double>* zeta_half_out = nullptr,
                        std::vector<double>* zeta_out = nullptr,
                        std::vector<double>* dzeta_out = nullptr) {
        std::vector<double> zh(static_cast<size_t>(nz_in + 1));
        std::vector<double> zs(static_cast<size_t>(nz_in));
        std::vector<double> dz(static_cast<size_t>(nz_in));
        for (int k = 0; k <= nz_in; ++k) {
            const double s = static_cast<double>(k) / static_cast<double>(nz_in);
            zh[static_cast<size_t>(k)] = z_top * (0.45 * s + 0.55 * s * s);
        }
        for (int k = 0; k < nz_in; ++k) {
            zs[static_cast<size_t>(k)] = 0.5 * (zh[static_cast<size_t>(k)] + zh[static_cast<size_t>(k + 1)]);
            dz[static_cast<size_t>(k)] = zh[static_cast<size_t>(k + 1)] - zh[static_cast<size_t>(k)];
        }

        std::vector<double> vp(static_cast<size_t>(nz_in));
        std::vector<double> cs2(static_cast<size_t>(nz_in));
        std::vector<double> wv(static_cast<size_t>(std::max(0, nz_in - 1)));

        for (int k = 0; k < nz_in; ++k) {
            double dw_dummy = 1.0;
            eval_isa_1976_props(zs[static_cast<size_t>(k)], z_top, alpha_in, dt_in,
                                vp[static_cast<size_t>(k)], cs2[static_cast<size_t>(k)], dw_dummy);
        }
        for (int k = 0; k < nz_in - 1; ++k) {
            const double zm  = 0.5 * (zs[static_cast<size_t>(k)] + zs[static_cast<size_t>(k + 1)]);
            const double dzm = zs[static_cast<size_t>(k + 1)] - zs[static_cast<size_t>(k)];
            double vp_m = 0.0, cs2_m = 0.0, dw_m = 1.0;
            eval_isa_1976_props(zm, z_top, alpha_in, dt_in, vp_m, cs2_m, dw_m);
            wv[static_cast<size_t>(k)] = vp_m / (dw_m * dzm);
        }

        build(nz_in, alpha_in, dt_in, dz, vp, cs2, wv);

        if (zeta_half_out) *zeta_half_out = zh;
        if (zeta_out) *zeta_out = zs;
        if (dzeta_out) *dzeta_out = dz;
    }

    void sync_to_device() {
        d_kappa2  = View1D<double>("gale.kappa2", nz);
        d_lambda  = View1D<double>("gale.lambda", nz);
        d_c_eff   = View1D<double>("gale.c_eff", nz);
        d_Dh      = View1D<double>("gale.Dh", nz);
        d_LF_diag = View1D<double>("gale.LF_diag", nz);
        d_LF_sub  = View1D<double>("gale.LF_sub", std::max(1, nz - 1));
        d_Ez      = View2D<double>("gale.Ez", nz, nz);
        d_Qz      = View2D<double>("gale.Qz", nz, nz);

        auto h_k2  = Kokkos::create_mirror_view(d_kappa2);
        auto h_lam = Kokkos::create_mirror_view(d_lambda);
        auto h_ce  = Kokkos::create_mirror_view(d_c_eff);
        auto h_dh  = Kokkos::create_mirror_view(d_Dh);
        auto h_lfd = Kokkos::create_mirror_view(d_LF_diag);
        auto h_lfs = Kokkos::create_mirror_view(d_LF_sub);
        auto h_ez  = Kokkos::create_mirror_view(d_Ez);
        auto h_qz  = Kokkos::create_mirror_view(d_Qz);

        for (int k = 0; k < nz; ++k) {
            h_k2(k)  = kappa2[static_cast<size_t>(k)];
            h_lam(k) = lambda[static_cast<size_t>(k)];
            h_ce(k)  = c_eff[static_cast<size_t>(k)];
            h_dh(k)  = Dh[static_cast<size_t>(k)];
            h_lfd(k) = LF_diag[static_cast<size_t>(k)];
            if (k < nz - 1) h_lfs(k) = LF_sub[static_cast<size_t>(k)];
            for (int m = 0; m < nz; ++m) {
                h_ez(k, m) = Ez[static_cast<size_t>(k) * nz + m];
                h_qz(k, m) = Qz[static_cast<size_t>(k) * nz + m];
            }
        }
        if (nz == 1) h_lfs(0) = 0.0;

        Kokkos::deep_copy(d_kappa2, h_k2);
        Kokkos::deep_copy(d_lambda, h_lam);
        Kokkos::deep_copy(d_c_eff, h_ce);
        Kokkos::deep_copy(d_Dh, h_dh);
        Kokkos::deep_copy(d_LF_diag, h_lfd);
        Kokkos::deep_copy(d_LF_sub, h_lfs);
        Kokkos::deep_copy(d_Ez, h_ez);
        Kokkos::deep_copy(d_Qz, h_qz);
    }

    // Exact orthogonality check: max_{m,n} |(Ez^T Dh Ez)_{m,n} - delta_{m,n}|
    double orthogonality_error() const {
        double max_err = 0.0;
        for (int m = 0; m < nz; ++m) {
            for (int n = 0; n < nz; ++n) {
                double s = 0.0;
                for (int k = 0; k < nz; ++k) {
                    s += Ez[static_cast<size_t>(k) * nz + m] *
                         Dh[static_cast<size_t>(k)] *
                         Ez[static_cast<size_t>(k) * nz + n];
                }
                const double target = (m == n) ? 1.0 : 0.0;
                max_err = std::max(max_err, std::abs(s - target));
            }
        }
        return max_err;
    }

    // Exact orthonormality check: max_{m,n} |(Q_z^T Q_z)_{m,n} - delta_{m,n}| (< 1e-14)
    double qz_orthogonality_error() const {
        double max_err = 0.0;
        for (int m = 0; m < nz; ++m) {
            for (int n = 0; n < nz; ++n) {
                double s = 0.0;
                for (int k = 0; k < nz; ++k) {
                    s += Qz[static_cast<size_t>(k) * nz + m] *
                         Qz[static_cast<size_t>(k) * nz + n];
                }
                const double target = (m == n) ? 1.0 : 0.0;
                max_err = std::max(max_err, std::abs(s - target));
            }
        }
        return max_err;
    }

    // Worst-case n_sweeps Chebyshev contraction factor for mode m on 2D (ndim=2) or 1D (ndim=1) grid
    double cheb_local_bound(int m, double dx, int n_sweeps = 6, int ndim = 2) const {
        const double a_m = (lambda[static_cast<size_t>(m)] / dx) * (lambda[static_cast<size_t>(m)] / dx);
        const double half_span = static_cast<double>(2 * ndim) * a_m;
        return 1.0 / chebyshev_poly_T(n_sweeps, (1.0 + half_span) / half_span);
    }
};

}  // namespace echo::gale
