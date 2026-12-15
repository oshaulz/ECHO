#pragma once

#include "dynamics/gale/gale_tucker.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

namespace echo::gale {

// =============================================================================
// Pinned-Constant Physical-Square Oversampled Q-DEIM (GALE_ARCHITECTURE Sec. 2.2)
//   1. Evaluates integer-unsheared slab spatial basis onto the 256 physical cell
//      centers of Omega_e = [0,15]^2.
//   2. Explicitly pins e_0 = 1 / sqrt(256) as column 0 (deflating 1 before SVD
//      orthonormalization into B_{Omega_e} in R^{256 x r_eff}).
//   3. Runs exact Householder column-pivoted QR on B_{Omega_e}^T (Drmac & Gugercin 2016)
//      + greedy singular-value oversampling (Peherstorfer-Drmac-Gugercin) to
//      select p = min(256, r_eff + n_oversample) columns.
//   4. Computes oblique projection Pi = B_{Omega_e} (P^T B_{Omega_e})^+ and verifies
//      bounded kappa(P^T B_{Omega_e}) and exact constant-mode weights |sum w_q - 256| < 1e-12.
// =============================================================================
struct QDeimOperator {
    int n_cells      = 256;
    int r_eff        = 1;
    int n_samples    = 1;
    bool valid       = false;

    std::vector<int>    sample_idx;    // [n_samples] flattened cell index (j * 16 + i) in [0, 255]
    std::vector<int>    sample_i;      // [n_samples] tile-local x index in [0, 15]
    std::vector<int>    sample_j;      // [n_samples] tile-local y index in [0, 15]
    std::vector<double> B_omega;       // [n_cells * r_eff] row-major orthonormal basis (col 0 = 1/sqrt(N))
    std::vector<double> proj;          // [n_cells * n_samples] row-major Pi = B * (P^T B)^+
    std::vector<double> quad_weights;  // [n_samples] w_q = sum_n Pi(n, q)
    double              cond_number    = 1.0;
    double              weight_sum_err = 0.0;
    double              basis_orth_err = 0.0;

    // Project column-evaluated operator values F_samples [n_samples x n_lev] (row-major [q * n_lev + k])
    // onto all n_cells = 256 columns F_full [n_cells x n_lev] (row-major [cell * n_lev + k]).
    void project_field(const double* f_samples, int n_lev, double* f_full) const {
        if (n_lev <= 0) return;
        for (int n = 0; n < n_cells; ++n) {
            const double* pi_row = proj.data() + static_cast<size_t>(n) * static_cast<size_t>(n_samples);
            double* dst = f_full + static_cast<size_t>(n) * static_cast<size_t>(n_lev);
            std::fill(dst, dst + n_lev, 0.0);
            for (int q = 0; q < n_samples; ++q) {
                const double w = pi_row[q];
                const double* src = f_samples + static_cast<size_t>(q) * static_cast<size_t>(n_lev);
                for (int k = 0; k < n_lev; ++k) {
                    dst[k] += w * src[k];
                }
            }
        }
    }

    // Project a single 2D scalar quantity (e.g. surface SW/LW flux) from sample columns to all 256 cells
    void project_scalar_2d(const double* f_samples, double* f_full) const {
        for (int n = 0; n < n_cells; ++n) {
            const double* pi_row = proj.data() + static_cast<size_t>(n) * static_cast<size_t>(n_samples);
            double acc = 0.0;
            for (int q = 0; q < n_samples; ++q) {
                acc += pi_row[q] * f_samples[q];
            }
            f_full[n] = acc;
        }
    }
};

// Exact Householder Column-Pivoted QR on M (r x N, row-major, r <= N).
// Returns the first r pivot column indices in piv_out[0..r-1].
inline void householder_col_pivoted_qr(int r, int N, std::vector<double> M,
                                       std::vector<int>& piv_out) {
    std::vector<int> perm(static_cast<size_t>(N));
    std::iota(perm.begin(), perm.end(), 0);

    std::vector<double> col_norm2(static_cast<size_t>(N), 0.0);
    for (int j = 0; j < N; ++j) {
        double s = 0.0;
        for (int i = 0; i < r; ++i) {
            const double v = M[static_cast<size_t>(i) * N + j];
            s += v * v;
        }
        col_norm2[static_cast<size_t>(j)] = s;
    }

    std::vector<double> v_house(static_cast<size_t>(r), 0.0);

    for (int k = 0; k < r; ++k) {
        // Recompute remaining column norms exactly from row k..r-1 to prevent cancellation drift
        int best_j = k;
        double best_n2 = -1.0;
        for (int j = k; j < N; ++j) {
            double s = 0.0;
            for (int i = k; i < r; ++i) {
                const double val = M[static_cast<size_t>(i) * N + j];
                s += val * val;
            }
            col_norm2[static_cast<size_t>(j)] = s;
            if (s > best_n2) {
                best_n2 = s;
                best_j = j;
            }
        }

        // Swap column k and best_j
        if (best_j != k) {
            std::swap(perm[static_cast<size_t>(k)], perm[static_cast<size_t>(best_j)]);
            std::swap(col_norm2[static_cast<size_t>(k)], col_norm2[static_cast<size_t>(best_j)]);
            for (int i = 0; i < r; ++i) {
                std::swap(M[static_cast<size_t>(i) * N + k], M[static_cast<size_t>(i) * N + best_j]);
            }
        }

        // Construct Householder reflector for M[k..r-1, k]
        const int len = r - k;
        double norm2 = 0.0;
        for (int i = 0; i < len; ++i) {
            const double x = M[static_cast<size_t>(k + i) * N + k];
            v_house[static_cast<size_t>(i)] = x;
            norm2 += x * x;
        }
        const double norm = std::sqrt(norm2);
        if (norm <= 1.0e-30) continue;

        const double alpha = (v_house[0] >= 0.0) ? -norm : norm;
        v_house[0] -= alpha;
        double v2 = 0.0;
        for (int i = 0; i < len; ++i) v2 += v_house[static_cast<size_t>(i)] * v_house[static_cast<size_t>(i)];
        if (v2 <= 1.0e-30) continue;
        const double beta = 2.0 / v2;

        // Apply reflector to trailing submatrix M[k..r-1, k..N-1]
        for (int j = k; j < N; ++j) {
            double dot = 0.0;
            for (int i = 0; i < len; ++i) {
                dot += v_house[static_cast<size_t>(i)] * M[static_cast<size_t>(k + i) * N + j];
            }
            const double fac = beta * dot;
            for (int i = 0; i < len; ++i) {
                M[static_cast<size_t>(k + i) * N + j] -= fac * v_house[static_cast<size_t>(i)];
            }
        }
    }

    piv_out.assign(perm.begin(), perm.begin() + r);
}

// Build pinned-constant physical-square oversampled Q-DEIM operator from candidate spatial modes
// M_cand (n_cells x n_cand, row-major, typically n_cells = 256).
inline QDeimOperator build_pinned_qdeim(int n_cells, int n_cand, const double* M_cand,
                                        int r_max = 18,
                                        int n_oversample = 2,
                                        double sv_rel_tol = 1.0e-3) {
    QDeimOperator op;
    op.n_cells = n_cells;
    if (n_cells <= 0) return op;

    const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(n_cells));

    // Step 1: Deflate constant vector e_0 = 1 / sqrt(N) from all candidate columns
    std::vector<double> M_perp;
    int r_keep = 0;
    std::vector<double> U_p, S_p, Vt_p;
    if (n_cand > 0 && M_cand != nullptr) {
        M_perp.assign(static_cast<size_t>(n_cells) * static_cast<size_t>(n_cand), 0.0);
        for (int c = 0; c < n_cand; ++c) {
            double proj0 = 0.0;
            for (int i = 0; i < n_cells; ++i) {
                proj0 += inv_sqrt_n * M_cand[static_cast<size_t>(i) * n_cand + c];
            }
            for (int i = 0; i < n_cells; ++i) {
                M_perp[static_cast<size_t>(i) * n_cand + c] =
                    M_cand[static_cast<size_t>(i) * n_cand + c] - proj0 * inv_sqrt_n;
            }
        }

        svd_thin(n_cells, n_cand, M_perp.data(), U_p, S_p, Vt_p);
        const int k_sv = std::min(n_cells, n_cand);
        const double s0 = (k_sv > 0) ? S_p[0] : 0.0;
        const int max_extra = std::max(0, std::min(r_max, n_cells) - 1);
        if (s0 > 1.0e-13) {
            for (int c = 0; c < k_sv && r_keep < max_extra; ++c) {
                if (S_p[static_cast<size_t>(c)] > sv_rel_tol * s0) {
                    ++r_keep;
                }
            }
        }
    }

    // Step 2: Assemble orthonormal B_{Omega_e} = [e_0, u_0, ..., u_{r_keep-1}] with 2-pass MGS
    op.r_eff = 1 + r_keep;
    op.B_omega.assign(static_cast<size_t>(n_cells) * static_cast<size_t>(op.r_eff), 0.0);
    for (int i = 0; i < n_cells; ++i) {
        op.B_omega[static_cast<size_t>(i) * op.r_eff] = inv_sqrt_n;
    }

    const int k_sv = std::min(n_cells, n_cand);
    int col_out = 1;
    for (int c = 0; c < r_keep; ++c) {
        for (int i = 0; i < n_cells; ++i) {
            op.B_omega[static_cast<size_t>(i) * op.r_eff + col_out] =
                U_p[static_cast<size_t>(i) * k_sv + c];
        }
        // Re-orthogonalize against all previous columns including e_0
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < col_out; ++p) {
                double dot = 0.0;
                for (int i = 0; i < n_cells; ++i) {
                    dot += op.B_omega[static_cast<size_t>(i) * op.r_eff + col_out] *
                           op.B_omega[static_cast<size_t>(i) * op.r_eff + p];
                }
                for (int i = 0; i < n_cells; ++i) {
                    op.B_omega[static_cast<size_t>(i) * op.r_eff + col_out] -=
                        dot * op.B_omega[static_cast<size_t>(i) * op.r_eff + p];
                }
            }
        }
        double nrm = 0.0;
        for (int i = 0; i < n_cells; ++i) {
            const double val = op.B_omega[static_cast<size_t>(i) * op.r_eff + col_out];
            nrm += val * val;
        }
        nrm = std::sqrt(nrm);
        if (nrm > 1.0e-12) {
            const double inv_n = 1.0 / nrm;
            for (int i = 0; i < n_cells; ++i) {
                op.B_omega[static_cast<size_t>(i) * op.r_eff + col_out] *= inv_n;
            }
            ++col_out;
        }
    }
    if (col_out < op.r_eff) {
        // Compact if any degenerate column dropped
        std::vector<double> B_new(static_cast<size_t>(n_cells) * static_cast<size_t>(col_out));
        for (int i = 0; i < n_cells; ++i) {
            for (int c = 0; c < col_out; ++c) {
                B_new[static_cast<size_t>(i) * col_out + c] =
                    op.B_omega[static_cast<size_t>(i) * op.r_eff + c];
            }
        }
        op.B_omega.swap(B_new);
        op.r_eff = col_out;
    }

    // Verify B^T B = I
    double orth_err = 0.0;
    for (int a = 0; a < op.r_eff; ++a) {
        for (int b = a; b < op.r_eff; ++b) {
            double s = 0.0;
            for (int i = 0; i < n_cells; ++i) {
                s += op.B_omega[static_cast<size_t>(i) * op.r_eff + a] *
                     op.B_omega[static_cast<size_t>(i) * op.r_eff + b];
            }
            orth_err = std::max(orth_err, std::abs(s - ((a == b) ? 1.0 : 0.0)));
        }
    }
    op.basis_orth_err = orth_err;

    // Step 3: Exact Householder Column-Pivoted QR on B^T (r_eff x n_cells)
    std::vector<double> Bt(static_cast<size_t>(op.r_eff) * static_cast<size_t>(n_cells));
    for (int i = 0; i < n_cells; ++i) {
        for (int c = 0; c < op.r_eff; ++c) {
            Bt[static_cast<size_t>(c) * n_cells + i] = op.B_omega[static_cast<size_t>(i) * op.r_eff + c];
        }
    }
    std::vector<int> sel;
    householder_col_pivoted_qr(op.r_eff, n_cells, std::move(Bt), sel);

    std::vector<uint8_t> used(static_cast<size_t>(n_cells), 0u);
    for (int idx : sel) used[static_cast<size_t>(idx)] = 1u;

    // Step 4: Greedy Singular-Value Oversampling (Peherstorfer-Drmac-Gugercin)
    const int target_samples = std::min(n_cells, op.r_eff + std::max(0, n_oversample));
    while (static_cast<int>(sel.size()) < target_samples) {
        const int p_cur = static_cast<int>(sel.size());
        std::vector<double> A_cur(static_cast<size_t>(p_cur) * static_cast<size_t>(op.r_eff));
        for (int q = 0; q < p_cur; ++q) {
            const double* brow = op.B_omega.data() + static_cast<size_t>(sel[static_cast<size_t>(q)]) * op.r_eff;
            for (int c = 0; c < op.r_eff; ++c) {
                A_cur[static_cast<size_t>(q) * op.r_eff + c] = brow[c];
            }
        }
        std::vector<double> Ua, Sa, Vta;
        svd_thin(p_cur, op.r_eff, A_cur.data(), Ua, Sa, Vta);

        const int r = op.r_eff;
        const double s_last2 = Sa[static_cast<size_t>(r - 1)] * Sa[static_cast<size_t>(r - 1)];
        const double gap = (r >= 2)
                               ? (Sa[static_cast<size_t>(r - 2)] * Sa[static_cast<size_t>(r - 2)] - s_last2)
                               : 1.0;

        int best_idx = -1;
        double best_score = -1.0;
        for (int cand = 0; cand < n_cells; ++cand) {
            if (used[static_cast<size_t>(cand)]) continue;
            const double* brow = op.B_omega.data() + static_cast<size_t>(cand) * r;
            // Project candidate row onto right singular vectors V of A_cur
            double c_norm2 = 0.0;
            double c_last  = 0.0;
            for (int m = 0; m < r; ++m) {
                const double* vm = Vta.data() + static_cast<size_t>(m) * r;
                double cm = 0.0;
                for (int k = 0; k < r; ++k) cm += vm[k] * brow[k];
                c_norm2 += cm * cm;
                if (m == r - 1) c_last = cm;
            }
            // Exact rank-1 lower-bound increment of sigma_min^2 (Peherstorfer et al. 2020)
            const double sum_gc = gap + c_norm2;
            const double disc   = std::max(0.0, sum_gc * sum_gc - 4.0 * gap * (c_last * c_last));
            const double score  = (r >= 2) ? (0.5 * (sum_gc - std::sqrt(disc))) : c_norm2;
            if (score > best_score) {
                best_score = score;
                best_idx = cand;
            }
        }
        if (best_idx < 0) break;
        sel.push_back(best_idx);
        used[static_cast<size_t>(best_idx)] = 1u;
    }

    op.n_samples  = static_cast<int>(sel.size());
    op.sample_idx = sel;
    op.sample_i.resize(static_cast<size_t>(op.n_samples));
    op.sample_j.resize(static_cast<size_t>(op.n_samples));
    for (int q = 0; q < op.n_samples; ++q) {
        op.sample_i[static_cast<size_t>(q)] = sel[static_cast<size_t>(q)] % TILE_N;
        op.sample_j[static_cast<size_t>(q)] = sel[static_cast<size_t>(q)] / TILE_N;
    }

    // Step 5: Compute A = P^T B_{Omega_e} (n_samples x r_eff), Moore-Penrose A^+, Pi = B * A^+
    std::vector<double> A(static_cast<size_t>(op.n_samples) * static_cast<size_t>(op.r_eff));
    for (int q = 0; q < op.n_samples; ++q) {
        const double* brow = op.B_omega.data() + static_cast<size_t>(sel[static_cast<size_t>(q)]) * op.r_eff;
        for (int c = 0; c < op.r_eff; ++c) {
            A[static_cast<size_t>(q) * op.r_eff + c] = brow[c];
        }
    }

    std::vector<double> Ua, Sa, Vta;
    svd_thin(op.n_samples, op.r_eff, A.data(), Ua, Sa, Vta);
    const double s_max = Sa[0];
    const double s_min = Sa[static_cast<size_t>(op.r_eff - 1)];
    op.cond_number = (s_min > 1.0e-15) ? (s_max / s_min) : std::numeric_limits<double>::infinity();

    // A^+ = V * diag(1/S) * U^T  (r_eff x n_samples)
    std::vector<double> A_pinv(static_cast<size_t>(op.r_eff) * static_cast<size_t>(op.n_samples), 0.0);
    const double pinv_tol = 1.0e-14 * std::max(1.0, s_max);
    for (int m = 0; m < op.r_eff; ++m) {
        if (Sa[static_cast<size_t>(m)] <= pinv_tol) continue;
        const double inv_s = 1.0 / Sa[static_cast<size_t>(m)];
        for (int c = 0; c < op.r_eff; ++c) {
            const double v_cm = Vta[static_cast<size_t>(m) * op.r_eff + c] * inv_s;
            for (int q = 0; q < op.n_samples; ++q) {
                A_pinv[static_cast<size_t>(c) * op.n_samples + q] +=
                    v_cm * Ua[static_cast<size_t>(q) * op.r_eff + m];
            }
        }
    }

    // Pi = B_{Omega_e} * A^+ (n_cells x n_samples)
    op.proj.assign(static_cast<size_t>(n_cells) * static_cast<size_t>(op.n_samples), 0.0);
    for (int i = 0; i < n_cells; ++i) {
        const double* bi = op.B_omega.data() + static_cast<size_t>(i) * op.r_eff;
        double* pi_row   = op.proj.data() + static_cast<size_t>(i) * op.n_samples;
        for (int c = 0; c < op.r_eff; ++c) {
            const double bic = bi[c];
            const double* ap_row = A_pinv.data() + static_cast<size_t>(c) * op.n_samples;
            for (int q = 0; q < op.n_samples; ++q) {
                pi_row[q] += bic * ap_row[q];
            }
        }
    }

    // Quadrature weights w_q = sum_n Pi(n, q); verify |sum w_q - n_cells| < 1e-12
    op.quad_weights.assign(static_cast<size_t>(op.n_samples), 0.0);
    double w_sum = 0.0;
    for (int q = 0; q < op.n_samples; ++q) {
        double wq = 0.0;
        for (int i = 0; i < n_cells; ++i) {
            wq += op.proj[static_cast<size_t>(i) * op.n_samples + q];
        }
        op.quad_weights[static_cast<size_t>(q)] = wq;
        w_sum += wq;
    }
    op.weight_sum_err = std::abs(w_sum - static_cast<double>(n_cells));
    op.valid = std::isfinite(op.cond_number) && (op.cond_number < 1.0e6);
    return op;
}

// Convenience builder: evaluate integer-unsheared Tucker spatial basis U(u,a)*V(j_tilde,b)
// directly onto the 256 physical cell centers of Omega_e and run pinned-constant oversampled Q-DEIM.
inline QDeimOperator build_pinned_qdeim_from_tucker(const TuckerGroupData& grp,
                                                    const ShearGeometry& shear,
                                                    int r_max = 18,
                                                    int n_oversample = 2,
                                                    double sv_rel_tol = 1.0e-3) {
    if (!grp.allocated || grp.is_raw || grp.r_par <= 0 || grp.r_perp <= 0) {
        return build_pinned_qdeim(256, 0, nullptr, 1, 0);
    }

    const int rp = grp.r_par;
    const int rq = grp.r_perp;
    const int n_cand = rp * rq;
    std::vector<double> M_cand(static_cast<size_t>(256) * static_cast<size_t>(n_cand), 0.0);

    for (int j = 0; j < TILE_N; ++j) {
        for (int i = 0; i < TILE_N; ++i) {
            int u = 0, jt = 0;
            forward_integer_shear(i, j, shear.tau, shear.swap_xy, u, jt);
            const int cell = j * TILE_N + i;
            int col = 0;
            for (int a = 0; a < rp; ++a) {
                const double ua = grp.U[static_cast<size_t>(u) * rp + a];
                for (int b = 0; b < rq; ++b) {
                    M_cand[static_cast<size_t>(cell) * n_cand + col] =
                        ua * grp.V[static_cast<size_t>(jt) * rq + b];
                    ++col;
                }
            }
        }
    }

    return build_pinned_qdeim(256, n_cand, M_cand.data(), r_max, n_oversample, sv_rel_tol);
}

}  // namespace echo::gale
