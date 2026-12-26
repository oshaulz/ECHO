#pragma once

#include "core/types.hpp"
#include "dynamics/gale/gale_types.hpp"
#include "dynamics/gale/gale_vertical.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace echo::gale {

// =============================================================================
// 1. Slab Partitioning & Variable Group Constants (GALE_ARCHITECTURE Sec. 2.2)
// =============================================================================
inline constexpr int N_GROUP_A = 7;  // FP32 dynamics: rho', rho*u, rho*v, rho*w, rho*th', rho*qv, rho*tke
inline constexpr int N_GROUP_B = 8;  // BF16 P3 hydrometeors: rho*qc, nc, qr, nr, qi, qir, bir, ni

// Compute 3 dynamically decoupled vertical slab bounds for arbitrary nz.
// For nz == 60, returns exact (16, 24, 20): PBL (0..15), mid/upper trop (16..39), strat (40..59).
inline void compute_slab_bounds(int nz, int k_start[N_SLABS], int k_len[N_SLABS]) {
    if (nz == 60) {
        k_len[0] = 16;
        k_len[1] = 24;
        k_len[2] = 20;
    } else if (nz <= 0) {
        k_len[0] = k_len[1] = k_len[2] = 0;
    } else if (nz < N_SLABS) {
        for (int s = 0; s < N_SLABS; ++s) k_len[s] = (s < nz) ? 1 : 0;
    } else {
        int n0 = std::max(1, static_cast<int>(std::llround(static_cast<double>(nz) * (16.0 / 60.0))));
        int n1 = std::max(1, static_cast<int>(std::llround(static_cast<double>(nz) * (24.0 / 60.0))));
        int n2 = nz - n0 - n1;
        while (n2 < 1) {
            if (n1 >= n0 && n1 > 1) {
                --n1;
                ++n2;
            } else if (n0 > 1) {
                --n0;
                ++n2;
            } else {
                break;
            }
        }
        k_len[0] = n0;
        k_len[1] = n1;
        k_len[2] = n2;
    }
    k_start[0] = 0;
    for (int s = 1; s < N_SLABS; ++s) {
        k_start[s] = k_start[s - 1] + k_len[s - 1];
    }
}

// =============================================================================
// 2. Pure C++20 FP64 Thin SVD (Built on Jacobi Symmetric Eigensolver, Zero LAPACK)
//    Computes A (m x n, row-major) = U (m x k) * diag(S) * Vt (k x n), k = min(m, n)
// =============================================================================
inline void svd_thin(int m, int n, const double* A,
                     std::vector<double>& U,
                     std::vector<double>& S,
                     std::vector<double>& Vt) {
    const int k = std::min(m, n);
    U.assign(static_cast<size_t>(m) * static_cast<size_t>(k), 0.0);
    S.assign(static_cast<size_t>(k), 0.0);
    Vt.assign(static_cast<size_t>(k) * static_cast<size_t>(n), 0.0);
    if (k <= 0) return;

    if (m <= n) {
        // Form symmetric Gram matrix G = A * A^T (m x m)
        std::vector<double> G(static_cast<size_t>(m) * static_cast<size_t>(m), 0.0);
        for (int i = 0; i < m; ++i) {
            const double* ai = A + static_cast<size_t>(i) * n;
            for (int j = i; j < m; ++j) {
                const double* aj = A + static_cast<size_t>(j) * n;
                double acc = 0.0;
                for (int c = 0; c < n; ++c) acc += ai[c] * aj[c];
                G[static_cast<size_t>(i) * m + j] = acc;
                G[static_cast<size_t>(j) * m + i] = acc;
            }
        }

        std::vector<double> evals, evecs;
        jacobi_symmetric_eigen(m, G, evals, evecs);

        std::vector<int> perm(static_cast<size_t>(m));
        std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(), [&](int a, int b) {
            return evals[static_cast<size_t>(a)] > evals[static_cast<size_t>(b)];
        });

        for (int r = 0; r < k; ++r) {
            const int src = perm[static_cast<size_t>(r)];
            const double sig = std::sqrt(std::max(0.0, evals[static_cast<size_t>(src)]));
            S[static_cast<size_t>(r)] = sig;
            for (int i = 0; i < m; ++i) {
                U[static_cast<size_t>(i) * k + r] = evecs[static_cast<size_t>(i) * m + src];
            }
        }

        // Compute V^T rows: v_r = A^T u_r / sigma_r with 2-pass MGS re-orthogonalization
        const double sig_tol = 1.0e-14 * std::max(1.0, S[0]);
        for (int r = 0; r < k; ++r) {
            double* vr = Vt.data() + static_cast<size_t>(r) * n;
            if (S[static_cast<size_t>(r)] > sig_tol) {
                const double inv_s = 1.0 / S[static_cast<size_t>(r)];
                for (int c = 0; c < n; ++c) {
                    double acc = 0.0;
                    for (int i = 0; i < m; ++i) {
                        acc += A[static_cast<size_t>(i) * n + c] * U[static_cast<size_t>(i) * k + r];
                    }
                    vr[c] = acc * inv_s;
                }
            } else {
                // Pick canonical basis vector most orthogonal to previous rows
                int best_c = r % n;
                double best_proj = std::numeric_limits<double>::max();
                for (int c = 0; c < n; ++c) {
                    double p2 = 0.0;
                    for (int p = 0; p < r; ++p) {
                        const double vp = Vt[static_cast<size_t>(p) * n + c];
                        p2 += vp * vp;
                    }
                    if (p2 < best_proj) {
                        best_proj = p2;
                        best_c = c;
                    }
                }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
                std::fill(vr, vr + n, 0.0);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
                vr[best_c] = 1.0;
            }
            for (int pass = 0; pass < 2; ++pass) {
                for (int p = 0; p < r; ++p) {
                    const double* vp = Vt.data() + static_cast<size_t>(p) * n;
                    double dot = 0.0;
                    for (int c = 0; c < n; ++c) dot += vr[c] * vp[c];
                    for (int c = 0; c < n; ++c) vr[c] -= dot * vp[c];
                }
            }
            double nrm = 0.0;
            for (int c = 0; c < n; ++c) nrm += vr[c] * vr[c];
            nrm = std::sqrt(nrm);
            if (nrm > 1.0e-30) {
                const double inv_n = 1.0 / nrm;
                for (int c = 0; c < n; ++c) vr[c] *= inv_n;
            }
        }
    } else {
        // m > n: form symmetric Gram matrix G = A^T * A (n x n)
        std::vector<double> G(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = i; j < n; ++j) {
                double acc = 0.0;
                for (int r = 0; r < m; ++r) {
                    acc += A[static_cast<size_t>(r) * n + i] * A[static_cast<size_t>(r) * n + j];
                }
                G[static_cast<size_t>(i) * n + j] = acc;
                G[static_cast<size_t>(j) * n + i] = acc;
            }
        }

        std::vector<double> evals, evecs;
        jacobi_symmetric_eigen(n, G, evals, evecs);

        std::vector<int> perm(static_cast<size_t>(n));
        std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(), [&](int a, int b) {
            return evals[static_cast<size_t>(a)] > evals[static_cast<size_t>(b)];
        });

        for (int r = 0; r < k; ++r) {
            const int src = perm[static_cast<size_t>(r)];
            const double sig = std::sqrt(std::max(0.0, evals[static_cast<size_t>(src)]));
            S[static_cast<size_t>(r)] = sig;
            for (int c = 0; c < n; ++c) {
                Vt[static_cast<size_t>(r) * n + c] = evecs[static_cast<size_t>(c) * n + src];
            }
        }

        // Compute U columns: u_r = A v_r / sigma_r with 2-pass MGS re-orthogonalization
        const double sig_tol = 1.0e-14 * std::max(1.0, S[0]);
        for (int r = 0; r < k; ++r) {
            const double* vr = Vt.data() + static_cast<size_t>(r) * n;
            if (S[static_cast<size_t>(r)] > sig_tol) {
                const double inv_s = 1.0 / S[static_cast<size_t>(r)];
                for (int i = 0; i < m; ++i) {
                    double acc = 0.0;
                    const double* ai = A + static_cast<size_t>(i) * n;
                    for (int c = 0; c < n; ++c) acc += ai[c] * vr[c];
                    U[static_cast<size_t>(i) * k + r] = acc * inv_s;
                }
            } else {
                int best_i = r % m;
                double best_proj = std::numeric_limits<double>::max();
                for (int i = 0; i < m; ++i) {
                    double p2 = 0.0;
                    for (int p = 0; p < r; ++p) {
                        const double up = U[static_cast<size_t>(i) * k + p];
                        p2 += up * up;
                    }
                    if (p2 < best_proj) {
                        best_proj = p2;
                        best_i = i;
                    }
                }
                for (int i = 0; i < m; ++i) U[static_cast<size_t>(i) * k + r] = 0.0;
                U[static_cast<size_t>(best_i) * k + r] = 1.0;
            }
            for (int pass = 0; pass < 2; ++pass) {
                for (int p = 0; p < r; ++p) {
                    double dot = 0.0;
                    for (int i = 0; i < m; ++i) {
                        dot += U[static_cast<size_t>(i) * k + r] * U[static_cast<size_t>(i) * k + p];
                    }
                    for (int i = 0; i < m; ++i) {
                        U[static_cast<size_t>(i) * k + r] -= dot * U[static_cast<size_t>(i) * k + p];
                    }
                }
            }
            double nrm = 0.0;
            for (int i = 0; i < m; ++i) {
                const double ui = U[static_cast<size_t>(i) * k + r];
                nrm += ui * ui;
            }
            nrm = std::sqrt(nrm);
            if (nrm > 1.0e-30) {
                const double inv_n = 1.0 / nrm;
                for (int i = 0; i < m; ++i) U[static_cast<size_t>(i) * k + r] *= inv_n;
            }
        }
    }
}

// =============================================================================
// 3. Structure Tensor & Exact Lossless Integer-Pixel Padded Shear Bijection
//    Matches GALE_ARCHITECTURE Section 2.2 (Eqs. 5-6)
// =============================================================================
struct ShearGeometry {
    double Txx        = 0.0;
    double Txy        = 0.0;
    double Tyy        = 0.0;
    double anisotropy = 0.0;    // (lam1 - lam2) / (lam1 + lam2) in [0, 1]
    double tx         = 1.0;    // Along-front unit tangent x-component
    double ty         = 0.0;    // Along-front unit tangent y-component
    double tau        = 0.0;    // Shear slope in [-1, 1]
    bool   swap_xy    = false;  // True when |t_y| > |t_x|
};

// Exact integer pixel shift: round(tau * (u - 7.5)) in [-8, 8] for u in [0, 15], tau in [-1, 1]
ECHO_INLINE int integer_shear_shift(int u, double tau) {
    const double val = tau * (static_cast<double>(u) - 7.5);
    const int s = (val >= 0.0) ? static_cast<int>(val + 0.5) : -static_cast<int>(-val + 0.5);
    return (s < -8) ? -8 : ((s > 8) ? 8 : s);
}

// Forward bijection: physical (i, j) in [0,15]^2 -> padded (u, j_tilde) in [0,15] x [0,31]
ECHO_INLINE void forward_integer_shear(int i, int j, double tau, bool swap_xy,
                                       int& u_out, int& j_tilde_out) {
    const int u = swap_xy ? j : i;
    const int v = swap_xy ? i : j;
    u_out       = u;
    j_tilde_out = v - integer_shear_shift(u, tau) + 8;
}

// Inverse lookup: padded (u, j_tilde) in [0,15] x [0,31] -> canonical tile-relative (i_rel, j_rel)
// (i_rel, j_rel) lies in [0,15]^2 for interior cells, and in [-8,23] for read-only neighbor halo padding.
ECHO_INLINE void inverse_integer_shear_coord(int u, int j_tilde, double tau, bool swap_xy,
                                             int& i_rel_out, int& j_rel_out) {
    const int v_rel = j_tilde - 8 + integer_shear_shift(u, tau);
    i_rel_out = swap_xy ? v_rel : u;
    j_rel_out = swap_xy ? u : v_rel;
}

// Extract along-front tangent (tx, ty), slope tau in [-1, 1], and swap_xy from 2x2 structure tensor
inline ShearGeometry solve_structure_tensor(double Txx, double Txy, double Tyy) {
    ShearGeometry sg;
    sg.Txx = Txx;
    sg.Txy = Txy;
    sg.Tyy = Tyy;

    const double tr = Txx + Tyy;
    if (tr <= 1.0e-30) return sg;

    const double diff = Txx - Tyy;
    const double disc = std::hypot(diff, 2.0 * Txy);
    const double lam1 = 0.5 * (tr + disc);  // Dominant cross-front gradient eigenvalue
    const double lam2 = std::max(0.0, 0.5 * (tr - disc));  // Along-front tangent eigenvalue
    sg.anisotropy = (lam1 > 0.0) ? ((lam1 - lam2) / (lam1 + lam2)) : 0.0;

    if (sg.anisotropy < 0.05) {
        sg.tx = 1.0;
        sg.ty = 0.0;
        sg.tau = 0.0;
        sg.swap_xy = false;
        return sg;
    }

    // Dominant gradient eigenvector g = (gx, gy) for eigenvalue lam1
    double gx = 1.0;
    double gy = 0.0;
    if (std::abs(Txy) > 1.0e-30 * tr) {
        gx = lam1 - Tyy;
        gy = Txy;
    } else if (Tyy > Txx) {
        gx = 0.0;
        gy = 1.0;
    }
    const double gn = std::hypot(gx, gy);
    if (gn > 1.0e-30) {
        gx /= gn;
        gy /= gn;
    }

    // Along-front tangent t is orthogonal to gradient g: t = (-gy, gx)
    sg.tx = -gy;
    sg.ty =  gx;
    if (std::abs(sg.ty) > std::abs(sg.tx)) {
        sg.swap_xy = true;
        sg.tau = std::max(-1.0, std::min(1.0, sg.tx / sg.ty));
    } else {
        sg.swap_xy = false;
        sg.tau = std::max(-1.0, std::min(1.0, sg.ty / sg.tx));
    }
    return sg;
}

// Accumulate structure tensor T_{e,s} over a 16x16xnz_s tile-slab from multi-variable physical array
// Layout of phys_tile: [v * (16 * 16 * nz_s) + l * 256 + j * 16 + i]
inline ShearGeometry compute_slab_structure_tensor(const double* phys_tile,
                                                   int n_vars, int nz_s,
                                                   const double* var_weights = nullptr,
                                                   const double* h_topo_tile = nullptr,
                                                   const double* land_mask_tile = nullptr,
                                                   double topo_weight = 0.0,
                                                   double land_weight = 0.0) {
    double Txx = 0.0;
    double Txy = 0.0;
    double Tyy = 0.0;
    const size_t stride_v = static_cast<size_t>(nz_s) * 256u;

    for (int v = 0; v < n_vars; ++v) {
        const double wv = var_weights ? var_weights[v] : 1.0;
        if (wv <= 0.0) continue;
        const double* fv = phys_tile + static_cast<size_t>(v) * stride_v;

        // Scale-invariant normalization per variable so velocities, theta', qv contribute evenly
        double var_e = 0.0;
        for (int l = 0; l < nz_s; ++l) {
            const double* fl = fv + static_cast<size_t>(l) * 256u;
            double mean = 0.0;
            for (int n = 0; n < 256; ++n) mean += fl[n];
            mean *= (1.0 / 256.0);
            for (int n = 0; n < 256; ++n) {
                const double d = fl[n] - mean;
                var_e += d * d;
            }
        }
        if (var_e <= 1.0e-30) continue;
        const double inv_e = wv / var_e;

        for (int l = 0; l < nz_s; ++l) {
            const double* fl = fv + static_cast<size_t>(l) * 256u;
            for (int j = 0; j < TILE_N; ++j) {
                const int jm = std::max(0, j - 1);
                const int jp = std::min(TILE_N - 1, j + 1);
                const double inv_dy = 1.0 / static_cast<double>(jp - jm);
                for (int i = 0; i < TILE_N; ++i) {
                    const int im = std::max(0, i - 1);
                    const int ip = std::min(TILE_N - 1, i + 1);
                    const double inv_dx = 1.0 / static_cast<double>(ip - im);
                    const double gx = (fl[j * TILE_N + ip] - fl[j * TILE_N + im]) * inv_dx;
                    const double gy = (fl[jp * TILE_N + i] - fl[jm * TILE_N + i]) * inv_dy;
                    Txx += inv_e * gx * gx;
                    Txy += inv_e * gx * gy;
                    Tyy += inv_e * gy * gy;
                }
            }
        }
    }

    auto add_2d_field = [&](const double* f2d, double wt) {
        if (!f2d || wt <= 0.0) return;
        double mean = 0.0;
        for (int n = 0; n < 256; ++n) mean += f2d[n];
        mean *= (1.0 / 256.0);
        double var_e = 0.0;
        for (int n = 0; n < 256; ++n) {
            const double d = f2d[n] - mean;
            var_e += d * d;
        }
        if (var_e <= 1.0e-30) return;
        const double inv_e = wt / var_e;
        for (int j = 0; j < TILE_N; ++j) {
            const int jm = std::max(0, j - 1);
            const int jp = std::min(TILE_N - 1, j + 1);
            const double inv_dy = 1.0 / static_cast<double>(jp - jm);
            for (int i = 0; i < TILE_N; ++i) {
                const int im = std::max(0, i - 1);
                const int ip = std::min(TILE_N - 1, i + 1);
                const double inv_dx = 1.0 / static_cast<double>(ip - im);
                const double gx = (f2d[j * TILE_N + ip] - f2d[j * TILE_N + im]) * inv_dx;
                const double gy = (f2d[jp * TILE_N + i] - f2d[jm * TILE_N + i]) * inv_dy;
                Txx += inv_e * gx * gx;
                Txy += inv_e * gx * gy;
                Tyy += inv_e * gy * gy;
            }
        }
    };

    add_2d_field(h_topo_tile, topo_weight);
    add_2d_field(land_mask_tile, land_weight);

    return solve_structure_tensor(Txx, Txy, Tyy);
}

// =============================================================================
// 4. 3-Slab, 2-Group Lossless Integer-Shear Tucker Compression Engine
// =============================================================================
enum class SlabRegime : uint8_t {
    Calm  = 0,
    Front = 1,
    Raw   = 2
};

struct TuckerGroupData {
    int  n_vars    = 0;
    int  nz_s      = 0;
    int  r_par     = 0;
    int  r_perp    = 0;
    int  r_z       = 0;
    bool is_bf16   = false;
    bool is_raw    = false;
    bool allocated = false;

    // Raw storage (when is_raw == true): [v * nz_s * 256 + l * 256 + j * 16 + i]
    std::vector<float>    raw_fp32;
    std::vector<BFloat16> raw_bf16;

    // Compressed Tucker storage (when is_raw == false && allocated == true):
    //   U  : [16 * r_par]    along-front basis
    //   V  : [32 * r_perp]   cross-front basis on padded 32-wide frame
    //   Fz : [nz_s * r_z]    vertical slab basis
    //   core : [n_vars * r_par * r_perp * r_z]
    std::vector<double>  U;
    std::vector<double>  V;
    std::vector<double>  Fz;
    std::vector<double>  core;

    // Exact per-level physical-square mean, conservation offset, and non-leaking Zhang-Shu limiter
    std::vector<double>  level_mean;    // [n_vars * nz_s]
    std::vector<double>  c0_offset;     // [n_vars * nz_s]
    std::vector<double>  theta_lim;     // [n_vars * nz_s] in [0, 1]
    std::vector<uint8_t> is_dry_level;  // [n_vars * nz_s] 1 => dry level (identically 0.0!)
    std::vector<uint8_t> is_nonneg;     // [n_vars]

    size_t compressed_bytes() const {
        if (!allocated) return 0u;
        const size_t elem_b = is_bf16 ? sizeof(BFloat16) : sizeof(float);
        if (is_raw) {
            return static_cast<size_t>(n_vars) * static_cast<size_t>(nz_s) * 256u * elem_b;
        }
        const size_t n_u   = static_cast<size_t>(TILE_N) * static_cast<size_t>(r_par);
        const size_t n_v   = static_cast<size_t>(PAD_N) * static_cast<size_t>(r_perp);
        const size_t n_fz  = static_cast<size_t>(nz_s) * static_cast<size_t>(r_z);
        const size_t n_g   = static_cast<size_t>(n_vars) * static_cast<size_t>(r_par) *
                             static_cast<size_t>(r_perp) * static_cast<size_t>(r_z);
        const size_t n_lvl = static_cast<size_t>(n_vars) * static_cast<size_t>(nz_s);
        // Basis factors + core in group precision + FP32 per-level mean/offset + BF16 limiter
        return (n_u + n_v + n_fz + n_g) * elem_b + n_lvl * (2u * sizeof(float) + sizeof(BFloat16));
    }

    size_t raw_bytes_equivalent() const {
        const size_t elem_b = is_bf16 ? sizeof(BFloat16) : sizeof(float);
        return static_cast<size_t>(n_vars) * static_cast<size_t>(nz_s) * 256u * elem_b;
    }
};

struct GaleSlabTile {
    int           k_start = 0;
    int           nz_s    = 0;
    SlabRegime    regime  = SlabRegime::Calm;
    ShearGeometry shear;
    double        max_rh  = 0.0;
    double        sfc_flux_cv = 0.0;
    int           qdeim_cols  = 256;

    TuckerGroupData group_a;  // 7 FP32 dynamics fields
    TuckerGroupData group_b;  // 8 BF16 P3 hydrometeors (unallocated on dry slabs)
};

struct GaleCompressionStats {
    int    n_slabs_total      = 0;
    int    n_slabs_calm       = 0;
    int    n_slabs_front      = 0;
    int    n_slabs_raw        = 0;
    double pct_calm           = 0.0;
    double pct_front          = 0.0;
    double pct_raw            = 0.0;
    double active_3d_col_frac = 1.0;  // Weighted across all slabs/levels
    size_t raw_bytes          = 0;
    size_t compressed_bytes   = 0;
    double compression_ratio  = 1.0;
};

struct TuckerCompressOptions {
    double eps_frob         = 1.0e-2;   // Cumulative Frobenius tail truncation threshold
    double rh_guard_thresh  = 0.95;     // Automatic promotion to Raw when max RH > 0.95
    double flux_var_thresh  = 0.35;     // Automatic promotion of Slab 0 on high sub-tile flux CV
    int    max_r_par        = 6;        // Max compressed along-front rank before promoting to Raw
    int    max_r_perp       = 10;       // Max compressed cross-front rank before promoting to Raw
    int    max_r_z          = 12;       // Max compressed vertical rank before promoting to Raw
    double dry_thresh       = 1.0e-15;  // Level mean threshold below which Group B is strictly dry
    bool   force_compress   = false;    // Diagnostic option to prevent auto-Raw promotion in unit tests
};

// Choose minimal rank r in [1, max_r] so sqrt(sum_{k >= r} eig_k) <= tol * sqrt(sum eig)
inline int choose_frob_rank(const std::vector<double>& evals_desc, double tol, int max_r) {
    const int n = static_cast<int>(evals_desc.size());
    if (n <= 0) return 0;
    double total = 0.0;
    for (int i = 0; i < n; ++i) total += std::max(0.0, evals_desc[static_cast<size_t>(i)]);
    if (total <= 1.0e-30) return 1;

    const double target_tail2 = (tol * tol) * total;
    double tail2 = 0.0;
    int r = n;
    for (int i = n - 1; i >= 1; --i) {
        const double ev = std::max(0.0, evals_desc[static_cast<size_t>(i)]);
        if (tail2 + ev <= target_tail2) {
            tail2 += ev;
            r = i;
        } else {
            break;
        }
    }
    return std::max(1, std::min(r, max_r));
}

// Build exact lossless padded sheared tensor [n_vars, nz_s, 16, 32] from a reader callback
//   reader(int v, int i_rel, int j_rel, int l) -> double
// where (i_rel, j_rel) in [0,15]^2 are interior tile cells and outside [0,15]^2 are read-only halo cells.
template <typename ReaderFn>
inline void build_sheared_padded_tensor(int n_vars, int nz_s,
                                        const ShearGeometry& shear,
                                        ReaderFn&& reader,
                                        std::vector<double>& sheared_out) {
    const size_t stride_l = static_cast<size_t>(TILE_N) * static_cast<size_t>(PAD_N);  // 512
    const size_t stride_v = static_cast<size_t>(nz_s) * stride_l;
    sheared_out.assign(static_cast<size_t>(n_vars) * stride_v, 0.0);

    for (int v = 0; v < n_vars; ++v) {
        double* dst_v = sheared_out.data() + static_cast<size_t>(v) * stride_v;
        for (int l = 0; l < nz_s; ++l) {
            double* dst_l = dst_v + static_cast<size_t>(l) * stride_l;
            for (int u = 0; u < TILE_N; ++u) {
                for (int jt = 0; jt < PAD_N; ++jt) {
                    int ir = 0, jr = 0;
                    inverse_integer_shear_coord(u, jt, shear.tau, shear.swap_xy, ir, jr);
                    dst_l[static_cast<size_t>(u) * PAD_N + jt] = reader(v, ir, jr, l);
                }
            }
        }
    }
}

// Exact lossless inverse shear back onto physical 16x16xnz_s tile:
// Layout out: [v * nz_s * 256 + l * 256 + j * 16 + i]
inline void unshear_padded_tensor(int n_vars, int nz_s,
                                  const ShearGeometry& shear,
                                  const double* sheared_in,
                                  std::vector<double>& phys_out) {
    const size_t stride_l_sh = static_cast<size_t>(TILE_N) * static_cast<size_t>(PAD_N);
    const size_t stride_v_sh = static_cast<size_t>(nz_s) * stride_l_sh;
    const size_t stride_v_ph = static_cast<size_t>(nz_s) * 256u;
    phys_out.assign(static_cast<size_t>(n_vars) * stride_v_ph, 0.0);

    for (int v = 0; v < n_vars; ++v) {
        const double* src_v = sheared_in + static_cast<size_t>(v) * stride_v_sh;
        double* dst_v       = phys_out.data() + static_cast<size_t>(v) * stride_v_ph;
        for (int l = 0; l < nz_s; ++l) {
            const double* src_l = src_v + static_cast<size_t>(l) * stride_l_sh;
            double* dst_l       = dst_v + static_cast<size_t>(l) * 256u;
            for (int j = 0; j < TILE_N; ++j) {
                for (int i = 0; i < TILE_N; ++i) {
                    int u = 0, jt = 0;
                    forward_integer_shear(i, j, shear.tau, shear.swap_xy, u, jt);
                    dst_l[j * TILE_N + i] = src_l[u * PAD_N + jt];
                }
            }
        }
    }
}

// Compress one variable group (Group A FP32 or Group B BF16) using HOSVD on the integer-sheared
// padded 16x32xnz_s frame, with exact per-level physical-square conservation offset c_{0,l}^{(v)}
// and non-leaking Zhang-Shu positivity limiter theta_{e,l}^{(v)}.
template <typename ReaderFn>
inline void compress_tucker_group(TuckerGroupData& grp,
                                  int n_vars, int nz_s,
                                  bool is_bf16,
                                  const std::vector<uint8_t>& is_nonneg,
                                  const ShearGeometry& shear,
                                  ReaderFn&& reader,
                                  const TuckerCompressOptions& opts,
                                  bool promote_to_raw) {
    grp = TuckerGroupData{};
    grp.n_vars    = n_vars;
    grp.nz_s      = nz_s;
    grp.is_bf16   = is_bf16;
    grp.is_nonneg = is_nonneg;
    if (n_vars <= 0 || nz_s <= 0) return;

    const size_t n_lvl   = static_cast<size_t>(n_vars) * static_cast<size_t>(nz_s);
    const size_t n_phys  = n_lvl * 256u;

    // Extract canonical physical square [v, l, j, i] and per-level means
    std::vector<double> phys(n_phys, 0.0);
    grp.level_mean.assign(n_lvl, 0.0);
    grp.c0_offset.assign(n_lvl, 0.0);
    grp.theta_lim.assign(n_lvl, 1.0);
    grp.is_dry_level.assign(n_lvl, 0u);

    bool any_active_in_group = false;
    for (int v = 0; v < n_vars; ++v) {
        for (int l = 0; l < nz_s; ++l) {
            double mean = 0.0;
            double max_abs = 0.0;
            double* dst = phys.data() + (static_cast<size_t>(v) * nz_s + l) * 256u;
            for (int j = 0; j < TILE_N; ++j) {
                for (int i = 0; i < TILE_N; ++i) {
                    const double val = reader(v, i, j, l);
                    dst[j * TILE_N + i] = val;
                    mean += val;
                    max_abs = std::max(max_abs, std::abs(val));
                }
            }
            mean *= (1.0 / 256.0);
            const size_t lidx = static_cast<size_t>(v) * nz_s + l;
            grp.level_mean[lidx] = mean;
            if (is_nonneg[static_cast<size_t>(v)] && (mean <= opts.dry_thresh || max_abs <= opts.dry_thresh)) {
                grp.is_dry_level[lidx] = 1u;
                grp.theta_lim[lidx] = 0.0;
                grp.level_mean[lidx] = 0.0;
            } else if (max_abs > opts.dry_thresh) {
                any_active_in_group = true;
            }
        }
    }

    // Group B stays completely unallocated on dry slabs (0 bytes VRAM!)
    if (is_bf16 && !any_active_in_group) {
        grp.allocated = false;
        grp.is_raw = false;
        return;
    }

    grp.allocated = true;

    auto store_raw = [&]() {
        grp.is_raw = true;
        grp.r_par  = TILE_N;
        grp.r_perp = TILE_N;
        grp.r_z    = nz_s;
        if (is_bf16) {
            grp.raw_bf16.resize(n_phys);
            for (size_t idx = 0; idx < n_phys; ++idx) {
                grp.raw_bf16[idx] = BFloat16(static_cast<float>(phys[idx]));
            }
        } else {
            grp.raw_fp32.resize(n_phys);
            for (size_t idx = 0; idx < n_phys; ++idx) {
                grp.raw_fp32[idx] = static_cast<float>(phys[idx]);
            }
        }
    };

    if (promote_to_raw && !opts.force_compress) {
        store_raw();
        return;
    }

    // Build exact lossless padded sheared anomaly tensor dQ[v, l, u, jt]
    std::vector<double> sheared;
    build_sheared_padded_tensor(n_vars, nz_s, shear, reader, sheared);
    const size_t stride_l_sh = static_cast<size_t>(TILE_N) * static_cast<size_t>(PAD_N);
    const size_t stride_v_sh = static_cast<size_t>(nz_s) * stride_l_sh;

    std::vector<double> var_scale(static_cast<size_t>(n_vars), 1.0);
    for (int v = 0; v < n_vars; ++v) {
        double* sv = sheared.data() + static_cast<size_t>(v) * stride_v_sh;
        double nrm2 = 0.0;
        for (int l = 0; l < nz_s; ++l) {
            const double mu = grp.level_mean[static_cast<size_t>(v) * nz_s + l];
            double* sl = sv + static_cast<size_t>(l) * stride_l_sh;
            for (size_t p = 0; p < stride_l_sh; ++p) {
                sl[p] -= mu;
                nrm2 += sl[p] * sl[p];
            }
        }
        var_scale[static_cast<size_t>(v)] = (nrm2 > 1.0e-30) ? (1.0 / std::sqrt(nrm2)) : 0.0;
    }

    // Form 3 tiny symmetric mode Gram matrices: Gu (16x16), Gv (32x32), Gz (nz_s x nz_s)
    std::vector<double> Gu(TILE_N * TILE_N, 0.0);
    std::vector<double> Gv(PAD_N * PAD_N, 0.0);
    std::vector<double> Gz(static_cast<size_t>(nz_s) * static_cast<size_t>(nz_s), 0.0);

    for (int v = 0; v < n_vars; ++v) {
        const double sc2 = var_scale[static_cast<size_t>(v)] * var_scale[static_cast<size_t>(v)];
        if (sc2 <= 0.0) continue;
        const double* sv = sheared.data() + static_cast<size_t>(v) * stride_v_sh;

        // Mode-1 (u in 0..15) and Mode-2 (jt in 0..31)
        for (int l = 0; l < nz_s; ++l) {
            const double* sl = sv + static_cast<size_t>(l) * stride_l_sh;
            for (int u1 = 0; u1 < TILE_N; ++u1) {
                const double* r1 = sl + u1 * PAD_N;
                for (int u2 = u1; u2 < TILE_N; ++u2) {
                    const double* r2 = sl + u2 * PAD_N;
                    double acc = 0.0;
                    for (int jt = 0; jt < PAD_N; ++jt) acc += r1[jt] * r2[jt];
                    Gu[u1 * TILE_N + u2] += sc2 * acc;
                }
            }
            for (int j1 = 0; j1 < PAD_N; ++j1) {
                for (int j2 = j1; j2 < PAD_N; ++j2) {
                    double acc = 0.0;
                    for (int u = 0; u < TILE_N; ++u) acc += sl[u * PAD_N + j1] * sl[u * PAD_N + j2];
                    Gv[j1 * PAD_N + j2] += sc2 * acc;
                }
            }
        }

        // Mode-3 (l in 0..nz_s-1)
        for (int l1 = 0; l1 < nz_s; ++l1) {
            const double* s1 = sv + static_cast<size_t>(l1) * stride_l_sh;
            for (int l2 = l1; l2 < nz_s; ++l2) {
                const double* s2 = sv + static_cast<size_t>(l2) * stride_l_sh;
                double acc = 0.0;
                for (size_t p = 0; p < stride_l_sh; ++p) acc += s1[p] * s2[p];
                Gz[static_cast<size_t>(l1) * nz_s + l2] += sc2 * acc;
            }
        }
    }

    for (int i = 0; i < TILE_N; ++i)
        for (int j = i + 1; j < TILE_N; ++j) Gu[j * TILE_N + i] = Gu[i * TILE_N + j];
    for (int i = 0; i < PAD_N; ++i)
        for (int j = i + 1; j < PAD_N; ++j) Gv[j * PAD_N + i] = Gv[i * PAD_N + j];
    for (int i = 0; i < nz_s; ++i)
        for (int j = i + 1; j < nz_s; ++j) Gz[static_cast<size_t>(j) * nz_s + i] = Gz[static_cast<size_t>(i) * nz_s + j];

    auto factor_mode = [&](int dim, std::vector<double>& G, double mode_tol, int max_r,
                           std::vector<double>& F_out, int& r_out) {
        std::vector<double> evals, evecs;
        jacobi_symmetric_eigen(dim, G, evals, evecs);
        std::vector<int> perm(static_cast<size_t>(dim));
        std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(), [&](int a, int b) {
            return evals[static_cast<size_t>(a)] > evals[static_cast<size_t>(b)];
        });
        std::vector<double> ev_desc(static_cast<size_t>(dim));
        for (int i = 0; i < dim; ++i) ev_desc[static_cast<size_t>(i)] = evals[static_cast<size_t>(perm[static_cast<size_t>(i)])];
        r_out = choose_frob_rank(ev_desc, mode_tol, std::min(dim, max_r));
        F_out.assign(static_cast<size_t>(dim) * static_cast<size_t>(r_out), 0.0);
        for (int r = 0; r < r_out; ++r) {
            const int src = perm[static_cast<size_t>(r)];
            for (int i = 0; i < dim; ++i) {
                F_out[static_cast<size_t>(i) * r_out + r] = evecs[static_cast<size_t>(i) * dim + src];
            }
        }
    };

    const double mode_tol = opts.eps_frob / std::sqrt(3.0);
    factor_mode(TILE_N, Gu, mode_tol, opts.force_compress ? TILE_N : opts.max_r_par, grp.U, grp.r_par);
    factor_mode(PAD_N,  Gv, mode_tol, opts.force_compress ? PAD_N  : opts.max_r_perp, grp.V, grp.r_perp);
    factor_mode(nz_s,   Gz, mode_tol, opts.force_compress ? nz_s   : opts.max_r_z, grp.Fz, grp.r_z);

    // Auto-promote to raw if rank exceeds threshold or compression offers < 35% savings
    if (!opts.force_compress) {
        const size_t raw_b = grp.raw_bytes_equivalent();
        const size_t cmp_b = grp.compressed_bytes();
        if (grp.r_par >= opts.max_r_par && grp.r_perp >= opts.max_r_perp) {
            store_raw();
            return;
        }
        if (cmp_b >= (raw_b * 65u) / 100u) {
            store_raw();
            return;
        }
    }

    // Compute Tucker core G^{(v)}_{a,b,c} = sum_{u,jt,l} dQ^{(v)}(u,jt,l) U(u,a) V(jt,b) Fz(l,c)
    const int rp = grp.r_par;
    const int rq = grp.r_perp;
    const int rz = grp.r_z;
    const size_t core_stride_v = static_cast<size_t>(rp) * static_cast<size_t>(rq) * static_cast<size_t>(rz);
    grp.core.assign(static_cast<size_t>(n_vars) * core_stride_v, 0.0);

    std::vector<double> tmp1(static_cast<size_t>(nz_s) * static_cast<size_t>(rp) * static_cast<size_t>(PAD_N));
    std::vector<double> tmp2(static_cast<size_t>(nz_s) * static_cast<size_t>(rp) * static_cast<size_t>(rq));

    for (int v = 0; v < n_vars; ++v) {
        const double* sv = sheared.data() + static_cast<size_t>(v) * stride_v_sh;
        // Mode-1 contraction: [nz_s, rp, 32]
        for (int l = 0; l < nz_s; ++l) {
            const double* sl = sv + static_cast<size_t>(l) * stride_l_sh;
            for (int a = 0; a < rp; ++a) {
                for (int jt = 0; jt < PAD_N; ++jt) {
                    double acc = 0.0;
                    for (int u = 0; u < TILE_N; ++u) {
                        acc += sl[u * PAD_N + jt] * grp.U[static_cast<size_t>(u) * rp + a];
                    }
                    tmp1[(static_cast<size_t>(l) * rp + a) * PAD_N + jt] = acc;
                }
            }
        }
        // Mode-2 contraction: [nz_s, rp, rq]
        for (int l = 0; l < nz_s; ++l) {
            for (int a = 0; a < rp; ++a) {
                const double* t1 = tmp1.data() + (static_cast<size_t>(l) * rp + a) * PAD_N;
                for (int b = 0; b < rq; ++b) {
                    double acc = 0.0;
                    for (int jt = 0; jt < PAD_N; ++jt) {
                        acc += t1[jt] * grp.V[static_cast<size_t>(jt) * rq + b];
                    }
                    tmp2[(static_cast<size_t>(l) * rp + a) * rq + b] = acc;
                }
            }
        }
        // Mode-3 contraction: [rp, rq, rz]
        double* gv = grp.core.data() + static_cast<size_t>(v) * core_stride_v;
        for (int a = 0; a < rp; ++a) {
            for (int b = 0; b < rq; ++b) {
                for (int c = 0; c < rz; ++c) {
                    double acc = 0.0;
                    for (int l = 0; l < nz_s; ++l) {
                        acc += tmp2[(static_cast<size_t>(l) * rp + a) * rq + b] *
                               grp.Fz[static_cast<size_t>(l) * rz + c];
                    }
                    gv[(static_cast<size_t>(a) * rq + b) * rz + c] = acc;
                }
            }
        }
    }

    // Compute exact per-level physical-square conservation offset c_{0,l}^{(v)} and
    // non-leaking Zhang-Shu level-wise positivity limiter theta_{e,l}^{(v)} (Prop. 1)
    std::vector<double> rec_l(256u);
    std::vector<double> m2(static_cast<size_t>(rp) * static_cast<size_t>(rq));
    for (int v = 0; v < n_vars; ++v) {
        const double* gv = grp.core.data() + static_cast<size_t>(v) * core_stride_v;
        for (int l = 0; l < nz_s; ++l) {
            const size_t lidx = static_cast<size_t>(v) * nz_s + l;
            if (grp.is_dry_level[lidx]) {
                grp.c0_offset[lidx] = 0.0;
                grp.theta_lim[lidx] = 0.0;
                continue;
            }
            const double mu = grp.level_mean[lidx];

            // Contract core with Fz(l, :) -> [rp, rq]
            for (int a = 0; a < rp; ++a) {
                for (int b = 0; b < rq; ++b) {
                    double acc = 0.0;
                    for (int c = 0; c < rz; ++c) {
                        acc += gv[(static_cast<size_t>(a) * rq + b) * rz + c] *
                               grp.Fz[static_cast<size_t>(l) * rz + c];
                    }
                    m2[static_cast<size_t>(a) * rq + b] = acc;
                }
            }

            // Evaluate directly on the 256 physical square cells via exact integer bijection
            double rec_mean = 0.0;
            for (int j = 0; j < TILE_N; ++j) {
                for (int i = 0; i < TILE_N; ++i) {
                    int u = 0, jt = 0;
                    forward_integer_shear(i, j, shear.tau, shear.swap_xy, u, jt);
                    double dq = 0.0;
                    for (int a = 0; a < rp; ++a) {
                        const double ua = grp.U[static_cast<size_t>(u) * rp + a];
                        double inner = 0.0;
                        for (int b = 0; b < rq; ++b) {
                            inner += m2[static_cast<size_t>(a) * rq + b] *
                                     grp.V[static_cast<size_t>(jt) * rq + b];
                        }
                        dq += ua * inner;
                    }
                    const double val = mu + dq;
                    rec_l[j * TILE_N + i] = val;
                    rec_mean += val;
                }
            }
            rec_mean *= (1.0 / 256.0);
            const double c0 = mu - rec_mean;
            grp.c0_offset[lidx] = c0;

            if (is_nonneg[static_cast<size_t>(v)]) {
                double q_min = std::numeric_limits<double>::max();
                for (int n = 0; n < 256; ++n) {
                    q_min = std::min(q_min, rec_l[static_cast<size_t>(n)] + c0);
                }
                if (q_min < 0.0) {
                    const double th_raw = mu / (mu - q_min + 1.0e-30);
                    // Back off by 1e-13 so FP64 ULP rounding at large scales (e.g. nc ~ 1e8) never dips < 0
                    grp.theta_lim[lidx] = std::max(0.0, std::min(1.0, th_raw * (1.0 - 1.0e-13)));
                } else {
                    grp.theta_lim[lidx] = 1.0;
                }
            } else {
                grp.theta_lim[lidx] = 1.0;
            }
        }
    }
}

// Reconstruct physical 16x16xnz_s tile from a TuckerGroupData with exact per-level conservation
// and non-leaking Zhang-Shu positivity (Prop. 1).
// Output layout: [v * nz_s * 256 + l * 256 + j * 16 + i]
inline void reconstruct_tucker_group(const TuckerGroupData& grp,
                                     const ShearGeometry& shear,
                                     std::vector<double>& phys_out) {
    const int nv = grp.n_vars;
    const int nl = grp.nz_s;
    const size_t n_phys = static_cast<size_t>(nv) * static_cast<size_t>(nl) * 256u;
    phys_out.assign(n_phys, 0.0);
    if (!grp.allocated || nv <= 0 || nl <= 0) return;

    if (grp.is_raw) {
        if (grp.is_bf16) {
            for (size_t idx = 0; idx < n_phys; ++idx) {
                phys_out[idx] = static_cast<double>(static_cast<float>(grp.raw_bf16[idx]));
            }
        } else {
            for (size_t idx = 0; idx < n_phys; ++idx) {
                phys_out[idx] = static_cast<double>(grp.raw_fp32[idx]);
            }
        }
        return;
    }

    const int rp = grp.r_par;
    const int rq = grp.r_perp;
    const int rz = grp.r_z;
    const size_t core_stride_v = static_cast<size_t>(rp) * static_cast<size_t>(rq) * static_cast<size_t>(rz);
    std::vector<double> m2(static_cast<size_t>(rp) * static_cast<size_t>(rq));

    for (int v = 0; v < nv; ++v) {
        const double* gv = grp.core.data() + static_cast<size_t>(v) * core_stride_v;
        for (int l = 0; l < nl; ++l) {
            const size_t lidx = static_cast<size_t>(v) * nl + l;
            double* dst = phys_out.data() + lidx * 256u;

            // Dry levels remain identically zero (zero leakage!)
            if (grp.is_dry_level[lidx]) {
                std::fill(dst, dst + 256, 0.0);
                continue;
            }

            const double mu    = grp.level_mean[lidx];
            const double c0    = grp.c0_offset[lidx];
            const double theta = grp.theta_lim[lidx];
            const double b_off = mu * (1.0 - theta) + theta * c0;

            for (int a = 0; a < rp; ++a) {
                for (int b = 0; b < rq; ++b) {
                    double acc = 0.0;
                    for (int c = 0; c < rz; ++c) {
                        acc += gv[(static_cast<size_t>(a) * rq + b) * rz + c] *
                               grp.Fz[static_cast<size_t>(l) * rz + c];
                    }
                    m2[static_cast<size_t>(a) * rq + b] = acc;
                }
            }

            for (int j = 0; j < TILE_N; ++j) {
                for (int i = 0; i < TILE_N; ++i) {
                    int u = 0, jt = 0;
                    forward_integer_shear(i, j, shear.tau, shear.swap_xy, u, jt);
                    double dq = 0.0;
                    for (int a = 0; a < rp; ++a) {
                        const double ua = grp.U[static_cast<size_t>(u) * rp + a];
                        double inner = 0.0;
                        for (int b = 0; b < rq; ++b) {
                            inner += m2[static_cast<size_t>(a) * rq + b] *
                                     grp.V[static_cast<size_t>(jt) * rq + b];
                        }
                        dq += ua * inner;
                    }
                    double val = b_off + theta * (mu + dq);
                    if (grp.is_nonneg[static_cast<size_t>(v)] && val < 0.0 && val > -1.0e-15) {
                        val = 0.0;
                    }
                    dst[j * TILE_N + i] = val;
                }
            }
        }
    }
}

// =============================================================================
// 5. Diagnostic 2D Integer-Shear Rank-Reduction Analysis (Matches Fig. 2c)
// =============================================================================
struct ShearRankMetrics {
    ShearGeometry shear;
    double no_svd_roundtrip_err = 0.0;
    int    r_1pct_unsheared     = 16;
    int    r_1pct_sheared       = 16;
    int    r_01pct_unsheared    = 16;
    int    r_01pct_sheared      = 16;
    double rank_reduction_1pct  = 1.0;
    double rank4_rel_err_unsheared = 0.0;
    double rank4_rel_err_sheared   = 0.0;
};

template <typename Reader2DFn>
inline ShearRankMetrics analyze_2d_integer_shear_rank(Reader2DFn&& reader_2d) {
    ShearRankMetrics out;
    std::vector<double> phys(256u, 0.0);
    for (int j = 0; j < TILE_N; ++j) {
        for (int i = 0; i < TILE_N; ++i) {
            phys[j * TILE_N + i] = reader_2d(i, j);
        }
    }
    out.shear = compute_slab_structure_tensor(phys.data(), 1, 1);

    // Exact lossless integer-pixel padded shear into 16x32 + exact unshear round-trip test
    std::vector<double> sheared;
    build_sheared_padded_tensor(
        1, 1, out.shear,
        [&](int, int ir, int jr, int) { return reader_2d(ir, jr); },
        sheared);

    std::vector<double> roundtrip;
    unshear_padded_tensor(1, 1, out.shear, sheared.data(), roundtrip);
    double max_rt_err = 0.0;
    for (size_t n = 0; n < 256u; ++n) {
        max_rt_err = std::max(max_rt_err, std::abs(roundtrip[n] - phys[n]));
    }
    out.no_svd_roundtrip_err = max_rt_err;

    // Center both matrices by subtracting physical-square mean
    double mu = 0.0;
    for (double v : phys) mu += v;
    mu *= (1.0 / 256.0);
    std::vector<double> phys_c(256u), sh_c(TILE_N * PAD_N);
    for (size_t n = 0; n < 256u; ++n) phys_c[n] = phys[n] - mu;
    for (size_t n = 0; n < sh_c.size(); ++n) sh_c[n] = sheared[n] - mu;

    std::vector<double> Uu, Su, Vtu, Us, Ss, Vts;
    svd_thin(TILE_N, TILE_N, phys_c.data(), Uu, Su, Vtu);
    svd_thin(TILE_N, PAD_N,  sh_c.data(),   Us, Ss, Vts);

    auto sv_rank = [](const std::vector<double>& S, double rel_tol) {
        double tot2 = 0.0;
        for (double s : S) tot2 += s * s;
        if (tot2 <= 1.0e-30) return 1;
        const double thresh2 = rel_tol * rel_tol * tot2;
        double tail2 = 0.0;
        int r = static_cast<int>(S.size());
        for (int i = static_cast<int>(S.size()) - 1; i >= 1; --i) {
            const double s2 = S[static_cast<size_t>(i)] * S[static_cast<size_t>(i)];
            if (tail2 + s2 <= thresh2) {
                tail2 += s2;
                r = i;
            } else {
                break;
            }
        }
        return r;
    };

    auto sv_rel_err_at = [](const std::vector<double>& S, int r) {
        double tot2 = 0.0, tail2 = 0.0;
        for (size_t i = 0; i < S.size(); ++i) {
            const double s2 = S[i] * S[i];
            tot2 += s2;
            if (static_cast<int>(i) >= r) tail2 += s2;
        }
        return (tot2 > 1.0e-30) ? std::sqrt(tail2 / tot2) : 0.0;
    };

    out.r_1pct_unsheared        = sv_rank(Su, 1.0e-2);
    out.r_1pct_sheared          = sv_rank(Ss, 1.0e-2);
    out.r_01pct_unsheared       = sv_rank(Su, 1.0e-3);
    out.r_01pct_sheared         = sv_rank(Ss, 1.0e-3);
    out.rank_reduction_1pct     = static_cast<double>(out.r_1pct_unsheared) /
                                  static_cast<double>(std::max(1, out.r_1pct_sheared));
    out.rank4_rel_err_unsheared = sv_rel_err_at(Su, 4);
    out.rank4_rel_err_sheared   = sv_rel_err_at(Ss, 4);
    return out;
}

}  // namespace echo::gale
