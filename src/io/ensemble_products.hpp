#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace echo::ens_prod {

namespace detail {

// O(N) 4-pass 8-bit LSB radix sort of (non-negative float key, uint32_t index) pairs
// in ascending order of key. Finite floats >= 0.0f have strictly monotonic IEEE-754 bit patterns.
inline void radix_sort_nonneg_pairs(std::vector<uint32_t>& keys,
                                    std::vector<uint32_t>& vals) {
    const size_t n = keys.size();
    if (n <= 1) return;

    std::vector<uint32_t> tmp_keys(n);
    std::vector<uint32_t> tmp_vals(n);
    uint32_t counts[256];

    for (int pass = 0; pass < 4; ++pass) {
        const unsigned shift = static_cast<unsigned>(pass * 8);
        std::fill(counts, counts + 256, 0u);
        for (size_t i = 0; i < n; ++i) {
            counts[(keys[i] >> shift) & 0xFFu]++;
        }
        // Skip pass if all keys share the same byte (common for upper exponent bytes)
        bool trivial = false;
        for (int b = 0; b < 256; ++b) {
            if (counts[b] == n) {
                trivial = true;
                break;
            }
        }
        if (trivial) continue;

        uint32_t sum = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t c = counts[b];
            counts[b] = sum;
            sum += c;
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t bucket = (keys[i] >> shift) & 0xFFu;
            uint32_t dst = counts[bucket]++;
            tmp_keys[dst] = keys[i];
            tmp_vals[dst] = vals[i];
        }
        keys.swap(tmp_keys);
        vals.swap(tmp_vals);
    }
}

inline uint32_t nonneg_float_to_key(float v) {
    if (!(v > 0.0f)) return 0u;  // Maps -0.0f, 0.0f, and NaN to 0
    return std::bit_cast<uint32_t>(v);
}

// Separable 1D+1D Gaussian smoother with exact edge normalization.
// Preserves constant fields and bounds [0, 1] without edge padding distortion.
inline void gaussian_smooth_2d_edge_norm(const float* in,
                                         int ny,
                                         int nx,
                                         float sigma_y,
                                         float sigma_x,
                                         float* out) {
    const size_t n_pts = static_cast<size_t>(ny) * static_cast<size_t>(nx);
    if (n_pts == 0) return;

    auto build_kernel = [](float sigma) -> std::vector<float> {
        if (!(sigma > 0.0f)) return {1.0f};
        const int rad = std::max(1, static_cast<int>(std::ceil(3.0f * sigma)));
        std::vector<float> k(static_cast<size_t>(2 * rad + 1));
        const double inv_2s2 = 1.0 / (2.0 * static_cast<double>(sigma) * static_cast<double>(sigma));
        double ksum = 0.0;
        for (int d = -rad; d <= rad; ++d) {
            double w = std::exp(-static_cast<double>(d * d) * inv_2s2);
            k[static_cast<size_t>(d + rad)] = static_cast<float>(w);
            ksum += w;
        }
        if (ksum > 0.0) {
            for (float& w : k) w = static_cast<float>(static_cast<double>(w) / ksum);
        }
        return k;
    };

    const std::vector<float> kx = build_kernel(sigma_x);
    const std::vector<float> ky = build_kernel(sigma_y);
    const int rx = static_cast<int>(kx.size() / 2);
    const int ry = static_cast<int>(ky.size() / 2);

    std::vector<float> tmp(n_pts, 0.0f);

    // Pass 1: horizontal smoothing along x
    if (rx == 0) {
        std::copy(in, in + n_pts, tmp.begin());
    } else {
        // Precompute exact edge normalization denominators for every x
        std::vector<float> inv_wx(static_cast<size_t>(nx), 1.0f);
        for (int i = 0; i < nx; ++i) {
            const int lo = std::max(0, i - rx);
            const int hi = std::min(nx - 1, i + rx);
            double wsum = 0.0;
            for (int ii = lo; ii <= hi; ++ii) {
                wsum += static_cast<double>(kx[static_cast<size_t>(ii - i + rx)]);
            }
            inv_wx[static_cast<size_t>(i)] = (wsum > 0.0) ? static_cast<float>(1.0 / wsum) : 0.0f;
        }
        for (int j = 0; j < ny; ++j) {
            const float* row_in = in + static_cast<size_t>(j) * nx;
            float* row_out = tmp.data() + static_cast<size_t>(j) * nx;
            bool any_nz = false;
            for (int i = 0; i < nx; ++i) {
                if (row_in[i] != 0.0f) {
                    any_nz = true;
                    break;
                }
            }
            if (!any_nz) continue;

            // Interior fast path (full kernel in bounds -> wsum == 1.0)
            const int i_mid_lo = std::min(nx, rx);
            const int i_mid_hi = std::max(i_mid_lo, nx - rx);
            for (int i = 0; i < i_mid_lo; ++i) {
                const int lo = std::max(0, i - rx);
                const int hi = std::min(nx - 1, i + rx);
                float acc = 0.0f;
                for (int ii = lo; ii <= hi; ++ii) {
                    acc += row_in[ii] * kx[static_cast<size_t>(ii - i + rx)];
                }
                row_out[i] = acc * inv_wx[static_cast<size_t>(i)];
            }
            for (int i = i_mid_lo; i < i_mid_hi; ++i) {
                float acc = 0.0f;
                const float* src = row_in + (i - rx);
                for (int d = 0; d < static_cast<int>(kx.size()); ++d) {
                    acc += src[d] * kx[static_cast<size_t>(d)];
                }
                row_out[i] = acc;
            }
            for (int i = i_mid_hi; i < nx; ++i) {
                const int lo = std::max(0, i - rx);
                const int hi = std::min(nx - 1, i + rx);
                float acc = 0.0f;
                for (int ii = lo; ii <= hi; ++ii) {
                    acc += row_in[ii] * kx[static_cast<size_t>(ii - i + rx)];
                }
                row_out[i] = acc * inv_wx[static_cast<size_t>(i)];
            }
        }
    }

    // Pass 2: vertical smoothing along y (row-major accumulation for cache locality)
    if (ry == 0) {
        std::copy(tmp.begin(), tmp.end(), out);
    } else {
        std::fill(out, out + n_pts, 0.0f);
        std::vector<float> inv_wy(static_cast<size_t>(ny), 1.0f);
        for (int j = 0; j < ny; ++j) {
            const int lo = std::max(0, j - ry);
            const int hi = std::min(ny - 1, j + ry);
            double wsum = 0.0;
            for (int jj = lo; jj <= hi; ++jj) {
                wsum += static_cast<double>(ky[static_cast<size_t>(jj - j + ry)]);
            }
            inv_wy[static_cast<size_t>(j)] = (wsum > 0.0) ? static_cast<float>(1.0 / wsum) : 0.0f;
        }
        // Scatter non-zero source rows jj into destination rows j in [jj-ry, jj+ry]
        for (int jj = 0; jj < ny; ++jj) {
            const float* src_row = tmp.data() + static_cast<size_t>(jj) * nx;
            bool any_nz = false;
            for (int i = 0; i < nx; ++i) {
                if (src_row[i] != 0.0f) {
                    any_nz = true;
                    break;
                }
            }
            if (!any_nz) continue;

            const int j_lo = std::max(0, jj - ry);
            const int j_hi = std::min(ny - 1, jj + ry);
            for (int j = j_lo; j <= j_hi; ++j) {
                const float w = ky[static_cast<size_t>(jj - j + ry)] * inv_wy[static_cast<size_t>(j)];
                float* dst_row = out + static_cast<size_t>(j) * nx;
                for (int i = 0; i < nx; ++i) {
                    dst_row[i] += src_row[i] * w;
                }
            }
        }
    }
}

}  // namespace detail

// Compute exact Ebert (2001) Probability-Matched Mean (PMM) and per-cell ensemble median
// for composite radar reflectivity [dBZ] in O(ne * ny * nx) time (NO std::sort on ne*ny*nx).
//
// Layout: members_ne_ny_nx[(size_t(e) * ny + j) * nx + i]
// Clear-sky guard:
//   - Ranks grid cells by mean(max(dbz, 0.0f)) so clear-sky (-30 dBZ) members never corrupt
//     echo rank ordering.
//   - Forces out_pmm = -30.0f wherever max_member <= 0.0f.
//   - Uses a 2,301-bin counting histogram (0.05 dBZ over [-30, 85] dBZ) with per-bin exact sums
//     for near-zero quantization bias.
// Either out_pmm or out_med may be nullptr if only one output is needed.
inline void compute_dbz_pmm_and_median(const float* members_ne_ny_nx,
                                       int ne,
                                       int ny,
                                       int nx,
                                       float* out_pmm,
                                       float* out_med) {
    if (!members_ne_ny_nx || ne <= 0 || ny <= 0 || nx <= 0) return;
    if (!out_pmm && !out_med) return;

    static constexpr float DBZ_MIN = -30.0f;
    static constexpr float DBZ_MAX = 85.0f;
    static constexpr float INV_BIN_W = 20.0f;  // 1 / 0.05 dBZ
    static constexpr int N_BINS = 2301;        // [-30.00 .. +85.00] inclusive

    const size_t n_pts = static_cast<size_t>(ny) * static_cast<size_t>(nx);
    if (ne == 1) {
        for (size_t idx = 0; idx < n_pts; ++idx) {
            float v = members_ne_ny_nx[idx];
            if (!std::isfinite(v)) v = DBZ_MIN;
            if (out_pmm) out_pmm[idx] = (v > 0.0f) ? std::clamp(v, DBZ_MIN, DBZ_MAX) : DBZ_MIN;
            if (out_med) out_med[idx] = v;
        }
        return;
    }

    uint64_t hist_cnt[N_BINS] = {};
    double hist_sum[N_BINS] = {};

    std::vector<uint32_t> active_keys;
    std::vector<uint32_t> active_idx;
    if (out_pmm) {
        active_keys.reserve(n_pts / 4 + 64);
        active_idx.reserve(n_pts / 4 + 64);
        std::fill(out_pmm, out_pmm + n_pts, DBZ_MIN);
    }

    float stack_buf[64];
    std::vector<float> heap_buf;
    if (out_med && ne > 64) heap_buf.resize(static_cast<size_t>(ne));
    float* med_buf = (ne <= 64) ? stack_buf : heap_buf.data();

    const float inv_ne = 1.0f / static_cast<float>(ne);

    for (size_t idx = 0; idx < n_pts; ++idx) {
        float sum_pos = 0.0f;
        float max_v = DBZ_MIN;

        for (int e = 0; e < ne; ++e) {
            float v = members_ne_ny_nx[static_cast<size_t>(e) * n_pts + idx];
            if (!std::isfinite(v)) v = DBZ_MIN;
            if (out_med) med_buf[e] = v;

            const float vc = std::clamp(v, DBZ_MIN, DBZ_MAX);
            if (vc > max_v) max_v = vc;
            if (vc > 0.0f) sum_pos += vc;

            if (out_pmm) {
                int b = static_cast<int>(std::floor((vc - DBZ_MIN) * INV_BIN_W + 0.5f));
                b = std::clamp(b, 0, N_BINS - 1);
                hist_cnt[b]++;
                hist_sum[b] += static_cast<double>(vc);
            }
        }

        if (out_med) {
            std::sort(med_buf, med_buf + ne);
            out_med[idx] = (ne % 2 == 1)
                               ? med_buf[ne / 2]
                               : 0.5f * (med_buf[ne / 2 - 1] + med_buf[ne / 2]);
        }

        if (out_pmm && max_v > 0.0f) {
            active_keys.push_back(detail::nonneg_float_to_key(sum_pos * inv_ne));
            active_idx.push_back(static_cast<uint32_t>(idx));
        }
    }

    if (!out_pmm || active_idx.empty()) return;

    // Sort active cells (max_member > 0.0f) by ascending mean(max(dbz, 0.0f)) in O(N_active)
    detail::radix_sort_nonneg_pairs(active_keys, active_idx);

    const size_t n_active = active_idx.size();
    const size_t n_clear = n_pts - n_active;

    // Walk cumulative histogram to sample Ebert quantiles: rank = k * ne + ne / 2
    int bin = 0;
    uint64_t cum = hist_cnt[0];
    const uint64_t ne_u64 = static_cast<uint64_t>(ne);
    const uint64_t offset = static_cast<uint64_t>(ne / 2);

    for (size_t a = 0; a < n_active; ++a) {
        const size_t k = n_clear + a;
        const uint64_t target = static_cast<uint64_t>(k) * ne_u64 + offset;
        while (bin < N_BINS - 1 && cum <= target) {
            ++bin;
            cum += hist_cnt[bin];
        }
        float val = (hist_cnt[bin] > 0)
                        ? static_cast<float>(hist_sum[bin] / static_cast<double>(hist_cnt[bin]))
                        : (DBZ_MIN + static_cast<float>(bin) / INV_BIN_W);
        out_pmm[active_idx[a]] = (val > 0.0f) ? val : DBZ_MIN;
    }
}

// Compute exact Ebert (2001) Probability-Matched Mean (PMM) for non-negative precipitation [mm]
// in O(ne * ny * nx) time. Uses 0.05 mm bins over [0, 100] mm with exact per-bin averages and
// an exact sorted tail buffer for extreme cells > 100 mm. Forces 0.0f where max_member <= 0.0f.
inline void compute_precip_pmm(const float* members_ne_ny_nx,
                               int ne,
                               int ny,
                               int nx,
                               float* out_pmm) {
    if (!members_ne_ny_nx || !out_pmm || ne <= 0 || ny <= 0 || nx <= 0) return;

    static constexpr float P_MAX_HIST = 100.0f;
    static constexpr float INV_BIN_W = 20.0f;  // 1 / 0.05 mm
    static constexpr int N_BINS = 2001;        // bin 0: exact 0.0; bins 1..2000: (0, 100.0]

    const size_t n_pts = static_cast<size_t>(ny) * static_cast<size_t>(nx);
    if (ne == 1) {
        for (size_t idx = 0; idx < n_pts; ++idx) {
            float v = members_ne_ny_nx[idx];
            out_pmm[idx] = (std::isfinite(v) && v > 0.0f) ? v : 0.0f;
        }
        return;
    }

    uint64_t hist_cnt[N_BINS] = {};
    double hist_sum[N_BINS] = {};
    std::vector<float> tail_vals;

    std::vector<uint32_t> active_keys;
    std::vector<uint32_t> active_idx;
    active_keys.reserve(n_pts / 4 + 64);
    active_idx.reserve(n_pts / 4 + 64);
    std::fill(out_pmm, out_pmm + n_pts, 0.0f);

    const float inv_ne = 1.0f / static_cast<float>(ne);

    for (size_t idx = 0; idx < n_pts; ++idx) {
        float sum_v = 0.0f;
        float max_v = 0.0f;

        for (int e = 0; e < ne; ++e) {
            float v = members_ne_ny_nx[static_cast<size_t>(e) * n_pts + idx];
            if (!std::isfinite(v) || v <= 0.0f) {
                hist_cnt[0]++;
                continue;
            }
            sum_v += v;
            if (v > max_v) max_v = v;

            if (v <= P_MAX_HIST) {
                int b = static_cast<int>(std::floor(v * INV_BIN_W + 0.5f));
                b = std::clamp(b, 1, N_BINS - 1);
                hist_cnt[b]++;
                hist_sum[b] += static_cast<double>(v);
            } else {
                tail_vals.push_back(v);
            }
        }

        if (max_v > 0.0f) {
            active_keys.push_back(detail::nonneg_float_to_key(sum_v * inv_ne));
            active_idx.push_back(static_cast<uint32_t>(idx));
        }
    }

    if (active_idx.empty()) return;

    detail::radix_sort_nonneg_pairs(active_keys, active_idx);
    if (tail_vals.size() > 1) {
        std::sort(tail_vals.begin(), tail_vals.end());
    }

    uint64_t hist_total = 0;
    for (int b = 0; b < N_BINS; ++b) hist_total += hist_cnt[b];

    const size_t n_active = active_idx.size();
    const size_t n_clear = n_pts - n_active;
    const uint64_t ne_u64 = static_cast<uint64_t>(ne);
    const uint64_t offset = static_cast<uint64_t>(ne / 2);

    int bin = 0;
    uint64_t cum = hist_cnt[0];

    for (size_t a = 0; a < n_active; ++a) {
        const size_t k = n_clear + a;
        const uint64_t target = static_cast<uint64_t>(k) * ne_u64 + offset;
        if (target >= hist_total && !tail_vals.empty()) {
            const size_t t_idx = std::min(static_cast<size_t>(target - hist_total),
                                          tail_vals.size() - 1);
            out_pmm[active_idx[a]] = tail_vals[t_idx];
        } else {
            while (bin < N_BINS - 1 && cum <= target) {
                ++bin;
                cum += hist_cnt[bin];
            }
            float val = (bin == 0)
                            ? 0.0f
                            : (hist_cnt[bin] > 0
                                   ? static_cast<float>(hist_sum[bin] /
                                                        static_cast<double>(hist_cnt[bin]))
                                   : static_cast<float>(bin) / INV_BIN_W);
            out_pmm[active_idx[a]] = std::max(0.0f, val);
        }
    }
}

// Compute exact Schwartz & Sobash (2017) / NOAA REFS Neighborhood Maximum Ensemble Probability
// (NMEP) in [0, 1] in O(ne * ny * nx) time independent of disk radius:
//   1. For each member e, compute exact circular-disk binary dilation of (val >= threshold)
//      within physical radius radius_km using the exact 2D Euclidean Distance Transform
//      (vertical pass + Felzenszwalb-Huttenlocher 1D parabolic lower envelope).
//   2. Average the dilated binary fields across e = 0..ne-1 -> raw NEP in [0, 1].
//   3. Apply separable 1D+1D Gaussian smooth (sigma_km) with exact edge normalization.
inline void compute_nmep_40km(const float* members_ne_ny_nx,
                              int ne,
                              int ny,
                              int nx,
                              float threshold,
                              float dx_m,
                              float dy_m,
                              float* out_nmep,
                              float radius_km = 40.0f,
                              float sigma_km = 40.0f) {
    if (!members_ne_ny_nx || !out_nmep || ne <= 0 || ny <= 0 || nx <= 0) return;

    const size_t n_pts = static_cast<size_t>(ny) * static_cast<size_t>(nx);
    const double dx = std::max(1.0, static_cast<double>(dx_m));
    const double dy = std::max(1.0, static_cast<double>(dy_m));
    const double r_m = std::max(0.0, static_cast<double>(radius_km) * 1000.0);

    std::vector<float> raw_nep(n_pts, 0.0f);
    const float inv_ne = 1.0f / static_cast<float>(ne);

    if (r_m <= 0.0) {
        for (int e = 0; e < ne; ++e) {
            const float* mem = members_ne_ny_nx + static_cast<size_t>(e) * n_pts;
            for (size_t idx = 0; idx < n_pts; ++idx) {
                const float v = mem[idx];
                if (std::isfinite(v) && v >= threshold) raw_nep[idx] += inv_ne;
            }
        }
    } else {
        // Normalize horizontal grid units to 1.0 so parabola is (i - q)^2 + f_norm(q) <= r_x_sq
        const double inv_dx = 1.0 / dx;
        const double dy_over_dx_sq = (dy * inv_dx) * (dy * inv_dx);
        const double r_x = r_m * inv_dx;
        const double r_x_sq = r_x * r_x + 1.0e-7;  // Small epsilon keeps exact boundary points
        const int max_ry = static_cast<int>(std::floor(r_m / dy + 1.0e-7));
        const int inf_y = max_ry + 2;

        std::vector<int> dy_dist(n_pts, inf_y);
        // Reusable 1D parabolic envelope buffers per row
        std::vector<int> v_env(static_cast<size_t>(nx));
        std::vector<double> f_env(static_cast<size_t>(nx));
        std::vector<double> z_env(static_cast<size_t>(nx + 1));

        for (int e = 0; e < ne; ++e) {
            const float* mem = members_ne_ny_nx + static_cast<size_t>(e) * n_pts;

            // Pass 1a (forward vertical scan): distance to nearest exceedance above or at j
            bool any_hit = false;
            {
                const float* row0 = mem;
                int* drow0 = dy_dist.data();
                for (int i = 0; i < nx; ++i) {
                    const float v = row0[i];
                    if (std::isfinite(v) && v >= threshold) {
                        drow0[i] = 0;
                        any_hit = true;
                    } else {
                        drow0[i] = inf_y;
                    }
                }
            }
            for (int j = 1; j < ny; ++j) {
                const float* row = mem + static_cast<size_t>(j) * nx;
                const int* prev = dy_dist.data() + static_cast<size_t>(j - 1) * nx;
                int* curr = dy_dist.data() + static_cast<size_t>(j) * nx;
                for (int i = 0; i < nx; ++i) {
                    const float v = row[i];
                    if (std::isfinite(v) && v >= threshold) {
                        curr[i] = 0;
                        any_hit = true;
                    } else {
                        const int up = prev[i] + 1;
                        curr[i] = (up < inf_y) ? up : inf_y;
                    }
                }
            }
            if (!any_hit) continue;

            // Pass 1b (backward vertical scan): distance to nearest exceedance below j
            for (int j = ny - 2; j >= 0; --j) {
                const int* next = dy_dist.data() + static_cast<size_t>(j + 1) * nx;
                int* curr = dy_dist.data() + static_cast<size_t>(j) * nx;
                for (int i = 0; i < nx; ++i) {
                    const int dn = next[i] + 1;
                    if (dn < curr[i]) curr[i] = dn;
                }
            }

            // Pass 2 (horizontal exact 1D squared Euclidean distance transform per row)
            for (int j = 0; j < ny; ++j) {
                const int* drow = dy_dist.data() + static_cast<size_t>(j) * nx;
                int k = -1;
                for (int q = 0; q < nx; ++q) {
                    const int dy_c = drow[q];
                    if (dy_c > max_ry) continue;
                    const double fq = static_cast<double>(dy_c * dy_c) * dy_over_dx_sq;
                    if (k < 0) {
                        k = 0;
                        v_env[0] = q;
                        f_env[0] = fq;
                        z_env[0] = -1.0e30;
                        z_env[1] = 1.0e30;
                    } else {
                        double s = 0.0;
                        while (true) {
                            const int vk = v_env[static_cast<size_t>(k)];
                            const double fk = f_env[static_cast<size_t>(k)];
                            s = ((fq + static_cast<double>(q * q)) -
                                 (fk + static_cast<double>(vk * vk))) /
                                (2.0 * static_cast<double>(q - vk));
                            if (s <= z_env[static_cast<size_t>(k)]) {
                                --k;
                                if (k < 0) break;
                            } else {
                                break;
                            }
                        }
                        ++k;
                        v_env[static_cast<size_t>(k)] = q;
                        f_env[static_cast<size_t>(k)] = fq;
                        z_env[static_cast<size_t>(k)] = (k == 0) ? -1.0e30 : s;
                        z_env[static_cast<size_t>(k + 1)] = 1.0e30;
                    }
                }
                if (k < 0) continue;

                float* out_row = raw_nep.data() + static_cast<size_t>(j) * nx;
                int ptr = 0;
                for (int i = 0; i < nx; ++i) {
                    while (z_env[static_cast<size_t>(ptr + 1)] < static_cast<double>(i)) {
                        ++ptr;
                    }
                    const double di = static_cast<double>(i - v_env[static_cast<size_t>(ptr)]);
                    const double d2 = di * di + f_env[static_cast<size_t>(ptr)];
                    if (d2 <= r_x_sq) {
                        out_row[i] += inv_ne;
                    }
                }
            }
        }
    }

    if (sigma_km > 0.0f) {
        const float sigma_x = static_cast<float>((static_cast<double>(sigma_km) * 1000.0) / dx);
        const float sigma_y = static_cast<float>((static_cast<double>(sigma_km) * 1000.0) / dy);
        detail::gaussian_smooth_2d_edge_norm(raw_nep.data(), ny, nx, sigma_y, sigma_x, out_nmep);
        for (size_t idx = 0; idx < n_pts; ++idx) {
            out_nmep[idx] = std::clamp(out_nmep[idx], 0.0f, 1.0f);
        }
    } else {
        for (size_t idx = 0; idx < n_pts; ++idx) {
            out_nmep[idx] = std::clamp(raw_nep[idx], 0.0f, 1.0f);
        }
    }
}

}  // namespace echo::ens_prod
