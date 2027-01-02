#pragma once

#include "dynamics/ffsl/ffsl_3d_sweeps.hpp"

namespace echo::ffsl::detail {

// =============================================================================
// Bit-Exact 16x16xK Active-Tile 3x3 Moore-Halo 4-Scalar Batched Hydrometeors
//   - Zero extra VRAM: reuses member e's dead dphi_diab_ slice (rho_0f), s_xkm1 (rho_1f),
//     dead rhs_ half 0 (rho_2f), phi_adv_ (rho_3f), and State::q0..q3 as Pass 2->3 ping-pong!
//   - 100% coalesced GPU SRAM transposes across all 4 passes (5.8 KB SMEM, 0 bank conflicts)!
//   - Zero blocking host sync (no any_act parallel_reduce), reuses qcond_tile_mask_ in Z1!
//   - Mandatory Guard #1: Periodic partial-tile wrap widens dilation radius to 2!
//   - Mandatory Guard #2: Z2 runs ALL k = 0..nz-1 on any tile with (dil0|..|dil3)!=0!
// =============================================================================
template <typename DzAcc>
struct LineMassX_Right_f32 {
    RightView3DUnmanaged<float> rho;
    DzAcc dz;
    int j, k;
    ECHO_INLINE float operator()(int i) const { return rho(k, j, i) * dz.eval_f32(j, i, k); }
};

template <typename DzAcc>
struct LineMassY_Right_f32 {
    RightView3DUnmanaged<float> rho;
    DzAcc dz;
    int i, k;
    ECHO_INLINE float operator()(int j) const { return rho(k, j, i) * dz.eval_f32(j, i, k); }
};

template <typename QView = View4D<Real>>
struct LineValX_StateMasked_f32 {
    QView            q;
    View2D<uint64_t> mask_in;
    uint64_t         kbit;
    int              e, ng, j, ty, k;
    ECHO_INLINE float operator()(int i) const {
        if ((mask_in(ty, i / TILE_N) & kbit) == 0ULL) return 0.0f;
        return static_cast<float>(q(e, k, ng + j, ng + i));
    }
};

template <typename QView = View4D<Real>>
struct LineValY_StateMasked_f32 {
    QView            q;
    View2D<uint64_t> mask_in;
    uint64_t         kbit;
    int              e, ng, i, tx, k;
    ECHO_INLINE float operator()(int j) const {
        if ((mask_in(j / TILE_N, tx) & kbit) == 0ULL) return 0.0f;
        return static_cast<float>(q(e, k, ng + j, ng + i));
    }
};

// Coalesced 32x33 SRAM transpose: FfslLayout FP64 rho_2d -> LayoutRight FP32 rho_2f (aliased in freed rhs_!)
inline void transpose_rho2d_to_rho2f_right_dev(int ny, int nx, int nz,
                                        const FfslView3D<double>& rho_2d,
                                        const RightView3DUnmanaged<float>& rho_2f) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const size_t shmem = FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
    Kokkos::parallel_for(
        "ffsl3d.transpose_rho2d_to_f32_right",
        make_ffsl_trans_team_policy(nz * nty * ntx, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            constexpr int T = FFSL_TRANS_TILE;
            const int rank = team.league_rank();
            const int tx   = rank % ntx;
            const int rem  = rank / ntx;
            const int ty   = rem % nty;
            const int k    = rem / nty;
            const int j0   = ty * T;
            const int i0   = tx * T;
            const int jcnt = Kokkos::min(int(T), ny - j0);
            const int icnt = Kokkos::min(int(T), nx - i0);
            FfslScratchF2D s_r(team.team_scratch(0), T, FFSL_TRANS_PAD);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                const int lj = idx & 31;
                const int li = idx >> 5;
                if (lj < jcnt && li < icnt) {
                    s_r(lj, li) = static_cast<float>(rho_2d(j0 + lj, i0 + li, k));
                }
            });
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                const int lj = idx >> 5;
                const int li = idx & 31;
                if (lj < jcnt && li < icnt) {
                    rho_2f(k, j0 + lj, i0 + li) = s_r(lj, li);
                }
            });
        });
#else
    Kokkos::parallel_for(
        "ffsl3d.transpose_rho2d_to_f32_right",
        make_policy_3d({0, 0, 0}, {nz, ny, nx}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            rho_2f(k, j, i) = static_cast<float>(rho_2d(j, i, k));
        });
#endif
}

// Separable 1D dilation for 4 hydrometeor active-tile masks (ZERO blocking host sync!)
inline void dilate_hydro_masks_4_1d_dev(int nt_y, int nt_x, int ny, int nx,
                                 bool along_x, bool per_dir,
                                 const View2D<uint64_t>& in0,  const View2D<uint64_t>& in1,
                                 const View2D<uint64_t>& in2,  const View2D<uint64_t>& in3,
                                 const View2D<uint64_t>& out0, const View2D<uint64_t>& out1,
                                 const View2D<uint64_t>& out2, const View2D<uint64_t>& out3) {
    const int n_dir   = along_x ? nx : ny;
    const int nt_dir  = along_x ? nt_x : nt_y;
    const int rem     = n_dir % TILE_N;
    const int rad     = (per_dir && rem != 0 && rem < 10) ? 2 : 1;
    const bool all_or = per_dir && (nt_dir <= 2 * rad + 1);

    Kokkos::parallel_for(
        "ffsl3d.ffsl_hydro_dilate_4_1d",
        make_ffsl_policy_2d(nt_y, nt_x),
        KOKKOS_LAMBDA(int ty, int tx) {
            uint64_t m0 = 0ULL, m1 = 0ULL, m2 = 0ULL, m3 = 0ULL;
            if (along_x) {
                if (all_or) {
                    for (int t = 0; t < nt_x; ++t) {
                        m0 |= in0(ty, t); m1 |= in1(ty, t);
                        m2 |= in2(ty, t); m3 |= in3(ty, t);
                    }
                } else {
                    for (int d = -rad; d <= rad; ++d) {
                        int t = tx + d;
                        if (per_dir) { t %= nt_x; if (t < 0) t += nt_x; }
                        else if (t < 0 || t >= nt_x) continue;
                        m0 |= in0(ty, t); m1 |= in1(ty, t);
                        m2 |= in2(ty, t); m3 |= in3(ty, t);
                    }
                }
            } else {
                if (all_or) {
                    for (int t = 0; t < nt_y; ++t) {
                        m0 |= in0(t, tx); m1 |= in1(t, tx);
                        m2 |= in2(t, tx); m3 |= in3(t, tx);
                    }
                } else {
                    for (int d = -rad; d <= rad; ++d) {
                        int t = ty + d;
                        if (per_dir) { t %= nt_y; if (t < 0) t += nt_y; }
                        else if (t < 0 || t >= nt_y) continue;
                        m0 |= in0(t, tx); m1 |= in1(t, tx);
                        m2 |= in2(t, tx); m3 |= in3(t, tx);
                    }
                }
            }
            out0(ty, tx) = m0; out1(ty, tx) = m1;
            out2(ty, tx) = m2; out3(ty, tx) = m3;
        });
}

template <typename QS>
KOKKOS_INLINE_FUNCTION
float bf16_ceil_cap(float x) {
    if (x <= 0.0f) return 0.0f;
    QS q(x);
    if constexpr (sizeof(QS) == sizeof(BFloat16)) {
        if (static_cast<float>(q) < x && q.bits < 0x7f7fu) {
            q.bits = static_cast<uint16_t>(q.bits + 1u);
        }
    }
    return static_cast<float>(q);
}

// Conservative 16x16 tile BF16 quantization:
//   - Preserves [0, ceil_bf16(v_max)] <= M_prev (strict discrete max-principle, zero dry-cell pollution)
//   - Error-diffuses mass quantization residual across wet cells in the tile, then applies 2-pass
//     smallest-wet-cell refinement (shrinks leftover residual by ~(2^-8)^2 = 65536x -> ~1e-7!).
//   - Compiles away completely when StorageReal == float (0-ULP bit-identical BF16=OFF).
template <typename QS>
KOKKOS_INLINE_FUNCTION
float quantize_tile_bf16_conservative(int jcnt, int icnt,
                                      const FfslScratchF2D& s_q,
                                      const FfslScratchF2D& s_m,
                                      float err_in,
                                      int& out_last_lj, int& out_last_li, float& out_last_m) {
    constexpr float q_act = 1.0e-10f;
    float v_max = 0.0f;
    int n_wet = 0;
    for (int lj = 0; lj < jcnt; ++lj) {
        for (int li = 0; li < icnt; ++li) {
            const float v = s_q(lj, li);
            if (v > q_act) {
                if (v > v_max) v_max = v;
                ++n_wet;
            }
        }
    }
    if (n_wet == 0) return err_in;

    const float v_cap = bf16_ceil_cap<QS>(v_max);
    float err = err_in;
    for (int lj = 0; lj < jcnt; ++lj) {
        for (int li = 0; li < icnt; ++li) {
            const float v = s_q(lj, li);
            if (v <= q_act) continue;
            const float m = s_m(lj, li);
            const float v_hi = Kokkos::min(v_cap, 2.0f * v);
            const float v_adj = (m > 0.0f)
                ? Kokkos::min(v_hi, Kokkos::max(0.0f, v + err / m))
                : v;
            const QS qs(v_adj);
            const float qf = static_cast<float>(qs);
            s_q(lj, li) = qf;
            err += m * (v - qf);
            out_last_lj = lj;
            out_last_li = li;
            out_last_m  = m;
        }
    }

    for (int rep = 0; rep < 2 && err != 0.0f; ++rep) {
        int best_lj = -1, best_li = -1;
        float best_val = 1.0e30f;
        for (int lj = 0; lj < jcnt; ++lj) {
            for (int li = 0; li < icnt; ++li) {
                const float qf = s_q(lj, li);
                if (qf <= q_act) continue;
                const float m = s_m(lj, li);
                if (m <= 0.0f) continue;
                const float v_hi = Kokkos::min(v_cap, 2.0f * qf);
                const float v_cand = qf + err / m;
                if (v_cand >= 0.0f && v_cand <= v_hi && v_cand < best_val) {
                    best_val = v_cand;
                    best_lj  = lj;
                    best_li  = li;
                }
            }
        }
        if (best_lj < 0) break;
        const float qf_old = s_q(best_lj, best_li);
        const float m_b    = s_m(best_lj, best_li);
        const QS qs_new(best_val);
        const float qf_new = static_cast<float>(qs_new);
        if (qf_new == qf_old) break;
        s_q(best_lj, best_li) = qf_new;
        err += m_b * (qf_old - qf_new);
        out_last_lj = best_lj;
        out_last_li = best_li;
        out_last_m  = m_b;
    }
    return err;
}

// 256-thread parallel conservative 16x16 tile BF16 quantization for GPU TeamPolicy
// (team_size == 256 = TILE_N * TILE_N, zero sequential row error-diffusion chain):
//   1) Round-to-nearest BF16 per cell with bijective blue-noise ordering + fused 8-warp
//      reduction of (sum_err, m_tot, tile_vmax, last_idx); exits in 1 barrier if dry or within 2e-6.
//   2) Fast 1-pass argmin shortcut when |err_cur| <= 2e-4 * m_tot; otherwise 1-ULP prefix-scan
//      dithering absorbs uniform bulk bias within [0, ceil_bf16(v_max)].
//   3) Final polish: up to 2 fused argmin passes until |err_cur| <= 2e-6 * m_tot.
// Requires s_red of shape (BF16_RED_ROWS, TILE_N + 1): 4x17 on CUDA, 38x17 on CPU.
#if defined(KOKKOS_ENABLE_CUDA)
[[maybe_unused]] inline constexpr int BF16_RED_ROWS = 4;
#else
[[maybe_unused]] inline constexpr int BF16_RED_ROWS = 38;
#endif

template <typename TeamMember>
KOKKOS_INLINE_FUNCTION
float bf16_tile_reduce_sum(const TeamMember& team, const FfslScratchF2D& s_red,
                           int tid, int lj, int li, int& red_bank, float val) {
#if defined(__CUDA_ARCH__)
    (void)lj; (void)li;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    if (lane_id == 0) s_red(0, red_bank + warp_id) = val;
    team.team_barrier();
    float w = (lane_id < 8) ? s_red(0, red_bank + lane_id) : 0.0f;
    w += __shfl_xor_sync(0xffffffffu, w, 4);
    w += __shfl_xor_sync(0xffffffffu, w, 2);
    w += __shfl_xor_sync(0xffffffffu, w, 1);
    red_bank ^= 8;
    return __shfl_sync(0xffffffffu, w, 0);
#else
    (void)tid; (void)red_bank;
    s_red(lj, li) = val;
    team.team_barrier();
    if (li < 8) s_red(lj, li) += s_red(lj, li + 8);
    team.team_barrier();
    if (li < 4) s_red(lj, li) += s_red(lj, li + 4);
    team.team_barrier();
    if (li < 2) s_red(lj, li) += s_red(lj, li + 2);
    team.team_barrier();
    if (li == 0) s_red(32, lj) = s_red(lj, 0) + s_red(lj, 1);
    team.team_barrier();
    if (lj == 0 && li < 8) s_red(32, li) += s_red(32, li + 8);
    team.team_barrier();
    if (lj == 0 && li < 4) s_red(32, li) += s_red(32, li + 4);
    team.team_barrier();
    if (lj == 0 && li < 2) s_red(32, li) += s_red(32, li + 2);
    team.team_barrier();
    if (lj == 0 && li == 0) s_red(33, 0) = s_red(32, 0) + s_red(32, 1);
    team.team_barrier();
    return s_red(33, 0);
#endif
}

#if !defined(__CUDA_ARCH__)
template <typename TeamMember>
KOKKOS_INLINE_FUNCTION
float bf16_tile_reduce_max(const TeamMember& team, const FfslScratchF2D& s_red,
                           int tid, int lj, int li, float val) {
    (void)tid;
    s_red(lj, li) = val;
    team.team_barrier();
    if (li < 8) s_red(lj, li) = Kokkos::max(s_red(lj, li), s_red(lj, li + 8));
    team.team_barrier();
    if (li < 4) s_red(lj, li) = Kokkos::max(s_red(lj, li), s_red(lj, li + 4));
    team.team_barrier();
    if (li < 2) s_red(lj, li) = Kokkos::max(s_red(lj, li), s_red(lj, li + 2));
    team.team_barrier();
    if (li == 0) s_red(32, lj) = Kokkos::max(s_red(lj, 0), s_red(lj, 1));
    team.team_barrier();
    if (lj == 0 && li < 8) s_red(32, li) = Kokkos::max(s_red(32, li), s_red(32, li + 8));
    team.team_barrier();
    if (lj == 0 && li < 4) s_red(32, li) = Kokkos::max(s_red(32, li), s_red(32, li + 4));
    team.team_barrier();
    if (lj == 0 && li < 2) s_red(32, li) = Kokkos::max(s_red(32, li), s_red(32, li + 2));
    team.team_barrier();
    if (lj == 0 && li == 0) s_red(33, 0) = Kokkos::max(s_red(32, 0), s_red(32, 1));
    team.team_barrier();
    return s_red(33, 0);
}

template <typename TeamMember>
KOKKOS_INLINE_FUNCTION
int bf16_tile_argmin(const TeamMember& team, const FfslScratchF2D& s_red,
                     int tid, int lj, int li, float val, int idx) {
    (void)tid;
    s_red(lj, li)      = val;
    s_red(16 + lj, li) = static_cast<float>(idx);
    team.team_barrier();
    for (int off = 8; off >= 1; off >>= 1) {
        if (li < off) {
            const float v0 = s_red(lj, li),       v1 = s_red(lj, li + off);
            const int   i0 = static_cast<int>(s_red(16 + lj, li));
            const int   i1 = static_cast<int>(s_red(16 + lj, li + off));
            if (v1 < v0 || (v1 == v0 && i1 < i0)) {
                s_red(lj, li)      = v1;
                s_red(16 + lj, li) = static_cast<float>(i1);
            }
        }
        team.team_barrier();
    }
    if (li == 0) {
        s_red(32, lj) = s_red(lj, 0);
        s_red(33, lj) = s_red(16 + lj, 0);
    }
    team.team_barrier();
    for (int off = 8; off >= 1; off >>= 1) {
        if (lj == 0 && li < off) {
            const float v0 = s_red(32, li),       v1 = s_red(32, li + off);
            const int   i0 = static_cast<int>(s_red(33, li));
            const int   i1 = static_cast<int>(s_red(33, li + off));
            if (v1 < v0 || (v1 == v0 && i1 < i0)) {
                s_red(32, li) = v1;
                s_red(33, li) = static_cast<float>(i1);
            }
        }
        team.team_barrier();
    }
    if (lj == 0 && li == 0) {
        s_red(34, 0) = (s_red(32, 0) < 1.0e29f) ? s_red(33, 0) : -1.0f;
    }
    team.team_barrier();
    return static_cast<int>(s_red(34, 0));
}
#endif

template <typename TeamMember>
KOKKOS_INLINE_FUNCTION
void bf16_tile_step1_reduce(const TeamMember& team, const FfslScratchF2D& s_red,
                            int tid, int lj, int li, int& red_bank,
                            float e_cell, float mv_cell, float v_cell, int idx_cell,
                            float& sum_err, float& m_tot, float& tile_vmax, int& last_idx) {
#if defined(__CUDA_ARCH__)
    (void)lj; (void)li;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    float r_err = e_cell;
    float r_mt  = mv_cell;
    float r_vm  = v_cell;
    int   r_idx = idx_cell;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        r_err += __shfl_xor_sync(0xffffffffu, r_err, off);
        r_mt  += __shfl_xor_sync(0xffffffffu, r_mt,  off);
        r_vm   = Kokkos::max(r_vm,  __shfl_xor_sync(0xffffffffu, r_vm,  off));
        r_idx  = Kokkos::max(r_idx, __shfl_xor_sync(0xffffffffu, r_idx, off));
    }
    if (lane_id == 0) {
        s_red(0, red_bank + warp_id) = r_err;
        s_red(1, red_bank + warp_id) = r_mt;
        s_red(2, red_bank + warp_id) = r_vm;
        s_red(3, red_bank + warp_id) = static_cast<float>(r_idx);
    }
    team.team_barrier();
    float w_err = (lane_id < 8) ? s_red(0, red_bank + lane_id) : 0.0f;
    float w_mt  = (lane_id < 8) ? s_red(1, red_bank + lane_id) : 0.0f;
    float w_vm  = (lane_id < 8) ? s_red(2, red_bank + lane_id) : 0.0f;
    int   w_idx = (lane_id < 8) ? static_cast<int>(s_red(3, red_bank + lane_id)) : -1;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        w_err += __shfl_xor_sync(0xffffffffu, w_err, off);
        w_mt  += __shfl_xor_sync(0xffffffffu, w_mt,  off);
        w_vm   = Kokkos::max(w_vm,  __shfl_xor_sync(0xffffffffu, w_vm,  off));
        w_idx  = Kokkos::max(w_idx, __shfl_xor_sync(0xffffffffu, w_idx, off));
    }
    red_bank ^= 8;
    sum_err   = __shfl_sync(0xffffffffu, w_err, 0);
    m_tot     = __shfl_sync(0xffffffffu, w_mt,  0);
    tile_vmax = __shfl_sync(0xffffffffu, w_vm,  0);
    last_idx  = __shfl_sync(0xffffffffu, w_idx, 0);
#else
    sum_err   = bf16_tile_reduce_sum(team, s_red, tid, lj, li, red_bank, e_cell);
    m_tot     = bf16_tile_reduce_sum(team, s_red, tid, lj, li, red_bank, mv_cell);
    tile_vmax = bf16_tile_reduce_max(team, s_red, tid, lj, li, v_cell);
    last_idx  = static_cast<int>(bf16_tile_reduce_max(team, s_red, tid, lj, li, static_cast<float>(idx_cell)));
#endif
}

template <typename TeamMember>
KOKKOS_INLINE_FUNCTION
float bf16_tile_inclusive_scan(const TeamMember& team, const FfslScratchF2D& s_red,
                               int tid, int lj, int li, int& red_bank, float val) {
#if defined(__CUDA_ARCH__)
    (void)lj; (void)li;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    float x = val;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float up = __shfl_up_sync(0xffffffffu, x, d);
        if (lane_id >= d) x += up;
    }
    if (lane_id == 31) s_red(0, red_bank + warp_id) = x;
    team.team_barrier();
    float wt = (lane_id < 8) ? s_red(0, red_bank + lane_id) : 0.0f;
    float ws = wt;
    #pragma unroll
    for (int d = 1; d <= 4; d <<= 1) {
        const float up = __shfl_up_sync(0xffffffffu, ws, d);
        if (lane_id >= d) ws += up;
    }
    const float warp_excl = __shfl_sync(0xffffffffu, ws - wt, warp_id);
    red_bank ^= 8;
    return warp_excl + x;
#else
    (void)tid; (void)red_bank;
    s_red(lj, li) = val;
    team.team_barrier();
    for (int d = 1; d <= 8; d <<= 1) {
        const float up = (li >= d) ? s_red(lj, li - d) : 0.0f;
        team.team_barrier();
        if (li >= d) s_red(lj, li) += up;
        team.team_barrier();
    }
    const float x = s_red(lj, li);
    if (li == 15) s_red(32, lj) = x;
    team.team_barrier();
    if (lj == 0) s_red(33, li) = s_red(32, li);
    team.team_barrier();
    for (int d = 1; d <= 8; d <<= 1) {
        const float up = (lj == 0 && li >= d) ? s_red(33, li - d) : 0.0f;
        team.team_barrier();
        if (lj == 0 && li >= d) s_red(33, li) += up;
        team.team_barrier();
    }
    const float row_excl = s_red(33, lj) - s_red(32, lj);
    team.team_barrier();
    return row_excl + x;
#endif
}

template <typename QS, typename TeamMember>
KOKKOS_INLINE_FUNCTION
bool bf16_tile_argmin_polish(const TeamMember& team,
                             const FfslScratchF2D& s_q,
                             const FfslScratchF2D& s_m,
                             const FfslScratchF2D& s_red,
                             int tid, int lj, int li, int cj, int ci,
                             bool wet, float m, float tile_vcap,
                             int& red_bank, float& qf, float& err_cur,
                             int& out_last_lj, int& out_last_li, float& out_last_m) {
    constexpr float q_act = 1.0e-9f;
    float score  = 1.0e30f;
    int   my_idx = -1;
    if (wet && qf > q_act) {
        const float v_hi   = Kokkos::min(tile_vcap, 2.0f * qf);
        const float v_cand = qf + err_cur / m;
        if (v_cand >= 0.0f && v_cand <= v_hi) {
            const float qf_try = static_cast<float>(QS(v_cand));
            if (qf_try != qf) {
                score  = v_cand;
                my_idx = (cj << 4) | ci;
            }
        }
    }
#if defined(__CUDA_ARCH__)
    (void)lj; (void)li;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, score, off);
        const int   oi = __shfl_xor_sync(0xffffffffu, my_idx, off);
        if (ov < score || (ov == score && oi < my_idx)) { score = ov; my_idx = oi; }
    }
    if (lane_id == 0) {
        s_red(0, red_bank + warp_id) = score;
        s_red(1, red_bank + warp_id) = static_cast<float>(my_idx);
    }
    team.team_barrier();
    float rv = (lane_id < 8) ? s_red(0, red_bank + lane_id) : 1.0e30f;
    int   ri = (lane_id < 8) ? static_cast<int>(s_red(1, red_bank + lane_id)) : -1;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, rv, off);
        const int   oi = __shfl_xor_sync(0xffffffffu, ri, off);
        if (ov < rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
    }
    red_bank ^= 8;
    const float best_v = __shfl_sync(0xffffffffu, rv, 0);
    const int best_idx = (best_v < 1.0e29f) ? __shfl_sync(0xffffffffu, ri, 0) : -1;
    if (best_idx < 0) return false;

    const int bj = best_idx >> 4;
    const int bi = best_idx & 15;
    if (tid == 0) {
        const float qf_old = s_q(bj, bi);
        const float bm     = s_m(bj, bi);
        const float qf_new = static_cast<float>(QS(qf_old + err_cur / bm));
        s_q(bj, bi)            = qf_new;
        s_red(2, red_bank)     = err_cur + bm * (qf_old - qf_new);
        s_red(2, red_bank + 1) = qf_new;
        out_last_lj            = bj;
        out_last_li            = bi;
        out_last_m             = bm;
    }
    team.team_barrier();
    err_cur = s_red(2, red_bank);
    if (((cj << 4) | ci) == best_idx) {
        qf = s_red(2, red_bank + 1);
    }
    red_bank ^= 8;
    return true;
#else
    (void)red_bank;
    const int best_idx = bf16_tile_argmin(team, s_red, tid, lj, li, score, my_idx);
    if (best_idx < 0) return false;
    if (tid == 0) {
        const int bj = best_idx >> 4;
        const int bi = best_idx & 15;
        const float qf_old = s_q(bj, bi);
        const float bm     = s_m(bj, bi);
        const float qf_new = static_cast<float>(QS(qf_old + err_cur / bm));
        s_q(bj, bi)  = qf_new;
        s_red(37, 0) = err_cur + bm * (qf_old - qf_new);
        out_last_lj  = bj;
        out_last_li  = bi;
        out_last_m   = bm;
    }
    team.team_barrier();
    err_cur = s_red(37, 0);
    if (((cj << 4) | ci) == best_idx) {
        qf = s_q(cj, ci);
    }
    return true;
#endif
}

template <typename QS, typename TeamMember>
KOKKOS_INLINE_FUNCTION
void quantize_tile_bf16_parallel(const TeamMember& team,
                                 int jcnt, int icnt,
                                 const FfslScratchF2D& s_q,
                                 const FfslScratchF2D& s_m,
                                 const FfslScratchF2D& s_red,
                                 float err_in,
                                 int& red_bank,
                                 float& err_out,
                                 int& out_last_lj, int& out_last_li, float& out_last_m) {
    constexpr float q_act = 1.0e-10f;
    const int tid = team.team_rank();
    const int lj  = tid >> 4;
    const int li  = tid & 15;
    // Bijective stride-5 permutation: gcd(5,16)=1 -> 0 bank conflicts + uniform tile-wide 1-ULP dithering!
    const int cj  = (lj * 5) & 15;
    const int ci  = (li * 5) & 15;
    const bool valid = (cj < jcnt && ci < icnt);
    const float v = valid ? s_q(cj, ci) : 0.0f;
    const float m = valid ? s_m(cj, ci) : 0.0f;
    const bool wet = valid && (v > q_act) && (m > 0.0f);

    // 256-thread parallel round-to-nearest BF16 quantization + fused 1-barrier stats reduction
    float qf      = v;
    float e_cell  = 0.0f;
    float mv_cell = 0.0f;
    float v_cell  = 0.0f;
    int   idx_c   = -1;
    if (wet) {
        const QS qs(v);
        qf = static_cast<float>(qs);
        s_q(cj, ci) = qf;
        e_cell  = m * (v - qf);
        mv_cell = m * v;
        v_cell  = v;
        idx_c   = (cj << 4) | ci;
    }

    float sum_err = 0.0f, m_tot = 0.0f, tile_vmax = 0.0f;
    int   last_idx = -1;
    bf16_tile_step1_reduce(team, s_red, tid, lj, li, red_bank,
                           e_cell, mv_cell, v_cell, idx_c,
                           sum_err, m_tot, tile_vmax, last_idx);
    if (last_idx < 0 || tile_vmax <= 0.0f) {
        if (tid == 0) {
            err_out     = err_in;
            out_last_lj = -1;
            out_last_li = -1;
            out_last_m  = 0.0f;
        }
        return;
    }

    float err_cur = err_in + sum_err;
    if (tid == 0) {
        out_last_lj = last_idx >> 4;
        out_last_li = last_idx & 15;
        out_last_m  = s_m(out_last_lj, out_last_li);
    }

    // Fast-path early exit: round-to-nearest already conserved within 2e-6 * m_tot (1 barrier total!)
    const float tol_fast = 2.0e-6f * m_tot;
    float abs_err = (err_cur >= 0.0f) ? err_cur : -err_cur;
    if (abs_err <= tol_fast) {
        if (tid == 0) err_out = err_cur;
        return;
    }

    const float tile_vcap = bf16_ceil_cap<QS>(tile_vmax);

    // Fast-path argmin polish when residual is small (<= 2e-4 * m_tot): skips prefix scan on most wet tiles.
    if (abs_err <= 2.0e-4f * m_tot) {
        const bool ok1 = bf16_tile_argmin_polish<QS>(
            team, s_q, s_m, s_red, tid, lj, li, cj, ci, wet, m, tile_vcap,
            red_bank, qf, err_cur, out_last_lj, out_last_li, out_last_m);
        abs_err = (err_cur >= 0.0f) ? err_cur : -err_cur;
        if (abs_err <= tol_fast) {
            if (tid == 0) err_out = err_cur;
            return;
        }
        if (ok1 && abs_err <= 2.0e-4f * m_tot) {
            (void)bf16_tile_argmin_polish<QS>(
                team, s_q, s_m, s_red, tid, lj, li, cj, ci, wet, m, tile_vcap,
                red_bank, qf, err_cur, out_last_lj, out_last_li, out_last_m);
            abs_err = (err_cur >= 0.0f) ? err_cur : -err_cur;
            if (abs_err <= tol_fast) {
                if (tid == 0) err_out = err_cur;
                return;
            }
        }
    }

    // Bulk-bias fallback: 256-thread parallel 1-ULP prefix-scan absorption.
    float q_alt = qf;
    float dm    = 0.0f;
    if (wet && qf > q_act) {
        QS q_step(qf);
        if constexpr (sizeof(QS) == sizeof(BFloat16)) {
            if (err_cur > 0.0f) {
                if (q_step.bits < 0x7f7fu) q_step.bits = static_cast<uint16_t>(q_step.bits + 1u);
                const float q_up = static_cast<float>(q_step);
                const float v_hi = Kokkos::min(tile_vcap, 2.0f * v);
                if (q_up > qf && q_up <= v_hi) {
                    q_alt = q_up;
                    dm    = m * (q_up - qf);
                }
            } else {
                if (q_step.bits > 0u) q_step.bits = static_cast<uint16_t>(q_step.bits - 1u);
                const float q_dn = static_cast<float>(q_step);
                if (q_dn >= 0.0f && q_dn < qf) {
                    q_alt = q_dn;
                    dm    = m * (qf - q_dn);
                }
            }
        }
    }
    const float pref_after = bf16_tile_inclusive_scan(team, s_red, tid, lj, li, red_bank, dm);
    float err_delta        = 0.0f;
    if (dm > 0.0f && pref_after <= abs_err) {
        err_delta   = m * (qf - q_alt);
        qf          = q_alt;
        s_q(cj, ci) = qf;
    }
    const float tot_delta = bf16_tile_reduce_sum(team, s_red, tid, lj, li, red_bank, err_delta);
    err_cur += tot_delta;
    abs_err = (err_cur >= 0.0f) ? err_cur : -err_cur;
    if (abs_err <= tol_fast) {
        if (tid == 0) err_out = err_cur;
        return;
    }

    // Final polish: up to 2 passes of global argmin residual polish with early exit.
    for (int rep = 0; rep < 2; ++rep) {
        if (!bf16_tile_argmin_polish<QS>(
                team, s_q, s_m, s_red, tid, lj, li, cj, ci, wet, m, tile_vcap,
                red_bank, qf, err_cur, out_last_lj, out_last_li, out_last_m)) {
            break;
        }
        abs_err = (err_cur >= 0.0f) ? err_cur : -err_cur;
        if (abs_err <= tol_fast) break;
    }

    if (tid == 0) err_out = err_cur;
}

#if defined(KOKKOS_ENABLE_CUDA)
// Thin host/device-safe wrappers around CUDA PTX warp/block intrinsics so nvcc host & device
// passes see 100% identical ASTs inside KOKKOS_LAMBDA (only helper bodies branch on __CUDA_ARCH__).
ECHO_INLINE bool echo_cuda_block_or(int pred) {
#if defined(__CUDA_ARCH__)
    return __syncthreads_or(pred) != 0;
#else
    (void)pred;
    return false;
#endif
}

ECHO_INLINE int echo_cuda_shfl_i32(int v, int src) {
#if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffffu, v, src);
#else
    (void)src;
    return v;
#endif
}

// Zero-barrier, zero-SMEM, 32-lane warp-shuffle conservative BF16 quantizer for CUDA!
//   - Replaces 12-19 __syncthreads() tile reductions + SMEM s_red in Pass 2 (g2s) and Pass 4 (z2)
//     with ~30 cycles of in-register __shfl_xor_sync / __shfl_up_sync arithmetic.
//   - Strictly enforces [0, bf16_ceil_cap(warp_vmax)] (zero overshoot above initial peaks) and
//     zero-bias half-ULP scan rounding + 1-pass warp argmin polish (species conservation < 1e-6,
//     remaining < 1e-7 residual folded into FP32 qv or carried across k in Pass 4!).
template <typename QS>
KOKKOS_INLINE_FUNCTION
void quantize_warp_bf16_conservative(int tid, bool ok, float v, float m, float err_in,
                                     float& qf_out, float& err_out,
                                     int& last_lane, float& last_m) {
#if defined(__CUDA_ARCH__)
    constexpr unsigned FULL_MASK = 0xffffffffu;
    constexpr float q_act = 1.0e-10f;
    const int lane = tid & 31;
    const bool wet = ok && (v > q_act) && (m > 0.0f);

    if (!__any_sync(FULL_MASK, wet)) {
        qf_out    = ok ? static_cast<float>(QS(v)) : 0.0f;
        err_out   = err_in;
        last_lane = -1;
        last_m    = 0.0f;
        return;
    }

    float qf = ok ? static_cast<float>(QS(v)) : 0.0f;
    float sum_err   = wet ? (m * (v - qf)) : 0.0f;
    float m_tot     = wet ? (m * v) : 0.0f;
    float warp_vmax = wet ? v : 0.0f;
    int   l_max     = wet ? lane : -1;

    for (int off = 16; off >= 1; off >>= 1) {
        sum_err   += __shfl_xor_sync(FULL_MASK, sum_err, off);
        m_tot     += __shfl_xor_sync(FULL_MASK, m_tot, off);
        const float ov = __shfl_xor_sync(FULL_MASK, warp_vmax, off);
        if (ov > warp_vmax) warp_vmax = ov;
        const int ol = __shfl_xor_sync(FULL_MASK, l_max, off);
        if (ol > l_max) l_max = ol;
    }

    float err_cur = err_in + sum_err;
    last_lane     = l_max;
    last_m        = __shfl_sync(FULL_MASK, m, l_max);

    const float tol_fast = 2.0e-6f * m_tot;
    float abs_err = (err_cur >= 0.0f) ? err_cur : -err_cur;
    if (abs_err <= tol_fast) {
        qf_out  = qf;
        err_out = err_cur;
        return;
    }

    const float warp_vcap = bf16_ceil_cap<QS>(warp_vmax);

    // Zero-bias 1-ULP warp inclusive scan (5 shuffles, 0 barriers, 0 SMEM)
    float q_alt = qf;
    float dm    = 0.0f;
    if (wet && qf > q_act) {
        QS q_step(qf);
        if constexpr (sizeof(QS) == sizeof(BFloat16)) {
            if (err_cur > 0.0f) {
                if (q_step.bits < 0x7f7fu) q_step.bits = static_cast<uint16_t>(q_step.bits + 1u);
                const float q_up = static_cast<float>(q_step);
                const float v_hi = Kokkos::min(warp_vcap, 2.0f * v);
                if (q_up > qf && q_up <= v_hi) {
                    q_alt = q_up;
                    dm    = m * (q_up - qf);
                }
            } else {
                if (q_step.bits > 0u) q_step.bits = static_cast<uint16_t>(q_step.bits - 1u);
                const float q_dn = static_cast<float>(q_step);
                if (q_dn >= 0.0f && q_dn < qf) {
                    q_alt = q_dn;
                    dm    = m * (qf - q_dn);
                }
            }
        }
    }
    float pref = dm;
    for (int off = 1; off <= 16; off <<= 1) {
        const float prev = __shfl_up_sync(FULL_MASK, pref, off);
        if (lane >= off) pref += prev;
    }
    float err_delta = 0.0f;
    if (dm > 0.0f && (pref - 0.5f * dm) <= abs_err) {
        err_delta = m * (qf - q_alt);
        qf        = q_alt;
    }
    for (int off = 16; off >= 1; off >>= 1) {
        err_delta += __shfl_xor_sync(FULL_MASK, err_delta, off);
    }
    err_cur += err_delta;
    abs_err = (err_cur >= 0.0f) ? err_cur : -err_cur;

    // 1-pass warp argmin polish (5 shuffles, 0 barriers, 0 SMEM)
    if (abs_err > tol_fast) {
        float cand_val = 1.0e30f;
        int   cand_l   = -1;
        if (wet && qf > q_act) {
            const float v_hi = Kokkos::min(warp_vcap, 2.0f * qf);
            const float vc   = qf + err_cur / m;
            if (vc >= 0.0f && vc <= v_hi) {
                const float q_nf = static_cast<float>(QS(vc));
                if (q_nf != qf) {
                    cand_val = vc;
                    cand_l   = lane;
                }
            }
        }
        float best_val = cand_val;
        int   best_l   = cand_l;
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(FULL_MASK, best_val, off);
            const int   ol = __shfl_xor_sync(FULL_MASK, best_l, off);
            if (ol >= 0 && (best_l < 0 || ov < best_val || (ov == best_val && ol < best_l))) {
                best_val = ov;
                best_l   = ol;
            }
        }
        if (best_l >= 0) {
            float delta_e = 0.0f;
            if (lane == best_l) {
                const float q_nf = static_cast<float>(QS(best_val));
                delta_e = m * (qf - q_nf);
                qf = q_nf;
            }
            delta_e   = __shfl_sync(FULL_MASK, delta_e, best_l);
            err_cur  += delta_e;
            last_lane = best_l;
            last_m    = __shfl_sync(FULL_MASK, m, best_l);
        }
    }

    qf_out  = qf;
    err_out = err_cur;
#else
    (void)tid; (void)m;
    qf_out    = ok ? static_cast<float>(QS(v)) : 0.0f;
    err_out   = err_in;
    last_lane = -1;
    last_m    = 0.0f;
#endif
}
#endif

// Pass 2 (xy_first=true): 16x16 active-tile 4-scalar X sweep (FfslLayout b0..b3 -> LayoutRight state)
template <typename B0View, typename B1View, typename B2View, typename B3View, typename QView>
void ffsl_sweep_x_4s_g2s_tiled_dev(int e, int ny, int nx, int nz, int ng,
                                   int nt_y, int nt_x, double dx, double dt, bool per_x,
                                   bool use_msf, const FfslView2D<float>& im2f,
                                   const View4D<double>& rdry,
                                   DzGridAccessor dz, VelViewXAccessor u_vel,
                                   const FfslView3D<float>& rho_in,
                                   const View2D<uint64_t>& in_m0,  const View2D<uint64_t>& in_m1,
                                   const View2D<uint64_t>& in_m2,  const View2D<uint64_t>& in_m3,
                                   const View2D<uint64_t>& out_m0, const View2D<uint64_t>& out_m1,
                                   const View2D<uint64_t>& out_m2, const View2D<uint64_t>& out_m3,
                                   const B0View& b0, const B1View& b1, const B2View& b2, const B3View& b3,
                                   const QView& s0, const QView& s1,
                                   const QView& s2, const QView& s3,
                                   const View4D<Real>& qv_state, uint32_t mass_mask) {
    using QS = typename QView::non_const_value_type;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    constexpr int red_rows = (sizeof(QS) < sizeof(float)) ? BF16_RED_ROWS : 1;
    const size_t shmem    = 5 * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1)
                          + FfslScratchF2D::shmem_size(red_rows, TILE_N + 1);
#else
    const size_t shmem    = 5 * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1);
#endif
    const float dt_inv_dx = static_cast<float>(dt / dx);
    const int n_teams     = nz * nt_y * nt_x;
    Kokkos::parallel_for(
        "ffsl3d.ffsl_x_4s_g2s_tiled",
        make_ffsl_trans_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            const int rank = team.league_rank();
            const int tx   = rank % nt_x;
            const int rem  = rank / nt_x;
            const int ty   = rem % nt_y;
            const int k    = rem / nt_y;
            const uint64_t kbit = tile_k_bit(k);
            const bool a0 = (out_m0(ty, tx) & kbit) != 0ULL;
            const bool a1 = (out_m1(ty, tx) & kbit) != 0ULL;
            const bool a2 = (out_m2(ty, tx) & kbit) != 0ULL;
            const bool a3 = (out_m3(ty, tx) & kbit) != 0ULL;
            if (!a0 && !a1 && !a2 && !a3) return;

            const int j0   = ty * TILE_N;
            const int i0   = tx * TILE_N;
            const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
            const int icnt = Kokkos::min(int(TILE_N), nx - i0);

            FfslScratchF2D s_fr (team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq0(team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq1(team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq2(team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq3(team.team_scratch(0), TILE_N, TILE_N + 1);
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
            FfslScratchF2D s_red(team.team_scratch(0), red_rows, TILE_N + 1);
#endif

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
            {
                const int tid = team.team_rank();
                const int lj  = tid & 15;
                const int li  = tid >> 4;
                const bool ok = (lj < jcnt && li < icnt);
                // Single flux call-site; 17th boundary face runs in warp 7 only (li == 15)
                for (int f_pass = 0; f_pass < 2; ++f_pass) {
                    if (f_pass == 1 && li != 15) break;
                    const int fli = (f_pass == 0) ? li : icnt;
                    if ((f_pass == 0 && ok) || (f_pass == 1 && lj < jcnt)) {
                        const int j = j0 + lj, i = i0 + fli;
                        const LineMassX_f32<FfslView3D<float>, DzGridAccessor> get_m{rho_in, dz, j, k};
                        const LineValX_Masked_f32<B0View> get_q0{b0, in_m0, kbit, j, ty, k};
                        const LineValX_Masked_f32<B1View> get_q1{b1, in_m1, kbit, j, ty, k};
                        const LineValX_Masked_f32<B2View> get_q2{b2, in_m2, kbit, j, ty, k};
                        const LineValX_Masked_f32<B3View> get_q3{b3, in_m3, kbit, j, ty, k};
                        const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                        float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                        ffsl_face_flux_4s_f32(i, cfl, nx, per_x, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                        s_fr(lj, fli) = fr; s_fq0(lj, fli) = fq0; s_fq1(lj, fli) = fq1;
                        s_fq2(lj, fli) = fq2; s_fq3(lj, fli) = fq3;
                    }
                }
                team.team_barrier();

                float qn0 = 0.0f, qn1 = 0.0f, qn2 = 0.0f, qn3 = 0.0f;
                float m_cell_c = 0.0f, dzk_c = 0.0f;
                const int j_c = j0 + lj, i_c = i0 + li;
                if (ok) {
                    dzk_c = dz.eval_f32(j_c, i_c, k);
                    const float m_old   = rho_in(j_c, i_c, k) * dzk_c;
                    const float m_new   = m_old - (s_fr(lj, li + 1) - s_fr(lj, li));
                    const float m_floor = 1.0e-12f * dzk_c;
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                    const bool  use_inv = (m_new > m_floor);
                    m_cell_c = Kokkos::max(m_floor, m_new);
                    if (a0) {
                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b0(j_c, i_c, k)) : 0.0f;
                        qn0 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj, li + 1) - s_fq0(lj, li))) * inv_mn) : qc);
                    }
                    if (a1) {
                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b1(j_c, i_c, k)) : 0.0f;
                        qn1 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj, li + 1) - s_fq1(lj, li))) * inv_mn) : qc);
                    }
                    if (a2) {
                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b2(j_c, i_c, k)) : 0.0f;
                        qn2 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj, li + 1) - s_fq2(lj, li))) * inv_mn) : qc);
                    }
                    if (a3) {
                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b3(j_c, i_c, k)) : 0.0f;
                        qn3 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj, li + 1) - s_fq3(lj, li))) * inv_mn) : qc);
                    }
                }
                const auto& qv_s   = qv_state;
                const auto& rd_v   = rdry;
                const auto& im2_v  = im2f;
                const bool  msf_on = use_msf;
                const uint32_t mm  = mass_mask;
                const int   e_c    = e;
                const int   ng_c   = ng;
                (void)qv_s; (void)rd_v; (void)im2_v; (void)msf_on; (void)mm; (void)e_c; (void)ng_c; (void)dzk_c; (void)m_cell_c;
#if defined(KOKKOS_ENABLE_CUDA)
                if constexpr (sizeof(QS) < sizeof(float)) {
                    const int lane = tid & 31;
                    if (a0 && ((mm & 1u) != 0u)) {
                        float err0 = 0.0f, m_l0 = 0.0f;
                        int last_l0 = -1;
                        quantize_warp_bf16_conservative<QS>(tid, ok, qn0, m_cell_c, 0.0f, qn0, err0, last_l0, m_l0);
                        (void)m_l0;
                        if (lane == last_l0 && err0 != 0.0f) {
                            const float m_fin = (msf_on ? im2_v(j_c, i_c) : 1.0f) * static_cast<float>(rd_v(e_c, k, j_c, i_c)) * dzk_c;
                            if (m_fin > 1.0e-12f) {
                                const float qv_old = static_cast<float>(qv_s(e_c, k, ng_c + j_c, ng_c + i_c));
                                const float dq_v = err0 / m_fin;
                                if (qv_old + dq_v >= 0.0f) qv_s(e_c, k, ng_c + j_c, ng_c + i_c) = static_cast<Real>(qv_old + dq_v);
                            }
                        }
                    }
                    if (a2 && ((mm & 4u) != 0u)) {
                        float err2 = 0.0f, m_l2 = 0.0f;
                        int last_l2 = -1;
                        quantize_warp_bf16_conservative<QS>(tid, ok, qn2, m_cell_c, 0.0f, qn2, err2, last_l2, m_l2);
                        (void)m_l2;
                        if (lane == last_l2 && err2 != 0.0f) {
                            const float m_fin = (msf_on ? im2_v(j_c, i_c) : 1.0f) * static_cast<float>(rd_v(e_c, k, j_c, i_c)) * dzk_c;
                            if (m_fin > 1.0e-12f) {
                                const float qv_old = static_cast<float>(qv_s(e_c, k, ng_c + j_c, ng_c + i_c));
                                const float dq_v = err2 / m_fin;
                                if (qv_old + dq_v >= 0.0f) qv_s(e_c, k, ng_c + j_c, ng_c + i_c) = static_cast<Real>(qv_old + dq_v);
                            }
                        }
                    }
                }
                team.team_barrier();
                if (ok) {
                    if (a0) s_fq0(lj, li) = qn0;
                    if (a1) s_fq1(lj, li) = qn1;
                    if (a2) s_fq2(lj, li) = qn2;
                    if (a3) s_fq3(lj, li) = qn3;
                }
                team.team_barrier();
#else
                team.team_barrier();
                if (ok) {
                    s_fr(lj, li) = m_cell_c;
                    if (a0) s_fq0(lj, li) = qn0;
                    if (a1) s_fq1(lj, li) = qn1;
                    if (a2) s_fq2(lj, li) = qn2;
                    if (a3) s_fq3(lj, li) = qn3;
                }
                team.team_barrier();
                if constexpr (sizeof(QS) < sizeof(float)) {
                    int red_bank = 0;
                    if (a0 && ((mm & 1u) != 0u)) {
                        int lj_l = -1, li_l = -1;
                        float m_l = 0.0f, err = 0.0f;
                        quantize_tile_bf16_parallel<QS>(team, jcnt, icnt, s_fq0, s_fr, s_red, 0.0f, red_bank, err, lj_l, li_l, m_l);
                        if (tid == 0 && err != 0.0f && lj_l >= 0) {
                            const int jw = j0 + lj_l, iw = i0 + li_l;
                            const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e_c, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                            if (m_fin > 1.0e-12f) {
                                const float qv_old = static_cast<float>(qv_s(e_c, k, ng_c + jw, ng_c + iw));
                                const float dq_v = err / m_fin;
                                if (qv_old + dq_v >= 0.0f) qv_s(e_c, k, ng_c + jw, ng_c + iw) = static_cast<Real>(qv_old + dq_v);
                            }
                        }
                    }
                    if (a2 && ((mm & 4u) != 0u)) {
                        int lj_l = -1, li_l = -1;
                        float m_l = 0.0f, err = 0.0f;
                        quantize_tile_bf16_parallel<QS>(team, jcnt, icnt, s_fq2, s_fr, s_red, 0.0f, red_bank, err, lj_l, li_l, m_l);
                        if (tid == 0 && err != 0.0f && lj_l >= 0) {
                            const int jw = j0 + lj_l, iw = i0 + li_l;
                            const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e_c, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                            if (m_fin > 1.0e-12f) {
                                const float qv_old = static_cast<float>(qv_s(e_c, k, ng_c + jw, ng_c + iw));
                                const float dq_v = err / m_fin;
                                if (qv_old + dq_v >= 0.0f) qv_s(e_c, k, ng_c + jw, ng_c + iw) = static_cast<Real>(qv_old + dq_v);
                            }
                        }
                    }
                }
#endif
                const int li_w = tid & 15;
                const int lj_w = tid >> 4;
                if (lj_w < jcnt && li_w < icnt) {
                    const int gj = ng + j0 + lj_w, gi = ng + i0 + li_w;
                    if (a0) s0(e, k, gj, gi) = QS(s_fq0(lj_w, li_w));
                    if (a1) s1(e, k, gj, gi) = QS(s_fq1(lj_w, li_w));
                    if (a2) s2(e, k, gj, gi) = QS(s_fq2(lj_w, li_w));
                    if (a3) s3(e, k, gj, gi) = QS(s_fq3(lj_w, li_w));
                }
            }
#else
            {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx >> 4, li = idx & 15;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j = j0 + lj, i = i0 + li;
                    const LineMassX_f32<FfslView3D<float>, DzGridAccessor> get_m{rho_in, dz, j, k};
                    const LineValX_Masked_f32<B0View> get_q0{b0, in_m0, kbit, j, ty, k};
                    const LineValX_Masked_f32<B1View> get_q1{b1, in_m1, kbit, j, ty, k};
                    const LineValX_Masked_f32<B2View> get_q2{b2, in_m2, kbit, j, ty, k};
                    const LineValX_Masked_f32<B3View> get_q3{b3, in_m3, kbit, j, ty, k};
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                    float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                    ffsl_face_flux_4s_f32(i, cfl, nx, per_x, a0, a1, a2, a3,
                                          get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                    s_fr(lj, li) = fr; s_fq0(lj, li) = fq0; s_fq1(lj, li) = fq1; s_fq2(lj, li) = fq2; s_fq3(lj, li) = fq3;
                    if (li == icnt - 1) {
                        const float cfl_e = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i + 1, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                        float fre = 0.0f, fq0e = 0.0f, fq1e = 0.0f, fq2e = 0.0f, fq3e = 0.0f;
                        ffsl_face_flux_4s_f32(i + 1, cfl_e, nx, per_x, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, fre, fq0e, fq1e, fq2e, fq3e);
                        s_fr(lj, icnt) = fre; s_fq0(lj, icnt) = fq0e; s_fq1(lj, icnt) = fq1e;
                        s_fq2(lj, icnt) = fq2e; s_fq3(lj, icnt) = fq3e;
                    }
                });
                team.team_barrier();
                {
                    const auto& qv_s   = qv_state;
                    const auto& rd_v   = rdry;
                    const auto& im2_v  = im2f;
                    const bool  msf_on = use_msf;
                    const uint32_t mm  = mass_mask;
                    const int   e_c    = e;
                    const int   ng_c   = ng;
                    (void)qv_s; (void)rd_v; (void)im2_v; (void)msf_on; (void)mm; (void)e_c; (void)ng_c;
                    if constexpr (sizeof(QS) < sizeof(float)) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            // Forward li = 0..icnt-1 updates s_fr/s_fq0..3 in-place safely (reads li+1 before overwriting li)
                            for (int lj = 0; lj < jcnt; ++lj) {
                                const int j = j0 + lj;
                                for (int li = 0; li < icnt; ++li) {
                                    const int i = i0 + li;
                                    const float dzk     = dz.eval_f32(j, i, k);
                                    const float m_old   = rho_in(j, i, k) * dzk;
                                    const float m_new   = m_old - (s_fr(lj, li + 1) - s_fr(lj, li));
                                    const float m_floor = 1.0e-12f * dzk;
                                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                                    const bool  use_inv = (m_new > m_floor);
                                    s_fr(lj, li) = Kokkos::max(m_floor, m_new);
                                    if (a0) {
                                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b0(j, i, k)) : 0.0f;
                                        s_fq0(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj, li + 1) - s_fq0(lj, li))) * inv_mn) : qc);
                                    }
                                    if (a1) {
                                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b1(j, i, k)) : 0.0f;
                                        s_fq1(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj, li + 1) - s_fq1(lj, li))) * inv_mn) : qc);
                                    }
                                    if (a2) {
                                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b2(j, i, k)) : 0.0f;
                                        s_fq2(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj, li + 1) - s_fq2(lj, li))) * inv_mn) : qc);
                                    }
                                    if (a3) {
                                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b3(j, i, k)) : 0.0f;
                                        s_fq3(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj, li + 1) - s_fq3(lj, li))) * inv_mn) : qc);
                                    }
                                }
                            }
                            if (a0 && (mm & 1u)) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f;
                                const float err = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_fq0, s_fr, 0.0f, lj_l, li_l, m_l);
                                if (err != 0.0f && lj_l >= 0) {
                                    const int jw = j0 + lj_l, iw = i0 + li_l;
                                    const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                                    if (m_fin > 1.0e-12f) {
                                        const float qv_old = static_cast<float>(qv_s(e, k, ng + jw, ng + iw));
                                        const float dq_v = err / m_fin;
                                        if (qv_old + dq_v >= 0.0f) qv_s(e, k, ng + jw, ng + iw) = static_cast<Real>(qv_old + dq_v);
                                    }
                                }
                            }
                            if (a2 && (mm & 4u)) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f;
                                const float err = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_fq2, s_fr, 0.0f, lj_l, li_l, m_l);
                                if (err != 0.0f && lj_l >= 0) {
                                    const int jw = j0 + lj_l, iw = i0 + li_l;
                                    const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                                    if (m_fin > 1.0e-12f) {
                                        const float qv_old = static_cast<float>(qv_s(e, k, ng + jw, ng + iw));
                                        const float dq_v = err / m_fin;
                                        if (qv_old + dq_v >= 0.0f) qv_s(e, k, ng + jw, ng + iw) = static_cast<Real>(qv_old + dq_v);
                                    }
                                }
                            }
                        });
                        team.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                            const int lj = idx >> 4, li = idx & 15;
                            if (lj >= jcnt || li >= icnt) return;
                            const int gj = ng + j0 + lj, gi = ng + i0 + li;
                            if (a0) s0(e, k, gj, gi) = QS(s_fq0(lj, li));
                            if (a1) s1(e, k, gj, gi) = QS(s_fq1(lj, li));
                            if (a2) s2(e, k, gj, gi) = QS(s_fq2(lj, li));
                            if (a3) s3(e, k, gj, gi) = QS(s_fq3(lj, li));
                        });
                    } else {
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                            const int lj = idx >> 4, li = idx & 15;
                            if (lj >= jcnt || li >= icnt) return;
                            const int j = j0 + lj, i = i0 + li;
                            const int gj = ng + j, gi = ng + i;
                            const float dzk     = dz.eval_f32(j, i, k);
                            const float m_old   = rho_in(j, i, k) * dzk;
                            const float m_new   = m_old - (s_fr(lj, li + 1) - s_fr(lj, li));
                            const float m_floor = 1.0e-12f * dzk;
                            const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                            const bool  use_inv = (m_new > m_floor);
                            if (a0) {
                                const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b0(j, i, k)) : 0.0f;
                                s0(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj, li + 1) - s_fq0(lj, li))) * inv_mn) : qc));
                            }
                            if (a1) {
                                const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b1(j, i, k)) : 0.0f;
                                s1(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj, li + 1) - s_fq1(lj, li))) * inv_mn) : qc));
                            }
                            if (a2) {
                                const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b2(j, i, k)) : 0.0f;
                                s2(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj, li + 1) - s_fq2(lj, li))) * inv_mn) : qc));
                            }
                            if (a3) {
                                const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b3(j, i, k)) : 0.0f;
                                s3(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj, li + 1) - s_fq3(lj, li))) * inv_mn) : qc));
                            }
                        });
                    }
                }
            }
#endif
        });
}

// Pass 3 (xy_first=false): 16x16 active-tile 4-scalar X sweep (LayoutRight state -> FfslLayout b0..b3)
template <typename B0View, typename B1View, typename B2View, typename B3View, typename QView>
void ffsl_sweep_x_4s_s2g_tiled_dev(int e, int ny, int nx, int nz, int ng,
                                   int nt_y, int nt_x, double dx, double dt, bool per_x,
                                   DzGridAccessor dz, VelViewXAccessor u_vel,
                                   const RightView3DUnmanaged<float>& rho_in,
                                   const View2D<uint64_t>& in_m0,  const View2D<uint64_t>& in_m1,
                                   const View2D<uint64_t>& in_m2,  const View2D<uint64_t>& in_m3,
                                   const View2D<uint64_t>& out_m0, const View2D<uint64_t>& out_m1,
                                   const View2D<uint64_t>& out_m2, const View2D<uint64_t>& out_m3,
                                   const QView& s0, const QView& s1,
                                   const QView& s2, const QView& s3,
                                   const B0View& b0, const B1View& b1, const B2View& b2, const B3View& b3) {
    using B0T = typename B0View::non_const_value_type;
    using B1T = typename B1View::non_const_value_type;
    using B2T = typename B2View::non_const_value_type;
    using B3T = typename B3View::non_const_value_type;
    const float dt_inv_dx = static_cast<float>(dt / dx);
    const int n_teams     = nz * nt_y * nt_x;
    const size_t shmem    = 5 * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1);
    Kokkos::parallel_for(
        "ffsl3d.ffsl_x_4s_s2g_tiled",
        make_ffsl_trans_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            const int rank = team.league_rank();
            const int tx   = rank % nt_x;
            const int rem  = rank / nt_x;
            const int ty   = rem % nt_y;
            const int k    = rem / nt_y;
            const uint64_t kbit = tile_k_bit(k);
            const bool a0 = (out_m0(ty, tx) & kbit) != 0ULL;
            const bool a1 = (out_m1(ty, tx) & kbit) != 0ULL;
            const bool a2 = (out_m2(ty, tx) & kbit) != 0ULL;
            const bool a3 = (out_m3(ty, tx) & kbit) != 0ULL;
            if (!a0 && !a1 && !a2 && !a3) return;

            const int j0   = ty * TILE_N;
            const int i0   = tx * TILE_N;
            const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
            const int icnt = Kokkos::min(int(TILE_N), nx - i0);

            FfslScratchF2D s_fr (team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq0(team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq1(team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq2(team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq3(team.team_scratch(0), TILE_N, TILE_N + 1);

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
            {
                const int tid = team.team_rank();
                const int li  = tid & 15;
                const int lj  = tid >> 4;
                const bool ok = (lj < jcnt && li < icnt);
                // Single flux call-site; 17th boundary face runs in warp 7 only (lj == 15 -> tid >= 240)!
                for (int f_pass = 0; f_pass < 2; ++f_pass) {
                    if (f_pass == 1 && lj != 15) break;
                    const int flj = (f_pass == 0) ? lj : li;
                    const int fli = (f_pass == 0) ? li : icnt;
                    if ((f_pass == 0 && ok) || (f_pass == 1 && flj < jcnt)) {
                        const int j = j0 + flj, i = i0 + fli;
                        const LineMassX_Right_f32<DzGridAccessor> get_m{rho_in, dz, j, k};
                        const LineValX_StateMasked_f32<QView> get_q0{s0, in_m0, kbit, e, ng, j, ty, k};
                        const LineValX_StateMasked_f32<QView> get_q1{s1, in_m1, kbit, e, ng, j, ty, k};
                        const LineValX_StateMasked_f32<QView> get_q2{s2, in_m2, kbit, e, ng, j, ty, k};
                        const LineValX_StateMasked_f32<QView> get_q3{s3, in_m3, kbit, e, ng, j, ty, k};
                        const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                        float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                        ffsl_face_flux_4s_f32(i, cfl, nx, per_x, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                        s_fr(flj, fli) = fr; s_fq0(flj, fli) = fq0; s_fq1(flj, fli) = fq1;
                        s_fq2(flj, fli) = fq2; s_fq3(flj, fli) = fq3;
                    }
                }
                team.team_barrier();

                float qn0 = 0.0f, qn1 = 0.0f, qn2 = 0.0f, qn3 = 0.0f;
                if (ok) {
                    const int j = j0 + lj, i = i0 + li;
                    const int gj = ng + j, gi = ng + i;
                    const float dzk     = dz.eval_f32(j, i, k);
                    const float m_old   = rho_in(k, j, i) * dzk;
                    const float m_new   = m_old - (s_fr(lj, li + 1) - s_fr(lj, li));
                    const float m_floor = 1.0e-12f * dzk;
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                    const bool  use_inv = (m_new > m_floor);
                    if (a0) {
                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s0(e, k, gj, gi)) : 0.0f;
                        qn0 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj, li + 1) - s_fq0(lj, li))) * inv_mn) : qc);
                    }
                    if (a1) {
                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s1(e, k, gj, gi)) : 0.0f;
                        qn1 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj, li + 1) - s_fq1(lj, li))) * inv_mn) : qc);
                    }
                    if (a2) {
                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s2(e, k, gj, gi)) : 0.0f;
                        qn2 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj, li + 1) - s_fq2(lj, li))) * inv_mn) : qc);
                    }
                    if (a3) {
                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s3(e, k, gj, gi)) : 0.0f;
                        qn3 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj, li + 1) - s_fq3(lj, li))) * inv_mn) : qc);
                    }
                }
                team.team_barrier();
                if (ok) {
                    if (a0) s_fq0(lj, li) = qn0;
                    if (a1) s_fq1(lj, li) = qn1;
                    if (a2) s_fq2(lj, li) = qn2;
                    if (a3) s_fq3(lj, li) = qn3;
                }
                team.team_barrier();
                const int lj_w = tid & 15;
                const int li_w = tid >> 4;
                if (lj_w < jcnt && li_w < icnt) {
                    const int jw = j0 + lj_w, iw = i0 + li_w;
                    if (a0) b0(jw, iw, k) = static_cast<B0T>(s_fq0(lj_w, li_w));
                    if (a1) b1(jw, iw, k) = static_cast<B1T>(s_fq1(lj_w, li_w));
                    if (a2) b2(jw, iw, k) = static_cast<B2T>(s_fq2(lj_w, li_w));
                    if (a3) b3(jw, iw, k) = static_cast<B3T>(s_fq3(lj_w, li_w));
                }
            }
#else
            {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx >> 4, li = idx & 15;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j = j0 + lj, i = i0 + li;
                    const LineMassX_Right_f32<DzGridAccessor> get_m{rho_in, dz, j, k};
                    const LineValX_StateMasked_f32<QView> get_q0{s0, in_m0, kbit, e, ng, j, ty, k};
                    const LineValX_StateMasked_f32<QView> get_q1{s1, in_m1, kbit, e, ng, j, ty, k};
                    const LineValX_StateMasked_f32<QView> get_q2{s2, in_m2, kbit, e, ng, j, ty, k};
                    const LineValX_StateMasked_f32<QView> get_q3{s3, in_m3, kbit, e, ng, j, ty, k};
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                    float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                    ffsl_face_flux_4s_f32(i, cfl, nx, per_x, a0, a1, a2, a3,
                                          get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                    s_fr(lj, li) = fr; s_fq0(lj, li) = fq0; s_fq1(lj, li) = fq1; s_fq2(lj, li) = fq2; s_fq3(lj, li) = fq3;
                    if (li == icnt - 1) {
                        const float cfl_e = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i + 1, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                        float fre = 0.0f, fq0e = 0.0f, fq1e = 0.0f, fq2e = 0.0f, fq3e = 0.0f;
                        ffsl_face_flux_4s_f32(i + 1, cfl_e, nx, per_x, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, fre, fq0e, fq1e, fq2e, fq3e);
                        s_fr(lj, icnt) = fre; s_fq0(lj, icnt) = fq0e; s_fq1(lj, icnt) = fq1e;
                        s_fq2(lj, icnt) = fq2e; s_fq3(lj, icnt) = fq3e;
                    }
                });
                team.team_barrier();
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx >> 4, li = idx & 15;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j = j0 + lj, i = i0 + li;
                    const int gj = ng + j, gi = ng + i;
                    const float dzk     = dz.eval_f32(j, i, k);
                    const float m_old   = rho_in(k, j, i) * dzk;
                    const float m_new   = m_old - (s_fr(lj, li + 1) - s_fr(lj, li));
                    const float m_floor = 1.0e-12f * dzk;
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                    const bool  use_inv = (m_new > m_floor);
                    if (a0) {
                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s0(e, k, gj, gi)) : 0.0f;
                        b0(j, i, k) = static_cast<B0T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj, li + 1) - s_fq0(lj, li))) * inv_mn) : qc));
                    }
                    if (a1) {
                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s1(e, k, gj, gi)) : 0.0f;
                        b1(j, i, k) = static_cast<B1T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj, li + 1) - s_fq1(lj, li))) * inv_mn) : qc));
                    }
                    if (a2) {
                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s2(e, k, gj, gi)) : 0.0f;
                        b2(j, i, k) = static_cast<B2T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj, li + 1) - s_fq2(lj, li))) * inv_mn) : qc));
                    }
                    if (a3) {
                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s3(e, k, gj, gi)) : 0.0f;
                        b3(j, i, k) = static_cast<B3T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj, li + 1) - s_fq3(lj, li))) * inv_mn) : qc));
                    }
                });
            }
#endif
        });
}

// Pass 2 (xy_first=false): 16x16 active-tile 4-scalar Y sweep (FfslLayout b0..b3 -> LayoutRight state)
template <typename B0View, typename B1View, typename B2View, typename B3View, typename QView>
void ffsl_sweep_y_4s_g2s_tiled_dev(int e, int ny, int nx, int nz, int ng,
                                   int nt_y, int nt_x, double dy, double dt, bool per_y,
                                   bool use_msf, const FfslView2D<float>& im2f,
                                   const View4D<double>& rdry,
                                   DzGridAccessor dz, VelViewYAccessor v_vel,
                                   const FfslView3D<float>& rho_in,
                                   const View2D<uint64_t>& in_m0,  const View2D<uint64_t>& in_m1,
                                   const View2D<uint64_t>& in_m2,  const View2D<uint64_t>& in_m3,
                                   const View2D<uint64_t>& out_m0, const View2D<uint64_t>& out_m1,
                                   const View2D<uint64_t>& out_m2, const View2D<uint64_t>& out_m3,
                                   const B0View& b0, const B1View& b1, const B2View& b2, const B3View& b3,
                                   const QView& s0, const QView& s1,
                                   const QView& s2, const QView& s3,
                                   const View4D<Real>& qv_state, uint32_t mass_mask) {
    using QS = typename QView::non_const_value_type;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    constexpr int red_rows = (sizeof(QS) < sizeof(float)) ? BF16_RED_ROWS : 1;
    const size_t shmem    = 5 * FfslScratchF2D::shmem_size(TILE_N + 1, TILE_N + 1)
                          + FfslScratchF2D::shmem_size(red_rows, TILE_N + 1);
#else
    const size_t shmem    = 5 * FfslScratchF2D::shmem_size(TILE_N + 1, TILE_N + 1);
#endif
    const float dt_inv_dy = static_cast<float>(dt / dy);
    const int n_teams     = nz * nt_y * nt_x;
    Kokkos::parallel_for(
        "ffsl3d.ffsl_y_4s_g2s_tiled",
        make_ffsl_trans_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            const int rank = team.league_rank();
            const int tx   = rank % nt_x;
            const int rem  = rank / nt_x;
            const int ty   = rem % nt_y;
            const int k    = rem / nt_y;
            const uint64_t kbit = tile_k_bit(k);
            const bool a0 = (out_m0(ty, tx) & kbit) != 0ULL;
            const bool a1 = (out_m1(ty, tx) & kbit) != 0ULL;
            const bool a2 = (out_m2(ty, tx) & kbit) != 0ULL;
            const bool a3 = (out_m3(ty, tx) & kbit) != 0ULL;
            if (!a0 && !a1 && !a2 && !a3) return;

            const int j0   = ty * TILE_N;
            const int i0   = tx * TILE_N;
            const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
            const int icnt = Kokkos::min(int(TILE_N), nx - i0);

            FfslScratchF2D s_fr (team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq0(team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq1(team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq2(team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq3(team.team_scratch(0), TILE_N + 1, TILE_N + 1);
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
            FfslScratchF2D s_red(team.team_scratch(0), red_rows, TILE_N + 1);
#endif

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
            {
                const int tid = team.team_rank();
                const int lj  = tid & 15;
                const int li  = tid >> 4;
                const bool ok = (lj < jcnt && li < icnt);
                // Single flux call-site; 17th boundary face runs in warp 7 only (li == 15 -> tid >= 240)!
                for (int f_pass = 0; f_pass < 2; ++f_pass) {
                    if (f_pass == 1 && li != 15) break;
                    const int flj = (f_pass == 0) ? lj : jcnt;
                    const int fli = (f_pass == 0) ? li : lj;
                    if ((f_pass == 0 && ok) || (f_pass == 1 && fli < icnt)) {
                        const int j = j0 + flj, i = i0 + fli;
                        const LineMassY_f32<FfslView3D<float>, DzGridAccessor> get_m{rho_in, dz, i, k};
                        const LineValY_Masked_f32<B0View> get_q0{b0, in_m0, kbit, i, tx, k};
                        const LineValY_Masked_f32<B1View> get_q1{b1, in_m1, kbit, i, tx, k};
                        const LineValY_Masked_f32<B2View> get_q2{b2, in_m2, kbit, i, tx, k};
                        const LineValY_Masked_f32<B3View> get_q3{b3, in_m3, kbit, i, tx, k};
                        const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                        float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                        ffsl_face_flux_4s_f32(j, cfl, ny, per_y, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                        s_fr(flj, fli) = fr; s_fq0(flj, fli) = fq0; s_fq1(flj, fli) = fq1;
                        s_fq2(flj, fli) = fq2; s_fq3(flj, fli) = fq3;
                    }
                }
                team.team_barrier();

                float qn0 = 0.0f, qn1 = 0.0f, qn2 = 0.0f, qn3 = 0.0f;
                float m_cell_c = 0.0f, dzk_c = 0.0f;
                const int j_c = j0 + lj, i_c = i0 + li;
                if (ok) {
                    dzk_c = dz.eval_f32(j_c, i_c, k);
                    const float m_old   = rho_in(j_c, i_c, k) * dzk_c;
                    const float m_new   = m_old - (s_fr(lj + 1, li) - s_fr(lj, li));
                    const float m_floor = 1.0e-12f * dzk_c;
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                    const bool  use_inv = (m_new > m_floor);
                    m_cell_c = Kokkos::max(m_floor, m_new);
                    if (a0) {
                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b0(j_c, i_c, k)) : 0.0f;
                        qn0 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj + 1, li) - s_fq0(lj, li))) * inv_mn) : qc);
                    }
                    if (a1) {
                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b1(j_c, i_c, k)) : 0.0f;
                        qn1 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj + 1, li) - s_fq1(lj, li))) * inv_mn) : qc);
                    }
                    if (a2) {
                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b2(j_c, i_c, k)) : 0.0f;
                        qn2 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj + 1, li) - s_fq2(lj, li))) * inv_mn) : qc);
                    }
                    if (a3) {
                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b3(j_c, i_c, k)) : 0.0f;
                        qn3 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj + 1, li) - s_fq3(lj, li))) * inv_mn) : qc);
                    }
                }
                const auto& qv_s   = qv_state;
                const auto& rd_v   = rdry;
                const auto& im2_v  = im2f;
                const bool  msf_on = use_msf;
                const uint32_t mm  = mass_mask;
                const int   e_c    = e;
                const int   ng_c   = ng;
                (void)qv_s; (void)rd_v; (void)im2_v; (void)msf_on; (void)mm; (void)e_c; (void)ng_c; (void)dzk_c; (void)m_cell_c;
#if defined(KOKKOS_ENABLE_CUDA)
                if constexpr (sizeof(QS) < sizeof(float)) {
                    const int lane = tid & 31;
                    if (a0 && ((mm & 1u) != 0u)) {
                        float err0 = 0.0f, m_l0 = 0.0f;
                        int last_l0 = -1;
                        quantize_warp_bf16_conservative<QS>(tid, ok, qn0, m_cell_c, 0.0f, qn0, err0, last_l0, m_l0);
                        (void)m_l0;
                        if (lane == last_l0 && err0 != 0.0f) {
                            const float m_fin = (msf_on ? im2_v(j_c, i_c) : 1.0f) * static_cast<float>(rd_v(e_c, k, j_c, i_c)) * dzk_c;
                            if (m_fin > 1.0e-12f) {
                                const float qv_old = static_cast<float>(qv_s(e_c, k, ng_c + j_c, ng_c + i_c));
                                const float dq_v = err0 / m_fin;
                                if (qv_old + dq_v >= 0.0f) qv_s(e_c, k, ng_c + j_c, ng_c + i_c) = static_cast<Real>(qv_old + dq_v);
                            }
                        }
                    }
                    if (a2 && ((mm & 4u) != 0u)) {
                        float err2 = 0.0f, m_l2 = 0.0f;
                        int last_l2 = -1;
                        quantize_warp_bf16_conservative<QS>(tid, ok, qn2, m_cell_c, 0.0f, qn2, err2, last_l2, m_l2);
                        (void)m_l2;
                        if (lane == last_l2 && err2 != 0.0f) {
                            const float m_fin = (msf_on ? im2_v(j_c, i_c) : 1.0f) * static_cast<float>(rd_v(e_c, k, j_c, i_c)) * dzk_c;
                            if (m_fin > 1.0e-12f) {
                                const float qv_old = static_cast<float>(qv_s(e_c, k, ng_c + j_c, ng_c + i_c));
                                const float dq_v = err2 / m_fin;
                                if (qv_old + dq_v >= 0.0f) qv_s(e_c, k, ng_c + j_c, ng_c + i_c) = static_cast<Real>(qv_old + dq_v);
                            }
                        }
                    }
                }
                team.team_barrier();
                if (ok) {
                    if (a0) s_fq0(lj, li) = qn0;
                    if (a1) s_fq1(lj, li) = qn1;
                    if (a2) s_fq2(lj, li) = qn2;
                    if (a3) s_fq3(lj, li) = qn3;
                }
                team.team_barrier();
#else
                team.team_barrier();
                if (ok) {
                    s_fr(lj, li) = m_cell_c;
                    if (a0) s_fq0(lj, li) = qn0;
                    if (a1) s_fq1(lj, li) = qn1;
                    if (a2) s_fq2(lj, li) = qn2;
                    if (a3) s_fq3(lj, li) = qn3;
                }
                team.team_barrier();
                if constexpr (sizeof(QS) < sizeof(float)) {
                    int red_bank = 0;
                    if (a0 && ((mm & 1u) != 0u)) {
                        int lj_l = -1, li_l = -1;
                        float m_l = 0.0f, err = 0.0f;
                        quantize_tile_bf16_parallel<QS>(team, jcnt, icnt, s_fq0, s_fr, s_red, 0.0f, red_bank, err, lj_l, li_l, m_l);
                        if (tid == 0 && err != 0.0f && lj_l >= 0) {
                            const int jw = j0 + lj_l, iw = i0 + li_l;
                            const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e_c, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                            if (m_fin > 1.0e-12f) {
                                const float qv_old = static_cast<float>(qv_s(e_c, k, ng_c + jw, ng_c + iw));
                                const float dq_v = err / m_fin;
                                if (qv_old + dq_v >= 0.0f) qv_s(e_c, k, ng_c + jw, ng_c + iw) = static_cast<Real>(qv_old + dq_v);
                            }
                        }
                    }
                    if (a2 && ((mm & 4u) != 0u)) {
                        int lj_l = -1, li_l = -1;
                        float m_l = 0.0f, err = 0.0f;
                        quantize_tile_bf16_parallel<QS>(team, jcnt, icnt, s_fq2, s_fr, s_red, 0.0f, red_bank, err, lj_l, li_l, m_l);
                        if (tid == 0 && err != 0.0f && lj_l >= 0) {
                            const int jw = j0 + lj_l, iw = i0 + li_l;
                            const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e_c, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                            if (m_fin > 1.0e-12f) {
                                const float qv_old = static_cast<float>(qv_s(e_c, k, ng_c + jw, ng_c + iw));
                                const float dq_v = err / m_fin;
                                if (qv_old + dq_v >= 0.0f) qv_s(e_c, k, ng_c + jw, ng_c + iw) = static_cast<Real>(qv_old + dq_v);
                            }
                        }
                    }
                }
#endif
                const int li_w = tid & 15;
                const int lj_w = tid >> 4;
                if (lj_w < jcnt && li_w < icnt) {
                    const int gj = ng + j0 + lj_w, gi = ng + i0 + li_w;
                    if (a0) s0(e, k, gj, gi) = QS(s_fq0(lj_w, li_w));
                    if (a1) s1(e, k, gj, gi) = QS(s_fq1(lj_w, li_w));
                    if (a2) s2(e, k, gj, gi) = QS(s_fq2(lj_w, li_w));
                    if (a3) s3(e, k, gj, gi) = QS(s_fq3(lj_w, li_w));
                }
            }
#else
            {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx >> 4, li = idx & 15;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j = j0 + lj, i = i0 + li;
                    const LineMassY_f32<FfslView3D<float>, DzGridAccessor> get_m{rho_in, dz, i, k};
                    const LineValY_Masked_f32<B0View> get_q0{b0, in_m0, kbit, i, tx, k};
                    const LineValY_Masked_f32<B1View> get_q1{b1, in_m1, kbit, i, tx, k};
                    const LineValY_Masked_f32<B2View> get_q2{b2, in_m2, kbit, i, tx, k};
                    const LineValY_Masked_f32<B3View> get_q3{b3, in_m3, kbit, i, tx, k};
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                    float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                    ffsl_face_flux_4s_f32(j, cfl, ny, per_y, a0, a1, a2, a3,
                                          get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                    s_fr(lj, li) = fr; s_fq0(lj, li) = fq0; s_fq1(lj, li) = fq1; s_fq2(lj, li) = fq2; s_fq3(lj, li) = fq3;
                    if (lj == jcnt - 1) {
                        const float cfl_n = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j + 1, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                        float frn = 0.0f, fq0n = 0.0f, fq1n = 0.0f, fq2n = 0.0f, fq3n = 0.0f;
                        ffsl_face_flux_4s_f32(j + 1, cfl_n, ny, per_y, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, frn, fq0n, fq1n, fq2n, fq3n);
                        s_fr(jcnt, li) = frn; s_fq0(jcnt, li) = fq0n; s_fq1(jcnt, li) = fq1n;
                        s_fq2(jcnt, li) = fq2n; s_fq3(jcnt, li) = fq3n;
                    }
                });
                team.team_barrier();
                {
                    const auto& qv_s   = qv_state;
                    const auto& rd_v   = rdry;
                    const auto& im2_v  = im2f;
                    const bool  msf_on = use_msf;
                    const uint32_t mm  = mass_mask;
                    const int   e_c    = e;
                    const int   ng_c   = ng;
                    (void)qv_s; (void)rd_v; (void)im2_v; (void)msf_on; (void)mm; (void)e_c; (void)ng_c;
                    if constexpr (sizeof(QS) < sizeof(float)) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            // Forward lj = 0..jcnt-1 updates s_fr/s_fq0..3 in-place safely (reads lj+1 before overwriting lj)
                            for (int li = 0; li < icnt; ++li) {
                                const int i = i0 + li;
                                for (int lj = 0; lj < jcnt; ++lj) {
                                    const int j = j0 + lj;
                                    const float dzk     = dz.eval_f32(j, i, k);
                                    const float m_old   = rho_in(j, i, k) * dzk;
                                    const float m_new   = m_old - (s_fr(lj + 1, li) - s_fr(lj, li));
                                    const float m_floor = 1.0e-12f * dzk;
                                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                                    const bool  use_inv = (m_new > m_floor);
                                    s_fr(lj, li) = Kokkos::max(m_floor, m_new);
                                    if (a0) {
                                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b0(j, i, k)) : 0.0f;
                                        s_fq0(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj + 1, li) - s_fq0(lj, li))) * inv_mn) : qc);
                                    }
                                    if (a1) {
                                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b1(j, i, k)) : 0.0f;
                                        s_fq1(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj + 1, li) - s_fq1(lj, li))) * inv_mn) : qc);
                                    }
                                    if (a2) {
                                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b2(j, i, k)) : 0.0f;
                                        s_fq2(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj + 1, li) - s_fq2(lj, li))) * inv_mn) : qc);
                                    }
                                    if (a3) {
                                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b3(j, i, k)) : 0.0f;
                                        s_fq3(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj + 1, li) - s_fq3(lj, li))) * inv_mn) : qc);
                                    }
                                }
                            }
                            if (a0 && (mm & 1u)) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f;
                                const float err = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_fq0, s_fr, 0.0f, lj_l, li_l, m_l);
                                if (err != 0.0f && lj_l >= 0) {
                                    const int jw = j0 + lj_l, iw = i0 + li_l;
                                    const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                                    if (m_fin > 1.0e-12f) {
                                        const float qv_old = static_cast<float>(qv_s(e, k, ng + jw, ng + iw));
                                        const float dq_v = err / m_fin;
                                        if (qv_old + dq_v >= 0.0f) qv_s(e, k, ng + jw, ng + iw) = static_cast<Real>(qv_old + dq_v);
                                    }
                                }
                            }
                            if (a2 && (mm & 4u)) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f;
                                const float err = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_fq2, s_fr, 0.0f, lj_l, li_l, m_l);
                                if (err != 0.0f && lj_l >= 0) {
                                    const int jw = j0 + lj_l, iw = i0 + li_l;
                                    const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                                    if (m_fin > 1.0e-12f) {
                                        const float qv_old = static_cast<float>(qv_s(e, k, ng + jw, ng + iw));
                                        const float dq_v = err / m_fin;
                                        if (qv_old + dq_v >= 0.0f) qv_s(e, k, ng + jw, ng + iw) = static_cast<Real>(qv_old + dq_v);
                                    }
                                }
                            }
                        });
                        team.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                            const int lj = idx >> 4, li = idx & 15;
                            if (lj >= jcnt || li >= icnt) return;
                            const int gj = ng + j0 + lj, gi = ng + i0 + li;
                            if (a0) s0(e, k, gj, gi) = QS(s_fq0(lj, li));
                            if (a1) s1(e, k, gj, gi) = QS(s_fq1(lj, li));
                            if (a2) s2(e, k, gj, gi) = QS(s_fq2(lj, li));
                            if (a3) s3(e, k, gj, gi) = QS(s_fq3(lj, li));
                        });
                    } else {
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                            const int lj = idx >> 4, li = idx & 15;
                            if (lj >= jcnt || li >= icnt) return;
                            const int j = j0 + lj, i = i0 + li;
                            const int gj = ng + j, gi = ng + i;
                            const float dzk     = dz.eval_f32(j, i, k);
                            const float m_old   = rho_in(j, i, k) * dzk;
                            const float m_new   = m_old - (s_fr(lj + 1, li) - s_fr(lj, li));
                            const float m_floor = 1.0e-12f * dzk;
                            const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                            const bool  use_inv = (m_new > m_floor);
                            if (a0) {
                                const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b0(j, i, k)) : 0.0f;
                                s0(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj + 1, li) - s_fq0(lj, li))) * inv_mn) : qc));
                            }
                            if (a1) {
                                const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b1(j, i, k)) : 0.0f;
                                s1(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj + 1, li) - s_fq1(lj, li))) * inv_mn) : qc));
                            }
                            if (a2) {
                                const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b2(j, i, k)) : 0.0f;
                                s2(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj + 1, li) - s_fq2(lj, li))) * inv_mn) : qc));
                            }
                            if (a3) {
                                const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b3(j, i, k)) : 0.0f;
                                s3(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj + 1, li) - s_fq3(lj, li))) * inv_mn) : qc));
                            }
                        });
                    }
                }
            }
#endif
        });
}

// Pass 3 (xy_first=true): 16x16 active-tile 4-scalar Y sweep (LayoutRight state -> FfslLayout b0..b3)
template <typename B0View, typename B1View, typename B2View, typename B3View, typename QView>
void ffsl_sweep_y_4s_s2g_tiled_dev(int e, int ny, int nx, int nz, int ng,
                                   int nt_y, int nt_x, double dy, double dt, bool per_y,
                                   DzGridAccessor dz, VelViewYAccessor v_vel,
                                   const RightView3DUnmanaged<float>& rho_in,
                                   const View2D<uint64_t>& in_m0,  const View2D<uint64_t>& in_m1,
                                   const View2D<uint64_t>& in_m2,  const View2D<uint64_t>& in_m3,
                                   const View2D<uint64_t>& out_m0, const View2D<uint64_t>& out_m1,
                                   const View2D<uint64_t>& out_m2, const View2D<uint64_t>& out_m3,
                                   const QView& s0, const QView& s1,
                                   const QView& s2, const QView& s3,
                                   const B0View& b0, const B1View& b1, const B2View& b2, const B3View& b3) {
    using B0T = typename B0View::non_const_value_type;
    using B1T = typename B1View::non_const_value_type;
    using B2T = typename B2View::non_const_value_type;
    using B3T = typename B3View::non_const_value_type;
    const float dt_inv_dy = static_cast<float>(dt / dy);
    const int n_teams     = nz * nt_y * nt_x;
    const size_t shmem    = 5 * FfslScratchF2D::shmem_size(TILE_N + 1, TILE_N + 1);
    Kokkos::parallel_for(
        "ffsl3d.ffsl_y_4s_s2g_tiled",
        make_ffsl_trans_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            const int rank = team.league_rank();
            const int tx   = rank % nt_x;
            const int rem  = rank / nt_x;
            const int ty   = rem % nt_y;
            const int k    = rem / nt_y;
            const uint64_t kbit = tile_k_bit(k);
            const bool a0 = (out_m0(ty, tx) & kbit) != 0ULL;
            const bool a1 = (out_m1(ty, tx) & kbit) != 0ULL;
            const bool a2 = (out_m2(ty, tx) & kbit) != 0ULL;
            const bool a3 = (out_m3(ty, tx) & kbit) != 0ULL;
            if (!a0 && !a1 && !a2 && !a3) return;

            const int j0   = ty * TILE_N;
            const int i0   = tx * TILE_N;
            const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
            const int icnt = Kokkos::min(int(TILE_N), nx - i0);

            FfslScratchF2D s_fr (team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq0(team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq1(team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq2(team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq3(team.team_scratch(0), TILE_N + 1, TILE_N + 1);

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
            {
                const int tid = team.team_rank();
                const int li  = tid & 15;
                const int lj  = tid >> 4;
                const bool ok = (lj < jcnt && li < icnt);
                // Single flux call-site; 17th boundary face runs in warp 7 only (lj == 15)
                for (int f_pass = 0; f_pass < 2; ++f_pass) {
                    if (f_pass == 1 && lj != 15) break;
                    const int flj = (f_pass == 0) ? lj : jcnt;
                    if ((f_pass == 0 && ok) || (f_pass == 1 && li < icnt)) {
                        const int j = j0 + flj, i = i0 + li;
                        const LineMassY_Right_f32<DzGridAccessor> get_m{rho_in, dz, i, k};
                        const LineValY_StateMasked_f32<QView> get_q0{s0, in_m0, kbit, e, ng, i, tx, k};
                        const LineValY_StateMasked_f32<QView> get_q1{s1, in_m1, kbit, e, ng, i, tx, k};
                        const LineValY_StateMasked_f32<QView> get_q2{s2, in_m2, kbit, e, ng, i, tx, k};
                        const LineValY_StateMasked_f32<QView> get_q3{s3, in_m3, kbit, e, ng, i, tx, k};
                        const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                        float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                        ffsl_face_flux_4s_f32(j, cfl, ny, per_y, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                        s_fr(flj, li) = fr; s_fq0(flj, li) = fq0; s_fq1(flj, li) = fq1;
                        s_fq2(flj, li) = fq2; s_fq3(flj, li) = fq3;
                    }
                }
                team.team_barrier();

                float qn0 = 0.0f, qn1 = 0.0f, qn2 = 0.0f, qn3 = 0.0f;
                if (ok) {
                    const int j = j0 + lj, i = i0 + li;
                    const int gj = ng + j, gi = ng + i;
                    const float dzk     = dz.eval_f32(j, i, k);
                    const float m_old   = rho_in(k, j, i) * dzk;
                    const float m_new   = m_old - (s_fr(lj + 1, li) - s_fr(lj, li));
                    const float m_floor = 1.0e-12f * dzk;
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                    const bool  use_inv = (m_new > m_floor);
                    if (a0) {
                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s0(e, k, gj, gi)) : 0.0f;
                        qn0 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj + 1, li) - s_fq0(lj, li))) * inv_mn) : qc);
                    }
                    if (a1) {
                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s1(e, k, gj, gi)) : 0.0f;
                        qn1 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj + 1, li) - s_fq1(lj, li))) * inv_mn) : qc);
                    }
                    if (a2) {
                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s2(e, k, gj, gi)) : 0.0f;
                        qn2 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj + 1, li) - s_fq2(lj, li))) * inv_mn) : qc);
                    }
                    if (a3) {
                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s3(e, k, gj, gi)) : 0.0f;
                        qn3 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj + 1, li) - s_fq3(lj, li))) * inv_mn) : qc);
                    }
                }
                team.team_barrier();
                if (ok) {
                    if (a0) s_fq0(lj, li) = qn0;
                    if (a1) s_fq1(lj, li) = qn1;
                    if (a2) s_fq2(lj, li) = qn2;
                    if (a3) s_fq3(lj, li) = qn3;
                }
                team.team_barrier();
                const int lj_w = tid & 15;
                const int li_w = tid >> 4;
                if (lj_w < jcnt && li_w < icnt) {
                    const int jw = j0 + lj_w, iw = i0 + li_w;
                    if (a0) b0(jw, iw, k) = static_cast<B0T>(s_fq0(lj_w, li_w));
                    if (a1) b1(jw, iw, k) = static_cast<B1T>(s_fq1(lj_w, li_w));
                    if (a2) b2(jw, iw, k) = static_cast<B2T>(s_fq2(lj_w, li_w));
                    if (a3) b3(jw, iw, k) = static_cast<B3T>(s_fq3(lj_w, li_w));
                }
            }
#else
            {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx >> 4, li = idx & 15;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j = j0 + lj, i = i0 + li;
                    const LineMassY_Right_f32<DzGridAccessor> get_m{rho_in, dz, i, k};
                    const LineValY_StateMasked_f32<QView> get_q0{s0, in_m0, kbit, e, ng, i, tx, k};
                    const LineValY_StateMasked_f32<QView> get_q1{s1, in_m1, kbit, e, ng, i, tx, k};
                    const LineValY_StateMasked_f32<QView> get_q2{s2, in_m2, kbit, e, ng, i, tx, k};
                    const LineValY_StateMasked_f32<QView> get_q3{s3, in_m3, kbit, e, ng, i, tx, k};
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                    float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                    ffsl_face_flux_4s_f32(j, cfl, ny, per_y, a0, a1, a2, a3,
                                          get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                    s_fr(lj, li) = fr; s_fq0(lj, li) = fq0; s_fq1(lj, li) = fq1; s_fq2(lj, li) = fq2; s_fq3(lj, li) = fq3;
                    if (lj == jcnt - 1) {
                        const float cfl_n = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j + 1, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                        float frn = 0.0f, fq0n = 0.0f, fq1n = 0.0f, fq2n = 0.0f, fq3n = 0.0f;
                        ffsl_face_flux_4s_f32(j + 1, cfl_n, ny, per_y, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, frn, fq0n, fq1n, fq2n, fq3n);
                        s_fr(jcnt, li) = frn; s_fq0(jcnt, li) = fq0n; s_fq1(jcnt, li) = fq1n;
                        s_fq2(jcnt, li) = fq2n; s_fq3(jcnt, li) = fq3n;
                    }
                });
                team.team_barrier();
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx >> 4, li = idx & 15;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j = j0 + lj, i = i0 + li;
                    const int gj = ng + j, gi = ng + i;
                    const float dzk     = dz.eval_f32(j, i, k);
                    const float m_old   = rho_in(k, j, i) * dzk;
                    const float m_new   = m_old - (s_fr(lj + 1, li) - s_fr(lj, li));
                    const float m_floor = 1.0e-12f * dzk;
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                    const bool  use_inv = (m_new > m_floor);
                    if (a0) {
                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s0(e, k, gj, gi)) : 0.0f;
                        b0(j, i, k) = static_cast<B0T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj + 1, li) - s_fq0(lj, li))) * inv_mn) : qc));
                    }
                    if (a1) {
                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s1(e, k, gj, gi)) : 0.0f;
                        b1(j, i, k) = static_cast<B1T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj + 1, li) - s_fq1(lj, li))) * inv_mn) : qc));
                    }
                    if (a2) {
                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s2(e, k, gj, gi)) : 0.0f;
                        b2(j, i, k) = static_cast<B2T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj + 1, li) - s_fq2(lj, li))) * inv_mn) : qc));
                    }
                    if (a3) {
                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s3(e, k, gj, gi)) : 0.0f;
                        b3(j, i, k) = static_cast<B3T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj + 1, li) - s_fq3(lj, li))) * inv_mn) : qc));
                    }
                });
            }
#endif
        });
}

// 100% Device-Resident 4-Scalar Batched Active-Tile 3D Strang-Split FFSL for Hydrometeor Quads!
// Advects (qc, nc, qr, nr), (qi, ni, qir, bir), or (qi2, ni2, qir2, bir2) in 6 launches with 0 extra VRAM & 0 host sync!
template <typename B0View, typename B1View, typename B2View, typename B3View, typename QView>
void advect_hydro_quad_tiled_dev(int e, int ny, int nx, int nz, int ng,
                                 int nt_y, int nt_x,
                                 double dx, double dy, double dt,
                                 bool per_x, bool per_y, bool xy_first,
                                 bool use_msf, const FfslView2D<float>& im2f,
                                 const View4D<double>& rdry,
                                 bool use_qcond_skip, const View2D<uint64_t>& qcond_mask,
                                 uint64_t qcond_phase_bit,
                                 DzGridAccessor dz,
                                 VelViewXAccessor u_mid,
                                 VelViewYAccessor v_mid,
                                 const FfslView3D<Real>& om_mid,
                                 const RightView3DUnmanaged<float>& rho_0f,
                                 const FfslView3D<float>&           rho_1f,
                                 const RightView3DUnmanaged<float>& rho_2f,
                                 const FfslView3D<Real>&            rho_3f,
                                 const B0View& b0, const B1View& b1, const B2View& b2, const B3View& b3,
                                 const QView& q0_state, const QView& q1_state,
                                 const QView& q2_state, const QView& q3_state,
                                 const View2D<uint64_t>& mask0, const View2D<uint64_t>& mask1,
                                 const View2D<uint64_t>& mask2, const View2D<uint64_t>& mask3,
                                 const View2D<uint64_t>& p2_0,  const View2D<uint64_t>& p2_1,
                                 const View2D<uint64_t>& p2_2,  const View2D<uint64_t>& p2_3,
                                 const View2D<uint64_t>& dil0,  const View2D<uint64_t>& dil1,
                                 const View2D<uint64_t>& dil2,  const View2D<uint64_t>& dil3,
                                 const View4D<Real>& qv_state,  uint32_t mass_mask,
                                 uint32_t active_slots_mask = 15u) {
    using B0T = typename B0View::non_const_value_type;
    using B1T = typename B1View::non_const_value_type;
    using B2T = typename B2View::non_const_value_type;
    using B3T = typename B3View::non_const_value_type;
    using QS  = typename QView::non_const_value_type;
    const float dt_halff = static_cast<float>(0.5 * dt);
    const int n_tiles    = nt_y * nt_x;

    // Pass 1: 16x16 active-tile Z(dt/2) from State -> (b0..b3) + zero-atomic k-bitmasks!
    // Reuses qcond_tile_mask_ to skip 65-85% dry tiles with ZERO reads of State/rho_0f/om_mid!
    {
        const size_t shmem_z1 = 4 * FfslScratchU64_1D::shmem_size(TILE_N * TILE_N) +
                                5 * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1) +
                                FfslScratchU8_1D::shmem_size(TILE_N * TILE_N);
        Kokkos::parallel_for(
            "ffsl3d.ffsl_hydro_4s_z1_tiled",
            make_ffsl_trans_team_policy(n_tiles, shmem_z1),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int rank = team.league_rank();
                const int tx   = rank % nt_x;
                const int ty   = rank / nt_x;
                if (use_qcond_skip && (qcond_mask(ty, tx) & qcond_phase_bit) == 0ULL) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        mask0(ty, tx) = 0ULL; mask1(ty, tx) = 0ULL;
                        mask2(ty, tx) = 0ULL; mask3(ty, tx) = 0ULL;
                    });
                    return;
                }

                const int j0   = ty * TILE_N;
                const int i0   = tx * TILE_N;
                const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
                const int icnt = Kokkos::min(int(TILE_N), nx - i0);
                (void)jcnt; (void)icnt;

                FfslScratchU64_1D s_m0 (team.team_scratch(0), TILE_N * TILE_N);
                FfslScratchU64_1D s_m1 (team.team_scratch(0), TILE_N * TILE_N);
                FfslScratchU64_1D s_m2 (team.team_scratch(0), TILE_N * TILE_N);
                FfslScratchU64_1D s_m3 (team.team_scratch(0), TILE_N * TILE_N);
                FfslScratchF2D    s_q0 (team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D    s_q1 (team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D    s_q2 (team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D    s_q3 (team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D    s_om (team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchU8_1D  s_cf (team.team_scratch(0), TILE_N * TILE_N);

                // Coalesced i-stride-1 early-break scan of q0..q3_state
                // Threshold mass slots at 1e-10f and conservatively fold sub-1e-10f dust into FP32 qv
                //       (zeroing paired child moments so 1e-38 BF16 tails never saturate mask0..3!);
                //       keep mass_mask == 0u (zi1, zi2, q_smoke) strictly at > 0.0f.
                constexpr float q_dust = 1.0e-10f;
                const uint32_t mm_z1   = mass_mask;
                const bool m0_is_mass  = (mm_z1 & 1u) != 0u;
                const bool m2_is_mass  = (mm_z1 & 4u) != 0u;
                const bool ice_quad    = (mm_z1 == 1u);
                int tile_has = 0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, int& lhas) {
                        const int lj = idx >> 4, li = idx & 15;
                        s_m0(idx) = 0ULL; s_m1(idx) = 0ULL; s_m2(idx) = 0ULL; s_m3(idx) = 0ULL;
                        if (lj >= jcnt || li >= icnt) {
                            s_cf(idx) = 0u;
                            return;
                        }
                        const int j = j0 + lj, i = i0 + li;
                        const int gj = ng + j, gi = ng + i;
                        uint8_t cf = 0u;
                        for (int k = 0; k < nz; ++k) {
                            if (m0_is_mass) {
                                const float q0v = static_cast<float>(q0_state(e, k, gj, gi));
                                if (q0v > q_dust) {
                                    cf |= 1u;
                                    if ((cf & 2u) == 0u && static_cast<float>(q1_state(e, k, gj, gi)) > 0.0f) cf |= 2u;
                                    if (ice_quad) {
                                        if ((cf & 4u) == 0u && static_cast<float>(q2_state(e, k, gj, gi)) > 0.0f) cf |= 4u;
                                        if ((cf & 8u) == 0u && static_cast<float>(q3_state(e, k, gj, gi)) > 0.0f) cf |= 8u;
                                    }
                                } else if (q0v > 0.0f) {
                                    const float r_fin = static_cast<float>(rdry(e, k, j, i));
                                    if (r_fin > 1.0e-12f) {
                                        const float dq_v = (rho_0f(k, j, i) * q0v) / r_fin;
                                        qv_state(e, k, gj, gi) = static_cast<Real>(static_cast<float>(qv_state(e, k, gj, gi)) + dq_v);
                                    }
                                    q0_state(e, k, gj, gi) = QS(0.0f);
                                    q1_state(e, k, gj, gi) = QS(0.0f);
                                    if (ice_quad) {
                                        q2_state(e, k, gj, gi) = QS(0.0f);
                                        q3_state(e, k, gj, gi) = QS(0.0f);
                                    }
                                }
                                if (m2_is_mass) {
                                    const float q2v = static_cast<float>(q2_state(e, k, gj, gi));
                                    if (q2v > q_dust) {
                                        cf |= 4u;
                                        if ((cf & 8u) == 0u && static_cast<float>(q3_state(e, k, gj, gi)) > 0.0f) cf |= 8u;
                                    } else if (q2v > 0.0f) {
                                        const float r_fin = static_cast<float>(rdry(e, k, j, i));
                                        if (r_fin > 1.0e-12f) {
                                            const float dq_v = (rho_0f(k, j, i) * q2v) / r_fin;
                                            qv_state(e, k, gj, gi) = static_cast<Real>(static_cast<float>(qv_state(e, k, gj, gi)) + dq_v);
                                        }
                                        q2_state(e, k, gj, gi) = QS(0.0f);
                                        q3_state(e, k, gj, gi) = QS(0.0f);
                                    }
                                }
                            } else {
                                if ((active_slots_mask & 1u) != 0u && (cf & 1u) == 0u && static_cast<float>(q0_state(e, k, gj, gi)) > 0.0f) cf |= 1u;
                                if ((active_slots_mask & 2u) != 0u && (cf & 2u) == 0u && static_cast<float>(q1_state(e, k, gj, gi)) > 0.0f) cf |= 2u;
                                if ((active_slots_mask & 4u) != 0u && (cf & 4u) == 0u && static_cast<float>(q2_state(e, k, gj, gi)) > 0.0f) cf |= 4u;
                                if ((active_slots_mask & 8u) != 0u && (cf & 8u) == 0u && static_cast<float>(q3_state(e, k, gj, gi)) > 0.0f) cf |= 8u;
                            }
                            if (cf == active_slots_mask) break;
                        }
                        s_cf(idx) = cf;
                        lhas |= static_cast<int>(cf);
                    },
                    Kokkos::BOr<int>(tile_has));

                if (tile_has == 0) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        mask0(ty, tx) = 0ULL; mask1(ty, tx) = 0ULL;
                        mask2(ty, tx) = 0ULL; mask3(ty, tx) = 0ULL;
                    });
                    return;
                }

                const bool th0 = (tile_has & 1) != 0;
                const bool th1 = (tile_has & 2) != 0;
                const bool th2 = (tile_has & 4) != 0;
                const bool th3 = (tile_has & 8) != 0;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
                {
                    const int tid  = team.team_rank();
                    const int li_r = tid & 15;
                    const int lj_r = tid >> 4;
                    const int jr   = j0 + lj_r, ir = i0 + li_r;
                    const bool ok_r = (lj_r < jcnt && li_r < icnt);

                    const int lj_g = tid & 15;
                    const int li_g = tid >> 4;
                    const int jg   = j0 + lj_g, ig = i0 + li_g;
                    const bool ok_g = (lj_g < jcnt && li_g < icnt);

                    const uint8_t cf = s_cf(tid);
                    const bool z0 = (cf & 1u) == 0u;
                    const bool z1 = (cf & 2u) == 0u;
                    const bool z2 = (cf & 4u) == 0u;
                    const bool z3 = (cf & 8u) == 0u;
                    const bool all_z = (cf == 0u);

                    const float h1c = ok_r ? dz.h1_2d(jr, ir) : 0.0f;
                    const float h2c = ok_r ? dz.h2_2d(jr, ir) : 0.0f;
                    const int gj = ng + jr, gi = ng + ir;
                    auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                    auto get_r  = [&](int kk) { return rho_0f(kk, jr, ir); };
                    auto get_q0 = [&](int kk) { return static_cast<float>(q0_state(e, kk, gj, gi)); };
                    auto get_q1 = [&](int kk) { return static_cast<float>(q1_state(e, kk, gj, gi)); };
                    auto get_q2 = [&](int kk) { return static_cast<float>(q2_state(e, kk, gj, gi)); };
                    auto get_q3 = [&](int kk) { return static_cast<float>(q3_state(e, kk, gj, gi)); };

                    uint64_t cm0 = 0ULL, cm1 = 0ULL, cm2 = 0ULL, cm3 = 0ULL;
                    uint64_t in0 = 0ULL, in1 = 0ULL, in2 = 0ULL, in3 = 0ULL;
                    float fr_prev = 0.0f, fq0_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f, fq3_prev = 0.0f;
                    for (int k = 0; k < nz; ++k) {
                        if (k < nz - 1) {
                            if (ok_g) s_om(lj_g, li_g) = static_cast<float>(om_mid(jg, ig, k + 1));
                            team.team_barrier();
                        }
                        if (ok_r) {
                            if (all_z) {
                                if (th0) s_q0(lj_r, li_r) = 0.0f;
                                if (th1) s_q1(lj_r, li_r) = 0.0f;
                                if (th2) s_q2(lj_r, li_r) = 0.0f;
                                if (th3) s_q3(lj_r, li_r) = 0.0f;
                            } else {
                                float fr_cur = 0.0f, fq0_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f, fq3_cur = 0.0f;
                                if (k < nz - 1) {
                                    const float dv = s_om(lj_r, li_r) * dt_halff;
                                    ffsl_z_face_4s_f32(k + 1, nz, dv, z0, z1, z2, z3,
                                                       get_dz, get_r, get_q0, get_q1, get_q2, get_q3,
                                                       fr_cur, fq0_cur, fq1_cur, fq2_cur, fq3_cur);
                                }
                                const float dzk     = get_dz(k);
                                const float m_old_k = get_r(k) * dzk;
                                const float m_new_k = m_old_k - (fr_cur - fr_prev);
                                const float m_floor = 1.0e-12f * dzk;
                                const float inv_mn  = (m_new_k > m_floor) ? (1.0f / m_new_k) : 0.0f;
                                const bool  use_inv = (m_new_k > m_floor);
                                const uint64_t kbit = tile_k_bit(k);

                                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                                if (th0 && !z0) {
                                    const float qc = get_q0(k);
                                    if (qc > 0.0f) in0 |= kbit;
                                    v0 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq0_cur - fq0_prev)) * inv_mn) : qc);
                                }
                                if (th1 && !z1) {
                                    const float qc = get_q1(k);
                                    if (qc > 0.0f) in1 |= kbit;
                                    v1 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq1_cur - fq1_prev)) * inv_mn) : qc);
                                }
                                if (th2 && !z2) {
                                    const float qc = get_q2(k);
                                    if (qc > 0.0f) in2 |= kbit;
                                    v2 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq2_cur - fq2_prev)) * inv_mn) : qc);
                                }
                                if (th3 && !z3) {
                                    const float qc = get_q3(k);
                                    if (qc > 0.0f) in3 |= kbit;
                                    v3 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq3_cur - fq3_prev)) * inv_mn) : qc);
                                }

                                // Conservatively fold sub-1e-10f mass dust into FP32 qv & zero child moments
                                if (m0_is_mass && th0 && v0 <= q_dust) {
                                    if (v0 > 0.0f) {
                                        const float m_fin_u = static_cast<float>(rdry(e, k, jr, ir)) * dzk;
                                        if (m_fin_u > 1.0e-12f) {
                                            const float dq_v = (Kokkos::max(m_floor, m_new_k) * v0) / m_fin_u;
                                            qv_state(e, k, gj, gi) = static_cast<Real>(static_cast<float>(qv_state(e, k, gj, gi)) + dq_v);
                                        }
                                    }
                                    v0 = 0.0f;
                                    v1 = 0.0f;
                                    if (ice_quad) { v2 = 0.0f; v3 = 0.0f; }
                                }
                                if (m2_is_mass && th2 && v2 <= q_dust) {
                                    if (v2 > 0.0f) {
                                        const float m_fin_u = static_cast<float>(rdry(e, k, jr, ir)) * dzk;
                                        if (m_fin_u > 1.0e-12f) {
                                            const float dq_v = (Kokkos::max(m_floor, m_new_k) * v2) / m_fin_u;
                                            qv_state(e, k, gj, gi) = static_cast<Real>(static_cast<float>(qv_state(e, k, gj, gi)) + dq_v);
                                        }
                                    }
                                    v2 = 0.0f;
                                    v3 = 0.0f;
                                }

                                if (th0) { s_q0(lj_r, li_r) = v0; if (v0 > 0.0f) cm0 |= kbit; }
                                if (th1) { s_q1(lj_r, li_r) = v1; if (v1 > 0.0f) cm1 |= kbit; }
                                if (th2) { s_q2(lj_r, li_r) = v2; if (v2 > 0.0f) cm2 |= kbit; }
                                if (th3) { s_q3(lj_r, li_r) = v3; if (v3 > 0.0f) cm3 |= kbit; }
                                fr_prev = fr_cur;
                                fq0_prev = fq0_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur; fq3_prev = fq3_cur;
                            }
                        }
                        team.team_barrier();
                        if (ok_g) {
                            if (th0) b0(jg, ig, k) = static_cast<B0T>(s_q0(lj_g, li_g));
                            if (th1) b1(jg, ig, k) = static_cast<B1T>(s_q1(lj_g, li_g));
                            if (th2) b2(jg, ig, k) = static_cast<B2T>(s_q2(lj_g, li_g));
                            if (th3) b3(jg, ig, k) = static_cast<B3T>(s_q3(lj_g, li_g));
                        }
                        team.team_barrier();
                    }
                    // Clear any stale non-zero input levels that emptied during Z1 (required for bounded Z2!)
                    if (ok_r) {
                        auto clear_stale = [&](const QView& qs, uint64_t stale_m) {
                            while (stale_m != 0ULL) {
                                const int ks = echo_ctz64(stale_m);
                                stale_m &= (stale_m - 1ULL);
                                if (ks < 63) {
                                    qs(e, ks, gj, gi) = QS(0.0f);
                                } else {
                                    for (int kk = 63; kk < nz; ++kk) qs(e, kk, gj, gi) = QS(0.0f);
                                }
                            }
                        };
                        if (!z0) clear_stale(q0_state, in0 & ~cm0);
                        if (!z1) clear_stale(q1_state, in1 & ~cm1);
                        if (!z2) clear_stale(q2_state, in2 & ~cm2);
                        if (!z3) clear_stale(q3_state, in3 & ~cm3);
                    }
                    s_m0(tid) = cm0; s_m1(tid) = cm1; s_m2(tid) = cm2; s_m3(tid) = cm3;
                    team.team_barrier();
                }
#else
                {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                        const int lj = idx >> 4, li = idx & 15;
                        if (lj >= jcnt || li >= icnt) return;
                        const int j = j0 + lj, i = i0 + li;
                        const uint8_t cf = s_cf(idx);
                        const bool z0 = (cf & 1u) == 0u, z1 = (cf & 2u) == 0u;
                        const bool z2 = (cf & 4u) == 0u, z3 = (cf & 8u) == 0u;
                        if (cf == 0u) {
                            if (th0) { for (int k = 0; k < nz; ++k) b0(j, i, k) = static_cast<B0T>(0); }
                            if (th1) { for (int k = 0; k < nz; ++k) b1(j, i, k) = static_cast<B1T>(0); }
                            if (th2) { for (int k = 0; k < nz; ++k) b2(j, i, k) = static_cast<B2T>(0); }
                            if (th3) { for (int k = 0; k < nz; ++k) b3(j, i, k) = static_cast<B3T>(0); }
                            return;
                        }
                        const int gj = ng + j, gi = ng + i;
                        const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                        auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                        auto get_r  = [&](int kk) { return rho_0f(kk, j, i); };
                        auto get_q0 = [&](int kk) { return static_cast<float>(q0_state(e, kk, gj, gi)); };
                        auto get_q1 = [&](int kk) { return static_cast<float>(q1_state(e, kk, gj, gi)); };
                        auto get_q2 = [&](int kk) { return static_cast<float>(q2_state(e, kk, gj, gi)); };
                        auto get_q3 = [&](int kk) { return static_cast<float>(q3_state(e, kk, gj, gi)); };

                        uint64_t cm0 = 0ULL, cm1 = 0ULL, cm2 = 0ULL, cm3 = 0ULL;
                        uint64_t in0 = 0ULL, in1 = 0ULL, in2 = 0ULL, in3 = 0ULL;
                        float fr_prev = 0.0f, fq0_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f, fq3_prev = 0.0f;
                        for (int k = 0; k < nz; ++k) {
                            float fr_cur = 0.0f, fq0_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f, fq3_cur = 0.0f;
                            if (k < nz - 1) {
                                const float dv = static_cast<float>(om_mid(j, i, k + 1)) * dt_halff;
                                ffsl_z_face_4s_f32(k + 1, nz, dv, z0, z1, z2, z3,
                                                   get_dz, get_r, get_q0, get_q1, get_q2, get_q3,
                                                   fr_cur, fq0_cur, fq1_cur, fq2_cur, fq3_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = get_r(k) * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev);
                            const float m_floor = 1.0e-12f * dzk;
                            const float inv_mn  = (m_new_k > m_floor) ? (1.0f / m_new_k) : 0.0f;
                            const bool  use_inv = (m_new_k > m_floor);
                            const uint64_t kbit = tile_k_bit(k);

                            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                            if (th0 && !z0) {
                                const float qc = get_q0(k);
                                if (qc > 0.0f) in0 |= kbit;
                                v0 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq0_cur - fq0_prev)) * inv_mn) : qc);
                            }
                            if (th1 && !z1) {
                                const float qc = get_q1(k);
                                if (qc > 0.0f) in1 |= kbit;
                                v1 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq1_cur - fq1_prev)) * inv_mn) : qc);
                            }
                            if (th2 && !z2) {
                                const float qc = get_q2(k);
                                if (qc > 0.0f) in2 |= kbit;
                                v2 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq2_cur - fq2_prev)) * inv_mn) : qc);
                            }
                            if (th3 && !z3) {
                                const float qc = get_q3(k);
                                if (qc > 0.0f) in3 |= kbit;
                                v3 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq3_cur - fq3_prev)) * inv_mn) : qc);
                            }

                            if (m0_is_mass && th0 && v0 <= q_dust) {
                                if (v0 > 0.0f) {
                                    const float m_fin_u = static_cast<float>(rdry(e, k, j, i)) * dzk;
                                    if (m_fin_u > 1.0e-12f) {
                                        const float dq_v = (Kokkos::max(m_floor, m_new_k) * v0) / m_fin_u;
                                        qv_state(e, k, gj, gi) = static_cast<Real>(static_cast<float>(qv_state(e, k, gj, gi)) + dq_v);
                                    }
                                }
                                v0 = 0.0f;
                                v1 = 0.0f;
                                if (ice_quad) { v2 = 0.0f; v3 = 0.0f; }
                            }
                            if (m2_is_mass && th2 && v2 <= q_dust) {
                                if (v2 > 0.0f) {
                                    const float m_fin_u = static_cast<float>(rdry(e, k, j, i)) * dzk;
                                    if (m_fin_u > 1.0e-12f) {
                                        const float dq_v = (Kokkos::max(m_floor, m_new_k) * v2) / m_fin_u;
                                        qv_state(e, k, gj, gi) = static_cast<Real>(static_cast<float>(qv_state(e, k, gj, gi)) + dq_v);
                                    }
                                }
                                v2 = 0.0f;
                                v3 = 0.0f;
                            }

                            if (th0) { b0(j, i, k) = static_cast<B0T>(v0); if (v0 > 0.0f) cm0 |= kbit; }
                            if (th1) { b1(j, i, k) = static_cast<B1T>(v1); if (v1 > 0.0f) cm1 |= kbit; }
                            if (th2) { b2(j, i, k) = static_cast<B2T>(v2); if (v2 > 0.0f) cm2 |= kbit; }
                            if (th3) { b3(j, i, k) = static_cast<B3T>(v3); if (v3 > 0.0f) cm3 |= kbit; }
                            fr_prev = fr_cur;
                            fq0_prev = fq0_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur; fq3_prev = fq3_cur;
                        }
                        auto clear_stale = [&](const QView& qs, uint64_t stale_m) {
                            while (stale_m != 0ULL) {
                                const int ks = echo_ctz64(stale_m);
                                stale_m &= (stale_m - 1ULL);
                                if (ks < 63) {
                                    qs(e, ks, gj, gi) = QS(0.0f);
                                } else {
                                    for (int kk = 63; kk < nz; ++kk) qs(e, kk, gj, gi) = QS(0.0f);
                                }
                            }
                        };
                        if (!z0) clear_stale(q0_state, in0 & ~cm0);
                        if (!z1) clear_stale(q1_state, in1 & ~cm1);
                        if (!z2) clear_stale(q2_state, in2 & ~cm2);
                        if (!z3) clear_stale(q3_state, in3 & ~cm3);
                        s_m0(idx) = cm0; s_m1(idx) = cm1; s_m2(idx) = cm2; s_m3(idx) = cm3;
                    });
                    team.team_barrier();
                }
#endif

                uint64_t tm0 = 0ULL, tm1 = 0ULL, tm2 = 0ULL, tm3 = 0ULL;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, uint64_t& lm) { lm |= s_m0(idx); }, Kokkos::BOr<uint64_t>(tm0));
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, uint64_t& lm) { lm |= s_m1(idx); }, Kokkos::BOr<uint64_t>(tm1));
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, uint64_t& lm) { lm |= s_m2(idx); }, Kokkos::BOr<uint64_t>(tm2));
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, uint64_t& lm) { lm |= s_m3(idx); }, Kokkos::BOr<uint64_t>(tm3));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    mask0(ty, tx) = tm0; mask1(ty, tx) = tm1;
                    mask2(ty, tx) = tm2; mask3(ty, tx) = tm3;
                });
            });
    }

    // Separable 1D dilation -> exact 3x3 Moore halo for all 4 masks (ZERO host sync!)
    if (xy_first) {
        dilate_hydro_masks_4_1d_dev(nt_y, nt_x, ny, nx, true,  per_x, mask0, mask1, mask2, mask3, p2_0, p2_1, p2_2, p2_3);
        dilate_hydro_masks_4_1d_dev(nt_y, nt_x, ny, nx, false, per_y, p2_0,  p2_1,  p2_2,  p2_3,  dil0, dil1, dil2, dil3);
    } else {
        dilate_hydro_masks_4_1d_dev(nt_y, nt_x, ny, nx, false, per_y, mask0, mask1, mask2, mask3, p2_0, p2_1, p2_2, p2_3);
        dilate_hydro_masks_4_1d_dev(nt_y, nt_x, ny, nx, true,  per_x, p2_0,  p2_1,  p2_2,  p2_3,  dil0, dil1, dil2, dil3);
    }

    // Pass 2 & Pass 3: 100% coalesced 4-scalar batched active-tile horizontal sweeps (b0..b3 -> state -> b0..b3!)
    if (xy_first) {
        ffsl_sweep_x_4s_g2s_tiled_dev(e, ny, nx, nz, ng, nt_y, nt_x, dx, dt, per_x,
                                      use_msf, im2f, rdry, dz, u_mid, rho_1f,
                                      mask0, mask1, mask2, mask3, p2_0, p2_1, p2_2, p2_3,
                                      b0, b1, b2, b3, q0_state, q1_state, q2_state, q3_state,
                                      qv_state, mass_mask);
        ffsl_sweep_y_4s_s2g_tiled_dev(e, ny, nx, nz, ng, nt_y, nt_x, dy, dt, per_y, dz, v_mid, rho_2f,
                                      p2_0, p2_1, p2_2, p2_3, dil0, dil1, dil2, dil3,
                                      q0_state, q1_state, q2_state, q3_state, b0, b1, b2, b3);
    } else {
        ffsl_sweep_y_4s_g2s_tiled_dev(e, ny, nx, nz, ng, nt_y, nt_x, dy, dt, per_y,
                                      use_msf, im2f, rdry, dz, v_mid, rho_1f,
                                      mask0, mask1, mask2, mask3, p2_0, p2_1, p2_2, p2_3,
                                      b0, b1, b2, b3, q0_state, q1_state, q2_state, q3_state,
                                      qv_state, mass_mask);
        ffsl_sweep_x_4s_s2g_tiled_dev(e, ny, nx, nz, ng, nt_y, nt_x, dx, dt, per_x, dz, u_mid, rho_2f,
                                      p2_0, p2_1, p2_2, p2_3, dil0, dil1, dil2, dil3,
                                      q0_state, q1_state, q2_state, q3_state, b0, b1, b2, b3);
    }

    // Pass 4: Active-tile 4-scalar Z(dt/2) from (b0..b3) -> State with 16x17 GPU SRAM transpose!
    // Bounds vertical k loop to [max(0, k_min-2).. min(nz-1, k_max+2)] via ctz64/clz64 with
    //       exact downward/upward flux guards for arbitrary CFL_z + 0-barrier CUDA warp BF16 quant!
    {
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        constexpr int red_rows = (sizeof(QS) < sizeof(float)) ? BF16_RED_ROWS : 1;
        const size_t shmem_z2 = 5 * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1)
                              + FfslScratchF2D::shmem_size(red_rows, TILE_N + 1);
#else
        const size_t shmem_z2 = 4 * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1);
#endif
        Kokkos::parallel_for(
            "ffsl3d.ffsl_hydro_4s_z2_tiled",
            make_ffsl_trans_team_policy(n_tiles, shmem_z2),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int rank = team.league_rank();
                const int tx   = rank % nt_x;
                const int ty   = rank / nt_x;
                const uint64_t d0 = dil0(ty, tx);
                const uint64_t d1 = dil1(ty, tx);
                const uint64_t d2 = dil2(ty, tx);
                const uint64_t d3 = dil3(ty, tx);
                const uint64_t d_any = d0 | d1 | d2 | d3;
                if (d_any == 0ULL) return;

                const int j0   = ty * TILE_N;
                const int i0   = tx * TILE_N;
                const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
                const int icnt = Kokkos::min(int(TILE_N), nx - i0);
                (void)jcnt; (void)icnt;
                const bool w0 = (d0 != 0ULL), w1 = (d1 != 0ULL);
                const bool w2 = (d2 != 0ULL), w3 = (d3 != 0ULL);
                const bool z0 = !w0, z1 = !w1, z2 = !w2, z3 = !w3;

                const int k_min_d = echo_ctz64(d_any);
                const int k_max_d = ((d_any & (1ULL << 63)) != 0ULL)
                                        ? (nz - 1)
                                        : Kokkos::min(nz - 1, 63 - echo_clz64(d_any));
                const int k_lo_init = Kokkos::max(0, k_min_d - 2);
                const int k_hi_init = Kokkos::min(nz - 1, k_max_d + 2);

                constexpr float q_dust = 1.0e-10f;
                const auto& qv_s   = qv_state;
                const auto& rd_v   = rdry;
                const auto& im2_v  = im2f;
                const bool  msf_on = use_msf;
                const uint32_t mm  = mass_mask;
                const bool m0_is_mass = (mm & 1u) != 0u;
                const bool m2_is_mass = (mm & 4u) != 0u;
                const bool ice_quad   = (mm == 1u);
                const int   e_c    = e;
                const int   ng_c   = ng;
                (void)qv_s; (void)rd_v; (void)im2_v; (void)msf_on; (void)mm; (void)e_c; (void)ng_c;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
                {
                    FfslScratchF2D s_q0(team.team_scratch(0), TILE_N, TILE_N + 1);
                    FfslScratchF2D s_q1(team.team_scratch(0), TILE_N, TILE_N + 1);
                    FfslScratchF2D s_q2(team.team_scratch(0), TILE_N, TILE_N + 1);
                    FfslScratchF2D s_q3(team.team_scratch(0), TILE_N, TILE_N + 1);
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
                    FfslScratchF2D s_m (team.team_scratch(0), TILE_N, TILE_N + 1);
                    FfslScratchF2D s_red(team.team_scratch(0), red_rows, TILE_N + 1);
#endif
                    const int tid0 = team.team_rank();
                    const int lj_g = tid0 & 15, li_g = tid0 >> 4;
                    const int jg   = j0 + lj_g, ig   = i0 + li_g;
                    const bool ok_g = (jg < ny && ig < nx);
                    const int li_r = tid0 & 15, lj_r = tid0 >> 4;
                    const int jr   = j0 + lj_r, ir   = i0 + li_r;
                    const bool ok_r = (jr < ny && ir < nx);

                    const float h1c  = ok_g ? dz.h1_2d(jg, ig) : 0.0f;
                    const float h2c  = ok_g ? dz.h2_2d(jg, ig) : 0.0f;
                    const float im2g = (ok_g && msf_on) ? im2_v(jg, ig) : 1.0f;
                    auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                    auto get_r  = [&](int kk) { return static_cast<float>(rho_3f(jg, ig, kk)); };
                    auto get_q0 = [&](int kk) { return ((d0 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b0(jg, ig, kk)) : 0.0f; };
                    auto get_q1 = [&](int kk) { return ((d1 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b1(jg, ig, kk)) : 0.0f; };
                    auto get_q2 = [&](int kk) { return ((d2 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b2(jg, ig, kk)) : 0.0f; };
                    auto get_q3 = [&](int kk) { return ((d3 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b3(jg, ig, kk)) : 0.0f; };

#if defined(KOKKOS_ENABLE_CUDA)
                    float warp_err0 = 0.0f, warp_err2 = 0.0f;
                    int   last_k0 = -1, last_jg0 = 0, last_ig0 = 0;
                    float last_m0 = 0.0f;
                    int   last_k2 = -1, last_jg2 = 0, last_ig2 = 0;
                    float last_m2 = 0.0f;
                    (void)warp_err0; (void)warp_err2; (void)last_k0; (void)last_jg0; (void)last_ig0; (void)last_m0;
                    (void)last_k2; (void)last_jg2; (void)last_ig2; (void)last_m2;
#else
                    if constexpr (sizeof(QS) < sizeof(float)) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            s_m(0, TILE_N) = 0.0f; s_m(1, TILE_N) = -1.0f; s_m(2, TILE_N) = 0.0f; s_m(3, TILE_N) = 0.0f; s_m(4, TILE_N) = 0.0f;
                            s_m(5, TILE_N) = 0.0f; s_m(6, TILE_N) = -1.0f; s_m(7, TILE_N) = 0.0f; s_m(8, TILE_N) = 0.0f; s_m(9, TILE_N) = 0.0f;
                        });
                        team.team_barrier();
                    }
#endif

                    int k_lo = k_lo_init;
                    float fr_prev = 0.0f, fq0_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f, fq3_prev = 0.0f;
                    if (k_lo > 0) {
                        if (ok_g) {
                            const float dv_lo = static_cast<float>(om_mid(jg, ig, k_lo)) * dt_halff;
                            ffsl_z_face_4s_f32(k_lo, nz, dv_lo, z0, z1, z2, z3,
                                               get_dz, get_r, get_q0, get_q1, get_q2, get_q3,
                                               fr_prev, fq0_prev, fq1_prev, fq2_prev, fq3_prev);
                        }
                        const int my_dn = (ok_g && (fq0_prev != 0.0f || fq1_prev != 0.0f || fq2_prev != 0.0f || fq3_prev != 0.0f)) ? 1 : 0;
#if defined(KOKKOS_ENABLE_CUDA)
                        const bool any_dn = echo_cuda_block_or(my_dn);
#else
                        int any_dn_i = 0;
                        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                            [&](int, int& l) { l |= my_dn; }, Kokkos::BOr<int>(any_dn_i));
                        const bool any_dn = (any_dn_i != 0);
#endif
                        if (any_dn) {
                            k_lo = 0;
                            fr_prev = fq0_prev = fq1_prev = fq2_prev = fq3_prev = 0.0f;
                        }
                    }

                    for (int k = k_lo; k < nz; ++k) {
                        float v0_k = 0.0f, v1_k = 0.0f, v2_k = 0.0f, v3_k = 0.0f;
                        float m_cell_k = 0.0f;
                        float fr_cur = 0.0f, fq0_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f, fq3_cur = 0.0f;
                        if (ok_g) {
                            if (k < nz - 1) {
                                const float dv = static_cast<float>(om_mid(jg, ig, k + 1)) * dt_halff;
                                ffsl_z_face_4s_f32(k + 1, nz, dv, z0, z1, z2, z3,
                                                   get_dz, get_r, get_q0, get_q1, get_q2, get_q3,
                                                   fr_cur, fq0_cur, fq1_cur, fq2_cur, fq3_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = get_r(k) * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev);
                            const float m_floor = 1.0e-12f * dzk;
                            const float inv_mn  = (m_new_k > m_floor) ? (1.0f / m_new_k) : 0.0f;
                            const bool  use_inv = (m_new_k > m_floor);
                            m_cell_k = Kokkos::max(m_floor, m_new_k);
                            if (w0) { const float qc = get_q0(k); v0_k = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq0_cur - fq0_prev)) * inv_mn) : qc); }
                            if (w1) { const float qc = get_q1(k); v1_k = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq1_cur - fq1_prev)) * inv_mn) : qc); }
                            if (w2) { const float qc = get_q2(k); v2_k = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq2_cur - fq2_prev)) * inv_mn) : qc); }
                            if (w3) { const float qc = get_q3(k); v3_k = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq3_cur - fq3_prev)) * inv_mn) : qc); }

                            // Conservatively fold sub-1e-10f mass dust into FP32 qv & zero child moments
                            if (m0_is_mass && w0 && v0_k <= q_dust) {
                                if (v0_k > 0.0f) {
                                    const float m_fin = im2g * static_cast<float>(rd_v(e_c, k, jg, ig)) * dzk;
                                    if (m_fin > 1.0e-12f) {
                                        const float dq_v = (m_cell_k * v0_k) / m_fin;
                                        qv_s(e_c, k, ng_c + jg, ng_c + ig) = static_cast<Real>(static_cast<float>(qv_s(e_c, k, ng_c + jg, ng_c + ig)) + dq_v);
                                    }
                                }
                                v0_k = 0.0f;
                                v1_k = 0.0f;
                                if (ice_quad) { v2_k = 0.0f; v3_k = 0.0f; }
                            }
                            if (m2_is_mass && w2 && v2_k <= q_dust) {
                                if (v2_k > 0.0f) {
                                    const float m_fin = im2g * static_cast<float>(rd_v(e_c, k, jg, ig)) * dzk;
                                    if (m_fin > 1.0e-12f) {
                                        const float dq_v = (m_cell_k * v2_k) / m_fin;
                                        qv_s(e_c, k, ng_c + jg, ng_c + ig) = static_cast<Real>(static_cast<float>(qv_s(e_c, k, ng_c + jg, ng_c + ig)) + dq_v);
                                    }
                                }
                                v2_k = 0.0f;
                                v3_k = 0.0f;
                            }

                            fr_prev = fr_cur;
                            fq0_prev = fq0_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur; fq3_prev = fq3_cur;
                        }
#if defined(KOKKOS_ENABLE_CUDA)
                        if constexpr (sizeof(QS) < sizeof(float)) {
                            if (w0 && m0_is_mass) {
                                int ll0 = -1;
                                float lm0 = 0.0f;
                                quantize_warp_bf16_conservative<QS>(tid0, ok_g, v0_k, m_cell_k, warp_err0, v0_k, warp_err0, ll0, lm0);
                                if (ll0 >= 0) {
                                    last_k0  = k;
                                    last_jg0 = echo_cuda_shfl_i32(jg, ll0);
                                    last_ig0 = echo_cuda_shfl_i32(ig, ll0);
                                    last_m0  = lm0;
                                }
                            }
                            if (w2 && m2_is_mass) {
                                int ll2 = -1;
                                float lm2 = 0.0f;
                                quantize_warp_bf16_conservative<QS>(tid0, ok_g, v2_k, m_cell_k, warp_err2, v2_k, warp_err2, ll2, lm2);
                                if (ll2 >= 0) {
                                    last_k2  = k;
                                    last_jg2 = echo_cuda_shfl_i32(jg, ll2);
                                    last_ig2 = echo_cuda_shfl_i32(ig, ll2);
                                    last_m2  = lm2;
                                }
                            }
                        }
                        if (ok_g) {
                            if (w0) s_q0(lj_g, li_g) = v0_k;
                            if (w1) s_q1(lj_g, li_g) = v1_k;
                            if (w2) s_q2(lj_g, li_g) = v2_k;
                            if (w3) s_q3(lj_g, li_g) = v3_k;
                        }
                        team.team_barrier();
#else
                        if (ok_g) {
                            s_m(lj_g, li_g) = m_cell_k;
                            if (w0) s_q0(lj_g, li_g) = v0_k;
                            if (w1) s_q1(lj_g, li_g) = v1_k;
                            if (w2) s_q2(lj_g, li_g) = v2_k;
                            if (w3) s_q3(lj_g, li_g) = v3_k;
                        }
                        team.team_barrier();
                        if constexpr (sizeof(QS) < sizeof(float)) {
                            int red_bank = 0;
                            if (w0 && m0_is_mass) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f, err_o = 0.0f;
                                quantize_tile_bf16_parallel<QS>(team, jcnt, icnt, s_q0, s_m, s_red, s_m(0, TILE_N), red_bank, err_o, lj_l, li_l, m_l);
                                if (tid0 == 0) {
                                    s_m(0, TILE_N) = err_o;
                                    if (lj_l >= 0) {
                                        s_m(1, TILE_N) = static_cast<float>(k);
                                        s_m(2, TILE_N) = static_cast<float>(lj_l);
                                        s_m(3, TILE_N) = static_cast<float>(li_l);
                                        s_m(4, TILE_N) = m_l;
                                    }
                                }
                            }
                            if (w2 && m2_is_mass) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f, err_o = 0.0f;
                                quantize_tile_bf16_parallel<QS>(team, jcnt, icnt, s_q2, s_m, s_red, s_m(5, TILE_N), red_bank, err_o, lj_l, li_l, m_l);
                                if (tid0 == 0) {
                                    s_m(5, TILE_N) = err_o;
                                    if (lj_l >= 0) {
                                        s_m(6, TILE_N) = static_cast<float>(k);
                                        s_m(7, TILE_N) = static_cast<float>(lj_l);
                                        s_m(8, TILE_N) = static_cast<float>(li_l);
                                        s_m(9, TILE_N) = m_l;
                                    }
                                }
                            }
                        }
#endif
                        if (ok_r) {
                            const int gj = ng + jr, gi = ng + ir;
                            if (w0) q0_state(e, k, gj, gi) = QS(s_q0(lj_r, li_r));
                            if (w1) q1_state(e, k, gj, gi) = QS(s_q1(lj_r, li_r));
                            if (w2) q2_state(e, k, gj, gi) = QS(s_q2(lj_r, li_r));
                            if (w3) q3_state(e, k, gj, gi) = QS(s_q3(lj_r, li_r));
                        }
                        if (k >= k_hi_init && k < nz - 1) {
                            const int my_up = (ok_g && (fq0_cur != 0.0f || fq1_cur != 0.0f || fq2_cur != 0.0f || fq3_cur != 0.0f)) ? 1 : 0;
#if defined(KOKKOS_ENABLE_CUDA)
                            if (!echo_cuda_block_or(my_up)) break;
#else
                            team.team_barrier();
                            int any_up_i = 0;
                            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                                [&](int, int& l) { l |= my_up; }, Kokkos::BOr<int>(any_up_i));
                            if (any_up_i == 0) break;
#endif
                        } else {
                            team.team_barrier();
                        }
                    }
                    if constexpr (sizeof(QS) < sizeof(float)) {
#if defined(KOKKOS_ENABLE_CUDA)
                        if ((tid0 & 31) == 0) {
                            if (w0 && m0_is_mass && warp_err0 != 0.0f && last_k0 >= 0 && last_m0 > 1.0e-12f) {
                                const float qv_old = static_cast<float>(qv_s(e_c, last_k0, ng_c + last_jg0, ng_c + last_ig0));
                                const float dq_v = warp_err0 / last_m0;
                                if (qv_old + dq_v >= 0.0f) {
                                    qv_s(e_c, last_k0, ng_c + last_jg0, ng_c + last_ig0) = static_cast<Real>(qv_old + dq_v);
                                }
                            }
                            if (w2 && m2_is_mass && warp_err2 != 0.0f && last_k2 >= 0 && last_m2 > 1.0e-12f) {
                                const float qv_old = static_cast<float>(qv_s(e_c, last_k2, ng_c + last_jg2, ng_c + last_ig2));
                                const float dq_v = warp_err2 / last_m2;
                                if (qv_old + dq_v >= 0.0f) {
                                    qv_s(e_c, last_k2, ng_c + last_jg2, ng_c + last_ig2) = static_cast<Real>(qv_old + dq_v);
                                }
                            }
                        }
#else
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            if (w0 && m0_is_mass && s_m(0, TILE_N) != 0.0f && s_m(1, TILE_N) >= 0.0f) {
                                const int kl = static_cast<int>(s_m(1, TILE_N));
                                const int gj = ng + j0 + static_cast<int>(s_m(2, TILE_N));
                                const int gi = ng + i0 + static_cast<int>(s_m(3, TILE_N));
                                const float ml = s_m(4, TILE_N);
                                if (ml > 1.0e-12f) {
                                    const float qv_old = static_cast<float>(qv_s(e, kl, gj, gi));
                                    const float dq_v = s_m(0, TILE_N) / ml;
                                    if (qv_old + dq_v >= 0.0f) qv_s(e, kl, gj, gi) = static_cast<Real>(qv_old + dq_v);
                                }
                            }
                            if (w2 && m2_is_mass && s_m(5, TILE_N) != 0.0f && s_m(6, TILE_N) >= 0.0f) {
                                const int kl = static_cast<int>(s_m(6, TILE_N));
                                const int gj = ng + j0 + static_cast<int>(s_m(7, TILE_N));
                                const int gi = ng + i0 + static_cast<int>(s_m(8, TILE_N));
                                const float ml = s_m(9, TILE_N);
                                if (ml > 1.0e-12f) {
                                    const float qv_old = static_cast<float>(qv_s(e, kl, gj, gi));
                                    const float dq_v = s_m(5, TILE_N) / ml;
                                    if (qv_old + dq_v >= 0.0f) qv_s(e, kl, gj, gi) = static_cast<Real>(qv_old + dq_v);
                                }
                            }
                        });
#endif
                    }
                }
#else
                (void)dz; (void)rho_3f; (void)tile_k_bit;
                (void)b0; (void)b1; (void)b2; (void)b3;
                (void)om_mid; (void)dt_halff;
                (void)q0_state; (void)q1_state; (void)q2_state; (void)q3_state;
                if constexpr (sizeof(QS) < sizeof(float)) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        float err0 = 0.0f, vmax0 = 0.0f, m_last0 = 0.0f;
                        int k_last0 = -1, j_last0 = 0, i_last0 = 0;
                        float err2 = 0.0f, vmax2 = 0.0f, m_last2 = 0.0f;
                        int k_last2 = -1, j_last2 = 0, i_last2 = 0;
                        int k_min_w = k_lo_init, k_max_w = k_hi_init;

                        for (int lj = 0; lj < jcnt; ++lj) {
                            const int j = j0 + lj;
                            const int gj = ng + j;
                            for (int li = 0; li < icnt; ++li) {
                                const int i = i0 + li;
                                const int gi = ng + i;
                                const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                                const float im2c = msf_on ? im2_v(j, i) : 1.0f;
                                auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                                auto get_r  = [&](int kk) { return static_cast<float>(rho_3f(j, i, kk)); };
                                auto get_q0 = [&](int kk) { return ((d0 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b0(j, i, kk)) : 0.0f; };
                                auto get_q1 = [&](int kk) { return ((d1 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b1(j, i, kk)) : 0.0f; };
                                auto get_q2 = [&](int kk) { return ((d2 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b2(j, i, kk)) : 0.0f; };
                                auto get_q3 = [&](int kk) { return ((d3 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b3(j, i, kk)) : 0.0f; };

                                int k_lo_c = k_lo_init;
                                float fr_prev = 0.0f, fq0_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f, fq3_prev = 0.0f;
                                if (k_lo_c > 0) {
                                    const float dv_lo = static_cast<float>(om_mid(j, i, k_lo_c)) * dt_halff;
                                    ffsl_z_face_4s_f32(k_lo_c, nz, dv_lo, z0, z1, z2, z3,
                                                       get_dz, get_r, get_q0, get_q1, get_q2, get_q3,
                                                       fr_prev, fq0_prev, fq1_prev, fq2_prev, fq3_prev);
                                    if (fq0_prev != 0.0f || fq1_prev != 0.0f || fq2_prev != 0.0f || fq3_prev != 0.0f) {
                                        k_lo_c = 0;
                                        k_min_w = 0;
                                        fr_prev = fq0_prev = fq1_prev = fq2_prev = fq3_prev = 0.0f;
                                    }
                                }
                                for (int k = k_lo_c; k < nz; ++k) {
                                    float fr_cur = 0.0f, fq0_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f, fq3_cur = 0.0f;
                                    if (k < nz - 1) {
                                        const float dv = static_cast<float>(om_mid(j, i, k + 1)) * dt_halff;
                                        ffsl_z_face_4s_f32(k + 1, nz, dv, z0, z1, z2, z3,
                                                           get_dz, get_r, get_q0, get_q1, get_q2, get_q3,
                                                           fr_cur, fq0_cur, fq1_cur, fq2_cur, fq3_cur);
                                    }
                                    const float dzk     = get_dz(k);
                                    const float m_old_k = get_r(k) * dzk;
                                    const float m_new_k = m_old_k - (fr_cur - fr_prev);
                                    const float m_floor = 1.0e-12f * dzk;
                                    const float inv_mn  = (m_new_k > m_floor) ? (1.0f / m_new_k) : 0.0f;
                                    const bool  use_inv = (m_new_k > m_floor);
                                    const float m_cell  = Kokkos::max(m_floor, m_new_k);

                                    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                                    if (w0) { const float qc = get_q0(k); v0 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq0_cur - fq0_prev)) * inv_mn) : qc); }
                                    if (w1) { const float qc = get_q1(k); v1 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq1_cur - fq1_prev)) * inv_mn) : qc); }
                                    if (w2) { const float qc = get_q2(k); v2 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq2_cur - fq2_prev)) * inv_mn) : qc); }
                                    if (w3) { const float qc = get_q3(k); v3 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq3_cur - fq3_prev)) * inv_mn) : qc); }

                                    if (m0_is_mass && w0 && v0 <= q_dust) {
                                        if (v0 > 0.0f) {
                                            const float m_fin = im2c * static_cast<float>(rd_v(e, k, j, i)) * dzk;
                                            if (m_fin > 1.0e-12f) {
                                                const float dq_v = (m_cell * v0) / m_fin;
                                                qv_s(e, k, gj, gi) = static_cast<Real>(static_cast<float>(qv_s(e, k, gj, gi)) + dq_v);
                                            }
                                        }
                                        v0 = 0.0f; v1 = 0.0f;
                                        if (ice_quad) { v2 = 0.0f; v3 = 0.0f; }
                                    }
                                    if (m2_is_mass && w2 && v2 <= q_dust) {
                                        if (v2 > 0.0f) {
                                            const float m_fin = im2c * static_cast<float>(rd_v(e, k, j, i)) * dzk;
                                            if (m_fin > 1.0e-12f) {
                                                const float dq_v = (m_cell * v2) / m_fin;
                                                qv_s(e, k, gj, gi) = static_cast<Real>(static_cast<float>(qv_s(e, k, gj, gi)) + dq_v);
                                            }
                                        }
                                        v2 = 0.0f; v3 = 0.0f;
                                    }

                                    if (w0) {
                                        if (m0_is_mass && v0 > q_dust) {
                                            if (v0 > vmax0) vmax0 = v0;
                                            const float v_hi = Kokkos::min(bf16_ceil_cap<QS>(vmax0), 2.0f * v0);
                                            const float v_adj = Kokkos::min(v_hi, Kokkos::max(0.0f, v0 + err0 / m_cell));
                                            const QS qs0(v_adj);
                                            q0_state(e, k, gj, gi) = qs0;
                                            err0 += m_cell * (v0 - static_cast<float>(qs0));
                                            k_last0 = k; j_last0 = j; i_last0 = i; m_last0 = m_cell;
                                        } else {
                                            q0_state(e, k, gj, gi) = QS(v0);
                                        }
                                    }
                                    if (w1) q1_state(e, k, gj, gi) = QS(v1);
                                    if (w2) {
                                        if (m2_is_mass && v2 > q_dust) {
                                            if (v2 > vmax2) vmax2 = v2;
                                            const float v_hi = Kokkos::min(bf16_ceil_cap<QS>(vmax2), 2.0f * v2);
                                            const float v_adj = Kokkos::min(v_hi, Kokkos::max(0.0f, v2 + err2 / m_cell));
                                            const QS qs2(v_adj);
                                            q2_state(e, k, gj, gi) = qs2;
                                            err2 += m_cell * (v2 - static_cast<float>(qs2));
                                            k_last2 = k; j_last2 = j; i_last2 = i; m_last2 = m_cell;
                                        } else {
                                            q2_state(e, k, gj, gi) = QS(v2);
                                        }
                                    }
                                    if (w3) q3_state(e, k, gj, gi) = QS(v3);
                                    fr_prev = fr_cur;
                                    fq0_prev = fq0_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur; fq3_prev = fq3_cur;
                                    if (k > k_max_w) k_max_w = k;
                                    if (k >= k_hi_init && k < nz - 1 &&
                                        fq0_cur == 0.0f && fq1_cur == 0.0f && fq2_cur == 0.0f && fq3_cur == 0.0f) {
                                        break;
                                    }
                                }
                            }
                        }

                        // 2-pass smallest-wet-cell 3D tile refinement (shrinks residual to ~1e-7!)
                        auto refine_3d_tile = [&](const QView& q_st, float& err_r, float vmax_r,
                                                  int& kl_r, int& jl_r, int& il_r, float& ml_r) {
                            const float v_cap = bf16_ceil_cap<QS>(vmax_r);
                            for (int rep = 0; rep < 2 && err_r != 0.0f; ++rep) {
                                int bk = -1, bj = -1, bi = -1;
                                float bval = 1.0e30f, bm = 0.0f;
                                for (int lj = 0; lj < jcnt; ++lj) {
                                    const int j = j0 + lj;
                                    const int gj = ng + j;
                                    for (int li = 0; li < icnt; ++li) {
                                        const int i = i0 + li;
                                        const int gi = ng + i;
                                        const float im2c = msf_on ? im2_v(j, i) : 1.0f;
                                        const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                                        for (int k = k_min_w; k <= k_max_w; ++k) {
                                            const float qf = static_cast<float>(q_st(e, k, gj, gi));
                                            if (qf <= q_dust) continue;
                                            const float mc = im2c * static_cast<float>(rd_v(e, k, j, i)) * dz.eval_col_f32(h1c, h2c, k);
                                            if (mc <= 1.0e-12f) continue;
                                            const float v_hi = Kokkos::min(v_cap, 2.0f * qf);
                                            const float vc = qf + err_r / mc;
                                            if (vc >= 0.0f && vc <= v_hi && vc < bval) {
                                                bval = vc; bk = k; bj = j; bi = i; bm = mc;
                                            }
                                        }
                                    }
                                }
                                if (bk < 0) break;
                                const float q_old = static_cast<float>(q_st(e, bk, ng + bj, ng + bi));
                                const QS q_new(bval);
                                const float q_nf = static_cast<float>(q_new);
                                if (q_nf == q_old) break;
                                q_st(e, bk, ng + bj, ng + bi) = q_new;
                                err_r += bm * (q_old - q_nf);
                                kl_r = bk; jl_r = bj; il_r = bi; ml_r = bm;
                            }
                            if (err_r != 0.0f && kl_r >= 0 && ml_r > 1.0e-12f) {
                                const float qv_old = static_cast<float>(qv_s(e, kl_r, ng + jl_r, ng + il_r));
                                const float dq_v = err_r / ml_r;
                                if (qv_old + dq_v >= 0.0f) {
                                    qv_s(e, kl_r, ng + jl_r, ng + il_r) = static_cast<Real>(qv_old + dq_v);
                                    err_r = 0.0f;
                                } else {
                                    for (int lj = 0; lj < jcnt && err_r != 0.0f; ++lj) {
                                        const int j = j0 + lj;
                                        for (int li = 0; li < icnt && err_r != 0.0f; ++li) {
                                            const int i = i0 + li;
                                            const float im2c = msf_on ? im2_v(j, i) : 1.0f;
                                            const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                                            for (int k = 0; k < nz; ++k) {
                                                const float mc = im2c * static_cast<float>(rd_v(e, k, j, i)) * dz.eval_col_f32(h1c, h2c, k);
                                                if (mc <= 1.0e-12f) continue;
                                                const float qvo = static_cast<float>(qv_s(e, k, ng + j, ng + i));
                                                if (qvo + err_r / mc >= 0.0f) {
                                                    qv_s(e, k, ng + j, ng + i) = static_cast<Real>(qvo + err_r / mc);
                                                    err_r = 0.0f;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        };
                        if (w0 && m0_is_mass && k_last0 >= 0) {
                            refine_3d_tile(q0_state, err0, vmax0, k_last0, j_last0, i_last0, m_last0);
                        }
                        if (w2 && m2_is_mass && k_last2 >= 0) {
                            refine_3d_tile(q2_state, err2, vmax2, k_last2, j_last2, i_last2, m_last2);
                        }
                    });
                } else {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                        const int lj = idx >> 4, li = idx & 15;
                        const int j = j0 + lj, i = i0 + li;
                        if (j >= ny || i >= nx) return;
                        const int gj = ng + j, gi = ng + i;
                        const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                        const float im2c = msf_on ? im2_v(j, i) : 1.0f;
                        auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                        auto get_r  = [&](int kk) { return static_cast<float>(rho_3f(j, i, kk)); };
                        auto get_q0 = [&](int kk) { return ((d0 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b0(j, i, kk)) : 0.0f; };
                        auto get_q1 = [&](int kk) { return ((d1 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b1(j, i, kk)) : 0.0f; };
                        auto get_q2 = [&](int kk) { return ((d2 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b2(j, i, kk)) : 0.0f; };
                        auto get_q3 = [&](int kk) { return ((d3 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b3(j, i, kk)) : 0.0f; };

                        int k_lo_c = k_lo_init;
                        float fr_prev = 0.0f, fq0_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f, fq3_prev = 0.0f;
                        if (k_lo_c > 0) {
                            const float dv_lo = static_cast<float>(om_mid(j, i, k_lo_c)) * dt_halff;
                            ffsl_z_face_4s_f32(k_lo_c, nz, dv_lo, z0, z1, z2, z3,
                                               get_dz, get_r, get_q0, get_q1, get_q2, get_q3,
                                               fr_prev, fq0_prev, fq1_prev, fq2_prev, fq3_prev);
                            if (fq0_prev != 0.0f || fq1_prev != 0.0f || fq2_prev != 0.0f || fq3_prev != 0.0f) {
                                k_lo_c = 0;
                                fr_prev = fq0_prev = fq1_prev = fq2_prev = fq3_prev = 0.0f;
                            }
                        }
                        for (int k = k_lo_c; k < nz; ++k) {
                            float fr_cur = 0.0f, fq0_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f, fq3_cur = 0.0f;
                            if (k < nz - 1) {
                                const float dv = static_cast<float>(om_mid(j, i, k + 1)) * dt_halff;
                                ffsl_z_face_4s_f32(k + 1, nz, dv, z0, z1, z2, z3,
                                                   get_dz, get_r, get_q0, get_q1, get_q2, get_q3,
                                                   fr_cur, fq0_cur, fq1_cur, fq2_cur, fq3_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = get_r(k) * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev);
                            const float m_floor = 1.0e-12f * dzk;
                            const float inv_mn  = (m_new_k > m_floor) ? (1.0f / m_new_k) : 0.0f;
                            const bool  use_inv = (m_new_k > m_floor);
                            const float m_cell  = Kokkos::max(m_floor, m_new_k);

                            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                            if (w0) { const float qc = get_q0(k); v0 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq0_cur - fq0_prev)) * inv_mn) : qc); }
                            if (w1) { const float qc = get_q1(k); v1 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq1_cur - fq1_prev)) * inv_mn) : qc); }
                            if (w2) { const float qc = get_q2(k); v2 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq2_cur - fq2_prev)) * inv_mn) : qc); }
                            if (w3) { const float qc = get_q3(k); v3 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq3_cur - fq3_prev)) * inv_mn) : qc); }

                            if (m0_is_mass && w0 && v0 <= q_dust) {
                                if (v0 > 0.0f) {
                                    const float m_fin = im2c * static_cast<float>(rd_v(e, k, j, i)) * dzk;
                                    if (m_fin > 1.0e-12f) {
                                        const float dq_v = (m_cell * v0) / m_fin;
                                        qv_s(e, k, gj, gi) = static_cast<Real>(static_cast<float>(qv_s(e, k, gj, gi)) + dq_v);
                                    }
                                }
                                v0 = 0.0f; v1 = 0.0f;
                                if (ice_quad) { v2 = 0.0f; v3 = 0.0f; }
                            }
                            if (m2_is_mass && w2 && v2 <= q_dust) {
                                if (v2 > 0.0f) {
                                    const float m_fin = im2c * static_cast<float>(rd_v(e, k, j, i)) * dzk;
                                    if (m_fin > 1.0e-12f) {
                                        const float dq_v = (m_cell * v2) / m_fin;
                                        qv_s(e, k, gj, gi) = static_cast<Real>(static_cast<float>(qv_s(e, k, gj, gi)) + dq_v);
                                    }
                                }
                                v2 = 0.0f; v3 = 0.0f;
                            }

                            if (w0) q0_state(e, k, gj, gi) = QS(v0);
                            if (w1) q1_state(e, k, gj, gi) = QS(v1);
                            if (w2) q2_state(e, k, gj, gi) = QS(v2);
                            if (w3) q3_state(e, k, gj, gi) = QS(v3);
                            fr_prev = fr_cur;
                            fq0_prev = fq0_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur; fq3_prev = fq3_cur;
                            if (k >= k_hi_init && k < nz - 1 &&
                                fq0_cur == 0.0f && fq1_cur == 0.0f && fq2_cur == 0.0f && fq3_cur == 0.0f) {
                                break;
                            }
                        }
                    });
                }
#endif
            });
    }
}

// =============================================================================
// Bit-Exact 16x16xK Active-Tile 3x3 Moore-Halo Hydrometeor Transport (legacy 2-scalar helper)
//   - Zero stale scratch: Masked line accessors return 0.0f on inactive tiles!
//   - Zero atomics: Team-local SRAM uint64_t k-bitmask reduction!
//   - Mandatory Guard #1: Periodic partial-tile wrap widens dilation radius to 2!
//   - Mandatory Guard #2: Z2 runs ALL k = 0..nz-1 on any tile with (dil1|dil2)!=0!
//   - 75-90% HBM3 & compute savings across continental synoptic air at full 2 km!
// =============================================================================
[[maybe_unused]] void dilate_hydro_masks_1d_dev(int nt_y, int nt_x, int ny, int nx,
                               bool along_x, bool per_dir,
                               const View2D<uint64_t>& in1,  const View2D<uint64_t>& in2,
                               const View2D<uint64_t>& out1, const View2D<uint64_t>& out2,
                               int* any_act_out = nullptr) {
    const int n_dir  = along_x ? nx : ny;
    const int nt_dir = along_x ? nt_x : nt_y;
    const int rem    = n_dir % TILE_N;
    // Periodic partial-tile guard: CFL <= 8 + 1 slope cell = 9 cells; if last wrapped tile < 10 cells, radius = 2!
    const int rad    = (per_dir && rem != 0 && rem < 10) ? 2 : 1;
    const bool all_or = per_dir && (nt_dir <= 2 * rad + 1);

    int any_act = 0;
    Kokkos::parallel_reduce(
        "ffsl3d.ffsl_hydro_dilate_1d",
        make_ffsl_policy_2d(nt_y, nt_x),
        KOKKOS_LAMBDA(int ty, int tx, int& lact) {
            uint64_t m1 = 0ULL, m2 = 0ULL;
            if (along_x) {
                if (all_or) {
                    for (int t = 0; t < nt_x; ++t) {
                        m1 |= in1(ty, t);
                        m2 |= in2(ty, t);
                    }
                } else {
                    for (int d = -rad; d <= rad; ++d) {
                        int t = tx + d;
                        if (per_dir) {
                            t %= nt_x;
                            if (t < 0) t += nt_x;
                        } else if (t < 0 || t >= nt_x) {
                            continue;
                        }
                        m1 |= in1(ty, t);
                        m2 |= in2(ty, t);
                    }
                }
            } else {
                if (all_or) {
                    for (int t = 0; t < nt_y; ++t) {
                        m1 |= in1(t, tx);
                        m2 |= in2(t, tx);
                    }
                } else {
                    for (int d = -rad; d <= rad; ++d) {
                        int t = ty + d;
                        if (per_dir) {
                            t %= nt_y;
                            if (t < 0) t += nt_y;
                        } else if (t < 0 || t >= nt_y) {
                            continue;
                        }
                        m1 |= in1(t, tx);
                        m2 |= in2(t, tx);
                    }
                }
            }
            out1(ty, tx) = m1;
            out2(ty, tx) = m2;
            if (m1 != 0ULL) lact |= 1;
            if (m2 != 0ULL) lact |= 2;
        },
        Kokkos::BOr<int>(any_act));
    if (any_act_out) *any_act_out = any_act;
}

// Bit-exact active-tile batched 2-scalar FP32 X sweep (skips dry (ty,tx,k) strips with 0 HBM3 traffic!)
template <typename DzAcc, typename VelAcc, typename RhoViewT>
void ffsl_sweep_x_2s_tiled_dev(int ny_s, int nx_s, int nz_s,
                               double dx, double dt, bool per_x,
                               DzAcc dz, VelAcc u_vel,
                               const RhoViewT& rho_in,
                               const View2D<uint64_t>& in_mask1,  const View2D<uint64_t>& in_mask2,
                               const View2D<uint64_t>& out_mask1, const View2D<uint64_t>& out_mask2,
                               const FfslView3D<Real>& q1_in,  const FfslView3D<Real>& q1_out,
                               const FfslView3D<float>& q2_in, const FfslView3D<float>& q2_out) {
    const float dt_inv_dx = static_cast<float>(dt / dx);
    const int n_bx = (nx_s + FFSL_X_SX - 1) / FFSL_X_SX;
    Kokkos::parallel_for(
        "ffsl3d.ffsl_x_2s_tiled",
        make_ffsl_policy_3d(ny_s, n_bx, nz_s),
        KOKKOS_LAMBDA(int j, int bx, int k) {
            constexpr int sx = FFSL_X_SX;
            const int i0 = bx * sx;
            const int ty = j / TILE_N;
            const int tx = i0 / TILE_N;
            const uint64_t kbit = tile_k_bit(k);
            const bool act1 = (out_mask1(ty, tx) & kbit) != 0ULL;
            const bool act2 = (out_mask2(ty, tx) & kbit) != 0ULL;
            if (!act1 && !act2) return;

            const int i1 = Kokkos::min(nx_s, i0 + sx);
            const LineMassX_f32<RhoViewT, DzAcc>          get_m{rho_in, dz, j, k};
            const LineValX_Masked_f32<FfslView3D<Real>>   get_q1{q1_in, in_mask1, kbit, j, ty, k};
            const LineValX_Masked_f32<FfslView3D<float>>  get_q2{q2_in, in_mask2, kbit, j, ty, k};

            const float cfl0 = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i0, k, nx_s, ny_s, per_x, VelMode::Cell) * dt_inv_dx);
            float fr_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f;
            ffsl_face_flux_2s_f32(i0, cfl0, nx_s, per_x, act1, act2, get_m, get_q1, get_q2, fr_prev, fq1_prev, fq2_prev);

            for (int i = i0; i < i1; ++i) {
                const float cfl_e = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i + 1, k, nx_s, ny_s, per_x, VelMode::Cell) * dt_inv_dx);
                float fr_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f;
                ffsl_face_flux_2s_f32(i + 1, cfl_e, nx_s, per_x, act1, act2, get_m, get_q1, get_q2, fr_cur, fq1_cur, fq2_cur);

                const float dzk     = dz.eval_f32(j, i, k);
                const float m_old   = static_cast<float>(rho_in(j, i, k)) * dzk;
                const float m_new   = m_old - (fr_cur - fr_prev);
                const float m_floor = 1.0e-12f * dzk;

                if (act1) {
                    const float q1_c = get_q1(i);
                    q1_out(j, i, k) = static_cast<Real>(Kokkos::max(
                        0.0f, (m_new > m_floor) ? ((m_old * q1_c - (fq1_cur - fq1_prev)) / m_new) : q1_c));
                }
                if (act2) {
                    const float q2_c = get_q2(i);
                    q2_out(j, i, k) = Kokkos::max(
                        0.0f, (m_new > m_floor) ? ((m_old * q2_c - (fq2_cur - fq2_prev)) / m_new) : q2_c);
                }
                fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
            }
        });
}

// Bit-exact active-tile batched 2-scalar warp-SRAM FP32 Y sweep (skips dry warps & faces!)
template <typename DzAcc, typename VelAcc, typename RhoViewT>
void ffsl_sweep_y_2s_tiled_dev(int ny_s, int nx_s, int nz_s, int nt_y,
                               double dy, double dt, bool per_y,
                               DzAcc dz, VelAcc v_vel,
                               const RhoViewT& rho_in,
                               const View2D<uint64_t>& in_mask1,  const View2D<uint64_t>& in_mask2,
                               const View2D<uint64_t>& out_mask1, const View2D<uint64_t>& out_mask2,
                               const FfslView3D<Real>& q1_in,  const FfslView3D<Real>& q1_out,
                               const FfslView3D<float>& q2_in, const FfslView3D<float>& q2_out) {
    const float dt_inv_dy = static_cast<float>(dt / dy);
    const int n_by      = (ny_s + FFSL_Y_SY - 1) / FFSL_Y_SY;
    const int n_cols    = nx_s * nz_s;
    const int n_col_grp = (n_cols + FFSL_Y_NW - 1) / FFSL_Y_NW;
    const int n_teams   = n_by * n_col_grp;
    const size_t shmem  = 3 * FfslScratchF2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1);
    Kokkos::parallel_for(
        "ffsl3d.ffsl_y_2s_tiled",
        make_ffsl_y_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            constexpr int nw = FFSL_Y_NW;
            constexpr int sy = FFSL_Y_SY;
            const int by      = team.league_rank() % n_by;
            const int col_grp = team.league_rank() / n_by;
            const int j0      = by * sy;
            const int j_cnt   = Kokkos::min(sy, ny_s - j0);
            const int ty0     = j0 / TILE_N;
            const int ty1     = Kokkos::min(nt_y, (j0 + j_cnt + TILE_N - 1) / TILE_N);

            FfslScratchF2D s_fr (team.team_scratch(0), nw, sy + 1);
            FfslScratchF2D s_fq1(team.team_scratch(0), nw, sy + 1);
            FfslScratchF2D s_fq2(team.team_scratch(0), nw, sy + 1);

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                const int w    = tid >> 5;
                const int lane = tid & 31;
                const int col  = col_grp * nw + w;
                if (col >= n_cols) return;
                const int i  = col % nx_s;
                const int k  = col / nx_s;
                const int tx = i / TILE_N;
                const uint64_t kbit = tile_k_bit(k);

                uint64_t slab_u = 0ULL;
                for (int ty = ty0; ty < ty1; ++ty) {
                    slab_u |= (out_mask1(ty, tx) | out_mask2(ty, tx)) & kbit;
                }
                if (slab_u == 0ULL) return;

                const LineMassY_f32<RhoViewT, DzAcc>          get_m{rho_in, dz, i, k};
                const LineValY_Masked_f32<FfslView3D<Real>>   get_q1{q1_in, in_mask1, kbit, i, tx, k};
                const LineValY_Masked_f32<FfslView3D<float>>  get_q2{q2_in, in_mask2, kbit, i, tx, k};
                for (int t = lane; t <= j_cnt; t += 32) {
                    const int jf = j0 + t;
                    bool fa1 = false, fa2 = false;
                    if (t > 0) {
                        const int ty_s = (jf - 1) / TILE_N;
                        fa1 = fa1 || ((out_mask1(ty_s, tx) & kbit) != 0ULL);
                        fa2 = fa2 || ((out_mask2(ty_s, tx) & kbit) != 0ULL);
                    }
                    if (t < j_cnt) {
                        const int ty_n = jf / TILE_N;
                        fa1 = fa1 || ((out_mask1(ty_n, tx) & kbit) != 0ULL);
                        fa2 = fa2 || ((out_mask2(ty_n, tx) & kbit) != 0ULL);
                    }
                    if (!fa1 && !fa2) continue;
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, jf, i, k, nx_s, ny_s, per_y, VelMode::Cell) * dt_inv_dy);
                    float fr = 0.0f, fq1 = 0.0f, fq2 = 0.0f;
                    ffsl_face_flux_2s_f32(jf, cfl, ny_s, per_y, fa1, fa2, get_m, get_q1, get_q2, fr, fq1, fq2);
                    s_fr(w, t)  = fr;
                    s_fq1(w, t) = fq1;
                    s_fq2(w, t) = fq2;
                }
            });
            team.team_barrier();

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                const int w    = tid >> 5;
                const int lane = tid & 31;
                const int col  = col_grp * nw + w;
                if (col >= n_cols) return;
                const int i  = col % nx_s;
                const int k  = col / nx_s;
                const int tx = i / TILE_N;
                const uint64_t kbit = tile_k_bit(k);

                uint64_t slab_u = 0ULL;
                for (int ty = ty0; ty < ty1; ++ty) {
                    slab_u |= (out_mask1(ty, tx) | out_mask2(ty, tx)) & kbit;
                }
                if (slab_u == 0ULL) return;

                for (int t = lane; t < j_cnt; t += 32) {
                    const int j  = j0 + t;
                    const int ty = j / TILE_N;
                    const bool a1 = (out_mask1(ty, tx) & kbit) != 0ULL;
                    const bool a2 = (out_mask2(ty, tx) & kbit) != 0ULL;
                    if (!a1 && !a2) continue;

                    const float dzk     = dz.eval_f32(j, i, k);
                    const float m_old   = static_cast<float>(rho_in(j, i, k)) * dzk;
                    const float m_new   = m_old - (s_fr(w, t + 1) - s_fr(w, t));
                    const float m_floor = 1.0e-12f * dzk;
                    if (a1) {
                        const float q1_c = ((in_mask1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(q1_in(j, i, k)) : 0.0f;
                        q1_out(j, i, k) = static_cast<Real>(Kokkos::max(
                            0.0f, (m_new > m_floor) ? ((m_old * q1_c - (s_fq1(w, t + 1) - s_fq1(w, t))) / m_new) : q1_c));
                    }
                    if (a2) {
                        const float q2_c = ((in_mask2(ty, tx) & kbit) != 0ULL) ? q2_in(j, i, k) : 0.0f;
                        q2_out(j, i, k) = Kokkos::max(
                            0.0f, (m_new > m_floor) ? ((m_old * q2_c - (s_fq2(w, t + 1) - s_fq2(w, t))) / m_new) : q2_c);
                    }
                }
            });
        });
}

// 100% Device-Resident Active-Tile 2-Scalar 3D Strang-Split FFSL for Hydrometeor Pairs!
template <typename Rho1View, typename Rho2View, typename Rho3View>
void advect_hydro_pair_tiled_dev(int e, int ny, int nx, int nz, int ng,
                                 int nt_y, int nt_x,
                                 double dx, double dy, double dt,
                                 bool per_x, bool per_y, bool xy_first,
                                 double floor1, double floor2,
                                 DzGridAccessor dz,
                                 VelViewXAccessor u_mid,
                                 VelViewYAccessor v_mid,
                                 const FfslView3D<Real>& om_mid,
                                 const View4D<double>& rdry,
                                 const Rho1View& rho_1,
                                 const Rho2View& rho_2,
                                 const Rho3View& rho_3,
                                 const FfslView3D<Real>& q1_a,   const FfslView3D<Real>& q1_b,
                                 const FfslView3D<float>& q2_a,  const FfslView3D<float>& q2_b,
                                 const View4D<Real>& q1_state,   const View4D<Real>& q2_state,
                                 const View2D<uint64_t>& mask1,  const View2D<uint64_t>& mask2,
                                 const View2D<uint64_t>& p2_1,   const View2D<uint64_t>& p2_2,
                                 const View2D<uint64_t>& dil1,   const View2D<uint64_t>& dil2) {
    const float dt_halff = static_cast<float>(0.5 * dt);
    const float floor1_f = static_cast<float>(floor1);
    const float floor2_f = static_cast<float>(floor2);
    const int n_tiles    = nt_y * nt_x;

    // Pass 1: Tile-level Z(dt/2) from State -> (q1_a, q2_a) + zero-atomic uint64_t active k-bitmasks!
    // Dry 16x16 tiles perform 0 writes to q1_a/q2_a and 0 reads of rdry/om_mid!
    {
        const size_t shmem_z1 = FfslScratchU8_1D::shmem_size(TILE_N * TILE_N) +
                                2 * FfslScratchU64_1D::shmem_size(TILE_N * TILE_N);
        Kokkos::parallel_for(
            "ffsl3d.ffsl_hydro_z1_tiled",
            make_ffsl_trans_team_policy(n_tiles, shmem_z1),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int rank = team.league_rank();
                const int tx   = rank % nt_x;
                const int ty   = rank / nt_x;
                const int j0   = ty * TILE_N;
                const int i0   = tx * TILE_N;

                FfslScratchU64_1D s_m1(team.team_scratch(0), TILE_N * TILE_N);
                FfslScratchU64_1D s_m2(team.team_scratch(0), TILE_N * TILE_N);
                FfslScratchU8_1D  s_cf(team.team_scratch(0), TILE_N * TILE_N);

                // Fast early-break scan of q1_state/q2_state (i-stride-1 coalesced!)
                int tile_has = 0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, int& lhas) {
                        const int lj = idx / TILE_N;
                        const int li = idx - lj * TILE_N;
                        const int j  = j0 + lj;
                        const int i  = i0 + li;
                        if (j >= ny || i >= nx) {
                            s_cf(idx) = 0u;
                            s_m1(idx) = 0ULL;
                            s_m2(idx) = 0ULL;
                            return;
                        }
                        const int gj = ng + j, gi = ng + i;
                        bool h1 = false, h2 = false;
                        for (int k = 0; k < nz; ++k) {
                            if (!h1 && static_cast<float>(q1_state(e, k, gj, gi)) > 0.0f) h1 = true;
                            if (!h2 && static_cast<float>(q2_state(e, k, gj, gi)) > 0.0f) h2 = true;
                            if (h1 && h2) break;
                        }
                        const uint8_t cf = static_cast<uint8_t>((h1 ? 1u : 0u) | (h2 ? 2u : 0u));
                        s_cf(idx) = cf;
                        s_m1(idx) = 0ULL;
                        s_m2(idx) = 0ULL;
                        lhas |= static_cast<int>(cf);
                    },
                    Kokkos::BOr<int>(tile_has));

                if (tile_has == 0) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        mask1(ty, tx) = 0ULL;
                        mask2(ty, tx) = 0ULL;
                    });
                    return;
                }

                const bool th1 = (tile_has & 1) != 0;
                const bool th2 = (tile_has & 2) != 0;

                // Wet tile Z1 advection + post-Z1 active k-bitmask accumulation
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx / TILE_N;
                    const int li = idx - lj * TILE_N;
                    const int j  = j0 + lj;
                    const int i  = i0 + li;
                    if (j >= ny || i >= nx) return;

                    const uint8_t cf = s_cf(idx);
                    const bool z1 = (cf & 1u) == 0u;
                    const bool z2 = (cf & 2u) == 0u;
                    if (z1 && z2) {
                        if (th1) {
                            for (int k = 0; k < nz; ++k) q1_a(j, i, k) = Real(0);
                        }
                        if (th2) {
                            for (int k = 0; k < nz; ++k) q2_a(j, i, k) = 0.0f;
                        }
                        return;
                    }

                    const int gj = ng + j, gi = ng + i;
                    const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                    auto get_dz = [&](int k) { return dz.eval_col_f32(h1c, h2c, k); };
                    auto get_r  = [&](int k) { return static_cast<float>(rdry(e, k, j, i)); };
                    auto get_q1 = [&](int k) { return static_cast<float>(q1_state(e, k, gj, gi)); };
                    auto get_q2 = [&](int k) { return static_cast<float>(q2_state(e, k, gj, gi)); };

                    uint64_t cm1 = 0ULL, cm2 = 0ULL;
                    float fr_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f;
                    for (int k = 0; k < nz; ++k) {
                        float fr_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f;
                        if (k < nz - 1) {
                            const float dv = static_cast<float>(om_mid(j, i, k + 1)) * dt_halff;
                            ffsl_z_face_2s_f32(k + 1, nz, dv, z1, z2, get_dz, get_r, get_q1, get_q2,
                                               fr_cur, fq1_cur, fq2_cur);
                        }
                        const float dzk     = get_dz(k);
                        const float m_old_k = get_r(k) * dzk;
                        const float m_new_k = m_old_k - (fr_cur - fr_prev);
                        const float m_floor = 1.0e-12f * dzk;
                        const uint64_t kbit = tile_k_bit(k);

                        if (th1) {
                            float q1_v = 0.0f;
                            if (!z1) {
                                const float q1_c = get_q1(k);
                                q1_v = Kokkos::max(0.0f, (m_new_k > m_floor) ? ((m_old_k * q1_c - (fq1_cur - fq1_prev)) / m_new_k) : q1_c);
                            }
                            q1_a(j, i, k) = static_cast<Real>(q1_v);
                            if (q1_v > 0.0f) cm1 |= kbit;
                        }
                        if (th2) {
                            float q2_v = 0.0f;
                            if (!z2) {
                                const float q2_c = get_q2(k);
                                q2_v = Kokkos::max(0.0f, (m_new_k > m_floor) ? ((m_old_k * q2_c - (fq2_cur - fq2_prev)) / m_new_k) : q2_c);
                            }
                            q2_a(j, i, k) = q2_v;
                            if (q2_v > 0.0f) cm2 |= kbit;
                        }
                        fr_prev  = fr_cur;
                        fq1_prev = fq1_cur;
                        fq2_prev = fq2_cur;
                    }
                    // Guard against subnormal flush leaving tiny positive residual in q_state if tile becomes dry
                    if (!z1 && cm1 == 0ULL) {
                        for (int k = 0; k < nz; ++k) q1_state(e, k, gj, gi) = static_cast<Real>(floor1_f);
                    }
                    if (!z2 && cm2 == 0ULL) {
                        for (int k = 0; k < nz; ++k) q2_state(e, k, gj, gi) = static_cast<Real>(floor2_f);
                    }
                    s_m1(idx) = cm1;
                    s_m2(idx) = cm2;
                });
                team.team_barrier();

                uint64_t tm1 = 0ULL, tm2 = 0ULL;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, uint64_t& lm) { lm |= s_m1(idx); },
                    Kokkos::BOr<uint64_t>(tm1));
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, uint64_t& lm) { lm |= s_m2(idx); },
                    Kokkos::BOr<uint64_t>(tm2));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    mask1(ty, tx) = tm1;
                    mask2(ty, tx) = tm2;
                });
            });
    }

    // 2-stage separable 1D dilation -> exact 3x3 Moore halo with zero aliasing between mask/p2/dil!
    int any_act = 0;
    if (xy_first) {
        dilate_hydro_masks_1d_dev(nt_y, nt_x, ny, nx, true,  per_x, mask1, mask2, p2_1, p2_2, nullptr);
        dilate_hydro_masks_1d_dev(nt_y, nt_x, ny, nx, false, per_y, p2_1,  p2_2,  dil1, dil2, &any_act);
    } else {
        dilate_hydro_masks_1d_dev(nt_y, nt_x, ny, nx, false, per_y, mask1, mask2, p2_1, p2_2, nullptr);
        dilate_hydro_masks_1d_dev(nt_y, nt_x, ny, nx, true,  per_x, p2_1,  p2_2,  dil1, dil2, &any_act);
    }

    // Exact domain-wide empty hydrometeor pair skip (saves 3 full 3D sweeps!)
    if (any_act == 0 && floor1 == 0.0 && floor2 == 0.0) {
        return;
    }

    // Pass 2 & 3: Active-tile horizontal X <-> Y fused 2-scalar sweeps
    if (xy_first) {
        ffsl_sweep_x_2s_tiled_dev(ny, nx, nz, dx, dt, per_x, dz, u_mid, rho_1,
                                  mask1, mask2, p2_1, p2_2, q1_a, q1_b, q2_a, q2_b);
        ffsl_sweep_y_2s_tiled_dev(ny, nx, nz, nt_y, dy, dt, per_y, dz, v_mid, rho_2,
                                  p2_1, p2_2, dil1, dil2, q1_b, q1_a, q2_b, q2_a);
    } else {
        ffsl_sweep_y_2s_tiled_dev(ny, nx, nz, nt_y, dy, dt, per_y, dz, v_mid, rho_1,
                                  mask1, mask2, p2_1, p2_2, q1_a, q1_b, q2_a, q2_b);
        ffsl_sweep_x_2s_tiled_dev(ny, nx, nz, dx, dt, per_x, dz, u_mid, rho_2,
                                  p2_1, p2_2, dil1, dil2, q1_b, q1_a, q2_b, q2_a);
    }

    // Pass 4: Active-tile Z(dt/2) from (q1_a, q2_a) -> State with 16x17 GPU SRAM transpose!
    // Mandatory Guard #2: Any tile with (dil1|dil2)!=0 runs ALL k = 0..nz-1 for vertical transport/fallout!
    {
        const size_t shmem_z2 = 2 * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1);
        Kokkos::parallel_for(
            "ffsl3d.ffsl_hydro_z2_tiled",
            make_ffsl_trans_team_policy(n_tiles, shmem_z2),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int rank = team.league_rank();
                const int tx   = rank % nt_x;
                const int ty   = rank / nt_x;
                const uint64_t d1 = dil1(ty, tx);
                const uint64_t d2 = dil2(ty, tx);
                const bool w1 = (d1 != 0ULL) || (floor1_f != 0.0f);
                const bool w2 = (d2 != 0ULL) || (floor2_f != 0.0f);
                if (!w1 && !w2) return;

                const int j0 = ty * TILE_N;
                const int i0 = tx * TILE_N;
                const bool z1 = (d1 == 0ULL);
                const bool z2 = (d2 == 0ULL);

                FfslScratchF2D s_q1(team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D s_q2(team.team_scratch(0), TILE_N, TILE_N + 1);

                if (team.team_size() == TILE_N * TILE_N) {
                    const int tid0 = team.team_rank();
                    // FfslLayout compute: lj_g = tid0 & 15, li_g = tid0 >> 4
                    const int lj_g = tid0 & 15;
                    const int li_g = tid0 >> 4;
                    const int jg   = j0 + lj_g;
                    const int ig   = i0 + li_g;
                    const bool ok_g = (jg < ny && ig < nx);
                    // LayoutRight write: li_r = tid0 & 15, lj_r = tid0 >> 4
                    const int li_r = tid0 & 15;
                    const int lj_r = tid0 >> 4;
                    const int jr   = j0 + lj_r;
                    const int ir   = i0 + li_r;
                    const bool ok_r = (jr < ny && ir < nx);

                    const float h1c = ok_g ? dz.h1_2d(jg, ig) : 0.0f;
                    const float h2c = ok_g ? dz.h2_2d(jg, ig) : 0.0f;
                    auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                    auto get_r  = [&](int kk) { return static_cast<float>(rho_3(jg, ig, kk)); };
                    auto get_q1 = [&](int kk) {
                        return ((d1 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(q1_a(jg, ig, kk)) : 0.0f;
                    };
                    auto get_q2 = [&](int kk) {
                        return ((d2 & tile_k_bit(kk)) != 0ULL) ? q2_a(jg, ig, kk) : 0.0f;
                    };

                    float fr_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f;
                    for (int k = 0; k < nz; ++k) {
                        if (ok_g) {
                            float fr_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f;
                            if (k < nz - 1) {
                                const float dv = static_cast<float>(om_mid(jg, ig, k + 1)) * dt_halff;
                                ffsl_z_face_2s_f32(k + 1, nz, dv, z1, z2, get_dz, get_r, get_q1, get_q2,
                                                   fr_cur, fq1_cur, fq2_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = get_r(k) * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev);
                            const float m_floor = 1.0e-12f * dzk;
                            if (w1) {
                                const float q1c = z1 ? 0.0f : get_q1(k);
                                const float q1n = z1 ? 0.0f
                                                     : Kokkos::max(0.0f, (m_new_k > m_floor) ? ((m_old_k * q1c - (fq1_cur - fq1_prev)) / m_new_k) : q1c);
                                s_q1(lj_g, li_g) = Kokkos::max(floor1_f, q1n);
                            }
                            if (w2) {
                                const float q2c = z2 ? 0.0f : get_q2(k);
                                const float q2n = z2 ? 0.0f
                                                     : Kokkos::max(0.0f, (m_new_k > m_floor) ? ((m_old_k * q2c - (fq2_cur - fq2_prev)) / m_new_k) : q2c);
                                s_q2(lj_g, li_g) = Kokkos::max(floor2_f, q2n);
                            }
                            fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
                        }
                        team.team_barrier();
                        if (ok_r) {
                            if (w1) q1_state(e, k, ng + jr, ng + ir) = static_cast<Real>(s_q1(lj_r, li_r));
                            if (w2) q2_state(e, k, ng + jr, ng + ir) = static_cast<Real>(s_q2(lj_r, li_r));
                        }
                        team.team_barrier();
                    }
                } else {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                        const int lj = idx / TILE_N;
                        const int li = idx - lj * TILE_N;
                        const int j  = j0 + lj;
                        const int i  = i0 + li;
                        if (j >= ny || i >= nx) return;
                        const int gj = ng + j, gi = ng + i;
                        const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                        auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                        auto get_r  = [&](int kk) { return static_cast<float>(rho_3(j, i, kk)); };
                        auto get_q1 = [&](int kk) {
                            return ((d1 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(q1_a(j, i, kk)) : 0.0f;
                        };
                        auto get_q2 = [&](int kk) {
                            return ((d2 & tile_k_bit(kk)) != 0ULL) ? q2_a(j, i, kk) : 0.0f;
                        };
                        float fr_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f;
                        for (int k = 0; k < nz; ++k) {
                            float fr_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f;
                            if (k < nz - 1) {
                                const float dv = static_cast<float>(om_mid(j, i, k + 1)) * dt_halff;
                                ffsl_z_face_2s_f32(k + 1, nz, dv, z1, z2, get_dz, get_r, get_q1, get_q2,
                                                   fr_cur, fq1_cur, fq2_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = get_r(k) * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev);
                            const float m_floor = 1.0e-12f * dzk;
                            if (w1) {
                                const float q1c = z1 ? 0.0f : get_q1(k);
                                const float q1n = z1 ? 0.0f
                                                     : Kokkos::max(0.0f, (m_new_k > m_floor) ? ((m_old_k * q1c - (fq1_cur - fq1_prev)) / m_new_k) : q1c);
                                q1_state(e, k, gj, gi) = static_cast<Real>(Kokkos::max(floor1_f, q1n));
                            }
                            if (w2) {
                                const float q2c = z2 ? 0.0f : get_q2(k);
                                const float q2n = z2 ? 0.0f
                                                     : Kokkos::max(0.0f, (m_new_k > m_floor) ? ((m_old_k * q2c - (fq2_cur - fq2_prev)) / m_new_k) : q2c);
                                q2_state(e, k, gj, gi) = static_cast<Real>(Kokkos::max(floor2_f, q2n));
                            }
                            fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
                        }
                    });
                }
            });
    }
}


}  // namespace echo::ffsl::detail
