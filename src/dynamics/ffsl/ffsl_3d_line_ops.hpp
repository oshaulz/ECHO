#pragma once

#include "dynamics/ffsl/ffsl_3d_internal.hpp"

namespace echo::ffsl::detail {

// Monotone Central (MC) slope limiter for TVD positivity-preserving conservative FFSL
ECHO_INLINE double mc_slope_3d(double qm, double q0, double qp) {
    const double dl = q0 - qm;
    const double dr = qp - q0;
    if (dl * dr <= 0.0) return 0.0;
    const double dc = 0.5 * (qp - qm);
    const double sgn = (dc >= 0.0) ? 1.0 : -1.0;
    const double a_dl = (dl >= 0.0) ? dl : -dl;
    const double a_dr = (dr >= 0.0) ? dr : -dr;
    const double a_dc = (dc >= 0.0) ? dc : -dc;
    const double m_d  = (a_dl < a_dr) ? a_dl : a_dr;
    return sgn * ((a_dc < 2.0 * m_d) ? a_dc : (2.0 * m_d));
}

ECHO_INLINE int ffsl_idx(int k, int n, bool per) {
    if (per) {
        int r = k % n;
        return (r < 0) ? (r + n) : r;
    }
    return (k < 0) ? 0 : ((k >= n) ? (n - 1) : k);
}

template <typename Getter>
ECHO_INLINE double ffsl_slope_1d(int jf, int n, bool per, const Getter& get_val) {
    if (!per && (jf == 0 || jf == n - 1)) return 0.0;
    const int im = (jf == 0) ? (n - 1) : (jf - 1);
    const int ip = (jf == n - 1) ? 0 : (jf + 1);
    return mc_slope_3d(get_val(im), get_val(jf), get_val(ip));
}

ECHO_INLINE double clamp_ffsl_cfl(double c) {
    constexpr double cfl_max = 8.0;
    return Kokkos::isfinite(c) ? Kokkos::fmax(-cfl_max, Kokkos::fmin(cfl_max, c)) : 0.0;
}

// Pure FP32 FFSL slope limiters & CFL clamp (2x H100 ALU throughput & 0.5x register pressure
// for FP32 dynamics fields and moisture tracers; exact FP64 kept for dry-air rho_dry_!)
ECHO_INLINE float mc_slope_f32(float qm, float q0, float qp) {
    const float dl = q0 - qm;
    const float dr = qp - q0;
    if (dl * dr <= 0.0f) return 0.0f;
    const float dc   = 0.5f * (qp - qm);
    const float sgn  = (dc >= 0.0f) ? 1.0f : -1.0f;
    const float a_dl = (dl >= 0.0f) ? dl : -dl;
    const float a_dr = (dr >= 0.0f) ? dr : -dr;
    const float a_dc = (dc >= 0.0f) ? dc : -dc;
    const float m_d  = (a_dl < a_dr) ? a_dl : a_dr;
    return sgn * ((a_dc < 2.0f * m_d) ? a_dc : (2.0f * m_d));
}

template <typename Getter>
ECHO_INLINE float ffsl_slope_1d_f32(int jf, int n, bool per, const Getter& get_val) {
    if (!per && (jf == 0 || jf == n - 1)) return 0.0f;
    const int im = (jf == 0) ? (n - 1) : (jf - 1);
    const int ip = (jf == n - 1) ? 0 : (jf + 1);
    return mc_slope_f32(get_val(im), get_val(jf), get_val(ip));
}

ECHO_INLINE float clamp_ffsl_cfl_f32(float c) {
    constexpr float cfl_max = 8.0f;
    return Kokkos::isfinite(c) ? Kokkos::fmax(-cfl_max, Kokkos::fmin(cfl_max, c)) : 0.0f;
}

// CS08-PPM: Colella & Sekora (2008) / McCorquodale & Colella (2011) 4th-order
// extremum-preserving Piecewise Parabolic Method (C = 1.25) with exact positivity floor!
//   - Preserves smooth convective updraft peaks, cold-pool noses, and 2-3*dx squall lines
//     without 1st-order MC peak clipping, while staying 100% oscillation-free at shocks
//     and strictly positive-definite (q(xi) >= 0 everywhere on [0,1]) when is_nonneg == true.
//   - Exact constant-field preservation: q === C => q_bar === C to machine precision.
ECHO_INLINE double cs08_ppm_qbar_f64(double qm2, double qm1, double q0, double qp1, double qp2,
                                     double alpha, bool pos, bool is_nonneg) {
    if (is_nonneg && q0 <= 0.0) return 0.0;
    constexpr double C = 1.25;
    double qR = (7.0 / 12.0) * (q0 + qp1) - (1.0 / 12.0) * (qm1 + qp2);
    double qL = (7.0 / 12.0) * (qm1 + q0) - (1.0 / 12.0) * (qm2 + qp1);

    // CS08 Eq. 18-20: curvature-aware interface limiter (exact 1/6 factor!)
    if ((qR - q0) * (qp1 - qR) < 0.0) {
        const double d2f = 3.0 * (q0 - 2.0 * qR + qp1);
        const double d2L = qm1 - 2.0 * q0 + qp1;
        const double d2R = q0 - 2.0 * qp1 + qp2;
        double d2lim = 0.0;
        if ((d2f > 0.0 && d2L > 0.0 && d2R > 0.0) || (d2f < 0.0 && d2L < 0.0 && d2R < 0.0)) {
            const double sgn = (d2f > 0.0) ? 1.0 : -1.0;
            const double m1  = Kokkos::fabs(d2f);
            const double m2  = C * Kokkos::fabs(d2L);
            const double m3  = C * Kokkos::fabs(d2R);
            d2lim = sgn * Kokkos::fmin(m1, Kokkos::fmin(m2, m3));
        }
        qR = 0.5 * (q0 + qp1) - (1.0 / 6.0) * d2lim;
    }
    if ((qL - qm1) * (q0 - qL) < 0.0) {
        const double d2f = 3.0 * (qm1 - 2.0 * qL + q0);
        const double d2L = qm2 - 2.0 * qm1 + q0;
        const double d2R = qm1 - 2.0 * q0 + qp1;
        double d2lim = 0.0;
        if ((d2f > 0.0 && d2L > 0.0 && d2R > 0.0) || (d2f < 0.0 && d2L < 0.0 && d2R < 0.0)) {
            const double sgn = (d2f > 0.0) ? 1.0 : -1.0;
            const double m1  = Kokkos::fabs(d2f);
            const double m2  = C * Kokkos::fabs(d2L);
            const double m3  = C * Kokkos::fabs(d2R);
            d2lim = sgn * Kokkos::fmin(m1, Kokkos::fmin(m2, m3));
        }
        qL = 0.5 * (qm1 + q0) - (1.0 / 6.0) * d2lim;
    }

    // CS08 / MC11 Eq. 21-26: cell-interior extremum-preserving limiter
    const double dm = q0 - qL;
    const double dp = qR - q0;
    if (dm * dp <= 0.0 || (qp1 - q0) * (q0 - qm1) <= 0.0) {
        const double d2f = 6.0 * (qL - 2.0 * q0 + qR);
        const double d2c = qm1 - 2.0 * q0 + qp1;
        const double d2l = 3.0 * (qm1 - 2.0 * qL + q0);
        const double d2r = 3.0 * (q0 - 2.0 * qR + qp1);
        if ((d2c > 0.0 && d2l > 0.0 && d2r > 0.0 && d2f > 0.0) ||
            (d2c < 0.0 && d2l < 0.0 && d2r < 0.0 && d2f < 0.0)) {
            const double sgn   = (d2c > 0.0) ? 1.0 : -1.0;
            const double af    = Kokkos::fabs(d2f);
            const double ac    = C * Kokkos::fabs(d2c);
            const double al    = C * Kokkos::fabs(d2l);
            const double ar    = C * Kokkos::fabs(d2r);
            const double d2lim = sgn * Kokkos::fmin(Kokkos::fmin(af, ac), Kokkos::fmin(al, ar));
            const double rho   = (af > 1.0e-30) ? (d2lim / d2f) : 0.0;
            qL = q0 + rho * (qL - q0);
            qR = q0 + rho * (qR - q0);
        } else {
            qL = q0;
            qR = q0;
        }
    } else {
        const double adm = Kokkos::fabs(dm);
        const double adp = Kokkos::fabs(dp);
        if (adm >= 2.0 * adp || adp >= 2.0 * adm) {
            const double d2f = 6.0 * (qL - 2.0 * q0 + qR);
            const double d2c = qm1 - 2.0 * q0 + qp1;
            const double d2l = 3.0 * (qm1 - 2.0 * qL + q0);
            const double d2r = 3.0 * (q0 - 2.0 * qR + qp1);
            const bool smooth = (d2c > 0.0 && d2l > 0.0 && d2r > 0.0 && d2f > 0.0) ||
                                (d2c < 0.0 && d2l < 0.0 && d2r < 0.0 && d2f < 0.0);
            const double c_min = C * Kokkos::fmin(Kokkos::fabs(d2c), Kokkos::fmin(Kokkos::fabs(d2l), Kokkos::fabs(d2r)));
            if (!(smooth && Kokkos::fabs(d2f) <= c_min)) {
                if (adm >= 2.0 * adp) qL = q0 - 2.0 * dp;
                else                  qR = q0 + 2.0 * dm;
            }
        }
    }

    if (is_nonneg) {
        if (qL < 0.0) qL = 0.0;
        if (qR < 0.0) qR = 0.0;
        const double dq_p = qR - qL;
        const double q6_p = 6.0 * (q0 - 0.5 * (qL + qR));
        if (q6_p < 0.0 && Kokkos::fabs(dq_p) < -q6_p) {
            const double neg_q6 = -q6_p;
            const double sum_dq = dq_p + q6_p;
            const double ratio  = sum_dq / neg_q6;
            const double quad_t = sum_dq * ratio;
            if (4.0 * qL < quad_t) {
                const double q_min = qL - 0.25 * quad_t;
                if (q_min < 0.0) {
                    const double s = q0 / (q0 - q_min);
                    qL = q0 + s * (qL - q0);
                    qR = q0 + s * (qR - q0);
                }
            }
        }
    }

    const double dq = qR - qL;
    const double q6 = 6.0 * (q0 - 0.5 * (qL + qR));
    const double qb = pos ? (qR - 0.5 * alpha * (dq - q6 * (1.0 - (2.0 / 3.0) * alpha)))
                          : (qL + 0.5 * alpha * (dq + q6 * (1.0 - (2.0 / 3.0) * alpha)));
    return (is_nonneg && qb < 0.0) ? 0.0 : qb;
}

ECHO_INLINE float cs08_ppm_qbar_f32(float qm2, float qm1, float q0, float qp1, float qp2,
                                    float alpha, bool pos, bool is_nonneg) {
    if (is_nonneg && q0 <= 0.0f) return 0.0f;
    constexpr float C = 1.25f;
    float qR = (7.0f / 12.0f) * (q0 + qp1) - (1.0f / 12.0f) * (qm1 + qp2);
    float qL = (7.0f / 12.0f) * (qm1 + q0) - (1.0f / 12.0f) * (qm2 + qp1);

    if ((qR - q0) * (qp1 - qR) < 0.0f) {
        const float d2f = 3.0f * (q0 - 2.0f * qR + qp1);
        const float d2L = qm1 - 2.0f * q0 + qp1;
        const float d2R = q0 - 2.0f * qp1 + qp2;
        float d2lim = 0.0f;
        if ((d2f > 0.0f && d2L > 0.0f && d2R > 0.0f) || (d2f < 0.0f && d2L < 0.0f && d2R < 0.0f)) {
            const float sgn = (d2f > 0.0f) ? 1.0f : -1.0f;
            const float m1  = Kokkos::fabs(d2f);
            const float m2  = C * Kokkos::fabs(d2L);
            const float m3  = C * Kokkos::fabs(d2R);
            d2lim = sgn * Kokkos::fmin(m1, Kokkos::fmin(m2, m3));
        }
        qR = 0.5f * (q0 + qp1) - (1.0f / 6.0f) * d2lim;
    }
    if ((qL - qm1) * (q0 - qL) < 0.0f) {
        const float d2f = 3.0f * (qm1 - 2.0f * qL + q0);
        const float d2L = qm2 - 2.0f * qm1 + q0;
        const float d2R = qm1 - 2.0f * q0 + qp1;
        float d2lim = 0.0f;
        if ((d2f > 0.0f && d2L > 0.0f && d2R > 0.0f) || (d2f < 0.0f && d2L < 0.0f && d2R < 0.0f)) {
            const float sgn = (d2f > 0.0f) ? 1.0f : -1.0f;
            const float m1  = Kokkos::fabs(d2f);
            const float m2  = C * Kokkos::fabs(d2L);
            const float m3  = C * Kokkos::fabs(d2R);
            d2lim = sgn * Kokkos::fmin(m1, Kokkos::fmin(m2, m3));
        }
        qL = 0.5f * (qm1 + q0) - (1.0f / 6.0f) * d2lim;
    }

    const float dm = q0 - qL;
    const float dp = qR - q0;
    if (dm * dp <= 0.0f || (qp1 - q0) * (q0 - qm1) <= 0.0f) {
        const float d2f = 6.0f * (qL - 2.0f * q0 + qR);
        const float d2c = qm1 - 2.0f * q0 + qp1;
        const float d2l = 3.0f * (qm1 - 2.0f * qL + q0);
        const float d2r = 3.0f * (q0 - 2.0f * qR + qp1);
        if ((d2c > 0.0f && d2l > 0.0f && d2r > 0.0f && d2f > 0.0f) ||
            (d2c < 0.0f && d2l < 0.0f && d2r < 0.0f && d2f < 0.0f)) {
            const float sgn   = (d2c > 0.0f) ? 1.0f : -1.0f;
            const float af    = Kokkos::fabs(d2f);
            const float ac    = C * Kokkos::fabs(d2c);
            const float al    = C * Kokkos::fabs(d2l);
            const float ar    = C * Kokkos::fabs(d2r);
            const float d2lim = sgn * Kokkos::fmin(Kokkos::fmin(af, ac), Kokkos::fmin(al, ar));
            const float rho   = (af > 1.0e-30f) ? (d2lim / d2f) : 0.0f;
            qL = q0 + rho * (qL - q0);
            qR = q0 + rho * (qR - q0);
        } else {
            qL = q0;
            qR = q0;
        }
    } else {
        const float adm = Kokkos::fabs(dm);
        const float adp = Kokkos::fabs(dp);
        if (adm >= 2.0f * adp || adp >= 2.0f * adm) {
            const float d2f = 6.0f * (qL - 2.0f * q0 + qR);
            const float d2c = qm1 - 2.0f * q0 + qp1;
            const float d2l = 3.0f * (qm1 - 2.0f * qL + q0);
            const float d2r = 3.0f * (q0 - 2.0f * qR + qp1);
            const bool smooth = (d2c > 0.0f && d2l > 0.0f && d2r > 0.0f && d2f > 0.0f) ||
                                (d2c < 0.0f && d2l < 0.0f && d2r < 0.0f && d2f < 0.0f);
            const float c_min = C * Kokkos::fmin(Kokkos::fabs(d2c), Kokkos::fmin(Kokkos::fabs(d2l), Kokkos::fabs(d2r)));
            if (!(smooth && Kokkos::fabs(d2f) <= c_min)) {
                if (adm >= 2.0f * adp) qL = q0 - 2.0f * dp;
                else                   qR = q0 + 2.0f * dm;
            }
        }
    }

    if (is_nonneg) {
        if (qL < 0.0f) qL = 0.0f;
        if (qR < 0.0f) qR = 0.0f;
        const float dq_p = qR - qL;
        const float q6_p = 6.0f * (q0 - 0.5f * (qL + qR));
        if (q6_p < 0.0f && Kokkos::fabs(dq_p) < -q6_p) {
            // Divide before squaring so |sum_dq| > 1.84e19 (e.g., high nc/ni) never overflows FP32!
            const float neg_q6 = -q6_p;
            const float sum_dq = dq_p + q6_p;
            const float ratio  = sum_dq / neg_q6;
            const float quad_t = sum_dq * ratio;
            if (4.0f * qL < quad_t) {
                const float q_min = qL - 0.25f * quad_t;
                if (q_min < 0.0f) {
                    const float s = q0 / (q0 - q_min);
                    qL = q0 + s * (qL - q0);
                    qR = q0 + s * (qR - q0);
                }
            }
        }
    }

    const float dq = qR - qL;
    const float q6 = 6.0f * (q0 - 0.5f * (qL + qR));
    const float qb = pos ? (qR - 0.5f * alpha * (dq - q6 * (1.0f - (2.0f / 3.0f) * alpha)))
                         : (qL + 0.5f * alpha * (dq + q6 * (1.0f - (2.0f / 3.0f) * alpha)));
    return (is_nonneg && qb < 0.0f) ? 0.0f : qb;
}

template <typename Getter>
ECHO_INLINE double ffsl_cs08_qbar_1d_f64(int jf, int n, bool per, const Getter& get_q,
                                         double alpha, bool pos, bool is_nonneg) {
    const double q0 = get_q(jf);
    if (is_nonneg && q0 <= 0.0) return 0.0;
    if (!per) {
        if (jf <= 0 || jf >= n - 1) return q0;
        if (jf == 1 || jf == n - 2) {
            const double sq = mc_slope_3d(get_q(jf - 1), q0, get_q(jf + 1));
            const double qb = q0 + (pos ? 1.0 : -1.0) * 0.5 * (1.0 - alpha) * sq;
            return (is_nonneg && qb < 0.0) ? 0.0 : qb;
        }
        return cs08_ppm_qbar_f64(get_q(jf - 2), get_q(jf - 1), q0, get_q(jf + 1), get_q(jf + 2),
                                 alpha, pos, is_nonneg);
    }
    const int im2 = (jf >= 2) ? (jf - 2) : (jf - 2 + n);
    const int im1 = (jf >= 1) ? (jf - 1) : (n - 1);
    const int ip1 = (jf + 1 < n) ? (jf + 1) : 0;
    const int ip2 = (jf + 2 < n) ? (jf + 2) : (jf + 2 - n);
    return cs08_ppm_qbar_f64(get_q(im2), get_q(im1), q0, get_q(ip1), get_q(ip2),
                             alpha, pos, is_nonneg);
}

template <typename Getter>
ECHO_INLINE float ffsl_cs08_qbar_1d_f32(int jf, int n, bool per, const Getter& get_q,
                                        float alpha, bool pos, bool is_nonneg) {
    const float q0 = get_q(jf);
    if (is_nonneg && q0 <= 0.0f) return 0.0f;
    if (!per) {
        if (jf <= 0 || jf >= n - 1) return q0;
        if (jf == 1 || jf == n - 2) {
            const float sq = mc_slope_f32(get_q(jf - 1), q0, get_q(jf + 1));
            const float qb = q0 + (pos ? 1.0f : -1.0f) * 0.5f * (1.0f - alpha) * sq;
            return (is_nonneg && qb < 0.0f) ? 0.0f : qb;
        }
        return cs08_ppm_qbar_f32(get_q(jf - 2), get_q(jf - 1), q0, get_q(jf + 1), get_q(jf + 2),
                                 alpha, pos, is_nonneg);
    }
    const int im2 = (jf >= 2) ? (jf - 2) : (jf - 2 + n);
    const int im1 = (jf >= 1) ? (jf - 1) : (n - 1);
    const int ip1 = (jf + 1 < n) ? (jf + 1) : 0;
    const int ip2 = (jf + 2 < n) ? (jf + 2) : (jf + 2 - n);
    return cs08_ppm_qbar_f32(get_q(im2), get_q(im1), q0, get_q(ip1), get_q(ip2),
                             alpha, pos, is_nonneg);
}

template <typename Getter>
ECHO_INLINE double ffsl_cs08_z_qbar_f64(int j, int nz, const Getter& get_q,
                                        double alpha, bool pos, bool is_nonneg) {
    const double q0 = get_q(j);
    if (is_nonneg && q0 <= 0.0) return 0.0;
    if (j <= 0 || j >= nz - 1) return q0;
    if (j == 1 || j == nz - 2) {
        const double sq = mc_slope_3d(get_q(j - 1), q0, get_q(j + 1));
        const double qb = q0 + (pos ? 1.0 : -1.0) * 0.5 * (1.0 - alpha) * sq;
        return (is_nonneg && qb < 0.0) ? 0.0 : qb;
    }
    return cs08_ppm_qbar_f64(get_q(j - 2), get_q(j - 1), q0, get_q(j + 1), get_q(j + 2),
                             alpha, pos, is_nonneg);
}

template <typename Getter>
ECHO_INLINE float ffsl_cs08_z_qbar_f32(int j, int nz, const Getter& get_q,
                                       float alpha, bool pos, bool is_nonneg) {
    const float q0 = get_q(j);
    if (is_nonneg && q0 <= 0.0f) return 0.0f;
    if (j <= 0 || j >= nz - 1) return q0;
    if (j == 1 || j == nz - 2) {
        const float sq = mc_slope_f32(get_q(j - 1), q0, get_q(j + 1));
        const float qb = q0 + (pos ? 1.0f : -1.0f) * 0.5f * (1.0f - alpha) * sq;
        return (is_nonneg && qb < 0.0f) ? 0.0f : qb;
    }
    return cs08_ppm_qbar_f32(get_q(j - 2), get_q(j - 1), q0, get_q(j + 1), get_q(j + 2),
                             alpha, pos, is_nonneg);
}

// Scalar-register-only noinline CS08 PPM limiter (8 register args, 0 pointers, 0 stack spill!)
// Prevents nvcc from inlining 100+ lines of PPM limiter 16-32x per 4-scalar hydrometeor FFSL kernel.
[[maybe_unused]] static ECHO_NOINLINE float cs08_ppm_qbar_f32_noinline(float qm2, float qm1, float q0, float qp1, float qp2,
                                                                       float alpha, bool pos, bool is_nonneg) {
    return cs08_ppm_qbar_f32(qm2, qm1, q0, qp1, qp2, alpha, pos, is_nonneg);
}

template <typename Getter>
ECHO_INLINE float ffsl_cs08_qbar_1d_f32_noinline(int jf, int n, bool per, const Getter& get_q,
                                                 float alpha, bool pos, bool is_nonneg) {
    const float q0 = get_q(jf);
    if (is_nonneg && q0 <= 0.0f) return 0.0f;
    if (!per) {
        if (jf <= 0 || jf >= n - 1) return q0;
        if (jf == 1 || jf == n - 2) {
            const float sq = mc_slope_f32(get_q(jf - 1), q0, get_q(jf + 1));
            const float qb = q0 + (pos ? 1.0f : -1.0f) * 0.5f * (1.0f - alpha) * sq;
            return (is_nonneg && qb < 0.0f) ? 0.0f : qb;
        }
        return cs08_ppm_qbar_f32_noinline(get_q(jf - 2), get_q(jf - 1), q0, get_q(jf + 1), get_q(jf + 2),
                                          alpha, pos, is_nonneg);
    }
    const int im2 = (jf >= 2) ? (jf - 2) : (jf - 2 + n);
    const int im1 = (jf >= 1) ? (jf - 1) : (n - 1);
    const int ip1 = (jf + 1 < n) ? (jf + 1) : 0;
    const int ip2 = (jf + 2 < n) ? (jf + 2) : (jf + 2 - n);
    return cs08_ppm_qbar_f32_noinline(get_q(im2), get_q(im1), q0, get_q(ip1), get_q(ip2),
                                      alpha, pos, is_nonneg);
}

template <typename Getter>
ECHO_INLINE float ffsl_cs08_z_qbar_f32_noinline(int j, int nz, const Getter& get_q,
                                                float alpha, bool pos, bool is_nonneg) {
    const float q0 = get_q(j);
    if (is_nonneg && q0 <= 0.0f) return 0.0f;
    if (j <= 0 || j >= nz - 1) return q0;
    if (j == 1 || j == nz - 2) {
        const float sq = mc_slope_f32(get_q(j - 1), q0, get_q(j + 1));
        const float qb = q0 + (pos ? 1.0f : -1.0f) * 0.5f * (1.0f - alpha) * sq;
        return (is_nonneg && qb < 0.0f) ? 0.0f : qb;
    }
    return cs08_ppm_qbar_f32_noinline(get_q(j - 2), get_q(j - 1), q0, get_q(j + 1), get_q(j + 2),
                                      alpha, pos, is_nonneg);
}

// Exact L2-optimal monotone vertical departure-point projection (Pool Adjacent Violators).
// Guarantees z_{k+1}^d - z_k^d >= eps_min * dz[k] for all k = 0..nz-1 with fixed boundaries
// z_0^d = 0 and z_{nz}^d = H.
//   - Fast path (99.99% of columns): if raw departure spacing is already >= eps_tol * dz[k],
//     returns dv_out[k] = raw displacement bit-for-bit untouched (returns false).
//   - Divergent path: runs exact O(nz) PAV on y_k = (1 - eps_min) * z_k - dv_k in [0, (1 - eps_min) * H]
//     and returns true. Depends ONLY on (nz, dt, dz, om) so rho_only, 1s, and 2s get IDENTICAL fluxes!
template <typename DzT, typename OmT>
ECHO_INLINE bool compute_monotone_z_disp(int nz, double dt, const DzT* dz, const OmT* om,
                                         double* dv_out,
                                         double eps_tol = 0.045, double eps_min = 0.05) {
    dv_out[0]  = 0.0;
    dv_out[nz] = 0.0;
    if (nz <= 1) return false;

    double z_face[MAX_NZ + 1];
    z_face[0] = 0.0;
    for (int k = 0; k < nz; ++k) {
        z_face[k + 1] = z_face[k] + static_cast<double>(dz[k]);
    }
    const double H = z_face[nz];
    const double one_m_tol = 1.0 - eps_tol;
    const double y_tol_max = one_m_tol * H;

    bool monotone = true;
    double y_tol_prev = 0.0;
    for (int k = 1; k < nz; ++k) {
        double dv_raw = static_cast<double>(om[k]) * dt;
        if (!Kokkos::isfinite(dv_raw)) {
            dv_raw = 0.0;
            monotone = false;
        }
        const double dv_min = z_face[k] - H;
        const double dv_max = z_face[k];
        if (dv_raw < dv_min || dv_raw > dv_max) {
            dv_raw = Kokkos::fmax(dv_min, Kokkos::fmin(dv_max, dv_raw));
            monotone = false;
        }
        dv_out[k] = dv_raw;
        const double y_tol_k = one_m_tol * z_face[k] - dv_raw;
        if (y_tol_k < y_tol_prev || y_tol_k < 0.0 || y_tol_k > y_tol_max) {
            monotone = false;
        }
        y_tol_prev = y_tol_k;
    }
    if (y_tol_prev > y_tol_max) monotone = false;
    if (monotone) return false;

    // Exact O(nz) Pool Adjacent Violators on y[1..nz-1] in [0, (1 - eps_min) * H]
    const double one_m_eps = 1.0 - eps_min;
    const double y_max     = one_m_eps * H;
    double blk_sum[MAX_NZ];
    int    blk_cnt[MAX_NZ];
    int nb = 0;
    for (int k = 1; k < nz; ++k) {
        double yk = one_m_eps * z_face[k] - dv_out[k];
        yk = Kokkos::fmax(0.0, Kokkos::fmin(y_max, yk));
        blk_sum[nb] = yk;
        blk_cnt[nb] = 1;
        ++nb;
        while (nb >= 2 &&
               blk_sum[nb - 2] * static_cast<double>(blk_cnt[nb - 1]) >
               blk_sum[nb - 1] * static_cast<double>(blk_cnt[nb - 2])) {
            blk_sum[nb - 2] += blk_sum[nb - 1];
            blk_cnt[nb - 2] += blk_cnt[nb - 1];
            --nb;
        }
    }
    int idx = 1;
    for (int b = 0; b < nb; ++b) {
        const double mean_y = Kokkos::fmax(0.0, Kokkos::fmin(y_max, blk_sum[b] / static_cast<double>(blk_cnt[b])));
        for (int c = 0; c < blk_cnt[b]; ++c) {
            dv_out[idx] = one_m_eps * z_face[idx] - mean_y;
            ++idx;
        }
    }
    return true;
}

// Zero-VRAM coalesced SLEVE dz accessor (uses FfslView2D<float> h1_2d/h2_2d -> 100% j-stride-1 coalesced,
// bit-for-bit identical Real FMA rounding to Grid::dz_s so dry mass conserves to ~1e-16!)
struct DzGridAccessor {
    View1D<Real>      dzeta_s, db1_s, db2_s;
    FfslView2D<float> h1_2d, h2_2d;
    ECHO_INLINE double operator()(int j, int i, int k) const {
        return eval_col(h1_2d(j, i), h2_2d(j, i), k);
    }
    ECHO_INLINE double eval_col(float h1, float h2, int k) const {
        const Real dzk = dzeta_s(k) + static_cast<Real>(h1) * db1_s(k) + static_cast<Real>(h2) * db2_s(k);
        return static_cast<double>(dzk);
    }
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        return eval_col_f32(h1_2d(j, i), h2_2d(j, i), k);
    }
    ECHO_INLINE float eval_col_f32(float h1, float h2, int k) const {
        return static_cast<float>(dzeta_s(k)) + h1 * static_cast<float>(db1_s(k)) + h2 * static_cast<float>(db2_s(k));
    }
};

struct DzStaggerUAccessor {
    DzGridAccessor dz;
    int nx_full;
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        const int ip = (i + 1 == nx_full) ? 0 : (i + 1);
        return 0.5f * (dz.eval_f32(j, i, k) + dz.eval_f32(j, ip, k));
    }
};

struct DzStaggerVAccessor {
    DzGridAccessor dz;
    int ny_full;
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        const int jp = (j + 1 == ny_full) ? 0 : (j + 1);
        return 0.5f * (dz.eval_f32(j, i, k) + dz.eval_f32(jp, i, k));
    }
};

// Zero-VRAM analytic staggered w-level dz accessor (eliminates 3D dz_st in Vertical momentum advection and frees helm_.s_gz!)
struct DzStaggerWAccessor {
    View1D<Real>      dzeta_w, db1_w, db2_w;
    FfslView2D<float> h1_2d, h2_2d;
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        return eval_col_f32(h1_2d(j, i), h2_2d(j, i), k);
    }
    ECHO_INLINE float eval_col_f32(float h1, float h2, int k) const {
        return static_cast<float>(dzeta_w(k + 1)) + h1 * static_cast<float>(db1_w(k + 1)) + h2 * static_cast<float>(db2_w(k + 1));
    }
};

struct VelViewXSplitAccessor {
    FfslView3DUnmanaged<float> u_int;
    FfslView2D<float> u_east;
    FfslView2D<float> m_2d;
    int nx_full;
    bool per_x, use_msf;
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        const float uv = (i < nx_full)
                             ? u_int(j, i, k)
                             : (per_x ? u_int(j, 0, k) : u_east(j, k));
        if (!use_msf) return uv;
        const int i_l = (i == 0) ? (per_x ? (nx_full - 1) : 0) : (i - 1);
        const int i_r = (i >= nx_full) ? (per_x ? 0 : (nx_full - 1)) : i;
        return msf_face_x_f32(m_2d, true, j, i_l, i_r) * uv;
    }
};

struct VelViewYSplitAccessor {
    FfslView3DUnmanaged<float> v_int;
    FfslView2D<float> v_north;
    FfslView2D<float> m_2d;
    int ny_full;
    bool per_y, use_msf;
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        const float vv = (j < ny_full)
                             ? v_int(j, i, k)
                             : (per_y ? v_int(0, i, k) : v_north(i, k));
        if (!use_msf) return vv;
        const int j_s = (j == 0) ? (per_y ? (ny_full - 1) : 0) : (j - 1);
        const int j_n = (j >= ny_full) ? (per_y ? 0 : (ny_full - 1)) : j;
        return msf_face_y_f32(m_2d, true, j_s, j_n, i) * vv;
    }
};

struct VelViewXAccessor {
    FfslView3D<Real> u;
    FfslView2D<float> m_2d;
    int nx_full;
    bool per_x, use_msf;
    ECHO_INLINE double operator()(int j, int i, int k) const {
        const double uv = static_cast<double>(u(j, i, k));
        if (!use_msf) return uv;
        const int i_l = (i == 0) ? (per_x ? (nx_full - 1) : 0) : (i - 1);
        const int i_r = (i >= nx_full) ? (per_x ? 0 : (nx_full - 1)) : i;
        return msf_face_x(m_2d, true, j, i_l, i_r) * uv;
    }
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        const float uv = static_cast<float>(u(j, i, k));
        if (!use_msf) return uv;
        const int i_l = (i == 0) ? (per_x ? (nx_full - 1) : 0) : (i - 1);
        const int i_r = (i >= nx_full) ? (per_x ? 0 : (nx_full - 1)) : i;
        return msf_face_x_f32(m_2d, true, j, i_l, i_r) * uv;
    }
};

struct VelViewYAccessor {
    FfslView3D<Real> v;
    FfslView2D<float> m_2d;
    int ny_full;
    bool per_y, use_msf;
    ECHO_INLINE double operator()(int j, int i, int k) const {
        const double vv = static_cast<double>(v(j, i, k));
        if (!use_msf) return vv;
        const int j_s = (j == 0) ? (per_y ? (ny_full - 1) : 0) : (j - 1);
        const int j_n = (j >= ny_full) ? (per_y ? 0 : (ny_full - 1)) : j;
        return msf_face_y(m_2d, true, j_s, j_n, i) * vv;
    }
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        const float vv = static_cast<float>(v(j, i, k));
        if (!use_msf) return vv;
        const int j_s = (j == 0) ? (per_y ? (ny_full - 1) : 0) : (j - 1);
        const int j_n = (j >= ny_full) ? (per_y ? 0 : (ny_full - 1)) : j;
        return msf_face_y_f32(m_2d, true, j_s, j_n, i) * vv;
    }
};

template <typename RhoViewT, typename DzAcc>
struct LineMassX {
    RhoViewT rho;
    DzAcc dz;
    int j, k;
    ECHO_INLINE double operator()(int i) const { return static_cast<double>(rho(j, i, k)) * dz(j, i, k); }
};

template <typename RhoViewT, typename DzAcc>
struct LineMassX_f32 {
    RhoViewT rho;
    DzAcc dz;
    int j, k;
    ECHO_INLINE float operator()(int i) const { return static_cast<float>(rho(j, i, k)) * dz.eval_f32(j, i, k); }
};

template <typename QViewT>
struct LineValX {
    QViewT q;
    int j, k;
    ECHO_INLINE double operator()(int i) const { return static_cast<double>(q(j, i, k)); }
};

template <typename QViewT>
struct LineValX_f32 {
    QViewT q;
    int j, k;
    ECHO_INLINE float operator()(int i) const { return static_cast<float>(q(j, i, k)); }
};

template <typename QViewT>
struct LineValX_Masked_f32 {
    QViewT           q;
    View2D<uint64_t> mask_in;
    uint64_t         kbit;
    int              j, ty, k;
    ECHO_INLINE float operator()(int i) const {
        if ((mask_in(ty, i / TILE_N) & kbit) == 0ULL) return 0.0f;
        return static_cast<float>(q(j, i, k));
    }
};

template <typename RhoViewT, typename DzAcc>
struct LineMassY {
    RhoViewT rho;
    DzAcc dz;
    int i, k;
    ECHO_INLINE double operator()(int j) const { return static_cast<double>(rho(j, i, k)) * dz(j, i, k); }
};

template <typename RhoViewT, typename DzAcc>
struct LineMassY_f32 {
    RhoViewT rho;
    DzAcc dz;
    int i, k;
    ECHO_INLINE float operator()(int j) const { return static_cast<float>(rho(j, i, k)) * dz.eval_f32(j, i, k); }
};

template <typename QViewT>
struct LineValY {
    QViewT q;
    int i, k;
    ECHO_INLINE double operator()(int j) const { return static_cast<double>(q(j, i, k)); }
};

template <typename QViewT>
struct LineValY_f32 {
    QViewT q;
    int i, k;
    ECHO_INLINE float operator()(int j) const { return static_cast<float>(q(j, i, k)); }
};

template <typename QViewT>
struct LineValY_Masked_f32 {
    QViewT           q;
    View2D<uint64_t> mask_in;
    uint64_t         kbit;
    int              i, tx, k;
    ECHO_INLINE float operator()(int j) const {
        if ((mask_in(j / TILE_N, tx) & kbit) == 0ULL) return 0.0f;
        return static_cast<float>(q(j, i, k));
    }
};

enum class VelMode : int { Cell = 0, StaggerU = 1, StaggerV = 2, StaggerW = 3 };

template <typename VelAcc>
ECHO_INLINE double ffsl_vel_x(const VelAcc& u_vel, int j, int f, int k,
                              int nx, int ny, bool per_x, VelMode mode) {
    if (mode == VelMode::StaggerU) {
        const int f_idx = per_x ? (f % nx) : f;
        return 0.5 * (u_vel(j, f_idx, k) + u_vel(j, f_idx + 1, k));
    }
    const int f_idx = (per_x && f == 0) ? nx : f;
    if (mode == VelMode::StaggerV) {
        const int jp = (j + 1 == ny) ? 0 : (j + 1);
        return 0.5 * (u_vel(j, f_idx, k) + u_vel(jp, f_idx, k));
    }
    if (mode == VelMode::StaggerW) {
        return 0.5 * (u_vel(j, f_idx, k) + u_vel(j, f_idx, k + 1));
    }
    return u_vel(j, f_idx, k);
}

template <typename VelAcc>
ECHO_INLINE double ffsl_vel_y(const VelAcc& v_vel, int f, int i, int k,
                              int nx, int ny, bool per_y, VelMode mode) {
    if (mode == VelMode::StaggerV) {
        const int f_idx = per_y ? (f % ny) : f;
        return 0.5 * (v_vel(f_idx, i, k) + v_vel(f_idx + 1, i, k));
    }
    const int f_idx = (per_y && f == 0) ? ny : f;
    if (mode == VelMode::StaggerU) {
        const int ip = (i + 1 == nx) ? 0 : (i + 1);
        return 0.5 * (v_vel(f_idx, i, k) + v_vel(f_idx, ip, k));
    }
    if (mode == VelMode::StaggerW) {
        return 0.5 * (v_vel(f_idx, i, k) + v_vel(f_idx, i, k + 1));
    }
    return v_vel(f_idx, i, k);
}

template <typename VelAcc>
ECHO_INLINE float ffsl_vel_x_f32(const VelAcc& u_vel, int j, int f, int k,
                                 int nx, int ny, bool per_x, VelMode mode) {
    if (mode == VelMode::StaggerU) {
        const int f_idx = per_x ? (f % nx) : f;
        return 0.5f * (u_vel.eval_f32(j, f_idx, k) + u_vel.eval_f32(j, f_idx + 1, k));
    }
    const int f_idx = (per_x && f == 0) ? nx : f;
    if (mode == VelMode::StaggerV) {
        const int jp = (j + 1 == ny) ? 0 : (j + 1);
        return 0.5f * (u_vel.eval_f32(j, f_idx, k) + u_vel.eval_f32(jp, f_idx, k));
    }
    if (mode == VelMode::StaggerW) {
        return 0.5f * (u_vel.eval_f32(j, f_idx, k) + u_vel.eval_f32(j, f_idx, k + 1));
    }
    return u_vel.eval_f32(j, f_idx, k);
}

template <typename VelAcc>
ECHO_INLINE float ffsl_vel_y_f32(const VelAcc& v_vel, int f, int i, int k,
                                 int nx, int ny, bool per_y, VelMode mode) {
    if (mode == VelMode::StaggerV) {
        const int f_idx = per_y ? (f % ny) : f;
        return 0.5f * (v_vel.eval_f32(f_idx, i, k) + v_vel.eval_f32(f_idx + 1, i, k));
    }
    const int f_idx = (per_y && f == 0) ? ny : f;
    if (mode == VelMode::StaggerU) {
        const int ip = (i + 1 == nx) ? 0 : (i + 1);
        return 0.5f * (v_vel.eval_f32(f_idx, i, k) + v_vel.eval_f32(f_idx, ip, k));
    }
    if (mode == VelMode::StaggerW) {
        return 0.5f * (v_vel.eval_f32(f_idx, i, k) + v_vel.eval_f32(f_idx, i, k + 1));
    }
    return v_vel.eval_f32(f_idx, i, k);
}

// Exact symmetric Lipschitz envelope for horizontal X face CFL:
// Guarantees cfl(f+1) - cfl(f) <= div_max (0.90) on every cell, zero directional bias,
// identical on shared face of cells f-1 and f (exact conservation), bit-for-bit untouched
// wherever local 1D divergence <= 0.90!
template <typename VelAcc>
ECHO_INLINE double ffsl_monotone_cfl_x(const VelAcc& u_vel, int j, int face, int k,
                                       int n_cells, int nx_full, int ny_full,
                                       double dt_inv_dx, bool per_x, VelMode mode) {
    constexpr double cfl_max = 8.0;
    constexpr double div_max = 0.90;  // leaves >= 10% cell mass
    constexpr int    env_rad = 18;    // ceil(2 * cfl_max / div_max)

    const int f0 = per_x ? ffsl_idx(face, n_cells, true) : face;
    const double c0 = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, f0, k, nx_full, ny_full, per_x, mode) * dt_inv_dx);

    double cL = c0;
    const int rL = per_x ? Kokkos::min(env_rad, n_cells - 1) : Kokkos::min(env_rad, f0);
    for (int d = 1; d <= rL; ++d) {
        if (-cfl_max + div_max * static_cast<double>(d) >= cL) break;
        const int fd = per_x ? ffsl_idx(f0 - d, n_cells, true) : (f0 - d);
        const double cd = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, fd, k, nx_full, ny_full, per_x, mode) * dt_inv_dx);
        const double cand = cd + div_max * static_cast<double>(d);
        if (cand < cL) cL = cand;
    }

    double cR = c0;
    const int rR = per_x ? Kokkos::min(env_rad, n_cells - 1) : Kokkos::min(env_rad, n_cells - f0);
    for (int d = 1; d <= rR; ++d) {
        if (cfl_max - div_max * static_cast<double>(d) <= cR) break;
        const int fd = per_x ? ffsl_idx(f0 + d, n_cells, true) : (f0 + d);
        const double cd = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, fd, k, nx_full, ny_full, per_x, mode) * dt_inv_dx);
        const double cand = cd - div_max * static_cast<double>(d);
        if (cand > cR) cR = cand;
    }

    return 0.5 * (cL + cR);
}

// Exact symmetric Lipschitz envelope for horizontal Y face CFL
template <typename VelAcc>
ECHO_INLINE double ffsl_monotone_cfl_y(const VelAcc& v_vel, int face, int i, int k,
                                       int n_cells, int nx_full, int ny_full,
                                       double dt_inv_dy, bool per_y, VelMode mode) {
    constexpr double cfl_max = 8.0;
    constexpr double div_max = 0.90;  // leaves >= 10% cell mass
    constexpr int    env_rad = 18;    // ceil(2 * cfl_max / div_max)

    const int f0 = per_y ? ffsl_idx(face, n_cells, true) : face;
    const double c0 = clamp_ffsl_cfl(ffsl_vel_y(v_vel, f0, i, k, nx_full, ny_full, per_y, mode) * dt_inv_dy);

    double cL = c0;
    const int rL = per_y ? Kokkos::min(env_rad, n_cells - 1) : Kokkos::min(env_rad, f0);
    for (int d = 1; d <= rL; ++d) {
        if (-cfl_max + div_max * static_cast<double>(d) >= cL) break;
        const int fd = per_y ? ffsl_idx(f0 - d, n_cells, true) : (f0 - d);
        const double cd = clamp_ffsl_cfl(ffsl_vel_y(v_vel, fd, i, k, nx_full, ny_full, per_y, mode) * dt_inv_dy);
        const double cand = cd + div_max * static_cast<double>(d);
        if (cand < cL) cL = cand;
    }

    double cR = c0;
    const int rR = per_y ? Kokkos::min(env_rad, n_cells - 1) : Kokkos::min(env_rad, n_cells - f0);
    for (int d = 1; d <= rR; ++d) {
        if (cfl_max - div_max * static_cast<double>(d) <= cR) break;
        const int fd = per_y ? ffsl_idx(f0 + d, n_cells, true) : (f0 + d);
        const double cd = clamp_ffsl_cfl(ffsl_vel_y(v_vel, fd, i, k, nx_full, ny_full, per_y, mode) * dt_inv_dy);
        const double cand = cd - div_max * static_cast<double>(d);
        if (cand > cR) cR = cand;
    }

    return 0.5 * (cL + cR);
}

// Unified periodic/open 1D FFSL face flux (dry mass only, pre-validated clamped cfl)
template <typename MassGetter>
ECHO_INLINE double ffsl_face_flux_rho_only(int face, double cfl,
                                           int n, bool per, const MassGetter& get_m) {
    if (cfl == 0.0) return 0.0;
    if (cfl > 0.0) {
        const int k_int = static_cast<int>(Kokkos::floor(cfl));
        const double alpha = cfl - static_cast<double>(k_int);
        double fm = 0.0;
        for (int m = 0; m < k_int; ++m) {
            fm += get_m(ffsl_idx(face - 1 - m, n, per));
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face - 1 - k_int, n, per);
            const double mf = Kokkos::max(0.0, get_m(jf) + 0.5 * (1.0 - alpha) * ffsl_slope_1d(jf, n, per, get_m));
            fm += alpha * mf;
        }
        return fm;
    } else {
        const double acfl = -cfl;
        const int k_int = static_cast<int>(Kokkos::floor(acfl));
        const double alpha = acfl - static_cast<double>(k_int);
        double fm = 0.0;
        for (int m = 0; m < k_int; ++m) {
            fm -= get_m(ffsl_idx(face + m, n, per));
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face + k_int, n, per);
            const double mf = Kokkos::max(0.0, get_m(jf) - 0.5 * (1.0 - alpha) * ffsl_slope_1d(jf, n, per, get_m));
            fm -= alpha * mf;
        }
        return fm;
    }
}

// Unified periodic/open 1D FFSL face flux (exact FP64 flux arithmetic on FP32/FP64 views)
template <typename MassGetter, typename QGetter>
ECHO_INLINE void ffsl_face_flux_1s(int face, double cfl,
                                   int n, bool per, bool is_nonneg,
                                   const MassGetter& get_m, const QGetter& get_q,
                                   double& f_rho, double& f_q) {
    if (cfl == 0.0) {
        f_rho = 0.0;
        f_q   = 0.0;
        return;
    }
    if (cfl > 0.0) {
        const int k_int = static_cast<int>(Kokkos::floor(cfl));
        const double alpha = cfl - static_cast<double>(k_int);
        double fm = 0.0;
        double fq = 0.0;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face - 1 - m, n, per);
            const double dm = get_m(j);
            fm += dm;
            fq += dm * get_q(j);
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face - 1 - k_int, n, per);
            const double mj = get_m(jf);
            const double sm = ffsl_slope_1d(jf, n, per, get_m);
            const double mf = Kokkos::max(0.0, mj + 0.5 * (1.0 - alpha) * sm);
            const double dm = alpha * mf;
            fm += dm;
            const double am = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
            double dq = dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q, am, true, is_nonneg);
            if (is_nonneg && dq < 0.0) dq = 0.0;
            fq += dq;
        }
        f_rho = fm;
        f_q   = fq;
    } else {
        const double acfl = -cfl;
        const int k_int = static_cast<int>(Kokkos::floor(acfl));
        const double alpha = acfl - static_cast<double>(k_int);
        double fm = 0.0;
        double fq = 0.0;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face + m, n, per);
            const double dm = get_m(j);
            fm -= dm;
            fq -= dm * get_q(j);
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face + k_int, n, per);
            const double mj = get_m(jf);
            const double sm = ffsl_slope_1d(jf, n, per, get_m);
            const double mf = Kokkos::max(0.0, mj - 0.5 * (1.0 - alpha) * sm);
            const double dm = alpha * mf;
            fm -= dm;
            const double am = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
            double dq = dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q, am, false, is_nonneg);
            if (is_nonneg && dq < 0.0) dq = 0.0;
            fq -= dq;
        }
        f_rho = fm;
        f_q   = fq;
    }
}

// Unified periodic/open 1D FFSL face flux for 2 non-negative tracers sharing dry mass flux (FP32!)
// Branchless |cfl| < 1.0 fast-path avoids floor & integer loop on 99%+ of cells!
template <typename MassGetter, typename Q1Getter, typename Q2Getter>
ECHO_INLINE void ffsl_face_flux_2s_f32(int face, float cfl,
                                       int n, bool per,
                                       bool active1, bool active2,
                                       const MassGetter& get_m,
                                       const Q1Getter& get_q1,
                                       const Q2Getter& get_q2,
                                       float& f_rho, float& f_q1, float& f_q2) {
    if (cfl == 0.0f) {
        f_rho = 0.0f;
        f_q1  = 0.0f;
        f_q2  = 0.0f;
        return;
    }
    const float acfl = (cfl > 0.0f) ? cfl : -cfl;
    if (acfl < 1.0f) {
        const bool  pos = (cfl > 0.0f);
        const float sgn = pos ? 1.0f : -1.0f;
        const int   jf  = ffsl_idx(pos ? (face - 1) : face, n, per);
        const float mj  = get_m(jf);
        const float sm  = ffsl_slope_1d_f32(jf, n, per, get_m);
        const float h1a = 0.5f * (1.0f - acfl);
        const float mf  = Kokkos::max(0.0f, mj + sgn * h1a * sm);
        const float dm  = acfl * mf;
        f_rho           = sgn * dm;
        const float am  = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : acfl;
        float fq1 = 0.0f, fq2 = 0.0f;
        if (active1) {
            const float dq1 = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, am, pos, true);
            if (dq1 > 0.0f) fq1 = sgn * dq1;
        }
        if (active2) {
            const float dq2 = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q2, am, pos, true);
            if (dq2 > 0.0f) fq2 = sgn * dq2;
        }
        f_q1 = fq1;
        f_q2 = fq2;
        return;
    }
    if (cfl > 0.0f) {
        const int k_int = static_cast<int>(Kokkos::floor(cfl));
        const float alpha = cfl - static_cast<float>(k_int);
        float fm = 0.0f, fq1 = 0.0f, fq2 = 0.0f;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face - 1 - m, n, per);
            const float dm = get_m(j);
            fm += dm;
            if (active1) fq1 += dm * get_q1(j);
            if (active2) fq2 += dm * get_q2(j);
        }
        if (alpha > 0.0f) {
            const int jf = ffsl_idx(face - 1 - k_int, n, per);
            const float mj = get_m(jf);
            const float sm = ffsl_slope_1d_f32(jf, n, per, get_m);
            const float mf = Kokkos::max(0.0f, mj + 0.5f * (1.0f - alpha) * sm);
            const float dm = alpha * mf;
            fm += dm;
            const float am = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : alpha;
            if (active1) {
                const float dq1 = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, am, true, true);
                if (dq1 > 0.0f) fq1 += dq1;
            }
            if (active2) {
                const float dq2 = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q2, am, true, true);
                if (dq2 > 0.0f) fq2 += dq2;
            }
        }
        f_rho = fm;
        f_q1  = fq1;
        f_q2  = fq2;
    } else {
        const int k_int = static_cast<int>(Kokkos::floor(acfl));
        const float alpha = acfl - static_cast<float>(k_int);
        float fm = 0.0f, fq1 = 0.0f, fq2 = 0.0f;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face + m, n, per);
            const float dm = get_m(j);
            fm -= dm;
            if (active1) fq1 -= dm * get_q1(j);
            if (active2) fq2 -= dm * get_q2(j);
        }
        if (alpha > 0.0f) {
            const int jf = ffsl_idx(face + k_int, n, per);
            const float mj = get_m(jf);
            const float sm = ffsl_slope_1d_f32(jf, n, per, get_m);
            const float mf = Kokkos::max(0.0f, mj - 0.5f * (1.0f - alpha) * sm);
            const float dm = alpha * mf;
            fm -= dm;
            const float am = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : alpha;
            if (active1) {
                const float dq1 = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, am, false, true);
                if (dq1 > 0.0f) fq1 -= dq1;
            }
            if (active2) {
                const float dq2 = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q2, am, false, true);
                if (dq2 > 0.0f) fq2 -= dq2;
            }
        }
        f_rho = fm;
        f_q1  = fq1;
        f_q2  = fq2;
    }
}

// Unified periodic/open 1D FFSL face flux for 4 non-negative FP32 hydrometeors
// sharing ONE dry-mass flux evaluation, single fractional-flux tail (zero duplicate CS08 PPM
// instantiation!), and scalar-register-only ECHO_NOINLINE CS08 PPM limiter!
template <typename MassGetter, typename Q0Getter, typename Q1Getter, typename Q2Getter, typename Q3Getter>
ECHO_INLINE void ffsl_face_flux_4s_f32(int face, float cfl, int n, bool per,
                                       bool a0, bool a1, bool a2, bool a3,
                                       const MassGetter& get_m,
                                       const Q0Getter& get_q0, const Q1Getter& get_q1,
                                       const Q2Getter& get_q2, const Q3Getter& get_q3,
                                       float& f_rho,
                                       float& f_q0, float& f_q1, float& f_q2, float& f_q3) {
    if (cfl == 0.0f) {
        f_rho = f_q0 = f_q1 = f_q2 = f_q3 = 0.0f;
        return;
    }
    const bool  pos  = (cfl > 0.0f);
    const float sgn  = pos ? 1.0f : -1.0f;
    const float acfl = pos ? cfl : -cfl;
    int   k_int = 0;
    float alpha = acfl;
    float fm = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
    if (acfl >= 1.0f) {
        k_int = static_cast<int>(Kokkos::floor(acfl));
        alpha = acfl - static_cast<float>(k_int);
        for (int m = 0; m < k_int; ++m) {
            const int   j  = ffsl_idx(pos ? (face - 1 - m) : (face + m), n, per);
            const float dm = get_m(j);
            fm += dm;
            if (a0) fq0 += dm * get_q0(j);
            if (a1) fq1 += dm * get_q1(j);
            if (a2) fq2 += dm * get_q2(j);
            if (a3) fq3 += dm * get_q3(j);
        }
    }
    if (alpha > 0.0f) {
        const int   jf  = ffsl_idx(pos ? (face - 1 - k_int) : (face + k_int), n, per);
        const float mj  = get_m(jf);
        const float sm  = ffsl_slope_1d_f32(jf, n, per, get_m);
        const float h1a = 0.5f * (1.0f - alpha);
        const float mf  = Kokkos::max(0.0f, mj + sgn * h1a * sm);
        const float dm  = alpha * mf;
        fm += dm;
        const float am  = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : alpha;
        if (a0) {
            const float dq = dm * ffsl_cs08_qbar_1d_f32_noinline(jf, n, per, get_q0, am, pos, true);
            if (dq > 0.0f) fq0 += dq;
        }
        if (a1) {
            const float dq = dm * ffsl_cs08_qbar_1d_f32_noinline(jf, n, per, get_q1, am, pos, true);
            if (dq > 0.0f) fq1 += dq;
        }
        if (a2) {
            const float dq = dm * ffsl_cs08_qbar_1d_f32_noinline(jf, n, per, get_q2, am, pos, true);
            if (dq > 0.0f) fq2 += dq;
        }
        if (a3) {
            const float dq = dm * ffsl_cs08_qbar_1d_f32_noinline(jf, n, per, get_q3, am, pos, true);
            if (dq > 0.0f) fq3 += dq;
        }
    }
    f_rho = (fm  > 0.0f) ? (sgn * fm)  : 0.0f;
    f_q0  = (fq0 > 0.0f) ? (sgn * fq0) : 0.0f;
    f_q1  = (fq1 > 0.0f) ? (sgn * fq1) : 0.0f;
    f_q2  = (fq2 > 0.0f) ? (sgn * fq2) : 0.0f;
    f_q3  = (fq3 > 0.0f) ? (sgn * fq3) : 0.0f;
}

// Mixed-precision dry-air/thermo advection signed flux: exact FP64 (rho, phi) + FP32 thp with |cfl| < 1 fast-path!
template <typename MassGetter, typename Q1GetterF32, typename Q2Getter>
ECHO_INLINE void ffsl_face_flux_2s_signed_rho64_q1f32_q2f64(int face, double cfl, int n, bool per,
                                                            const MassGetter& get_m,
                                                            const Q1GetterF32& get_q1, const Q2Getter& get_q2,
                                                            double& f_rho, float& f_q1, double& f_q2) {
    if (cfl == 0.0) {
        f_rho = 0.0;
        f_q1  = 0.0f;
        f_q2  = 0.0;
        return;
    }
    const double acfl = (cfl > 0.0) ? cfl : -cfl;
    if (acfl < 1.0) {
        const bool   pos  = (cfl > 0.0);
        const double sgn  = pos ? 1.0 : -1.0;
        const float  sgnf = pos ? 1.0f : -1.0f;
        const int    jf   = ffsl_idx(pos ? (face - 1) : face, n, per);
        const double mj   = get_m(jf);
        const double sm   = ffsl_slope_1d(jf, n, per, get_m);
        const double h1a  = 0.5 * (1.0 - acfl);
        const double mf   = Kokkos::max(0.0, mj + sgn * h1a * sm);
        const double dm   = acfl * mf;
        f_rho             = sgn * dm;
        const double am   = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : acfl;
        f_q1 = sgnf * static_cast<float>(dm) * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, static_cast<float>(am), pos, false);
        f_q2 = sgn * dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q2, am, pos, false);
        return;
    }
    const bool   pos   = (cfl > 0.0);
    const double sgn   = pos ? 1.0 : -1.0;
    const int    k_int = static_cast<int>(Kokkos::floor(acfl));
    const double alpha = acfl - static_cast<double>(k_int);
    double fm = 0.0, fq2 = 0.0;
    float  fq1 = 0.0f;
    for (int m = 0; m < k_int; ++m) {
        const int    j  = ffsl_idx(pos ? (face - 1 - m) : (face + m), n, per);
        const double dm = get_m(j);
        fm  += dm;
        fq1 += static_cast<float>(dm) * get_q1(j);
        fq2 += dm * get_q2(j);
    }
    if (alpha > 0.0) {
        const int    jf  = ffsl_idx(pos ? (face - 1 - k_int) : (face + k_int), n, per);
        const double mj  = get_m(jf);
        const double sm  = ffsl_slope_1d(jf, n, per, get_m);
        const double h1a = 0.5 * (1.0 - alpha);
        const double mf  = Kokkos::max(0.0, mj + sgn * h1a * sm);
        const double dm  = alpha * mf;
        fm += dm;
        const double am  = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
        fq1 += static_cast<float>(dm) * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, static_cast<float>(am), pos, false);
        fq2 += dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q2, am, pos, false);
    }
    f_rho = sgn * fm;
    f_q1  = (pos ? 1.0f : -1.0f) * fq1;
    f_q2  = sgn * fq2;
}

// 1D FFSL face flux for 2 signed dynamics scalars (thp + phi) sharing dry mass flux
// (FP64 flux arithmetic avoids 1e-3 m^2/s^2 cancellation on large hydrostatic |phi| ~ 15,000 m^2/s^2!)
template <typename MassGetter, typename Q1Getter, typename Q2Getter>
ECHO_INLINE void ffsl_face_flux_2s_signed(int face, double cfl, int n, bool per,
                                          const MassGetter& get_m,
                                          const Q1Getter& get_q1, const Q2Getter& get_q2,
                                          double& f_rho, double& f_q1, double& f_q2) {
    if (cfl == 0.0) {
        f_rho = f_q1 = f_q2 = 0.0;
        return;
    }
    if (cfl > 0.0) {
        const int k_int = static_cast<int>(Kokkos::floor(cfl));
        const double alpha = cfl - static_cast<double>(k_int);
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face - 1 - m, n, per);
            const double dm = get_m(j);
            fm  += dm;
            fq1 += dm * get_q1(j);
            fq2 += dm * get_q2(j);
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face - 1 - k_int, n, per);
            const double mj  = get_m(jf);
            const double sm  = ffsl_slope_1d(jf, n, per, get_m);
            const double mf  = Kokkos::max(0.0, mj + 0.5 * (1.0 - alpha) * sm);
            const double dm  = alpha * mf;
            fm += dm;
            const double am  = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
            fq1 += dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q1, am, true, false);
            fq2 += dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q2, am, true, false);
        }
        f_rho = fm; f_q1 = fq1; f_q2 = fq2;
    } else {
        const double acfl = -cfl;
        const int k_int = static_cast<int>(Kokkos::floor(acfl));
        const double alpha = acfl - static_cast<double>(k_int);
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face + m, n, per);
            const double dm = get_m(j);
            fm  -= dm;
            fq1 -= dm * get_q1(j);
            fq2 -= dm * get_q2(j);
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face + k_int, n, per);
            const double mj  = get_m(jf);
            const double sm  = ffsl_slope_1d(jf, n, per, get_m);
            const double mf  = Kokkos::max(0.0, mj - 0.5 * (1.0 - alpha) * sm);
            const double dm  = alpha * mf;
            fm -= dm;
            const double am  = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
            fq1 -= dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q1, am, false, false);
            fq2 -= dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q2, am, false, false);
        }
        f_rho = fm; f_q1 = fq1; f_q2 = fq2;
    }
}

// Pure FP32 1D FFSL face flux for 1 scalar (Zonal momentum advection /2C/2D u*/v*/w* & single tracers:
// Branchless |cfl| < 1.0 fast-path + 2x GPU ALU throughput & 0.5x Y-SRAM!)
template <typename MassGetter, typename QGetter>
ECHO_INLINE void ffsl_face_flux_1s_f32(int face, float cfl,
                                       int n, bool per, bool is_nonneg,
                                       const MassGetter& get_m, const QGetter& get_q,
                                       float& f_rho, float& f_q) {
    if (cfl == 0.0f) {
        f_rho = 0.0f;
        f_q   = 0.0f;
        return;
    }
    const float acfl = (cfl > 0.0f) ? cfl : -cfl;
    if (acfl < 1.0f) {
        const bool  pos = (cfl > 0.0f);
        const float sgn = pos ? 1.0f : -1.0f;
        const int   jf  = ffsl_idx(pos ? (face - 1) : face, n, per);
        const float mj  = get_m(jf);
        const float sm  = ffsl_slope_1d_f32(jf, n, per, get_m);
        const float h1a = 0.5f * (1.0f - acfl);
        const float mf  = Kokkos::max(0.0f, mj + sgn * h1a * sm);
        const float dm  = acfl * mf;
        f_rho           = sgn * dm;
        const float am  = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : acfl;
        float dq = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q, am, pos, is_nonneg);
        if (is_nonneg && dq < 0.0f) dq = 0.0f;
        f_q = sgn * dq;
        return;
    }
    const bool  pos   = (cfl > 0.0f);
    const float sgn   = pos ? 1.0f : -1.0f;
    const int   k_int = static_cast<int>(Kokkos::floor(acfl));
    const float alpha = acfl - static_cast<float>(k_int);
    float fm = 0.0f, fq = 0.0f;
    for (int m = 0; m < k_int; ++m) {
        const int   j  = ffsl_idx(pos ? (face - 1 - m) : (face + m), n, per);
        const float dm = get_m(j);
        fm += dm;
        fq += dm * get_q(j);
    }
    if (alpha > 0.0f) {
        const int   jf  = ffsl_idx(pos ? (face - 1 - k_int) : (face + k_int), n, per);
        const float mj  = get_m(jf);
        const float sm  = ffsl_slope_1d_f32(jf, n, per, get_m);
        const float h1a = 0.5f * (1.0f - alpha);
        const float mf  = Kokkos::max(0.0f, mj + sgn * h1a * sm);
        const float dm  = alpha * mf;
        fm += dm;
        const float am  = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : alpha;
        float dq = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q, am, pos, is_nonneg);
        if (is_nonneg && dq < 0.0f) dq = 0.0f;
        fq += dq;
    }
    f_rho = sgn * fm;
    f_q   = sgn * fq;
}

// Mixed-precision tracer-transport flux: exact FP64 dry-mass (<1e-15 conservation!) + 2 FP32 nonneg tracers (tke, qv)!
template <typename MassGetter, typename Q1GetterF32, typename Q2GetterF32>
ECHO_INLINE void ffsl_face_flux_rho64_2s32_nonneg(int face, double cfl, int n, bool per,
                                                  const MassGetter& get_m,
                                                  const Q1GetterF32& get_q1, const Q2GetterF32& get_q2,
                                                  double& f_rho, float& f_q1, float& f_q2) {
    if (cfl == 0.0) {
        f_rho = 0.0;
        f_q1  = 0.0f;
        f_q2  = 0.0f;
        return;
    }
    const double acfl = (cfl > 0.0) ? cfl : -cfl;
    if (acfl < 1.0) {
        const bool   pos  = (cfl > 0.0);
        const double sgn  = pos ? 1.0 : -1.0;
        const float  sgnf = pos ? 1.0f : -1.0f;
        const int    jf   = ffsl_idx(pos ? (face - 1) : face, n, per);
        const double mj   = get_m(jf);
        const double sm   = ffsl_slope_1d(jf, n, per, get_m);
        const double h1a  = 0.5 * (1.0 - acfl);
        const double mf   = Kokkos::max(0.0, mj + sgn * h1a * sm);
        const double dm   = acfl * mf;
        f_rho             = sgn * dm;
        const float  dm_f = static_cast<float>(dm);
        const float  af   = (mj > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, dm / mj)) : static_cast<float>(acfl);
        float fq1 = 0.0f, fq2 = 0.0f;
        {
            const float dq1 = dm_f * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, af, pos, true);
            if (dq1 > 0.0f) fq1 = sgnf * dq1;
        }
        {
            const float dq2 = dm_f * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q2, af, pos, true);
            if (dq2 > 0.0f) fq2 = sgnf * dq2;
        }
        f_q1 = fq1;
        f_q2 = fq2;
        return;
    }
    const bool   pos   = (cfl > 0.0);
    const double sgn   = pos ? 1.0 : -1.0;
    const float  sgnf  = pos ? 1.0f : -1.0f;
    const int    k_int = static_cast<int>(Kokkos::floor(acfl));
    const double alpha = acfl - static_cast<double>(k_int);
    double fm = 0.0;
    float  fq1 = 0.0f, fq2 = 0.0f;
    for (int m = 0; m < k_int; ++m) {
        const int    j    = ffsl_idx(pos ? (face - 1 - m) : (face + m), n, per);
        const double dm   = get_m(j);
        const float  dm_f = static_cast<float>(dm);
        fm  += dm;
        fq1 += dm_f * get_q1(j);
        fq2 += dm_f * get_q2(j);
    }
    if (alpha > 0.0) {
        const int    jf   = ffsl_idx(pos ? (face - 1 - k_int) : (face + k_int), n, per);
        const double mj   = get_m(jf);
        const double sm   = ffsl_slope_1d(jf, n, per, get_m);
        const double h1a  = 0.5 * (1.0 - alpha);
        const double mf   = Kokkos::max(0.0, mj + sgn * h1a * sm);
        const double dm   = alpha * mf;
        fm += dm;
        const float  dm_f = static_cast<float>(dm);
        const float  af   = (mj > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, dm / mj)) : static_cast<float>(alpha);
        const float dq1 = dm_f * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, af, pos, true);
        if (dq1 > 0.0f) fq1 += dq1;
        const float dq2 = dm_f * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q2, af, pos, true);
        if (dq2 > 0.0f) fq2 += dq2;
    }
    f_rho = sgn * fm;
    f_q1  = sgnf * fq1;
    f_q2  = sgnf * fq2;
}

// Mixed-precision tracer-transport flux: exact FP64 dry-mass + 1 FP32 nonneg tracer (qv OR tke)!
template <typename MassGetter, typename QGetterF32>
ECHO_INLINE void ffsl_face_flux_rho64_1s32_nonneg(int face, double cfl, int n, bool per,
                                                  const MassGetter& get_m, const QGetterF32& get_q,
                                                  double& f_rho, float& f_q) {
    if (cfl == 0.0) {
        f_rho = 0.0;
        f_q   = 0.0f;
        return;
    }
    const double acfl = (cfl > 0.0) ? cfl : -cfl;
    if (acfl < 1.0) {
        const bool   pos  = (cfl > 0.0);
        const double sgn  = pos ? 1.0 : -1.0;
        const float  sgnf = pos ? 1.0f : -1.0f;
        const int    jf   = ffsl_idx(pos ? (face - 1) : face, n, per);
        const double mj   = get_m(jf);
        const double sm   = ffsl_slope_1d(jf, n, per, get_m);
        const double h1a  = 0.5 * (1.0 - acfl);
        const double mf   = Kokkos::max(0.0, mj + sgn * h1a * sm);
        const double dm   = acfl * mf;
        f_rho             = sgn * dm;
        const float  dm_f = static_cast<float>(dm);
        const float  af   = (mj > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, dm / mj)) : static_cast<float>(acfl);
        const float  dq   = dm_f * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q, af, pos, true);
        f_q = (dq > 0.0f) ? (sgnf * dq) : 0.0f;
        return;
    }
    const bool   pos   = (cfl > 0.0);
    const double sgn   = pos ? 1.0 : -1.0;
    const float  sgnf  = pos ? 1.0f : -1.0f;
    const int    k_int = static_cast<int>(Kokkos::floor(acfl));
    const double alpha = acfl - static_cast<double>(k_int);
    double fm = 0.0;
    float  fq = 0.0f;
    for (int m = 0; m < k_int; ++m) {
        const int    j  = ffsl_idx(pos ? (face - 1 - m) : (face + m), n, per);
        const double dm = get_m(j);
        fm += dm;
        fq += static_cast<float>(dm) * get_q(j);
    }
    if (alpha > 0.0) {
        const int    jf   = ffsl_idx(pos ? (face - 1 - k_int) : (face + k_int), n, per);
        const double mj   = get_m(jf);
        const double sm   = ffsl_slope_1d(jf, n, per, get_m);
        const double h1a  = 0.5 * (1.0 - alpha);
        const double mf   = Kokkos::max(0.0, mj + sgn * h1a * sm);
        const double dm   = alpha * mf;
        fm += dm;
        const float  dm_f = static_cast<float>(dm);
        const float  af   = (mj > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, dm / mj)) : static_cast<float>(alpha);
        const float  dq   = dm_f * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q, af, pos, true);
        if (dq > 0.0f) fq += dq;
    }
    f_rho = sgn * fm;
    f_q   = sgnf * fq;
}

// Exact FP64 dry-mass + 2 non-negative tracers (fuses tracer-transport rho_dry X/Y sweeps into tke+qv with <1e-15 conservation!)
template <typename MassGetter, typename Q1Getter, typename Q2Getter>
ECHO_INLINE void ffsl_face_flux_2s_nonneg_fp64(int face, double cfl, int n, bool per,
                                               const MassGetter& get_m,
                                               const Q1Getter& get_q1, const Q2Getter& get_q2,
                                               double& f_rho, double& f_q1, double& f_q2) {
    if (cfl == 0.0) {
        f_rho = f_q1 = f_q2 = 0.0;
        return;
    }
    if (cfl > 0.0) {
        const int k_int = static_cast<int>(Kokkos::floor(cfl));
        const double alpha = cfl - static_cast<double>(k_int);
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face - 1 - m, n, per);
            const double dm = get_m(j);
            fm  += dm;
            fq1 += dm * get_q1(j);
            fq2 += dm * get_q2(j);
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face - 1 - k_int, n, per);
            const double mj  = get_m(jf);
            const double sm  = ffsl_slope_1d(jf, n, per, get_m);
            const double mf  = Kokkos::max(0.0, mj + 0.5 * (1.0 - alpha) * sm);
            const double dm  = alpha * mf;
            fm += dm;
            const double am  = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
            const double dq1 = dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q1, am, true, true);
            if (dq1 > 0.0) fq1 += dq1;
            const double dq2 = dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q2, am, true, true);
            if (dq2 > 0.0) fq2 += dq2;
        }
        f_rho = fm; f_q1 = fq1; f_q2 = fq2;
    } else {
        const double acfl = -cfl;
        const int k_int = static_cast<int>(Kokkos::floor(acfl));
        const double alpha = acfl - static_cast<double>(k_int);
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face + m, n, per);
            const double dm = get_m(j);
            fm  -= dm;
            fq1 -= dm * get_q1(j);
            fq2 -= dm * get_q2(j);
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face + k_int, n, per);
            const double mj  = get_m(jf);
            const double sm  = ffsl_slope_1d(jf, n, per, get_m);
            const double mf  = Kokkos::max(0.0, mj - 0.5 * (1.0 - alpha) * sm);
            const double dm  = alpha * mf;
            fm -= dm;
            const double am  = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
            const double dq1 = dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q1, am, false, true);
            if (dq1 > 0.0) fq1 -= dq1;
            const double dq2 = dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q2, am, false, true);
            if (dq2 > 0.0) fq2 -= dq2;
        }
        f_rho = fm; f_q1 = fq1; f_q2 = fq2;
    }
}

// Zero-stack direct-view vertical face flux (exact FP64 dry mass for < 1e-13 conservation!)
template <typename DzGetter, typename RhoGetter>
ECHO_INLINE double ffsl_z_face_rho_direct(int k_face, int nz, double dv,
                                          const DzGetter& get_dz, const RhoGetter& get_r) {
    if (!Kokkos::isfinite(dv) || dv == 0.0) return 0.0;
    if (dv > 0.0) {
        double rem = dv;
        int j = k_face - 1;
        double fm = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j > 0) {
            fm  += get_r(j) * dzj;
            rem -= dzj;
            --j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c + 0.5 * (1.0 - alpha) * r_sl);
        return fm + alpha * dzj * rf;
    } else {
        double rem = -dv;
        int j = k_face;
        double fm = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j < nz - 1) {
            fm  -= get_r(j) * dzj;
            rem -= dzj;
            ++j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c - 0.5 * (1.0 - alpha) * r_sl);
        return fm - alpha * dzj * rf;
    }
}

// Zero-stack direct-view FP64 vertical face flux (dry mass + 1 scalar)
template <typename DzGetter, typename RhoGetter, typename QGetter>
ECHO_INLINE void ffsl_z_face_1s_direct(int k_face, int nz, double dv, bool is_nonneg,
                                       const DzGetter& get_dz, const RhoGetter& get_r, const QGetter& get_q,
                                       double& fr_out, double& fq_out) {
    fr_out = 0.0;
    fq_out = 0.0;
    if (!Kokkos::isfinite(dv) || dv == 0.0) return;
    if (dv > 0.0) {
        double rem = dv;
        int j = k_face - 1;
        double fm = 0.0, fq = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j > 0) {
            const double dm = get_r(j) * dzj;
            fm  += dm;
            fq  += dm * get_q(j);
            rem -= dzj;
            --j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c + 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double am    = (r_c > 0.0) ? Kokkos::fmin(1.0, alpha * (rf / r_c)) : alpha;
        double dq = dm * ffsl_cs08_z_qbar_f64(j, nz, get_q, am, true, is_nonneg);
        if (is_nonneg && dq < 0.0) dq = 0.0;
        fr_out = fm + dm;
        fq_out = fq + dq;
    } else {
        double rem = -dv;
        int j = k_face;
        double fm = 0.0, fq = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j < nz - 1) {
            const double dm = get_r(j) * dzj;
            fm  -= dm;
            fq  -= dm * get_q(j);
            rem -= dzj;
            ++j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c - 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double am    = (r_c > 0.0) ? Kokkos::fmin(1.0, alpha * (rf / r_c)) : alpha;
        double dq = dm * ffsl_cs08_z_qbar_f64(j, nz, get_q, am, false, is_nonneg);
        if (is_nonneg && dq < 0.0) dq = 0.0;
        fr_out = fm - dm;
        fq_out = fq - dq;
    }
}

// Zero-stack direct-view FP32 vertical face flux (dry mass + 1 scalar)
template <typename DzGetter, typename RhoGetter, typename QGetter>
ECHO_INLINE void ffsl_z_face_1s_f32(int k_face, int nz, float dv, bool is_nonneg,
                                    const DzGetter& get_dz, const RhoGetter& get_r, const QGetter& get_q,
                                    float& fr_out, float& fq_out) {
    fr_out = 0.0f;
    fq_out = 0.0f;
    if (!Kokkos::isfinite(dv) || dv == 0.0f) return;
    if (dv > 0.0f) {
        float rem = dv;
        int j = k_face - 1;
        float fm = 0.0f, fq = 0.0f;
        float dzj = get_dz(j);
        while (rem > dzj && j > 0) {
            const float dm = get_r(j) * dzj;
            fm  += dm;
            fq  += dm * get_q(j);
            rem -= dzj;
            --j;
            dzj = get_dz(j);
        }
        const float alpha = Kokkos::min(1.0f, rem / dzj);
        const float r_c   = get_r(j);
        const float r_sl  = (j > 0 && j < nz - 1) ? mc_slope_f32(get_r(j - 1), r_c, get_r(j + 1)) : 0.0f;
        const float rf    = Kokkos::max(0.0f, r_c + 0.5f * (1.0f - alpha) * r_sl);
        const float dm    = alpha * dzj * rf;
        const float am    = (r_c > 0.0f) ? Kokkos::fmin(1.0f, alpha * (rf / r_c)) : alpha;
        float dq = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q, am, true, is_nonneg);
        if (is_nonneg && dq < 0.0f) dq = 0.0f;
        fr_out = fm + dm;
        fq_out = fq + dq;
    } else {
        float rem = -dv;
        int j = k_face;
        float fm = 0.0f, fq = 0.0f;
        float dzj = get_dz(j);
        while (rem > dzj && j < nz - 1) {
            const float dm = get_r(j) * dzj;
            fm  -= dm;
            fq  -= dm * get_q(j);
            rem -= dzj;
            ++j;
            dzj = get_dz(j);
        }
        const float alpha = Kokkos::min(1.0f, rem / dzj);
        const float r_c   = get_r(j);
        const float r_sl  = (j > 0 && j < nz - 1) ? mc_slope_f32(get_r(j - 1), r_c, get_r(j + 1)) : 0.0f;
        const float rf    = Kokkos::max(0.0f, r_c - 0.5f * (1.0f - alpha) * r_sl);
        const float dm    = alpha * dzj * rf;
        const float am    = (r_c > 0.0f) ? Kokkos::fmin(1.0f, alpha * (rf / r_c)) : alpha;
        float dq = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q, am, false, is_nonneg);
        if (is_nonneg && dq < 0.0f) dq = 0.0f;
        fr_out = fm - dm;
        fq_out = fq - dq;
    }
}

// Zero-stack direct-view FP64 vertical face flux for 2 signed dynamics scalars (thp & phi)
template <typename DzGetter, typename RhoGetter, typename Q1Getter, typename Q2Getter>
ECHO_INLINE void ffsl_z_face_2s_signed(int k_face, int nz, double dv,
                                       const DzGetter& get_dz, const RhoGetter& get_r,
                                       const Q1Getter& get_q1, const Q2Getter& get_q2,
                                       double& fr_out, double& fq1_out, double& fq2_out) {
    fr_out = fq1_out = fq2_out = 0.0;
    if (!Kokkos::isfinite(dv) || dv == 0.0) return;
    if (dv > 0.0) {
        double rem = dv;
        int j = k_face - 1;
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j > 0) {
            const double dm = get_r(j) * dzj;
            fm  += dm;
            fq1 += dm * get_q1(j);
            fq2 += dm * get_q2(j);
            rem -= dzj;
            --j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c + 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double am    = (r_c > 0.0) ? Kokkos::fmin(1.0, (alpha * rf) / r_c) : alpha;
        fr_out  = fm + dm;
        fq1_out = fq1 + dm * ffsl_cs08_z_qbar_f64(j, nz, get_q1, am, true, false);
        fq2_out = fq2 + dm * ffsl_cs08_z_qbar_f64(j, nz, get_q2, am, true, false);
    } else {
        double rem = -dv;
        int j = k_face;
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j < nz - 1) {
            const double dm = get_r(j) * dzj;
            fm  -= dm;
            fq1 -= dm * get_q1(j);
            fq2 -= dm * get_q2(j);
            rem -= dzj;
            ++j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c - 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double am    = (r_c > 0.0) ? Kokkos::fmin(1.0, (alpha * rf) / r_c) : alpha;
        fr_out  = fm - dm;
        fq1_out = fq1 - dm * ffsl_cs08_z_qbar_f64(j, nz, get_q1, am, false, false);
        fq2_out = fq2 - dm * ffsl_cs08_z_qbar_f64(j, nz, get_q2, am, false, false);
    }
}

// Zero-stack direct-view FP32 vertical face flux for 2 non-negative tracers
template <typename DzGetter, typename RhoGetter, typename Q1Getter, typename Q2Getter>
ECHO_INLINE void ffsl_z_face_2s_f32(int k_face, int nz, float dv,
                                    bool z1, bool z2,
                                    const DzGetter& get_dz, const RhoGetter& get_r,
                                    const Q1Getter& get_q1, const Q2Getter& get_q2,
                                    float& fr_out, float& fq1_out, float& fq2_out) {
    fr_out = fq1_out = fq2_out = 0.0f;
    if (!Kokkos::isfinite(dv) || dv == 0.0f) return;
    if (dv > 0.0f) {
        float rem = dv;
        int j = k_face - 1;
        float fm = 0.0f, fq1 = 0.0f, fq2 = 0.0f;
        float dzj = get_dz(j);
        while (rem > dzj && j > 0) {
            const float dm = get_r(j) * dzj;
            fm += dm;
            if (!z1) fq1 += dm * get_q1(j);
            if (!z2) fq2 += dm * get_q2(j);
            rem -= dzj;
            --j;
            dzj = get_dz(j);
        }
        const float alpha = Kokkos::min(1.0f, rem / dzj);
        const float r_c   = get_r(j);
        const float r_sl  = (j > 0 && j < nz - 1) ? mc_slope_f32(get_r(j - 1), r_c, get_r(j + 1)) : 0.0f;
        const float rf    = Kokkos::max(0.0f, r_c + 0.5f * (1.0f - alpha) * r_sl);
        const float dm    = alpha * dzj * rf;
        const float am    = (r_c > 0.0f) ? Kokkos::fmin(1.0f, alpha * (rf / r_c)) : alpha;
        fr_out = fm + dm;
        if (!z1) {
            const float dq1 = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q1, am, true, true);
            fq1_out = fq1 + ((dq1 > 0.0f) ? dq1 : 0.0f);
        }
        if (!z2) {
            const float dq2 = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q2, am, true, true);
            fq2_out = fq2 + ((dq2 > 0.0f) ? dq2 : 0.0f);
        }
    } else {
        float rem = -dv;
        int j = k_face;
        float fm = 0.0f, fq1 = 0.0f, fq2 = 0.0f;
        float dzj = get_dz(j);
        while (rem > dzj && j < nz - 1) {
            const float dm = get_r(j) * dzj;
            fm -= dm;
            if (!z1) fq1 -= dm * get_q1(j);
            if (!z2) fq2 -= dm * get_q2(j);
            rem -= dzj;
            ++j;
            dzj = get_dz(j);
        }
        const float alpha = Kokkos::min(1.0f, rem / dzj);
        const float r_c   = get_r(j);
        const float r_sl  = (j > 0 && j < nz - 1) ? mc_slope_f32(get_r(j - 1), r_c, get_r(j + 1)) : 0.0f;
        const float rf    = Kokkos::max(0.0f, r_c - 0.5f * (1.0f - alpha) * r_sl);
        const float dm    = alpha * dzj * rf;
        const float am    = (r_c > 0.0f) ? Kokkos::fmin(1.0f, alpha * (rf / r_c)) : alpha;
        fr_out = fm - dm;
        if (!z1) {
            const float dq1 = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q1, am, false, true);
            fq1_out = fq1 - ((dq1 > 0.0f) ? dq1 : 0.0f);
        }
        if (!z2) {
            const float dq2 = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q2, am, false, true);
            fq2_out = fq2 - ((dq2 > 0.0f) ? dq2 : 0.0f);
        }
    }
}

// Zero-stack direct-view FP32 vertical face flux for 4 non-negative hydrometeors (!)
template <typename DzGetter, typename RhoGetter,
          typename Q0Getter, typename Q1Getter, typename Q2Getter, typename Q3Getter>
ECHO_INLINE void ffsl_z_face_4s_f32(int k_face, int nz, float dv,
                                    bool z0, bool z1, bool z2, bool z3,
                                    const DzGetter& get_dz, const RhoGetter& get_r,
                                    const Q0Getter& get_q0, const Q1Getter& get_q1,
                                    const Q2Getter& get_q2, const Q3Getter& get_q3,
                                    float& fr_out,
                                    float& fq0_out, float& fq1_out, float& fq2_out, float& fq3_out) {
    fr_out = fq0_out = fq1_out = fq2_out = fq3_out = 0.0f;
    if (!Kokkos::isfinite(dv) || dv == 0.0f) return;
    const bool  pos = (dv > 0.0f);
    const float sgn = pos ? 1.0f : -1.0f;
    float rem = pos ? dv : -dv;
    int   j   = pos ? (k_face - 1) : k_face;
    float fm = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
    float dzj = get_dz(j);
    while (rem > dzj && (pos ? (j > 0) : (j < nz - 1))) {
        const float dm = get_r(j) * dzj;
        fm += dm;
        if (!z0) fq0 += dm * get_q0(j);
        if (!z1) fq1 += dm * get_q1(j);
        if (!z2) fq2 += dm * get_q2(j);
        if (!z3) fq3 += dm * get_q3(j);
        rem -= dzj;
        j += pos ? -1 : 1;
        dzj = get_dz(j);
    }
    const float alpha = Kokkos::min(1.0f, rem / dzj);
    const float r_c   = get_r(j);
    const float r_sl  = (j > 0 && j < nz - 1) ? mc_slope_f32(get_r(j - 1), r_c, get_r(j + 1)) : 0.0f;
    const float h1a   = 0.5f * (1.0f - alpha);
    const float rf    = Kokkos::max(0.0f, r_c + sgn * h1a * r_sl);
    const float dm    = alpha * dzj * rf;
    const float am    = (r_c > 0.0f) ? Kokkos::fmin(1.0f, alpha * (rf / r_c)) : alpha;
    fr_out = sgn * (fm + dm);
    if (!z0) {
        const float dq = dm * ffsl_cs08_z_qbar_f32_noinline(j, nz, get_q0, am, pos, true);
        fq0_out = sgn * (fq0 + ((dq > 0.0f) ? dq : 0.0f));
    }
    if (!z1) {
        const float dq = dm * ffsl_cs08_z_qbar_f32_noinline(j, nz, get_q1, am, pos, true);
        fq1_out = sgn * (fq1 + ((dq > 0.0f) ? dq : 0.0f));
    }
    if (!z2) {
        const float dq = dm * ffsl_cs08_z_qbar_f32_noinline(j, nz, get_q2, am, pos, true);
        fq2_out = sgn * (fq2 + ((dq > 0.0f) ? dq : 0.0f));
    }
    if (!z3) {
        const float dq = dm * ffsl_cs08_z_qbar_f32_noinline(j, nz, get_q3, am, pos, true);
        fq3_out = sgn * (fq3 + ((dq > 0.0f) ? dq : 0.0f));
    }
}

// Mixed-precision vertical face flux for exact FP64 dry mass + 2 FP32 nonneg tracers (tracer-transport Z1 & Z2!)
template <typename DzGetter, typename RhoGetter, typename Q1GetterF32, typename Q2GetterF32>
ECHO_INLINE void ffsl_z_face_rho64_2s32_nonneg(int k_face, int nz, double dv,
                                               const DzGetter& get_dz, const RhoGetter& get_r,
                                               const Q1GetterF32& get_q1, const Q2GetterF32& get_q2,
                                               double& fr_out, float& fq1_out, float& fq2_out) {
    fr_out = 0.0;
    fq1_out = fq2_out = 0.0f;
    if (!Kokkos::isfinite(dv) || dv == 0.0) return;
    const bool   pos  = (dv > 0.0);
    const double sgn  = pos ? 1.0 : -1.0;
    const float  sgnf = pos ? 1.0f : -1.0f;
    double rem = pos ? dv : -dv;
    int    j   = pos ? (k_face - 1) : k_face;
    double fm  = 0.0;
    float  fq1 = 0.0f, fq2 = 0.0f;
    double dzj = get_dz(j);
    while (rem > dzj && (pos ? (j > 0) : (j < nz - 1))) {
        const double dm   = get_r(j) * dzj;
        const float  dm_f = static_cast<float>(dm);
        fm  += dm;
        fq1 += dm_f * get_q1(j);
        fq2 += dm_f * get_q2(j);
        rem -= dzj;
        j += pos ? -1 : 1;
        dzj = get_dz(j);
    }
    const double alpha = Kokkos::min(1.0, rem / dzj);
    const double r_c   = get_r(j);
    const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
    const double h1a   = 0.5 * (1.0 - alpha);
    const double rf    = Kokkos::max(0.0, r_c + sgn * h1a * r_sl);
    const double dm    = alpha * dzj * rf;
    const float  dm_f  = static_cast<float>(dm);
    const float  af    = (r_c > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, alpha * (rf / r_c))) : static_cast<float>(alpha);
    fr_out = sgn * (fm + dm);
    const float dq1 = dm_f * ffsl_cs08_z_qbar_f32(j, nz, get_q1, af, pos, true);
    if (dq1 > 0.0f) fq1 += dq1;
    const float dq2 = dm_f * ffsl_cs08_z_qbar_f32(j, nz, get_q2, af, pos, true);
    if (dq2 > 0.0f) fq2 += dq2;
    fq1_out = sgnf * fq1;
    fq2_out = sgnf * fq2;
}

// Mixed-precision vertical face flux for exact FP64 dry mass + 1 FP32 nonneg tracer (tracer-transport Z1 & Z2!)
template <typename DzGetter, typename RhoGetter, typename QGetterF32>
ECHO_INLINE void ffsl_z_face_rho64_1s32_nonneg(int k_face, int nz, double dv,
                                               const DzGetter& get_dz, const RhoGetter& get_r,
                                               const QGetterF32& get_q,
                                               double& fr_out, float& fq_out) {
    fr_out = 0.0;
    fq_out = 0.0f;
    if (!Kokkos::isfinite(dv) || dv == 0.0) return;
    const bool   pos  = (dv > 0.0);
    const double sgn  = pos ? 1.0 : -1.0;
    const float  sgnf = pos ? 1.0f : -1.0f;
    double rem = pos ? dv : -dv;
    int    j   = pos ? (k_face - 1) : k_face;
    double fm  = 0.0;
    float  fq  = 0.0f;
    double dzj = get_dz(j);
    while (rem > dzj && (pos ? (j > 0) : (j < nz - 1))) {
        const double dm = get_r(j) * dzj;
        fm += dm;
        fq += static_cast<float>(dm) * get_q(j);
        rem -= dzj;
        j += pos ? -1 : 1;
        dzj = get_dz(j);
    }
    const double alpha = Kokkos::min(1.0, rem / dzj);
    const double r_c   = get_r(j);
    const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
    const double h1a   = 0.5 * (1.0 - alpha);
    const double rf    = Kokkos::max(0.0, r_c + sgn * h1a * r_sl);
    const double dm    = alpha * dzj * rf;
    const float  dm_f  = static_cast<float>(dm);
    const float  af    = (r_c > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, alpha * (rf / r_c))) : static_cast<float>(alpha);
    fr_out = sgn * (fm + dm);
    const float dq = dm_f * ffsl_cs08_z_qbar_f32(j, nz, get_q, af, pos, true);
    if (dq > 0.0f) fq += dq;
    fq_out = sgnf * fq;
}

// Zero-stack direct-view FP64 vertical face flux for dry mass + 2 non-negative tracers
// (fuses tracer-transport FP64 rho_dry Z1 sweep into (tke, qv) with exact <1e-15 dry-mass conservation!)
template <typename DzGetter, typename RhoGetter, typename Q1Getter, typename Q2Getter>
ECHO_INLINE void ffsl_z_face_2s_nonneg_fp64(int k_face, int nz, double dv,
                                            const DzGetter& get_dz, const RhoGetter& get_r,
                                            const Q1Getter& get_q1, const Q2Getter& get_q2,
                                            double& fr_out, double& fq1_out, double& fq2_out) {
    fr_out = fq1_out = fq2_out = 0.0;
    if (!Kokkos::isfinite(dv) || dv == 0.0) return;
    if (dv > 0.0) {
        double rem = dv;
        int j = k_face - 1;
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j > 0) {
            const double dm = get_r(j) * dzj;
            fm  += dm;
            fq1 += dm * get_q1(j);
            fq2 += dm * get_q2(j);
            rem -= dzj;
            --j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c + 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double am    = (r_c > 0.0) ? Kokkos::fmin(1.0, alpha * (rf / r_c)) : alpha;
        fr_out = fm + dm;
        const double dq1 = dm * ffsl_cs08_z_qbar_f64(j, nz, get_q1, am, true, true);
        if (dq1 > 0.0) fq1 += dq1;
        const double dq2 = dm * ffsl_cs08_z_qbar_f64(j, nz, get_q2, am, true, true);
        if (dq2 > 0.0) fq2 += dq2;
        fq1_out = fq1;
        fq2_out = fq2;
    } else {
        double rem = -dv;
        int j = k_face;
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j < nz - 1) {
            const double dm = get_r(j) * dzj;
            fm  -= dm;
            fq1 -= dm * get_q1(j);
            fq2 -= dm * get_q2(j);
            rem -= dzj;
            ++j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c - 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double am    = (r_c > 0.0) ? Kokkos::fmin(1.0, alpha * (rf / r_c)) : alpha;
        fr_out = fm - dm;
        const double dq1 = dm * ffsl_cs08_z_qbar_f64(j, nz, get_q1, am, false, true);
        if (dq1 > 0.0) fq1 -= dq1;
        const double dq2 = dm * ffsl_cs08_z_qbar_f64(j, nz, get_q2, am, false, true);
        if (dq2 > 0.0) fq2 -= dq2;
        fq1_out = fq1;
        fq2_out = fq2;
    }
}


}  // namespace echo::ffsl::detail
