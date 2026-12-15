#pragma once

#include "core/types.hpp"

namespace echo::weno {

// Branchless 5th-order WENO-Z (Borges et al. 2008) reconstruction at face i + 1/2
// Stencil ordered upwind-to-downwind: (s0, s1, s2, s3, s4).
// Uses FP32-conditioned eps = 1e-7f to prevent underflow in smoothness ratios.
ECHO_INLINE Real weno5z_left(Real s0, Real s1, Real s2, Real s3, Real s4) {
    constexpr Real c0 = Real(0.1);
    constexpr Real c1 = Real(0.6);
    constexpr Real c2 = Real(0.3);
    constexpr Real c13_12 = Real(13.0 / 12.0);
    constexpr Real eps = Real(1.0e-7);

    // 3rd-order candidate polynomials
    Real p0 = Real(1.0 / 3.0) * s0 - Real(7.0 / 6.0) * s1 + Real(11.0 / 6.0) * s2;
    Real p1 = -Real(1.0 / 6.0) * s1 + Real(5.0 / 6.0) * s2 + Real(1.0 / 3.0) * s3;
    Real p2 = Real(1.0 / 3.0) * s2 + Real(5.0 / 6.0) * s3 - Real(1.0 / 6.0) * s4;

    // Smoothness indicators (Jiang & Shu 1996)
    Real d0a = s0 - Real(2.0) * s1 + s2;
    Real d0b = s0 - Real(4.0) * s1 + Real(3.0) * s2;
    Real b0 = c13_12 * d0a * d0a + Real(0.25) * d0b * d0b;

    Real d1a = s1 - Real(2.0) * s2 + s3;
    Real d1b = s1 - s3;
    Real b1 = c13_12 * d1a * d1a + Real(0.25) * d1b * d1b;

    Real d2a = s2 - Real(2.0) * s3 + s4;
    Real d2b = Real(3.0) * s2 - Real(4.0) * s3 + s4;
    Real b2 = c13_12 * d2a * d2a + Real(0.25) * d2b * d2b;

    // WENO-Z global smoothness indicator tau5 = |b0 - b2|
    Real tau5 = Kokkos::abs(b0 - b2);
    Real r0 = tau5 / (b0 + eps);
    Real r1 = tau5 / (b1 + eps);
    Real r2 = tau5 / (b2 + eps);

    Real a0 = c0 * (Real(1.0) + r0 * r0);
    Real a1 = c1 * (Real(1.0) + r1 * r1);
    Real a2 = c2 * (Real(1.0) + r2 * r2);

    Real inv_sum = Real(1.0) / (a0 + a1 + a2);
    return (a0 * p0 + a1 * p1 + a2 * p2) * inv_sum;
}

// Right-biased WENO5-Z reconstruction at i + 1/2 (symmetric mirror)
ECHO_INLINE Real weno5z_right(Real qm1, Real q0, Real qp1, Real qp2, Real qp3) {
    return weno5z_left(qp3, qp2, qp1, q0, qm1);
}

// Optimized branchless single-side WENO5-Z face value at i + 1/2:
// Selects the 5 upwind stencil registers FIRST, then executes weno5z_left ONCE (2x fewer FLOPs, bit-exact!).
ECHO_INLINE Real weno5z_face(Real vel_face,
                             Real qm2, Real qm1, Real q0, Real qp1, Real qp2, Real qp3) {
    bool pos = (vel_face >= Real(0.0));
    Real s0 = pos ? qm2 : qp3;
    Real s1 = pos ? qm1 : qp2;
    Real s2 = pos ? q0  : qp1;
    Real s3 = pos ? qp1 : q0;
    Real s4 = pos ? qp2 : qm1;
    return weno5z_left(s0, s1, s2, s3, s4);
}

// Lightweight 3rd-order upwind-biased face reconstruction (used for weak O(Ma^2) pi_p advection)
ECHO_INLINE Real upwind3_face(Real vel_face, Real qm1, Real q0, Real qp1, Real qp2) {
    bool pos = (vel_face >= Real(0.0));
    Real sm = pos ? qm1 : qp2;
    Real s0 = pos ? q0  : qp1;
    Real sp = pos ? qp1 : q0;
    return Real(-1.0 / 6.0) * sm + Real(5.0 / 6.0) * s0 + Real(1.0 / 3.0) * sp;
}

// Monotonic Van Leer TVD limiter (used near vertical boundaries & strictly positive tracers)
ECHO_INLINE Real van_leer_limiter(Real r) {
    return (r > Real(0.0)) ? (Real(2.0) * r / (Real(1.0) + r)) : Real(0.0);
}

// Positive-definite 2nd-order MUSCL / Van Leer face value at i + 1/2
ECHO_INLINE Real muscl_face(Real vel_face, Real qm1, Real q0, Real qp1, Real qp2) {
    constexpr Real eps = Real(1.0e-20);
    if (vel_face >= Real(0.0)) {
        Real dq_p = qp1 - q0;
        Real dq_m = q0 - qm1;
        Real r = dq_m / ((Kokkos::abs(dq_p) > eps) ? dq_p : (dq_p >= Real(0.0) ? eps : -eps));
        return q0 + Real(0.5) * van_leer_limiter(r) * dq_p;
    } else {
        Real dq_p = qp2 - qp1;
        Real dq_m = qp1 - q0;
        Real r = dq_p / ((Kokkos::abs(dq_m) > eps) ? dq_m : (dq_m >= Real(0.0) ? eps : -eps));
        return qp1 - Real(0.5) * van_leer_limiter(r) * dq_m;
    }
}

// Positivity-preserving WENO5-Z face value for non-negative moisture scalars:
// blends WENO5-Z with bounded [min, max] clamping so undershoots cannot create negative water.
ECHO_INLINE Real weno5z_positive_face(Real vel_face,
                                      Real qm2, Real qm1, Real q0, Real qp1, Real qp2, Real qp3) {
    Real qf = weno5z_face(vel_face, qm2, qm1, q0, qp1, qp2, qp3);
    Real qmin = Kokkos::min(q0, qp1);
    Real qmax = Kokkos::max(q0, qp1);
    return Kokkos::max(Real(0.0), Kokkos::min(qmax, Kokkos::max(qmin, qf)));
}

}  // namespace echo::weno
