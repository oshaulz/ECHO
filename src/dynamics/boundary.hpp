#pragma once

#include "core/grid.hpp"
#include "core/state.hpp"
#include "core/types.hpp"

namespace echo::bc {

// Safe positive modulo for periodic halo wrapping when interior extent n < ng (e.g. 2D xz runs with ny=1, ng=3)
ECHO_INLINE int wrap_periodic_idx(int k, int n) {
    int r = k % n;
    return (r < 0) ? (r + n) : r;
}

// Fill horizontal ghost halos of width `width` (<= cfg.ng) for a cell-centered 4D scalar view
template <typename Scalar>
inline void fill_scalar_halos_w(const View4D<Scalar>& f, const GridConfig& cfg, int width) {
    const int ne = f.extent_int(0);
    const int nk = f.extent_int(1);
    const int ny = cfg.ny;
    const int nx = cfg.nx;
    const int ng = cfg.ng;
    const int w = (width < ng) ? width : ng;
    const int ny_t = cfg.ny_tot();
    const int nx_t = cfg.nx_tot();
    const auto bc_x = cfg.bc_x;
    const auto bc_y = cfg.bc_y;

    // X-direction halos (only innermost w ghost cells closest to interior)
    using Policy4R = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<4, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;
    Kokkos::parallel_for(
        "bc.scalar_x",
        Policy4R({0, 0, ng - w, 0}, {ne, nk, ng + ny + w, w}),
        KOKKOS_LAMBDA(int e, int k, int j, int g) {
            int gl = ng - 1 - g;
            int gr = ng + nx + g;
            if (bc_x == BoundaryType::Periodic) {
                f(e, k, j, gl) = f(e, k, j, ng + wrap_periodic_idx(nx - 1 - g, nx));
                f(e, k, j, gr) = f(e, k, j, ng + wrap_periodic_idx(g, nx));
            } else {
                f(e, k, j, gl) = f(e, k, j, ng);
                f(e, k, j, gr) = f(e, k, j, ng + nx - 1);
            }
        });

    // Y-direction halos
    if (ny > 1 || w > 0) {
        Kokkos::parallel_for(
            "bc.scalar_y",
            make_policy_4d({0, 0, 0, ng - w}, {ne, nk, w, ng + nx + w}),
            KOKKOS_LAMBDA(int e, int k, int g, int i) {
                int gb = ng - 1 - g;
                int gt = ng + ny + g;
                if (bc_y == BoundaryType::Periodic) {
                    f(e, k, gb, i) = f(e, k, ng + wrap_periodic_idx(ny - 1 - g, ny), i);
                    f(e, k, gt, i) = f(e, k, ng + wrap_periodic_idx(g, ny), i);
                } else {
                    f(e, k, gb, i) = f(e, k, ng, i);
                    f(e, k, gt, i) = f(e, k, ng + ny - 1, i);
                }
            });
    }
    (void)ny_t;
    (void)nx_t;
}

template <typename Scalar>
inline void fill_scalar_halos(const View4D<Scalar>& f, const GridConfig& cfg) {
    fill_scalar_halos_w(f, cfg, cfg.ng);
}

template <typename Scalar>
inline void fill_scalar_halos_1(const View4D<Scalar>& f, const GridConfig& cfg) {
    fill_scalar_halos_w(f, cfg, 1);
}

// Fill 1-cell horizontal ghost halos for a 2D-per-ensemble surface field (n_ens, ny_tot, nx_tot)
inline void fill_2d_ens_halos_1(const View3D<Real>& f, const GridConfig& cfg) {
    const int ne = f.extent_int(0);
    const int ny = cfg.ny;
    const int nx = cfg.nx;
    const int ng = cfg.ng;
    if (ng <= 0) return;
    const auto bc_x = cfg.bc_x;
    const auto bc_y = cfg.bc_y;

    using Policy2R = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;
    Kokkos::parallel_for(
        "bc.sfc2d_x",
        Policy2R({0, ng - 1}, {ne, ng + ny + 1}),
        KOKKOS_LAMBDA(int e, int j) {
            if (bc_x == BoundaryType::Periodic) {
                f(e, j, ng - 1)  = f(e, j, ng + nx - 1);
                f(e, j, ng + nx) = f(e, j, ng);
            } else {
                f(e, j, ng - 1)  = f(e, j, ng);
                f(e, j, ng + nx) = f(e, j, ng + nx - 1);
            }
        });

    Kokkos::parallel_for(
        "bc.sfc2d_y",
        Policy2R({0, ng - 1}, {ne, ng + nx + 1}),
        KOKKOS_LAMBDA(int e, int i) {
            if (bc_y == BoundaryType::Periodic) {
                f(e, ng - 1, i)  = f(e, ng + ny - 1, i);
                f(e, ng + ny, i) = f(e, ng, i);
            } else {
                f(e, ng - 1, i)  = f(e, ng, i);
                f(e, ng + ny, i) = f(e, ng + ny - 1, i);
            }
        });
}

// Fill horizontal ghost halos of width `width` for staggered u (n_ens, nz, ny_tot, nx_tot + 1)
inline void fill_u_halos_w(const View4D<Real>& u, const GridConfig& cfg, int width) {
    const int ne = u.extent_int(0);
    const int nk = u.extent_int(1);
    const int ny = cfg.ny;
    const int nx = cfg.nx;
    const int ng = cfg.ng;
    const int w = (width < ng) ? width : ng;
    const auto bc_x = cfg.bc_x;
    const auto bc_y = cfg.bc_y;

    Kokkos::parallel_for(
        "bc.u_x",
        make_policy_3d({0, 0, ng - w}, {ne, nk, ng + ny + w}),
        KOKKOS_LAMBDA(int e, int k, int j) {
            if (bc_x == BoundaryType::Periodic) {
                u(e, k, j, ng + nx) = u(e, k, j, ng);
                for (int g = 0; g < w; ++g) {
                    u(e, k, j, ng - 1 - g)      = u(e, k, j, ng + wrap_periodic_idx(nx - 1 - g, nx));
                    u(e, k, j, ng + nx + 1 + g) = u(e, k, j, ng + wrap_periodic_idx(1 + g, nx));
                }
            } else {
                for (int g = 0; g < w; ++g) {
                    u(e, k, j, ng - 1 - g)      = u(e, k, j, ng);
                    u(e, k, j, ng + nx + 1 + g) = u(e, k, j, ng + nx);
                }
            }
        });

    Kokkos::parallel_for(
        "bc.u_y",
        make_policy_4d({0, 0, 0, ng - w}, {ne, nk, w, ng + nx + 1 + w}),
        KOKKOS_LAMBDA(int e, int k, int g, int i) {
            int gb = ng - 1 - g;
            int gt = ng + ny + g;
            if (bc_y == BoundaryType::Periodic) {
                u(e, k, gb, i) = u(e, k, ng + wrap_periodic_idx(ny - 1 - g, ny), i);
                u(e, k, gt, i) = u(e, k, ng + wrap_periodic_idx(g, ny), i);
            } else {
                u(e, k, gb, i) = u(e, k, ng, i);
                u(e, k, gt, i) = u(e, k, ng + ny - 1, i);
            }
        });
}

inline void fill_u_halos(const View4D<Real>& u, const GridConfig& cfg) {
    fill_u_halos_w(u, cfg, cfg.ng);
}

inline void fill_u_halos_1(const View4D<Real>& u, const GridConfig& cfg) {
    fill_u_halos_w(u, cfg, 1);
}

// Fill horizontal ghost halos of width `width` for staggered v (n_ens, nz, ny_tot + 1, nx_tot)
inline void fill_v_halos_w(const View4D<Real>& v, const GridConfig& cfg, int width) {
    const int ne = v.extent_int(0);
    const int nk = v.extent_int(1);
    const int ny = cfg.ny;
    const int nx = cfg.nx;
    const int ng = cfg.ng;
    const int w = (width < ng) ? width : ng;
    const auto bc_x = cfg.bc_x;
    const auto bc_y = cfg.bc_y;

    using Policy4R = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<4, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;
    Kokkos::parallel_for(
        "bc.v_x",
        Policy4R({0, 0, ng - w, 0}, {ne, nk, ng + ny + 1 + w, w}),
        KOKKOS_LAMBDA(int e, int k, int j, int g) {
            int gl = ng - 1 - g;
            int gr = ng + nx + g;
            if (bc_x == BoundaryType::Periodic) {
                v(e, k, j, gl) = v(e, k, j, ng + wrap_periodic_idx(nx - 1 - g, nx));
                v(e, k, j, gr) = v(e, k, j, ng + wrap_periodic_idx(g, nx));
            } else {
                v(e, k, j, gl) = v(e, k, j, ng);
                v(e, k, j, gr) = v(e, k, j, ng + nx - 1);
            }
        });

    Kokkos::parallel_for(
        "bc.v_y",
        make_policy_3d({0, 0, ng - w}, {ne, nk, ng + nx + w}),
        KOKKOS_LAMBDA(int e, int k, int i) {
            if (bc_y == BoundaryType::Periodic) {
                v(e, k, ng + ny, i) = v(e, k, ng, i);
                for (int g = 0; g < w; ++g) {
                    v(e, k, ng - 1 - g, i)      = v(e, k, ng + wrap_periodic_idx(ny - 1 - g, ny), i);
                    v(e, k, ng + ny + 1 + g, i) = v(e, k, ng + wrap_periodic_idx(1 + g, ny), i);
                }
            } else {
                for (int g = 0; g < w; ++g) {
                    v(e, k, ng - 1 - g, i)      = v(e, k, ng, i);
                    v(e, k, ng + ny + 1 + g, i) = v(e, k, ng + ny, i);
                }
            }
        });
}

inline void fill_v_halos(const View4D<Real>& v, const GridConfig& cfg) {
    fill_v_halos_w(v, cfg, cfg.ng);
}

inline void fill_v_halos_1(const View4D<Real>& v, const GridConfig& cfg) {
    fill_v_halos_w(v, cfg, 1);
}

// Fill halos for all dynamic fields (u, v, w, theta_p, pi_p)
inline void fill_dynamics_halos(State& state, const GridConfig& cfg) {
    fill_u_halos(state.u, cfg);
    fill_v_halos(state.v, cfg);
    fill_scalar_halos(state.w, cfg);
    fill_scalar_halos(state.theta_p, cfg);
    fill_scalar_halos(state.pi_p, cfg);
}

// Fill halos for all P3 moisture scalar fields
inline void fill_moisture_halos(State& state, const GridConfig& cfg) {
    fill_scalar_halos(state.qv, cfg);
    fill_scalar_halos(state.qc, cfg);
    fill_scalar_halos(state.nc, cfg);
    fill_scalar_halos(state.qr, cfg);
    fill_scalar_halos(state.nr, cfg);
    fill_scalar_halos(state.qi, cfg);
    fill_scalar_halos(state.qir, cfg);
    fill_scalar_halos(state.bir, cfg);
    fill_scalar_halos(state.ni, cfg);
    if (state.has_p3_2cat()) {
        fill_scalar_halos(state.qi2, cfg);
        fill_scalar_halos(state.qir2, cfg);
        fill_scalar_halos(state.bir2, cfg);
        fill_scalar_halos(state.ni2, cfg);
    }
    if (state.has_p3_3mom()) {
        fill_scalar_halos(state.zi1, cfg);
        if (state.has_p3_3mom_cat2()) {
            fill_scalar_halos(state.zi2, cfg);
        }
    }
    if (state.has_smoke()) {
        fill_scalar_halos(state.q_smoke, cfg);
    }
}

}  // namespace echo::bc
