#pragma once

#include "core/mpi_halo.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "dynamics/gale/gale_types.hpp"

#include <algorithm>
#include <vector>

namespace echo::gale {

// Lightweight 2D tile-aligned MPI halo exchange wrapper for ECHO-GALE.
// Wraps echo::mpi::DomainDecomp for:
//   1. 4D batched State halo exchanges (dynamics + P3 hydrometeors)
//   2. 2D fast-mode multigrid plane halo exchanges (for global Yukawa modes m < n_fast_modes)
//   3. Global reductions (conservation audits & diagnostics)
// Compiles cleanly with zero MPI dependency when ECHO_ENABLE_MPI=0 (1x1 local rank no-op).
class GaleMpiHalo {
public:
    GaleMpiHalo() = default;

    // Initialize 2D Cartesian decomposition from global GridConfig -> returns local subdomain GridConfig.
    GridConfig init(const GridConfig& global_cfg, int px_req = 0, int py_req = 0, bool gpu_aware = true) {
        local_cfg_ = decomp_.init(global_cfg, px_req, py_req, gpu_aware);
        tile_nx_ = (local_cfg_.nx + TILE_N - 1) / TILE_N;
        tile_ny_ = (local_cfg_.ny + TILE_N - 1) / TILE_N;
        tile_aligned_ = ((local_cfg_.nx % TILE_N == 0) && (local_cfg_.ny % TILE_N == 0));
        return local_cfg_;
    }

    // Exchange 2D horizontal halos for all prognostic State fields on distributed ranks.
    // No-op on single-rank / non-MPI builds.
    void exchange_state_halos(State& state, bool include_microphysics = true, int width = 3) const {
        if (!decomp_.is_distributed()) return;

        // Cell-centered & vertical-face 4D prognostic views (ne, nz[+1], ny_tot, nx_tot)
        decomp_.exchange_halos_4d(state.theta_p, width);
        decomp_.exchange_halos_4d(state.pi_p, width);
        decomp_.exchange_halos_4d(state.w, width);
        decomp_.exchange_halos_4d(state.qv, width);
        decomp_.exchange_halos_4d(state.tke, width);
        decomp_.exchange_halos_4d(state.km, width);

        // Staggered u (ne, nz, ny_tot, nx_tot + 1) and v (ne, nz, ny_tot + 1, nx_tot):
        // exchange interior-aligned subviews matching (ne, nz, ny_tot, nx_tot) using cached staging views
        // (0 per-step cudaMalloc/cudaFree + guaranteed lifetime through ExecSpace().fence()).
        {
            auto u_sub = Kokkos::subview(
                state.u, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                Kokkos::pair<int, int>(0, state.nx_tot));
            if (static_cast<int>(u_tmp_.extent(0)) != state.n_ens ||
                static_cast<int>(u_tmp_.extent(1)) != state.nz ||
                static_cast<int>(u_tmp_.extent(2)) != state.ny_tot ||
                static_cast<int>(u_tmp_.extent(3)) != state.nx_tot) {
                u_tmp_ = View4D<Real>("gale_mpi.u_tmp", state.n_ens, state.nz, state.ny_tot, state.nx_tot);
            }
            Kokkos::deep_copy(ExecSpace(), u_tmp_, u_sub);
            decomp_.exchange_halos_4d(u_tmp_, width);
            Kokkos::deep_copy(ExecSpace(), u_sub, u_tmp_);
            ExecSpace().fence();
        }
        {
            auto v_sub = Kokkos::subview(
                state.v, Kokkos::ALL, Kokkos::ALL,
                Kokkos::pair<int, int>(0, state.ny_tot), Kokkos::ALL);
            if (static_cast<int>(v_tmp_.extent(0)) != state.n_ens ||
                static_cast<int>(v_tmp_.extent(1)) != state.nz ||
                static_cast<int>(v_tmp_.extent(2)) != state.ny_tot ||
                static_cast<int>(v_tmp_.extent(3)) != state.nx_tot) {
                v_tmp_ = View4D<Real>("gale_mpi.v_tmp", state.n_ens, state.nz, state.ny_tot, state.nx_tot);
            }
            Kokkos::deep_copy(ExecSpace(), v_tmp_, v_sub);
            decomp_.exchange_halos_4d(v_tmp_, width);
            Kokkos::deep_copy(ExecSpace(), v_sub, v_tmp_);
            ExecSpace().fence();
        }

        if (include_microphysics) {
            // Primary 8 P3 hydrometeors (StorageReal: BF16 when ECHO_USE_BF16_STORAGE=1, FP32 when 0)
            decomp_.exchange_halos_4d(state.qc, width);
            decomp_.exchange_halos_4d(state.nc, width);
            decomp_.exchange_halos_4d(state.qr, width);
            decomp_.exchange_halos_4d(state.nr, width);
            decomp_.exchange_halos_4d(state.qi, width);
            decomp_.exchange_halos_4d(state.qir, width);
            decomp_.exchange_halos_4d(state.bir, width);
            decomp_.exchange_halos_4d(state.ni, width);
            if (state.has_p3_2cat()) {
                decomp_.exchange_halos_4d(state.qi2, width);
                decomp_.exchange_halos_4d(state.qir2, width);
                decomp_.exchange_halos_4d(state.bir2, width);
                decomp_.exchange_halos_4d(state.ni2, width);
            }
            // Optional W3.3 3-moment P3 reflectivity (zi1, zi2) & wildfire smoke hooks
            exchange_optional_state_halos(state, include_microphysics, width);
        } else {
            exchange_optional_state_halos(state, false, width);
        }
    }

    // Generic 4D halo exchange helper for any Real or StorageReal (BF16) prognostic/tracer view
    template <typename Scalar>
    void exchange_field_4d(View4D<Scalar>& field, int width = 3) const {
        if (!decomp_.is_distributed() || field.size() == 0) return;
        decomp_.exchange_halos_4d(field, width);
    }

    // Dependent-template C++20 hooks for optional W3.3 3-moment P3 (zi1, zi2) & wildfire smoke (q_smoke)
    // (compiles with zero warnings today and auto-activates when those fields exist on State!)
    template <typename StateT>
    void exchange_optional_state_halos(StateT& state, bool include_microphysics, int width) const {
        if (!decomp_.is_distributed()) return;
        if (include_microphysics) {
            if constexpr (requires(StateT& s) { s.zi1; }) {
                if (state.zi1.size() > 0) decomp_.exchange_halos_4d(state.zi1, width);
            }
            if constexpr (requires(StateT& s) { s.zi2; }) {
                if (state.zi2.size() > 0) decomp_.exchange_halos_4d(state.zi2, width);
            }
        }
        if constexpr (requires(StateT& s) { s.q_smoke; }) {
            if (state.q_smoke.size() > 0) decomp_.exchange_halos_4d(state.q_smoke, width);
        }
    }

    // Exchange halo strips of width `halo` on a padded 2D fast-mode MG plane
    // of dimensions (ny_loc + 2*halo) x (nx_loc + 2*halo) stored row-major.
    // Handles both distributed ranks (via DomainDecomp) and single-rank periodic/Neumann BCs.
    void exchange_fast_mode_2d(std::vector<double>& plane, int nx_loc, int ny_loc, int halo = 1,
                               bool periodic_x = false, bool periodic_y = false) const {
        const int h = std::max(1, halo);
        const int nx_pad = nx_loc + 2 * h;
        const int ny_pad = ny_loc + 2 * h;
        if (static_cast<int>(plane.size()) < nx_pad * ny_pad) return;

        auto at = [&](int j, int i) -> double& {
            return plane[static_cast<size_t>(j) * static_cast<size_t>(nx_pad) + static_cast<size_t>(i)];
        };

        if (decomp_.is_distributed()) {
            // Pack into a 4D (1, 1, ny_pad, nx_pad) view compatible with DomainDecomp when h == local_cfg_.ng
            // or fall back to physical edge fills on boundary ranks.
            if (h == local_cfg_.ng && nx_loc == local_cfg_.nx && ny_loc == local_cfg_.ny) {
                View4D<Real> tmp("gale_mpi.mg2d", 1, 1, ny_pad, nx_pad);
                auto h_tmp = Kokkos::create_mirror_view(tmp);
                for (int j = 0; j < ny_pad; ++j) {
                    for (int i = 0; i < nx_pad; ++i) {
                        h_tmp(0, 0, j, i) = static_cast<Real>(at(j, i));
                    }
                }
                Kokkos::deep_copy(tmp, h_tmp);
                decomp_.exchange_halos_4d(tmp, h);
                Kokkos::deep_copy(h_tmp, tmp);
                for (int j = 0; j < ny_pad; ++j) {
                    for (int i = 0; i < nx_pad; ++i) {
                        at(j, i) = static_cast<double>(h_tmp(0, 0, j, i));
                    }
                }
            }
        }

        // Fill physical domain boundaries (periodic wrap for single-rank periodic, zero-gradient Neumann otherwise)
        for (int j = h; j < h + ny_loc; ++j) {
            if (decomp_.is_west_edge()) {
                for (int g = 0; g < h; ++g) {
                    at(j, g) = periodic_x ? at(j, nx_loc + g) : at(j, h);
                }
            }
            if (decomp_.is_east_edge()) {
                for (int g = 0; g < h; ++g) {
                    at(j, h + nx_loc + g) = periodic_x ? at(j, h + g) : at(j, h + nx_loc - 1);
                }
            }
        }
        for (int i = 0; i < nx_pad; ++i) {
            if (decomp_.is_south_edge()) {
                for (int g = 0; g < h; ++g) {
                    at(g, i) = periodic_y ? at(ny_loc + g, i) : at(h, i);
                }
            }
            if (decomp_.is_north_edge()) {
                for (int g = 0; g < h; ++g) {
                    at(h + ny_loc + g, i) = periodic_y ? at(h + g, i) : at(h + ny_loc - 1, i);
                }
            }
        }
    }

    double allreduce_sum(double local_val) const { return decomp_.allreduce_sum(local_val); }
    double allreduce_max(double local_val) const { return decomp_.allreduce_max(local_val); }
    void   allreduce_sum_array(double* data, size_t count) const { decomp_.allreduce_sum_array(data, count); }

    const echo::mpi::DomainDecomp& decomp() const { return decomp_; }
    const GridConfig& local_cfg() const { return local_cfg_; }

    int  rank() const { return decomp_.rank(); }
    int  size() const { return decomp_.size(); }
    int  px() const { return decomp_.px(); }
    int  py() const { return decomp_.py(); }
    int  i_start() const { return decomp_.i_start(); }
    int  j_start() const { return decomp_.j_start(); }
    int  global_nx() const { return decomp_.global_nx(); }
    int  global_ny() const { return decomp_.global_ny(); }
    int  tile_nx() const { return tile_nx_; }
    int  tile_ny() const { return tile_ny_; }
    bool is_tile_aligned() const { return tile_aligned_; }
    bool is_distributed() const { return decomp_.is_distributed(); }
    bool is_west_edge() const { return decomp_.is_west_edge(); }
    bool is_east_edge() const { return decomp_.is_east_edge(); }
    bool is_south_edge() const { return decomp_.is_south_edge(); }
    bool is_north_edge() const { return decomp_.is_north_edge(); }

private:
    echo::mpi::DomainDecomp decomp_;
    GridConfig local_cfg_{};
    int  tile_nx_      = 0;
    int  tile_ny_      = 0;
    bool tile_aligned_ = false;
    mutable View4D<Real> u_tmp_;
    mutable View4D<Real> v_tmp_;
};

}  // namespace echo::gale
