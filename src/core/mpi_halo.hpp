#pragma once

#include "core/types.hpp"

#if defined(ECHO_ENABLE_MPI) && (ECHO_ENABLE_MPI == 1)
#include <mpi.h>
#endif

namespace echo::mpi {

// 2D Cartesian Domain Decomposition & GPU-Aware Non-Blocking Halo Exchange.
// Compiles cleanly with zero MPI dependency when ECHO_ENABLE_MPI=0 (1x1 local rank).
class DomainDecomp {
public:
    DomainDecomp() = default;
    ~DomainDecomp();

    DomainDecomp(const DomainDecomp&) = delete;
    DomainDecomp& operator=(const DomainDecomp&) = delete;

    // Exact 1D balanced block partitioning (sums exactly to global_n across coord in [0, n_procs))
    static void partition_1d(int global_n, int n_procs, int coord, int& local_n, int& start_idx);

    // Choose near-square 2D process grid (px * py == n_ranks, respecting ny == 1 for 2D domains)
    static void choose_proc_grid(int n_ranks, int global_nx, int global_ny, int& px, int& py);

    // Initialize 2D decomposition from global GridConfig -> returns local subdomain GridConfig
    GridConfig init(const GridConfig& global_cfg, int px_req = 0, int py_req = 0, bool gpu_aware = true);

    // Non-blocking 2D halo exchange for any 4D (ne, nz, ny_tot, nx_tot) scalar field
    // width = 1 (acoustic/turbulence halos) or ng (WENO5 halos)
    void exchange_halos_4d(View4D<Real>& field, int width = 3) const;
#if defined(ECHO_USE_BF16_STORAGE) && (ECHO_USE_BF16_STORAGE == 1)
    void exchange_halos_4d(View4D<StorageReal>& field, int width = 3) const;
#endif

    // Global reductions across all MPI ranks (no-op passthrough in single-rank / non-MPI builds)
    double allreduce_max(double local_val) const;
    double allreduce_sum(double local_val) const;
    void   allreduce_sum_array(double* data, size_t count) const;

    int rank() const { return rank_; }
    int size() const { return size_; }
    int px() const { return px_; }
    int py() const { return py_; }
    int coord_x() const { return cx_; }
    int coord_y() const { return cy_; }
    int i_start() const { return i_start_; }
    int j_start() const { return j_start_; }
    int global_nx() const { return global_cfg_.nx; }
    int global_ny() const { return global_cfg_.ny; }
    const GridConfig& global_cfg() const { return global_cfg_; }
    bool is_west_edge() const { return is_west_edge_; }
    bool is_east_edge() const { return is_east_edge_; }
    bool is_south_edge() const { return is_south_edge_; }
    bool is_north_edge() const { return is_north_edge_; }
    bool is_distributed() const { return size_ > 1; }

    // Public for NVCC cudafe++ extended-lambda parent-function access rule under ECHO_ENABLE_MPI=1
    template <typename Scalar>
    void exchange_halos_4d_typed(View4D<Scalar>& field, int width) const;

private:
    void allocate_buffers(const GridConfig& local_cfg);

    int rank_ = 0;
    int size_ = 1;
    int px_ = 1, py_ = 1;
    int cx_ = 0, cy_ = 0;
    int i_start_ = 0, j_start_ = 0;
    bool is_west_edge_ = true, is_east_edge_ = true;
    bool is_south_edge_ = true, is_north_edge_ = true;
    bool gpu_aware_ = true;
    GridConfig global_cfg_{};
    GridConfig local_cfg_{};

#if defined(ECHO_ENABLE_MPI) && (ECHO_ENABLE_MPI == 1)
    int rank_w_ = -1, rank_e_ = -1, rank_s_ = -1, rank_n_ = -1;
    MPI_Comm cart_comm_ = MPI_COMM_NULL;
#endif

    // Preallocated device halo pack/unpack buffers (zero per-step cudaMalloc)
    mutable View1D<Real> send_w_, send_e_, recv_w_, recv_e_;
    mutable View1D<Real> send_s_, send_n_, recv_s_, recv_n_;
};

}  // namespace echo::mpi
