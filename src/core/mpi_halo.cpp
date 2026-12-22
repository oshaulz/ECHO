#include "core/mpi_halo.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace echo::mpi {

DomainDecomp::~DomainDecomp() {
#if defined(ECHO_ENABLE_MPI) && (ECHO_ENABLE_MPI == 1)
    if (cart_comm_ != MPI_COMM_NULL) {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) {
            MPI_Comm_free(&cart_comm_);
        }
        cart_comm_ = MPI_COMM_NULL;
    }
#endif
}

void DomainDecomp::partition_1d(int global_n, int n_procs, int coord, int& local_n, int& start_idx) {
    int base = global_n / std::max(1, n_procs);
    int rem  = global_n % std::max(1, n_procs);
    local_n   = base + ((coord < rem) ? 1 : 0);
    start_idx = coord * base + std::min(coord, rem);
}

void DomainDecomp::choose_proc_grid(int n_ranks, int global_nx, int global_ny, int& px, int& py) {
    if (n_ranks <= 1) {
        px = 1;
        py = 1;
        return;
    }
    if (global_ny <= 1) {
        px = n_ranks;
        py = 1;
        return;
    }
    double best_score = 1.0e30;
    px = n_ranks;
    py = 1;
    for (int d = 1; d * d <= n_ranks; ++d) {
        if (n_ranks % d != 0) continue;
        int cand[2][2] = {{d, n_ranks / d}, {n_ranks / d, d}};
        for (int c = 0; c < 2; ++c) {
            int cx = cand[c][0];
            int cy = cand[c][1];
            // Minimize perimeter-to-area ratio (total halo communication volume)
            double lx = static_cast<double>(global_nx) / cx;
            double ly = static_cast<double>(global_ny) / cy;
            double score = ((cx > 1) ? ly : 0.0) + ((cy > 1) ? lx : 0.0);
            if (score < best_score) {
                best_score = score;
                px = cx;
                py = cy;
            }
        }
    }
}

void DomainDecomp::allocate_buffers(const GridConfig& local_cfg) {
    const size_t x_cap = static_cast<size_t>(local_cfg.n_ens) * (local_cfg.nz + 1) *
                         local_cfg.ny_tot() * local_cfg.ng;
    const size_t y_cap = static_cast<size_t>(local_cfg.n_ens) * (local_cfg.nz + 1) *
                         local_cfg.nx_tot() * local_cfg.ng;
    send_w_ = View1D<Real>("mpi.send_w", x_cap);
    send_e_ = View1D<Real>("mpi.send_e", x_cap);
    recv_w_ = View1D<Real>("mpi.recv_w", x_cap);
    recv_e_ = View1D<Real>("mpi.recv_e", x_cap);
    send_s_ = View1D<Real>("mpi.send_s", y_cap);
    send_n_ = View1D<Real>("mpi.send_n", y_cap);
    recv_s_ = View1D<Real>("mpi.recv_s", y_cap);
    recv_n_ = View1D<Real>("mpi.recv_n", y_cap);
}

GridConfig DomainDecomp::init(const GridConfig& global_cfg, int px_req, int py_req, bool gpu_aware) {
    gpu_aware_  = gpu_aware;
    global_cfg_ = global_cfg;
    local_cfg_  = global_cfg;

#if defined(ECHO_ENABLE_MPI) && (ECHO_ENABLE_MPI == 1)
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
        MPI_Comm_size(MPI_COMM_WORLD, &size_);
    } else {
        rank_ = 0;
        size_ = 1;
    }

    if (size_ > 1) {
        if (px_req > 0 && py_req > 0 && px_req * py_req == size_) {
            px_ = px_req;
            py_ = py_req;
        } else {
            choose_proc_grid(size_, global_cfg.nx, global_cfg.ny, px_, py_);
        }

        int dims[2]    = {py_, px_};
        int periods[2] = {(global_cfg.bc_y == BoundaryType::Periodic) ? 1 : 0,
                          (global_cfg.bc_x == BoundaryType::Periodic) ? 1 : 0};
        MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm_);
        MPI_Comm_rank(cart_comm_, &rank_);
        int coords[2] = {0, 0};
        MPI_Cart_coords(cart_comm_, rank_, 2, coords);
        cy_ = coords[0];
        cx_ = coords[1];

        MPI_Cart_shift(cart_comm_, 1, 1, &rank_w_, &rank_e_);
        MPI_Cart_shift(cart_comm_, 0, 1, &rank_s_, &rank_n_);

        is_west_edge_  = (cx_ == 0) && (global_cfg.bc_x != BoundaryType::Periodic);
        is_east_edge_  = (cx_ == px_ - 1) && (global_cfg.bc_x != BoundaryType::Periodic);
        is_south_edge_ = (cy_ == 0) && (global_cfg.bc_y != BoundaryType::Periodic);
        is_north_edge_ = (cy_ == py_ - 1) && (global_cfg.bc_y != BoundaryType::Periodic);

        partition_1d(global_cfg.nx, px_, cx_, local_cfg_.nx, i_start_);
        partition_1d(global_cfg.ny, py_, cy_, local_cfg_.ny, j_start_);
        allocate_buffers(local_cfg_);
        return local_cfg_;
    }
#else
    (void)px_req;
    (void)py_req;
#endif

    rank_ = 0;
    size_ = 1;
    px_ = py_ = 1;
    cx_ = cy_ = 0;
    i_start_ = j_start_ = 0;
    is_west_edge_ = is_east_edge_ = is_south_edge_ = is_north_edge_ = true;
    return local_cfg_;
}

template <typename Scalar>
void DomainDecomp::exchange_halos_4d_typed(View4D<Scalar>& field, int width) const {
#if defined(ECHO_ENABLE_MPI) && (ECHO_ENABLE_MPI == 1)
    if (size_ <= 1 || cart_comm_ == MPI_COMM_NULL) return;

    const int ne = field.extent_int(0);
    const int nz = field.extent_int(1);
    const int ny_tot = field.extent_int(2);
    const int nx_tot = field.extent_int(3);
    const int ng = local_cfg_.ng;
    const int ny = ny_tot - 2 * ng;
    const int nx = nx_tot - 2 * ng;
    const int w  = std::max(1, std::min(ng, width));
    const MPI_Datatype mpi_real = (sizeof(Real) == 8) ? MPI_DOUBLE : MPI_FLOAT;

    // Phase 1: West / East exchange (packs contiguous strips of width w along x; lossless FP32 wire for BF16!)
    if (px_ > 1) {
        const size_t count_x_sz = static_cast<size_t>(ne) * static_cast<size_t>(nz) *
                                  static_cast<size_t>(ny) * static_cast<size_t>(w);
        const int count_x = static_cast<int>(count_x_sz);
        if (send_w_.size() < count_x_sz) {
            send_w_ = View1D<Real>("mpi.send_w", count_x_sz);
            send_e_ = View1D<Real>("mpi.send_e", count_x_sz);
            recv_w_ = View1D<Real>("mpi.recv_w", count_x_sz);
            recv_e_ = View1D<Real>("mpi.recv_e", count_x_sz);
        }
        auto sw = send_w_, se = send_e_, rw = recv_w_, re = recv_e_;

        Kokkos::parallel_for(
            "mpi.pack_x",
            make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, w}),
            KOKKOS_LAMBDA(int e, int k, int j, int g) {
                int idx = ((e * nz + k) * ny + j) * w + g;
                sw(idx) = static_cast<Real>(field(e, k, ng + j, ng + g));
                se(idx) = static_cast<Real>(field(e, k, ng + j, ng + nx - w + g));
            });
        Kokkos::fence();

        MPI_Request reqs[4];
        int nreq = 0;
        if (gpu_aware_) {
            if (rank_w_ != MPI_PROC_NULL) {
                MPI_Irecv(rw.data(), count_x, mpi_real, rank_w_, 101, cart_comm_, &reqs[nreq++]);
                MPI_Isend(sw.data(), count_x, mpi_real, rank_w_, 102, cart_comm_, &reqs[nreq++]);
            }
            if (rank_e_ != MPI_PROC_NULL) {
                MPI_Irecv(re.data(), count_x, mpi_real, rank_e_, 102, cart_comm_, &reqs[nreq++]);
                MPI_Isend(se.data(), count_x, mpi_real, rank_e_, 101, cart_comm_, &reqs[nreq++]);
            }
            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
        } else {
            auto h_sw = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, sw);
            auto h_se = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, se);
            auto h_rw = Kokkos::create_mirror_view(rw);
            auto h_re = Kokkos::create_mirror_view(re);
            if (rank_w_ != MPI_PROC_NULL) {
                MPI_Irecv(h_rw.data(), count_x, mpi_real, rank_w_, 101, cart_comm_, &reqs[nreq++]);
                MPI_Isend(h_sw.data(), count_x, mpi_real, rank_w_, 102, cart_comm_, &reqs[nreq++]);
            }
            if (rank_e_ != MPI_PROC_NULL) {
                MPI_Irecv(h_re.data(), count_x, mpi_real, rank_e_, 102, cart_comm_, &reqs[nreq++]);
                MPI_Isend(h_se.data(), count_x, mpi_real, rank_e_, 101, cart_comm_, &reqs[nreq++]);
            }
            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
            Kokkos::deep_copy(rw, h_rw);
            Kokkos::deep_copy(re, h_re);
        }

        const bool has_w = (rank_w_ != MPI_PROC_NULL);
        const bool has_e = (rank_e_ != MPI_PROC_NULL);
        Kokkos::parallel_for(
            "mpi.unpack_x",
            make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, w}),
            KOKKOS_LAMBDA(int e, int k, int j, int g) {
                int idx = ((e * nz + k) * ny + j) * w + g;
                if (has_w) field(e, k, ng + j, ng - w + g) = Scalar(rw(idx));
                if (has_e) field(e, k, ng + j, ng + nx + g) = Scalar(re(idx));
            });
    }

    // Phase 2: South / North exchange (includes corners already populated by W/E exchange!)
    if (py_ > 1) {
        const size_t count_y_sz = static_cast<size_t>(ne) * static_cast<size_t>(nz) *
                                  static_cast<size_t>(w) * static_cast<size_t>(nx_tot);
        const int count_y = static_cast<int>(count_y_sz);
        if (send_s_.size() < count_y_sz) {
            send_s_ = View1D<Real>("mpi.send_s", count_y_sz);
            send_n_ = View1D<Real>("mpi.send_n", count_y_sz);
            recv_s_ = View1D<Real>("mpi.recv_s", count_y_sz);
            recv_n_ = View1D<Real>("mpi.recv_n", count_y_sz);
        }
        auto ss = send_s_, sn = send_n_, rs = recv_s_, rn = recv_n_;

        Kokkos::parallel_for(
            "mpi.pack_y",
            make_policy_4d({0, 0, 0, 0}, {ne, nz, w, nx_tot}),
            KOKKOS_LAMBDA(int e, int k, int g, int i) {
                int idx = ((e * nz + k) * w + g) * nx_tot + i;
                ss(idx) = static_cast<Real>(field(e, k, ng + g, i));
                sn(idx) = static_cast<Real>(field(e, k, ng + ny - w + g, i));
            });
        Kokkos::fence();

        MPI_Request reqs[4];
        int nreq = 0;
        if (gpu_aware_) {
            if (rank_s_ != MPI_PROC_NULL) {
                MPI_Irecv(rs.data(), count_y, mpi_real, rank_s_, 201, cart_comm_, &reqs[nreq++]);
                MPI_Isend(ss.data(), count_y, mpi_real, rank_s_, 202, cart_comm_, &reqs[nreq++]);
            }
            if (rank_n_ != MPI_PROC_NULL) {
                MPI_Irecv(rn.data(), count_y, mpi_real, rank_n_, 202, cart_comm_, &reqs[nreq++]);
                MPI_Isend(sn.data(), count_y, mpi_real, rank_n_, 201, cart_comm_, &reqs[nreq++]);
            }
            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
        } else {
            auto h_ss = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ss);
            auto h_sn = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, sn);
            auto h_rs = Kokkos::create_mirror_view(rs);
            auto h_rn = Kokkos::create_mirror_view(rn);
            if (rank_s_ != MPI_PROC_NULL) {
                MPI_Irecv(h_rs.data(), count_y, mpi_real, rank_s_, 201, cart_comm_, &reqs[nreq++]);
                MPI_Isend(h_ss.data(), count_y, mpi_real, rank_s_, 202, cart_comm_, &reqs[nreq++]);
            }
            if (rank_n_ != MPI_PROC_NULL) {
                MPI_Irecv(h_rn.data(), count_y, mpi_real, rank_n_, 202, cart_comm_, &reqs[nreq++]);
                MPI_Isend(h_sn.data(), count_y, mpi_real, rank_n_, 201, cart_comm_, &reqs[nreq++]);
            }
            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
            Kokkos::deep_copy(rs, h_rs);
            Kokkos::deep_copy(rn, h_rn);
        }

        const bool has_s = (rank_s_ != MPI_PROC_NULL);
        const bool has_n = (rank_n_ != MPI_PROC_NULL);
        Kokkos::parallel_for(
            "mpi.unpack_y",
            make_policy_4d({0, 0, 0, 0}, {ne, nz, w, nx_tot}),
            KOKKOS_LAMBDA(int e, int k, int g, int i) {
                int idx = ((e * nz + k) * w + g) * nx_tot + i;
                if (has_s) field(e, k, ng - w + g, i) = Scalar(rs(idx));
                if (has_n) field(e, k, ng + ny + g, i) = Scalar(rn(idx));
            });
    }
#else
    (void)field;
    (void)width;
#endif
}

void DomainDecomp::exchange_halos_4d(View4D<Real>& field, int width) const {
    exchange_halos_4d_typed(field, width);
}

#if defined(ECHO_USE_BF16_STORAGE) && (ECHO_USE_BF16_STORAGE == 1)
void DomainDecomp::exchange_halos_4d(View4D<StorageReal>& field, int width) const {
    exchange_halos_4d_typed(field, width);
}
#endif

double DomainDecomp::allreduce_max(double local_val) const {
#if defined(ECHO_ENABLE_MPI) && (ECHO_ENABLE_MPI == 1)
    if (size_ > 1 && cart_comm_ != MPI_COMM_NULL) {
        double out = local_val;
        MPI_Allreduce(&local_val, &out, 1, MPI_DOUBLE, MPI_MAX, cart_comm_);
        return out;
    }
#endif
    return local_val;
}

double DomainDecomp::allreduce_sum(double local_val) const {
#if defined(ECHO_ENABLE_MPI) && (ECHO_ENABLE_MPI == 1)
    if (size_ > 1 && cart_comm_ != MPI_COMM_NULL) {
        double out = local_val;
        MPI_Allreduce(&local_val, &out, 1, MPI_DOUBLE, MPI_SUM, cart_comm_);
        return out;
    }
#endif
    return local_val;
}

void DomainDecomp::allreduce_sum_array(double* data, size_t count) const {
#if defined(ECHO_ENABLE_MPI) && (ECHO_ENABLE_MPI == 1)
    if (size_ > 1 && cart_comm_ != MPI_COMM_NULL && data != nullptr && count > 0) {
        MPI_Allreduce(MPI_IN_PLACE, data, static_cast<int>(count), MPI_DOUBLE, MPI_SUM, cart_comm_);
    }
#else
    (void)data;
    (void)count;
#endif
}

}  // namespace echo::mpi
