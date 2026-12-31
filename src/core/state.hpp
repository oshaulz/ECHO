#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/surface_state.hpp"
#include "core/types.hpp"

namespace echo {

// Batched 4D ensemble-first prognostic state (all fields reside permanently on device).
// Index order: (ens, k, j, i) with LayoutRight so i is contiguous (100% CUDA warp coalesced
// and 100% CPU SIMD vectorized for both horizontal stencils and vertical column solvers).
struct State {
    int n_ens = 1;
    int nz = 0;
    int ny_tot = 0;
    int nx_tot = 0;

    // Staggered C-grid velocities [m s^-1]
    View4D<Real> u;        // (n_ens, nz,     ny_tot,     nx_tot + 1)
    View4D<Real> v;        // (n_ens, nz,     ny_tot + 1, nx_tot)
    View4D<Real> w;        // (n_ens, nz + 1, ny_tot,     nx_tot)

    // Perturbation thermodynamics
    View4D<Real> theta_p;  // (n_ens, nz, ny_tot, nx_tot) dry potential temp perturbation [K]
    View4D<Real> pi_p;     // (n_ens, nz, ny_tot, nx_tot) Exner pressure perturbation

    // P3 Microphysics prognostic fields (Morrison & Milbrandt 2015 single ice category + 2M cloud & rain)
    // Water vapor stays FP32; the 8 P3 hydrometeors use StorageReal (2-byte BFloat16 when ECHO_USE_BF16_STORAGE=1,
    // preserving full FP32 1e-38..3.4e38 exponent range while halving VRAM & HBM bandwidth; compute remains FP32/FP64).
    View4D<Real> qv;              // Water vapor mixing ratio [kg kg^-1] (always FP32)
    View4D<StorageReal> qc;       // Cloud liquid water mixing ratio [kg kg^-1]
    View4D<StorageReal> nc;       // Cloud droplet number concentration [kg^-1] (Twomey 2-moment cloud)
    View4D<StorageReal> qr;       // Rain mass mixing ratio [kg kg^-1]
    View4D<StorageReal> nr;       // Rain number concentration [kg^-1]
    View4D<StorageReal> qi;       // P3 total ice mass mixing ratio [kg kg^-1]
    View4D<StorageReal> qir;      // P3 rime ice mass mixing ratio [kg kg^-1]
    View4D<StorageReal> bir;      // P3 rime ice volume mixing ratio [m^3 kg^-1]
    View4D<StorageReal> ni;       // P3 total ice number concentration [kg^-1]

    // Optional Stage-B 2nd P3 ice category (dense graupel/hail); 0 B VRAM unless enable_p3_2cat_ice == true
    View4D<StorageReal> qi2;   // Cat-2 total ice mass mixing ratio [kg kg^-1]
    View4D<StorageReal> qir2;  // Cat-2 rime ice mass mixing ratio [kg kg^-1]
    View4D<StorageReal> bir2;  // Cat-2 rime ice volume mixing ratio [m^3 kg^-1]
    View4D<StorageReal> ni2;   // Cat-2 total ice number concentration [kg^-1]

    // Optional W3.3A 3-moment P3 6th-moment ice reflectivity mixing ratio (Milbrandt et al. 2021, JAS):
    // Exact SI units [m^6 kg^-1]: Z_i = (1 / rho_air) * integral_0^inf D^6 N(D) dD (spans ~1e-29..1e-5 m^6 kg^-1,
    // comfortably inside echo::BFloat16's 1e-38..3.4e38 exponent range). 0 B VRAM unless allocate_p3_3mom() called.
    View4D<StorageReal> zi1;   // Cat-1 6th-moment ice reflectivity mixing ratio [m^6 kg^-1]
    View4D<StorageReal> zi2;   // Cat-2 6th-moment ice reflectivity mixing ratio [m^6 kg^-1] (allocated only with 2-cat)

    // Optional W3.3B 1-tracer wildfire smoke mass mixing ratio [kg kg^-1]; 0 B VRAM unless allocate_smoke() called
    View4D<StorageReal> q_smoke;

    // Optional lazy 2D cumulative smoke deposition diagnostics [kg m^-2]; 0 B VRAM unless allocate_smoke_dep() called
    View3D<SolverReal> smoke_wet_dep;  // Cumulative wet-scavenged wildfire smoke [kg m^-2] (FP64-capable for 96 h exactness)
    View3D<SolverReal> smoke_dry_dep;  // Cumulative dry-deposited wildfire smoke [kg m^-2]

    // Subgrid turbulence & diagnostic eddy viscosity (kh computed inline from km / local PBL column)
    View4D<Real> tke;             // Subgrid TKE [m^2 s^-2] (always FP32)
    View4D<StorageReal> km;       // Diagnostic eddy viscosity [m^2 s^-1] (BF16-capable)

    // Cached 3D radiative heating rate d(theta)/dt [K s^-1] (updated every rad_dt; BF16-capable)
    View4D<StorageReal> rad_dth_dt;

    // 2D Surface accumulated precipitation (n_ens, ny_tot, nx_tot)
    View3D<Real> precip_rain;  // Accumulated liquid rain [mm]
    View3D<Real> precip_ice;   // Accumulated frozen precipitation [mm liquid eq.]

    // Preallocated sparse active-column worklist for warp-coherent P3 microphysics (n_ens * ny * nx)
    View1D<int> p3_active_flags;
    View1D<int64_t> p3_active_cols;

    // Lazy J-slab buffer (<= 33 x nz x (nx_tot+1)) for rotationally symmetric OGWD (0 B on flat domains)
    View3D<Real> ogwd_u_slab;

    // Surface, lake/ice, 4-layer soil/snow, and 2m/10m diagnostics
    SurfaceState sfc;

    // Optional time-varying lateral boundary target (RDPS / RAP / RRFS)
    LBCState lbc;

    double sim_time_s = 0.0;   // Elapsed simulation time [s]
    uint32_t p3_sed_step = 0u; // Host step counter for BF16 slow-CFL sedimentation QSR (0 B GPU VRAM)

    State() = default;

    explicit State(const GridConfig& cfg)
        : n_ens(cfg.n_ens), nz(cfg.nz), ny_tot(cfg.ny_tot()), nx_tot(cfg.nx_tot()),
          sfc(cfg), lbc(cfg) {
        u       = View4D<Real>("state.u", n_ens, nz, ny_tot, nx_tot + 1);
        v       = View4D<Real>("state.v", n_ens, nz, ny_tot + 1, nx_tot);
        w       = View4D<Real>("state.w", n_ens, nz + 1, ny_tot, nx_tot);
        theta_p = View4D<Real>("state.theta_p", n_ens, nz, ny_tot, nx_tot);
        pi_p    = View4D<Real>("state.pi_p", n_ens, nz, ny_tot, nx_tot);

        qv  = View4D<Real>("state.qv", n_ens, nz, ny_tot, nx_tot);
        qc  = View4D<StorageReal>("state.qc", n_ens, nz, ny_tot, nx_tot);
        nc  = View4D<StorageReal>("state.nc", n_ens, nz, ny_tot, nx_tot);
        qr  = View4D<StorageReal>("state.qr", n_ens, nz, ny_tot, nx_tot);
        nr  = View4D<StorageReal>("state.nr", n_ens, nz, ny_tot, nx_tot);
        qi  = View4D<StorageReal>("state.qi", n_ens, nz, ny_tot, nx_tot);
        qir = View4D<StorageReal>("state.qir", n_ens, nz, ny_tot, nx_tot);
        bir = View4D<StorageReal>("state.bir", n_ens, nz, ny_tot, nx_tot);
        ni  = View4D<StorageReal>("state.ni", n_ens, nz, ny_tot, nx_tot);

        tke = View4D<Real>("state.tke", n_ens, nz, ny_tot, nx_tot);
        km  = View4D<StorageReal>("state.km", n_ens, nz, ny_tot, nx_tot);
        rad_dth_dt = View4D<StorageReal>("state.rad_dth_dt", n_ens, nz, ny_tot, nx_tot);

        precip_rain = View3D<Real>("state.precip_rain", n_ens, ny_tot, nx_tot);
        precip_ice  = View3D<Real>("state.precip_ice", n_ens, ny_tot, nx_tot);

        const int64_t n_cols = static_cast<int64_t>(n_ens) * cfg.ny * cfg.nx;
        p3_active_flags = View1D<int>("state.p3_flags", n_cols);
        p3_active_cols  = View1D<int64_t>("state.p3_active", n_cols);

        zero();
    }

    State(const GridConfig& cfg, const ModelConfig& mcfg) : State(cfg) {
        if (mcfg.enable_microphysics && mcfg.enable_p3_2cat_ice) {
            enable_p3_2cat_storage();
        }
        if (mcfg.enable_microphysics && mcfg.enable_p3_ice && mcfg.enable_p3_3mom_ice) {
            allocate_p3_3mom();
        }
        if (mcfg.enable_smoke_tracer) {
            allocate_smoke();
        }
    }

    // Idempotent lazy allocation of Stage-B 2nd P3 ice category (0 B VRAM when never called)
    void enable_p3_2cat_storage() {
        if (n_ens <= 0 || nz <= 0 || ny_tot <= 0 || nx_tot <= 0) return;
        if (qi2.size() == 0) {
            qi2  = View4D<StorageReal>("state.qi2", n_ens, nz, ny_tot, nx_tot);
            qir2 = View4D<StorageReal>("state.qir2", n_ens, nz, ny_tot, nx_tot);
            bir2 = View4D<StorageReal>("state.bir2", n_ens, nz, ny_tot, nx_tot);
            ni2  = View4D<StorageReal>("state.ni2", n_ens, nz, ny_tot, nx_tot);
            Kokkos::deep_copy(qi2, StorageReal(0.0f));
            Kokkos::deep_copy(qir2, StorageReal(0.0f));
            Kokkos::deep_copy(bir2, StorageReal(0.0f));
            Kokkos::deep_copy(ni2, StorageReal(0.0f));
        }
        if (has_p3_3mom() && zi2.size() == 0) {
            zi2 = View4D<StorageReal>("state.zi2", n_ens, nz, ny_tot, nx_tot);
            Kokkos::deep_copy(zi2, StorageReal(0.0f));
        }
    }

    bool has_p3_2cat() const { return qi2.size() > 0; }

    // Idempotent lazy allocation of W3.3A 3-moment P3 6th-moment ice reflectivity zi1 (and zi2 if 2-cat active).
    // 0 B VRAM when never called; +1 StorageReal/cell (1-cat) or +2 StorageReal/cell (2-cat).
    void allocate_p3_3mom() {
        if (n_ens <= 0 || nz <= 0 || ny_tot <= 0 || nx_tot <= 0) return;
        if (zi1.size() == 0) {
            zi1 = View4D<StorageReal>("state.zi1", n_ens, nz, ny_tot, nx_tot);
            Kokkos::deep_copy(zi1, StorageReal(0.0f));
        }
        if (has_p3_2cat() && zi2.size() == 0) {
            zi2 = View4D<StorageReal>("state.zi2", n_ens, nz, ny_tot, nx_tot);
            Kokkos::deep_copy(zi2, StorageReal(0.0f));
        }
    }

    bool has_p3_3mom() const { return zi1.size() > 0; }
    bool has_p3_3mom_cat2() const { return zi2.size() > 0; }

    // Idempotent lazy allocation of W3.3B 1-tracer wildfire smoke mass mixing ratio q_smoke [kg kg^-1].
    // 0 B VRAM when never called; +1 StorageReal/cell (+2 B/cell in BF16, +4 B/cell in FP32).
    void allocate_smoke() {
        if (q_smoke.size() > 0 || n_ens <= 0 || nz <= 0 || ny_tot <= 0 || nx_tot <= 0) return;
        q_smoke = View4D<StorageReal>("state.q_smoke", n_ens, nz, ny_tot, nx_tot);
        Kokkos::deep_copy(q_smoke, StorageReal(0.0f));
    }

    bool has_smoke() const { return q_smoke.size() > 0; }

    // Optional lazy allocation of 2D cumulative smoke wet/dry deposition diagnostics [kg m^-2] (0 B when unused)
    void allocate_smoke_dep() {
        if (smoke_wet_dep.size() > 0 || n_ens <= 0 || ny_tot <= 0 || nx_tot <= 0) return;
        smoke_wet_dep = View3D<SolverReal>("state.smoke_wet_dep", n_ens, ny_tot, nx_tot);
        smoke_dry_dep = View3D<SolverReal>("state.smoke_dry_dep", n_ens, ny_tot, nx_tot);
        Kokkos::deep_copy(smoke_wet_dep, SolverReal(0.0));
        Kokkos::deep_copy(smoke_dry_dep, SolverReal(0.0));
    }

    bool has_smoke_dep() const { return smoke_wet_dep.size() > 0; }

    // Layer-1 centralized P3 hydrometeor moment visitor (visits all allocated StorageReal P3 moments
    // so advection, DA, morphing, and LETKF never silently drop optional 2-cat / 3-mom fields).
    template <typename Fn>
    void for_each_p3_moment(Fn&& fn) {
        fn(qc, "qc");
        fn(nc, "nc");
        fn(qr, "qr");
        fn(nr, "nr");
        fn(qi, "qi");
        fn(qir, "qir");
        fn(bir, "bir");
        fn(ni, "ni");
        if (has_p3_2cat()) {
            fn(qi2, "qi2");
            fn(qir2, "qir2");
            fn(bir2, "bir2");
            fn(ni2, "ni2");
        }
        if (has_p3_3mom()) {
            fn(zi1, "zi1");
            if (has_p3_3mom_cat2()) {
                fn(zi2, "zi2");
            }
        }
    }

    template <typename Fn>
    void for_each_p3_moment(Fn&& fn) const {
        fn(qc, "qc");
        fn(nc, "nc");
        fn(qr, "qr");
        fn(nr, "nr");
        fn(qi, "qi");
        fn(qir, "qir");
        fn(bir, "bir");
        fn(ni, "ni");
        if (has_p3_2cat()) {
            fn(qi2, "qi2");
            fn(qir2, "qir2");
            fn(bir2, "bir2");
            fn(ni2, "ni2");
        }
        if (has_p3_3mom()) {
            fn(zi1, "zi1");
            if (has_p3_3mom_cat2()) {
                fn(zi2, "zi2");
            }
        }
    }

    // Layer-1 centralized prognostic StorageReal tracer visitor (all allocated P3 moments + optional q_smoke).
    template <typename Fn>
    void for_each_prog_tracer(Fn&& fn) {
        for_each_p3_moment(fn);
        if (has_smoke()) {
            fn(q_smoke, "q_smoke");
        }
    }

    template <typename Fn>
    void for_each_prog_tracer(Fn&& fn) const {
        for_each_p3_moment(fn);
        if (has_smoke()) {
            fn(q_smoke, "q_smoke");
        }
    }

    // Zero all per-cycle precipitation & smoke deposition accumulators (e.g. on --restart-in handoff).
    void zero_cycle_accumulators() {
        if (precip_rain.size() > 0) Kokkos::deep_copy(precip_rain, Real(0.0));
        if (precip_ice.size() > 0) Kokkos::deep_copy(precip_ice, Real(0.0));
        if (sfc.step_precip_rain.size() > 0) Kokkos::deep_copy(sfc.step_precip_rain, Real(0.0));
        if (sfc.step_precip_ice.size() > 0) Kokkos::deep_copy(sfc.step_precip_ice, Real(0.0));
        if (has_smoke_dep()) {
            Kokkos::deep_copy(smoke_wet_dep, SolverReal(0.0));
            Kokkos::deep_copy(smoke_dry_dep, SolverReal(0.0));
        }
    }

    void zero() {
        sim_time_s = 0.0;
        p3_sed_step = 0u;
        Kokkos::deep_copy(u, Real(0.0));
        Kokkos::deep_copy(v, Real(0.0));
        Kokkos::deep_copy(w, Real(0.0));
        Kokkos::deep_copy(theta_p, Real(0.0));
        Kokkos::deep_copy(pi_p, Real(0.0));
        Kokkos::deep_copy(qv, Real(0.0));
        Kokkos::deep_copy(qc, StorageReal(0.0f));
        Kokkos::deep_copy(nc, StorageReal(0.0f));
        Kokkos::deep_copy(qr, StorageReal(0.0f));
        Kokkos::deep_copy(nr, StorageReal(0.0f));
        Kokkos::deep_copy(qi, StorageReal(0.0f));
        Kokkos::deep_copy(qir, StorageReal(0.0f));
        Kokkos::deep_copy(bir, StorageReal(0.0f));
        Kokkos::deep_copy(ni, StorageReal(0.0f));
        if (has_p3_2cat()) {
            Kokkos::deep_copy(qi2, StorageReal(0.0f));
            Kokkos::deep_copy(qir2, StorageReal(0.0f));
            Kokkos::deep_copy(bir2, StorageReal(0.0f));
            Kokkos::deep_copy(ni2, StorageReal(0.0f));
        }
        if (has_p3_3mom()) {
            Kokkos::deep_copy(zi1, StorageReal(0.0f));
            if (zi2.size() > 0) Kokkos::deep_copy(zi2, StorageReal(0.0f));
        }
        if (has_smoke()) {
            Kokkos::deep_copy(q_smoke, StorageReal(0.0f));
        }
        if (has_smoke_dep()) {
            Kokkos::deep_copy(smoke_wet_dep, SolverReal(0.0));
            Kokkos::deep_copy(smoke_dry_dep, SolverReal(0.0));
        }
        Kokkos::deep_copy(tke, Real(0.05));
        Kokkos::deep_copy(km, StorageReal(0.0f));
        Kokkos::deep_copy(rad_dth_dt, StorageReal(0.0f));
        Kokkos::deep_copy(precip_rain, Real(0.0));
        Kokkos::deep_copy(precip_ice, Real(0.0));
    }

    // Initialize qv across all ensemble members from ReferenceState::qv_bar
    void init_moisture_from_ref(const ReferenceState& ref) {
        auto v_qv = qv;
        auto v_qvb = ref.qv_bar;
        Kokkos::parallel_for(
            "state.init_qv",
            make_policy_4d({0, 0, 0, 0}, {n_ens, nz, ny_tot, nx_tot}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) { v_qv(e, k, j, i) = v_qvb(k, j, i); });
    }

    // Exact device memory footprint of State prognostic/diagnostic 4D/3D/queue views in bytes
    size_t memory_bytes() const {
        size_t total = 0;
        // FP32 velocities & core thermodynamic/TKE prognostic views
        total += u.size() * sizeof(Real);
        total += v.size() * sizeof(Real);
        total += w.size() * sizeof(Real);
        total += (theta_p.size() + pi_p.size() + qv.size() + tke.size()) * sizeof(Real);
        // BF16-capable StorageReal views: 8 primary P3 hydrometeors + km + rad_dth_dt + optional 4 Cat-2 ice
        total += (qc.size() + nc.size() + qr.size() + nr.size() +
                  qi.size() + qir.size() + bir.size() + ni.size() +
                  km.size() + rad_dth_dt.size()) * sizeof(StorageReal);
        if (has_p3_2cat()) {
            total += (qi2.size() + qir2.size() + bir2.size() + ni2.size()) * sizeof(StorageReal);
        }
        if (has_p3_3mom()) {
            total += (zi1.size() + zi2.size()) * sizeof(StorageReal);
        }
        if (has_smoke()) {
            total += q_smoke.size() * sizeof(StorageReal);
        }
        // Surface precip accumulators, optional smoke dep accumulators, P3 worklist, and lazy OGWD slab
        total += (precip_rain.size() + precip_ice.size() + ogwd_u_slab.size()) * sizeof(Real);
        total += (smoke_wet_dep.size() + smoke_dry_dep.size()) * sizeof(SolverReal);
        total += p3_active_flags.size() * sizeof(int);
        total += p3_active_cols.size() * sizeof(int64_t);
        return total;
    }

    // Device memory footprint in MiB
    double memory_mb() const {
        return static_cast<double>(memory_bytes()) / (1024.0 * 1024.0);
    }
};

// Reusable RK3 tendencies, pre-factored static HEVI LU tables, and acoustic scratch buffers
// (allocated once at startup; zero per-step malloc and 14 fewer 4D hydrometeor buffers via Stage-3 fusion!)
struct DycoreWorkspace {
    // Saved time-level n state for Wicker-Skamarock RK3 (dynamics + buoyancy-coupled qv only)
    View4D<Real> u_n, v_n, w_n, theta_n, pi_n, qv_n;

    // Slow tendencies R_* computed at RK3 star state (BF16-capable StorageReal halves tendency VRAM & BW!)
    View4D<StorageReal> ru, rv, rw, rtheta, rpi, rqv;

    // Reusable 1-field scratch for Stage-3-only fused hydrometeor advection (replaces 14 4D arrays!)
    View4D<Real> hydro_tmp;

    // Acoustic scratch: contravariant vertical velocity Omega and divergence-damped pi_dag
    View4D<Real> omega;
    View4D<Real> pi_dag;

    // Upper-lid Klemp implicit Rayleigh damping coefficient gamma_ray(k, j, i) [s^-1]
    View3D<Real> rayleigh_gamma;

    // Lateral Davies relaxation weights (ny_tot, nx_tot) in [0, 1]
    View2D<Real> davies_weight;

    // Pre-factored static HEVI tridiagonal LU tables (shared across all ensemble members in L2!)
    // Eliminates all inner-loop divisions, rho*thv*jac recomputations, and 6 KB/thread CUDA stack spills.
    double hevi_cached_dtau = -1.0;
    View3D<SolverReal> hevi_M;       // (nz + 1, ny_tot, nx_tot) face mass weight (rho_bar * thv_bar)
    View3D<SolverReal> hevi_A;       // (nz,     ny_tot, nx_tot) cp * thv_w / dz_w
    View3D<SolverReal> hevi_B;       // (nz,     ny_tot, nx_tot) (Rd/cv) * pi_bar / (rho_bar * thv_bar * dz_s)
    View3D<SolverReal> hevi_a;       // (nz,     ny_tot, nx_tot) lower tridiagonal subdiagonal a_k
    View3D<SolverReal> hevi_cp;      // (nz,     ny_tot, nx_tot) pre-factored Thomas c'_k
    View3D<SolverReal> hevi_inv_den; // (nz,     ny_tot, nx_tot) pre-factored Thomas 1 / (b_k - a_k * c'_{k-1})
    View3D<SolverReal> hevi_c_top;   // (nz,     ny_tot, nx_tot) c_{nz-1} for upper boundary (0 when w_top=0)
    View3D<Real> rthj_e;             // (nz, ny_tot, nx_tot) face ratio (rthj)_{i+1/2} / (rthj)_i
    View3D<Real> rthj_w;             // (nz, ny_tot, nx_tot) face ratio (rthj)_{i-1/2} / (rthj)_i
    View3D<Real> rthj_n;             // (nz, ny_tot, nx_tot) face ratio (rthj)_{j+1/2} / (rthj)_j
    View3D<Real> rthj_s;             // (nz, ny_tot, nx_tot) face ratio (rthj)_{j-1/2} / (rthj)_j

    DycoreWorkspace() = default;

    explicit DycoreWorkspace(const GridConfig& cfg) {
        const int ne = cfg.n_ens;
        const int nz = cfg.nz;
        const int ny = cfg.ny_tot();
        const int nx = cfg.nx_tot();

        u_n     = View4D<Real>("ws.u_n", ne, nz, ny, nx + 1);
        v_n     = View4D<Real>("ws.v_n", ne, nz, ny + 1, nx);
        w_n     = View4D<Real>("ws.w_n", ne, nz + 1, ny, nx);
        theta_n = View4D<Real>("ws.theta_n", ne, nz, ny, nx);
        pi_n    = View4D<Real>("ws.pi_n", ne, nz, ny, nx);
        qv_n    = View4D<Real>("ws.qv_n", ne, nz, ny, nx);

        ru     = View4D<StorageReal>("ws.ru", ne, nz, ny, nx + 1);
        rv     = View4D<StorageReal>("ws.rv", ne, nz, ny + 1, nx);
        rw     = View4D<StorageReal>("ws.rw", ne, nz + 1, ny, nx);
        rtheta = View4D<StorageReal>("ws.rtheta", ne, nz, ny, nx);
        rpi    = View4D<StorageReal>("ws.rpi", ne, nz, ny, nx);
        rqv    = View4D<StorageReal>("ws.rqv", ne, nz, ny, nx);

        hydro_tmp = View4D<Real>("ws.hydro_tmp", ne, nz, ny, nx);

        omega  = View4D<Real>("ws.omega", ne, nz + 1, ny, nx);
        pi_dag = View4D<Real>("ws.pi_dag", ne, nz, ny, nx);

        rayleigh_gamma = View3D<Real>("ws.rayleigh_gamma", nz + 1, ny, nx);
        davies_weight  = View2D<Real>("ws.davies_weight", ny, nx);

        hevi_M       = View3D<SolverReal>("ws.hevi_M", nz + 1, ny, nx);
        hevi_A       = View3D<SolverReal>("ws.hevi_A", nz, ny, nx);
        hevi_B       = View3D<SolverReal>("ws.hevi_B", nz, ny, nx);
        hevi_a       = View3D<SolverReal>("ws.hevi_a", nz, ny, nx);
        hevi_cp      = View3D<SolverReal>("ws.hevi_cp", nz, ny, nx);
        hevi_inv_den = View3D<SolverReal>("ws.hevi_inv_den", nz, ny, nx);
        hevi_c_top   = View3D<SolverReal>("ws.hevi_c_top", nz, ny, nx);

        rthj_e = View3D<Real>("ws.rthj_e", nz, ny, nx);
        rthj_w = View3D<Real>("ws.rthj_w", nz, ny, nx);
        rthj_n = View3D<Real>("ws.rthj_n", nz, ny, nx);
        rthj_s = View3D<Real>("ws.rthj_s", nz, ny, nx);
    }
};

}  // namespace echo
