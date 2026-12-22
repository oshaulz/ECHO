#include "physics/microphysics/p3.hpp"
#include "physics/microphysics/p3_column.hpp"
#include "physics/surface/surface_column.hpp"
#include "ensemble/stochastic.hpp"

#include <type_traits>

namespace echo::microphysics {

namespace {

struct State4DP3Column {
    int e, j, i;
    bool accum_snow;
    bool has_smoke_dep;
    bool use_spp;
    ensemble::SPPFields spp;
    View4D<Real> v_thp, v_pip, v_w;
    View4D<Real> v_qv;
    View4D<StorageReal> v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni;
    View4D<StorageReal> v_qi2, v_qir2, v_bir2, v_ni2;
    View4D<StorageReal> v_zi1, v_zi2;
    View4D<StorageReal> v_q_smoke;
    View3D<Real> v_pr_rain, v_pr_ice, v_snow_swe;
    View3D<SolverReal> v_smoke_wet_dep, v_smoke_dry_dep;
    View4D<Real> v_t_soil, v_q_soil;
    View2D<Real> v_land_mask;
    View2D<int>  v_soil_type;
    ReferenceState::RefView v_th_bar, v_pi_bar, v_rho_bar;
    Grid::MetricView v_dz_s;

    ECHO_INLINE Real& thp(int k) { return v_thp(e, k, j, i); }
    ECHO_INLINE Real  pip(int k) const { return v_pip(e, k, j, i); }
    ECHO_INLINE Real  w_half(int k) const { return v_w(e, k, j, i); }

    ECHO_INLINE Real& qv(int k)  { return v_qv(e, k, j, i); }
    ECHO_INLINE StorageReal& qc(int k)  { return v_qc(e, k, j, i); }
    ECHO_INLINE StorageReal& nc(int k)  { return v_nc(e, k, j, i); }
    ECHO_INLINE StorageReal& qr(int k)  { return v_qr(e, k, j, i); }
    ECHO_INLINE StorageReal& nr(int k)  { return v_nr(e, k, j, i); }
    ECHO_INLINE StorageReal& qi(int k)  { return v_qi(e, k, j, i); }
    ECHO_INLINE StorageReal& qir(int k) { return v_qir(e, k, j, i); }
    ECHO_INLINE StorageReal& bir(int k) { return v_bir(e, k, j, i); }
    ECHO_INLINE StorageReal& ni(int k)  { return v_ni(e, k, j, i); }

    ECHO_INLINE Real get_qi2(int k)  const { return static_cast<Real>(v_qi2(e, k, j, i)); }
    ECHO_INLINE Real get_qir2(int k) const { return static_cast<Real>(v_qir2(e, k, j, i)); }
    ECHO_INLINE Real get_bir2(int k) const { return static_cast<Real>(v_bir2(e, k, j, i)); }
    ECHO_INLINE Real get_ni2(int k)  const { return static_cast<Real>(v_ni2(e, k, j, i)); }
    ECHO_INLINE void set_ice2(int k, Real qi2_v, Real qir2_v, Real bir2_v, Real ni2_v) {
        v_qi2(e, k, j, i)  = StorageReal(qi2_v);
        v_qir2(e, k, j, i) = StorageReal(qir2_v);
        v_bir2(e, k, j, i) = StorageReal(bir2_v);
        v_ni2(e, k, j, i)  = StorageReal(ni2_v);
    }

    ECHO_INLINE Real get_zi1(int k) const { return static_cast<Real>(v_zi1(e, k, j, i)); }
    ECHO_INLINE void set_zi1(int k, Real zi1_v) { v_zi1(e, k, j, i) = StorageReal(zi1_v); }
    ECHO_INLINE Real get_zi2(int k) const { return static_cast<Real>(v_zi2(e, k, j, i)); }
    ECHO_INLINE void set_zi2(int k, Real zi2_v) { v_zi2(e, k, j, i) = StorageReal(zi2_v); }

    ECHO_INLINE Real get_q_smoke(int k) const { return static_cast<Real>(v_q_smoke(e, k, j, i)); }
    ECHO_INLINE void set_q_smoke(int k, Real qs_v) { v_q_smoke(e, k, j, i) = StorageReal(qs_v); }
    ECHO_INLINE void add_smoke_wet_dep(SolverReal dkg_m2) {
        if (has_smoke_dep) v_smoke_wet_dep(e, j, i) += dkg_m2;
    }
    ECHO_INLINE void add_smoke_dry_dep(SolverReal dkg_m2) {
        if (has_smoke_dep) v_smoke_dry_dep(e, j, i) += dkg_m2;
    }

    ECHO_INLINE Real th_bar(int k) const  { return v_th_bar(k, j, i); }
    ECHO_INLINE Real pi_bar(int k) const  { return v_pi_bar(k, j, i); }
    ECHO_INLINE Real rho_bar(int k) const { return v_rho_bar(k, j, i); }
    ECHO_INLINE Real dz_s(int k) const    { return v_dz_s(k, j, i); }

    ECHO_INLINE Real land_frac() const { return v_land_mask(j, i); }
    ECHO_INLINE Real spp_p3_rime() const { return use_spp ? spp.p3_rime(e, j, i) : Real(1.0); }
    ECHO_INLINE Real spp_p3_auto() const { return use_spp ? spp.p3_auto(e, j, i) : Real(1.0); }
    ECHO_INLINE void add_precip_rain(Real dmm) {
        v_pr_rain(e, j, i) += dmm;
        if (accum_snow && dmm > Real(0.0)) {
            const Real fl = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), v_land_mask(j, i)));
            if (fl > Real(0.01) && v_snow_swe(e, j, i) < Real(12.5) &&
                v_t_soil(e, 0, j, i) > static_cast<Real>(phys::T0) &&
                v_q_soil(e, 0, j, i) > Real(0.0)) {
                const auto sp = surface::usda_soil_props(v_soil_type(j, i));
                const Real q0 = v_q_soil(e, 0, j, i);
                v_q_soil(e, 0, j, i) = Kokkos::max(Kokkos::min(q0, sp.theta_wilt),
                                                   Kokkos::min(sp.theta_sat, q0 + dmm / Real(100.0)));
            }
        }
    }
    ECHO_INLINE void add_precip_ice(Real dmm)  {
        v_pr_ice(e, j, i) += dmm;
        if (accum_snow && dmm > Real(0.0)) {
            Real fl = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), v_land_mask(j, i)));
            if (fl > Real(1.0e-4)) v_snow_swe(e, j, i) += dmm * fl;
        }
    }
};

template <bool Enable2Cat, bool Enable3Mom, bool EnableSmoke>
void dispatch_p3_columns(const char* label, int64_t n_active,
                         int nx, int ny, int nz, int ng,
                         double dt, bool enable_ice, Real nc0, bool smoke_ccn_fb,
                         bool accum_snow, bool has_smoke_dep,
                         bool use_spp, const ensemble::SPPFields& spp_v,
                         View1D<int64_t> active_cols,
                         View4D<Real> thp, View4D<Real> pip, View4D<Real> w, View4D<Real> qv,
                         View4D<StorageReal> qc, View4D<StorageReal> nc,
                         View4D<StorageReal> qr, View4D<StorageReal> nr,
                         View4D<StorageReal> qi, View4D<StorageReal> qir,
                         View4D<StorageReal> bir, View4D<StorageReal> ni,
                         View4D<StorageReal> qi2, View4D<StorageReal> qir2,
                         View4D<StorageReal> bir2, View4D<StorageReal> ni2,
                         View4D<StorageReal> zi1, View4D<StorageReal> zi2,
                         View4D<StorageReal> q_smoke,
                         View3D<Real> pr_rain, View3D<Real> pr_ice, View3D<Real> snow_swe,
                         View3D<SolverReal> smoke_wet_dep, View3D<SolverReal> smoke_dry_dep,
                         View4D<Real> t_soil, View4D<Real> q_soil,
                         View2D<Real> land_mask, View2D<int> soil_type,
                         ReferenceState::RefView th_bar, ReferenceState::RefView pi_bar,
                         ReferenceState::RefView rho_bar, Grid::MetricView dz_s) {
    const int64_t ny_nx = static_cast<int64_t>(ny) * nx;
    Kokkos::parallel_for(
        label, Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_active),
        KOKKOS_LAMBDA(int64_t a) {
            const int64_t idx = active_cols(a);
            const int i_loc   = static_cast<int>(idx % nx);
            const int j_loc   = static_cast<int>((idx / nx) % ny);
            const int e       = static_cast<int>(idx / ny_nx);
            const int j       = ng + j_loc;
            const int i       = ng + i_loc;

            State4DP3Column col{
                e, j, i, accum_snow, has_smoke_dep, use_spp, spp_v,
                thp, pip, w,
                qv, qc, nc, qr, nr, qi, qir, bir, ni,
                qi2, qir2, bir2, ni2,
                zi1, zi2, q_smoke,
                pr_rain, pr_ice, snow_swe,
                smoke_wet_dep, smoke_dry_dep,
                t_soil, q_soil, land_mask, soil_type,
                th_bar, pi_bar, rho_bar, dz_s
            };
            step_p3_column<Enable2Cat, Enable3Mom, EnableSmoke>(
                col, nz, dt, enable_ice, nc0, 1, smoke_ccn_fb);
        });
}

}  // namespace

void step_p3(const Grid& grid, const ReferenceState& ref,
             const ModelConfig& mcfg, State& state, double dt,
             const ensemble::SPPFields* spp) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const bool use_spp = (spp != nullptr && spp->allocated());
    const ensemble::SPPFields spp_v = use_spp ? *spp : ensemble::SPPFields{};

    const bool enable_ice = mcfg.enable_p3_ice;
    if (enable_ice && mcfg.enable_p3_2cat_ice && !state.has_p3_2cat()) {
        state.enable_p3_2cat_storage();
    }
    const bool enable_2cat = enable_ice && mcfg.enable_p3_2cat_ice && state.has_p3_2cat();
    if (enable_ice && mcfg.enable_p3_3mom_ice && !state.has_p3_3mom()) {
        state.allocate_p3_3mom();
    }
    const bool enable_3mom = enable_ice && mcfg.enable_p3_3mom_ice && state.has_p3_3mom() &&
                             (!enable_2cat || state.has_p3_3mom_cat2());
    if (mcfg.enable_smoke_tracer && !state.has_smoke()) {
        state.allocate_smoke();
    }
    const bool enable_smoke = mcfg.enable_smoke_tracer && state.has_smoke();
    const bool smoke_ccn_fb = enable_smoke && mcfg.smoke_ccn_feedback;
    const bool has_smoke_dep = enable_smoke && state.has_smoke_dep();
    const bool accum_snow = mcfg.enable_surface;
    const Real nc0 = static_cast<Real>(mcfg.p3_nc0);

    auto thp = state.theta_p;
    auto pip = state.pi_p;
    auto w   = state.w;
    auto qv  = state.qv;
    auto qc  = state.qc;
    auto nc  = state.nc;
    auto qr  = state.qr;
    auto nr  = state.nr;
    auto qi  = state.qi;
    auto qir = state.qir;
    auto bir = state.bir;
    auto ni  = state.ni;
    auto qi2  = state.qi2;
    auto qir2 = state.qir2;
    auto bir2 = state.bir2;
    auto ni2  = state.ni2;
    auto zi1  = state.zi1;
    auto zi2  = state.zi2;
    auto q_smoke = state.q_smoke;
    auto pr_rain   = state.precip_rain;
    auto pr_ice    = state.precip_ice;
    auto snow_swe  = state.sfc.snow_swe;
    auto smoke_wet_dep = state.smoke_wet_dep;
    auto smoke_dry_dep = state.smoke_dry_dep;
    auto t_soil    = state.sfc.t_soil;
    auto q_soil    = state.sfc.q_soil;
    auto land_mask = state.sfc.land_mask;
    auto soil_type = state.sfc.soil_type;

    auto th_bar  = ref.theta_bar;
    auto pi_bar  = ref.pi_bar;
    auto rho_bar = ref.rho_bar;
    auto dz_s    = grid.dz_s;

    constexpr Real q_tiny       = Real(1.0e-12);
    constexpr Real q_smoke_tiny = Real(1.0e-20);
    constexpr Real p0_r         = static_cast<Real>(phys::p0);

    // Sparse Active-Column Compaction (eliminates CUDA clear-sky warp divergence)
    const int64_t ny_nx  = static_cast<int64_t>(ny) * nx;
    const int64_t n_cols = static_cast<int64_t>(ne) * ny_nx;
    auto active_flags = state.p3_active_flags;
    auto active_cols  = state.p3_active_cols;

    Kokkos::parallel_for(
        "microphysics.p3_mark_active", Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_cols),
        KOKKOS_LAMBDA(int64_t idx) {
            const int i_loc = static_cast<int>(idx % nx);
            const int j_loc = static_cast<int>((idx / nx) % ny);
            const int e     = static_cast<int>(idx / ny_nx);
            const int j     = ng + j_loc;
            const int i     = ng + i_loc;

            int active = 0;
            if (enable_smoke && static_cast<Real>(q_smoke(e, 0, j, i)) > q_smoke_tiny) {
                active = 1;
            }
            for (int k = 0; k < nz && active == 0; ++k) {
                Real qc_k  = static_cast<Real>(qc(e, k, j, i));
                Real qr_k  = static_cast<Real>(qr(e, k, j, i));
                Real qi_k  = enable_ice ? static_cast<Real>(qi(e, k, j, i)) : Real(0.0);
                Real qi2_k = enable_2cat ? static_cast<Real>(qi2(e, k, j, i)) : Real(0.0);
                if (qc_k > q_tiny || qr_k > q_tiny || qi_k > q_tiny || qi2_k > q_tiny) {
                    active = 1;
                    break;
                }
                Real qv_k = qv(e, k, j, i);
                if (qv_k > Real(1.0e-6)) {
                    Real pi_tot = Kokkos::max(Real(0.05), pi_bar(k, j, i) + pip(e, k, j, i));
                    Real p_tot  = fast_p_from_pi(pi_tot, p0_r);
                    Real T      = (th_bar(k, j, i) + thp(e, k, j, i)) * pi_tot;
                    if (qv_k > qsat_from_es(esat_liquid(T), p_tot)) {
                        active = 1;
                        break;
                    }
                    if (enable_ice && T < Real(268.15) &&
                        qv_k > Real(1.15) * qsat_from_es(esat_ice(T), p_tot)) {
                        active = 1;
                        break;
                    }
                }
            }
            active_flags(idx) = active;
        });

    int64_t n_active = 0;
    Kokkos::parallel_scan(
        "microphysics.p3_compact", Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_cols),
        KOKKOS_LAMBDA(int64_t idx, int64_t& running, bool final_pass) {
            int f = active_flags(idx);
            if (final_pass && f != 0) {
                active_cols(running) = idx;
            }
            running += f;
        },
        n_active);

    if (n_active == 0) return;

    // Dense 1D launch over active columns (dedicated template instantiations -> 0 extra regs when OFF!)
    const int mode = (enable_2cat ? 4 : 0) | (enable_3mom ? 2 : 0) | (enable_smoke ? 1 : 0);
    auto run_dispatch = [&](auto tag_2c, auto tag_3m, auto tag_sm, const char* lbl) {
        dispatch_p3_columns<decltype(tag_2c)::value, decltype(tag_3m)::value, decltype(tag_sm)::value>(
            lbl, n_active, nx, ny, nz, ng, dt, enable_ice, nc0, smoke_ccn_fb,
            accum_snow, has_smoke_dep, use_spp, spp_v, active_cols,
            thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni,
            qi2, qir2, bir2, ni2, zi1, zi2, q_smoke,
            pr_rain, pr_ice, snow_swe, smoke_wet_dep, smoke_dry_dep,
            t_soil, q_soil, land_mask, soil_type,
            th_bar, pi_bar, rho_bar, dz_s);
    };
    using F = std::false_type;
    using T = std::true_type;
    switch (mode) {
        case 0: run_dispatch(F{}, F{}, F{}, "microphysics.p3_column"); break;
        case 1: run_dispatch(F{}, F{}, T{}, "microphysics.p3_column_smoke"); break;
        case 2: run_dispatch(F{}, T{}, F{}, "microphysics.p3_column_3m"); break;
        case 3: run_dispatch(F{}, T{}, T{}, "microphysics.p3_column_3m_smoke"); break;
        case 4: run_dispatch(T{}, F{}, F{}, "microphysics.p3_column_2cat"); break;
        case 5: run_dispatch(T{}, F{}, T{}, "microphysics.p3_column_2cat_smoke"); break;
        case 6: run_dispatch(T{}, T{}, F{}, "microphysics.p3_column_2cat_3m"); break;
        case 7: run_dispatch(T{}, T{}, T{}, "microphysics.p3_column_2cat_3m_smoke"); break;
        default: break;
    }
}

}  // namespace echo::microphysics
