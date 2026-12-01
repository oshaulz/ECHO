#include "physics/microphysics/p3.hpp"
#include "physics/microphysics/p3_column.hpp"

namespace echo::microphysics {

namespace {

struct State4DP3Column {
    int e, j, i;
    bool accum_snow;
    View4D<Real> v_thp, v_pip, v_w;
    View4D<Real> v_qv, v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni;
    View3D<Real> v_pr_rain, v_pr_ice, v_snow_swe;
    View2D<Real> v_land_mask;
    ReferenceState::RefView v_th_bar, v_pi_bar, v_rho_bar;
    Grid::MetricView v_dz_s;

    ECHO_INLINE Real& thp(int k) { return v_thp(e, k, j, i); }
    ECHO_INLINE Real  pip(int k) const { return v_pip(e, k, j, i); }
    ECHO_INLINE Real  w_half(int k) const { return v_w(e, k, j, i); }

    ECHO_INLINE Real& qv(int k)  { return v_qv(e, k, j, i); }
    ECHO_INLINE Real& qc(int k)  { return v_qc(e, k, j, i); }
    ECHO_INLINE Real& nc(int k)  { return v_nc(e, k, j, i); }
    ECHO_INLINE Real& qr(int k)  { return v_qr(e, k, j, i); }
    ECHO_INLINE Real& nr(int k)  { return v_nr(e, k, j, i); }
    ECHO_INLINE Real& qi(int k)  { return v_qi(e, k, j, i); }
    ECHO_INLINE Real& qir(int k) { return v_qir(e, k, j, i); }
    ECHO_INLINE Real& bir(int k) { return v_bir(e, k, j, i); }
    ECHO_INLINE Real& ni(int k)  { return v_ni(e, k, j, i); }

    ECHO_INLINE Real th_bar(int k) const  { return v_th_bar(k, j, i); }
    ECHO_INLINE Real pi_bar(int k) const  { return v_pi_bar(k, j, i); }
    ECHO_INLINE Real rho_bar(int k) const { return v_rho_bar(k, j, i); }
    ECHO_INLINE Real dz_s(int k) const    { return v_dz_s(k, j, i); }

    ECHO_INLINE Real land_frac() const { return v_land_mask(j, i); }
    ECHO_INLINE void add_precip_rain(Real dmm) { v_pr_rain(e, j, i) += dmm; }
    ECHO_INLINE void add_precip_ice(Real dmm)  {
        v_pr_ice(e, j, i) += dmm;
        if (accum_snow && dmm > Real(0.0)) {
            Real fl = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), v_land_mask(j, i)));
            if (fl > Real(1.0e-4)) v_snow_swe(e, j, i) += dmm * fl;
        }
    }
};

}  // namespace

void step_p3(const Grid& grid, const ReferenceState& ref,
             const ModelConfig& mcfg, State& state, double dt) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    const bool enable_ice = mcfg.enable_p3_ice;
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
    auto pr_rain  = state.precip_rain;
    auto pr_ice   = state.precip_ice;
    auto snow_swe = state.sfc.snow_swe;
    auto land_mask = state.sfc.land_mask;

    auto th_bar  = ref.theta_bar;
    auto pi_bar  = ref.pi_bar;
    auto rho_bar = ref.rho_bar;
    auto dz_s    = grid.dz_s;

    constexpr Real q_tiny = Real(1.0e-12);
    constexpr Real p0_r   = static_cast<Real>(phys::p0);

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
            for (int k = 0; k < nz; ++k) {
                Real qc_k = qc(e, k, j, i);
                Real qr_k = qr(e, k, j, i);
                Real qi_k = enable_ice ? qi(e, k, j, i) : Real(0.0);
                if (qc_k > q_tiny || qr_k > q_tiny || qi_k > q_tiny) {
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
                        qv_k > Real(1.08) * qsat_from_es(esat_ice(T), p_tot)) {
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

    // Dense 1D launch over active columns delegating to the shared ECHO_INLINE P3 column kernel
    Kokkos::parallel_for(
        "microphysics.p3_column", Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_active),
        KOKKOS_LAMBDA(int64_t a) {
            const int64_t idx = active_cols(a);
            const int i_loc   = static_cast<int>(idx % nx);
            const int j_loc   = static_cast<int>((idx / nx) % ny);
            const int e       = static_cast<int>(idx / ny_nx);
            const int j     = ng + j_loc;
            const int i     = ng + i_loc;

            State4DP3Column col{
                e, j, i, accum_snow,
                thp, pip, w,
                qv, qc, nc, qr, nr, qi, qir, bir, ni,
                pr_rain, pr_ice, snow_swe, land_mask,
                th_bar, pi_bar, rho_bar, dz_s
            };
            step_p3_column(col, nz, dt, enable_ice, nc0, 1);
        });
}

}  // namespace echo::microphysics
