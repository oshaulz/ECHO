#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_3d_internal.hpp"
#include "physics/microphysics/p3.hpp"
#include "physics/microphysics/p3_column.hpp"
#include "physics/radiation/radiation.hpp"
#include "physics/radiation/radiation_column.hpp"

namespace echo::ffsl {

using namespace detail;

namespace {

// Column accessor binding ECHO State + Ffsl3D conservative rho_dry to shared ECHO_INLINE step_p3_column
struct Ffsl3DP3Column {
    int e, j_loc, i_loc, j_g, i_g;
    bool accum_snow;
    bool has_smoke_dep;
    bool use_spp;
    echo::ensemble::SPPFields spp;
    View4D<Real> v_thp, v_pip, v_w;
    View4D<Real> v_qv;
    View4D<StorageReal> v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni;
    View4D<StorageReal> v_qi2, v_qir2, v_bir2, v_ni2;
    View4D<StorageReal> v_zi1, v_zi2;
    View4D<StorageReal> v_q_smoke;
    View3D<Real> v_pr_rain, v_pr_ice, v_step_pr_rain, v_step_pr_ice;
    View3D<SolverReal> v_smoke_wet_dep, v_smoke_dry_dep;
    View2D<Real> v_land_mask;
    ReferenceState::RefView v_th_bar, v_pi_bar;
    Grid::MetricView v_dz_s;
    View4D<double> v_rho_dry;

    ECHO_INLINE Real& thp(int k) { return v_thp(e, k, j_g, i_g); }
    ECHO_INLINE Real  pip(int k) const { return v_pip(e, k, j_g, i_g); }
    ECHO_INLINE Real  w_half(int k) const { return v_w(e, k, j_g, i_g); }

    ECHO_INLINE Real& qv(int k)  { return v_qv(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& qc(int k)  { return v_qc(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& nc(int k)  { return v_nc(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& qr(int k)  { return v_qr(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& nr(int k)  { return v_nr(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& qi(int k)  { return v_qi(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& qir(int k) { return v_qir(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& bir(int k) { return v_bir(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& ni(int k)  { return v_ni(e, k, j_g, i_g); }

    ECHO_INLINE Real get_qi2(int k)  const { return static_cast<Real>(v_qi2(e, k, j_g, i_g)); }
    ECHO_INLINE Real get_qir2(int k) const { return static_cast<Real>(v_qir2(e, k, j_g, i_g)); }
    ECHO_INLINE Real get_bir2(int k) const { return static_cast<Real>(v_bir2(e, k, j_g, i_g)); }
    ECHO_INLINE Real get_ni2(int k)  const { return static_cast<Real>(v_ni2(e, k, j_g, i_g)); }
    ECHO_INLINE void set_ice2(int k, Real qi2_v, Real qir2_v, Real bir2_v, Real ni2_v) {
        v_qi2(e, k, j_g, i_g)  = StorageReal(qi2_v);
        v_qir2(e, k, j_g, i_g) = StorageReal(qir2_v);
        v_bir2(e, k, j_g, i_g) = StorageReal(bir2_v);
        v_ni2(e, k, j_g, i_g)  = StorageReal(ni2_v);
    }

    ECHO_INLINE Real get_zi1(int k) const { return static_cast<Real>(v_zi1(e, k, j_g, i_g)); }
    ECHO_INLINE void set_zi1(int k, Real zi1_v) { v_zi1(e, k, j_g, i_g) = StorageReal(zi1_v); }
    ECHO_INLINE Real get_zi2(int k) const { return static_cast<Real>(v_zi2(e, k, j_g, i_g)); }
    ECHO_INLINE void set_zi2(int k, Real zi2_v) { v_zi2(e, k, j_g, i_g) = StorageReal(zi2_v); }

    ECHO_INLINE Real get_q_smoke(int k) const { return static_cast<Real>(v_q_smoke(e, k, j_g, i_g)); }
    ECHO_INLINE void set_q_smoke(int k, Real qs_v) { v_q_smoke(e, k, j_g, i_g) = StorageReal(qs_v); }
    ECHO_INLINE void add_smoke_wet_dep(SolverReal dkg_m2) {
        if (has_smoke_dep) v_smoke_wet_dep(e, j_g, i_g) += dkg_m2;
    }
    ECHO_INLINE void add_smoke_dry_dep(SolverReal dkg_m2) {
        if (has_smoke_dep) v_smoke_dry_dep(e, j_g, i_g) += dkg_m2;
    }

    ECHO_INLINE Real th_bar(int k) const  { return v_th_bar(k, j_g, i_g); }
    ECHO_INLINE Real pi_bar(int k) const  { return v_pi_bar(k, j_g, i_g); }
    ECHO_INLINE Real rho_bar(int k) const { return Kokkos::max(Real(1.0e-5), static_cast<Real>(v_rho_dry(e, k, j_loc, i_loc))); }
    ECHO_INLINE Real dz_s(int k) const    { return v_dz_s(k, j_g, i_g); }

    ECHO_INLINE Real land_frac() const { return v_land_mask(j_g, i_g); }
    ECHO_INLINE uint32_t sed_col_hash() const {
        return echo::microphysics::p3_hash_col_coords(e, j_g, i_g);
    }
    ECHO_INLINE Real spp_p3_rime() const { return use_spp ? spp.p3_rime(e, j_g, i_g) : Real(1.0); }
    ECHO_INLINE Real spp_p3_auto() const { return use_spp ? spp.p3_auto(e, j_g, i_g) : Real(1.0); }
    ECHO_INLINE void add_precip_rain(Real dmm) {
        v_pr_rain(e, j_g, i_g) += dmm;
        if (accum_snow && dmm > Real(0.0)) {
            v_step_pr_rain(e, j_g, i_g) += dmm;
        }
    }
    ECHO_INLINE void add_precip_ice(Real dmm) {
        v_pr_ice(e, j_g, i_g) += dmm;
        if (accum_snow && dmm > Real(0.0)) {
            v_step_pr_ice(e, j_g, i_g) += dmm;
        }
    }
};

static_assert(echo::microphysics::P3ColumnAccessor<Ffsl3DP3Column>,
              "Ffsl3DP3Column must satisfy Layer-1 P3ColumnAccessor contract");

// Exact 2 km surface albedo/emissivity & clear-sky 3D topographic solar slope/sky-view helpers
// shared by smooth-clear-sky 2x2 radiation interpolation and Q-DEIM projection
// (unified via echo::surface::compute_surface_albedo & compute_surface_emissivity!).
ECHO_INLINE void rad2_eval_sfc_props(Real lm, Real icef, Real swe, Real snow_age_d, Real alb_land, Real em_land,
                                     Real& alb_sfc, Real& em_sfc,
                                     Real forest_f = Real(0.0), Real urban_f = Real(0.0),
                                     Real gvf_v = Real(-1.0), Real rho_sn = Real(240.0),
                                     Real mu0 = Real(-1.0)) {
    const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), lm));
    const Real f_ice  = (Real(1.0) - f_land) * Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), icef));
    const Real f_wat  = Kokkos::max(Real(0.0), Real(1.0) - f_land - f_ice);
    alb_sfc = echo::surface::compute_surface_albedo(
        f_land, f_ice, f_wat, alb_land, swe, snow_age_d, forest_f, urban_f, gvf_v, rho_sn, mu0);
    em_sfc = echo::surface::compute_surface_emissivity(
        f_land, f_ice, f_wat, em_land, swe, urban_f);
}

ECHO_INLINE Real rad2_clear_topo_sw_fac(Real slx_raw, Real sly_raw, Real svf_raw,
                                        Real mu0, Real s_e, Real s_n) {
    const Real slx = Kokkos::max(Real(-0.8), Kokkos::min(Real(0.8), slx_raw));
    const Real sly = Kokkos::max(Real(-0.8), Kokkos::min(Real(0.8), sly_raw));
    const Real svf = Kokkos::max(Real(0.55), Kokkos::min(Real(1.0), svf_raw));
    if (slx == Real(0.0) && sly == Real(0.0) && svf >= Real(0.999)) return Real(1.0);
    const Real inv_n   = Real(1.0) / Kokkos::sqrt(Real(1.0) + slx * slx + sly * sly);
    const Real mu_slp  = Kokkos::max(Real(0.0), (mu0 - slx * s_e - sly * s_n) * inv_n);
    const Real dir_fac = Kokkos::max(Real(0.0), Kokkos::min(Real(2.5), mu_slp / Kokkos::max(Real(0.08), mu0)));
    return Real(0.78) * dir_fac + Real(0.22) * svf;
}

// 100% Device-Resident column accessor for full & Q-DEIM radiation via shared ECHO_INLINE compute_radiation_column
struct Ffsl3DRadColumnDev {
    int e, j_g, i_g;
    int samp_idx;  // -1 => direct write to State views; >= 0 => write to Q-DEIM sample buffers
    bool has_2cat;
    bool has_3mom;
    bool has_3mom_c2;
    bool has_smoke;
    bool use_snow_age;
    View4D<Real> v_thp, v_pip, v_qv;
    View4D<StorageReal> v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni;
    View4D<Real> v_tke;
    View4D<StorageReal> v_qi2, v_qir2, v_bir2, v_ni2;
    View4D<StorageReal> v_zi1, v_zi2;
    View4D<StorageReal> v_q_smoke;
    ReferenceState::RefView v_th_bar, v_pi_bar, v_rho_bar;
    Grid::MetricView v_dz_s;
    View2D<Real> v_lat, v_lon, v_land_mask, v_ice_frac, v_alb_land, v_em_land;
    View2D<Real> v_slope_x, v_slope_y, v_sky_view;
    View2D<Real> v_forest_frac, v_urban_frac, v_gvf;
    View3D<Real> v_snow_swe, v_snow_age, v_rho_snow, v_t_skin, v_pblh;
    View4D<StorageReal> v_rad;
    View3D<Real> v_swd, v_swn, v_lwd, v_lwn;
    View2D<double> v_rad_samp;
    View2D<double> v_sfc_samp;

    ECHO_INLINE Real lat_deg() const       { return v_lat(j_g, i_g); }
    ECHO_INLINE Real lon_deg() const       { return v_lon(j_g, i_g); }
    ECHO_INLINE Real land_mask() const     { return v_land_mask(j_g, i_g); }
    ECHO_INLINE Real ice_frac() const      { return v_ice_frac(j_g, i_g); }
    ECHO_INLINE Real albedo_land() const   { return v_alb_land(j_g, i_g); }
    ECHO_INLINE Real emiss_land() const    { return v_em_land(j_g, i_g); }
    ECHO_INLINE Real slope_x() const       { return v_slope_x(j_g, i_g); }
    ECHO_INLINE Real slope_y() const       { return v_slope_y(j_g, i_g); }
    ECHO_INLINE Real sky_view() const      { return v_sky_view(j_g, i_g); }
    ECHO_INLINE Real forest_frac() const   { return v_forest_frac(j_g, i_g); }
    ECHO_INLINE Real urban_frac() const    { return v_urban_frac(j_g, i_g); }
    ECHO_INLINE Real gvf() const           { return v_gvf(j_g, i_g); }
    ECHO_INLINE Real snow_swe() const      { return v_snow_swe(e, j_g, i_g); }
    ECHO_INLINE Real snow_age_days() const { return use_snow_age ? v_snow_age(e, j_g, i_g) : Real(-1.0); }
    ECHO_INLINE Real rho_snow() const      { return v_rho_snow(e, j_g, i_g); }
    ECHO_INLINE Real t_skin() const        { return v_t_skin(e, j_g, i_g); }
    ECHO_INLINE Real pblh() const          { return v_pblh(e, j_g, i_g); }

    ECHO_INLINE Real th_bar(int k) const  { return v_th_bar(k, j_g, i_g); }
    ECHO_INLINE Real pi_bar(int k) const  { return v_pi_bar(k, j_g, i_g); }
    ECHO_INLINE Real rho_bar(int k) const { return v_rho_bar(k, j_g, i_g); }
    ECHO_INLINE Real dz_s(int k) const    { return v_dz_s(k, j_g, i_g); }

    ECHO_INLINE Real thp(int k) const { return v_thp(e, k, j_g, i_g); }
    ECHO_INLINE Real pip(int k) const { return v_pip(e, k, j_g, i_g); }
    ECHO_INLINE Real qv(int k) const  { return v_qv(e, k, j_g, i_g); }
    ECHO_INLINE Real qc(int k) const   { return static_cast<Real>(v_qc(e, k, j_g, i_g)); }
    ECHO_INLINE Real nc(int k) const   { return static_cast<Real>(v_nc(e, k, j_g, i_g)); }
    ECHO_INLINE Real qr(int k) const   { return static_cast<Real>(v_qr(e, k, j_g, i_g)); }
    ECHO_INLINE Real nr(int k) const   { return static_cast<Real>(v_nr(e, k, j_g, i_g)); }
    ECHO_INLINE Real qi(int k) const   { return static_cast<Real>(v_qi(e, k, j_g, i_g)); }
    ECHO_INLINE Real qir(int k) const  { return static_cast<Real>(v_qir(e, k, j_g, i_g)); }
    ECHO_INLINE Real bir(int k) const  { return static_cast<Real>(v_bir(e, k, j_g, i_g)); }
    ECHO_INLINE Real ni(int k) const   { return static_cast<Real>(v_ni(e, k, j_g, i_g)); }
    ECHO_INLINE Real qi2(int k) const  { return has_2cat ? static_cast<Real>(v_qi2(e, k, j_g, i_g)) : Real(0.0); }
    ECHO_INLINE Real qir2(int k) const { return has_2cat ? static_cast<Real>(v_qir2(e, k, j_g, i_g)) : Real(0.0); }
    ECHO_INLINE Real bir2(int k) const { return has_2cat ? static_cast<Real>(v_bir2(e, k, j_g, i_g)) : Real(0.0); }
    ECHO_INLINE Real ni2(int k) const  { return has_2cat ? static_cast<Real>(v_ni2(e, k, j_g, i_g)) : Real(0.0); }
    ECHO_INLINE Real zi1(int k) const  { return has_3mom ? static_cast<Real>(v_zi1(e, k, j_g, i_g)) : Real(0.0); }
    ECHO_INLINE Real zi2(int k) const  { return has_3mom_c2 ? static_cast<Real>(v_zi2(e, k, j_g, i_g)) : Real(0.0); }
    ECHO_INLINE Real q_smoke(int k) const { return has_smoke ? static_cast<Real>(v_q_smoke(e, k, j_g, i_g)) : Real(0.0); }
    ECHO_INLINE Real tke(int k) const { return v_tke(e, k, j_g, i_g); }

    ECHO_INLINE void set_sfc_fluxes(Real sw_dn, Real sw_net, Real lw_dn, Real lw_net) {
        if (samp_idx >= 0) {
            v_sfc_samp(samp_idx, 0) = static_cast<double>(sw_dn);
            v_sfc_samp(samp_idx, 1) = static_cast<double>(sw_net);
            v_sfc_samp(samp_idx, 2) = static_cast<double>(lw_dn);
            v_sfc_samp(samp_idx, 3) = static_cast<double>(lw_net);
        } else {
            v_swd(e, j_g, i_g) = sw_dn;
            v_swn(e, j_g, i_g) = sw_net;
            v_lwd(e, j_g, i_g) = lw_dn;
            v_lwn(e, j_g, i_g) = lw_net;
        }
    }

    ECHO_INLINE void set_rad_tend(int k, Real dth_dt) {
        if (samp_idx >= 0) {
            v_rad_samp(samp_idx, k) = static_cast<double>(dth_dt);
        } else {
            v_rad(e, k, j_g, i_g) = static_cast<StorageReal>(dth_dt);
        }
    }
};

// Compile-time C++20 seam contract on Ffsl3DRadColumnDev (ensures unified surface albedo/emissivity hooks)
template <typename Col>
concept ProductionRadColumnAccessor = requires(Col& c, const Col& cc, int k, Real r) {
    { cc.pblh() } -> std::convertible_to<Real>;
    { cc.land_mask() } -> std::convertible_to<Real>;
    { cc.ice_frac() } -> std::convertible_to<Real>;
    { cc.albedo_land() } -> std::convertible_to<Real>;
    { cc.emiss_land() } -> std::convertible_to<Real>;
    { cc.snow_swe() } -> std::convertible_to<Real>;
    { cc.snow_age_days() } -> std::convertible_to<Real>;
    { cc.forest_frac() } -> std::convertible_to<Real>;
    { cc.urban_frac() } -> std::convertible_to<Real>;
    { cc.gvf() } -> std::convertible_to<Real>;
    { cc.rho_snow() } -> std::convertible_to<Real>;
    { cc.t_skin() } -> std::convertible_to<Real>;
    { c.set_sfc_fluxes(r, r, r, r) };
    { c.set_rad_tend(k, r) };
};
static_assert(ProductionRadColumnAccessor<Ffsl3DRadColumnDev>,
              "Ffsl3DRadColumnDev must satisfy Layer-1 ProductionRadColumnAccessor contract");

template <bool Enable2Cat, bool Enable3Mom, bool EnableSmoke>
void dispatch_ffsl3d_p3_strips(
    const char* label, int64_t n_launch, int stride_strips, bool persistent_gpu,
    int ne, int nx, int64_t ny64, int64_t n_strips_x64, int64_t nx64, int nz, int ng,
    double dt, bool enable_ice, Real nc0, int n_sub, bool smoke_ccn_fb,
    bool accum_snow, bool has_smoke_dep, bool use_spp, const echo::ensemble::SPPFields& spp_v,
    uint32_t sed_step,
    const View1D<int>& p3_counts, const View1D<int>& strip_queue, const View1D<uint8_t>& col_flags,
    const View4D<Real>& thp, const View4D<Real>& pip, const View4D<Real>& w, const View4D<Real>& qv,
    const View4D<StorageReal>& qc, const View4D<StorageReal>& nc,
    const View4D<StorageReal>& qr, const View4D<StorageReal>& nr,
    const View4D<StorageReal>& qi, const View4D<StorageReal>& qir,
    const View4D<StorageReal>& bir, const View4D<StorageReal>& ni,
    const View4D<StorageReal>& qi2, const View4D<StorageReal>& qir2,
    const View4D<StorageReal>& bir2, const View4D<StorageReal>& ni2,
    const View4D<StorageReal>& zi1, const View4D<StorageReal>& zi2,
    const View4D<StorageReal>& q_smoke,
    const View3D<Real>& pr_rain, const View3D<Real>& pr_ice,
    const View3D<Real>& step_pr_rain, const View3D<Real>& step_pr_ice,
    const View3D<SolverReal>& smoke_wet_dep, const View3D<SolverReal>& smoke_dry_dep,
    const View2D<Real>& land_mask,
    const ReferenceState::RefView& th_bar, const ReferenceState::RefView& pi_bar,
    const Grid::MetricView& dz_s, const View4D<double>& rdry) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    Kokkos::RangePolicy<ExecSpace, int64_t, Kokkos::LaunchBounds<128, 4>> pol(0, n_launch);
#else
    Kokkos::RangePolicy<ExecSpace, int64_t> pol(0, n_launch);
#endif
    Kokkos::parallel_for(
        label, pol,
        KOKKOS_LAMBDA(int64_t t) {
            const int n_ws   = persistent_gpu ? p3_counts(0) : static_cast<int>(n_launch >> 5);
            const int strip0 = static_cast<int>(t >> 5);
            if (strip0 >= n_ws) return;
            const int lane = static_cast<int>(t & 31);
            const int step = persistent_gpu ? stride_strips : n_ws;
            for (int strip = strip0; strip < n_ws; strip += step) {
                const int64_t sidx = static_cast<int64_t>(strip_queue(strip));
                const int sx    = static_cast<int>(sidx % n_strips_x64);
                const int j_loc = static_cast<int>((sidx / n_strips_x64) % ny64);
                const int e     = static_cast<int>(sidx / (n_strips_x64 * ny64));
                const int i_loc = sx * 32 + lane;
                if (i_loc >= nx) continue;
                const int64_t cidx = (static_cast<int64_t>(e) * ny64 + j_loc) * nx64 + i_loc;
                if ((col_flags(cidx) & static_cast<uint8_t>(1u)) == 0u) continue;
                const int gj = ng + j_loc;
                const int gi = ng + i_loc;
                Ffsl3DP3Column col{
                    e, j_loc, i_loc, gj, gi, accum_snow, has_smoke_dep, use_spp, spp_v,
                    thp, pip, w,
                    qv, qc, nc, qr, nr, qi, qir, bir, ni,
                    qi2, qir2, bir2, ni2,
                    zi1, zi2, q_smoke,
                    pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep,
                    land_mask,
                    th_bar, pi_bar, dz_s, rdry
                };
                uint8_t p3_pb = 0u;
                echo::microphysics::step_p3_column<Enable2Cat, Enable3Mom, EnableSmoke>(
                    col, nz, dt, enable_ice, nc0, n_sub, smoke_ccn_fb,
                    (ne == 1) ? &p3_pb : nullptr, sed_step);
                if (ne == 1) {
                    // register-fused phase bits (eliminates post-P3 global memory view scan):
                    //   step_p3_column out_phase_bits: 1u=liq/rain, 2u=ice1, 4u=ice2, 8u=smoke
                    //   Ffsl3D col_flags / qcond_mask: 2u=liq/rain, 4u=ice1, 8u=ice2 (bit 1u & smoke cleared)
                    col_flags(cidx) = static_cast<uint8_t>((p3_pb & static_cast<uint8_t>(7u)) << 1);
                }
            }
        });
}

}  // namespace

FfslCompressionStats Ffsl3DDycore::run_tucker_qdeim_audit(const State& state, int ens_idx) {
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;
    const bool per_x = (grid_.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid_.cfg.bc_y == BoundaryType::Periodic);

    int k_start[N_SLABS], k_len[N_SLABS];
    compute_slab_bounds(nz, k_start, k_len);

    auto h_thp  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
    auto h_pip  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.pi_p);
    auto h_qv   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qv);
    auto h_qc   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qc);
    auto h_qr   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qr);
    auto h_qi   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi);
    const bool has_2cat = state.has_p3_2cat();
    View4D<StorageReal>::host_mirror_type h_qi2;
    if (has_2cat) {
        h_qi2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi2);
    }
    const bool has_smoke_rad = mcfg_.enable_smoke_tracer && mcfg_.smoke_rad_feedback && state.has_smoke();
    View4D<StorageReal>::host_mirror_type h_qsmoke;
    if (has_smoke_rad) {
        h_qsmoke = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.q_smoke);
    }
    auto h_thb  = ref_.host_theta_bar();
    auto h_pib  = ref_.host_pi_bar();
    auto h_hfx  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.hfx);
    auto h_lhfx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.lhfx);
    auto h_land = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);
    auto h_topo = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid_.h_topo);

    FfslCompressionStats cstats;
    double weighted_active_cols = 0.0;
    double weighted_total_cols  = 0.0;

    TuckerCompressOptions topts;
    topts.eps_frob        = gcfg_.tucker_eps;
    topts.rh_guard_thresh = gcfg_.rh_guard_thresh;
    topts.flux_var_thresh = 0.35;

    auto map_coord = [](int idx, int n, bool per) {
        if (per) {
            int r = idx % n;
            return (r < 0) ? (r + n) : r;
        }
        return std::max(0, std::min(n - 1, idx));
    };

    for (int ty = 0; ty < nt_y_; ++ty) {
        for (int tx = 0; tx < nt_x_; ++tx) {
            const int i0 = tx * TILE_N;
            const int j0 = ty * TILE_N;
            const bool full_tile = (i0 + TILE_N <= nx) && (j0 + TILE_N <= ny);
            const size_t t_idx = static_cast<size_t>(ty) * nt_x_ + tx;

            // Surface-flux heterogeneity check on Slab 0 (100% 2 km MOST guard, zero CAPE heuristics!)
            double hfx_mean = 0.0, lhfx_mean = 0.0;
            double land_min = 1.0, land_max = 0.0;
            for (int lj = 0; lj < TILE_N; ++lj) {
                const int gj = ng + map_coord(j0 + lj, ny, per_y);
                for (int li = 0; li < TILE_N; ++li) {
                    const int gi = ng + map_coord(i0 + li, nx, per_x);
                    hfx_mean  += static_cast<double>(h_hfx(ens_idx, gj, gi));
                    lhfx_mean += static_cast<double>(h_lhfx(ens_idx, gj, gi));
                    const double lm = static_cast<double>(h_land(gj, gi));
                    land_min = std::min(land_min, lm);
                    land_max = std::max(land_max, lm);
                }
            }
            hfx_mean  /= 256.0;
            lhfx_mean /= 256.0;
            double hfx_var = 0.0, lhfx_var = 0.0;
            for (int lj = 0; lj < TILE_N; ++lj) {
                const int gj = ng + map_coord(j0 + lj, ny, per_y);
                for (int li = 0; li < TILE_N; ++li) {
                    const int gi = ng + map_coord(i0 + li, nx, per_x);
                    const double dh = static_cast<double>(h_hfx(ens_idx, gj, gi)) - hfx_mean;
                    const double dl = static_cast<double>(h_lhfx(ens_idx, gj, gi)) - lhfx_mean;
                    hfx_var  += dh * dh;
                    lhfx_var += dl * dl;
                }
            }
            const double flux_std = std::sqrt((hfx_var + lhfx_var) / 256.0);
            const double flux_ref = std::max(25.0, std::abs(hfx_mean) + std::abs(lhfx_mean));
            const bool high_flux_var = (mcfg_.enable_surface && ((flux_std / flux_ref) > topts.flux_var_thresh ||
                                                                 (land_max - land_min) > 0.25));

            bool tile_all_clear = full_tile && !high_flux_var;
            std::vector<double> tile_qdeim_modes;

            for (int s = 0; s < N_SLABS; ++s) {
                const int ks = k_start[s];
                const int nl = k_len[s];
                if (nl <= 0) continue;

                // Evaluate max RH and active P3 hydrometeors in this slab
                double max_rh = 0.0;
                double max_qcond = 0.0;
                double max_qsmoke = 0.0;
                std::vector<double> phys_thp(static_cast<size_t>(nl) * 256u, 0.0);
                std::vector<double> phys_qv(static_cast<size_t>(nl) * 256u, 0.0);

                for (int l = 0; l < nl; ++l) {
                    const int k = ks + l;
                    for (int lj = 0; lj < TILE_N; ++lj) {
                        const int gj = ng + map_coord(j0 + lj, ny, per_y);
                        for (int li = 0; li < TILE_N; ++li) {
                            const int gi = ng + map_coord(i0 + li, nx, per_x);
                            const Real thp_k = h_thp(ens_idx, k, gj, gi);
                            const Real pip_k = h_pip(ens_idx, k, gj, gi);
                            const Real qv_k  = h_qv(ens_idx, k, gj, gi);
                            phys_thp[static_cast<size_t>(l) * 256u + lj * TILE_N + li] = static_cast<double>(thp_k);
                            phys_qv[static_cast<size_t>(l) * 256u + lj * TILE_N + li]  = static_cast<double>(qv_k);

                            if (mcfg_.enable_microphysics) {
                                const double qc_k = static_cast<double>(h_qc(ens_idx, k, gj, gi));
                                const double qr_k = static_cast<double>(h_qr(ens_idx, k, gj, gi));
                                const double qi_k = static_cast<double>(h_qi(ens_idx, k, gj, gi));
                                const double qi2_k = has_2cat
                                    ? static_cast<double>(static_cast<float>(h_qi2(ens_idx, k, gj, gi)))
                                    : 0.0;
                                max_qcond = std::max(max_qcond, qc_k + qr_k + qi_k + qi2_k);
                                const Real pi_tot = std::max(Real(0.05), h_pib(k, gj, gi) + pip_k);
                                const Real T_k = (h_thb(k, gj, gi) + thp_k) * pi_tot;
                                const Real p_k = echo::microphysics::fast_p_from_pi(pi_tot, static_cast<Real>(phys::p0));
                                const Real qs  = echo::microphysics::qsat_from_es(
                                    echo::microphysics::esat_liquid(T_k), p_k);
                                if (qs > Real(1.0e-7)) {
                                    max_rh = std::max(max_rh, static_cast<double>(qv_k / qs));
                                }
                            }
                            if (has_smoke_rad) {
                                max_qsmoke = std::max(max_qsmoke, static_cast<double>(static_cast<float>(h_qsmoke(ens_idx, k, gj, gi))));
                            }
                        }
                    }
                }

                const bool promote_raw = (max_rh > gcfg_.rh_guard_thresh) ||
                                         (max_qcond > 1.0e-6) ||
                                         (max_qsmoke > 1.0e-12) ||
                                         (s == 0 && high_flux_var) ||
                                         (!full_tile);

                // Combine (thp, qv) for structure tensor & HOSVD rank audit
                std::vector<double> comb(2u * static_cast<size_t>(nl) * 256u);
                std::copy(phys_thp.begin(), phys_thp.end(), comb.begin());
                std::copy(phys_qv.begin(), phys_qv.end(), comb.begin() + static_cast<ptrdiff_t>(nl * 256));

                std::vector<double> h_tile, lm_tile;
                if (s == 0) {
                    h_tile.resize(256u);
                    lm_tile.resize(256u);
                    for (int lj = 0; lj < TILE_N; ++lj) {
                        const int gj = ng + map_coord(j0 + lj, ny, per_y);
                        for (int li = 0; li < TILE_N; ++li) {
                            const int gi = ng + map_coord(i0 + li, nx, per_x);
                            h_tile[lj * TILE_N + li]  = static_cast<double>(h_topo(gj, gi));
                            lm_tile[lj * TILE_N + li] = static_cast<double>(h_land(gj, gi));
                        }
                    }
                }

                const ShearGeometry sg = compute_slab_structure_tensor(
                    comb.data(), 2, nl, nullptr,
                    (s == 0) ? h_tile.data() : nullptr,
                    (s == 0) ? lm_tile.data() : nullptr,
                    (s == 0) ? 0.25 : 0.0,
                    (s == 0) ? 0.25 : 0.0);

                TuckerGroupData grp_a;
                const std::vector<uint8_t> nn_a = {0u, 1u};
                compress_tucker_group(
                    grp_a, 2, nl, false, nn_a, sg,
                    [&](int v, int ir, int jr, int l) -> double {
                        const int gi = ng + map_coord(i0 + ir, nx, per_x);
                        const int gj = ng + map_coord(j0 + jr, ny, per_y);
                        const int k = ks + l;
                        return (v == 0) ? static_cast<double>(h_thp(ens_idx, k, gj, gi))
                                        : static_cast<double>(h_qv(ens_idx, k, gj, gi));
                    },
                    topts, promote_raw);

                SlabRegime reg = SlabRegime::Calm;
                int active_cols = 256;
                if (promote_raw || grp_a.is_raw) {
                    reg = SlabRegime::Raw;
                    active_cols = 256;
                    tile_all_clear = false;
                } else if (grp_a.r_par <= 2 && grp_a.r_perp <= 3) {
                    reg = SlabRegime::Calm;
                    active_cols = std::min(256, grp_a.r_par * grp_a.r_perp + 2);
                } else {
                    reg = SlabRegime::Front;
                    active_cols = std::min(256, std::min(18, grp_a.r_par * grp_a.r_perp) + 2);
                }

                // Accumulate candidate modes across slabs for clear-sky Q-DEIM radiation
                if (tile_all_clear && !grp_a.is_raw) {
                    const int rp = std::min(grp_a.r_par, 3);
                    const int rq = std::min(grp_a.r_perp, 4);
                    for (int a = 0; a < rp; ++a) {
                        for (int b = 0; b < rq; ++b) {
                            for (int lj = 0; lj < TILE_N; ++lj) {
                                for (int li = 0; li < TILE_N; ++li) {
                                    int u = 0, jt = 0;
                                    forward_integer_shear(li, lj, sg.tau, sg.swap_xy, u, jt);
                                    tile_qdeim_modes.push_back(
                                        grp_a.U[static_cast<size_t>(u) * grp_a.r_par + a] *
                                        grp_a.V[static_cast<size_t>(jt) * grp_a.r_perp + b]);
                                }
                            }
                        }
                    }
                }

                ++cstats.n_slabs_total;
                if (reg == SlabRegime::Calm)       ++cstats.n_slabs_calm;
                else if (reg == SlabRegime::Front) ++cstats.n_slabs_front;
                else                               ++cstats.n_slabs_raw;

                weighted_active_cols += static_cast<double>(active_cols) * static_cast<double>(nl);
                weighted_total_cols  += 256.0 * static_cast<double>(nl);

                // Byte-exact 15-variable VRAM accounting (Group A: 7 FP32; Group B: 8 BF16 unallocated if dry)
                const size_t raw_a = static_cast<size_t>(N_GROUP_A) * static_cast<size_t>(nl) * 256u * sizeof(float);
                const size_t raw_b = static_cast<size_t>(N_GROUP_B) * static_cast<size_t>(nl) * 256u * sizeof(BFloat16);
                cstats.raw_bytes += raw_a + raw_b;
                if (reg == SlabRegime::Raw) {
                    cstats.compressed_bytes += raw_a + ((max_qcond > 1.0e-12) ? raw_b : 0u);
                } else {
                    const size_t cmp_a =
                        (static_cast<size_t>(TILE_N * grp_a.r_par + PAD_N * grp_a.r_perp + nl * grp_a.r_z) +
                         static_cast<size_t>(N_GROUP_A) * grp_a.r_par * grp_a.r_perp * grp_a.r_z) * sizeof(float) +
                        static_cast<size_t>(N_GROUP_A) * nl * (2u * sizeof(float) + sizeof(BFloat16));
                    cstats.compressed_bytes += std::min(raw_a, cmp_a);
                }
            }

            // Build pinned-constant Q-DEIM operator for verified clear-sky tiles
            if (tile_all_clear && gcfg_.enable_qdeim) {
                const int n_cand = static_cast<int>(tile_qdeim_modes.size() / 256u);
                std::vector<double> M_rowmajor(static_cast<size_t>(256) * static_cast<size_t>(std::max(1, n_cand)), 0.0);
                for (int c = 0; c < n_cand; ++c) {
                    for (int n = 0; n < 256; ++n) {
                        M_rowmajor[static_cast<size_t>(n) * n_cand + c] =
                            tile_qdeim_modes[static_cast<size_t>(c) * 256u + n];
                    }
                }
                QDeimOperator qop = build_pinned_qdeim(256, n_cand, (n_cand > 0) ? M_rowmajor.data() : nullptr, 12, 2, 1.0e-2);
                if (qop.valid && qop.cond_number < 12.0 && qop.n_samples < 128) {
                    tile_is_clear_[t_idx] = 1u;
                    tile_qdeim_[t_idx] = std::move(qop);
                } else {
                    tile_is_clear_[t_idx] = 0u;
                }
            } else {
                tile_is_clear_[t_idx] = 0u;
            }
        }
    }

    if (cstats.n_slabs_total > 0) {
        const double inv_s = 100.0 / static_cast<double>(cstats.n_slabs_total);
        cstats.pct_calm  = cstats.n_slabs_calm * inv_s;
        cstats.pct_front = cstats.n_slabs_front * inv_s;
        cstats.pct_raw   = cstats.n_slabs_raw * inv_s;
    }
    cstats.active_3d_col_frac = (weighted_total_cols > 0.0) ? (weighted_active_cols / weighted_total_cols) : 1.0;
    cstats.compression_ratio  = (cstats.compressed_bytes > 0)
                                    ? (static_cast<double>(cstats.raw_bytes) / static_cast<double>(cstats.compressed_bytes))
                                    : 1.0;

    stats_.comp_stats         = cstats;
    stats_.pct_calm_slabs     = cstats.pct_calm;
    stats_.pct_front_slabs    = cstats.pct_front;
    stats_.pct_raw_slabs      = cstats.pct_raw;
    stats_.active_3d_col_frac = cstats.active_3d_col_frac;

    sync_qdeim_to_device();
    return cstats;
}

void Ffsl3DDycore::sync_qdeim_to_device() {
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    const size_t n_tiles = static_cast<size_t>(nt_y_) * static_cast<size_t>(nt_x_);

    auto h_clr  = Kokkos::create_mirror_view(d_tile_is_clear_);
    auto h_ns   = Kokkos::create_mirror_view(d_qdeim_tile_ns_);
    auto h_soff = Kokkos::create_mirror_view(d_qdeim_tile_off_);
    auto h_poff = Kokkos::create_mirror_view(d_qdeim_proj_off_);

    int tot_samp  = 0;
    int tot_tiles = 0;
    size_t tot_proj = 0;

    for (int ty = 0; ty < nt_y_; ++ty) {
        for (int tx = 0; tx < nt_x_; ++tx) {
            const size_t t_idx = static_cast<size_t>(ty) * nt_x_ + tx;
            const int i0 = tx * TILE_N;
            const int j0 = ty * TILE_N;
            const bool active = gcfg_.enable_qdeim &&
                                (tile_is_clear_[t_idx] != 0u) &&
                                tile_qdeim_[t_idx].valid &&
                                (i0 + TILE_N <= nx) && (j0 + TILE_N <= ny);
            if (active) {
                const int ns = tile_qdeim_[t_idx].n_samples;
                h_clr(t_idx)  = 1u;
                h_ns(t_idx)   = ns;
                h_soff(t_idx) = tot_samp;
                h_poff(t_idx) = static_cast<int>(tot_proj);
                tot_samp += ns;
                tot_proj += 256u * static_cast<size_t>(ns);
                ++tot_tiles;
            } else {
                h_clr(t_idx)  = 0u;
                h_ns(t_idx)   = 0;
                h_soff(t_idx) = 0;
                h_poff(t_idx) = 0;
            }
        }
    }

    Kokkos::deep_copy(d_tile_is_clear_, h_clr);
    Kokkos::deep_copy(d_qdeim_tile_ns_, h_ns);
    Kokkos::deep_copy(d_qdeim_tile_off_, h_soff);
    Kokkos::deep_copy(d_qdeim_proj_off_, h_poff);

    total_qdeim_samples_ = tot_samp;
    total_qdeim_tiles_   = tot_tiles;
    if (tot_samp <= 0) return;

    if (static_cast<int>(d_qdeim_samp_j_.extent(0)) != tot_samp) {
        d_qdeim_samp_j_   = View1D<int>("ffsl3d.qdeim_sj", tot_samp);
        d_qdeim_samp_i_   = View1D<int>("ffsl3d.qdeim_si", tot_samp);
        d_qdeim_rad_samp_ = View2D<double>("ffsl3d.qdeim_rad_samp", tot_samp, nz);
        d_qdeim_sfc_samp_ = View2D<double>("ffsl3d.qdeim_sfc_samp", tot_samp, 4);
    }
    if (d_qdeim_proj_.extent(0) != tot_proj) {
        d_qdeim_proj_ = View1D<double>("ffsl3d.qdeim_proj", tot_proj);
    }

    auto h_sj = Kokkos::create_mirror_view(d_qdeim_samp_j_);
    auto h_si = Kokkos::create_mirror_view(d_qdeim_samp_i_);
    auto h_pr = Kokkos::create_mirror_view(d_qdeim_proj_);

    for (int ty = 0; ty < nt_y_; ++ty) {
        for (int tx = 0; tx < nt_x_; ++tx) {
            const size_t t_idx = static_cast<size_t>(ty) * nt_x_ + tx;
            if (h_clr(t_idx) == 0u) continue;
            const auto& qop = tile_qdeim_[t_idx];
            const int i0 = tx * TILE_N;
            const int j0 = ty * TILE_N;
            const int soff = h_soff(t_idx);
            const int poff = h_poff(t_idx);
            for (int q = 0; q < qop.n_samples; ++q) {
                h_sj(soff + q) = j0 + qop.sample_j[static_cast<size_t>(q)];
                h_si(soff + q) = i0 + qop.sample_i[static_cast<size_t>(q)];
            }
            const size_t np = 256u * static_cast<size_t>(qop.n_samples);
            for (size_t p = 0; p < np; ++p) {
                h_pr(poff + static_cast<int>(p)) = qop.proj[p];
            }
        }
    }
    Kokkos::deep_copy(d_qdeim_samp_j_, h_sj);
    Kokkos::deep_copy(d_qdeim_samp_i_, h_si);
    Kokkos::deep_copy(d_qdeim_proj_, h_pr);
    (void)n_tiles;
}

double Ffsl3DDycore::effective_rad_dt(double sim_time_s) const {
    if (!rad_initialized_ || !has_latlon_bounds_ || mcfg_.rad_dt >= 600.0) {
        return mcfg_.rad_dt;
    }
    // Exact O(1) analytical upper bound on max(mu0) over [lat_min, lat_max] x [lon_min, lon_max].
    // Only relaxes LW-only cadence to 600 s when 100% of the domain is strictly nocturnal (max_mu0 <= -0.02);
    // keeps full rad_dt (e.g., 300 s) whenever ANY point is in daytime or twilight!
    constexpr double deg2rad = phys::pi_num / 180.0;
    const double utc_now = mcfg_.start_utc_seconds + sim_time_s + 0.5 * mcfg_.rad_dt;
    double decl = 0.0, eot_hr = 0.0, ecc = 1.0;
    echo::radiation::solar_ephemeris(mcfg_.start_day_of_year, utc_now, decl, eot_hr, ecc);
    const double s_dec = std::sin(decl);
    const double c_dec = std::cos(decl);

    const double utc_hr = std::fmod(utc_now / 3600.0, 24.0);
    // Exact solar noon longitude in [-180, 180] including Equation of Time (Spencer 1971)
    double noon_lon = (12.0 - utc_hr - eot_hr) * 15.0;
    noon_lon -= 360.0 * std::floor((noon_lon - lon_min_deg_) / 360.0);
    double cos_h_max = -1.0;
    if (noon_lon >= lon_min_deg_ && noon_lon <= lon_max_deg_) {
        cos_h_max = 1.0;
    } else {
        const double h_min = (utc_hr + eot_hr + lon_min_deg_ / 15.0 - 12.0) * (phys::pi_num / 12.0);
        const double h_max = (utc_hr + eot_hr + lon_max_deg_ / 15.0 - 12.0) * (phys::pi_num / 12.0);
        cos_h_max = std::max(std::cos(h_min), std::cos(h_max));
    }

    const double phi_min = lat_min_deg_ * deg2rad;
    const double phi_max = lat_max_deg_ * deg2rad;
    auto eval_mu = [&](double phi) {
        return std::sin(phi) * s_dec + std::cos(phi) * c_dec * cos_h_max;
    };
    double max_mu0 = std::max(eval_mu(phi_min), eval_mu(phi_max));
    if (cos_h_max > 0.0) {
        const double phi_star = std::atan2(s_dec, c_dec * cos_h_max);
        if (phi_star >= phi_min && phi_star <= phi_max) {
            max_mu0 = std::max(max_mu0, eval_mu(phi_star));
        }
    }
    return (max_mu0 <= -0.02) ? 600.0 : mcfg_.rad_dt;
}

void Ffsl3DDycore::step_qdeim_radiation(State& state, double dt) {
    if (!mcfg_.enable_radiation) return;

    const double eff_rad_dt = effective_rad_dt(state.sim_time_s);
    const bool need_update = !rad_initialized_ ||
                             (state.sim_time_s - last_rad_time_s_ >= eff_rad_dt - 1.0e-9);
    if (need_update) {
        const int ne = grid_.cfg.n_ens;
        const int nx = grid_.cfg.nx;
        const int ny = grid_.cfg.ny;
        const int nz = grid_.cfg.nz;
        const int ng = grid_.cfg.ng;
        const int nt_x = nt_x_;
        const int doy = mcfg_.start_day_of_year;
        // Evaluate solar geometry at midpoint of radiation hold window (eliminates -5 min mean / -10 min
        // hourly-snapshot phase lag at 15Z while costing 0 FLOPs and preserving 0-ULP nocturnal parity).
        const double utc_now = mcfg_.start_utc_seconds + state.sim_time_s + 0.5 * eff_rad_dt;
        const bool has_moist     = mcfg_.enable_microphysics;
        const bool has_ice       = mcfg_.enable_microphysics && mcfg_.enable_p3_ice;
        const bool has_2cat      = has_ice && mcfg_.enable_p3_2cat_ice && state.has_p3_2cat();
        const bool has_3mom      = has_ice && mcfg_.enable_p3_3mom_ice && state.has_p3_3mom();
        const bool has_3mom_c2   = has_2cat && has_3mom && state.has_p3_3mom_cat2();
        const bool has_smoke_rad = mcfg_.enable_smoke_tracer && mcfg_.smoke_rad_feedback && state.has_smoke();
        // Unconditionally align snow age albedo with radiation.cpp & surface_layer.cpp.
        const bool use_snow_age  = true;
        const bool use_qdeim     = gcfg_.enable_qdeim && (total_qdeim_samples_ > 0);

        auto v_thp  = state.theta_p;
        auto v_pip  = state.pi_p;
        auto v_qv   = state.qv;
        auto v_qc   = state.qc;
        auto v_nc   = state.nc;
        auto v_qr   = state.qr;
        auto v_nr   = state.nr;
        auto v_qi   = state.qi;
        auto v_qir  = state.qir;
        auto v_bir  = state.bir;
        auto v_ni   = state.ni;
        auto v_tke  = state.tke;
        auto v_qi2  = state.qi2;
        auto v_qir2 = state.qir2;
        auto v_bir2 = state.bir2;
        auto v_ni2  = state.ni2;
        auto v_zi1  = state.zi1;
        auto v_zi2  = state.zi2;
        auto v_qsmk = state.q_smoke;
        auto v_rad  = state.rad_dth_dt;

        auto v_thb  = ref_.theta_bar;
        auto v_pib  = ref_.pi_bar;
        auto v_rhob = ref_.rho_bar;
        auto v_dzs  = grid_.dz_s;
        auto v_lat  = grid_.lat;
        auto v_lon  = grid_.lon;
        auto v_lm   = state.sfc.land_mask;
        auto v_if   = state.sfc.ice_frac;
        auto v_alb  = state.sfc.albedo_land;
        auto v_em   = state.sfc.emiss_land;
        auto v_slx   = state.sfc.slope_x;
        auto v_sly   = state.sfc.slope_y;
        auto v_svf   = state.sfc.sky_view;
        auto v_for   = state.sfc.forest_frac;
        auto v_urb   = state.sfc.urban_frac;
        auto v_gvf   = state.sfc.gvf;
        auto v_swe   = state.sfc.snow_swe;
        auto v_snage = state.sfc.snow_age_days;
        auto v_rhosn = state.sfc.rho_snow;
        auto v_ts    = state.sfc.t_skin;
        auto v_pblh  = state.sfc.pblh;

        auto v_swd  = state.sfc.sw_down;
        auto v_swn  = state.sfc.sw_net;
        auto v_lwd  = state.sfc.lw_down;
        auto v_lwn  = state.sfc.lw_net;
        auto v_htop = grid_.h_topo;

        auto d_clr  = d_tile_is_clear_;
        auto d_ns   = d_qdeim_tile_ns_;
        auto d_soff = d_qdeim_tile_off_;
        auto d_poff = d_qdeim_proj_off_;
        auto d_sj   = d_qdeim_samp_j_;
        auto d_si   = d_qdeim_samp_i_;
        auto d_proj = d_qdeim_proj_;
        auto d_rs   = d_qdeim_rad_samp_;
        auto d_ss   = d_qdeim_sfc_samp_;

        // GPU-native, zero-host-sync 2x2 smooth-clear-sky radiation gate.
        // Evaluates 1 anchor column per 2x2 quad ONLY where all 4 columns strictly satisfy:
        //   qc+qr+qi(+qi2) == 0, dh < 25 m, dlm < 0.01, dif < 0.01, dswe < 1 mm, dalb < 0.02,
        //   dem < 0.01, dT_skin < 0.5 K, dthp < 0.5 K, dqv < 5e-4, and sub-saturation (c_tot == 0).
        // Non-smooth quads (cloudy, coastal, mountain, snow-edge, thermal-front) run 100% exact 2 km
        // with 0.000e+00 difference; smooth quads interpolate ONLY smooth flat-sky (sw_dn/mu0, lw_dn, rad)
        // and ALWAYS evaluate exact 2 km sw_net, Kirchhoff lw_net, and 3D topo slope/sky_view!
        static const bool rad_no_2x2 = []() {
            const char* env = std::getenv("ECHO_RAD_NO_2X2");
            return (env && env[0] == '1');
        }();
        const bool use_rad2 = (!rad_no_2x2) && (ny >= 2) && (nx >= 2);
        const int nq_y = ny / 2;
        const int nq_x = nx / 2;
        const int ny2  = nq_y * 2;
        const int nx2  = nq_x * 2;
        auto quad_sm   = rad_quad_smooth_;

        if (use_rad2) {
            constexpr Real p0_r = static_cast<Real>(phys::p0);
            Kokkos::parallel_for(
                "ffsl3d.rad_gate_2x2",
                make_policy_3d({0, 0, 0}, {ne, nq_y, nq_x}),
                KOKKOS_LAMBDA(int e, int qj, int qi) {
                    const int j0 = 2 * qj;
                    const int i0 = 2 * qi;
                    const int qidx = (e * nq_y + qj) * nq_x + qi;
                    if (use_qdeim && e == 0) {
                        const int t_idx = (j0 / TILE_N) * nt_x + (i0 / TILE_N);
                        if (d_clr(t_idx) != 0u) {
                            quad_sm(qidx) = static_cast<uint8_t>(0u);
                            return;
                        }
                    }
                    const int gj0 = ng + j0, gi0 = ng + i0;
                    const int gj1 = gj0 + 1, gi1 = gi0 + 1;

                    // O(1) 2D surface & terrain smoothness check (immediately rejects mountains, cliffs, coasts, snow edges)
                    const Real h00 = v_htop(gj0, gi0), h01 = v_htop(gj0, gi1);
                    const Real h10 = v_htop(gj1, gi0), h11 = v_htop(gj1, gi1);
                    const Real h_min = Kokkos::min(Kokkos::min(h00, h01), Kokkos::min(h10, h11));
                    const Real h_max = Kokkos::max(Kokkos::max(h00, h01), Kokkos::max(h10, h11));
                    if (h_max - h_min >= Real(25.0)) { quad_sm(qidx) = 0u; return; }
                    // Guard against mountain-flank / cliff curvature where linear 4 km interpolation errs > 0.2 W/m^2
                    if (qi + 1 < nq_x) {
                        const Real h02 = v_htop(gj0, gi0 + 2);
                        if (Kokkos::abs(h01 - Real(0.5) * (h00 + h02)) >= Real(1.5)) { quad_sm(qidx) = 0u; return; }
                    } else if (qi > 0) {
                        const Real hm2 = v_htop(gj0, gi0 - 2);
                        if (Kokkos::abs(h01 - (Real(1.5) * h00 - Real(0.5) * hm2)) >= Real(1.5)) { quad_sm(qidx) = 0u; return; }
                    } else if (Kokkos::abs(h01 - h00) >= Real(3.0)) {
                        quad_sm(qidx) = 0u; return;
                    }
                    if (qj + 1 < nq_y) {
                        const Real h20 = v_htop(gj0 + 2, gi0);
                        if (Kokkos::abs(h10 - Real(0.5) * (h00 + h20)) >= Real(1.5)) { quad_sm(qidx) = 0u; return; }
                    } else if (qj > 0) {
                        const Real hm2 = v_htop(gj0 - 2, gi0);
                        if (Kokkos::abs(h10 - (Real(1.5) * h00 - Real(0.5) * hm2)) >= Real(1.5)) { quad_sm(qidx) = 0u; return; }
                    } else if (Kokkos::abs(h10 - h00) >= Real(3.0)) {
                        quad_sm(qidx) = 0u; return;
                    }
                    // Also check bilinear residual of corner (1,1) relative to (0,1)+(1,0)-(0,0)
                    if (Kokkos::abs(h11 - (h01 + h10 - h00)) >= Real(1.5)) { quad_sm(qidx) = 0u; return; }

                    const Real lm00 = v_lm(gj0, gi0), lm01 = v_lm(gj0, gi1);
                    const Real lm10 = v_lm(gj1, gi0), lm11 = v_lm(gj1, gi1);
                    if (Kokkos::max(Kokkos::max(lm00, lm01), Kokkos::max(lm10, lm11)) -
                        Kokkos::min(Kokkos::min(lm00, lm01), Kokkos::min(lm10, lm11)) >= Real(0.01)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    const Real if00 = v_if(gj0, gi0), if01 = v_if(gj0, gi1);
                    const Real if10 = v_if(gj1, gi0), if11 = v_if(gj1, gi1);
                    if (Kokkos::max(Kokkos::max(if00, if01), Kokkos::max(if10, if11)) -
                        Kokkos::min(Kokkos::min(if00, if01), Kokkos::min(if10, if11)) >= Real(0.01)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    const Real sw00 = v_swe(e, gj0, gi0), sw01 = v_swe(e, gj0, gi1);
                    const Real sw10 = v_swe(e, gj1, gi0), sw11 = v_swe(e, gj1, gi1);
                    const Real sw_max_q = Kokkos::max(Kokkos::max(sw00, sw01), Kokkos::max(sw10, sw11));
                    if (sw_max_q - Kokkos::min(Kokkos::min(sw00, sw01), Kokkos::min(sw10, sw11)) >= Real(1.0)) {
                        quad_sm(qidx) = 0u; return;
                    }
                    if (sw_max_q > Real(0.1)) {
                        if (use_snow_age) {
                            const Real sa00 = v_snage(e, gj0, gi0), sa01 = v_snage(e, gj0, gi1);
                            const Real sa10 = v_snage(e, gj1, gi0), sa11 = v_snage(e, gj1, gi1);
                            if (Kokkos::max(Kokkos::max(sa00, sa01), Kokkos::max(sa10, sa11)) -
                                Kokkos::min(Kokkos::min(sa00, sa01), Kokkos::min(sa10, sa11)) >= Real(0.25)) {
                                quad_sm(qidx) = 0u; return;
                            }
                        }
                        const Real rs00 = v_rhosn(e, gj0, gi0), rs01 = v_rhosn(e, gj0, gi1);
                        const Real rs10 = v_rhosn(e, gj1, gi0), rs11 = v_rhosn(e, gj1, gi1);
                        if (Kokkos::max(Kokkos::max(rs00, rs01), Kokkos::max(rs10, rs11)) -
                            Kokkos::min(Kokkos::min(rs00, rs01), Kokkos::min(rs10, rs11)) >= Real(25.0)) {
                            quad_sm(qidx) = 0u; return;
                        }
                    }

                    const Real ff00 = v_for(gj0, gi0), ff01 = v_for(gj0, gi1);
                    const Real ff10 = v_for(gj1, gi0), ff11 = v_for(gj1, gi1);
                    if (Kokkos::max(Kokkos::max(ff00, ff01), Kokkos::max(ff10, ff11)) -
                        Kokkos::min(Kokkos::min(ff00, ff01), Kokkos::min(ff10, ff11)) >= Real(0.05)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    const Real uf00 = v_urb(gj0, gi0), uf01 = v_urb(gj0, gi1);
                    const Real uf10 = v_urb(gj1, gi0), uf11 = v_urb(gj1, gi1);
                    if (Kokkos::max(Kokkos::max(uf00, uf01), Kokkos::max(uf10, uf11)) -
                        Kokkos::min(Kokkos::min(uf00, uf01), Kokkos::min(uf10, uf11)) >= Real(0.05)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    const Real gv00 = v_gvf(gj0, gi0), gv01 = v_gvf(gj0, gi1);
                    const Real gv10 = v_gvf(gj1, gi0), gv11 = v_gvf(gj1, gi1);
                    if (Kokkos::max(Kokkos::max(gv00, gv01), Kokkos::max(gv10, gv11)) -
                        Kokkos::min(Kokkos::min(gv00, gv01), Kokkos::min(gv10, gv11)) >= Real(0.05)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    const Real al00 = v_alb(gj0, gi0), al01 = v_alb(gj0, gi1);
                    const Real al10 = v_alb(gj1, gi0), al11 = v_alb(gj1, gi1);
                    if (Kokkos::max(Kokkos::max(al00, al01), Kokkos::max(al10, al11)) -
                        Kokkos::min(Kokkos::min(al00, al01), Kokkos::min(al10, al11)) >= Real(0.02)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    const Real em00 = v_em(gj0, gi0), em01 = v_em(gj0, gi1);
                    const Real em10 = v_em(gj1, gi0), em11 = v_em(gj1, gi1);
                    if (Kokkos::max(Kokkos::max(em00, em01), Kokkos::max(em10, em11)) -
                        Kokkos::min(Kokkos::min(em00, em01), Kokkos::min(em10, em11)) >= Real(0.01)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    const Real ts00 = v_ts(e, gj0, gi0), ts01 = v_ts(e, gj0, gi1);
                    const Real ts10 = v_ts(e, gj1, gi0), ts11 = v_ts(e, gj1, gi1);
                    if (Kokkos::max(Kokkos::max(ts00, ts01), Kokkos::max(ts10, ts11)) -
                        Kokkos::min(Kokkos::min(ts00, ts01), Kokkos::min(ts10, ts11)) >= Real(0.5)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    // 3D column clear-sky (qc+qr+qi+qi2 <= 1e-8) & thermal/moisture smoothness + subgrid-cloud guard
                    bool ok = true;
                    for (int k = 0; k < nz; ++k) {
                        if (has_moist) {
                            Real qh = static_cast<Real>(v_qc(e, k, gj0, gi0)) + static_cast<Real>(v_qc(e, k, gj0, gi1)) +
                                      static_cast<Real>(v_qc(e, k, gj1, gi0)) + static_cast<Real>(v_qc(e, k, gj1, gi1)) +
                                      static_cast<Real>(v_qr(e, k, gj0, gi0)) + static_cast<Real>(v_qr(e, k, gj0, gi1)) +
                                      static_cast<Real>(v_qr(e, k, gj1, gi0)) + static_cast<Real>(v_qr(e, k, gj1, gi1));
                            if (qh > Real(1.0e-8)) { ok = false; break; }
                            if (has_ice) {
                                qh += static_cast<Real>(v_qi(e, k, gj0, gi0)) + static_cast<Real>(v_qi(e, k, gj0, gi1)) +
                                      static_cast<Real>(v_qi(e, k, gj1, gi0)) + static_cast<Real>(v_qi(e, k, gj1, gi1));
                                if (qh > Real(1.0e-8)) { ok = false; break; }
                                if (has_2cat) {
                                    qh += static_cast<Real>(v_qi2(e, k, gj0, gi0)) + static_cast<Real>(v_qi2(e, k, gj0, gi1)) +
                                          static_cast<Real>(v_qi2(e, k, gj1, gi0)) + static_cast<Real>(v_qi2(e, k, gj1, gi1));
                                    if (qh > Real(1.0e-8)) { ok = false; break; }
                                }
                            }
                        }
                        if (has_smoke_rad) {
                            const Real qsh = static_cast<Real>(v_qsmk(e, k, gj0, gi0)) + static_cast<Real>(v_qsmk(e, k, gj0, gi1)) +
                                             static_cast<Real>(v_qsmk(e, k, gj1, gi0)) + static_cast<Real>(v_qsmk(e, k, gj1, gi1));
                            if (qsh > Real(1.0e-12)) { ok = false; break; }
                        }
                        const Real th00 = v_thp(e, k, gj0, gi0), th01 = v_thp(e, k, gj0, gi1);
                        const Real th10 = v_thp(e, k, gj1, gi0), th11 = v_thp(e, k, gj1, gi1);
                        const Real th_min = Kokkos::min(Kokkos::min(th00, th01), Kokkos::min(th10, th11));
                        const Real th_max = Kokkos::max(Kokkos::max(th00, th01), Kokkos::max(th10, th11));
                        if (th_max - th_min >= Real(0.5)) { ok = false; break; }

                        if (has_moist) {
                            const Real qv00 = v_qv(e, k, gj0, gi0), qv01 = v_qv(e, k, gj0, gi1);
                            const Real qv10 = v_qv(e, k, gj1, gi0), qv11 = v_qv(e, k, gj1, gi1);
                            const Real qv_min = Kokkos::min(Kokkos::min(qv00, qv01), Kokkos::min(qv10, qv11));
                            const Real qv_max = Kokkos::max(Kokkos::max(qv00, qv01), Kokkos::max(qv10, qv11));
                            if (qv_max - qv_min >= Real(5.0e-4)) { ok = false; break; }
                            if (qv_max > Real(1.0e-6)) {
                                const Real pi_k = Kokkos::max(Real(0.05), v_pib(k, gj0, gi0) + v_pip(e, k, gj0, gi0));
                                const Real pf_k = pi_k * pi_k * pi_k * Kokkos::sqrt(pi_k);
                                const Real p_k  = p0_r * pf_k;
                                const Real T_lo = Kokkos::max(Real(170.0), Kokkos::min(Real(350.0), (v_thb(k, gj0, gi0) + th_min) * pi_k));
                                const Real qs_l = echo::radiation::qsat_liquid(T_lo, p_k);
                                if (qv_max > Real(0.75) * qs_l) { ok = false; break; }
                                if (T_lo < Real(269.15)) {
                                    const Real tc = T_lo - Real(273.15);
                                    const Real es_i = Real(611.2) * echo::radiation::rad_fast_exp(Real(21.875) * tc / Kokkos::max(Real(30.0), T_lo - Real(7.66)));
                                    const Real qs_i = static_cast<Real>(phys::eps_v) * es_i / Kokkos::max(Real(100.0), p_k - es_i);
                                    if (qv_max > Real(0.72) * qs_i) { ok = false; break; }
                                }
                            }
                        }
                    }
                    quad_sm(qidx) = ok ? static_cast<uint8_t>(1u) : static_cast<uint8_t>(0u);
                });
        }

        // 1. Evaluate all active columns directly on device:
        //    High-occupancy 4-phase parity-grouped RangePolicy (0 B SMEM -> full 228 KB H100 L1 cache
        //    at 4+ warps/SM, avoiding 16-thread half-warp 42 KB SMEM occupancy cliff!) so non-anchor
        // warps in smooth clear-sky quads exit cleanly with zero warp divergence!
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
        const int nph_y = (ny + 1) / 2;
        const int nph_x = (nx + 1) / 2;
        const int64_t n_per_phase = static_cast<int64_t>(ne) * static_cast<int64_t>(nph_y) * static_cast<int64_t>(nph_x);
        const int64_t n_total_rad = static_cast<int64_t>(4) * n_per_phase;
        constexpr int rad_ts = 0;  // Use full-occupancy L1 RangePolicy on SM90 (4.2x faster than 16-thr SMEM)
        constexpr int rad_ts_div = (rad_ts > 0) ? rad_ts : 1;
        if constexpr (rad_ts > 0) {
            const int n_teams = static_cast<int>((n_total_rad + rad_ts - 1) / rad_ts_div);
            const size_t rad_smem_bytes = echo::radiation::rad_smem_team_bytes(nz, rad_ts);
            auto rad_policy = echo::radiation::make_rad_smem_team_policy(n_teams, nz, rad_ts);
            Kokkos::parallel_for(
                "ffsl3d.rad_full_cols_smem",
                rad_policy,
                KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                    Real* smem_ptr = static_cast<Real*>(team.team_scratch(0).get_shmem(rad_smem_bytes));
                    const int tid = team.team_rank();
                    const int tsz = team.team_size();
                    const int64_t base = static_cast<int64_t>(team.league_rank()) * static_cast<int64_t>(rad_ts);
                    for (int off = tid; off < rad_ts; off += tsz) {
                        const int64_t idx = base + off;
                        if (idx >= n_total_rad) break;
                        const int phase = static_cast<int>(idx / n_per_phase);
                        const int64_t rem0 = idx - static_cast<int64_t>(phase) * n_per_phase;
                        const int qi = static_cast<int>(rem0 % nph_x);
                        const int64_t rem1 = rem0 / nph_x;
                        const int qj = static_cast<int>(rem1 % nph_y);
                        const int e  = static_cast<int>(rem1 / nph_y);
                        const int j  = 2 * qj + (phase >> 1);
                        const int i  = 2 * qi + (phase & 1);
                        if (j >= ny || i >= nx) continue;
                        if (use_rad2 && phase != 0 && j < ny2 && i < nx2) {
                            const int qidx = (e * nq_y + qj) * nq_x + qi;
                            if (quad_sm(qidx) != 0u) continue;
                        }
                        if (use_qdeim && e == 0) {
                            const int t_idx = (j / TILE_N) * nt_x + (i / TILE_N);
                            if (d_clr(t_idx) != 0u) continue;
                        }
                        Ffsl3DRadColumnDev col{
                            e, ng + j, ng + i, -1, has_2cat, has_3mom, has_3mom_c2, has_smoke_rad, use_snow_age,
                            v_thp, v_pip, v_qv, v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni, v_tke,
                            v_qi2, v_qir2, v_bir2, v_ni2, v_zi1, v_zi2, v_qsmk,
                            v_thb, v_pib, v_rhob, v_dzs,
                            v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf,
                            v_for, v_urb, v_gvf, v_swe, v_snage, v_rhosn, v_ts, v_pblh,
                            v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                        };
                        echo::radiation::compute_radiation_column_smem(
                            col, smem_ptr, tid, tsz, nz, doy, utc_now, has_moist, has_ice, has_smoke_rad);
                    }
                });
        } else
#endif
        if (nz <= 64) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            Kokkos::RangePolicy<ExecSpace, int64_t, Kokkos::LaunchBounds<128, 4>> rad_pol(0, n_total_rad);
            Kokkos::parallel_for(
                "ffsl3d.rad_full_cols_64_phased",
                rad_pol,
                KOKKOS_LAMBDA(int64_t idx) {
                    const int phase    = static_cast<int>(idx / n_per_phase);
                    const int64_t rem0 = idx - static_cast<int64_t>(phase) * n_per_phase;
                    const int qi       = static_cast<int>(rem0 % nph_x);
                    const int64_t rem1 = rem0 / nph_x;
                    const int qj       = static_cast<int>(rem1 % nph_y);
                    const int e        = static_cast<int>(rem1 / nph_y);
                    const int j        = 2 * qj + (phase >> 1);
                    const int i        = 2 * qi + (phase & 1);
                    if (j >= ny || i >= nx) return;
                    if (use_rad2 && phase != 0 && j < ny2 && i < nx2) {
                        const int qidx = (e * nq_y + qj) * nq_x + qi;
                        if (quad_sm(qidx) != 0u) return;
                    }
                    if (use_qdeim && e == 0) {
                        const int t_idx = (j / TILE_N) * nt_x + (i / TILE_N);
                        if (d_clr(t_idx) != 0u) return;
                    }
                    Ffsl3DRadColumnDev col{
                        e, ng + j, ng + i, -1, has_2cat, has_3mom, has_3mom_c2, has_smoke_rad, use_snow_age,
                        v_thp, v_pip, v_qv, v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni, v_tke,
                        v_qi2, v_qir2, v_bir2, v_ni2, v_zi1, v_zi2, v_qsmk,
                        v_thb, v_pib, v_rhob, v_dzs,
                        v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf,
                        v_for, v_urb, v_gvf, v_swe, v_snage, v_rhosn, v_ts, v_pblh,
                        v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                    };
                    echo::radiation::compute_radiation_column<64>(col, nz, doy, utc_now, has_moist, has_ice, has_smoke_rad);
                });
#else
            Kokkos::parallel_for(
                "ffsl3d.rad_full_cols_64",
                make_policy_3d({0, 0, 0}, {ne, ny, nx}),
                KOKKOS_LAMBDA(int e, int j, int i) {
                    if (use_rad2 && (((j & 1) != 0) || ((i & 1) != 0)) && j < ny2 && i < nx2) {
                        const int qidx = (e * nq_y + (j >> 1)) * nq_x + (i >> 1);
                        if (quad_sm(qidx) != 0u) return;
                    }
                    if (use_qdeim && e == 0) {
                        const int t_idx = (j / TILE_N) * nt_x + (i / TILE_N);
                        if (d_clr(t_idx) != 0u) return;
                    }
                    Ffsl3DRadColumnDev col{
                        e, ng + j, ng + i, -1, has_2cat, has_3mom, has_3mom_c2, has_smoke_rad, use_snow_age,
                        v_thp, v_pip, v_qv, v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni, v_tke,
                        v_qi2, v_qir2, v_bir2, v_ni2, v_zi1, v_zi2, v_qsmk,
                        v_thb, v_pib, v_rhob, v_dzs,
                        v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf,
                        v_for, v_urb, v_gvf, v_swe, v_snage, v_rhosn, v_ts, v_pblh,
                        v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                    };
                    echo::radiation::compute_radiation_column<64>(col, nz, doy, utc_now, has_moist, has_ice, has_smoke_rad);
                });
#endif
        } else {
            Kokkos::parallel_for(
                "ffsl3d.rad_full_cols",
                make_policy_3d({0, 0, 0}, {ne, ny, nx}),
                KOKKOS_LAMBDA(int e, int j, int i) {
                    if (use_rad2 && (((j & 1) != 0) || ((i & 1) != 0)) && j < ny2 && i < nx2) {
                        const int qidx = (e * nq_y + (j >> 1)) * nq_x + (i >> 1);
                        if (quad_sm(qidx) != 0u) return;
                    }
                    if (use_qdeim && e == 0) {
                        const int t_idx = (j / TILE_N) * nt_x + (i / TILE_N);
                        if (d_clr(t_idx) != 0u) return;
                    }
                    Ffsl3DRadColumnDev col{
                        e, ng + j, ng + i, -1, has_2cat, has_3mom, has_3mom_c2, has_smoke_rad, use_snow_age,
                        v_thp, v_pip, v_qv, v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni, v_tke,
                        v_qi2, v_qir2, v_bir2, v_ni2, v_zi1, v_zi2, v_qsmk,
                        v_thb, v_pib, v_rhob, v_dzs,
                        v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf,
                        v_for, v_urb, v_gvf, v_swe, v_snage, v_rhosn, v_ts, v_pblh,
                        v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                    };
                    echo::radiation::compute_radiation_column<echo::radiation::RAD_MAX_NZ>(
                        col, nz, doy, utc_now, has_moist, has_ice, has_smoke_rad);
                });
        }

        // Pass 3: Bilinearly interpolate smooth flat-sky (sw_dn/mu0, lw_dn, rad_dth_dt) onto the 3
        // non-anchor columns of each smooth-clear-sky 2x2 quad, then evaluate EXACT 2 km sw_net, Kirchhoff
        // lw_net, and 3D topographic slope/sky_view (strictly 0.0 diff on non-smooth quads!).
        if (use_rad2) {
            Kokkos::parallel_for(
                "ffsl3d.rad_interp_2x2",
                make_policy_3d({0, 0, 0}, {ne, nq_y, nq_x}),
                KOKKOS_LAMBDA(int e, int qj, int qi) {
                    const int qidx = (e * nq_y + qj) * nq_x + qi;
                    if (quad_sm(qidx) == 0u) return;

                    const int gj0 = ng + 2 * qj;
                    const int gi0 = ng + 2 * qi;
                    const Real h00_i = v_htop(gj0, gi0);
                    const Real h01_i = v_htop(gj0, gi0 + 1);
                    const Real h10_i = v_htop(gj0 + 1, gi0);
                    const bool has_r  = (qi + 1 < nq_x) && (quad_sm(qidx + 1) != 0u) &&
                                        (Kokkos::abs(h01_i - Real(0.5) * (h00_i + v_htop(gj0, gi0 + 2))) < Real(1.5));
                    const bool has_l  = (!has_r) && (qi > 0) && (quad_sm(qidx - 1) != 0u) &&
                                        (Kokkos::abs(h01_i - (Real(1.5) * h00_i - Real(0.5) * v_htop(gj0, gi0 - 2))) < Real(1.5));
                    const bool has_u  = (qj + 1 < nq_y) && (quad_sm(qidx + nq_x) != 0u) &&
                                        (Kokkos::abs(h10_i - Real(0.5) * (h00_i + v_htop(gj0 + 2, gi0))) < Real(1.5));
                    const bool has_d  = (!has_u) && (qj > 0) && (quad_sm(qidx - nq_x) != 0u) &&
                                        (Kokkos::abs(h10_i - (Real(1.5) * h00_i - Real(0.5) * v_htop(gj0 - 2, gi0))) < Real(1.5));
                    const bool has_ru = has_r && has_u && (quad_sm(qidx + nq_x + 1) != 0u);

                    auto extract_anchor = [&](int aj, int ai, Real& sw_tr, Real& lw_fl) {
                        Real se_a = Real(0.0), sn_a = Real(0.0), mu0_a = Real(0.0);
                        echo::radiation::solar_unit_vector_enu(v_lat(aj, ai), v_lon(aj, ai), doy, utc_now, se_a, sn_a, mu0_a);
                        if (mu0_a > Real(0.01)) {
                            const Real tf_a = rad2_clear_topo_sw_fac(v_slx(aj, ai), v_sly(aj, ai), v_svf(aj, ai), mu0_a, se_a, sn_a);
                            const Real sw_flat = (tf_a > Real(0.05)) ? (v_swd(e, aj, ai) / tf_a) : v_swd(e, aj, ai);
                            sw_tr = sw_flat / mu0_a;
                        } else {
                            sw_tr = Real(0.0);
                        }
                        const Real svf_a = Kokkos::max(Real(0.55), Kokkos::min(Real(1.0), v_svf(aj, ai)));
                        if (svf_a < Real(0.999)) {
                            Real alb_a = Real(0.0), em_a = Real(0.0);
                            rad2_eval_sfc_props(v_lm(aj, ai), v_if(aj, ai), v_swe(e, aj, ai),
                                                use_snow_age ? v_snage(e, aj, ai) : Real(-1.0),
                                                v_alb(aj, ai), v_em(aj, ai), alb_a, em_a,
                                                v_for(aj, ai), v_urb(aj, ai), v_gvf(aj, ai), v_rhosn(e, aj, ai));
                            const Real ts_a = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), v_ts(e, aj, ai)));
                            const Real ts2_a = ts_a * ts_a;
                            const Real lw_wall = em_a * Real(5.670374419e-8) * ts2_a * ts2_a;
                            lw_fl = Kokkos::max(Real(0.0), (v_lwd(e, aj, ai) - (Real(1.0) - svf_a) * lw_wall) / svf_a);
                        } else {
                            lw_fl = v_lwd(e, aj, ai);
                        }
                    };

                    Real sw_tr00 = Real(0.0), lw_fl00 = Real(0.0);
                    Real sw_tr01 = Real(0.0), lw_fl01 = Real(0.0);
                    Real sw_tr10 = Real(0.0), lw_fl10 = Real(0.0);
                    Real sw_tr11 = Real(0.0), lw_fl11 = Real(0.0);
                    extract_anchor(gj0, gi0, sw_tr00, lw_fl00);
                    if (has_r)      extract_anchor(gj0, gi0 + 2, sw_tr01, lw_fl01);
                    else if (has_l) extract_anchor(gj0, gi0 - 2, sw_tr01, lw_fl01);
                    if (has_u)      extract_anchor(gj0 + 2, gi0, sw_tr10, lw_fl10);
                    else if (has_d) extract_anchor(gj0 - 2, gi0, sw_tr10, lw_fl10);
                    if (has_ru)     extract_anchor(gj0 + 2, gi0 + 2, sw_tr11, lw_fl11);

                    auto apply_local_2km = [&](int tj, int ti, Real sw_tr_c, Real lw_fl_c) {
                        Real se_c = Real(0.0), sn_c = Real(0.0), mu0_c = Real(0.0);
                        echo::radiation::solar_unit_vector_enu(v_lat(tj, ti), v_lon(tj, ti), doy, utc_now, se_c, sn_c, mu0_c);
                        Real sw_dn_c = Real(0.0);
                        if (mu0_c > Real(0.01) && sw_tr_c > Real(0.0)) {
                            const Real tf_c = rad2_clear_topo_sw_fac(v_slx(tj, ti), v_sly(tj, ti), v_svf(tj, ti), mu0_c, se_c, sn_c);
                            sw_dn_c = Kokkos::max(Real(0.0), sw_tr_c * mu0_c * tf_c);
                        }
                        Real alb_c = Real(0.0), em_c = Real(0.0);
                        rad2_eval_sfc_props(v_lm(tj, ti), v_if(tj, ti), v_swe(e, tj, ti),
                                            use_snow_age ? v_snage(e, tj, ti) : Real(-1.0),
                                            v_alb(tj, ti), v_em(tj, ti), alb_c, em_c,
                                            v_for(tj, ti), v_urb(tj, ti), v_gvf(tj, ti), v_rhosn(e, tj, ti), mu0_c);
                        const Real sw_net_c = sw_dn_c * (Real(1.0) - alb_c);

                        const Real ts_c  = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), v_ts(e, tj, ti)));
                        const Real ts2_c = ts_c * ts_c;
                        const Real b_c   = Real(5.670374419e-8) * ts2_c * ts2_c;
                        const Real svf_c = Kokkos::max(Real(0.55), Kokkos::min(Real(1.0), v_svf(tj, ti)));
                        const Real lw_dn_eff_c = (svf_c < Real(0.999))
                                                     ? (svf_c * lw_fl_c + (Real(1.0) - svf_c) * em_c * b_c)
                                                     : lw_fl_c;
                        const Real lw_net_c = (svf_c < Real(0.999))
                                                  ? (em_c * (lw_dn_eff_c - b_c))
                                                  : (lw_fl_c - (em_c * b_c + (Real(1.0) - em_c) * lw_fl_c));

                        v_swd(e, tj, ti) = Kokkos::isfinite(sw_dn_c) ? sw_dn_c : Real(0.0);
                        v_swn(e, tj, ti) = Kokkos::isfinite(sw_net_c) ? sw_net_c : Real(0.0);
                        v_lwd(e, tj, ti) = Kokkos::isfinite(lw_dn_eff_c) ? lw_dn_eff_c : Real(0.0);
                        v_lwn(e, tj, ti) = Kokkos::isfinite(lw_net_c) ? lw_net_c : Real(0.0);
                    };

                    // Corner (0, 1): 2nd-order centered interpolation (or 1-sided linear extrapolation at edge)
                    const Real sw_01 = has_r ? (Real(0.5) * (sw_tr00 + sw_tr01))
                                             : (has_l ? Kokkos::max(Real(0.0), Real(1.5) * sw_tr00 - Real(0.5) * sw_tr01) : sw_tr00);
                    const Real lw_01 = has_r ? (Real(0.5) * (lw_fl00 + lw_fl01))
                                             : (has_l ? Kokkos::max(Real(0.0), Real(1.5) * lw_fl00 - Real(0.5) * lw_fl01) : lw_fl00);
                    apply_local_2km(gj0, gi0 + 1, sw_01, lw_01);

                    // Corner (1, 0): 2nd-order centered interpolation (or 1-sided linear extrapolation at edge)
                    const Real sw_10 = has_u ? (Real(0.5) * (sw_tr00 + sw_tr10))
                                             : (has_d ? Kokkos::max(Real(0.0), Real(1.5) * sw_tr00 - Real(0.5) * sw_tr10) : sw_tr00);
                    const Real lw_10 = has_u ? (Real(0.5) * (lw_fl00 + lw_fl10))
                                             : (has_d ? Kokkos::max(Real(0.0), Real(1.5) * lw_fl00 - Real(0.5) * lw_fl10) : lw_fl00);
                    apply_local_2km(gj0 + 1, gi0, sw_10, lw_10);

                    // Corner (1, 1): bilinear interior or exact 2nd-order parallelogram (sw_01 + sw_10 - sw_00)
                    const Real sw_11 = has_ru ? (Real(0.25) * (sw_tr00 + sw_tr01 + sw_tr10 + sw_tr11))
                                              : Kokkos::max(Real(0.0), sw_01 + sw_10 - sw_tr00);
                    const Real lw_11 = has_ru ? (Real(0.25) * (lw_fl00 + lw_fl01 + lw_fl10 + lw_fl11))
                                              : Kokkos::max(Real(0.0), lw_01 + lw_10 - lw_fl00);
                    apply_local_2km(gj0 + 1, gi0 + 1, sw_11, lw_11);

                    // Interpolate smooth clear-sky vertical radiative heating profile
                    for (int k = 0; k < nz; ++k) {
                        const Real r00 = static_cast<Real>(v_rad(e, k, gj0, gi0));
                        const Real r01 = has_r  ? static_cast<Real>(v_rad(e, k, gj0, gi0 + 2))
                                                : (has_l ? static_cast<Real>(v_rad(e, k, gj0, gi0 - 2)) : r00);
                        const Real r10 = has_u  ? static_cast<Real>(v_rad(e, k, gj0 + 2, gi0))
                                                : (has_d ? static_cast<Real>(v_rad(e, k, gj0 - 2, gi0)) : r00);
                        const Real r11 = has_ru ? static_cast<Real>(v_rad(e, k, gj0 + 2, gi0 + 2)) : r00;
                        const Real out_01 = has_r ? (Real(0.5) * (r00 + r01))
                                                  : (has_l ? (Real(1.5) * r00 - Real(0.5) * r01) : r00);
                        const Real out_10 = has_u ? (Real(0.5) * (r00 + r10))
                                                  : (has_d ? (Real(1.5) * r00 - Real(0.5) * r10) : r00);
                        const Real out_11 = has_ru ? (Real(0.25) * (r00 + r01 + r10 + r11))
                                                   : (out_01 + out_10 - r00);
                        v_rad(e, k, gj0, gi0 + 1)     = static_cast<StorageReal>(out_01);
                        v_rad(e, k, gj0 + 1, gi0)     = static_cast<StorageReal>(out_10);
                        v_rad(e, k, gj0 + 1, gi0 + 1) = static_cast<StorageReal>(out_11);
                    }
                });
        }

        // 2. Evaluate Q-DEIM sample columns & project onto clear-sky tiles 100% on device
        if (use_qdeim) {
            const int n_qsamp = total_qdeim_samples_;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
            if constexpr (rad_ts > 0) {
                const int n_qteams = (n_qsamp + rad_ts - 1) / rad_ts_div;
                const size_t qrad_smem_bytes = echo::radiation::rad_smem_team_bytes(nz, rad_ts);
                auto qrad_policy = echo::radiation::make_rad_smem_team_policy(n_qteams, nz, rad_ts);
                Kokkos::parallel_for(
                    "ffsl3d.rad_qdeim_samples_smem",
                    qrad_policy,
                    KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                        Real* smem_ptr = static_cast<Real*>(team.team_scratch(0).get_shmem(qrad_smem_bytes));
                        const int tid = team.team_rank();
                        const int tsz = team.team_size();
                        const int base = team.league_rank() * rad_ts;
                        for (int off = tid; off < rad_ts; off += tsz) {
                            const int q = base + off;
                            if (q >= n_qsamp) break;
                            const int gj = ng + d_sj(q);
                            const int gi = ng + d_si(q);
                            Ffsl3DRadColumnDev col{
                                0, gj, gi, q, has_2cat, has_3mom, has_3mom_c2, has_smoke_rad, use_snow_age,
                                v_thp, v_pip, v_qv, v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni, v_tke,
                                v_qi2, v_qir2, v_bir2, v_ni2, v_zi1, v_zi2, v_qsmk,
                                v_thb, v_pib, v_rhob, v_dzs,
                                v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf,
                                v_for, v_urb, v_gvf, v_swe, v_snage, v_rhosn, v_ts, v_pblh,
                                v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                            };
                            echo::radiation::compute_radiation_column_smem(
                                col, smem_ptr, tid, tsz, nz, doy, utc_now, has_moist, has_ice, has_smoke_rad);
                        }
                    });
            } else
#endif
            if (nz <= 64) {
                Kokkos::parallel_for(
                    "ffsl3d.rad_qdeim_samples_64",
                    Kokkos::RangePolicy<ExecSpace>(0, n_qsamp),
                    KOKKOS_LAMBDA(int q) {
                        const int gj = ng + d_sj(q);
                        const int gi = ng + d_si(q);
                        Ffsl3DRadColumnDev col{
                            0, gj, gi, q, has_2cat, has_3mom, has_3mom_c2, has_smoke_rad, use_snow_age,
                            v_thp, v_pip, v_qv, v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni, v_tke,
                            v_qi2, v_qir2, v_bir2, v_ni2, v_zi1, v_zi2, v_qsmk,
                            v_thb, v_pib, v_rhob, v_dzs,
                            v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf,
                            v_for, v_urb, v_gvf, v_swe, v_snage, v_rhosn, v_ts, v_pblh,
                            v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                        };
                        echo::radiation::compute_radiation_column<64>(col, nz, doy, utc_now, has_moist, has_ice, has_smoke_rad);
                    });
            } else {
                Kokkos::parallel_for(
                    "ffsl3d.rad_qdeim_samples",
                    Kokkos::RangePolicy<ExecSpace>(0, n_qsamp),
                    KOKKOS_LAMBDA(int q) {
                        const int gj = ng + d_sj(q);
                        const int gi = ng + d_si(q);
                        Ffsl3DRadColumnDev col{
                            0, gj, gi, q, has_2cat, has_3mom, has_3mom_c2, has_smoke_rad, use_snow_age,
                            v_thp, v_pip, v_qv, v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni, v_tke,
                            v_qi2, v_qir2, v_bir2, v_ni2, v_zi1, v_zi2, v_qsmk,
                            v_thb, v_pib, v_rhob, v_dzs,
                            v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf,
                            v_for, v_urb, v_gvf, v_swe, v_snage, v_rhosn, v_ts, v_pblh,
                            v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                        };
                        echo::radiation::compute_radiation_column<echo::radiation::RAD_MAX_NZ>(
                            col, nz, doy, utc_now, has_moist, has_ice, has_smoke_rad);
                    });
            }

            Kokkos::parallel_for(
                "ffsl3d.rad_qdeim_project",
                Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>({0, 0}, {ny, nx}),
                KOKKOS_LAMBDA(int j, int i) {
                    const int t_idx = (j / TILE_N) * nt_x + (i / TILE_N);
                    if (d_clr(t_idx) == 0u) return;

                    const int ns   = d_ns(t_idx);
                    const int soff = d_soff(t_idx);
                    const int lj   = j % TILE_N;
                    const int li   = i % TILE_N;
                    const int cell = lj * TILE_N + li;
                    const int p_row = d_poff(t_idx) + cell * ns;
                    const int gj   = ng + j;
                    const int gi   = ng + i;

                    double swd = 0.0, lwd = 0.0;
                    for (int q = 0; q < ns; ++q) {
                        const double w = d_proj(p_row + q);
                        swd += w * d_ss(soff + q, 0);
                        lwd += w * d_ss(soff + q, 2);
                    }
                    const double swd_c = Kokkos::max(0.0, swd);
                    const double lwd_c = Kokkos::max(0.0, lwd);

                    // Compute local 2 km surface SW_net & LW_net from smooth projected downwelling fluxes
                    // using unified surface albedo & emissivity (matching radiation_column & surface_column)
                    Real alb_sfc_r = Real(0.0), em_sfc_r = Real(0.0);
                    const Real mu0_q = (swd_c > 0.0 && v_lm(gj, gi) < Real(0.9999))
                                           ? echo::radiation::cosine_solar_zenith(v_lat(gj, gi), v_lon(gj, gi), doy, utc_now)
                                           : Real(-1.0);
                    rad2_eval_sfc_props(v_lm(gj, gi), v_if(gj, gi), v_swe(0, gj, gi),
                                        use_snow_age ? v_snage(0, gj, gi) : Real(-1.0),
                                        v_alb(gj, gi), v_em(gj, gi), alb_sfc_r, em_sfc_r,
                                        v_for(gj, gi), v_urb(gj, gi), v_gvf(gj, gi), v_rhosn(0, gj, gi), mu0_q);
                    const double alb_sfc = static_cast<double>(alb_sfc_r);
                    const double em_sfc  = static_cast<double>(em_sfc_r);
                    const double ts_k = Kokkos::max(180.0, Kokkos::min(350.0, static_cast<double>(v_ts(0, gj, gi))));
                    const double ts2 = ts_k * ts_k;
                    const double b_sfc = 5.670374419e-8 * ts2 * ts2;

                    v_swd(0, gj, gi) = static_cast<Real>(swd_c);
                    v_swn(0, gj, gi) = static_cast<Real>(Kokkos::max(0.0, swd_c * (1.0 - alb_sfc)));
                    v_lwd(0, gj, gi) = static_cast<Real>(lwd_c);
                    v_lwn(0, gj, gi) = static_cast<Real>(em_sfc * (lwd_c - b_sfc));

                    for (int k = 0; k < nz; ++k) {
                        double acc = 0.0;
                        for (int q = 0; q < ns; ++q) {
                            acc += d_proj(p_row + q) * d_rs(soff + q, k);
                        }
                        v_rad(0, k, gj, gi) = static_cast<StorageReal>(acc);
                    }
                });
        }

        const int tot_cols  = ne * ny * nx;
        const int eval_cols = use_qdeim
                                  ? (tot_cols - total_qdeim_tiles_ * 256 + total_qdeim_samples_)
                                  : tot_cols;
        stats_.qdeim_rad_col_frac = static_cast<double>(eval_cols) / static_cast<double>(std::max(1, tot_cols));
        rad_initialized_ = true;
        last_rad_time_s_ = state.sim_time_s;
        last_rad_sw_utc_s_ = utc_now;
    }

    // Rescale cached sw_down/sw_net to step-midpoint live solar zenith on every step BEFORE step_surface.
    if (last_rad_sw_utc_s_ >= 0.0 && eff_rad_dt > 0.0) {
        const double cur_utc_s = mcfg_.start_utc_seconds + state.sim_time_s + ((dt > 0.0) ? (0.5 * dt) : 0.0);
        echo::radiation::rescale_sw_zenith(grid_, mcfg_, state, last_rad_sw_utc_s_, cur_utc_s);
        last_rad_sw_utc_s_ = cur_utc_s;
    }

    if (dt > 0.0) {
        echo::radiation::apply_radiation_tendency(grid_, mcfg_, state, dt);
    }
}

void Ffsl3DDycore::step_wet_compacted_p3(State& state, double dt, bool update_diag,
                                         const echo::ensemble::SPPFields* spp) {
    if (!mcfg_.enable_microphysics) {
        stats_.wet_p3_cell_frac = 0.0;
        stats_.wet_p3_col_frac  = 0.0;
        return;
    }

    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;
    const bool enable_ice = mcfg_.enable_p3_ice;
    if (enable_ice && mcfg_.enable_p3_2cat_ice && !state.has_p3_2cat()) {
        state.enable_p3_2cat_storage();
    }
    const bool enable_2cat = enable_ice && mcfg_.enable_p3_2cat_ice && state.has_p3_2cat();
    if (enable_ice && mcfg_.enable_p3_3mom_ice &&
        (!state.has_p3_3mom() || (enable_2cat && !state.has_p3_3mom_cat2()))) {
        state.allocate_p3_3mom();
    }
    if (mcfg_.enable_smoke_tracer && !state.has_smoke()) {
        state.allocate_smoke();
    }
    const bool enable_3mom   = enable_ice && mcfg_.enable_p3_3mom_ice && state.has_p3_3mom();
    const bool enable_smoke  = mcfg_.enable_smoke_tracer && state.has_smoke();
    const bool smoke_ccn_fb  = enable_smoke && mcfg_.smoke_ccn_feedback;
    const bool has_smoke_dep = enable_smoke && state.has_smoke_dep();
    const bool use_spp       = (spp != nullptr) && spp->allocated();
    const echo::ensemble::SPPFields spp_v = use_spp ? *spp : echo::ensemble::SPPFields{};
    const bool accum_snow  = mcfg_.enable_surface;
    const Real nc0 = static_cast<Real>(mcfg_.p3_nc0);
    // 2M/3M P3 microphysics cadence (<= 30 s per conversion substep; sedimentation runs exact
    // per-column Courant n_sed = ceil(cfl_max) substepping inside step_p3_column!)
    const int n_sub = std::max(1, static_cast<int>(std::ceil(dt / 30.0)));
    const uint32_t sed_step = ++state.p3_sed_step;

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
    auto q_smoke       = state.q_smoke;
    auto pr_rain       = state.precip_rain;
    auto pr_ice        = state.precip_ice;
    auto step_pr_rain  = state.sfc.step_precip_rain;
    auto step_pr_ice   = state.sfc.step_precip_ice;
    auto smoke_wet_dep = state.smoke_wet_dep;
    auto smoke_dry_dep = state.smoke_dry_dep;
    auto land_mask     = state.sfc.land_mask;
    auto th_bar    = ref_.theta_bar;
    auto pi_bar    = ref_.pi_bar;
    auto dz_s      = grid_.dz_s;
    auto rdry      = rho_dry_;

    constexpr Real q_tiny = Real(1.0e-10);
    constexpr Real p0_r   = static_cast<Real>(phys::p0);

    // -------------------------------------------------------------------------
    // Coalesced Early-Break Wet-Column Marking & Stream Compaction
    //       (1e-10 mass floor + conservative dust cleanup into FP32 qv; zero reads
    //        of child moment views on clean dry columns; updates 3-bit qcond_tile_mask_!)
    // -------------------------------------------------------------------------
    const int64_t n_cols = static_cast<int64_t>(ne) * ny * nx;
    const int64_t nx64   = nx;
    const int64_t ny64   = ny;
    auto col_flags  = wet_col_flags_;
    auto col_queue  = wet_col_queue_;
    auto h_zs       = helm_.z_s;
    auto h1_2d      = helm_.h1_2d;
    auto h2_2d      = helm_.h2_2d;

    Kokkos::parallel_for(
        "ffsl3d.p3_mark_wet_cols",
        make_policy_3d({0, 0, 0}, {ne, ny, nx}),
        KOKKOS_LAMBDA(int e, int j_loc, int i_loc) {
            const int gj = ng + j_loc;
            const int gi = ng + i_loc;
            const int64_t cidx = (static_cast<int64_t>(e) * ny64 + j_loc) * nx64 + i_loc;
            const float h1c = h1_2d(j_loc, i_loc);
            const float h2c = h2_2d(j_loc, i_loc);

            bool col_wet = false;
            for (int k = 0; k < nz; ++k) {
                const Real qc_k  = static_cast<Real>(qc(e, k, gj, gi));
                const Real qr_k  = static_cast<Real>(qr(e, k, gj, gi));
                const Real qi_k  = enable_ice  ? static_cast<Real>(qi(e, k, gj, gi)) : Real(0.0);
                const Real qi2_k = enable_2cat ? static_cast<Real>(qi2(e, k, gj, gi)) : Real(0.0);
                if (qc_k > q_tiny || qr_k > q_tiny || qi_k > q_tiny || qi2_k > q_tiny) {
                    col_wet = true;
                    break;
                }
                if (enable_smoke && static_cast<Real>(q_smoke(e, k, gj, gi)) > Real(1.0e-20)) {
                    col_wet = true;
                    break;
                }
                // Conservatively fold rare sub-1e-10 BF16 dust into FP32 qv & zero paired child moments
                if (qc_k > Real(0.0)) {
                    qv(e, k, gj, gi) = qv(e, k, gj, gi) + qc_k;
                    qc(e, k, gj, gi) = StorageReal(0.0f);
                    nc(e, k, gj, gi) = StorageReal(0.0f);
                }
                if (qr_k > Real(0.0)) {
                    qv(e, k, gj, gi) = qv(e, k, gj, gi) + qr_k;
                    qr(e, k, gj, gi) = StorageReal(0.0f);
                    nr(e, k, gj, gi) = StorageReal(0.0f);
                }
                if (qi_k > Real(0.0)) {
                    qv(e, k, gj, gi)  = qv(e, k, gj, gi) + qi_k;
                    qi(e, k, gj, gi)  = StorageReal(0.0f);
                    ni(e, k, gj, gi)  = StorageReal(0.0f);
                    qir(e, k, gj, gi) = StorageReal(0.0f);
                    bir(e, k, gj, gi) = StorageReal(0.0f);
                    if (enable_3mom) zi1(e, k, gj, gi) = StorageReal(0.0f);
                }
                if (qi2_k > Real(0.0)) {
                    qv(e, k, gj, gi)   = qv(e, k, gj, gi) + qi2_k;
                    qi2(e, k, gj, gi)  = StorageReal(0.0f);
                    ni2(e, k, gj, gi)  = StorageReal(0.0f);
                    qir2(e, k, gj, gi) = StorageReal(0.0f);
                    bir2(e, k, gj, gi) = StorageReal(0.0f);
                    if (enable_3mom) zi2(e, k, gj, gi) = StorageReal(0.0f);
                }
                const Real qv_k = qv(e, k, gj, gi);
                if (qv_k > Real(1.0e-6)) {
                    const Real z_k = static_cast<Real>(h_zs.eval_col(h1c, h2c, k));
                    if (z_k <= Real(18000.0)) {
                        const Real pi_tot = Kokkos::max(Real(0.05), pi_bar.eval_at_z(z_k) + pip(e, k, gj, gi));
                        const Real p_tot  = echo::microphysics::fast_p_from_pi(pi_tot, p0_r);
                        const Real T      = (th_bar.eval_at_z(z_k) + thp(e, k, gj, gi)) * pi_tot;
                        if (qv_k > echo::microphysics::qsat_from_es(echo::microphysics::esat_liquid(T), p_tot)) {
                            col_wet = true;
                            break;
                        } else if (enable_ice && T < Real(268.15) &&
                                   qv_k > Real(1.15) * echo::microphysics::qsat_from_es(echo::microphysics::esat_ice(T), p_tot)) {
                            col_wet = true;
                            break;
                        }
                    }
                }
            }
            col_flags(cidx) = col_wet ? static_cast<uint8_t>(1u) : static_cast<uint8_t>(0u);
        });

    // Zero-host-sync 32-column warp-coherent atomic strip compaction (e, j, i/32):
    //   - Eliminates blocking parallel_scan host sync completely!
    //   - Active warps load 32 contiguous i-columns -> 100% 128-B coalesced HBM3 across all 12 4D views!
    // On GPU / GPU-layout, dispatches step_p3_column_smem via persistent TeamPolicy with
    //     warp-strided SMEM (0 B local-memory spill, guarded by scratch_size_max(0) with exact fallback!).
    const int n_strips_x     = (nx + 31) / 32;
    const int64_t n_strips_x64 = n_strips_x;
    const int64_t n_strips   = static_cast<int64_t>(ne) * ny64 * n_strips_x64;
    auto strip_queue = wet_strip_queue_;
    auto p3_counts   = d_p3_counts_;

    Kokkos::parallel_for(
        "ffsl3d.p3_zero_counts",
        Kokkos::RangePolicy<ExecSpace>(0, 2),
        KOKKOS_LAMBDA(int idx) { p3_counts(idx) = 0; });

    Kokkos::parallel_for(
        "ffsl3d.p3_compact_wet_strips_dev",
        Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_strips),
        KOKKOS_LAMBDA(int64_t sidx) {
            const int sx    = static_cast<int>(sidx % n_strips_x64);
            const int j_loc = static_cast<int>((sidx / n_strips_x64) % ny64);
            const int e     = static_cast<int>(sidx / (n_strips_x64 * ny64));
            const int i0    = sx * 32;
            const int i1    = Kokkos::min(nx, i0 + 32);
            const int64_t row = (static_cast<int64_t>(e) * ny64 + j_loc) * nx64;
            int cnt = 0;
            for (int i = i0; i < i1; ++i) {
                cnt += ((col_flags(row + i) & static_cast<uint8_t>(1u)) != 0u) ? 1 : 0;
            }
            if (cnt > 0) {
                const int slot = Kokkos::atomic_fetch_add(&p3_counts(0), 1);
                strip_queue(slot) = static_cast<int>(sidx);
                Kokkos::atomic_fetch_add(&p3_counts(1), cnt);
            }
        });

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    // GPU / GPU-layout: 100% zero-host-sync persistent warp-strip dispatch with SMEM!
    {
        const int max_teams = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(n_strips, 16384)));
        const size_t bytes_per_thr = static_cast<size_t>(echo::microphysics::P3_SED_SMEM_FLOATS_PER_THREAD) * sizeof(Real);
        // Use high-occupancy persistent RangePolicy<LaunchBounds<128,4>> (0 B SMEM -> full 228 KB H100 L1,
        // avoiding 16-thread half-warp 32 KB SMEM occupancy cliff) with zero host sync!
        constexpr int p3_ts = 0;
        (void)bytes_per_thr;
        if (p3_ts > 0 && !enable_3mom && !enable_smoke && !use_spp) {
            const size_t smem_bytes = static_cast<size_t>(p3_ts) * bytes_per_thr;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
            Kokkos::TeamPolicy<ExecSpace> p3_tpol(max_teams, p3_ts);
#else
            Kokkos::TeamPolicy<ExecSpace> p3_tpol(max_teams, Kokkos::AUTO);
#endif
            p3_tpol.set_scratch_size(0, Kokkos::PerTeam(smem_bytes + 256u));

            if (enable_2cat) {
                Kokkos::parallel_for(
                    "ffsl3d.p3_smem_persistent_2cat", p3_tpol,
                    KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                        const int n_ws = p3_counts(0);
                        if (team.league_rank() >= n_ws) return;
                        Real* smem_ptr = static_cast<Real*>(team.team_scratch(0).get_shmem(smem_bytes));
                        const int tid = team.team_rank();
                        const int tsz = team.team_size();
                        for (int strip = team.league_rank(); strip < n_ws; strip += team.league_size()) {
                            const int64_t sidx = static_cast<int64_t>(strip_queue(strip));
                            const int sx    = static_cast<int>(sidx % n_strips_x64);
                            const int j_loc = static_cast<int>((sidx / n_strips_x64) % ny64);
                            const int e     = static_cast<int>(sidx / (n_strips_x64 * ny64));
                            for (int lane = tid; lane < 32; lane += tsz) {
                                const int i_loc = sx * 32 + lane;
                                if (i_loc >= nx) break;
                                const int64_t cidx = (static_cast<int64_t>(e) * ny64 + j_loc) * nx64 + i_loc;
                                if ((col_flags(cidx) & static_cast<uint8_t>(1u)) == 0u) continue;
                                const int gj = ng + j_loc;
                                const int gi = ng + i_loc;
                                Ffsl3DP3Column col{
                                    e, j_loc, i_loc, gj, gi, accum_snow, false, false, spp_v,
                                    thp, pip, w,
                                    qv, qc, nc, qr, nr, qi, qir, bir, ni,
                                    qi2, qir2, bir2, ni2,
                                    zi1, zi2, q_smoke,
                                    pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep,
                                    land_mask,
                                    th_bar, pi_bar, dz_s, rdry
                                };
                                uint8_t p3_pb = 0u;
                                echo::microphysics::step_p3_column_smem<true>(
                                    col, smem_ptr, tid, tsz, nz, dt, enable_ice, nc0, n_sub,
                                    (ne == 1) ? &p3_pb : nullptr, sed_step);
                                if (ne == 1) {
                                    col_flags(cidx) = static_cast<uint8_t>((p3_pb & static_cast<uint8_t>(7u)) << 1);
                                }
                            }
                        }
                    });
            } else {
                Kokkos::parallel_for(
                    "ffsl3d.p3_smem_persistent", p3_tpol,
                    KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                        const int n_ws = p3_counts(0);
                        if (team.league_rank() >= n_ws) return;
                        Real* smem_ptr = static_cast<Real*>(team.team_scratch(0).get_shmem(smem_bytes));
                        const int tid = team.team_rank();
                        const int tsz = team.team_size();
                        for (int strip = team.league_rank(); strip < n_ws; strip += team.league_size()) {
                            const int64_t sidx = static_cast<int64_t>(strip_queue(strip));
                            const int sx    = static_cast<int>(sidx % n_strips_x64);
                            const int j_loc = static_cast<int>((sidx / n_strips_x64) % ny64);
                            const int e     = static_cast<int>(sidx / (n_strips_x64 * ny64));
                            for (int lane = tid; lane < 32; lane += tsz) {
                                const int i_loc = sx * 32 + lane;
                                if (i_loc >= nx) break;
                                const int64_t cidx = (static_cast<int64_t>(e) * ny64 + j_loc) * nx64 + i_loc;
                                if ((col_flags(cidx) & static_cast<uint8_t>(1u)) == 0u) continue;
                                const int gj = ng + j_loc;
                                const int gi = ng + i_loc;
                                Ffsl3DP3Column col{
                                    e, j_loc, i_loc, gj, gi, accum_snow, false, false, spp_v,
                                    thp, pip, w,
                                    qv, qc, nc, qr, nr, qi, qir, bir, ni,
                                    qi2, qir2, bir2, ni2,
                                    zi1, zi2, q_smoke,
                                    pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep,
                                    land_mask,
                                    th_bar, pi_bar, dz_s, rdry
                                };
                                uint8_t p3_pb = 0u;
                                echo::microphysics::step_p3_column_smem<false>(
                                    col, smem_ptr, tid, tsz, nz, dt, enable_ice, nc0, n_sub,
                                    (ne == 1) ? &p3_pb : nullptr, sed_step);
                                if (ne == 1) {
                                    col_flags(cidx) = static_cast<uint8_t>((p3_pb & static_cast<uint8_t>(7u)) << 1);
                                }
                            }
                        }
                    });
            }
        } else {
            // High-occupancy persistent RangePolicy dispatch (all 8 2Cat x 3Mom x Smoke modes + SPP)
            const int64_t n_launch = static_cast<int64_t>(max_teams) * 32;
            const int stride_strips = max_teams;
            const int p3_mode = (enable_2cat ? 1 : 0) | (enable_3mom ? 2 : 0) | (enable_smoke ? 4 : 0);
            switch (p3_mode) {
                case 0: dispatch_ffsl3d_p3_strips<false, false, false>("ffsl3d.p3_persistent_fb", n_launch, stride_strips, true, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
                case 1: dispatch_ffsl3d_p3_strips<true,  false, false>("ffsl3d.p3_persistent_fb_2cat", n_launch, stride_strips, true, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
                case 2: dispatch_ffsl3d_p3_strips<false, true,  false>("ffsl3d.p3_persistent_fb_3m", n_launch, stride_strips, true, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
                case 3: dispatch_ffsl3d_p3_strips<true,  true,  false>("ffsl3d.p3_persistent_fb_2cat_3m", n_launch, stride_strips, true, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
                case 4: dispatch_ffsl3d_p3_strips<false, false, true >("ffsl3d.p3_persistent_fb_smk", n_launch, stride_strips, true, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
                case 5: dispatch_ffsl3d_p3_strips<true,  false, true >("ffsl3d.p3_persistent_fb_2cat_smk", n_launch, stride_strips, true, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
                case 6: dispatch_ffsl3d_p3_strips<false, true,  true >("ffsl3d.p3_persistent_fb_3m_smk", n_launch, stride_strips, true, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
                default: dispatch_ffsl3d_p3_strips<true, true,  true >("ffsl3d.p3_persistent_fb_2cat_3m_smk", n_launch, stride_strips, true, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
            }
        }
        if (update_diag) {
            Kokkos::deep_copy(h_p3_counts_, d_p3_counts_);
            stats_.wet_p3_col_frac  = static_cast<double>(h_p3_counts_(1)) / static_cast<double>(std::max<int64_t>(1, n_cols));
            stats_.wet_p3_cell_frac = stats_.wet_p3_col_frac;
        }
    }
#else
    // Fast CPU OpenMP path: d_p3_counts_ is already in HostSpace (0 PCIe sync), stack buf in L1 cache!
    (void)update_diag;
    const int n_wet_strips = d_p3_counts_(0);
    const int n_wet_cols   = d_p3_counts_(1);
    stats_.wet_p3_col_frac  = static_cast<double>(n_wet_cols) / static_cast<double>(std::max<int64_t>(1, n_cols));
    stats_.wet_p3_cell_frac = stats_.wet_p3_col_frac;

    if (n_wet_strips > 0) {
        const int64_t n_launch = static_cast<int64_t>(n_wet_strips) * 32;
        const int p3_mode = (enable_2cat ? 1 : 0) | (enable_3mom ? 2 : 0) | (enable_smoke ? 4 : 0);
        switch (p3_mode) {
            case 0: dispatch_ffsl3d_p3_strips<false, false, false>("ffsl3d.p3_compacted_launch", n_launch, n_wet_strips, false, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
            case 1: dispatch_ffsl3d_p3_strips<true,  false, false>("ffsl3d.p3_compacted_launch_2cat", n_launch, n_wet_strips, false, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
            case 2: dispatch_ffsl3d_p3_strips<false, true,  false>("ffsl3d.p3_compacted_launch_3m", n_launch, n_wet_strips, false, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
            case 3: dispatch_ffsl3d_p3_strips<true,  true,  false>("ffsl3d.p3_compacted_launch_2cat_3m", n_launch, n_wet_strips, false, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
            case 4: dispatch_ffsl3d_p3_strips<false, false, true >("ffsl3d.p3_compacted_launch_smk", n_launch, n_wet_strips, false, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
            case 5: dispatch_ffsl3d_p3_strips<true,  false, true >("ffsl3d.p3_compacted_launch_2cat_smk", n_launch, n_wet_strips, false, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
            case 6: dispatch_ffsl3d_p3_strips<false, true,  true >("ffsl3d.p3_compacted_launch_3m_smk", n_launch, n_wet_strips, false, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
            default: dispatch_ffsl3d_p3_strips<true, true,  true >("ffsl3d.p3_compacted_launch_2cat_3m_smk", n_launch, n_wet_strips, false, ne, nx, ny64, n_strips_x64, nx64, nz, ng, dt, enable_ice, nc0, n_sub, smoke_ccn_fb, accum_snow, has_smoke_dep, use_spp, spp_v, sed_step, p3_counts, strip_queue, col_flags, thp, pip, w, qv, qc, nc, qr, nr, qi, qir, bir, ni, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke, pr_rain, pr_ice, step_pr_rain, step_pr_ice, smoke_wet_dep, smoke_dry_dep, land_mask, th_bar, pi_bar, dz_s, rdry); break;
        }
    }
#endif

    // Build 3-bit 16x16 liquid/ice1/ice2 qcond_tile_mask_ for next step's advection, RHS, and transport
    // (bit0 = liquid active, bit1 = ice1 active, bit2 = ice2 active; skips clear & single-phase tiles!)
    if (ne == 1) {
        auto qcm = qcond_tile_mask_;
        const uint8_t full_mask = enable_2cat ? static_cast<uint8_t>(14u) : static_cast<uint8_t>(6u);
        Kokkos::parallel_for(
            "ffsl3d.p3_build_qcond_mask",
            make_ffsl_policy_2d(nt_y_, nt_x_),
            KOKKOS_LAMBDA(int ty, int tx) {
                const int j0 = ty * TILE_N;
                const int i0 = tx * TILE_N;
                const int j1 = Kokkos::min(ny, j0 + TILE_N);
                const int i1 = Kokkos::min(nx, i0 + TILE_N);
                uint8_t acc = 0u;
                for (int j = j0; j < j1 && (acc & full_mask) != full_mask; ++j) {
                    const int64_t row = static_cast<int64_t>(j) * nx64;
                    for (int i = i0; i < i1; ++i) {
                        acc |= col_flags(row + i);
                        if ((acc & full_mask) == full_mask) break;
                    }
                }
                qcm(ty, tx) = (((acc & 2u) != 0u) ? 1ULL : 0ULL) |
                              (((acc & 4u) != 0u) ? 2ULL : 0ULL) |
                              (((acc & 8u) != 0u) ? 4ULL : 0ULL);
            });
        qcond_mask_valid_ = true;
    }
}

void Ffsl3DDycore::apply_diabatic_exner_coupling(State& state) {
    if (dphi_diab_.size() == 0) return;
    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;
    const bool has_moist = mcfg_.enable_microphysics;
    const Real cp_rd_cv  = static_cast<Real>(phys::cp * phys::Rd_cv);
    const Real rv_m1     = static_cast<Real>(phys::rv_rd_m1);

    auto th_bar = ref_.theta_bar;
    auto pi_bar = ref_.pi_bar;
    auto thp    = state.theta_p;
    auto pip    = state.pi_p;
    auto qv     = state.qv;
    auto dphi_d = dphi_diab_;

    // Store deferred diabatic thermal expansion dphi_diab = cp*(Rd/cv)*(pi/thv)*dthv into dphi_diab_
    // for smooth Helmholtz projection (Wm + L)*dphi = Wm*(phi_adv + dphi_diab - phi^n) on the next step
    // instead of dumping raw unprojected isochoric d(pi') shocks directly into state.pi_p!
    // For n_ens == 1, thp_buf_/phi_adv_ are aliased as LayoutRight (nz, ny, nx) during physics
    // -> 100% 128-B coalesced reads/writes on ALL 8 views with ZERO SRAM transpose!
    if (ne == 1) {
        RightView3DUnmanaged<Real> th_pre1(thp_buf_.data(), nz, ny, nx);
        RightView3DUnmanaged<Real> qv_pre1(phi_adv_.data(), nz, ny, nx);
        Kokkos::parallel_for(
            "ffsl3d.diabatic_exner_coupling_1",
            make_policy_3d({0, 0, 0}, {nz, ny, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const int gj = ng + j;
                const int gi = ng + i;
                const Real thb     = th_bar(k, gj, gi);
                const Real th_old  = thb + th_pre1(k, j, i);
                const Real th_new  = thb + thp(0, k, gj, gi);
                const Real qv_old  = has_moist ? Kokkos::max(Real(0.0), qv_pre1(k, j, i)) : Real(0.0);
                const Real qv_new  = has_moist ? Kokkos::max(Real(0.0), qv(0, k, gj, gi)) : Real(0.0);
                const Real thv_old = th_old * (Real(1.0) + rv_m1 * qv_old);
                const Real thv_new = th_new * (Real(1.0) + rv_m1 * qv_new);
                const Real dthv    = thv_new - thv_old;
                Real dphi_val = Real(0.0);
                if (dthv != Real(0.0)) {
                    const Real pi_tot  = Kokkos::max(Real(0.05), pi_bar(k, gj, gi) + pip(0, k, gj, gi));
                    const Real thv_mid = Kokkos::max(Real(100.0), Real(0.5) * (thv_old + thv_new));
                    dphi_val = cp_rd_cv * (pi_tot / thv_mid) * dthv;
                }
                dphi_d(0, k, j, i) = dphi_val;
            });
    } else {
        auto th_pre = thp_pre_;
        auto qv_pre = qv_pre_;
        Kokkos::parallel_for(
            "ffsl3d.diabatic_exner_coupling",
            make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                const int gj = ng + j;
                const int gi = ng + i;
                const Real thb     = th_bar(k, gj, gi);
                const Real th_old  = thb + th_pre(e, k, gj, gi);
                const Real th_new  = thb + thp(e, k, gj, gi);
                const Real qv_old  = has_moist ? Kokkos::max(Real(0.0), qv_pre(e, k, gj, gi)) : Real(0.0);
                const Real qv_new  = has_moist ? Kokkos::max(Real(0.0), qv(e, k, gj, gi))     : Real(0.0);
                const Real thv_old = th_old * (Real(1.0) + rv_m1 * qv_old);
                const Real thv_new = th_new * (Real(1.0) + rv_m1 * qv_new);
                const Real dthv    = thv_new - thv_old;
                Real dphi_val = Real(0.0);
                if (dthv != Real(0.0)) {
                    const Real pi_tot  = Kokkos::max(Real(0.05), pi_bar(k, gj, gi) + pip(e, k, gj, gi));
                    const Real thv_mid = Kokkos::max(Real(100.0), Real(0.5) * (thv_old + thv_new));
                    dphi_val = cp_rd_cv * (pi_tot / thv_mid) * dthv;
                }
                dphi_d(e, k, j, i) = dphi_val;
            });
    }
    dphi_diab_pending_ = true;
}


}  // namespace echo::ffsl
