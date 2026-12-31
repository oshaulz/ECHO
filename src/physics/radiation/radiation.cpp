#include "physics/radiation/radiation.hpp"
#include "physics/radiation/radiation_column.hpp"

namespace echo::radiation {

namespace {

struct CGridRadColumn {
    int e, j, i;
    bool has_2cat;
    bool has_3mom;
    bool has_3mom_c2;
    bool has_smoke;
    bool use_snow_age;
    Real h1_c, h2_c;
    View4D<Real> v_thp, v_pip, v_qv;
    View4D<StorageReal> v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni;
    View4D<Real> v_tke;
    View4D<StorageReal> v_qi2, v_qir2, v_bir2, v_ni2;
    View4D<StorageReal> v_zi1, v_zi2;
    View4D<StorageReal> v_q_smoke;
    View4D<StorageReal> v_rad;
    ReferenceState::RefView v_th_bar, v_pi_bar, v_rho_bar;
    Grid::MetricView v_z_s, v_dz_s;
    View2D<Real> v_lat, v_lon, v_land_mask, v_ice_frac, v_alb_land, v_em_land;
    View2D<Real> v_slope_x, v_slope_y, v_sky_view, v_forest_frac, v_urban_frac, v_gvf;
    View3D<Real> v_snow_swe, v_snow_age, v_rho_snow, v_pblh, v_t_skin;
    View3D<Real> v_sw_down, v_sw_net_sfc, v_lw_down, v_lw_net_sfc;

    ECHO_INLINE Real lat_deg() const       { return v_lat(j, i); }
    ECHO_INLINE Real lon_deg() const       { return v_lon(j, i); }
    ECHO_INLINE Real land_mask() const     { return v_land_mask(j, i); }
    ECHO_INLINE Real ice_frac() const      { return v_ice_frac(j, i); }
    ECHO_INLINE Real albedo_land() const   { return v_alb_land(j, i); }
    ECHO_INLINE Real emiss_land() const    { return v_em_land(j, i); }
    ECHO_INLINE Real slope_x() const       { return v_slope_x(j, i); }
    ECHO_INLINE Real slope_y() const       { return v_slope_y(j, i); }
    ECHO_INLINE Real sky_view() const      { return v_sky_view(j, i); }
    ECHO_INLINE Real forest_frac() const   { return v_forest_frac(j, i); }
    ECHO_INLINE Real urban_frac() const    { return v_urban_frac(j, i); }
    ECHO_INLINE Real gvf() const           { return v_gvf(j, i); }
    ECHO_INLINE Real snow_swe() const      { return v_snow_swe(e, j, i); }
    ECHO_INLINE Real snow_age_days() const { return use_snow_age ? v_snow_age(e, j, i) : Real(-1.0); }
    ECHO_INLINE Real rho_snow() const      { return v_rho_snow(e, j, i); }
    ECHO_INLINE Real pblh() const          { return v_pblh(e, j, i); }
    ECHO_INLINE Real t_skin() const        { return v_t_skin(e, j, i); }

    ECHO_INLINE Real z_s_k(int k) const   { return v_z_s.c0(k) + h1_c * v_z_s.b1(k) + h2_c * v_z_s.b2(k); }
    ECHO_INLINE Real th_bar(int k) const  { return v_th_bar.eval_at_z(z_s_k(k)); }
    ECHO_INLINE Real pi_bar(int k) const  { return v_pi_bar.eval_at_z(z_s_k(k)); }
    ECHO_INLINE Real rho_bar(int k) const { return v_rho_bar.eval_at_z(z_s_k(k)); }
    ECHO_INLINE Real dz_s(int k) const    { return v_dz_s.c0(k) + h1_c * v_dz_s.b1(k) + h2_c * v_dz_s.b2(k); }

    ECHO_INLINE Real thp(int k) const { return v_thp(e, k, j, i); }
    ECHO_INLINE Real pip(int k) const { return v_pip(e, k, j, i); }
    ECHO_INLINE Real qv(int k) const  { return v_qv(e, k, j, i); }
    ECHO_INLINE Real qc(int k) const  { return static_cast<Real>(v_qc(e, k, j, i)); }
    ECHO_INLINE Real nc(int k) const  { return static_cast<Real>(v_nc(e, k, j, i)); }
    ECHO_INLINE Real qr(int k) const  { return static_cast<Real>(v_qr(e, k, j, i)); }
    ECHO_INLINE Real nr(int k) const  { return static_cast<Real>(v_nr(e, k, j, i)); }
    ECHO_INLINE Real qi(int k) const  { return static_cast<Real>(v_qi(e, k, j, i)); }
    ECHO_INLINE Real qir(int k) const { return static_cast<Real>(v_qir(e, k, j, i)); }
    ECHO_INLINE Real bir(int k) const { return static_cast<Real>(v_bir(e, k, j, i)); }
    ECHO_INLINE Real ni(int k) const  { return static_cast<Real>(v_ni(e, k, j, i)); }
    ECHO_INLINE Real qi2(int k) const  { return has_2cat ? static_cast<Real>(v_qi2(e, k, j, i)) : Real(0.0); }
    ECHO_INLINE Real qir2(int k) const { return has_2cat ? static_cast<Real>(v_qir2(e, k, j, i)) : Real(0.0); }
    ECHO_INLINE Real bir2(int k) const { return has_2cat ? static_cast<Real>(v_bir2(e, k, j, i)) : Real(0.0); }
    ECHO_INLINE Real ni2(int k) const  { return has_2cat ? static_cast<Real>(v_ni2(e, k, j, i)) : Real(0.0); }
    ECHO_INLINE Real zi1(int k) const  { return has_3mom ? static_cast<Real>(v_zi1(e, k, j, i)) : Real(0.0); }
    ECHO_INLINE Real zi2(int k) const  { return has_3mom_c2 ? static_cast<Real>(v_zi2(e, k, j, i)) : Real(0.0); }
    ECHO_INLINE Real q_smoke(int k) const { return has_smoke ? static_cast<Real>(v_q_smoke(e, k, j, i)) : Real(0.0); }
    ECHO_INLINE Real tke(int k) const { return v_tke(e, k, j, i); }

    ECHO_INLINE void set_sfc_fluxes(Real sw_dn, Real sw_net, Real lw_dn, Real lw_net) {
        v_sw_down(e, j, i)    = sw_dn;
        v_sw_net_sfc(e, j, i) = sw_net;
        v_lw_down(e, j, i)    = lw_dn;
        v_lw_net_sfc(e, j, i) = lw_net;
    }

    ECHO_INLINE void set_rad_tend(int k, Real dth_dt) {
        v_rad(e, k, j, i) = static_cast<StorageReal>(dth_dt);
    }
};
static_assert(ProductionRadColumnAccessor<CGridRadColumn>);

}  // namespace

void compute_radiation(const Grid& grid, const ReferenceState& ref,
                       const ModelConfig& mcfg, State& state, double sim_time_s,
                       const View4D<StorageReal>* q_smoke_ptr,
                       bool enable_smoke_rad) {
    if (!mcfg.enable_radiation) return;

    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    const int doy = mcfg.start_day_of_year;
    // v5.3.8 NCH-R2: Evaluate solar geometry at midpoint of rad_dt hold window (+0.5*rad_dt).
    const double utc_now = mcfg.start_utc_seconds + sim_time_s +
                           ((mcfg.rad_dt > 0.0) ? (0.5 * mcfg.rad_dt) : 0.0);
    const bool has_moist   = mcfg.enable_microphysics;
    const bool has_ice     = mcfg.enable_microphysics && mcfg.enable_p3_ice;
    const bool has_2cat    = has_ice && mcfg.enable_p3_2cat_ice && state.has_p3_2cat();
    const bool has_3mom    = has_ice && mcfg.enable_p3_3mom_ice && state.has_p3_3mom();
    const bool has_3mom_c2 = has_2cat && has_3mom && state.has_p3_3mom_cat2();
    const bool has_smoke   = enable_smoke_rad && (q_smoke_ptr != nullptr) && (q_smoke_ptr->size() > 0);
    // v5.3.8 NCH-R4: Unconditionally align snow age albedo with surface_layer.cpp.
    const bool use_snow_age = true;
    View4D<StorageReal> q_smoke_v = has_smoke ? *q_smoke_ptr : View4D<StorageReal>{};

    auto thp  = state.theta_p;
    auto pip  = state.pi_p;
    auto qv   = state.qv;
    auto qc   = state.qc;
    auto nc   = state.nc;
    auto qr   = state.qr;
    auto nr   = state.nr;
    auto qi   = state.qi;
    auto qir  = state.qir;
    auto bir  = state.bir;
    auto ni   = state.ni;
    auto qi2  = state.qi2;
    auto qir2 = state.qir2;
    auto bir2 = state.bir2;
    auto ni2  = state.ni2;
    auto zi1  = state.zi1;
    auto zi2  = state.zi2;
    auto tke  = state.tke;
    auto rad  = state.rad_dth_dt;

    auto th_bar  = ref.theta_bar;
    auto pi_bar  = ref.pi_bar;
    auto rho_bar = ref.rho_bar;
    auto z_s     = grid.z_s;
    auto dz_s    = grid.dz_s;
    auto h1      = grid.h_topo1;
    auto h2      = grid.h_topo2;
    auto lat     = grid.lat;
    auto lon     = grid.lon;

    auto land_mask  = state.sfc.land_mask;
    auto ice_frac   = state.sfc.ice_frac;
    auto alb_land   = state.sfc.albedo_land;
    auto em_land    = state.sfc.emiss_land;
    auto slope_x    = state.sfc.slope_x;
    auto slope_y    = state.sfc.slope_y;
    auto sky_view   = state.sfc.sky_view;
    auto forest_f   = state.sfc.forest_frac;
    auto urban_f    = state.sfc.urban_frac;
    auto gvf        = state.sfc.gvf;
    auto snow_swe   = state.sfc.snow_swe;
    auto snow_age   = state.sfc.snow_age_days;
    auto rho_snow   = state.sfc.rho_snow;
    auto pblh       = state.sfc.pblh;
    auto t_skin     = state.sfc.t_skin;
    auto sw_down    = state.sfc.sw_down;
    auto sw_net_sfc = state.sfc.sw_net;
    auto lw_down    = state.sfc.lw_down;
    auto lw_net_sfc = state.sfc.lw_net;

    if (nz <= 64) {
        Kokkos::parallel_for(
            "radiation.correlated_k_column_64",
            make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
            KOKKOS_LAMBDA(int e, int j, int i) {
                CGridRadColumn col{
                    e, j, i, has_2cat, has_3mom, has_3mom_c2, has_smoke, use_snow_age, h1(j, i), h2(j, i),
                    thp, pip, qv, qc, nc, qr, nr, qi, qir, bir, ni, tke, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke_v, rad,
                    th_bar, pi_bar, rho_bar, z_s, dz_s,
                    lat, lon, land_mask, ice_frac, alb_land, em_land,
                    slope_x, slope_y, sky_view, forest_f, urban_f, gvf,
                    snow_swe, snow_age, rho_snow, pblh, t_skin, sw_down, sw_net_sfc, lw_down, lw_net_sfc
                };
                compute_radiation_column<64>(col, nz, doy, utc_now, has_moist, has_ice, has_smoke);
            });
    } else {
        Kokkos::parallel_for(
            "radiation.correlated_k_column",
            make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
            KOKKOS_LAMBDA(int e, int j, int i) {
                CGridRadColumn col{
                    e, j, i, has_2cat, has_3mom, has_3mom_c2, has_smoke, use_snow_age, h1(j, i), h2(j, i),
                    thp, pip, qv, qc, nc, qr, nr, qi, qir, bir, ni, tke, qi2, qir2, bir2, ni2, zi1, zi2, q_smoke_v, rad,
                    th_bar, pi_bar, rho_bar, z_s, dz_s,
                    lat, lon, land_mask, ice_frac, alb_land, em_land,
                    slope_x, slope_y, sky_view, forest_f, urban_f, gvf,
                    snow_swe, snow_age, rho_snow, pblh, t_skin, sw_down, sw_net_sfc, lw_down, lw_net_sfc
                };
                compute_radiation_column<RAD_MAX_NZ>(col, nz, doy, utc_now, has_moist, has_ice, has_smoke);
            });
    }
}

void apply_radiation_tendency(const Grid& grid, const ModelConfig& mcfg,
                              State& state, double dt) {
    if (!mcfg.enable_radiation) return;

    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const Real dt_r = static_cast<Real>(dt);

    auto thp = state.theta_p;
    auto rad = state.rad_dth_dt;

    Kokkos::parallel_for(
        "radiation.apply_tend",
        make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            thp(e, k, j, i) += dt_r * static_cast<Real>(rad(e, k, j, i));
        });
}

void rescale_sw_zenith(const Grid& grid, const ModelConfig& mcfg,
                       State& state, double prev_utc_s, double cur_utc_s) {
    if (!mcfg.enable_radiation || prev_utc_s < 0.0) return;
    if (std::abs(cur_utc_s - prev_utc_s) <= 1.0) return;

    const int ne = grid.cfg.n_ens;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int doy = mcfg.start_day_of_year;

    auto lat     = grid.lat;
    auto lon     = grid.lon;
    auto sw_down = state.sfc.sw_down;
    auto sw_net  = state.sfc.sw_net;

    Kokkos::parallel_for(
        "radiation.rescale_sw_zenith",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const Real swd = sw_down(e, j, i);
            if (swd > Real(0.0)) {
                Real se0, sn0, mu_prev, se1, sn1, mu_cur;
                solar_unit_vector_enu(lat(j, i), lon(j, i), doy, prev_utc_s, se0, sn0, mu_prev);
                solar_unit_vector_enu(lat(j, i), lon(j, i), doy, cur_utc_s,  se1, sn1, mu_cur);
                // Exact astronomical sunrise vs sunset direction from East solar component (d(mu)/dt = omega*cos(lat)*s_e).
                // Pre-sunrise guard prevents zero-locking a newly active midpoint window before mu_cur crosses 0,
                // while sunset (se1 <= 0) and deep night (mu_cur <= -0.05) still zero cleanly.
                const bool pre_sunrise = (se1 > Real(0.0)) && (mu_cur > Real(-0.05));
                if (mu_cur <= Real(0.0) && !pre_sunrise) {
                    sw_down(e, j, i) = Real(0.0);
                    sw_net(e, j, i)  = Real(0.0);
                } else if (mu_prev > Real(0.002) || pre_sunrise) {
                    const Real mu_p = Kokkos::max(Real(0.002), mu_prev);
                    const Real mu_c = Kokkos::max(Real(0.002), mu_cur);
                    const Real scale = Kokkos::max(Real(0.0), Kokkos::min(Real(10.0), mu_c / mu_p));
                    sw_down(e, j, i) = swd * scale;
                    sw_net(e, j, i)  = sw_net(e, j, i) * scale;
                }
            }
        });
}

}  // namespace echo::radiation
