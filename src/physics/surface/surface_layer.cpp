#include "physics/surface/surface_layer.hpp"
#include "physics/surface/surface_column.hpp"
#include "ensemble/stochastic.hpp"

namespace echo::surface {

namespace {

struct CGridSurfaceColumn {
    int e, j, i;
    bool use_spp;
    ensemble::SPPFields spp;
    View4D<Real> v_u, v_v, v_thp, v_pip, v_qv;
    ReferenceState::RefView v_th_bar, v_pi_bar, v_rho_bar;
    Grid::MetricView v_dz_s;
    View2D<Real> v_land_mask, v_z0_land, v_albedo_land, v_emiss_land, v_soil_avail, v_gvf;
    View2D<Real> v_forest_frac, v_urban_frac, v_lake_depth, v_sst, v_ice_frac;
    View2D<int>  v_soil_type;
    View4D<Real> v_t_soil, v_q_soil;
    View3D<Real> v_snow_swe, v_t_snow0, v_t_snow1, v_rho_snow, v_snow_liq, v_snow_age_days;
    View3D<Real> v_t_veg, v_lake_t_ml, v_lake_h_ml, v_lake_t_bot, v_lake_h_ice, v_t_ice, v_t_skin;
    View3D<Real> v_hfx, v_lhfx, v_ustar, v_taux, v_tauy, v_sw_down, v_sw_net, v_lw_down, v_lw_net, v_t2m, v_q2m, v_u10m, v_v10m;

    ECHO_INLINE Real dz0() const  { return v_dz_s(0, j, i); }
    ECHO_INLINE Real u1() const   { return Real(0.5) * (v_u(e, 0, j, i) + v_u(e, 0, j, i + 1)); }
    ECHO_INLINE Real v1() const   { return Real(0.5) * (v_v(e, 0, j, i) + v_v(e, 0, j + 1, i)); }
    ECHO_INLINE Real pi1() const  { return v_pi_bar(0, j, i) + v_pip(e, 0, j, i); }
    ECHO_INLINE Real rho1() const { return v_rho_bar(0, j, i); }
    ECHO_INLINE Real th1() const  { return v_th_bar(0, j, i) + v_thp(e, 0, j, i); }
    ECHO_INLINE Real qv1() const  { return v_qv(e, 0, j, i); }

    ECHO_INLINE Real land_mask() const   { return v_land_mask(j, i); }
    ECHO_INLINE Real z0_land() const     { return v_z0_land(j, i); }
    ECHO_INLINE Real albedo_land() const { return v_albedo_land(j, i); }
    ECHO_INLINE Real emiss_land() const  { return v_emiss_land(j, i); }
    ECHO_INLINE Real soil_avail() const  { return v_soil_avail(j, i); }
    ECHO_INLINE Real gvf() const         { return v_gvf(j, i); }
    ECHO_INLINE Real forest_frac() const { return v_forest_frac(j, i); }
    ECHO_INLINE Real urban_frac() const  { return v_urban_frac(j, i); }
    ECHO_INLINE Real lake_depth() const  { return v_lake_depth(j, i); }
    ECHO_INLINE int  soil_type() const   { return v_soil_type(j, i); }
    ECHO_INLINE Real q_soil0() const     { return v_q_soil(e, 0, j, i); }
    ECHO_INLINE Real& q_soil(int l)      { return v_q_soil(e, l, j, i); }
    ECHO_INLINE Real sst() const         { return v_sst(j, i); }
    ECHO_INLINE Real ice_frac() const    { return v_ice_frac(j, i); }
    ECHO_INLINE Real sw_down() const     { return v_sw_down(e, j, i); }
    ECHO_INLINE Real sw_net() const      { return v_sw_net(e, j, i); }
    ECHO_INLINE Real lw_down() const     { return v_lw_down(e, j, i); }
    ECHO_INLINE Real& lw_net()           { return v_lw_net(e, j, i); }

    ECHO_INLINE Real& t_soil(int l)    { return v_t_soil(e, l, j, i); }
    ECHO_INLINE Real& snow_swe()       { return v_snow_swe(e, j, i); }
    ECHO_INLINE Real& t_snow0()        { return v_t_snow0(e, j, i); }
    ECHO_INLINE Real& t_snow1()        { return v_t_snow1(e, j, i); }
    ECHO_INLINE Real& rho_snow()       { return v_rho_snow(e, j, i); }
    ECHO_INLINE Real& snow_liq()       { return v_snow_liq(e, j, i); }
    ECHO_INLINE Real& snow_age_days()  { return v_snow_age_days(e, j, i); }
    ECHO_INLINE Real& t_veg()          { return v_t_veg(e, j, i); }
    ECHO_INLINE Real& lake_t_ml()      { return v_lake_t_ml(e, j, i); }
    ECHO_INLINE Real& lake_h_ml()      { return v_lake_h_ml(e, j, i); }
    ECHO_INLINE Real& lake_t_bot()     { return v_lake_t_bot(e, j, i); }
    ECHO_INLINE Real& lake_h_ice()     { return v_lake_h_ice(e, j, i); }
    ECHO_INLINE Real& t_ice()          { return v_t_ice(e, j, i); }
    ECHO_INLINE Real& t_skin()         { return v_t_skin(e, j, i); }
    ECHO_INLINE Real& hfx()            { return v_hfx(e, j, i); }
    ECHO_INLINE Real& lhfx()           { return v_lhfx(e, j, i); }
    ECHO_INLINE Real& ustar()          { return v_ustar(e, j, i); }
    ECHO_INLINE Real& taux()           { return v_taux(e, j, i); }
    ECHO_INLINE Real& tauy()           { return v_tauy(e, j, i); }
    ECHO_INLINE Real& t2m()            { return v_t2m(e, j, i); }
    ECHO_INLINE Real& q2m()            { return v_q2m(e, j, i); }
    ECHO_INLINE Real& u10m()           { return v_u10m(e, j, i); }
    ECHO_INLINE Real& v10m()           { return v_v10m(e, j, i); }
    ECHO_INLINE Real spp_r_skin() const { return use_spp ? spp.r_skin(e, j, i) : Real(1.0); }
    ECHO_INLINE Real spp_z0() const     { return use_spp ? spp.z0(e, j, i)     : Real(1.0); }
};

struct CGridSurfaceRefreshColumn {
    int e, j, i;
    View4D<Real> v_u, v_v, v_thp, v_pip, v_qv, v_t_soil, v_q_soil;
    ReferenceState::RefView v_th_bar, v_pi_bar, v_rho_bar;
    Grid::MetricView v_dz_s;
    View2D<Real> v_land_mask, v_z0_land, v_soil_avail, v_gvf, v_forest_frac, v_urban_frac, v_lake_depth, v_sst, v_ice_frac;
    View2D<int>  v_soil_type;
    View3D<Real> v_snow_swe, v_t_snow0, v_rho_snow, v_t_veg, v_lake_t_ml, v_lake_h_ice;
    View3D<Real> v_t_ice, v_t_skin, v_sw_down, v_ustar, v_u10m, v_v10m, v_t2m, v_q2m;

    ECHO_INLINE Real dz0() const         { return v_dz_s(0, j, i); }
    ECHO_INLINE Real u1() const          { return Real(0.5) * (v_u(e, 0, j, i) + v_u(e, 0, j, i + 1)); }
    ECHO_INLINE Real v1() const          { return Real(0.5) * (v_v(e, 0, j, i) + v_v(e, 0, j + 1, i)); }
    ECHO_INLINE Real pi1() const         { return v_pi_bar(0, j, i) + v_pip(e, 0, j, i); }
    ECHO_INLINE Real rho1() const        { return v_rho_bar(0, j, i); }
    ECHO_INLINE Real th1() const         { return v_th_bar(0, j, i) + v_thp(e, 0, j, i); }
    ECHO_INLINE Real qv1() const         { return v_qv(e, 0, j, i); }
    ECHO_INLINE Real land_mask() const   { return v_land_mask(j, i); }
    ECHO_INLINE Real z0_land() const     { return v_z0_land(j, i); }
    ECHO_INLINE Real soil_avail() const  { return v_soil_avail(j, i); }
    ECHO_INLINE Real gvf() const         { return v_gvf(j, i); }
    ECHO_INLINE Real forest_frac() const { return v_forest_frac(j, i); }
    ECHO_INLINE Real urban_frac() const  { return v_urban_frac(j, i); }
    ECHO_INLINE Real lake_depth() const  { return v_lake_depth(j, i); }
    ECHO_INLINE int  soil_type() const   { return v_soil_type(j, i); }
    ECHO_INLINE Real q_soil0() const     { return v_q_soil(e, 0, j, i); }
    ECHO_INLINE Real sst() const         { return v_sst(j, i); }
    ECHO_INLINE Real ice_frac() const    { return v_ice_frac(j, i); }
    ECHO_INLINE Real snow_swe() const    { return v_snow_swe(e, j, i); }
    ECHO_INLINE Real t_snow0() const     { return v_t_snow0(e, j, i); }
    ECHO_INLINE Real rho_snow() const    { return v_rho_snow(e, j, i); }
    ECHO_INLINE Real t_veg() const       { return v_t_veg(e, j, i); }
    ECHO_INLINE Real lake_t_ml() const   { return v_lake_t_ml(e, j, i); }
    ECHO_INLINE Real lake_h_ice() const  { return v_lake_h_ice(e, j, i); }
    ECHO_INLINE Real t_ice() const       { return v_t_ice(e, j, i); }
    ECHO_INLINE Real t_skin() const      { return v_t_skin(e, j, i); }
    ECHO_INLINE Real sw_down() const     { return v_sw_down(e, j, i); }
    ECHO_INLINE Real t_soil(int l) const { return v_t_soil(e, l, j, i); }
    ECHO_INLINE Real ustar() const       { return v_ustar(e, j, i); }
    ECHO_INLINE Real& u10m()             { return v_u10m(e, j, i); }
    ECHO_INLINE Real& v10m()             { return v_v10m(e, j, i); }
    ECHO_INLINE Real& t2m()              { return v_t2m(e, j, i); }
    ECHO_INLINE Real& q2m()              { return v_q2m(e, j, i); }
};

}  // namespace

void step_surface(const Grid& grid, const ReferenceState& ref,
                  const ModelConfig& mcfg, State& state, double dt,
                  const ensemble::SPPFields* spp) {
    if (!mcfg.enable_surface) return;

    const int ne = grid.cfg.n_ens;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const bool use_spp = (spp != nullptr && spp->allocated());
    const ensemble::SPPFields spp_v = use_spp ? *spp : ensemble::SPPFields{};

    auto u = state.u;
    auto v = state.v;
    auto thp = state.theta_p;
    auto pip = state.pi_p;
    auto qv = state.qv;

    auto th_bar = ref.theta_bar;
    auto pi_bar = ref.pi_bar;
    auto rho_bar = ref.rho_bar;
    auto dz_s = grid.dz_s;

    auto land_mask   = state.sfc.land_mask;
    auto z0_land     = state.sfc.z0_land;
    auto albedo_land = state.sfc.albedo_land;
    auto emiss_land  = state.sfc.emiss_land;
    auto soil_avail  = state.sfc.soil_avail;
    auto gvf         = state.sfc.gvf;
    auto forest_frac = state.sfc.forest_frac;
    auto urban_frac  = state.sfc.urban_frac;
    auto lake_depth  = state.sfc.lake_depth;
    auto soil_type   = state.sfc.soil_type;
    auto sst         = state.sfc.sst;
    auto ice_frac    = state.sfc.ice_frac;

    auto t_soil        = state.sfc.t_soil;
    auto q_soil        = state.sfc.q_soil;
    auto snow_swe      = state.sfc.snow_swe;
    auto t_snow0       = state.sfc.t_snow0;
    auto t_snow1       = state.sfc.t_snow1;
    auto rho_snow      = state.sfc.rho_snow;
    auto snow_liq      = state.sfc.snow_liq;
    auto snow_age_days = state.sfc.snow_age_days;
    auto t_veg         = state.sfc.t_veg;
    auto lake_t_ml     = state.sfc.lake_t_ml;
    auto lake_h_ml     = state.sfc.lake_h_ml;
    auto lake_t_bot    = state.sfc.lake_t_bot;
    auto lake_h_ice    = state.sfc.lake_h_ice;
    auto t_ice         = state.sfc.t_ice;
    auto t_skin        = state.sfc.t_skin;

    auto hfx     = state.sfc.hfx;
    auto lhfx    = state.sfc.lhfx;
    auto ustar   = state.sfc.ustar;
    auto taux    = state.sfc.taux;
    auto tauy    = state.sfc.tauy;
    auto sw_down = state.sfc.sw_down;
    auto sw_net  = state.sfc.sw_net;
    auto lw_down = state.sfc.lw_down;
    auto lw_net  = state.sfc.lw_net;
    auto t2m     = state.sfc.t2m;
    auto q2m     = state.sfc.q2m;
    auto u10m    = state.sfc.u10m;
    auto v10m    = state.sfc.v10m;

    Kokkos::parallel_for(
        "surface.most_and_soil",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            CGridSurfaceColumn col{
                e, j, i, use_spp, spp_v,
                u, v, thp, pip, qv,
                th_bar, pi_bar, rho_bar, dz_s,
                land_mask, z0_land, albedo_land, emiss_land, soil_avail, gvf,
                forest_frac, urban_frac, lake_depth, sst, ice_frac, soil_type,
                t_soil, q_soil, snow_swe, t_snow0, t_snow1, rho_snow, snow_liq, snow_age_days,
                t_veg, lake_t_ml, lake_h_ml, lake_t_bot, lake_h_ice, t_ice, t_skin,
                hfx, lhfx, ustar, taux, tauy, sw_down, sw_net, lw_down, lw_net, t2m, q2m, u10m, v10m
            };
            step_surface_column(col, dt);
        });
}

void refresh_surface_diagnostics(const Grid& grid, const ReferenceState& ref,
                                 const ModelConfig& mcfg, State& state) {
    if (!mcfg.enable_surface) return;

    const int ne = grid.cfg.n_ens;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    auto u = state.u, v = state.v, thp = state.theta_p, pip = state.pi_p, qv = state.qv;
    auto t_soil = state.sfc.t_soil, q_soil = state.sfc.q_soil;
    auto th_bar = ref.theta_bar, pi_bar = ref.pi_bar, rho_bar = ref.rho_bar;
    auto dz_s = grid.dz_s;
    auto land_mask = state.sfc.land_mask, z0_land = state.sfc.z0_land;
    auto soil_avail = state.sfc.soil_avail, gvf = state.sfc.gvf;
    auto forest_frac = state.sfc.forest_frac, urban_frac = state.sfc.urban_frac, lake_depth = state.sfc.lake_depth;
    auto sst = state.sfc.sst, ice_frac = state.sfc.ice_frac;
    auto soil_type = state.sfc.soil_type;
    auto snow_swe = state.sfc.snow_swe, t_snow0 = state.sfc.t_snow0, rho_snow = state.sfc.rho_snow;
    auto t_veg = state.sfc.t_veg, lake_t_ml = state.sfc.lake_t_ml, lake_h_ice = state.sfc.lake_h_ice;
    auto t_ice = state.sfc.t_ice, t_skin = state.sfc.t_skin;
    auto sw_down = state.sfc.sw_down;
    auto ustar = state.sfc.ustar, u10m = state.sfc.u10m, v10m = state.sfc.v10m;
    auto t2m = state.sfc.t2m, q2m = state.sfc.q2m;

    Kokkos::parallel_for(
        "surface.refresh_diagnostics",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            CGridSurfaceRefreshColumn col{
                e, j, i,
                u, v, thp, pip, qv, t_soil, q_soil,
                th_bar, pi_bar, rho_bar, dz_s,
                land_mask, z0_land, soil_avail, gvf, forest_frac, urban_frac, lake_depth, sst, ice_frac, soil_type,
                snow_swe, t_snow0, rho_snow, t_veg, lake_t_ml, lake_h_ice,
                t_ice, t_skin, sw_down, ustar, u10m, v10m, t2m, q2m
            };
            refresh_u10m_v10m_column(col);
        });
}

}  // namespace echo::surface
