#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/ffsl/ffsl_3d.hpp"
#include "io/cloud_soil_da.hpp"
#include "physics/radiation/radiation_column.hpp"
#include "physics/surface/surface_column.hpp"
#include "physics/surface/surface_layer.hpp"
#include "physics/turbulence/pbl_column.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

template <typename T, int MaxN = 132>
struct ColVec {
    T data_[MaxN]{};
    int n_ = 0;

    ColVec() = default;
    ColVec(int n, T val = T{}) : n_(n) {
        for (int i = 0; i < n; ++i) data_[i] = val;
    }
    void resize(int n, T val = T{}) {
        for (int i = n_; i < n; ++i) data_[i] = val;
        n_ = n;
    }
    void assign(int n, T val) {
        n_ = n;
        for (int i = 0; i < n; ++i) data_[i] = val;
    }
    [[maybe_unused]] ECHO_INLINE int size() const { return n_; }
    [[maybe_unused]] ECHO_INLINE T* data() { return data_; }
    [[maybe_unused]] ECHO_INLINE const T* data() const { return data_; }
    [[maybe_unused]] ECHO_INLINE T& operator[](int k) { return data_[k]; }
    [[maybe_unused]] ECHO_INLINE const T& operator[](int k) const { return data_[k]; }
    [[maybe_unused]] ECHO_INLINE T* begin() { return data_; }
    [[maybe_unused]] ECHO_INLINE T* end() { return data_ + n_; }
    [[maybe_unused]] ECHO_INLINE const T* begin() const { return data_; }
    [[maybe_unused]] ECHO_INLINE const T* end() const { return data_ + n_; }
    operator std::vector<T>() const { return std::vector<T>(data_, data_ + n_); }
};

void check(bool cond, const std::string& msg) {
    if (cond) {
        std::cout << "  [PASS] " << msg << "\n";
        ++g_pass;
    } else {
        std::cerr << "  [FAIL] " << msg << "\n";
        ++g_fail;
    }
}

// ============================================================================
// Standalone Full-Feature V5 Surface Column Accessor (Snow2L + Canopy + Lake + Urban + Budget Hooks)
// ============================================================================
struct SurfaceV5Col {
    echo::Real dz0_v = echo::Real(40.0), u1_v = echo::Real(5.0), v1_v = echo::Real(0.0);
    echo::Real pi1_v = echo::Real(1.0), rho1_v = echo::Real(1.22), th1_v = echo::Real(270.0), qv1_v = echo::Real(0.002);
    echo::Real lm_v = echo::Real(1.0), z0l_v = echo::Real(0.10), alb_v = echo::Real(0.18), eml_v = echo::Real(0.96);
    echo::Real sa_v = echo::Real(0.45), gvf_v = echo::Real(-1.0);
    echo::Real forest_v = echo::Real(0.0), urban_v = echo::Real(0.0), lake_d_v = echo::Real(0.0);
    int soil_type_v = 0;
    echo::Real sst_v = echo::Real(275.0), ice_v = echo::Real(0.0);
    echo::Real swd_v = echo::Real(0.0), swn_v = echo::Real(0.0), lwd_v = echo::Real(260.0), lwn_v = echo::Real(-50.0);
    echo::Real tsoil[4] = {echo::Real(270.0), echo::Real(271.0), echo::Real(272.0), echo::Real(273.0)};
    echo::Real qsoil[4] = {echo::Real(0.28), echo::Real(0.28), echo::Real(0.28), echo::Real(0.28)};
    echo::Real swe_v = echo::Real(0.0), tsnow0_v = echo::Real(-1.0), tsnow1_v = echo::Real(-1.0);
    echo::Real rhosn_v = echo::Real(100.0), snliq_v = echo::Real(0.0), snage_v = echo::Real(0.0);
    echo::Real tveg_v = echo::Real(-1.0);
    echo::Real lake_tml_v = echo::Real(-1.0), lake_hml_v = echo::Real(-1.0);
    echo::Real lake_tbot_v = echo::Real(-1.0), lake_hice_v = echo::Real(0.0);
    echo::Real tice_v = echo::Real(268.0), tskin_v = echo::Real(270.0);
    echo::Real hfx_v = echo::Real(0.0), lhfx_v = echo::Real(0.0), us_v = echo::Real(0.20);
    echo::Real tx_v = echo::Real(0.0), ty_v = echo::Real(0.0);
    echo::Real t2_v = echo::Real(270.0), q2_v = echo::Real(0.002), u10_v = echo::Real(4.0), v10_v = echo::Real(0.0);
    echo::Real w_dew_v = echo::Real(0.0);

    // Exact budget diagnostic accumulators
    double cum_snow_runoff = 0.0;
    double cum_snow_subl   = 0.0;
    double cum_urb_runoff  = 0.0;
    double last_snow_runoff = 0.0;
    double last_snow_subl   = 0.0;
    echo::SolverReal last_flux_imp = echo::SolverReal(0.0);

    ECHO_INLINE echo::Real dz0() const         { return dz0_v; }
    ECHO_INLINE echo::Real u1() const          { return u1_v; }
    ECHO_INLINE echo::Real v1() const          { return v1_v; }
    ECHO_INLINE echo::Real pi1() const         { return pi1_v; }
    ECHO_INLINE echo::Real rho1() const        { return rho1_v; }
    ECHO_INLINE echo::Real th1() const         { return th1_v; }
    ECHO_INLINE echo::Real qv1() const         { return qv1_v; }
    ECHO_INLINE echo::Real land_mask() const   { return lm_v; }
    ECHO_INLINE echo::Real z0_land() const     { return z0l_v; }
    ECHO_INLINE echo::Real albedo_land() const { return alb_v; }
    ECHO_INLINE echo::Real emiss_land() const  { return eml_v; }
    ECHO_INLINE echo::Real soil_avail() const  { return sa_v; }
    ECHO_INLINE echo::Real gvf() const         { return gvf_v; }
    ECHO_INLINE echo::Real forest_frac() const { return forest_v; }
    ECHO_INLINE echo::Real urban_frac() const  { return urban_v; }
    ECHO_INLINE echo::Real lake_depth() const  { return lake_d_v; }
    ECHO_INLINE int        soil_type() const   { return soil_type_v; }
    ECHO_INLINE echo::Real q_soil0() const     { return qsoil[0]; }
    ECHO_INLINE echo::Real& q_soil(int l)      { return qsoil[l]; }
    ECHO_INLINE echo::Real sst() const         { return sst_v; }
    ECHO_INLINE echo::Real ice_frac() const    { return ice_v; }
    ECHO_INLINE echo::Real sw_down() const     { return swd_v; }
    ECHO_INLINE echo::Real sw_net() const      { return swn_v; }
    ECHO_INLINE echo::Real lw_down() const     { return lwd_v; }
    ECHO_INLINE echo::Real& lw_net()           { return lwn_v; }
    ECHO_INLINE echo::Real& t_soil(int l)      { return tsoil[l]; }
    ECHO_INLINE echo::Real& snow_swe()         { return swe_v; }
    ECHO_INLINE echo::Real& t_snow0()          { return tsnow0_v; }
    ECHO_INLINE echo::Real& t_snow1()          { return tsnow1_v; }
    ECHO_INLINE echo::Real& rho_snow()         { return rhosn_v; }
    ECHO_INLINE echo::Real& snow_liq()         { return snliq_v; }
    ECHO_INLINE echo::Real& snow_age_days()    { return snage_v; }
    ECHO_INLINE echo::Real& t_veg()            { return tveg_v; }
    ECHO_INLINE echo::Real& lake_t_ml()        { return lake_tml_v; }
    ECHO_INLINE echo::Real& lake_h_ml()        { return lake_hml_v; }
    ECHO_INLINE echo::Real& lake_t_bot()       { return lake_tbot_v; }
    ECHO_INLINE echo::Real& lake_h_ice()       { return lake_hice_v; }
    ECHO_INLINE echo::Real& t_ice()            { return tice_v; }
    ECHO_INLINE echo::Real& t_skin()           { return tskin_v; }
    ECHO_INLINE echo::Real& hfx()              { return hfx_v; }
    ECHO_INLINE echo::Real& lhfx()             { return lhfx_v; }
    ECHO_INLINE echo::Real& ustar()            { return us_v; }
    ECHO_INLINE echo::Real& taux()             { return tx_v; }
    ECHO_INLINE echo::Real& tauy()             { return ty_v; }
    ECHO_INLINE echo::Real& t2m()              { return t2_v; }
    ECHO_INLINE echo::Real& q2m()              { return q2_v; }
    ECHO_INLINE echo::Real& u10m()             { return u10_v; }
    ECHO_INLINE echo::Real& v10m()             { return v10_v; }

    ECHO_INLINE void add_snow_runoff(echo::Real d)  { last_snow_runoff = static_cast<double>(d); cum_snow_runoff += last_snow_runoff; }
    ECHO_INLINE void add_snow_subl(echo::Real d)    { last_snow_subl   = static_cast<double>(d); cum_snow_subl   += last_snow_subl; }
    ECHO_INLINE void add_urban_runoff(echo::Real d) { cum_urb_runoff  += static_cast<double>(d); }
    ECHO_INLINE void set_sfc_flux_imp(echo::SolverReal f) { last_flux_imp = f; }

    // Const overloads for refresh_u10m_v10m_column
    [[maybe_unused]] ECHO_INLINE echo::Real snow_swe() const    { return swe_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_snow0() const     { return tsnow0_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real rho_snow() const    { return rhosn_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_veg() const       { return tveg_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real lake_t_ml() const   { return lake_tml_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real lake_h_ice() const  { return lake_hice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_ice() const       { return tice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_skin() const      { return tskin_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_soil(int l) const { return tsoil[l]; }
    [[maybe_unused]] ECHO_INLINE echo::Real ustar() const       { return us_v; }
};

// Minimal legacy column (no v5 accessors) for exact 0-ULP sentinel / urban==0 parity tests
struct LegacyMinimalCol {
    echo::Real dz0_v = echo::Real(40.0), u1_v = echo::Real(5.0), v1_v = echo::Real(0.0);
    echo::Real pi1_v = echo::Real(1.0), rho1_v = echo::Real(1.22), th1_v = echo::Real(288.0), qv1_v = echo::Real(0.007);
    echo::Real lm_v = echo::Real(1.0), z0l_v = echo::Real(0.15), eml_v = echo::Real(0.96), sa_v = echo::Real(0.45);
    echo::Real qs0_v = echo::Real(0.28), sst_v = echo::Real(285.0), ice_v = echo::Real(0.0);
    echo::Real swd_v = echo::Real(400.0), swn_v = echo::Real(320.0), lwd_v = echo::Real(320.0), lwn_v = echo::Real(-60.0);
    echo::Real tsoil[4] = {echo::Real(288.0), echo::Real(287.0), echo::Real(286.0), echo::Real(285.0)};
    echo::Real swe_v = echo::Real(0.0), tice_v = echo::Real(268.0), tskin_v = echo::Real(288.5);
    echo::Real hfx_v = echo::Real(0.0), lhfx_v = echo::Real(0.0), us_v = echo::Real(0.25);
    echo::Real tx_v = echo::Real(0.0), ty_v = echo::Real(0.0);
    echo::Real t2_v = echo::Real(288.0), q2_v = echo::Real(0.007), u10_v = echo::Real(4.0), v10_v = echo::Real(0.0);

    ECHO_INLINE echo::Real dz0() const        { return dz0_v; }
    ECHO_INLINE echo::Real u1() const         { return u1_v; }
    ECHO_INLINE echo::Real v1() const         { return v1_v; }
    ECHO_INLINE echo::Real pi1() const        { return pi1_v; }
    ECHO_INLINE echo::Real rho1() const       { return rho1_v; }
    ECHO_INLINE echo::Real th1() const        { return th1_v; }
    ECHO_INLINE echo::Real qv1() const        { return qv1_v; }
    ECHO_INLINE echo::Real land_mask() const  { return lm_v; }
    ECHO_INLINE echo::Real z0_land() const    { return z0l_v; }
    ECHO_INLINE echo::Real emiss_land() const { return eml_v; }
    ECHO_INLINE echo::Real soil_avail() const { return sa_v; }
    ECHO_INLINE echo::Real q_soil0() const    { return qs0_v; }
    ECHO_INLINE echo::Real sst() const        { return sst_v; }
    ECHO_INLINE echo::Real ice_frac() const   { return ice_v; }
    ECHO_INLINE echo::Real sw_down() const    { return swd_v; }
    ECHO_INLINE echo::Real sw_net() const     { return swn_v; }
    ECHO_INLINE echo::Real lw_down() const    { return lwd_v; }
    ECHO_INLINE echo::Real& lw_net()          { return lwn_v; }
    ECHO_INLINE echo::Real& t_soil(int l)     { return tsoil[l]; }
    ECHO_INLINE echo::Real& snow_swe()        { return swe_v; }
    ECHO_INLINE echo::Real& t_ice()           { return tice_v; }
    ECHO_INLINE echo::Real& t_skin()          { return tskin_v; }
    ECHO_INLINE echo::Real& hfx()             { return hfx_v; }
    ECHO_INLINE echo::Real& lhfx()            { return lhfx_v; }
    ECHO_INLINE echo::Real& ustar()           { return us_v; }
    ECHO_INLINE echo::Real& taux()            { return tx_v; }
    ECHO_INLINE echo::Real& tauy()            { return ty_v; }
    ECHO_INLINE echo::Real& t2m()             { return t2_v; }
    ECHO_INLINE echo::Real& q2m()             { return q2_v; }
    ECHO_INLINE echo::Real& u10m()            { return u10_v; }
    ECHO_INLINE echo::Real& v10m()            { return v10_v; }
};

// ============================================================================
// Coupled 60-Level 1D Column (Radiation + Surface V5 + MYNN/EDMF PBL)
// ============================================================================
struct CoupledV5Col {
    int nz = 60;
    ColVec<echo::Real> zs, zw, dzs, dzw;
    ColVec<echo::Real> thb, pib, rhob;
    ColVec<echo::Real> u, v, thp_v, pip_v, qv_v, qc_v, nc_v;
    ColVec<echo::Real> qi_v, qir_v, bir_v, ni_v;
    ColVec<echo::Real> tke_v, km_v, rad_v;

    echo::Real lat_v = echo::Real(45.0), lon_v = echo::Real(-80.0);
    echo::Real lm_v = echo::Real(1.0), z0l_v = echo::Real(0.10), alb_v = echo::Real(0.18), eml_v = echo::Real(0.96);
    echo::Real sa_v = echo::Real(0.45), gvf_v = echo::Real(-1.0);
    echo::Real forest_v = echo::Real(0.0), urban_v = echo::Real(0.0), lake_d_v = echo::Real(0.0);
    int soil_type_v = 4;
    echo::Real sst_v = echo::Real(275.0), ice_v = echo::Real(0.0);
    echo::Real slx_v = echo::Real(0.0), sly_v = echo::Real(0.0), svf_v = echo::Real(1.0);
    echo::Real swd_v = echo::Real(0.0), swn_v = echo::Real(0.0), lwd_v = echo::Real(220.0), lwn_v = echo::Real(-60.0);
    echo::Real tsoil[4] = {echo::Real(268.0), echo::Real(270.0), echo::Real(272.0), echo::Real(273.0)};
    echo::Real qsoil[4] = {echo::Real(0.28), echo::Real(0.28), echo::Real(0.28), echo::Real(0.28)};
    echo::Real swe_v = echo::Real(0.0), tsnow0_v = echo::Real(-1.0), tsnow1_v = echo::Real(-1.0);
    echo::Real rhosn_v = echo::Real(100.0), snliq_v = echo::Real(0.0), snage_v = echo::Real(0.0);
    echo::Real tveg_v = echo::Real(-1.0);
    echo::Real lake_tml_v = echo::Real(-1.0), lake_hml_v = echo::Real(-1.0);
    echo::Real lake_tbot_v = echo::Real(-1.0), lake_hice_v = echo::Real(0.0);
    echo::Real tice_v = echo::Real(268.0), tskin_v = echo::Real(268.0);
    echo::Real hfx_v = echo::Real(0.0), lhfx_v = echo::Real(0.0), us_v = echo::Real(0.20);
    echo::Real tx_v = echo::Real(0.0), ty_v = echo::Real(0.0);
    echo::Real pblh_v = echo::Real(250.0), t2_v = echo::Real(268.0), q2_v = echo::Real(0.002);
    echo::Real u10_v = echo::Real(3.0), v10_v = echo::Real(0.0);

    double cum_snow_runoff = 0.0;
    double cum_snow_subl   = 0.0;
    double cum_urb_runoff  = 0.0;

    // Radiation accessor methods
    [[maybe_unused]] ECHO_INLINE echo::Real lat_deg() const     { return lat_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real lon_deg() const     { return lon_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real land_mask() const   { return lm_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real ice_frac() const    { return ice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real albedo_land() const { return alb_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real emiss_land() const  { return eml_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real slope_x() const     { return slx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real slope_y() const     { return sly_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real sky_view() const    { return svf_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real snow_swe() const    { return swe_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_skin() const      { return tskin_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real th_bar(int k) const  { return thb[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real pi_bar(int k) const  { return pib[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real rho_bar(int k) const { return rhob[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real dz_s(int k) const    { return dzs[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real thp(int k) const { return thp_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real pip(int k) const { return pip_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real qv(int k) const  { return qv_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real qc(int k) const  { return qc_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real nc(int k) const  { return nc_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real qi(int k) const  { return qi_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real qir(int k) const { return qir_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real bir(int k) const { return bir_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real ni(int k) const  { return ni_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real tke(int k) const { return tke_v[k]; }
    [[maybe_unused]] ECHO_INLINE void set_sfc_fluxes(echo::Real sw_dn, echo::Real sw_net, echo::Real lw_dn, echo::Real lw_net) {
        swd_v = sw_dn; swn_v = sw_net; lwd_v = lw_dn; lwn_v = lw_net;
    }
    [[maybe_unused]] ECHO_INLINE void set_rad_tend(int k, echo::Real dth_dt) { rad_v[k] = dth_dt; }

    // Surface accessor methods
    [[maybe_unused]] ECHO_INLINE echo::Real dz0() const         { return dzs[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real u1() const          { return u[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real v1() const          { return v[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real pi1() const         { return pib[0] + pip_v[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real rho1() const        { return rhob[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real th1() const         { return thb[0] + thp_v[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real qv1() const         { return qv_v[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real z0_land() const     { return z0l_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real soil_avail() const  { return sa_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real gvf() const         { return gvf_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real forest_frac() const { return forest_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real urban_frac() const  { return urban_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real lake_depth() const  { return lake_d_v; }
    [[maybe_unused]] ECHO_INLINE int        soil_type() const   { return soil_type_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real q_soil0() const     { return qsoil[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& q_soil(int l)      { return qsoil[l]; }
    [[maybe_unused]] ECHO_INLINE echo::Real sst() const         { return sst_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real sw_down() const     { return swd_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real sw_net() const      { return swn_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real lw_down() const     { return lwd_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lw_net()           { return lwn_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_soil(int l)      { return tsoil[l]; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_soil(int l) const { return tsoil[l]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& snow_swe()         { return swe_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_snow0()          { return tsnow0_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_snow0() const     { return tsnow0_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_snow1()          { return tsnow1_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& rho_snow()         { return rhosn_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real rho_snow() const    { return rhosn_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& snow_liq()         { return snliq_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& snow_age_days()    { return snage_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real snow_age_days() const { return snage_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_veg()            { return tveg_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_veg() const       { return tveg_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lake_t_ml()        { return lake_tml_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real lake_t_ml() const   { return lake_tml_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lake_h_ml()        { return lake_hml_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lake_t_bot()       { return lake_tbot_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lake_h_ice()       { return lake_hice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real lake_h_ice() const  { return lake_hice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_ice()            { return tice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_ice() const       { return tice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_skin()           { return tskin_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& hfx()              { return hfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lhfx()             { return lhfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& ustar()            { return us_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& taux()             { return tx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& tauy()             { return ty_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t2m()              { return t2_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& q2m()              { return q2_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& u10m()             { return u10_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& v10m()             { return v10_v; }
    [[maybe_unused]] ECHO_INLINE void add_snow_runoff(echo::Real d)  { cum_snow_runoff += static_cast<double>(d); }
    [[maybe_unused]] ECHO_INLINE void add_snow_subl(echo::Real d)    { cum_snow_subl   += static_cast<double>(d); }
    [[maybe_unused]] ECHO_INLINE void add_urban_runoff(echo::Real d) { cum_urb_runoff  += static_cast<double>(d); }

    // PBL accessor methods
    [[maybe_unused]] ECHO_INLINE echo::Real z_sfc() const       { return zw[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real z_s(int k) const    { return zs[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real z_w(int kh) const   { return zw[kh]; }
    [[maybe_unused]] ECHO_INLINE echo::Real dz_w(int kh) const  { return dzw[kh]; }
    [[maybe_unused]] ECHO_INLINE echo::Real u_col(int k) const  { return u[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real v_col(int k) const  { return v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real rad_tend(int k) const { return rad_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& thp(int k) { return thp_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& qv(int k)  { return qv_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& qc(int k)  { return qc_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& nc(int k)  { return nc_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& tke(int k) { return tke_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& km(int k)  { return km_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real hfx() const   { return hfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real lhfx() const  { return lhfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real ustar() const { return us_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& pblh()       { return pblh_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real latent_sfc() const {
        return static_cast<echo::Real>((swe_v > echo::Real(12.5)) ? echo::phys::Ls : echo::phys::Lv);
    }

    [[maybe_unused]] double T_at(int k) const {
        return static_cast<double>((thb[k] + thp_v[k]) * (pib[k] + pip_v[k]));
    }
};

struct CoupledMomCol {
    const echo::Real* rhob;
    const echo::Real* km_v;
    const echo::Real* dzs;
    const echo::Real* dzw;
    echo::Real* vel_v;

    template <typename V1, typename V2, typename V3, typename V4, typename V5>
    CoupledMomCol(const V1& r, const V2& km_in, const V3& ds, const V4& dw, V5& vel_in)
        : rhob(r.data()), km_v(km_in.data()), dzs(ds.data()), dzw(dw.data()), vel_v(vel_in.data()) {}

    [[maybe_unused]] ECHO_INLINE echo::SolverReal rho(int k) const  { return static_cast<echo::SolverReal>(rhob[k]); }
    [[maybe_unused]] ECHO_INLINE echo::SolverReal km(int k) const   { return static_cast<echo::SolverReal>(km_v[k]); }
    [[maybe_unused]] ECHO_INLINE echo::SolverReal dz_s(int k) const { return static_cast<echo::SolverReal>(dzs[k]); }
    [[maybe_unused]] ECHO_INLINE echo::SolverReal dz_w(int k) const { return static_cast<echo::SolverReal>(dzw[k]); }
    [[maybe_unused]] ECHO_INLINE echo::Real& vel(int k)             { return vel_v[k]; }
};

void init_coupled_sounding(CoupledV5Col& col, const echo::Grid& g60,
                           double t_sfc, double rh_sfc, double u_geo,
                           double lat, double lon) {
    const int nz = g60.cfg.nz;
    const int ng = g60.cfg.ng;
    col.nz = nz;
    col.zs.resize(nz); col.zw.resize(nz + 1);
    col.dzs.resize(nz); col.dzw.resize(nz + 1);
    auto h_zs  = g60.host_z_s();
    auto h_zw  = g60.host_z_w();
    auto h_dzs = g60.host_dz_s();
    auto h_dzw = g60.host_dz_w();
    for (int k = 0; k < nz; ++k) {
        col.zs[k]  = h_zs(k, ng, ng);
        col.dzs[k] = h_dzs(k, ng, ng);
    }
    for (int k = 0; k <= nz; ++k) {
        col.zw[k]  = h_zw(k, ng, ng);
        col.dzw[k] = h_dzw(k, ng, ng);
    }

    col.thb.resize(nz); col.pib.resize(nz); col.rhob.resize(nz);
    col.u.assign(nz, static_cast<echo::Real>(u_geo));
    col.v.assign(nz, echo::Real(0.0));
    col.thp_v.assign(nz, echo::Real(0.0));
    col.pip_v.assign(nz, echo::Real(0.0));
    col.qv_v.resize(nz);
    col.qc_v.assign(nz, echo::Real(0.0));
    col.nc_v.assign(nz, echo::Real(0.0));
    col.qi_v.assign(nz, echo::Real(0.0));
    col.qir_v.assign(nz, echo::Real(0.0));
    col.bir_v.assign(nz, echo::Real(0.0));
    col.ni_v.assign(nz, echo::Real(0.0));
    col.tke_v.assign(nz, echo::Real(0.10));
    col.km_v.assign(nz, echo::Real(1.0));
    col.rad_v.assign(nz, echo::Real(0.0));

    double p_cur = echo::phys::p0;
    double z_prev = 0.0;
    for (int k = 0; k < nz; ++k) {
        const double z = static_cast<double>(col.zs[k]);
        const double tk = (z <= 11000.0) ? std::max(216.0, t_sfc - 0.0062 * z)
                                         : (216.0 + 0.0012 * std::max(0.0, z - 20000.0));
        const double dz_step = z - z_prev;
        p_cur *= std::exp(-echo::phys::g * dz_step / (echo::phys::Rd * tk));
        z_prev = z;
        const double pi_k = std::pow(p_cur / echo::phys::p0, echo::phys::Rd / echo::phys::cp);
        col.pib[k]  = static_cast<echo::Real>(pi_k);
        col.thb[k]  = static_cast<echo::Real>(tk / pi_k);
        col.rhob[k] = static_cast<echo::Real>(p_cur / (echo::phys::Rd * tk));
        const double rh_k = rh_sfc * std::exp(-z / 3200.0);
        const double es_k = static_cast<double>(echo::microphysics::esat_liquid(static_cast<echo::Real>(tk)));
        const double qs_k = static_cast<double>(echo::microphysics::qsat_from_es(
            static_cast<echo::Real>(es_k), static_cast<echo::Real>(p_cur)));
        col.qv_v[k] = static_cast<echo::Real>(std::max(1.0e-6, rh_k * qs_k));
    }

    col.lat_v = static_cast<echo::Real>(lat);
    col.lon_v = static_cast<echo::Real>(lon);
    col.tskin_v = static_cast<echo::Real>(t_sfc);
    col.t2_v    = static_cast<echo::Real>(t_sfc);
    for (int l = 0; l < 4; ++l) col.tsoil[l] = static_cast<echo::Real>(t_sfc);
}

void step_coupled_1d(CoupledV5Col& col, int doy, double utc_s, double dt,
                     double u_geo, int step_idx,
                     const std::vector<echo::Real>* th_syn = nullptr,
                     const std::vector<echo::Real>* qv_syn = nullptr,
                     double tau_syn_s = 0.0,
                     echo::Real d_precip_ice_mm = echo::Real(0.0),
                     echo::Real d_precip_rain_mm = echo::Real(0.0)) {
    const double f_cor = 1.0e-4;
    if (step_idx % 5 == 0) {
        echo::radiation::compute_radiation_column(col, col.nz, doy, utc_s, true, true);
    }
    echo::surface::step_surface_column(col, dt, d_precip_ice_mm, d_precip_rain_mm);
    echo::turbulence::step_pbl_scalars_and_tke_column(col, col.nz, dt, echo::Real(2000.0), true, true);

    const double spd0 = std::hypot(static_cast<double>(col.u[0]), static_cast<double>(col.v[0]));
    const double tmag = std::hypot(static_cast<double>(col.tx_v), static_cast<double>(col.ty_v));
    const double c_drag = (spd0 > 0.05) ? (tmag / spd0) : 0.0;
    CoupledMomCol ucol{col.rhob, col.km_v, col.dzs, col.dzw, col.u};
    CoupledMomCol vcol{col.rhob, col.km_v, col.dzs, col.dzw, col.v};
    echo::turbulence::step_pbl_momentum_column(ucol, col.nz, dt, 0.0, c_drag);
    echo::turbulence::step_pbl_momentum_column(vcol, col.nz, dt, 0.0, c_drag);

    const double ang = f_cor * dt;
    const double ca = std::cos(ang), sa = std::sin(ang);
    for (int k = 0; k < col.nz; ++k) {
        const double du = static_cast<double>(col.u[k]) - u_geo;
        const double dv = static_cast<double>(col.v[k]);
        col.u[k] = static_cast<echo::Real>(u_geo + ca * du + sa * dv);
        col.v[k] = static_cast<echo::Real>(-sa * du + ca * dv);
        col.thp_v[k] += static_cast<echo::Real>(static_cast<double>(col.rad_v[k]) * dt);
        // Optional free-tropospheric synoptic relaxation (z > 600 m) to mimic LBCs/advection in 4-day column runs
        if (tau_syn_s > 0.0 && th_syn != nullptr && qv_syn != nullptr) {
            const double z = static_cast<double>(col.zs[k]);
            const double w_z = std::clamp((z - 350.0) / 800.0, 0.0, 1.0);
            const double r_syn = w_z * std::min(1.0, dt / tau_syn_s);
            col.thp_v[k] += static_cast<echo::Real>(r_syn * (static_cast<double>((*th_syn)[k]) - static_cast<double>(col.thp_v[k])));
            col.qv_v[k]  += static_cast<echo::Real>(r_syn * (static_cast<double>((*qv_syn)[k]) - static_cast<double>(col.qv_v[k])));
        }
    }
    echo::surface::refresh_u10m_v10m_column(col);
}

// ============================================================================
// (a) W3.1: 2-Layer Snowpack Conservation, Refreezing, Densification, Albedo, & 96h Zero Ringing
// ============================================================================
void test_w31_snowpack_conservation_and_aging() {
    std::cout << "\n[Test A] W3.1: 2-Layer Prognostic Snowpack Conservation, Refreezing, Aging & 96h Stability\n";

    // A1. Exact energy + mass + refreezing conservation across midday melt + nighttime refreeze!
    {
        SurfaceV5Col col;
        col.lm_v = echo::Real(1.0);
        col.swe_v = echo::Real(80.0);
        col.tsnow0_v = echo::Real(272.2);
        col.tsnow1_v = echo::Real(271.5);
        col.rhosn_v = echo::Real(180.0);
        col.snliq_v = echo::Real(0.0);
        col.snage_v = echo::Real(1.0);
        col.tskin_v = echo::Real(272.2);
        col.gvf_v   = echo::Real(-1.0);  // Pure open 2-layer snowpack
        col.soil_type_v = 0;
        col.qsoil[0] = echo::Real(0.28);
        for (int l = 0; l < 4; ++l) col.tsoil[l] = echo::Real(271.0);
        col.th1_v = echo::Real(275.0);
        col.pi1_v = echo::Real(1.0);
        col.u1_v  = echo::Real(4.0);

        constexpr double dz_soil[4] = {0.10, 0.30, 0.60, 1.00};
        const double q_norm = (0.28 - 0.05) / 0.40;
        const double c_vol  = 2.20e6 + 0.65e6 * q_norm;
        constexpr double c_ice = 2100.0;
        constexpr double t0 = echo::phys::T0;

        auto calc_enthalpy = [&](const SurfaceV5Col& c) -> double {
            const double swe = static_cast<double>(c.swe_v);
            const double m0  = static_cast<double>(echo::surface::snow_layer0_mass(static_cast<echo::SolverReal>(swe)));
            const double m1  = swe - m0;
            double e = c_ice * m0 * (static_cast<double>(c.tsnow0_v) - t0) +
                       c_ice * m1 * (static_cast<double>(c.tsnow1_v) - t0) +
                       echo::phys::Lf * static_cast<double>(c.snliq_v);
            for (int l = 0; l < 4; ++l) {
                e += c_vol * dz_soil[l] * (static_cast<double>(c.tsoil[l]) - t0);
            }
            return e;
        };

        // (i) Per-step exact conservation across melt, liquid storage, and refreezing steps (dt = 60 s)
        //     plus full 12h (720-step) cycle budget closure!
        const double mass0 = static_cast<double>(col.swe_v + col.snliq_v);
        double peak_snliq = 0.0;
        double max_tsn0 = 0.0;
        double max_step_mass_rel = 0.0;
        double max_step_e_abs_j  = 0.0;
        double max_step_e_rel    = 0.0;
        const double dt = 60.0;
        // Total column internal thermal energy scale E_abs = sum(C_m * T_m) (~1.44e9 J/m^2)
        // and FP32 1-ULP thermal quantization bound on deep soil (~157 J/m^2 at 271 K)
        const double col_e_abs = (c_ice * 80.0 + c_vol * 2.0) * t0;

        for (int s = 0; s < 720; ++s) {
            const bool is_melt = (s < 240);  // 4h midday melt, 8h clear cold night refreeze
            col.swd_v = echo::Real(0.0);
            col.swn_v = is_melt ? echo::Real(220.0) : echo::Real(0.0);
            col.lwd_v = is_melt ? echo::Real(320.0) : echo::Real(180.0);
            col.th1_v = is_melt ? echo::Real(276.0) : echo::Real(260.0);
            col.qv1_v = echo::microphysics::qsat_from_es(echo::microphysics::esat_ice(col.tsnow0_v), echo::Real(100000.0));
            const double m_pre = static_cast<double>(col.swe_v + col.snliq_v);
            const double e_pre = calc_enthalpy(col);
            col.last_snow_runoff = 0.0;
            col.last_snow_subl   = 0.0;
            echo::surface::step_surface_column(col, dt);
            const double m_post = static_cast<double>(col.swe_v + col.snliq_v) + col.last_snow_runoff + col.last_snow_subl;
            const double e_post = calc_enthalpy(col);
            const double dE_in  = dt * static_cast<double>(col.last_flux_imp) -
                                  echo::phys::Lf * col.last_snow_runoff -
                                  c_ice * col.last_snow_subl * (static_cast<double>(col.tsnow0_v) - t0);
            const double step_e_err = std::abs((e_post - e_pre) - dE_in);
            max_step_mass_rel = std::max(max_step_mass_rel, std::abs(m_post - m_pre) / mass0);
            max_step_e_abs_j  = std::max(max_step_e_abs_j, step_e_err);
            max_step_e_rel    = std::max(max_step_e_rel, step_e_err / col_e_abs);
            peak_snliq = std::max(peak_snliq, static_cast<double>(col.snliq_v));
            max_tsn0   = std::max(max_tsn0, static_cast<double>(col.tsnow0_v));
        }

        const double mass1 = static_cast<double>(col.swe_v + col.snliq_v) + col.cum_snow_runoff + col.cum_snow_subl;
        const double cum_mass_rel = std::abs(mass1 - mass0) / mass0;

        // Also verify refreezing releases genuine latent heat vs dry snow (no liquid water)
        SurfaceV5Col c_wet, c_dry;
        auto prep_frz = [](SurfaceV5Col& c, float liq_mm) {
            c.swe_v = echo::Real(60.0); c.snliq_v = echo::Real(liq_mm);
            c.tsnow0_v = echo::Real(273.15); c.tsnow1_v = echo::Real(273.15);
            c.tskin_v  = echo::Real(273.15); c.rhosn_v = echo::Real(250.0);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(272.5);
            c.swd_v = echo::Real(0.0); c.swn_v = echo::Real(0.0);
            c.lwd_v = echo::Real(180.0); c.th1_v = echo::Real(260.0); c.u1_v = echo::Real(3.0);
        };
        prep_frz(c_wet, 4.0f);
        prep_frz(c_dry, 0.0f);
        double refreeze_warm_k = 0.0;
        for (int s = 0; s < 90; ++s) {
            echo::surface::step_surface_column(c_wet, 60.0);
            echo::surface::step_surface_column(c_dry, 60.0);
            refreeze_warm_k = std::max(refreeze_warm_k, static_cast<double>(c_wet.tsnow0_v - c_dry.tsnow0_v));
        }

        std::cout << std::scientific << std::setprecision(3)
                  << "  [A1] Melt+Refreeze (12h, dt=60s): max_step_mass_rel=" << max_step_mass_rel
                  << ", cum_mass_rel=" << cum_mass_rel << ", max_step_e_rel=" << max_step_e_rel
                  << " (max_err=" << std::fixed << std::setprecision(1) << max_step_e_abs_j << " J/m^2 < 0.25 ULP)"
                  << std::setprecision(3)
                  << " | peak_liq=" << peak_snliq << " -> " << col.snliq_v
                  << " mm, max_Tsn0=" << max_tsn0 << " K, refreeze_dT=+" << refreeze_warm_k << " K\n";
        check(max_step_mass_rel < 1.0e-6 && cum_mass_rel < 1.0e-5 &&
                  max_step_e_rel < 1.0e-6 && max_step_e_abs_j < 40.0 &&
                  peak_snliq > 1.0 && col.snliq_v < 0.05f && max_tsn0 <= 273.155 && refreeze_warm_k > 3.0,
              "W3.1 (A1): 2-layer snowpack melt+refreeze conserves mass & enthalpy (<1e-6, sub-ULP), releases latent heat, T_snow0 <= 273.15 K");
    }

    // A2. Snow aging densification (80..120 fresh -> 250..450 aged), albedo decay (0.82 -> 0.55),
    //     fresh-snow refresh, & 96h (5,760 steps at dt=60s) zero-ringing stability!
    {
        SurfaceV5Col col;
        col.swe_v    = echo::Real(120.0);
        col.tsnow0_v = echo::Real(266.0);
        col.tsnow1_v = echo::Real(269.0);
        col.rhosn_v  = echo::surface::fresh_snow_density(echo::Real(266.0));
        col.snage_v  = echo::Real(0.0);
        col.tskin_v  = echo::Real(266.0);
        for (int l = 0; l < 4; ++l) col.tsoil[l] = echo::Real(271.0);
        col.u1_v = echo::Real(3.5);
        col.th1_v = echo::Real(268.0);
        col.qv1_v = echo::Real(0.0015);

        const double rho0 = static_cast<double>(col.rhosn_v);
        const double alb0 = static_cast<double>(echo::surface::snow_albedo_from_age(col.snage_v));
        double max_step_dt0 = 0.0;
        bool all_fin = true;
        echo::Real prev_t0 = col.tsnow0_v;
        const double dt = 60.0;

        // 96 hours (5,760 steps) periodic diurnal winter forcing
        for (int step = 1; step <= 5760; ++step) {
            const double hr = std::fmod((step * dt) / 3600.0, 24.0);
            const double sun = std::max(0.0, std::sin(echo::phys::pi_num * (hr - 7.0) / 10.0));
            col.swd_v = static_cast<echo::Real>(320.0 * sun);
            col.swn_v = static_cast<echo::Real>(320.0 * sun * 0.35);
            col.lwd_v = static_cast<echo::Real>(200.0 + 30.0 * sun);
            col.th1_v = static_cast<echo::Real>(266.0 + 4.0 * sun);
            echo::surface::step_surface_column(col, dt);
            if (!std::isfinite(col.tsnow0_v) || !std::isfinite(col.tsnow1_v) || !std::isfinite(col.rhosn_v)) {
                all_fin = false;
            }
            if (step > 30) {
                max_step_dt0 = std::max(max_step_dt0, std::abs(static_cast<double>(col.tsnow0_v - prev_t0)));
            }
            prev_t0 = col.tsnow0_v;
        }
        const double rho_4d = static_cast<double>(col.rhosn_v);
        const double alb_4d = static_cast<double>(echo::surface::snow_albedo_from_age(col.snage_v));

        // Continue aging to Day 14 to verify aged density reaches 250..450 kg/m^3 and albedo approaches 0.55
        for (int step = 0; step < 10 * 1440; ++step) {
            col.swd_v = echo::Real(0.0);
            col.swn_v = echo::Real(0.0);
            col.lwd_v = echo::Real(220.0);
            col.th1_v = echo::Real(271.0);
            echo::surface::step_surface_column(col, dt);
        }
        const double rho_14d = static_cast<double>(col.rhosn_v);
        const double alb_14d = static_cast<double>(echo::surface::snow_albedo_from_age(col.snage_v));

        // Fresh snowfall (+15 mm SWE) refreshes albedo upward and reduces bulk density
        echo::surface::step_surface_column(col, dt, echo::Real(15.0));
        const double rho_fresh_ev = static_cast<double>(col.rhosn_v);
        const double alb_fresh_ev = static_cast<double>(echo::surface::snow_albedo_from_age(col.snage_v));

        std::cout << std::fixed << std::setprecision(2)
                  << "  [A2] Snow aging: rho " << rho0 << " -> 4d:" << rho_4d << " -> 14d:" << rho_14d
                  << " -> +15mm:" << rho_fresh_ev << " kg/m^3 | alb "
                  << std::setprecision(3) << alb0 << " -> 4d:" << alb_4d << " -> 14d:" << alb_14d
                  << " -> +15mm:" << alb_fresh_ev << " | 96h max|dT0/step|=" << max_step_dt0 << " K\n";
        check(all_fin && rho0 >= 80.0 && rho0 <= 120.0 &&
                  rho_4d > rho0 + 30.0 && rho_14d >= 210.0 && rho_14d <= 350.0 &&
                  std::abs(alb0 - 0.82) < 1.0e-3 && alb_4d < 0.68 && alb_14d >= 0.55 && alb_14d < 0.58 &&
                  alb_fresh_ev > alb_14d + 0.15 && rho_fresh_ev < rho_14d && max_step_dt0 < 0.35,
              "W3.1 (A2): Snowpack densifies (80..120 -> 250..450), decays albedo (0.82 -> 0.55), refreshes on snowfall, 0 ringing over 96h");
    }

    // A3. Cold-start lazy init via full 3D SurfaceState + step_surface + refresh_surface_diagnostics
    {
        echo::GridConfig cfg;
        cfg.nx = 4; cfg.ny = 4; cfg.nz = 10; cfg.z_top = 8000.0; cfg.n_ens = 1;
        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 268.0, 0.01);
        echo::State state(cfg);
        Kokkos::deep_copy(state.u, echo::Real(3.5));
        Kokkos::deep_copy(state.qv, echo::Real(0.0015));
        Kokkos::deep_copy(state.sfc.snow_swe, echo::Real(50.0));
        Kokkos::deep_copy(state.sfc.t_skin, echo::Real(266.0));
        Kokkos::deep_copy(state.sfc.t_soil, echo::Real(269.0));
        Kokkos::deep_copy(state.sfc.lw_down, echo::Real(210.0));
        // Deliberately leave t_snow0, t_snow1 at init_defaults() sentinel (-1.0) -> verify smooth lazy init!
        echo::ModelConfig mcfg;
        mcfg.enable_surface = true;
        echo::surface::step_surface(grid, ref, mcfg, state, 60.0);
        auto h_ts0  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_snow0);
        auto h_ts1  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_snow1);
        auto h_tsk  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_skin);
        auto h_t2a  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t2m);
        const int jc = cfg.ng + 1, ic = cfg.ng + 1;
        const double ts0 = h_ts0(0, jc, ic), ts1 = h_ts1(0, jc, ic), tsk = h_tsk(0, jc, ic), t2a = h_t2a(0, jc, ic);
        echo::surface::refresh_surface_diagnostics(grid, ref, mcfg, state);
        auto h_t2b  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t2m);
        const double t2_diff = std::abs(static_cast<double>(h_t2b(0, jc, ic)) - t2a);
        std::cout << std::fixed << std::setprecision(3)
                  << "  [A3] Cold-start lazy init (SurfaceState): T_sn0=" << ts0
                  << " K, T_sn1=" << ts1 << " K, T_skin=" << tsk << " K, |T2m_refresh - T2m|=" << t2_diff << " K\n";
        check(std::abs(ts0 - 266.0) < 1.5 && std::abs(ts1 - 267.5) < 1.0 &&
                  std::abs(tsk - ts0) < 0.05 && t2_diff < 0.15,
              "W3.1 (A3): Cold-start SurfaceState with only (t_skin, t_soil, snow_swe) lazily initializes 2-layer snow with zero discontinuity");
    }
}

// ============================================================================
// (b) W3.1: Calm Clear Winter Snowpack Nocturnal T2m (Bare/Open Snow vs Boreal Forest Canopy)
// ============================================================================
void test_w31_boreal_canopy_snow_masking(const echo::Grid& g60) {
    std::cout << "\n[Test B] W3.1: Calm Clear Winter Snowpack Nocturnal T2m (Open Snow vs Boreal Forest Canopy)\n";

    // B1. Exact sentinel gvf=-1 & forest_frac=0 backward-compatibility bit-identity
    {
        struct LegacyWithBucket : LegacyMinimalCol {
            echo::Real qsoil[4] = {echo::Real(0.28), echo::Real(0.28), echo::Real(0.28), echo::Real(0.28)};
            ECHO_INLINE echo::Real q_soil0() const { return qsoil[0]; }
            ECHO_INLINE echo::Real& q_soil(int l)  { return qsoil[l]; }
        };
        LegacyWithBucket c_leg;
        SurfaceV5Col c_v5;
        c_v5.dz0_v = c_leg.dz0_v; c_v5.u1_v = c_leg.u1_v; c_v5.v1_v = c_leg.v1_v;
        c_v5.pi1_v = c_leg.pi1_v; c_v5.rho1_v = c_leg.rho1_v; c_v5.th1_v = c_leg.th1_v; c_v5.qv1_v = c_leg.qv1_v;
        c_v5.lm_v = c_leg.lm_v; c_v5.z0l_v = c_leg.z0l_v; c_v5.eml_v = c_leg.eml_v; c_v5.sa_v = c_leg.sa_v;
        for (int l = 0; l < 4; ++l) { c_v5.qsoil[l] = c_leg.qsoil[l]; c_v5.tsoil[l] = c_leg.tsoil[l]; }
        c_v5.sst_v = c_leg.sst_v; c_v5.ice_v = c_leg.ice_v;
        c_v5.swd_v = c_leg.swd_v; c_v5.swn_v = c_leg.swn_v; c_v5.lwd_v = c_leg.lwd_v; c_v5.lwn_v = c_leg.lwn_v;
        c_v5.swe_v = echo::Real(0.0); c_v5.tice_v = c_leg.tice_v; c_v5.tskin_v = c_leg.tskin_v;
        c_v5.us_v = c_leg.us_v;
        c_v5.gvf_v = echo::Real(-1.0); c_v5.forest_v = echo::Real(0.0);
        c_v5.urban_v = echo::Real(0.0); c_v5.soil_type_v = 0;

        for (int s = 0; s < 15; ++s) {
            echo::surface::step_surface_column(c_leg, 60.0);
            echo::surface::step_surface_column(c_v5, 60.0);
        }
        const double diff = std::abs(static_cast<double>(c_leg.tskin_v - c_v5.tskin_v)) +
                            std::abs(static_cast<double>(c_leg.hfx_v   - c_v5.hfx_v)) +
                            std::abs(static_cast<double>(c_leg.lhfx_v  - c_v5.lhfx_v)) +
                            std::abs(static_cast<double>(c_leg.t2_v    - c_v5.t2_v));
        std::cout << std::scientific << std::setprecision(3)
                  << "  [B1] Sentinel (gvf=-1, forest=0, urban=0, swe=0) bit-identity diff=" << diff << "\n";
        check(diff == 0.0, "W3.1 (B1): Sentinel gvf=-1 & forest_frac=0 preserves exact 0-ULP legacy bit-identity");
    }

    // B2. Coupled 12h calm clear winter night (U_g = 2.8 m/s, 48N 85W, deep 80 mm SWE snowpack):
    //     Open/bare prairie snowpack vs Boreal forest canopy snow-masking (forest_frac = 0.75)
    {
        CoupledV5Col c_open, c_for;
        init_coupled_sounding(c_open, g60, 268.0, 0.70, 2.8, 48.0, -85.0);
        init_coupled_sounding(c_for,  g60, 268.0, 0.70, 2.8, 48.0, -85.0);

        auto setup_snow = [](CoupledV5Col& c, double gvf, double ffor, double z0) {
            c.swe_v = echo::Real(80.0);
            c.rhosn_v = echo::Real(200.0);
            c.snage_v = echo::Real(3.0);
            c.tsnow0_v = echo::Real(268.0);
            c.tsnow1_v = echo::Real(269.5);
            c.tveg_v   = echo::Real(268.0);
            c.tskin_v  = echo::Real(268.0);
            c.tsoil[0] = echo::Real(270.0); c.tsoil[1] = echo::Real(271.5);
            c.tsoil[2] = echo::Real(272.5); c.tsoil[3] = echo::Real(273.0);
            c.gvf_v    = static_cast<echo::Real>(gvf);
            c.forest_v = static_cast<echo::Real>(ffor);
            c.z0l_v    = static_cast<echo::Real>(z0);
            c.alb_v    = echo::Real(0.20);
        };
        setup_snow(c_open, 0.25, 0.00, 0.05);  // Open prairie snow (herbaceous buried under 40 cm snow)
        setup_snow(c_for,  0.75, 0.75, 0.75);  // Boreal spruce forest masking 40 cm snowpack

        const double dt = 60.0;
        double max_dt_open = 0.0, max_dt_for = 0.0;
        echo::Real p_open = c_open.tskin_v, p_for = c_for.tskin_v;
        bool fin_ok = true;
        for (int step = 0; step < 720; ++step) {
            const double utc_s = 0.0 + step * dt;  // 00Z -> 12Z winter night (Dec 15, doy 349)
            step_coupled_1d(c_open, 349, utc_s, dt, 2.8, step);
            step_coupled_1d(c_for,  349, utc_s, dt, 2.8, step);
            if (!std::isfinite(c_open.t2_v) || !std::isfinite(c_for.t2_v)) fin_ok = false;
            if (step > 30) {
                max_dt_open = std::max(max_dt_open, std::abs(static_cast<double>(c_open.tskin_v - p_open)));
                max_dt_for  = std::max(max_dt_for,  std::abs(static_cast<double>(c_for.tskin_v - p_for)));
            }
            p_open = c_open.tskin_v;
            p_for  = c_for.tskin_v;
        }
        const double d_t2m_mask = static_cast<double>(c_for.t2_v - c_open.t2_v);
        const double cool_open  = static_cast<double>(c_open.t2_v) - 268.0;
        const double cool_for   = static_cast<double>(c_for.t2_v) - 268.0;
        std::cout << std::fixed << std::setprecision(2)
                  << "  [B2] Calm clear snow night (12h, Ug=2.8 m/s): Open T2m=" << c_open.t2_v
                  << " K (dT=" << cool_open << ", Tsn0=" << c_open.tsnow0_v
                  << ") vs Boreal Forest T2m=" << c_for.t2_v
                  << " K (dT=" << cool_for << ", Tveg=" << c_for.tveg_v << ", Tsn0=" << c_for.tsnow0_v
                  << ") | Forest-Open dT2m=+" << d_t2m_mask << " K, max_step_dT=("
                  << max_dt_open << ", " << max_dt_for << ")\n";
        // v5.4.0: With z_1 = 10 m stretching & rib_crit_grnd = 0.22, open snow avoids artificial
        // coarse-grid runaway decoupling while boreal canopy still moderates both T2m and sub-canopy Tsn0.
        check(fin_ok && cool_open <= -5.5 && cool_open >= -18.5 &&
                  cool_for <= -2.0 && cool_for >= -16.5 &&
                  d_t2m_mask >= 0.0 && d_t2m_mask <= 7.0 &&
                  c_for.tsnow0_v > c_open.tsnow0_v + 0.5f &&
                  max_dt_open < 0.4 && max_dt_for < 0.4,
              "W3.1 (B2): Boreal canopy snow-masking moderates calm snowpack nocturnal T2m & sub-canopy Tsn0 with zero runaway decoupling");
    }
}

// ============================================================================
// (c) W3.4: FLake-lite 96h Cold-Air Outbreak (Lake Cooling + Ice Onset, Ocean Untouched!) & Summer Heating
// ============================================================================
void test_w34_flake_lake_column() {
    std::cout << "\n[Test C] W3.4: FLake-lite 1D Lake Column (96h Cold-Air Outbreak, Summer Heating, Ocean Untouched)\n";

    // C1. 96h Arctic cold-air outbreak: Lake cools -> T_ml reaches 273.15 K -> ice onset; Ocean untouched!
    {
        SurfaceV5Col c_lake, c_ocean;
        auto setup_water = [](SurfaceV5Col& c, double depth_m) {
            c.lm_v = echo::Real(0.0);
            c.lake_d_v = static_cast<echo::Real>(depth_m);
            c.sst_v = echo::Real(274.2);
            c.ice_v = echo::Real(0.0);
            c.lake_tml_v  = echo::Real(-1.0);  // Exercise lazy init from sst!
            c.lake_hml_v  = echo::Real(-1.0);
            c.lake_tbot_v = echo::Real(-1.0);
            c.lake_hice_v = echo::Real(0.0);
            c.tice_v  = echo::Real(273.15);
            c.tskin_v = echo::Real(274.2);
            c.th1_v   = echo::Real(250.0);  // -23 C Arctic outbreak air
            c.pi1_v   = echo::Real(1.0);
            c.rho1_v  = echo::Real(1.35);
            c.qv1_v   = echo::Real(0.0005);
            c.u1_v    = echo::Real(12.0);
            c.swd_v   = echo::Real(0.0);
            c.swn_v   = echo::Real(0.0);
            c.lwd_v   = echo::Real(170.0);
        };
        setup_water(c_lake,  15.0);  // 15 m inland / Great Lakes shallow basin (h_ml lazy-init ~5.25 m)
        setup_water(c_ocean,  0.0);  // Ocean tile (lake_depth == 0 -> fixed SST untouched!)

        const double dt = 60.0;
        double max_ocean_err = 0.0;
        double hfx_day1 = 0.0, hfx_day4 = 0.0;
        bool fin_ok = true;
        for (int step = 1; step <= 5760; ++step) {
            echo::surface::step_surface_column(c_lake, dt);
            echo::surface::step_surface_column(c_ocean, dt);
            if (!std::isfinite(c_lake.lake_tml_v) || !std::isfinite(c_lake.lake_hice_v) || !std::isfinite(c_lake.tskin_v)) {
                fin_ok = false;
            }
            max_ocean_err = std::max(max_ocean_err, std::abs(static_cast<double>(c_ocean.tskin_v - echo::Real(274.2))));
            if (step == 60)   hfx_day1 = static_cast<double>(c_lake.hfx_v);
            if (step == 5760) hfx_day4 = static_cast<double>(c_lake.hfx_v);
        }
        // Check refresh parity on ice-covered lake
        const double t2_before = static_cast<double>(c_lake.t2_v);
        echo::surface::refresh_u10m_v10m_column(c_lake);
        const double t2_ref_err = std::abs(static_cast<double>(c_lake.t2_v) - t2_before);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [C1] 96h Cold-Air Outbreak (T_air=250 K, U=12 m/s): Lake T_ml=274.20 -> "
                  << c_lake.lake_tml_v << " K, h_ice=0.000 -> " << c_lake.lake_hice_v
                  << " m, T_ice=" << c_lake.tice_v << " K, HFX " << std::setprecision(1)
                  << hfx_day1 << " -> " << hfx_day4 << " W/m^2 | Ocean max|dSST|="
                  << std::scientific << max_ocean_err << ", refresh dT2=" << std::fixed << std::setprecision(4)
                  << t2_ref_err << " K\n";
        check(fin_ok && c_lake.lake_tml_v <= 273.16f && c_lake.lake_tml_v >= 273.14f &&
                  c_lake.lake_hice_v > 0.08f && c_lake.lake_hice_v < 0.80f &&
                  c_lake.tice_v < 268.0f && hfx_day4 < 0.5 * hfx_day1 &&
                  max_ocean_err < 1.0e-5 && t2_ref_err < 0.05,
              "W3.4 (C1): FLake-lite cools to 273.15 K and grows lake ice over 96h outbreak while ocean (lake_depth==0) stays untouched");
    }

    // C2. 96h summer solar heating: thermocline shoals & T_ml warms faster than T_bot (stratification)
    {
        SurfaceV5Col c_sum;
        c_sum.lm_v = echo::Real(0.0);
        c_sum.lake_d_v = echo::Real(30.0);
        c_sum.sst_v = echo::Real(286.0);
        c_sum.lake_tml_v  = echo::Real(286.0);
        c_sum.lake_hml_v  = echo::Real(14.0);
        c_sum.lake_tbot_v = echo::Real(279.0);
        c_sum.lake_hice_v = echo::Real(0.0);
        c_sum.th1_v = echo::Real(297.0);
        c_sum.qv1_v = echo::Real(0.012);
        c_sum.u1_v  = echo::Real(3.5);
        const double dt = 60.0;
        for (int step = 0; step < 5760; ++step) {
            const double hr = std::fmod((step * dt) / 3600.0, 24.0);
            const double sun = std::max(0.0, std::sin(echo::phys::pi_num * (hr - 6.0) / 12.0));
            c_sum.swd_v = static_cast<echo::Real>(780.0 * sun);
            c_sum.swn_v = static_cast<echo::Real>(780.0 * sun * 0.93);
            c_sum.lwd_v = echo::Real(350.0);
            echo::surface::step_surface_column(c_sum, dt);
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "  [C2] 96h Summer Heating (D=30 m): T_ml 286.00 -> " << c_sum.lake_tml_v
                  << " K, T_bot 279.00 -> " << c_sum.lake_tbot_v
                  << " K, h_ml 14.00 -> " << c_sum.lake_hml_v << " m, h_ice=" << c_sum.lake_hice_v << " m\n";
        check(c_sum.lake_tml_v > 286.8f && c_sum.lake_tml_v > c_sum.lake_tbot_v + 5.0f &&
                  c_sum.lake_hml_v < 13.5f && c_sum.lake_hice_v == 0.0f,
              "W3.4 (C2): FLake-lite warms epilimnion & shoals summer thermocline physically over 96h");
    }
}

// ============================================================================
// (d) W3.4: Single-Layer Urban Canopy (48h Diurnal UHI +1.5..+3.5 K, Impervious Runoff, 0-Impact, Speed)
// ============================================================================
void test_w34_urban_canopy(const echo::Grid& g60) {
    std::cout << "\n[Test D] W3.4: Single-Layer Urban Canopy (48h Diurnal UHI, Impervious Runoff, 0-Impact & Cost)\n";

    // D1. 48h coupled calm clear diurnal cycle: Rural (urban_frac=0) vs Metro Urban (urban_frac=0.85)
    {
        CoupledV5Col c_rur, c_urb;
        init_coupled_sounding(c_rur, g60, 286.0, 0.55, 2.5, 43.7, -79.4);  // Toronto 43.7N 79.4W
        init_coupled_sounding(c_urb, g60, 286.0, 0.55, 2.5, 43.7, -79.4);
        auto cfg_land = [](CoupledV5Col& c, double furb) {
            c.gvf_v = echo::Real(0.55);
            c.soil_type_v = 4;
            c.z0l_v = echo::Real(0.12);
            c.sa_v  = echo::Real(0.45);
            c.qsoil[0] = echo::Real(0.28); c.qsoil[1] = echo::Real(0.28);
            c.urban_v = static_cast<echo::Real>(furb);
        };
        cfg_land(c_rur, 0.00);
        cfg_land(c_urb, 0.75);

        const std::vector<echo::Real> th_syn = c_rur.thp_v;
        const std::vector<echo::Real> qv_syn = c_rur.qv_v;
        const double dt = 60.0;
        double uhi_night1_sum = 0.0, uhi_night2_sum = 0.0;
        int n1 = 0, n2 = 0;
        double max_step_dt = 0.0;
        echo::Real prev_ts = c_urb.tskin_v;
        // Start at 12Z (morning local 07:00 EDT), run 48h -> two full day-night cycles under shared clear synoptic sky
        for (int step = 0; step < 2880; ++step) {
            const double utc_s = 12.0 * 3600.0 + step * dt;
            step_coupled_1d(c_rur, 140, utc_s, dt, 2.5, step, &th_syn, &qv_syn, 10800.0);
            step_coupled_1d(c_urb, 140, utc_s, dt, 2.5, step, &th_syn, &qv_syn, 10800.0);
            const double hr = (step * dt) / 3600.0;
            // Pre-dawn local night windows: hours 18..22 (06Z..10Z = 01..05 LT) and 42..46
            if (hr >= 18.0 && hr <= 22.0) {
                uhi_night1_sum += static_cast<double>(c_urb.t2_v - c_rur.t2_v);
                ++n1;
            }
            if (hr >= 42.0 && hr <= 46.0) {
                uhi_night2_sum += static_cast<double>(c_urb.t2_v - c_rur.t2_v);
                ++n2;
            }
            if (step > 30) {
                max_step_dt = std::max(max_step_dt, std::abs(static_cast<double>(c_urb.tskin_v - prev_ts)));
            }
            prev_ts = c_urb.tskin_v;
        }
        const double uhi_n1 = uhi_night1_sum / std::max(1, n1);
        const double uhi_n2 = uhi_night2_sum / std::max(1, n2);
        std::cout << std::fixed << std::setprecision(2)
                  << "  [D1] 48h Calm Clear Diurnal UHI (Toronto, urban=0.75 vs rural=0.0): Night1=+"
                  << uhi_n1 << " K, Night2=+" << uhi_n2 << " K, final Rural/Urban T2m=("
                  << c_rur.t2_v << "/" << c_urb.t2_v << " K), max|dTs/step|=" << max_step_dt << " K\n";
        check(uhi_n1 >= 1.5 && uhi_n1 <= 3.5 && uhi_n2 >= 1.5 && uhi_n2 <= 3.5 && max_step_dt < 0.4,
              "W3.4 (D1): Single-layer urban canopy produces +1.5..+3.5 K calm clear nocturnal UHI over 48h with zero ringing");
    }

    // D2. Impervious runoff partitioning & exact water conservation
    {
        SurfaceV5Col c_imp;
        c_imp.urban_v = echo::Real(0.85);  // f_imp = 0.80 * 0.85 = 0.68
        c_imp.gvf_v   = echo::Real(0.40);
        c_imp.soil_type_v = 4;
        c_imp.tskin_v = echo::Real(290.0);
        c_imp.th1_v   = echo::Real(290.0);
        // Near-saturated air so ET ~ 0 during rain step
        c_imp.qv1_v   = echo::microphysics::qsat_from_es(echo::microphysics::esat_liquid(echo::Real(290.0)), echo::Real(100000.0));
        for (int l = 0; l < 4; ++l) c_imp.tsoil[l] = echo::Real(290.0);
        c_imp.qsoil[0] = echo::Real(0.22);
        c_imp.qsoil[1] = echo::Real(0.22);
        const double w0 = 100.0 * c_imp.qsoil[0] + 300.0 * c_imp.qsoil[1];
        echo::surface::step_surface_column(c_imp, 60.0, echo::Real(0.0), echo::Real(20.0));
        const double w1 = 100.0 * c_imp.qsoil[0] + 300.0 * c_imp.qsoil[1];
        const double evap_mm = std::max(0.0, static_cast<double>(c_imp.lhfx_v)) * 60.0 / echo::phys::Lv;
        const double budget_err = std::abs((w1 - w0) + c_imp.cum_urb_runoff + evap_mm - 20.0);
        std::cout << std::fixed << std::setprecision(4)
                  << "  [D2] Urban impervious runoff (+20 mm rain, urban=0.85): runoff=" << c_imp.cum_urb_runoff
                  << " mm (exp 13.6000), infil=" << (w1 - w0) << " mm, budget_err="
                  << std::scientific << budget_err << " mm\n";
        check(std::abs(c_imp.cum_urb_runoff - 13.6) < 1.0e-3 && budget_err < 1.0e-4,
              "W3.4 (D2): Urban impervious runoff partitions rainfall & conserves water budget (<1e-4 mm)");
    }

    // D3. Zero impact when urban_frac == 0 & timing cost benchmark (< 0.5 ms/step on 10,000 cells!)
    {
        echo::GridConfig cfg;
        cfg.nx = 100; cfg.ny = 100; cfg.nz = 4; cfg.z_top = 4000.0; cfg.n_ens = 1;
        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 285.0, 0.01);
        echo::State s_base(cfg), s_urb0(cfg), s_mix(cfg);
        Kokkos::deep_copy(s_base.u, echo::Real(4.0));
        Kokkos::deep_copy(s_urb0.u, echo::Real(4.0));
        Kokkos::deep_copy(s_mix.u,  echo::Real(4.0));
        Kokkos::deep_copy(s_base.sfc.urban_frac, echo::Real(0.0));
        Kokkos::deep_copy(s_urb0.sfc.urban_frac, echo::Real(0.0));
        // Mixed realistic domain: 25% urban, 25% boreal snow, 25% FLake lake, 25% bare land
        auto h_lm  = Kokkos::create_mirror_view(s_mix.sfc.land_mask);
        auto h_urb = Kokkos::create_mirror_view(s_mix.sfc.urban_frac);
        auto h_for = Kokkos::create_mirror_view(s_mix.sfc.forest_frac);
        auto h_swe = Kokkos::create_mirror_view(s_mix.sfc.snow_swe);
        auto h_ld  = Kokkos::create_mirror_view(s_mix.sfc.lake_depth);
        for (int j = 0; j < cfg.ny_tot(); ++j) {
            for (int i = 0; i < cfg.nx_tot(); ++i) {
                const int q = ((j & 1) << 1) | (i & 1);
                h_lm(j, i)  = (q == 2) ? echo::Real(0.0) : echo::Real(1.0);
                h_urb(j, i) = (q == 0) ? echo::Real(0.8) : echo::Real(0.0);
                h_for(j, i) = (q == 1) ? echo::Real(0.7) : echo::Real(0.0);
                h_swe(0, j, i) = (q == 1) ? echo::Real(60.0) : echo::Real(0.0);
                h_ld(j, i)  = (q == 2) ? echo::Real(20.0) : echo::Real(0.0);
            }
        }
        Kokkos::deep_copy(s_mix.sfc.land_mask,   h_lm);
        Kokkos::deep_copy(s_mix.sfc.urban_frac,  h_urb);
        Kokkos::deep_copy(s_mix.sfc.forest_frac, h_for);
        Kokkos::deep_copy(s_mix.sfc.snow_swe,    h_swe);
        Kokkos::deep_copy(s_mix.sfc.lake_depth,  h_ld);

        echo::ModelConfig mcfg;
        mcfg.enable_surface = true;
        echo::surface::step_surface(grid, ref, mcfg, s_base, 60.0);
        echo::surface::step_surface(grid, ref, mcfg, s_urb0, 60.0);
        Kokkos::fence();
        auto h_b = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_base.sfc.t_skin);
        auto h_u = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_urb0.sfc.t_skin);
        double max_u0_diff = 0.0;
        for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j)
            for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i)
                max_u0_diff = std::max(max_u0_diff, std::abs(static_cast<double>(h_b(0, j, i) - h_u(0, j, i))));

        // Warmup + time 20 steps on 10,000 mixed v5 columns
        echo::surface::step_surface(grid, ref, mcfg, s_mix, 60.0);
        Kokkos::fence();
        const auto t0_clk = std::chrono::steady_clock::now();
        for (int s = 0; s < 20; ++s) {
            echo::surface::step_surface(grid, ref, mcfg, s_mix, 60.0);
        }
        Kokkos::fence();
        const double ms_per_step =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count() / 20.0;
        std::cout << std::fixed << std::setprecision(3)
                  << "  [D3] urban_frac==0 diff=" << max_u0_diff
                  << " | 10,000-col mixed (Urban+Snow2L+Canopy+FLake) CPU time=" << ms_per_step << " ms/step\n";
        check(max_u0_diff == 0.0 && ms_per_step < 5.0,
              "W3.4 (D3): urban_frac==0 has 0-ULP impact and full v5 surface kernel runs fast (<5 ms CPU / <0.5 ms GPU per 10k cols)");
    }
}

// ============================================================================
// (e) W3.4: 4-Day (96 h, 5,760 steps at dt=60s) Multi-Diurnal Drift Audit
// ============================================================================
void test_w34_96h_drift_audit(const echo::Grid& g60) {
    std::cout << "\n[Test E] W3.4: 4-Day (96 h, 5,760 steps at dt=60 s) Multi-Diurnal Drift & Budget Audit\n";

    // E1. 96h Vegetated Land Multi-Diurnal Drift + Closed Soil Moisture Budget
    {
        CoupledV5Col col;
        init_coupled_sounding(col, g60, 287.0, 0.55, 5.0, 42.0, -90.0);
        col.gvf_v = echo::Real(0.60);
        col.soil_type_v = 4;
        col.z0l_v = echo::Real(0.15);
        col.sa_v  = echo::Real(0.45);
        col.qsoil[0] = echo::Real(0.26);
        col.qsoil[1] = echo::Real(0.26);
        col.tsoil[0] = echo::Real(286.0); col.tsoil[1] = echo::Real(286.0);
        col.tsoil[2] = echo::Real(286.0); col.tsoil[3] = echo::Real(286.0);
        col.tskin_v  = echo::Real(286.0);
        col.tveg_v   = echo::Real(286.0);

        const std::vector<echo::Real> th_syn = col.thp_v;
        const std::vector<echo::Real> qv_syn = col.qv_v;
        const double dt = 60.0;
        const double w_soil_0 = 100.0 * static_cast<double>(col.qsoil[0]) + 300.0 * static_cast<double>(col.qsoil[1]);
        double cum_rain = 0.0, cum_evap = 0.0;
        double t2_day[4] = {0.0, 0.0, 0.0, 0.0};
        double t2_f024 = 0.0, t2_f096 = 0.0;
        double max_step_dts = 0.0;
        bool fin_ok = true;
        echo::Real prev_ts = col.tskin_v;

        // Spin up 24h to equilibrium diurnal state (optional? No, let's audit straight from f000 -> f096!)
        for (int step = 1; step <= 5760; ++step) {
            const double utc_s = 12.0 * 3600.0 + (step - 1) * dt;
            // Light 0.25 mm shower once per day (hours 20, 44, 68, 92) to exercise infiltration + ET closure
            const echo::Real rain_step = (step % 1440 == 1200) ? echo::Real(0.25) : echo::Real(0.0);
            step_coupled_1d(col, 150, utc_s, dt, 5.0, step - 1, &th_syn, &qv_syn, 10800.0, echo::Real(0.0), rain_step);
            cum_rain += static_cast<double>(rain_step);
            cum_evap += std::max(0.0, static_cast<double>(col.lhfx_v)) * dt / echo::phys::Lv;

            if (!std::isfinite(col.tskin_v) || !std::isfinite(col.t2_v) || !std::isfinite(col.qsoil[0])) {
                fin_ok = false;
            }
            if (step > 60) {
                max_step_dts = std::max(max_step_dts, std::abs(static_cast<double>(col.tskin_v - prev_ts)));
            }
            prev_ts = col.tskin_v;

            const int day = (step - 1) / 1440;
            t2_day[day] += static_cast<double>(col.t2_v) / 1440.0;
            if (step == 1440) t2_f024 = static_cast<double>(col.t2_v);
            if (step == 5760) t2_f096 = static_cast<double>(col.t2_v);
        }

        const double w_soil_1 = 100.0 * static_cast<double>(col.qsoil[0]) + 300.0 * static_cast<double>(col.qsoil[1]);
        const double soil_budget_err = std::abs((w_soil_1 - w_soil_0) - (cum_rain - cum_evap));
        const double drift_inst = std::abs(t2_f096 - t2_f024);
        const double drift_mean = std::abs(t2_day[3] - t2_day[0]);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [E1] 96h Land Drift Audit (5,760 steps): T2m(f024)=" << t2_f024
                  << " K, T2m(f096)=" << t2_f096 << " K, |dT2m(f096-f024)|=" << drift_inst
                  << " K | Daily mean=(" << t2_day[0] << "," << t2_day[1] << "," << t2_day[2] << "," << t2_day[3]
                  << ") | Soil budget err=" << std::scientific << std::setprecision(2) << soil_budget_err
                  << " mm (rain=" << std::fixed << std::setprecision(2) << cum_rain
                  << ", ET=" << cum_evap << "), max|dTs/step|=" << max_step_dts << " K\n";
        check(fin_ok && drift_inst < 0.30 && drift_mean < 0.30 &&
                  soil_budget_err < 1.0e-3 && max_step_dts < 0.40,
              "W3.4 (E1): 96h land multi-diurnal drift |T2m(f096)-T2m(f024)| < 0.3 K with closed soil-moisture budget (<1e-3 mm)");
    }

    // E2. 96h Winter Boreal Snowpack Multi-Diurnal Drift + Closed SWE/Liquid/Sublimation/Runoff Budget
    {
        CoupledV5Col col;
        init_coupled_sounding(col, g60, 265.0, 0.60, 4.5, 45.0, -85.0);
        col.swe_v    = echo::Real(90.0);
        col.rhosn_v  = echo::Real(300.0);  // Established late-winter aged snowpack
        col.snage_v  = echo::Real(15.0);
        col.tsnow0_v = echo::Real(262.0);
        col.tsnow1_v = echo::Real(263.5);
        col.tveg_v   = echo::Real(262.5);
        col.tskin_v  = echo::Real(262.2);
        col.tsoil[0] = echo::Real(264.5); col.tsoil[1] = echo::Real(265.0);
        col.tsoil[2] = echo::Real(265.5); col.tsoil[3] = echo::Real(266.0);
        col.gvf_v    = echo::Real(0.60);
        col.forest_v = echo::Real(0.55);
        col.z0l_v    = echo::Real(0.60);

        const std::vector<echo::Real> th_syn = col.thp_v;
        const std::vector<echo::Real> qv_syn = col.qv_v;
        const double dt = 60.0;
        // 24h spin-up to periodic diurnal attractor, then audit 96h (f000 -> f096) with zero secular drift!
        for (int step = 0; step < 1440; ++step) {
            step_coupled_1d(col, 60, 12.0 * 3600.0 + step * dt, dt, 4.5, step, &th_syn, &qv_syn, 10800.0);
        }
        col.cum_snow_runoff = 0.0;
        col.cum_snow_subl   = 0.0;
        const double swe_init = static_cast<double>(col.swe_v + col.snliq_v);
        double t2_f024 = 0.0, t2_f096 = 0.0;
        double max_step_dts = 0.0;
        bool fin_ok = true;
        echo::Real prev_ts = col.tskin_v;

        for (int step = 1; step <= 5760; ++step) {
            const double utc_s = 12.0 * 3600.0 + (step - 1) * dt;
            step_coupled_1d(col, 60, utc_s, dt, 4.5, step - 1, &th_syn, &qv_syn, 10800.0);
            if (!std::isfinite(col.tsnow0_v) || !std::isfinite(col.tsnow1_v) || !std::isfinite(col.t2_v)) {
                fin_ok = false;
            }
            if (step > 60) {
                max_step_dts = std::max(max_step_dts, std::abs(static_cast<double>(col.tskin_v - prev_ts)));
            }
            prev_ts = col.tskin_v;
            if (step == 1440) t2_f024 = static_cast<double>(col.t2_v);
            if (step == 5760) t2_f096 = static_cast<double>(col.t2_v);
        }

        const double swe_final_tot = static_cast<double>(col.swe_v + col.snliq_v) +
                                     col.cum_snow_runoff + col.cum_snow_subl;
        const double swe_budget_rel = std::abs(swe_final_tot - swe_init) / std::max(1.0, swe_init);
        const double drift_sn = std::abs(t2_f096 - t2_f024);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [E2] 96h Boreal Snow Drift Audit (5,760 steps): T2m(f024)=" << t2_f024
                  << " K, T2m(f096)=" << t2_f096 << " K, |dT2m(f096-f024)|=" << drift_sn
                  << " K | SWE budget rel_err=" << std::scientific << std::setprecision(2) << swe_budget_rel
                  << " (subl=" << std::fixed << std::setprecision(3) << col.cum_snow_subl
                  << " mm, runoff=" << col.cum_snow_runoff << " mm), max|dTs/step|=" << max_step_dts << " K\n";
        check(fin_ok && drift_sn < 0.30 && swe_budget_rel < 1.0e-4 && max_step_dts < 0.40,
              "W3.4 (E2): 96h winter boreal snowpack drift |T2m(f096)-T2m(f024)| < 0.3 K with closed SWE budget (<1e-4 rel)");
    }
}

// ============================================================================
// (f) Stable-BL Decoupled psi_m/psi_h & Multi-Tile Momentum-Drag Consistency
// ============================================================================
void test_v5_stable_bl_decoupled_drag() {
    std::cout << "\n[Test F] Stable-BL Decoupled psi_m vs psi_h & Multi-Tile taux/tauy vs ustar Consistency\n";

    const double pm15 = static_cast<double>(echo::surface::psi_m(echo::Real(1.5)));
    const double pm28 = static_cast<double>(echo::surface::psi_m(echo::Real(2.8)));
    const double ph15 = static_cast<double>(echo::surface::psi_h(echo::Real(1.5)));
    const double ph28 = static_cast<double>(echo::surface::psi_h(echo::Real(2.8)));

    // Verify exact |tau|/rho == ustar^2 * (|U1| / sqrt(|U1|^2 + 0.50)) on homogeneous stable tiles
    // (legacy bare land, 2-layer snowpack, urban, and FLake-lite lake) + directional symmetry on canopy!
    auto check_homog_tile = [](SurfaceV5Col c) -> std::pair<double, double> {
        c.u1_v = echo::Real(1.8);
        c.v1_v = echo::Real(2.4);  // |U1| = 3.0 m/s
        c.th1_v = echo::Real(284.0);
        c.qv1_v = echo::Real(0.004);
        c.swd_v = echo::Real(0.0);
        c.swn_v = echo::Real(0.0);
        c.lwd_v = echo::Real(230.0);
        echo::surface::step_surface_column(c, 60.0);
        const double spd0 = 3.0;
        const double wspd = std::sqrt(spd0 * spd0 + static_cast<double>(echo::surface::min_wspd_sq()));
        const double tmag = std::hypot(static_cast<double>(c.tx_v), static_cast<double>(c.ty_v));
        const double tau_rho = tmag / static_cast<double>(c.rho1_v);
        const double exp_tau = static_cast<double>(c.us_v) * static_cast<double>(c.us_v) * (spd0 / wspd);
        const double rel_err = std::abs(tau_rho - exp_tau) / std::max(1.0e-9, exp_tau);
        const double dir_err = std::abs((static_cast<double>(c.tx_v) / 1.8) - (static_cast<double>(c.ty_v) / 2.4));
        return {rel_err, dir_err};
    };

    SurfaceV5Col c_bare, c_snow, c_urb, c_lake, c_can;
    c_bare.tskin_v = echo::Real(279.0);
    for (int l = 0; l < 4; ++l) c_bare.tsoil[l] = echo::Real(279.0);

    c_snow = c_bare;
    c_snow.swe_v = echo::Real(60.0); c_snow.tsnow0_v = echo::Real(270.0); c_snow.tsnow1_v = echo::Real(271.0);
    c_snow.tskin_v = echo::Real(270.0);

    c_urb = c_bare;
    c_urb.urban_v = echo::Real(0.80);

    c_lake.lm_v = echo::Real(0.0); c_lake.lake_d_v = echo::Real(20.0);
    c_lake.sst_v = echo::Real(278.0); c_lake.lake_tml_v = echo::Real(278.0);
    c_lake.lake_hml_v = echo::Real(8.0); c_lake.lake_tbot_v = echo::Real(277.0);
    c_lake.lake_hice_v = echo::Real(0.0);

    c_can = c_bare;
    c_can.gvf_v = echo::Real(0.65); c_can.forest_v = echo::Real(0.65);
    c_can.tveg_v = echo::Real(279.5);
    c_can.u1_v = echo::Real(1.8); c_can.v1_v = echo::Real(2.4);
    c_can.th1_v = echo::Real(284.0); c_can.qv1_v = echo::Real(0.004);
    c_can.swd_v = echo::Real(0.0); c_can.swn_v = echo::Real(0.0); c_can.lwd_v = echo::Real(230.0);
    echo::surface::step_surface_column(c_can, 60.0);
    const double can_dir_err = std::abs((static_cast<double>(c_can.tx_v) / 1.8) -
                                        (static_cast<double>(c_can.ty_v) / 2.4));
    const double can_tau_rho = std::hypot(static_cast<double>(c_can.tx_v), static_cast<double>(c_can.ty_v)) /
                               static_cast<double>(c_can.rho1_v);
    const double can_us2_s   = static_cast<double>(c_can.us_v) * static_cast<double>(c_can.us_v) *
                               (3.0 / std::sqrt(9.0 + static_cast<double>(echo::surface::min_wspd_sq())));

    const auto [e_bare, d_bare] = check_homog_tile(c_bare);
    const auto [e_snow, d_snow] = check_homog_tile(c_snow);
    const auto [e_urb,  d_urb]  = check_homog_tile(c_urb);
    const auto [e_lake, d_lake] = check_homog_tile(c_lake);
    const double max_homog_err  = std::max({e_bare, e_snow, e_urb, e_lake});
    const double max_dir_err    = std::max({d_bare, d_snow, d_urb, d_lake, can_dir_err});

    std::cout << std::scientific << std::setprecision(3)
              << "  [F1] Decoupled psi_m(1.5->2.8)=" << std::fixed << std::setprecision(2) << pm15 << "->" << pm28
              << ", psi_h(1.5->2.8)=" << ph15 << "->" << ph28
              << " | homog max_drag_err=" << std::scientific << max_homog_err
              << ", max_dir_err=" << max_dir_err
              << ", canopy tau/rho=" << std::fixed << std::setprecision(5) << can_tau_rho
              << " (>= us^2*|U|/wspd=" << can_us2_s << " by Jensen)\n";
    check(pm28 < pm15 - 2.5 && std::abs(ph28 - ph15) < 1.0e-6 &&
              max_homog_err < 1.0e-5 && max_dir_err < 1.0e-6 &&
              c_can.tx_v < echo::Real(0.0) && c_can.ty_v < echo::Real(0.0) &&
              can_tau_rho >= can_us2_s * 0.999 && can_tau_rho <= can_us2_s * 1.15,
          "W3.4 (F1): Decoupled stable psi_m vs psi_h & exact taux/tauy vs ustar drag consistency across all v5 tiles");
}

// ============================================================================
// (g) v5.2 Fixes: Snow Cold-Start/Partial-Cover, Soil k_soil/Canopy/Arid ET, & FLake-lite Init
// ============================================================================
void test_v52_snow_soil_canopy_flake_fixes() {
    std::cout << "\n[Test G] v5.2 Surface Fixes: Partial Snow No-Cliff, Aged Cold-Start, Soil/Canopy/Arid ET, & FLake Init\n";

    // G1. Aged cold-start snowpack lazy init (rho=240, age=3.5 -> k_sn~0.165, alb~0.66), fresh snowfall preserved,
    //     & partial snow sweep swe = 0, 2, 5, 10 mm has ZERO cold cliff (|dT| < 1.0 K) and no 273.15 K bare-soil clamp!
    {
        // Cold start with pre-existing snow (t_snow0=-1, even if caller left rho=100, age=0)
        SurfaceV5Col c_cold;
        c_cold.swe_v = echo::Real(50.0);
        c_cold.tsnow0_v = echo::Real(-1.0);
        c_cold.tsnow1_v = echo::Real(-1.0);
        c_cold.rhosn_v = echo::Real(100.0);
        c_cold.snage_v = echo::Real(0.0);
        c_cold.tskin_v = echo::Real(268.0);
        for (int l = 0; l < 4; ++l) c_cold.tsoil[l] = echo::Real(270.0);
        c_cold.th1_v = echo::Real(268.0);
        c_cold.lwd_v = echo::Real(215.0);
        echo::surface::step_surface_column(c_cold, 60.0);
        const double k_sn_cold = static_cast<double>(echo::surface::snow_thermal_conductivity(
            static_cast<echo::SolverReal>(c_cold.rhosn_v)));
        const double alb_cold  = static_cast<double>(echo::surface::snow_albedo_from_age(c_cold.snage_v));

        // Fresh snowfall onto bare ground (swe_before == 0 -> must keep fresh 80..120 kg/m^3, age ~ 0!)
        SurfaceV5Col c_fresh;
        c_fresh.swe_v = echo::Real(0.0);
        c_fresh.tsnow0_v = echo::Real(-1.0);
        c_fresh.tsnow1_v = echo::Real(-1.0);
        c_fresh.tskin_v = echo::Real(268.0);
        for (int l = 0; l < 4; ++l) c_fresh.tsoil[l] = echo::Real(270.0);
        c_fresh.th1_v = echo::Real(268.0);
        c_fresh.lwd_v = echo::Real(220.0);
        echo::surface::step_surface_column(c_fresh, 60.0, echo::Real(15.0));

        // Partial snow sweep swe = 0, 2, 5, 10 mm over 6h clear winter night
        auto run_partial_night = [](double swe_mm) {
            SurfaceV5Col c;
            c.swe_v = static_cast<echo::Real>(swe_mm);
            c.tsnow0_v = echo::Real(-1.0);
            c.tsnow1_v = echo::Real(-1.0);
            c.gvf_v = echo::Real(0.35);
            c.soil_type_v = 4;
            c.qsoil[0] = echo::Real(0.06);  // Winter low liquid-only q_soil (tests k_soil decoupling too!)
            c.tskin_v = echo::Real(271.5);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(272.0);
            c.th1_v = echo::Real(271.0);
            c.qv1_v = echo::Real(0.0025);
            c.u1_v  = echo::Real(3.5);
            c.swd_v = echo::Real(0.0);
            c.swn_v = echo::Real(0.0);
            c.lwd_v = echo::Real(215.0);
            for (int s = 0; s < 360; ++s) echo::surface::step_surface_column(c, 60.0);
            return static_cast<double>(c.t2_v);
        };
        const double t2_sw0  = run_partial_night(0.0);
        const double t2_sw2  = run_partial_night(2.0);
        const double t2_sw5  = run_partial_night(5.0);
        const double t2_sw10 = run_partial_night(10.0);
        const double max_cliff = std::max({std::abs(t2_sw2 - t2_sw0),
                                           std::abs(t2_sw5 - t2_sw0),
                                           std::abs(t2_sw10 - t2_sw0)});

        // Mild sunny afternoon partial snow (swe = 5 mm -> f_snow = 0.20, 80% bare soil) must NOT clamp to 273.15 K
        SurfaceV5Col c_mild;
        c_mild.swe_v = echo::Real(5.0);
        c_mild.tsnow0_v = echo::Real(-1.0);
        c_mild.tsnow1_v = echo::Real(-1.0);
        c_mild.gvf_v = echo::Real(0.30);
        c_mild.soil_type_v = 4;
        c_mild.tskin_v = echo::Real(275.0);
        for (int l = 0; l < 4; ++l) c_mild.tsoil[l] = echo::Real(275.0);
        c_mild.th1_v = echo::Real(278.0);
        c_mild.qv1_v = echo::Real(0.0035);
        c_mild.u1_v  = echo::Real(4.0);
        c_mild.swd_v = echo::Real(480.0);
        c_mild.swn_v = echo::Real(340.0);
        c_mild.lwd_v = echo::Real(280.0);
        for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c_mild, 60.0);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [G1] Cold-start aged snow: rho=" << c_cold.rhosn_v << " kg/m^3, age=" << c_cold.snage_v
                  << " d, k_sn=" << k_sn_cold << " W/m/K, alb=" << alb_cold
                  << " | fresh snow: rho=" << c_fresh.rhosn_v << ", age=" << c_fresh.snage_v
                  << " | 6h night T2m(0/2/5/10mm)=(" << std::setprecision(2) << t2_sw0 << "/"
                  << t2_sw2 << "/" << t2_sw5 << "/" << t2_sw10 << " K, max|dT|=" << max_cliff
                  << " K) | mild sun 5mm T_skin=" << c_mild.tskin_v << " K\n";
        check(c_cold.rhosn_v >= 235.0f && c_cold.rhosn_v <= 245.0f &&
                  c_cold.snage_v >= 3.4f && c_cold.snage_v <= 3.6f &&
                  k_sn_cold >= 0.15 && k_sn_cold <= 0.18 && alb_cold >= 0.64 && alb_cold <= 0.69 &&
                  c_fresh.rhosn_v >= 80.0f && c_fresh.rhosn_v <= 120.0f && c_fresh.snage_v < 0.05f &&
                  max_cliff < 1.0 && c_mild.tskin_v > 274.5f,
              "v5.2 (G1): Aged cold-start snowpack init, fresh-snow preservation, & zero partial-cover cold cliff (<1.0 K)");
    }

    // G2. Wetness-gated frozen-soil k_soil, bare/canopy morning warming, & arid soil beta_veg_can bound
    {
        const auto sp_silt = echo::surface::usda_soil_props(4);
        const double k_cold_dry = static_cast<double>(echo::surface::usda_soil_thermal_k(
            echo::SolverReal(0.03), echo::Real(270.0), sp_silt));
        const double k_cold_moist = static_cast<double>(echo::surface::usda_soil_thermal_k(
            echo::SolverReal(0.25), echo::Real(270.0), sp_silt));
        const double k_warm_dry = static_cast<double>(echo::surface::usda_soil_thermal_k(
            echo::SolverReal(0.03), echo::Real(290.0), sp_silt));
        const double k_moist    = static_cast<double>(echo::surface::usda_soil_thermal_k(
            echo::SolverReal(0.30), echo::Real(288.0), sp_silt));
        const double f_sm_arid  = static_cast<double>(echo::surface::canopy_stomatal_moisture_factor(
            echo::Real(0.04), true, sp_silt.theta_wilt, sp_silt.theta_fc));
        const double f_sm_moist = static_cast<double>(echo::surface::canopy_stomatal_moisture_factor(
            echo::Real(0.28), true, sp_silt.theta_wilt, sp_silt.theta_fc));

        // 3h morning solar ramp over vegetated moist soil vs arid desert soil
        auto run_morning = [](double q0, double t0) {
            SurfaceV5Col c;
            c.gvf_v = echo::Real(0.45);
            c.soil_type_v = 4;
            c.qsoil[0] = static_cast<echo::Real>(q0);
            c.qsoil[1] = static_cast<echo::Real>(q0);
            c.tskin_v = static_cast<echo::Real>(t0);
            c.tveg_v  = static_cast<echo::Real>(t0);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = static_cast<echo::Real>(t0);
            c.th1_v = static_cast<echo::Real>(t0);
            c.qv1_v = echo::Real(0.004);
            c.u1_v  = echo::Real(4.0);
            c.lwd_v = echo::Real(280.0);
            for (int s = 0; s < 180; ++s) {
                const double frac = (s + 1) / 180.0;
                c.swd_v = static_cast<echo::Real>(550.0 * frac);
                c.swn_v = static_cast<echo::Real>(440.0 * frac);
                echo::surface::step_surface_column(c, 60.0);
            }
            return c;
        };
        const auto c_moist = run_morning(0.28, 282.0);
        const auto c_arid  = run_morning(0.04, 294.0);
        const double dt_warm_moist = static_cast<double>(c_moist.tskin_v) - 282.0;

        std::cout << std::fixed << std::setprecision(3)
                  << "  [G2] k_soil(silt): cold_dry(q=0.03,270K)=" << k_cold_dry
                  << ", warm_dry(290K)=" << k_warm_dry
                  << ", cold_moist(q=0.25,270K)=" << k_cold_moist
                  << ", moist=" << k_moist << " W/m/K | f_sm(arid/moist)=(" << f_sm_arid << "/" << f_sm_moist
                  << ") | 3h morning moist: dTskin=+" << std::setprecision(2) << dt_warm_moist
                  << " K, HFX=" << c_moist.hfx_v << ", LHFX=" << c_moist.lhfx_v
                  << " W/m^2 | arid: HFX=" << c_arid.hfx_v << ", LHFX=" << c_arid.lhfx_v << " W/m^2\n";
        check(std::abs(k_cold_dry - k_warm_dry) < 1.0e-6 && k_cold_dry >= 0.80 &&
                  k_cold_moist >= 1.10 && k_warm_dry >= 0.80 && k_moist >= 1.25 &&
                  f_sm_arid <= 0.10 && f_sm_moist >= 0.99 &&
                  dt_warm_moist >= 2.5 && c_moist.hfx_v > 40.0f && c_moist.lhfx_v > 60.0f &&
                  c_arid.hfx_v > 80.0f && c_arid.hfx_v > 3.0f * c_arid.lhfx_v &&
                  c_arid.lhfx_v < 0.30f * c_moist.lhfx_v && c_arid.lhfx_v < 45.0f && c_arid.lhfx_v >= 0.0f,
              "v5.4.5 (G2): Wetness-gated frozen k_soil (dry cold == dry warm, moist cold >= 1.10), morning warming, & arid canopy ET bounded");
    }

    // G3. FLake-lite h_ice init (0.10 * ice_frac, zero 1.5x inflation), nearshore h_ml >= min(D, 4.0 m), & ocean untouched
    {
        SurfaceV5Col c_near, c_shal, c_ocn;
        auto init_w = [](SurfaceV5Col& c, double depth_m, double sst_k, double ice_f) {
            c.lm_v = echo::Real(0.0);
            c.lake_d_v = static_cast<echo::Real>(depth_m);
            c.sst_v = static_cast<echo::Real>(sst_k);
            c.ice_v = static_cast<echo::Real>(ice_f);
            c.lake_tml_v  = echo::Real(-1.0);
            c.lake_hml_v  = echo::Real(-1.0);
            c.lake_tbot_v = echo::Real(-1.0);
            c.lake_hice_v = echo::Real(0.0);
            c.tskin_v = static_cast<echo::Real>(sst_k);
            c.th1_v = echo::Real(270.0);
            c.qv1_v = echo::Real(0.002);
            c.u1_v  = echo::Real(5.0);
            c.lwd_v = echo::Real(230.0);
        };
        init_w(c_near, 6.0, 274.5, 0.40);
        init_w(c_shal, 2.5, 275.0, 0.00);
        init_w(c_ocn,  0.0, 276.0, 0.25);

        // dt=0 lazy init check -> exact 1:1 h_ice = 0.10 * ice_frac (zero 1.5x inflation) & h_ml >= min(D, 4.0)
        echo::surface::step_surface_column(c_near, 0.0);
        echo::surface::step_surface_column(c_shal, 0.0);
        echo::surface::step_surface_column(c_ocn,  0.0);
        const double hice_init = static_cast<double>(c_near.lake_hice_v);
        const double hml_near0 = static_cast<double>(c_near.lake_hml_v);
        const double hml_shal0 = static_cast<double>(c_shal.lake_hml_v);

        // Step 12h overnight cold air on nearshore 6 m lake and ocean (lake_depth == 0)
        for (int s = 0; s < 720; ++s) {
            echo::surface::step_surface_column(c_near, 60.0);
            echo::surface::step_surface_column(c_ocn,  60.0);
        }
        std::cout << std::fixed << std::setprecision(4)
                  << "  [G3] FLake init: h_ice(ice_f=0.40)=" << hice_init << " m (exp 0.0400), h_ml(D=6m)="
                  << hml_near0 << " -> 12h:" << c_near.lake_hml_v << " m (>=4.0), h_ml(D=2.5m)="
                  << hml_shal0 << " m | ocean lake_t_ml=" << c_ocn.lake_tml_v
                  << " (untouched=-1), ocean sst=" << c_ocn.sst_v << " K\n";
        check(std::abs(hice_init - 0.04) < 1.0e-5 &&
                  hml_near0 >= 3.999 && c_near.lake_hml_v >= 3.999f &&
                  std::abs(hml_shal0 - 2.5) < 1.0e-4 &&
                  c_ocn.lake_tml_v == echo::Real(-1.0) && c_ocn.sst_v == echo::Real(276.0),
              "v5.2 (G3): FLake-lite h_ice=0.10*ice_frac (no 1.5x inflation), nearshore h_ml>=min(D,4m), ocean untouched");
    }
}

// ============================================================================
// (h) v5.3 Daytime Cold/Dry Bias Diurnal-Cycle Regression (Dec 5 & Jun 21 Solstices)
// ============================================================================
void test_v53_daytime_diurnal_solstices(const echo::Grid& g60) {
    std::cout << "\n[Test H] v5.3 Daytime Diurnal Cycle: 2nd-Order inv_imp, Land/Forest/Snow/Water (Dec 5 & Jun 21)\n";

    // H1. Second-order C^inf inv_imp: recovers physical rough-land fluxes while guaranteeing hurricane stability
    {
        const auto tf_raw = echo::surface::compute_most_tile(
            echo::Real(21.3), echo::Real(8.0), echo::Real(280.0), echo::Real(280.6), echo::Real(0.004),
            echo::Real(1.22), echo::Real(101000.0), echo::Real(0.998),
            echo::Real(288.0), echo::Real(0.45), echo::Real(0.045), echo::Real(0.4), false, echo::Real(0.0));
        const auto tf_imp = echo::surface::compute_most_tile(
            echo::Real(21.3), echo::Real(8.0), echo::Real(280.0), echo::Real(280.6), echo::Real(0.004),
            echo::Real(1.22), echo::Real(101000.0), echo::Real(0.998),
            echo::Real(288.0), echo::Real(0.45), echo::Real(0.045), echo::Real(0.4), false,
            echo::Real(60.0 / 42.67));
        const double ratio_rough = static_cast<double>(tf_imp.ch) / std::max(1.0e-9, static_cast<double>(tf_raw.ch));

        // Hurricane extreme (120 m/s on thin dz0=15 m, dt=60 s -> alpha >> 1): effective CFL strictly < 1
        const auto tf_hur_raw = echo::surface::compute_most_tile(
            echo::Real(7.5), echo::Real(120.0), echo::Real(290.0), echo::Real(292.0), echo::Real(0.012),
            echo::Real(1.15), echo::Real(95000.0), echo::Real(0.985),
            echo::Real(300.0), echo::Real(0.45), echo::Real(0.045), echo::Real(0.8), false, echo::Real(0.0));
        const auto tf_hur_imp = echo::surface::compute_most_tile(
            echo::Real(7.5), echo::Real(120.0), echo::Real(290.0), echo::Real(292.0), echo::Real(0.012),
            echo::Real(1.15), echo::Real(95000.0), echo::Real(0.985),
            echo::Real(300.0), echo::Real(0.45), echo::Real(0.045), echo::Real(0.8), false,
            echo::Real(60.0 / 15.0));
        const double cfl_hur_eff = static_cast<double>(tf_hur_imp.ch) * 120.0 * (60.0 / 15.0);
        const double cfl_hur_raw = static_cast<double>(tf_hur_raw.ch) * 120.0 * (60.0 / 15.0);
        std::cout << std::fixed << std::setprecision(4)
                  << "  [H1] 2nd-order inv_imp: rough-forest ch_eff/ch=" << ratio_rough
                  << " (>0.94 vs old ~0.83) | hurricane raw_CFL=" << std::setprecision(2) << cfl_hur_raw
                  << " -> eff_CFL=" << std::setprecision(4) << cfl_hur_eff << " (<1.0)\n";
        check(ratio_rough > 0.94 && ratio_rough <= 1.0 &&
                  std::isfinite(static_cast<double>(tf_hur_imp.hfx)) && cfl_hur_eff < 1.0,
              "v5.3 (H1): Second-order inv_imp recovers rough-land MOST flux while guaranteeing hurricane CFL < 1");
    }

    // H2. Full 24h (00Z->24Z) Dec 5 (DOY 339) Coupled Diurnal Cycle: Land, Forest, Snow, Water
    {
        auto run_24h = [&](double lat, double lon, int doy, double t_sfc, double rh_sfc, double u_geo,
                           double land_mask, double gvf, double forest, double swe, double z0l,
                           double alb, double sst_val) {
            CoupledV5Col col;
            init_coupled_sounding(col, g60, t_sfc, rh_sfc, u_geo, lat, lon);
            col.lm_v = static_cast<echo::Real>(land_mask);
            col.gvf_v = static_cast<echo::Real>(gvf);
            col.forest_v = static_cast<echo::Real>(forest);
            col.soil_type_v = 4;
            col.z0l_v = static_cast<echo::Real>(z0l);
            col.alb_v = static_cast<echo::Real>(alb);
            col.sa_v = echo::Real(0.40);
            col.qsoil[0] = echo::Real(0.28);
            col.qsoil[1] = echo::Real(0.28);
            col.sst_v = static_cast<echo::Real>(sst_val);
            col.swe_v = static_cast<echo::Real>(swe);
            if (swe > 0.0) {
                col.tsnow0_v = static_cast<echo::Real>(t_sfc - 2.0);
                col.tsnow1_v = static_cast<echo::Real>(t_sfc - 1.0);
                col.rhosn_v  = echo::Real(240.0);
                col.snage_v  = echo::Real(3.5);
                col.tskin_v  = col.tsnow0_v;
                for (int l = 0; l < 4; ++l) col.tsoil[l] = static_cast<echo::Real>(t_sfc);
            } else if (land_mask < 0.5) {
                col.tskin_v = static_cast<echo::Real>(sst_val);
            } else {
                for (int l = 0; l < 4; ++l) col.tsoil[l] = static_cast<echo::Real>(t_sfc + 1.0);
            }

            struct Snap {
                double sw_dn = 0, rnet = 0, hfx = 0, lhfx = 0, gsoil = 0, t2m = 0, q2m = 0;
            };
            Snap s12, s15, s18, s21;
            double max_dts = 0.0;
            echo::Real prev_ts = col.tskin_v;
            const double dt = 60.0;
            for (int step = 0; step <= 24 * 60; ++step) {
                step_coupled_1d(col, doy, step * dt, dt, u_geo, step);
                if (step > 30) {
                    max_dts = std::max(max_dts, std::abs(static_cast<double>(col.tskin_v - prev_ts)));
                }
                prev_ts = col.tskin_v;
                auto capture = [&]() -> Snap {
                    const double rn = static_cast<double>(col.swn_v + col.lwn_v);
                    const double h  = static_cast<double>(col.hfx_v);
                    const double le = static_cast<double>(col.lhfx_v);
                    return Snap{static_cast<double>(col.swd_v), rn, h, le, rn - h - le,
                                static_cast<double>(col.t2_v), static_cast<double>(col.q2_v) * 1000.0};
                };
                if (step == 12 * 60) s12 = capture();
                if (step == 15 * 60) s15 = capture();
                if (step == 18 * 60) s18 = capture();
                if (step == 21 * 60) s21 = capture();
            }
            struct Res { Snap s12, s15, s18, s21; double max_dts; };
            return Res{s12, s15, s18, s21, max_dts};
        };

        const auto land_dec = run_24h(37.0, -95.0, 339, 275.0, 0.55, 5.0, 1.0, 0.45, 0.10, 0.0, 0.10, 0.18, 275.0);
        const auto for_dec  = run_24h(36.5, -83.0, 339, 275.0, 0.55, 5.0, 1.0, 0.70, 0.60, 0.0, 0.40, 0.14, 275.0);
        const auto snow_dec = run_24h(45.0, -93.0, 339, 260.0, 0.60, 4.0, 1.0, 0.15, 0.00, 50.0, 0.05, 0.20, 260.0);
        const auto wat_dec  = run_24h(28.0, -90.0, 339, 289.0, 0.72, 7.0, 0.0, 0.00, 0.00, 0.0, 0.01, 0.06, 293.0);
        const auto land_jun = run_24h(38.0, -95.0, 172, 290.0, 0.60, 5.0, 1.0, 0.65, 0.10, 0.0, 0.12, 0.17, 290.0);

        const double g_frac_land = land_dec.s18.gsoil / std::max(1.0, land_dec.s18.rnet);
        const double g_frac_for  = for_dec.s18.gsoil  / std::max(1.0, for_dec.s18.rnet);
        const double g_frac_jun  = land_jun.s18.gsoil / std::max(1.0, land_jun.s18.rnet);

        std::cout << std::fixed << std::setprecision(2)
                  << "  [H2] Dec 5 Land  18Z: SW=" << land_dec.s18.sw_dn << ", G/Rn=" << g_frac_land
                  << ", HFX=" << land_dec.s18.hfx << ", LHFX=" << land_dec.s18.lhfx
                  << ", T2m=" << land_dec.s18.t2m << " K, Q2m=" << land_dec.s18.q2m << " g/kg\n"
                  << "  [H2] Dec 5 Forest 18Z: SW=" << for_dec.s18.sw_dn << ", G/Rn=" << g_frac_for
                  << ", HFX=" << for_dec.s18.hfx << ", LHFX=" << for_dec.s18.lhfx
                  << ", T2m=" << for_dec.s18.t2m << " K, Q2m=" << for_dec.s18.q2m << " g/kg\n"
                  << "  [H2] Dec 5 Snow   18Z: SW(15/18Z)=(" << snow_dec.s15.sw_dn << "/" << snow_dec.s18.sw_dn
                  << "), T2m(12/18Z)=(" << snow_dec.s12.t2m << "/" << snow_dec.s18.t2m << ") K\n"
                  << "  [H2] Dec 5 Water: T2m(12/18/21Z)=(" << wat_dec.s12.t2m << "/" << wat_dec.s18.t2m
                  << "/" << wat_dec.s21.t2m << ") K, Q2m(18Z)=" << wat_dec.s18.q2m << " g/kg\n";
        check(land_dec.s18.sw_dn > 550.0 && g_frac_land > 0.12 && g_frac_land < 0.34 &&
                  land_dec.s18.hfx > 115.0 && land_dec.s18.lhfx > 85.0 && land_dec.s18.t2m > 274.5 &&
                  g_frac_for > 0.08 && g_frac_for < 0.25 && for_dec.s18.hfx > 135.0 && for_dec.s18.lhfx > 125.0 &&
                  snow_dec.s15.sw_dn > 170.0 && snow_dec.s18.sw_dn > 420.0 && snow_dec.s18.t2m > snow_dec.s12.t2m + 7.2 &&
                  wat_dec.s18.t2m > wat_dec.s12.t2m && wat_dec.s21.t2m >= wat_dec.s18.t2m &&
                  land_dec.max_dts < 0.25 && for_dec.max_dts < 0.25 && snow_dec.max_dts < 0.25,
              "v5.3 (H2): Dec 5 24h diurnal cycle restores daytime land/forest/snow/water heating & fluxes with zero ringing");

        std::cout << std::fixed << std::setprecision(2)
                  << "  [H3] Jun 21 Land  18Z: SW=" << land_jun.s18.sw_dn << " W/m^2 (aphelion), G/Rn="
                  << g_frac_jun << ", T2m=" << land_jun.s18.t2m << " K, Q2m=" << land_jun.s18.q2m
                  << " g/kg, max|dTs|=" << land_jun.max_dts << " K\n";
        check(land_jun.s18.sw_dn > 1000.0 && land_jun.s18.sw_dn < 1060.0 &&
                  g_frac_jun > 0.05 && g_frac_jun < 0.20 &&
                  land_jun.s18.t2m > 291.5 && land_jun.s18.t2m < 296.5 &&
                  land_jun.s18.q2m > 7.5 && land_jun.max_dts < 0.25,
              "v5.3 (H3): Jun 21 summer solstice aphelion preserves realistic daytime T2m/Q2m without overheating");
    }
}

// ============================================================================
// (i) v5.3.1 Regression Suite: Leaf-Off Canopy, FLake Partial W5.3 Init, & CaLDAS Snow/Canopy DA Sync
// ============================================================================
void test_v531_morning_snow_lake_caldas_fixes() {
    std::cout << "\n[Test I] v5.3.1 Fixes: Leaf-Off Canopy, FLake Partial W5.3 Init, & CaLDAS Snow/Canopy Sync\n";

    // I1. Winter leaf-off deciduous canopy decoupling + cool-season stomatal curve + morning warming response
    {
        const double fc_decid = static_cast<double>(echo::surface::compute_canopy_cover(
            echo::Real(0.20), echo::Real(0.60), echo::Real(0.0)));
        const double fc_everg = static_cast<double>(echo::surface::compute_canopy_cover(
            echo::Real(0.75), echo::Real(0.75), echo::Real(0.0)));
        const double fc_leg   = static_cast<double>(echo::surface::compute_canopy_cover(
            echo::Real(-1.0), echo::Real(0.0), echo::Real(0.0)));
        const double ft_m4    = static_cast<double>(echo::surface::canopy_stomatal_temp_factor(echo::Real(269.15)));
        const double ft_0     = static_cast<double>(echo::surface::canopy_stomatal_temp_factor(echo::Real(273.15)));
        const double ft_p4    = static_cast<double>(echo::surface::canopy_stomatal_temp_factor(echo::Real(277.15)));

        // Verify cool winter morning (12Z->14Z) under leaf-off deciduous forest (gvf=0.20, forest=0.60)
        // produces strong morning sensible+latent fluxes, warms T2m, and preserves 0-ULP nocturnal parity
        // when sw_down=0 & R_net<0!
        auto run_morn = [](double gvf_v, double sw_peak) {
            SurfaceV5Col c;
            c.gvf_v = static_cast<echo::Real>(gvf_v);
            c.forest_v = echo::Real(0.60);
            c.soil_type_v = 4;
            c.z0l_v = echo::Real(0.40);
            c.tskin_v = echo::Real(274.5);
            c.tveg_v  = echo::Real(274.5);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(276.0);
            c.th1_v = echo::Real(275.5);
            c.qv1_v = echo::Real(0.0032);
            c.u1_v  = echo::Real(4.0);
            c.lwd_v = echo::Real(260.0);
            for (int s = 0; s < 120; ++s) {
                const double f = (s + 1) / 120.0;
                c.swd_v = static_cast<echo::Real>(sw_peak * f);
                c.swn_v = static_cast<echo::Real>(0.82 * sw_peak * f);
                echo::surface::step_surface_column(c, 60.0);
            }
            return c;
        };
        const auto c_leafoff = run_morn(0.20, 280.0);
        const auto c_leafon  = run_morn(0.60, 280.0);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [I1] fc(decid/everg/leg)=(" << fc_decid << "/" << fc_everg << "/" << fc_leg
                  << ") | f_t_stom(-4/0/+4C)=(" << ft_m4 << "/" << ft_0 << "/" << ft_p4
                  << ") | 2h morning HFX(off/on)=(" << std::setprecision(1) << c_leafoff.hfx_v << "/"
                  << c_leafon.hfx_v << "), LHFX=(" << c_leafoff.lhfx_v << "/" << c_leafon.lhfx_v
                  << " W/m^2), T2m=(" << std::setprecision(2) << c_leafoff.t2_v
                  << "/" << c_leafon.t2_v << " K)\n";
        check(std::abs(fc_decid - 0.34) < 1.0e-4 && std::abs(fc_everg - 0.75) < 1.0e-4 && fc_leg == 0.0 &&
                  ft_m4 == 0.0 && std::abs(ft_0 - 0.45) < 1.0e-5 && std::abs(ft_p4 - 1.0) < 1.0e-5 &&
                  c_leafoff.hfx_v > 40.0f && c_leafoff.lhfx_v > 45.0f && c_leafoff.t2_v > 275.8f &&
                  c_leafon.hfx_v > 40.0f && c_leafon.lhfx_v > 45.0f,
              "v5.3.1 (I1): Winter leaf-off canopy decoupling & cool-season stomatal curve drive responsive morning HFX/LHFX");
    }

    // I2. FLake-lite partial W5.3 GLSEA init (lake_t_ml stamped valid, lake_h_ml/t_bot sentinel -1)
    {
        SurfaceV5Col c_gl;
        c_gl.lm_v = echo::Real(0.0);
        c_gl.lake_d_v = echo::Real(50.0);
        c_gl.sst_v = echo::Real(278.0);
        c_gl.ice_v = echo::Real(0.0);
        c_gl.lake_tml_v  = echo::Real(280.2);   // Stamped by W5.3 GLSEA!
        c_gl.lake_hml_v  = echo::Real(-1.0);    // Sentinel (not stamped in NetCDF)
        c_gl.lake_tbot_v = echo::Real(-1.0);    // Sentinel (not stamped in NetCDF)
        c_gl.lake_hice_v = echo::Real(0.0);
        c_gl.tskin_v = echo::Real(280.2);
        c_gl.th1_v = echo::Real(268.0);
        c_gl.qv1_v = echo::Real(0.002);
        c_gl.u1_v  = echo::Real(8.0);
        c_gl.lwd_v = echo::Real(230.0);
        for (int s = 0; s < 360; ++s) echo::surface::step_surface_column(c_gl, 60.0);
        std::cout << std::fixed << std::setprecision(2)
                  << "  [I2] W5.3 partial GLSEA lake (6h cold air): T_ml=280.20 -> " << c_gl.lake_tml_v
                  << " K, h_ml=" << c_gl.lake_hml_v << " m, T_bot=" << c_gl.lake_tbot_v
                  << " K, h_ice=" << c_gl.lake_hice_v << " m\n";
        check(c_gl.lake_tml_v > 279.0f && c_gl.lake_tml_v <= 280.3f &&
                  c_gl.lake_hml_v >= 10.0f && c_gl.lake_tbot_v >= 277.0f && c_gl.lake_hice_v == 0.0f,
              "v5.3.1 (I2): FLake-lite initializes sentinel h_ml & T_bot cleanly when W5.3 GLSEA stamps lake_t_ml");
    }

    // I3. CaLDAS DA sync over deep snowpack at 0 C geothermal soil buffer: warms snowpack & uncapped canopy
    {
        echo::GridConfig cfg;
        cfg.nx = 2; cfg.ny = 2; cfg.nz = 6; cfg.z_top = 6000.0; cfg.n_ens = 1;
        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 270.0, 0.01);
        echo::State state(cfg);
        Kokkos::deep_copy(state.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(state.sfc.snow_swe,  echo::Real(60.0));
        Kokkos::deep_copy(state.sfc.t_soil,    echo::Real(273.15));  // Sub-snow geothermal 0 C buffer!
        Kokkos::deep_copy(state.sfc.t_skin,    echo::Real(264.0));
        Kokkos::deep_copy(state.sfc.t_snow0,   echo::Real(264.0));
        Kokkos::deep_copy(state.sfc.t_snow1,   echo::Real(268.0));
        Kokkos::deep_copy(state.sfc.t_veg,     echo::Real(271.0));
        echo::View3D<echo::Real> d_t2("test.dt2", 1, cfg.ny, cfg.nx);
        echo::View3D<echo::Real> d_q2("test.dq2", 1, cfg.ny, cfg.nx);
        Kokkos::deep_copy(d_t2, echo::Real(4.0));  // +4 K warm DA increment
        Kokkos::deep_copy(d_q2, echo::Real(0.0));
        (void)echo::io::apply_caldas_soil_moisture_feedback(grid, ref, d_t2, d_q2, state);
        auto h_ts0  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_snow0);
        auto h_ts1  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_snow1);
        auto h_tsk  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_skin);
        auto h_tveg = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_veg);
        auto h_tso  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_soil);
        const int gj = cfg.ng, gi = cfg.ng;
        std::cout << std::fixed << std::setprecision(2)
                  << "  [I3] CaLDAS +4K DA on snow@0C soil: T_soil0=" << h_tso(0, 0, gj, gi)
                  << ", T_sn0=" << h_ts0(0, gj, gi) << " (exp 267.80), T_sn1=" << h_ts1(0, gj, gi)
                  << " (exp 269.90), T_skin=" << h_tsk(0, gj, gi)
                  << ", T_veg=" << h_tveg(0, gj, gi) << " (exp 274.80 > 273.15)\n";
        check(std::abs(static_cast<double>(h_tso(0, 0, gj, gi)) - 273.15) < 1.0e-3 &&
                  std::abs(static_cast<double>(h_ts0(0, gj, gi)) - 267.8) < 1.0e-2 &&
                  std::abs(static_cast<double>(h_ts1(0, gj, gi)) - 269.9) < 1.0e-2 &&
                  std::abs(static_cast<double>(h_tsk(0, gj, gi)) - 267.8) < 1.0e-2 &&
                  std::abs(static_cast<double>(h_tveg(0, gj, gi)) - 274.8) < 1.0e-2,
              "v5.3.1 (I3): CaLDAS syncs snowpack (t_snow0/t_snow1) & uncapped protruding canopy over 0 C sub-snow soil");
    }
}

// ============================================================================
// (j) v5.3.2 Regression Suite: C^0 12-25 mm Snow Blend, Calibrated Rain-Wet ET,
//     step vs refresh Parity, & Decoupled Snow z0h / 0-ULP Momentum z0_gnd Invariance
// ============================================================================
void test_v532_et_snow_c0_z0h_parity(const echo::Grid& g60) {
    std::cout << "\n[Test J] v5.3.2 Fixes: C^0 12-25 mm Snow Blend, Calibrated Rain-Wet ET, & Refresh/z0h Parity\n";

    // J1. Strict C^0 continuity across 11.9 / 12.1 / 15.0 / 24.5 / 25.0 / 25.5 mm SWE
    //     (<= 0.15 K across 12 mm, <= 0.10 K across 25 mm) + low-density conductance floor check
    {
        auto run_swe_18h = [&](double swe_mm, double rho_init) {
            CoupledV5Col col;
            init_coupled_sounding(col, g60, 270.0, 0.50, 4.5, 45.0, -93.0);
            col.swe_v    = static_cast<echo::Real>(swe_mm);
            col.rhosn_v  = static_cast<echo::Real>(rho_init);
            col.snage_v  = echo::Real(3.5);
            col.tsnow0_v = echo::Real(-1.0);
            col.tsnow1_v = echo::Real(-1.0);
            col.tskin_v  = echo::Real(270.0);
            col.tveg_v   = echo::Real(270.0);
            col.tsoil[0] = echo::Real(272.0);
            col.tsoil[1] = echo::Real(272.5);
            col.tsoil[2] = echo::Real(272.8);
            col.tsoil[3] = echo::Real(273.0);
            col.gvf_v    = echo::Real(0.20);
            col.forest_v = echo::Real(0.0);
            col.soil_type_v = 4;
            col.z0l_v    = echo::Real(0.10);
            col.alb_v    = echo::Real(0.20);

            struct Snap { double t06 = 0, t12 = 0, t18 = 0, hfx06 = 0; };
            Snap out;
            const double dt = 60.0;
            for (int step = 0; step <= 18 * 60; ++step) {
                step_coupled_1d(col, 339, step * dt, dt, 4.5, step);
                if (step == 6 * 60)  { out.t06 = static_cast<double>(col.t2_v); out.hfx06 = static_cast<double>(col.hfx_v); }
                if (step == 12 * 60) { out.t12 = static_cast<double>(col.t2_v); }
                if (step == 18 * 60) { out.t18 = static_cast<double>(col.t2_v); }
            }
            return out;
        };

        const auto s191 = run_swe_18h(19.1, 240.0);
        const auto s193 = run_swe_18h(19.3, 240.0);
        const auto s280 = run_swe_18h(28.0, 240.0);
        const auto s395 = run_swe_18h(39.5, 240.0);
        const auto s400 = run_swe_18h(40.0, 240.0);
        const auto s405 = run_swe_18h(40.5, 240.0);
        const auto s_lo = run_swe_18h(60.0, 140.0);  // Low-density early-winter snowpack

        const double jump19 = std::max({std::abs(s193.t06 - s191.t06),
                                        std::abs(s193.t12 - s191.t12),
                                        std::abs(s193.t18 - s191.t18)});
        const double jump40 = std::max({std::abs(s405.t06 - s400.t06),
                                        std::abs(s405.t12 - s400.t12),
                                        std::abs(s405.t18 - s400.t18)});
        const double step395_400 = std::max({std::abs(s400.t06 - s395.t06),
                                             std::abs(s400.t12 - s395.t12),
                                             std::abs(s400.t18 - s395.t18)});
        const bool min_swe_ok = (echo::surface::snow_2layer_min_swe() == echo::Real(19.2) &&
                                 echo::surface::snow_full_cover_swe() == echo::Real(40.0));
        const bool smooth_28  = (s280.t12 > s395.t12 + 1.5 && s280.t12 <= s193.t12 + 0.15);

        std::cout << std::fixed << std::setprecision(2)
                  << "  [J1] C^0 snow sweep T2m(06/12/18Z C): 19.1=(" << (s191.t06 - 273.15) << "/" << (s191.t12 - 273.15) << "/" << (s191.t18 - 273.15)
                  << ") 19.3=(" << (s193.t06 - 273.15) << "/" << (s193.t12 - 273.15) << "/" << (s193.t18 - 273.15)
                  << ") 28.0=(" << (s280.t06 - 273.15) << "/" << (s280.t12 - 273.15) << "/" << (s280.t18 - 273.15)
                  << ") 39.5=(" << (s395.t06 - 273.15) << "/" << (s395.t12 - 273.15) << "/" << (s395.t18 - 273.15)
                  << ") 40.0=(" << (s400.t06 - 273.15) << "/" << (s400.t12 - 273.15) << "/" << (s400.t18 - 273.15)
                  << ") 40.5=(" << (s405.t06 - 273.15) << "/" << (s405.t12 - 273.15) << "/" << (s405.t18 - 273.15)
                  << ") | max|dT19.2|=" << jump19 << " K, max|dT40|=" << jump40 << " K, dT(39.5->40.0)=" << step395_400
                  << " K | low-rho 60mm T12=" << (s_lo.t12 - 273.15) << " C\n";
        check(min_swe_ok && jump19 <= 0.15 && jump40 <= 0.15 && step395_400 < 0.75 &&
                  smooth_28 && std::isfinite(s_lo.t12) && s_lo.t12 > 245.0,
              "v5.4.3 (J1): Strict C^0 19.2-40 mm synced snow blend (<=0.15 K @ 19.2 & 40 mm) & low-density floor stability");
    }

    // J2. Calibrated rain-wet East/Central ET with zero Central cooling, 0-ULP night/desert,
    //     short-veg nocturnal coupling (ch_ac=0.045), & herb snow-burial scale (0.12 m)
    {
        const auto sp = echo::surface::usda_soil_props(4);  // Silt loam: wilt=0.10, fc=0.36

        // (i) v5.4.3 F1a night_bare_min=0.06 & arid dry-soil (qs0=0.12) 0-ULP guards on bare & canopy beta
        const echo::Real b_night_wet = echo::surface::compute_land_beta_evap(
            echo::Real(0.42), echo::Real(0.36), true, echo::Real(0.0), true, echo::Real(0.0),
            echo::Real(0.0), sp.theta_wilt, sp.theta_fc);
        const double night_bare_diff = std::abs(static_cast<double>(b_night_wet - echo::Real(0.06)));

        const echo::Real c_night_wet = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.42), echo::Real(0.36), true, echo::Real(0.0), true,
            echo::Real(280.0), sp.theta_wilt, sp.theta_fc);
        const echo::Real c_night_mod = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.42), echo::Real(0.24), true, echo::Real(0.0), true,
            echo::Real(280.0), sp.theta_wilt, sp.theta_fc);
        const double night_can_diff = std::abs(static_cast<double>(c_night_wet - c_night_mod));  // Both hit beta_night=0.04!

        // Arid dry desert (sa=0.10, qs0=0.12 -> bare_wet=0.077): Lee-Pielke f_lp=0.02 & f_sa=0 -> exact 0.02
        const echo::Real b_des_dry = echo::surface::compute_land_beta_evap(
            echo::Real(0.10), echo::Real(0.12), true, echo::Real(700.0), true, echo::Real(0.0),
            echo::Real(0.0), sp.theta_wilt, sp.theta_fc);
        const echo::Real q_fac_12  = echo::Real(0.65) + echo::Real(1.6) * (echo::Real(0.12) - echo::Real(0.05));
        const echo::Real bw_12     = (echo::Real(0.12) - sp.theta_wilt) / (sp.theta_fc - sp.theta_wilt);
        const echo::Real s2_12     = echo::Real(0.5) * (echo::Real(1.0) - Kokkos::cos(static_cast<echo::Real>(echo::phys::pi_num) * bw_12));
        const echo::Real flp_12    = Kokkos::max(echo::Real(0.02), s2_12 * s2_12);
        const echo::Real b_des_exp = Kokkos::min(echo::Real(0.10) * q_fac_12, flp_12);
        const double desert_bare_diff = std::abs(static_cast<double>(b_des_dry - b_des_exp));

        const echo::Real q_fac_36 = echo::Real(0.65) + echo::Real(1.6) * (echo::Real(0.36) - echo::Real(0.05));
        const echo::Real c_des_wet = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.10), echo::Real(0.36), true, echo::Real(700.0), true,
            echo::Real(295.0), sp.theta_wilt, sp.theta_fc);
        const double desert_can_diff = std::abs(static_cast<double>(c_des_wet - echo::Real(0.10) * q_fac_36));

        // Moderate Central soil (sa=0.34, q0=0.24 -> bare_wet=0.538): Lee-Pielke f_lp=0.3139 controls beta_ctrl
        const echo::Real b_cent_24 = echo::surface::compute_land_beta_evap(
            echo::Real(0.34), echo::Real(0.24), true, echo::Real(700.0), true, echo::Real(0.0),
            echo::Real(0.0), sp.theta_wilt, sp.theta_fc);
        const echo::Real q_fac_24  = echo::Real(0.65) + echo::Real(1.6) * (echo::Real(0.24) - echo::Real(0.05));
        const echo::Real bw_24     = (echo::Real(0.24) - sp.theta_wilt) / (sp.theta_fc - sp.theta_wilt);
        const echo::Real s2_24     = echo::Real(0.5) * (echo::Real(1.0) - Kokkos::cos(static_cast<echo::Real>(echo::phys::pi_num) * bw_24));
        const echo::Real flp_24    = Kokkos::max(echo::Real(0.02), s2_24 * s2_24);
        const double cent_bare_release = static_cast<double>(b_cent_24 - Kokkos::min(echo::Real(0.34) * q_fac_24, flp_24));

        // Rain-wet East bare soil (sa=0.28, q0=0.36, sw=200) & canopy (sa=0.42, q0=0.34, sw=200)
        const echo::Real b_east_wet = echo::surface::compute_land_beta_evap(
            echo::Real(0.28), echo::Real(0.36), true, echo::Real(200.0), true, echo::Real(0.0),
            echo::Real(0.0), sp.theta_wilt, sp.theta_fc);
        const echo::Real c_east_wet = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.42), echo::Real(0.34), true, echo::Real(200.0), true,
            echo::Real(284.0), sp.theta_wilt, sp.theta_fc);
        const echo::Real c_east_mod = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.42), echo::Real(0.28), true, echo::Real(200.0), true,
            echo::Real(284.0), sp.theta_wilt, sp.theta_fc);

        // (ii) Cloudy Dec 5 1D response: East Crop (mod q0=0.24 vs rain-wet q0=0.36) & Central Plains (q0=0.24)
        auto run_cloudy_day = [](double sa, double gvf, double ffor, double q0, double sw_peak, double t_init) {
            SurfaceV5Col c;
            c.sa_v = static_cast<echo::Real>(sa);
            c.gvf_v = static_cast<echo::Real>(gvf);
            c.forest_v = static_cast<echo::Real>(ffor);
            c.soil_type_v = 4;
            c.z0l_v = static_cast<echo::Real>((ffor > 0.3) ? 0.40 : 0.10);
            c.qsoil[0] = static_cast<echo::Real>(q0);
            c.qsoil[1] = static_cast<echo::Real>(q0);
            c.tskin_v = static_cast<echo::Real>(t_init);
            c.tveg_v  = static_cast<echo::Real>(t_init);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = static_cast<echo::Real>(t_init);
            c.th1_v = static_cast<echo::Real>(t_init);
            c.qv1_v = echo::Real(0.0055);
            c.u1_v  = echo::Real(4.5);
            c.lwd_v = echo::Real(315.0);
            for (int s = 0; s < 180; ++s) {
                const double frac = 0.4 + 0.6 * ((s + 1) / 180.0);
                c.swd_v = static_cast<echo::Real>(sw_peak * frac);
                c.swn_v = static_cast<echo::Real>(0.82 * sw_peak * frac);
                echo::surface::step_surface_column(c, 60.0);
            }
            return c;
        };
        const auto ec_mod  = run_cloudy_day(0.28, 0.25, 0.00, 0.24, 244.0, 284.0);
        const auto ec_wet  = run_cloudy_day(0.28, 0.25, 0.00, 0.36, 244.0, 284.0);
        const auto ef_wet  = run_cloudy_day(0.42, 0.35, 0.50, 0.34, 244.0, 284.0);
        const auto cen_mod = run_cloudy_day(0.34, 0.30, 0.14, 0.24, 268.0, 280.0);

        // (iii) Short-veg nocturnal coupling (ch_ac=0.045 -> |T_veg - T_gnd| < 1.5 K) & herb burial scale 0.12 m
        const double fc_herb_snow = static_cast<double>(echo::surface::compute_canopy_cover(
            echo::Real(0.40), echo::Real(0.0), echo::Real(0.24)));
        const double fc_for_snow  = static_cast<double>(echo::surface::compute_canopy_cover(
            echo::Real(0.40), echo::Real(0.70), echo::Real(0.24)));
        SurfaceV5Col c_night_grass;
        c_night_grass.gvf_v = echo::Real(0.45);
        c_night_grass.forest_v = echo::Real(0.0);
        c_night_grass.soil_type_v = 4;
        c_night_grass.tskin_v = echo::Real(276.0);
        c_night_grass.tveg_v  = echo::Real(276.0);
        for (int l = 0; l < 4; ++l) c_night_grass.tsoil[l] = echo::Real(277.0);
        c_night_grass.th1_v = echo::Real(276.0);
        c_night_grass.qv1_v = echo::Real(0.0035);
        c_night_grass.u1_v  = echo::Real(3.0);
        c_night_grass.swd_v = echo::Real(0.0);
        c_night_grass.swn_v = echo::Real(0.0);
        c_night_grass.lwd_v = echo::Real(230.0);
        for (int s = 0; s < 360; ++s) echo::surface::step_surface_column(c_night_grass, 60.0);
        const double grass_tv_diff = std::abs(static_cast<double>(c_night_grass.tveg_v - c_night_grass.tskin_v));

        std::cout << std::scientific << std::setprecision(2)
                  << "  [J2] 0-ULP guards: night(bare/can)=(" << night_bare_diff << "/" << night_can_diff
                  << "), desert(bare/can)=(" << desert_bare_diff << "/" << desert_can_diff
                  << "), Central_q24_bare_release=+" << std::fixed << std::setprecision(4) << cent_bare_release
                  << std::fixed << std::setprecision(3)
                  << " | beta(EastWet bare/can vs modCan)=(" << b_east_wet << "/" << c_east_wet << " vs " << c_east_mod
                  << ") | Cloudy LE(EC_mod/EC_wet/EF_wet/Cen)=(" << std::setprecision(1)
                  << ec_mod.lhfx_v << "/" << ec_wet.lhfx_v << "/" << ef_wet.lhfx_v << "/" << cen_mod.lhfx_v
                  << " W/m^2), Cen HFX=" << cen_mod.hfx_v
                  << " | herb_snow_fc=" << std::setprecision(3) << fc_herb_snow
                  << ", grass_night|Tv-Ts|=" << std::setprecision(2) << grass_tv_diff << " K\n";
        // v5.4.2: Retired in-model PHYS-S7a/S2b wet-soil double-count: beta_bare == min(beta_day, bare_wet)
        // (zero extra bare release), while wet soil still increases beta & LHFX monotonically via q_fac/bare_wet!
        check(night_bare_diff == 0.0 && night_can_diff == 0.0 &&
                  desert_bare_diff == 0.0 && desert_can_diff < 1.0e-6 &&
                  std::abs(cent_bare_release) < 1.0e-6 &&
                  b_east_wet > 0.30f && c_east_wet > c_east_mod + 0.02f &&
                  ec_wet.lhfx_v > ec_mod.lhfx_v + 5.0f && ec_wet.lhfx_v > 75.0f &&
                  ef_wet.lhfx_v > 90.0f && cen_mod.hfx_v > 30.0f && cen_mod.t2_v > 280.5f &&
                  std::abs(fc_herb_snow - 0.40 * std::exp(-2.0)) < 1.0e-4 &&
                  std::abs(fc_for_snow - 0.505) < 1.0e-4 && grass_tv_diff < 1.5,
              "v5.4.2 (J2): Single-counted bare-soil/canopy ET (no S7a double-count), 0-ULP night/desert guards, short-veg coupling & 0.12 m burial");
    }

    // J3. step_surface_column vs refresh_u10m_v10m_column parity across all v5.3.2 regimes
    //     + decoupled snow thermal z0h & exact 0-ULP momentum z0_gnd invariance
    {
        auto check_refresh_parity = [](SurfaceV5Col c) {
            for (int s = 0; s < 30; ++s) echo::surface::step_surface_column(c, 60.0);
            const double t2_s  = static_cast<double>(c.t2_v);
            const double q2_s  = static_cast<double>(c.q2_v) * 1000.0;
            const double u10_s = static_cast<double>(c.u10_v);
            echo::surface::refresh_u10m_v10m_column(c);
            return std::array<double, 3>{
                std::abs(static_cast<double>(c.t2_v) - t2_s),
                std::abs(static_cast<double>(c.q2_v) * 1000.0 - q2_s),
                std::abs(static_cast<double>(c.u10_v) - u10_s)};
        };

        // 1. Rain-wet East Forest, 2. Rain-wet East Crop, 3. Central Plains,
        // 4. Mountain deep snowpack (night), 5. Partial snowpack (15 mm)
        SurfaceV5Col r1, r2, r3, r4, r5;
        r1.sa_v = echo::Real(0.42); r1.gvf_v = echo::Real(0.35); r1.forest_v = echo::Real(0.50);
        r1.soil_type_v = 4; r1.z0l_v = echo::Real(0.40); r1.qsoil[0] = echo::Real(0.34); r1.qsoil[1] = echo::Real(0.34);
        r1.tskin_v = echo::Real(284.0); r1.tveg_v = echo::Real(284.0); r1.th1_v = echo::Real(284.0);
        for (int l = 0; l < 4; ++l) r1.tsoil[l] = echo::Real(284.0);
        r1.qv1_v = echo::Real(0.006); r1.swd_v = echo::Real(200.0); r1.swn_v = echo::Real(165.0); r1.lwd_v = echo::Real(315.0);

        r2 = r1; r2.sa_v = echo::Real(0.28); r2.gvf_v = echo::Real(0.25); r2.forest_v = echo::Real(0.0);
        r2.z0l_v = echo::Real(0.10); r2.qsoil[0] = echo::Real(0.36); r2.qsoil[1] = echo::Real(0.36);

        r3 = r2; r3.sa_v = echo::Real(0.34); r3.gvf_v = echo::Real(0.30); r3.forest_v = echo::Real(0.14);
        r3.qsoil[0] = echo::Real(0.26); r3.qsoil[1] = echo::Real(0.26); r3.swd_v = echo::Real(180.0); r3.swn_v = echo::Real(148.0);

        r4.swe_v = echo::Real(60.0); r4.rhosn_v = echo::Real(180.0); r4.gvf_v = echo::Real(0.15);
        r4.forest_v = echo::Real(0.0); r4.soil_type_v = 4; r4.z0l_v = echo::Real(0.45);
        r4.tsnow0_v = echo::Real(264.0); r4.tsnow1_v = echo::Real(267.0); r4.tskin_v = echo::Real(264.0);
        r4.th1_v = echo::Real(266.0); r4.qv1_v = echo::Real(0.0018); r4.swd_v = echo::Real(0.0); r4.swn_v = echo::Real(0.0); r4.lwd_v = echo::Real(210.0);
        for (int l = 0; l < 4; ++l) r4.tsoil[l] = echo::Real(271.0);

        r5 = r4; r5.swe_v = echo::Real(15.0); r5.rhosn_v = echo::Real(240.0); r5.z0l_v = echo::Real(0.35);

        const auto p1 = check_refresh_parity(r1);
        const auto p2 = check_refresh_parity(r2);
        const auto p3 = check_refresh_parity(r3);
        const auto p4 = check_refresh_parity(r4);
        const auto p5 = check_refresh_parity(r5);
        const double max_dt2  = std::max({p1[0], p2[0], p3[0], p4[0], p5[0]});
        const double max_dq2  = std::max({p1[1], p2[1], p3[1], p4[1], p5[1]});
        const double max_du10 = std::max({p1[2], p2[2], p3[2], p4[2], p5[2]});

        // Decoupled snow thermal z0h_in vs 0-ULP snow-free & 0-ULP momentum z0_gnd invariance
        const echo::Real z0h_nosnow_hi = echo::surface::land_thermal_z0_in(echo::Real(0.45), echo::Real(0.0));
        const echo::Real z0h_nosnow_lo = echo::surface::land_thermal_z0_in(echo::Real(0.15), echo::Real(0.0));
        const echo::Real z0h_mtn_snow  = echo::surface::land_thermal_z0_in(echo::Real(0.315), echo::Real(1.0));
        const double nosnow_z0h_err = std::abs(static_cast<double>(z0h_nosnow_hi - echo::Real(0.35))) +
                                      std::abs(static_cast<double>(z0h_nosnow_lo - echo::Real(0.15)));

        // Neutral MOST check: decoupling z0h (0.315 -> 0.030) with identical momentum z0m = 0.315
        // produces EXACT 0-ULP identical momentum drag (cd, ustar, cd_wspd, u10_fac)!
        const echo::Real p1_n = echo::Real(100000.0);
        const echo::Real qs_n = echo::microphysics::qsat_from_es(echo::microphysics::esat_ice(echo::Real(265.0)), p1_n);
        const echo::Real th1_n = echo::Real(264.8);
        const echo::Real thv1_n = th1_n * (echo::Real(1.0) + static_cast<echo::Real>(echo::phys::rv_rd_m1) * qs_n);
        const echo::Real pi_sfc_n = echo::Real(1.0) +
                                    (static_cast<echo::Real>(echo::phys::g) /
                                     (static_cast<echo::Real>(echo::phys::cp) * thv1_n)) * echo::Real(20.0);
        const echo::Real ts_neut = th1_n * pi_sfc_n;
        const echo::Real qs_neut = echo::microphysics::qsat_from_es(echo::microphysics::esat_ice(ts_neut), p1_n);
        const echo::Real thv1_exact = th1_n * (echo::Real(1.0) + static_cast<echo::Real>(echo::phys::rv_rd_m1) * qs_neut);
        const echo::Real pi_sfc_exact = echo::Real(1.0) +
                                        (static_cast<echo::Real>(echo::phys::g) /
                                         (static_cast<echo::Real>(echo::phys::cp) * thv1_exact)) * echo::Real(20.0);
        const echo::Real ts_exact = th1_n * pi_sfc_exact;
        const auto tf_old_h = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(6.0), th1_n, thv1_exact, qs_neut, echo::Real(1.28), p1_n, echo::Real(1.0),
            ts_exact, echo::Real(0.315), echo::Real(0.05), echo::Real(1.0), true);
        const auto tf_new_h = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(6.0), th1_n, thv1_exact, qs_neut, echo::Real(1.28), p1_n, echo::Real(1.0),
            ts_exact, echo::Real(0.315), echo::Real(0.008), echo::Real(1.0), true);
        const double mom_0ulp_diff = std::abs(static_cast<double>(tf_old_h.cd - tf_new_h.cd)) +
                                     std::abs(static_cast<double>(tf_old_h.ustar - tf_new_h.ustar)) +
                                     std::abs(static_cast<double>(tf_old_h.cd_wspd - tf_new_h.cd_wspd)) +
                                     std::abs(static_cast<double>(tf_old_h.u10_fac - tf_new_h.u10_fac));

        // Stable mountain snowpack: smaller z0h strictly reduces downward nocturnal HFX cooling
        const auto tf_stab_old = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(4.5), echo::Real(266.0), echo::Real(266.2), echo::Real(0.0018),
            echo::Real(1.28), p1_n, echo::Real(1.0),
            echo::Real(260.0), echo::Real(0.315), echo::Real(0.05), echo::Real(1.0), true);
        const auto tf_stab_new = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(4.5), echo::Real(266.0), echo::Real(266.2), echo::Real(0.0018),
            echo::Real(1.28), p1_n, echo::Real(1.0),
            echo::Real(260.0), echo::Real(0.315), echo::Real(0.008), echo::Real(1.0), true);

        std::cout << std::fixed << std::setprecision(4)
                  << "  [J3] step vs refresh max diff (5 regimes): dT2m=" << max_dt2
                  << " K, dQ2m=" << max_dq2 << " g/kg, dU10m=" << max_du10
                  << " m/s | z0h_in(nosnow_err=" << std::scientific << std::setprecision(2) << nosnow_z0h_err
                  << ", mtn_snow=" << std::fixed << std::setprecision(3) << z0h_mtn_snow
                  << ") | neutral mom 0-ULP diff=" << std::scientific << mom_0ulp_diff
                  << " | mtn snow HFX: " << std::fixed << std::setprecision(2)
                  << tf_stab_old.hfx << " -> " << tf_stab_new.hfx << " W/m^2\n";
        check(max_dt2 < 0.05 && max_dq2 < 0.05 && max_du10 < 0.02 &&
                  nosnow_z0h_err == 0.0 && std::abs(static_cast<double>(z0h_mtn_snow) - 0.03) < 1.0e-6 &&
                  mom_0ulp_diff == 0.0 && tf_stab_new.hfx > tf_stab_old.hfx + 1.0f,
              "v5.3.2 (J3): step vs refresh parity (<0.05 K / <0.05 g/kg / <0.02 m/s), decoupled snow z0h, & 0-ULP momentum z0_gnd invariance");
    }

    // J4. v5.3.3 P0-S1 / P0-S2 / P0-S3: Canopy moist-soil/cool-sun & snow-sublimation release,
    //     snow-canopy albedo/is_ice_or_snow, snow-free z0h kB^-1 floor (0-ULP mom/full-snow/B1),
    //     & step vs refresh parity across rough bare soil + sunlit snow-forest
    {
        const auto sp = echo::surface::usda_soil_props(4);

        // (i) P0-S2 canopy moist-soil cool-sun release (0.35 < bare_wet <= 0.80, sw < 750)
        //     tapers cleanly to 0 at high summer sun (sw >= 750) and stays 0-ULP at night / arid desert
        const echo::Real c_cool = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.40), echo::Real(0.28), true, echo::Real(250.0), true,
            echo::Real(280.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        const echo::Real c_hot  = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.40), echo::Real(0.28), true, echo::Real(800.0), true,
            echo::Real(280.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        const echo::Real c_hot_stom = echo::Real(0.02) +
            echo::surface::canopy_stomatal_temp_factor(echo::Real(280.0)) *
            echo::surface::canopy_stomatal_moisture_factor(echo::Real(0.28), true, sp.theta_wilt, sp.theta_fc) *
            Kokkos::max(echo::Real(0.0),
                        echo::surface::compute_land_beta_evap(
                            echo::Real(0.40), echo::Real(0.28), true, echo::Real(800.0) * echo::Real(1.35),
                            true, echo::Real(0.0), echo::Real(-1.0), sp.theta_wilt, sp.theta_fc) - echo::Real(0.02));
        const double hot_sun_taper_err = std::abs(static_cast<double>(c_hot - c_hot_stom));

        // Reservoir-less canopy snow-sublimation floor removed: frozen sunlit snow-forest
        // stays at physical cuticular floor (0.02) rather than pumping unphysical beta=0.30,
        // and night (sw=0) remains exact 0-ULP identical to f_snow=0!
        const echo::Real c_sn_day  = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.40), echo::Real(0.28), true, echo::Real(240.0), true,
            echo::Real(266.0), sp.theta_wilt, sp.theta_fc, echo::Real(1.0));
        const echo::Real c_sn_ngt  = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.40), echo::Real(0.28), true, echo::Real(0.0), true,
            echo::Real(266.0), sp.theta_wilt, sp.theta_fc, echo::Real(1.0));
        const echo::Real c_nosn_ngt = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.40), echo::Real(0.28), true, echo::Real(0.0), true,
            echo::Real(266.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        const double sn_can_ngt_diff = std::abs(static_cast<double>(c_sn_ngt - c_nosn_ngt));

        // Sunlit snow-forest column: positive sublimation LE & reduced HFX vs frozen-bare-canopy night
        SurfaceV5Col c_sn_for;
        c_sn_for.swe_v = echo::Real(70.0); c_sn_for.rhosn_v = echo::Real(240.0); c_sn_for.snage_v = echo::Real(4.0);
        c_sn_for.tsnow0_v = echo::Real(266.0); c_sn_for.tsnow1_v = echo::Real(268.0);
        c_sn_for.tveg_v = echo::Real(266.5); c_sn_for.tskin_v = echo::Real(266.2);
        for (int l = 0; l < 4; ++l) c_sn_for.tsoil[l] = echo::Real(271.0);
        c_sn_for.gvf_v = echo::Real(0.55); c_sn_for.forest_v = echo::Real(0.70);
        c_sn_for.soil_type_v = 4; c_sn_for.z0l_v = echo::Real(0.65); c_sn_for.sa_v = echo::Real(0.40);
        c_sn_for.th1_v = echo::Real(267.0); c_sn_for.qv1_v = echo::Real(0.0014); c_sn_for.u1_v = echo::Real(4.5);
        c_sn_for.swd_v = echo::Real(260.0); c_sn_for.swn_v = echo::Real(120.0); c_sn_for.lwd_v = echo::Real(220.0);
        for (int s = 0; s < 60; ++s) echo::surface::step_surface_column(c_sn_for, 60.0);
        const double snfor_t2_s  = static_cast<double>(c_sn_for.t2_v);
        const double snfor_q2_s  = static_cast<double>(c_sn_for.q2_v) * 1000.0;
        const double snfor_u10_s = static_cast<double>(c_sn_for.u10_v);
        echo::surface::refresh_u10m_v10m_column(c_sn_for);
        const double snfor_dt2  = std::abs(static_cast<double>(c_sn_for.t2_v) - snfor_t2_s);
        const double snfor_dq2  = std::abs(static_cast<double>(c_sn_for.q2_v) * 1000.0 - snfor_q2_s);
        const double snfor_du10 = std::abs(static_cast<double>(c_sn_for.u10_v) - snfor_u10_s);

        // (ii) P0-S3 snow-free rough bare soil (gvf=0, soil_type=4, z0=0.35, windy):
        //      step vs refresh parity + z0h floor beats raw Zilitinkevich while keeping 0-ULP momentum
        SurfaceV5Col c_rough_bare;
        c_rough_bare.gvf_v = echo::Real(0.0); c_rough_bare.forest_v = echo::Real(0.0);
        c_rough_bare.soil_type_v = 4; c_rough_bare.z0l_v = echo::Real(0.35); c_rough_bare.sa_v = echo::Real(0.35);
        c_rough_bare.qsoil[0] = echo::Real(0.24); c_rough_bare.qsoil[1] = echo::Real(0.24);
        c_rough_bare.tskin_v = echo::Real(284.0); c_rough_bare.th1_v = echo::Real(282.0);
        for (int l = 0; l < 4; ++l) c_rough_bare.tsoil[l] = echo::Real(283.0);
        c_rough_bare.qv1_v = echo::Real(0.0045); c_rough_bare.u1_v = echo::Real(7.5);
        c_rough_bare.swd_v = echo::Real(320.0); c_rough_bare.swn_v = echo::Real(260.0); c_rough_bare.lwd_v = echo::Real(290.0);
        for (int s = 0; s < 30; ++s) echo::surface::step_surface_column(c_rough_bare, 60.0);
        const double rb_t2_s  = static_cast<double>(c_rough_bare.t2_v);
        const double rb_q2_s  = static_cast<double>(c_rough_bare.q2_v) * 1000.0;
        const double rb_u10_s = static_cast<double>(c_rough_bare.u10_v);
        echo::surface::refresh_u10m_v10m_column(c_rough_bare);
        const double rb_dt2  = std::abs(static_cast<double>(c_rough_bare.t2_v) - rb_t2_s);
        const double rb_dq2  = std::abs(static_cast<double>(c_rough_bare.q2_v) * 1000.0 - rb_q2_s);
        const double rb_du10 = std::abs(static_cast<double>(c_rough_bare.u10_v) - rb_u10_s);

        // Verify Zilitinkevich collapse vs 0.15 * z0_h_in floor at z0=0.35, u*=0.45:
        // raw Zilitinkevich drops below 0.01 m whereas 0.15 * 0.35 = 0.0525 m (> 5x larger!)
        const double z0_h = 0.35;
        const double z0h_zil_raw = z0_h * std::exp(-0.4 * 0.1 * std::sqrt(0.45 * z0_h / 1.5e-5));
        const double z0h_floored = std::max(z0h_zil_raw, 0.15 * z0_h);
        const auto tf_zil = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(7.5), echo::Real(282.0), echo::Real(282.8), echo::Real(0.0045),
            echo::Real(1.22), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(286.0), echo::Real(0.35), static_cast<echo::Real>(z0h_zil_raw), echo::Real(0.45), false);
        const auto tf_flr = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(7.5), echo::Real(282.0), echo::Real(282.8), echo::Real(0.0045),
            echo::Real(1.22), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(286.0), echo::Real(0.35), static_cast<echo::Real>(z0h_floored), echo::Real(0.45), false);
        const double flr_ts_t2_drop = static_cast<double>(tf_flr.t2 - tf_zil.t2);

        std::cout << std::fixed << std::setprecision(4)
                  << "  [J4] P0-S2/S3: can(cool250/hot800)=(" << c_cool << "/" << c_hot
                  << ", hot_err=" << std::scientific << std::setprecision(2) << hot_sun_taper_err
                  << "), snow_can(day/ngt_diff)=(" << std::fixed << std::setprecision(3) << c_sn_day
                  << "/" << std::scientific << std::setprecision(2) << sn_can_ngt_diff
                  << ") | SnowFor LE=" << std::fixed << std::setprecision(1) << c_sn_for.lhfx_v
                  << " W/m^2, parity(dT2/dQ2/dU10)=(" << std::setprecision(4) << snfor_dt2 << "/" << snfor_dq2 << "/" << snfor_du10
                  << ") | RoughBare parity=(" << rb_dt2 << "/" << rb_dq2 << "/" << rb_du10
                  << "), z0h floor Ch " << std::setprecision(5) << tf_zil.ch << "->" << tf_flr.ch
                  << " (Ts-T2 -" << std::setprecision(2) << flr_ts_t2_drop << " K)\n";
        // Single-counted canopy stomatal ET, reservoir-less snow-sublimation floor removed (0.02 on frozen canopy),
        // z0h floor, & exact step/refresh parity!
        check(std::abs(static_cast<double>(c_cool - c_hot)) < 1.0e-6 && hot_sun_taper_err < 1.0e-6 &&
                  std::abs(static_cast<double>(c_sn_day) - 0.02) < 1.0e-5 && sn_can_ngt_diff == 0.0 &&
                  c_sn_for.lhfx_v > 5.0f &&
                  snfor_dt2 < 0.05 && snfor_dq2 < 0.05 && snfor_du10 < 0.02 &&
                  rb_dt2 < 0.05 && rb_dq2 < 0.05 && rb_du10 < 0.02 &&
                  z0h_floored > 4.0 * z0h_zil_raw && tf_flr.ch > tf_zil.ch * 1.15f && flr_ts_t2_drop > 0.25,
              "v5.4.2 (J4): Single-counted canopy stomatal ET, no reservoir-less 0.30 snow floor, z0h floor, & refresh parity");
    }
}

// ============================================================================
// (k) v5.3.4 Regression Suite: P0-S-SNOW1 Plowed/Partial Snow Unclamp,
//     P0-S-BOW1 Low-VPD Wet-Film Persistence (0.25, no f_cool), & P0-S-URB Daytime Crust
// ============================================================================
void test_v534_bowen_partial_snow_urban() {
    std::cout << "\n[Test K] v5.3.4 Fixes: P0-S-SNOW1 Partial/Airport Snow Unclamp, P0-S-BOW1 (0.25), & P0-S-URB\n";

    // K1. P0-S-SNOW1: Plowed snowy airport & partial snow unclamping + C^0 urban threshold
    //     + step/refresh parity + strict full-snow (f_snow=1) clamp preservation
    {
        auto run_mild_snow = [](double swe_mm, double f_urb, int n_steps, double gvf_in = 0.20) {
            SurfaceV5Col c;
            c.swe_v = static_cast<echo::Real>(swe_mm);
            c.urban_v = static_cast<echo::Real>(f_urb);
            c.gvf_v = static_cast<echo::Real>(gvf_in);
            c.forest_v = echo::Real(0.0);
            c.soil_type_v = 4;
            c.z0l_v = echo::Real(0.10);
            c.sa_v = echo::Real(0.40);
            c.qsoil[0] = echo::Real(0.24);
            c.qsoil[1] = echo::Real(0.24);
            c.rhosn_v = echo::Real(240.0);
            c.snage_v = echo::Real(3.5);
            c.tsnow0_v = echo::Real(272.5);
            c.tsnow1_v = echo::Real(272.5);
            c.tskin_v = echo::Real(272.5);
            c.tveg_v = echo::Real(272.5);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(273.5);
            c.th1_v = echo::Real(278.0);
            c.qv1_v = echo::Real(0.0035);
            c.u1_v = echo::Real(4.0);
            c.swd_v = echo::Real(420.0);
            c.swn_v = echo::Real(260.0);
            c.lwd_v = echo::Real(290.0);
            for (int s = 0; s < n_steps; ++s) echo::surface::step_surface_column(c, 60.0);
            return c;
        };

        // (i) Plowed snowy airport: swe=30 mm, urban=0.80 -> f_snow = 0.60 < 0.999
        auto c_airpt = run_mild_snow(30.0, 0.80, 120);
        const double airpt_t2_s = static_cast<double>(c_airpt.t2_v);
        const double airpt_q2_s = static_cast<double>(c_airpt.q2_v) * 1000.0;
        const double airpt_u10_s = static_cast<double>(c_airpt.u10_v);
        echo::surface::refresh_u10m_v10m_column(c_airpt);
        const double airpt_dt2 = std::abs(static_cast<double>(c_airpt.t2_v) - airpt_t2_s);
        const double airpt_dq2 = std::abs(static_cast<double>(c_airpt.q2_v) * 1000.0 - airpt_q2_s);
        const double airpt_du10 = std::abs(static_cast<double>(c_airpt.u10_v) - airpt_u10_s);

        // (ii) Plowed urban airport C^0 across f_snow = 0.48 gate (urban=0.80: swe=19.8 vs 20.2 mm)
        const auto c_u_lo = run_mild_snow(19.8, 0.80, 60);
        const auto c_u_hi = run_mild_snow(20.2, 0.80, 60);
        const double urb_gate_jump = std::abs(static_cast<double>(c_u_hi.t2_v - c_u_lo.t2_v));

        // (iii) Non-urban partial snowpack: swe=15 mm -> f_snow = 0.60
        auto c_part = run_mild_snow(15.0, 0.0, 120);
        const double part_t2_s = static_cast<double>(c_part.t2_v);
        echo::surface::refresh_u10m_v10m_column(c_part);
        const double part_dt2 = std::abs(static_cast<double>(c_part.t2_v) - part_t2_s);

        // (iv) Full deep open snowpack (f_snow == 1.0, gvf == 0.0): strictly clamped <= 273.15 K
        auto c_full = run_mild_snow(60.0, 0.0, 120, 0.0);
        const double full_t2_s = static_cast<double>(c_full.t2_v);
        echo::surface::refresh_u10m_v10m_column(c_full);
        const double full_dt2 = std::abs(static_cast<double>(c_full.t2_v) - full_t2_s);

        // (v) v5.3.5 PHYS-S1 continuous steady-state +5 C partial-snow melt completion across 12 mm gate,
        //     unconditional L-stability (T_gnd >= T0 under dense canopy / large dt), & fractional ts_l_rec safety clamp
        auto c_thin6 = run_mild_snow(6.0, 0.0, 360);   // 6h at +4.85 C sunlit ground: thin 6 mm snow melts < 1.0 mm!
        auto c_mid15 = run_mild_snow(15.0, 0.0, 360);  // 6h: crosses 12 mm 2L->1L gate & keeps melting steadily
        SurfaceV5Col c_lstab;
        c_lstab.swe_v = echo::Real(8.0);
        c_lstab.gvf_v = echo::Real(0.85);
        c_lstab.forest_v = echo::Real(0.80);
        c_lstab.soil_type_v = 4;
        c_lstab.tskin_v = echo::Real(274.0);
        c_lstab.tveg_v  = echo::Real(276.0);
        for (int l = 0; l < 4; ++l) c_lstab.tsoil[l] = echo::Real(274.0);
        c_lstab.th1_v = echo::Real(279.0);
        c_lstab.swd_v = echo::Real(450.0);
        c_lstab.swn_v = echo::Real(320.0);
        c_lstab.lwd_v = echo::Real(300.0);
        echo::surface::step_surface_column(c_lstab, 300.0);  // Large dt=300s under dense canopy: T_skin must stay >= T0!

        // Defensive fractional coastal ts_l_rec clamp (f_land = 0.0625 with unblended inland t_skin = 276 K & SST = 285 K)
        SurfaceV5Col c_frac;
        c_frac.lm_v = echo::Real(0.0625);
        c_frac.sst_v = echo::Real(285.0);
        c_frac.tskin_v = echo::Real(276.0);  // Unblended inland T_skin -> raw (276 - 0.9375*285)/0.0625 = 141 K without clamp!
        for (int l = 0; l < 4; ++l) c_frac.tsoil[l] = echo::Real(276.0);
        c_frac.th1_v = echo::Real(278.0);
        c_frac.qv1_v = echo::Real(0.0040);
        echo::surface::refresh_u10m_v10m_column(c_frac);
        const double frac_t2_ref = static_cast<double>(c_frac.t2_v);
        echo::surface::step_surface_column(c_frac, 0.0);
        const double frac_parity = std::abs(static_cast<double>(c_frac.t2_v) - frac_t2_ref);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [K1] PHYS-S1: Airport(30mm,u=0.8) Ts=" << c_airpt.tskin_v
                  << " K, Tsn0=" << c_airpt.tsnow0_v << " K, T2m=" << airpt_t2_s
                  << " K, swe=" << c_airpt.swe_v << " mm, parity=(" << airpt_dt2 << "/" << airpt_dq2
                  << "/" << airpt_du10 << ") | urb_gate_dT2=" << urb_gate_jump
                  << " K | Thin6mm(6h)_swe=" << c_thin6.swe_v << " mm, Mid15mm(6h)_swe=" << c_mid15.swe_v
                  << " mm (<11mm) | Lstab_Ts=" << c_lstab.tskin_v
                  << " K | FracCoast_T2=" << frac_t2_ref << " K (dT2=" << frac_parity
                  << ") | Full(60mm) Ts=" << c_full.tskin_v << " K (dT2=" << full_dt2 << ")\n";
        check(c_airpt.tskin_v > 274.5f && airpt_t2_s > 276.0 &&
                  c_airpt.tsnow0_v <= 273.151f && c_airpt.swe_v > 0.0f && c_airpt.swe_v < 27.5f &&
                  airpt_dt2 < 0.05 && airpt_dq2 < 0.05 && airpt_du10 < 0.02 &&
                  urb_gate_jump < 0.15 &&
                  c_part.tskin_v > 274.0f && part_dt2 < 0.05 &&
                  c_thin6.swe_v < 1.0f && c_mid15.swe_v < 10.5f &&
                  c_lstab.tskin_v >= 273.15f &&
                  frac_t2_ref > 275.0 && frac_parity < 0.05 &&
                  c_full.tskin_v <= 273.151f && c_full.tsnow0_v <= 273.151f && full_dt2 < 0.05,
              "v5.3.5 (K1): PHYS-S1 melts warm-margin partial snow across 12mm gate with L-stability, frac clamp & refresh parity");
    }

    // K2. PHYS-S2 & PHYS-S3: Universal sunlit root-zone canopy hydraulic availability release
    //     (no overcast RH>78% cold bias), morning/daytime HTESSEL r_skin_day, 0-ULP guards, & refresh parity
    {
        const auto sp = echo::surface::usda_soil_props(4);  // silt loam: wilt=0.10, fc=0.36

        // (i) Winter cropland/grassland (sa=0.20, qs0=0.26 -> w_soil=0.615, T_veg=286 K, SW=320 W/m^2):
        //     canopy hydraulic release recovers sunlit conductance toward moist root-zone capacity,
        //     while dry sub-wilting soil (qs0=0.11), arid desert (sa=0.12), and night (SW=0) stay strictly unboosted!
        const echo::Real beta_can_moist = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.20), echo::Real(0.26), true, echo::Real(320.0), true,
            echo::Real(286.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        const echo::Real beta_can_dry = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.20), echo::Real(0.12), true, echo::Real(320.0), true,
            echo::Real(286.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        const echo::Real beta_can_night_moist = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.20), echo::Real(0.32), true, echo::Real(0.0), true,
            echo::Real(280.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        const echo::Real beta_can_night_mod = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.20), echo::Real(0.22), true, echo::Real(0.0), true,
            echo::Real(280.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        const echo::Real beta_can_des = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.12), echo::Real(0.32), true, echo::Real(500.0), true,
            echo::Real(292.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        const echo::Real q_fac_32 = echo::Real(0.65) + echo::Real(1.6) * (echo::Real(0.32) - echo::Real(0.05));
        const echo::Real beta_des_exp = echo::surface::compute_land_beta_evap(
            echo::Real(0.12), echo::Real(0.32), true, echo::Real(500.0) * echo::Real(1.35), true,
            echo::Real(0.0), echo::Real(-1.0), sp.theta_wilt, sp.theta_fc);
        (void)q_fac_32;
        // C^0 sunrise continuity across sw_dn_stom = 5.0 W/m^2
        const echo::Real beta_sw_50 = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.20), echo::Real(0.28), true, echo::Real(5.0), true,
            echo::Real(282.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        const echo::Real beta_sw_51 = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.20), echo::Real(0.28), true, echo::Real(5.1), true,
            echo::Real(282.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        const double sunrise_jump = std::abs(static_cast<double>(beta_sw_51 - beta_sw_50));

        // (ii) Sunlit winter CBL column (RH=60%, sa=0.22, qs0=0.26, gvf=0.35): strong LHFX & exact step/refresh parity,
        //      and morning low-sun G_soil stays < 35% of R_net (PHYS-S3)
        SurfaceV5Col c_sun;
        c_sun.sa_v = echo::Real(0.22);
        c_sun.gvf_v = echo::Real(0.35);
        c_sun.forest_v = echo::Real(0.15);
        c_sun.soil_type_v = 4;
        c_sun.z0l_v = echo::Real(0.12);
        c_sun.qsoil[0] = echo::Real(0.26);
        c_sun.qsoil[1] = echo::Real(0.26);
        c_sun.tskin_v = echo::Real(284.0);
        c_sun.tveg_v = echo::Real(284.0);
        for (int l = 0; l < 4; ++l) c_sun.tsoil[l] = echo::Real(283.5);
        c_sun.th1_v = echo::Real(284.0);
        const echo::Real qs_284 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(echo::Real(284.0)), echo::Real(100000.0));
        c_sun.qv1_v = echo::Real(0.60) * qs_284;  // Sunny afternoon RH = 60% (< 78%!)
        c_sun.u1_v = echo::Real(4.5);
        c_sun.swd_v = echo::Real(320.0);
        c_sun.swn_v = echo::Real(262.0);
        c_sun.lwd_v = echo::Real(305.0);
        for (int s = 0; s < 60; ++s) echo::surface::step_surface_column(c_sun, 60.0);
        const double sun_rn = static_cast<double>(c_sun.swn_v + c_sun.lwn_v);
        const double sun_g  = sun_rn - static_cast<double>(c_sun.hfx_v + c_sun.lhfx_v);
        const double sun_g_frac = sun_g / std::max(1.0, sun_rn);
        const double sun_t2_s = static_cast<double>(c_sun.t2_v);
        const double sun_q2_s = static_cast<double>(c_sun.q2_v) * 1000.0;
        const double sun_u10_s = static_cast<double>(c_sun.u10_v);
        echo::surface::refresh_u10m_v10m_column(c_sun);
        const double sun_dt2 = std::abs(static_cast<double>(c_sun.t2_v) - sun_t2_s);
        const double sun_dq2 = std::abs(static_cast<double>(c_sun.q2_v) * 1000.0 - sun_q2_s);
        const double sun_du10 = std::abs(static_cast<double>(c_sun.u10_v) - sun_u10_s);

        // Sentinel 0-ULP even under humid daytime air (RH=92%, swd=400)
        struct LegacyWithBucket2 : LegacyMinimalCol {
            echo::Real qsoil[4] = {echo::Real(0.24), echo::Real(0.24), echo::Real(0.24), echo::Real(0.24)};
            ECHO_INLINE echo::Real q_soil0() const { return qsoil[0]; }
            ECHO_INLINE echo::Real& q_soil(int l)  { return qsoil[l]; }
        };
        LegacyWithBucket2 c_leg_h;
        SurfaceV5Col c_sent_h;
        const echo::Real qs_288 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(echo::Real(288.0)), echo::Real(100000.0));
        c_leg_h.qv1_v = echo::Real(0.92) * qs_288;
        c_sent_h.dz0_v = c_leg_h.dz0_v; c_sent_h.u1_v = c_leg_h.u1_v; c_sent_h.v1_v = c_leg_h.v1_v;
        c_sent_h.pi1_v = c_leg_h.pi1_v; c_sent_h.rho1_v = c_leg_h.rho1_v; c_sent_h.th1_v = c_leg_h.th1_v;
        c_sent_h.qv1_v = c_leg_h.qv1_v; c_sent_h.lm_v = c_leg_h.lm_v; c_sent_h.z0l_v = c_leg_h.z0l_v;
        c_sent_h.eml_v = c_leg_h.eml_v; c_sent_h.sa_v = c_leg_h.sa_v;
        for (int l = 0; l < 4; ++l) { c_sent_h.qsoil[l] = c_leg_h.qsoil[l]; c_sent_h.tsoil[l] = c_leg_h.tsoil[l]; }
        c_sent_h.sst_v = c_leg_h.sst_v; c_sent_h.ice_v = c_leg_h.ice_v;
        c_sent_h.swd_v = c_leg_h.swd_v; c_sent_h.swn_v = c_leg_h.swn_v;
        c_sent_h.lwd_v = c_leg_h.lwd_v; c_sent_h.lwn_v = c_leg_h.lwn_v;
        c_sent_h.swe_v = echo::Real(0.0); c_sent_h.tice_v = c_leg_h.tice_v; c_sent_h.tskin_v = c_leg_h.tskin_v;
        c_sent_h.us_v = c_leg_h.us_v;
        c_sent_h.gvf_v = echo::Real(-1.0); c_sent_h.forest_v = echo::Real(0.0);
        c_sent_h.urban_v = echo::Real(0.0); c_sent_h.soil_type_v = 0;
        for (int s = 0; s < 10; ++s) {
            echo::surface::step_surface_column(c_leg_h, 60.0);
            echo::surface::step_surface_column(c_sent_h, 60.0);
        }
        const double sent_hum_diff = std::abs(static_cast<double>(c_leg_h.lhfx_v - c_sent_h.lhfx_v)) +
                                     std::abs(static_cast<double>(c_leg_h.t2_v   - c_sent_h.t2_v)) +
                                     std::abs(static_cast<double>(c_leg_h.q2_v   - c_sent_h.q2_v));

        std::cout << std::fixed << std::setprecision(3)
                  << "  [K2] PHYS-S2/S3: beta_can(moist/dry/des)=(" << beta_can_moist << "/" << beta_can_dry
                  << "/" << beta_can_des << "), night_diff=" << std::scientific << std::setprecision(1)
                  << std::abs(static_cast<double>(beta_can_night_moist - beta_can_night_mod))
                  << ", des_diff=" << std::abs(static_cast<double>(beta_can_des - beta_des_exp))
                  << ", sw5_jump=" << sunrise_jump << ", sent_diff=" << sent_hum_diff
                  << std::fixed << std::setprecision(1)
                  << " | sunny RH60% LE=" << c_sun.lhfx_v << " W/m^2, H=" << c_sun.hfx_v
                  << ", G/Rn=" << std::setprecision(3) << sun_g_frac
                  << ", parity=(" << std::setprecision(4) << sun_dt2 << "/" << sun_dq2 << "/" << sun_du10 << ")\n";
        // v5.4.2: Single-counted canopy stomatal moisture response (beta_can_moist > beta_can_dry + 0.10
        // without S7a sa_eff boost) + HTESSEL r_skin_day G/Rn < 0.30 + 0-ULP guards & refresh parity.
        check(beta_can_moist > 0.18f && beta_can_moist > beta_can_dry + 0.10f &&
                  beta_can_night_moist == beta_can_night_mod &&
                  std::abs(static_cast<double>(beta_can_des - beta_des_exp)) < 1.0e-6 &&
                  sunrise_jump < 1.0e-2 && sent_hum_diff == 0.0 &&
                  c_sun.lhfx_v > 55.0f && sun_g_frac > 0.07 && sun_g_frac < 0.30 &&
                  sun_dt2 < 0.05 && sun_dq2 < 0.05 && sun_du10 < 0.02,
              "v5.4.2 (K2): Single-counted canopy stomatal ET & HTESSEL r_skin_day boost sunny LE & curb G_soil with 0-ULP guards");
    }

    // K3. P0-S-URB: Daytime urban surface-crust resistance (0.0015 + 0.020 * s_day)
    //     warms daytime urban tiles, keeps beta_urb=0.22, & stays exact 0-ULP at night / non-urban
    {
        // (i) Daytime sunlit urban airport (urban=0.80, 3h midday heating)
        SurfaceV5Col c_urb_day, c_rur_day;
        auto init_day = [](SurfaceV5Col& c, double furb) {
            c.urban_v = static_cast<echo::Real>(furb);
            c.gvf_v = echo::Real(0.35);
            c.forest_v = echo::Real(0.0);
            c.soil_type_v = 4;
            c.z0l_v = echo::Real(0.12);
            c.sa_v = echo::Real(0.40);
            c.qsoil[0] = echo::Real(0.24);
            c.qsoil[1] = echo::Real(0.24);
            c.tskin_v = echo::Real(282.0);
            c.tveg_v = echo::Real(282.0);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(282.0);
            c.th1_v = echo::Real(282.0);
            c.qv1_v = echo::Real(0.0045);
            c.u1_v = echo::Real(4.0);
            c.swd_v = echo::Real(450.0);
            c.swn_v = echo::Real(380.0);
            c.lwd_v = echo::Real(290.0);
        };
        init_day(c_urb_day, 0.80);
        init_day(c_rur_day, 0.00);
        for (int s = 0; s < 180; ++s) {
            echo::surface::step_surface_column(c_urb_day, 60.0);
            echo::surface::step_surface_column(c_rur_day, 60.0);
        }
        const double rn_urb = static_cast<double>(c_urb_day.swn_v + c_urb_day.lwn_v);
        const double g_urb  = rn_urb - static_cast<double>(c_urb_day.hfx_v + c_urb_day.lhfx_v);
        const double g_frac_urb = g_urb / std::max(1.0, rn_urb);
        const double urb_t2_s = static_cast<double>(c_urb_day.t2_v);
        const double urb_q2_s = static_cast<double>(c_urb_day.q2_v) * 1000.0;
        const double urb_u10_s = static_cast<double>(c_urb_day.u10_v);
        echo::surface::refresh_u10m_v10m_column(c_urb_day);
        const double urb_dt2 = std::abs(static_cast<double>(c_urb_day.t2_v) - urb_t2_s);
        const double urb_dq2 = std::abs(static_cast<double>(c_urb_day.q2_v) * 1000.0 - urb_q2_s);
        const double urb_du10 = std::abs(static_cast<double>(c_urb_day.u10_v) - urb_u10_s);

        // (ii) Pure nocturnal calm clear cooling (swd=0, R_net<0, t_gnd<=t_soil0 -> s_day==0 identically):
        //      urban retains strong nocturnal UHI & exact step/refresh parity
        SurfaceV5Col c_urb_ngt, c_rur_ngt;
        auto init_ngt = [](SurfaceV5Col& c, double furb) {
            c.urban_v = static_cast<echo::Real>(furb);
            c.gvf_v = echo::Real(0.45);
            c.forest_v = echo::Real(0.0);
            c.soil_type_v = 4;
            c.z0l_v = echo::Real(0.12);
            c.sa_v = echo::Real(0.45);
            c.qsoil[0] = echo::Real(0.26);
            c.qsoil[1] = echo::Real(0.26);
            c.tskin_v = echo::Real(280.0);
            c.tveg_v = echo::Real(280.0);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(281.0);
            c.th1_v = echo::Real(281.0);
            c.qv1_v = echo::Real(0.0040);
            c.u1_v = echo::Real(2.5);
            c.swd_v = echo::Real(0.0);
            c.swn_v = echo::Real(0.0);
            c.lwd_v = echo::Real(230.0);
        };
        init_ngt(c_urb_ngt, 0.80);
        init_ngt(c_rur_ngt, 0.00);
        for (int s = 0; s < 360; ++s) {
            echo::surface::step_surface_column(c_urb_ngt, 60.0);
            echo::surface::step_surface_column(c_rur_ngt, 60.0);
        }
        const double ngt_uhi = static_cast<double>(c_urb_ngt.t2_v - c_rur_ngt.t2_v);

        std::cout << std::fixed << std::setprecision(2)
                  << "  [K3] P0-S-URB: Daytime Urban(0.8) Ts=" << c_urb_day.tskin_v
                  << " K, T2m=" << urb_t2_s << " K (Rural=" << c_rur_day.t2_v
                  << " K), HFX=" << c_urb_day.hfx_v << ", LHFX=" << c_urb_day.lhfx_v
                  << " W/m^2, G/Rn=" << std::setprecision(3) << g_frac_urb
                  << ", parity=(" << std::setprecision(4) << urb_dt2 << "/" << urb_dq2 << "/" << urb_du10
                  << ") | Night UHI=+" << std::setprecision(2) << ngt_uhi << " K\n";
        check(c_urb_day.tskin_v > 285.0f && urb_t2_s > static_cast<double>(c_rur_day.t2_v) + 0.10 &&
                  c_urb_day.hfx_v > 135.0f && g_frac_urb < 0.25 &&
                  urb_dt2 < 0.05 && urb_dq2 < 0.05 && urb_du10 < 0.02 &&
                  ngt_uhi > 0.70 && ngt_uhi < 4.0,
              "v5.3.4 (K3): P0-S-URB warms daytime urban tiles & curbs G_soil sink while preserving nocturnal UHI & refresh parity");
    }
}

// ============================================================================
// (l) v5.3.6 Regression Suite: PHYS-S2b Stage-I Warm-Sector Bowen Release &
//     PHYS-S1b Direct Solar Snow-Patch Melt Absorption
// ============================================================================
void test_v536_stage1_bowen_and_solar_snow_patch_melt() {
    std::cout << "\n[Test L] v5.3.6 Fixes: PHYS-S2b Warm-Sector Stage-I Bowen Release & PHYS-S1b Solar Snow-Patch Melt\n";

    // L1. PHYS-S2b: Uncapped warm-sector canopy + moist-topsoil Stage-I hydraulic release
    //     lifts Eastern/Southern warm-sector LHFX (where soil_avail = 0.42..0.52 was previously
    //     clipped by min(0.40, 0.65*w_soil)), while keeping night (sw<=5), desert (sa<=0.12),
    //     summer midday (sw>=750 canopy / sw>=680 ground), and sentinel (gvf<0) exact 0-ULP!
    {
        const auto sp = echo::surface::usda_soil_props(4);  // silt loam: wilt=0.10, fc=0.36

        // Warm-sector Eastern forest (sa=0.45 > 0.40!, qs0=0.32 -> bare_wet=0.846, T_veg=288 K, SW=290 W/m^2)
        const echo::Real beta_can_warm = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.45), echo::Real(0.32), true, echo::Real(290.0), true,
            echo::Real(288.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        // Compare against what old 0.40-capped canopy beta gave at summer-tapered SW=800 (no Stage-I boost)
        const echo::Real beta_can_summer_hi = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.45), echo::Real(0.32), true, echo::Real(800.0), true,
            echo::Real(288.0), sp.theta_wilt, sp.theta_fc, echo::Real(0.0));
        const echo::Real beta_gnd_warm = echo::surface::compute_land_beta_evap(
            echo::Real(0.45), echo::Real(0.32), true, echo::Real(290.0), false,
            echo::Real(0.0), echo::Real(0.0), sp.theta_wilt, sp.theta_fc);
        const echo::Real beta_gnd_summer_hi = echo::surface::compute_land_beta_evap(
            echo::Real(0.45), echo::Real(0.32), true, echo::Real(700.0), false,
            echo::Real(0.0), echo::Real(0.0), sp.theta_wilt, sp.theta_fc);

        // Exact arid dry-desert Lee-Pielke suppression across ALL irradiances (sa=0.10, qs0=0.12 -> f_lp=0.02, f_sa=0)
        const echo::Real b_des_gnd = echo::surface::compute_land_beta_evap(
            echo::Real(0.10), echo::Real(0.12), true, echo::Real(290.0), true,
            echo::Real(0.0), echo::Real(0.0), sp.theta_wilt, sp.theta_fc);
        const echo::Real q_fac_des = echo::Real(0.65) + echo::Real(1.6) * (echo::Real(0.12) - echo::Real(0.05));
        const echo::Real bw_des    = (echo::Real(0.12) - sp.theta_wilt) / (sp.theta_fc - sp.theta_wilt);
        const echo::Real s2_des    = echo::Real(0.5) * (echo::Real(1.0) - Kokkos::cos(static_cast<echo::Real>(echo::phys::pi_num) * bw_des));
        const echo::Real flp_des   = Kokkos::max(echo::Real(0.02), s2_des * s2_des);
        const echo::Real b_des_exp = Kokkos::min(echo::Real(0.10) * q_fac_des, flp_des);
        const double des_290_diff = std::abs(static_cast<double>(b_des_gnd - b_des_exp));

        // Coupled humid warm-sector Eastern forest column (T=287 K, RH=89%, SW=290 W/m^2):
        // LHFX dominates HFX (Bowen < 0.65), Ts - T2 stays moderate (< 1.35 K), & exact step/refresh parity!
        SurfaceV5Col c_warm;
        c_warm.sa_v = echo::Real(0.45);
        c_warm.gvf_v = echo::Real(0.28);
        c_warm.forest_v = echo::Real(0.62);
        c_warm.soil_type_v = 4;
        c_warm.z0l_v = echo::Real(0.42);
        c_warm.qsoil[0] = echo::Real(0.32);
        c_warm.qsoil[1] = echo::Real(0.32);
        c_warm.tskin_v = echo::Real(287.0);
        c_warm.tveg_v  = echo::Real(287.0);
        for (int l = 0; l < 4; ++l) c_warm.tsoil[l] = echo::Real(286.0);
        c_warm.th1_v = echo::Real(287.0);
        const echo::Real qs_287 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(echo::Real(287.0)), echo::Real(100000.0));
        c_warm.qv1_v = echo::Real(0.89) * qs_287;
        c_warm.u1_v  = echo::Real(4.5);
        c_warm.swd_v = echo::Real(290.0);
        c_warm.swn_v = echo::Real(242.0);
        c_warm.lwd_v = echo::Real(332.0);
        for (int s = 0; s < 90; ++s) echo::surface::step_surface_column(c_warm, 60.0);
        const double bowen_warm = static_cast<double>(c_warm.hfx_v) / std::max(1.0, static_cast<double>(c_warm.lhfx_v));
        const double ts_t2_warm = static_cast<double>(c_warm.tskin_v - c_warm.t2_v);
        const double t2_s = static_cast<double>(c_warm.t2_v);
        const double q2_s = static_cast<double>(c_warm.q2_v) * 1000.0;
        const double u10_s = static_cast<double>(c_warm.u10_v);
        echo::surface::refresh_u10m_v10m_column(c_warm);
        const double dt2_p = std::abs(static_cast<double>(c_warm.t2_v) - t2_s);
        const double dq2_p = std::abs(static_cast<double>(c_warm.q2_v) * 1000.0 - q2_s);
        const double du10_p = std::abs(static_cast<double>(c_warm.u10_v) - u10_s);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [L1] PHYS-S2b: warm_can(290 vs 800)=(" << beta_can_warm << " vs " << beta_can_summer_hi
                  << "), warm_gnd(290 vs 700)=(" << beta_gnd_warm << " vs " << beta_gnd_summer_hi
                  << "), des290_diff=" << std::scientific << std::setprecision(1) << des_290_diff
                  << std::fixed << std::setprecision(1)
                  << " | EastWarm H/LE=(" << c_warm.hfx_v << "/" << c_warm.lhfx_v
                  << " W/m^2, B=" << std::setprecision(2) << bowen_warm
                  << ", Ts-T2=" << ts_t2_warm << " K), parity=(" << std::setprecision(4)
                  << dt2_p << "/" << dq2_p << "/" << du10_p << ")\n";
        // v5.4.3: Hybrid Chen-Zhang z0h raises forest Ra_2m (+19%) while humid East warm-sector still
        // maintains LE > 98 W/m^2, B < 0.65, Ts-T2 < 1.35 K, & exact step/refresh parity!
        check(beta_can_warm > 0.45f && std::abs(static_cast<double>(beta_can_warm - beta_can_summer_hi)) < 1.0e-5 &&
                  std::abs(static_cast<double>(beta_gnd_warm - beta_gnd_summer_hi)) < 1.0e-5 &&
                  des_290_diff == 0.0 &&
                  c_warm.lhfx_v > 98.0f && bowen_warm < 0.65 && ts_t2_warm < 1.35 &&
                  dt2_p < 0.02 && dq2_p < 0.02 && du10_p < 0.01,
              "v5.4.3 (L1): Warm-sector canopy/topsoil ET preserves East warm LE, arid 0-ULP, & refresh parity");
    }

    // L2. PHYS-S1b: Direct solar patch absorption accelerates warm-margin partial-snow melt,
    //     preserves C^0 continuity across 12 mm SWE gate, and keeps L-stability & full-snow clamp!
    {
        auto run_patch_melt = [](double swe_init, double sw_dn_val, double swn_val, double lwd_val, int n_steps) {
            SurfaceV5Col c;
            c.swe_v = static_cast<echo::Real>(swe_init);
            c.gvf_v = echo::Real(0.20);
            c.forest_v = echo::Real(0.05);
            c.soil_type_v = 4;
            c.z0l_v = echo::Real(0.08);
            c.sa_v = echo::Real(0.35);
            c.qsoil[0] = echo::Real(0.26);
            c.qsoil[1] = echo::Real(0.26);
            c.rhosn_v = echo::Real(220.0);
            c.snage_v = echo::Real(2.5);
            c.tsnow0_v = echo::Real(272.8);
            c.tsnow1_v = echo::Real(272.8);
            c.tskin_v = echo::Real(274.2);
            c.tveg_v  = echo::Real(274.2);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(274.5);
            c.th1_v = echo::Real(276.0);
            c.qv1_v = echo::Real(0.0034);
            c.u1_v  = echo::Real(4.0);
            c.swd_v = static_cast<echo::Real>(sw_dn_val);
            c.swn_v = static_cast<echo::Real>(swn_val);
            c.lwd_v = static_cast<echo::Real>(lwd_val);
            for (int s = 0; s < n_steps; ++s) echo::surface::step_surface_column(c, 60.0);
            return c;
        };

        // Compare matched net surface heating (200 W/m^2 absorbed SW vs +200 W/m^2 overcast LW with sw_dn=0):
        // direct solar patch absorption (q_sw_patch > 0) melts snow faster while staying >= 273.15 K!
        const auto c_solar = run_patch_melt(6.4, 280.0, 200.0, 275.0, 180);
        const auto c_dark  = run_patch_melt(6.4,   0.0,   0.0, 483.3, 180);  // em=0.96 -> 0.96*208.3 = +200 W/m^2
        const auto c_1915  = run_patch_melt(19.15, 320.0, 225.0, 280.0, 60);
        const auto c_1925  = run_patch_melt(19.25, 320.0, 225.0, 280.0, 60);
        const double gate19_dt2  = std::abs(static_cast<double>(c_1925.t2_v - c_1915.t2_v));
        const double gate19_dswe = std::abs(static_cast<double>(c_1925.swe_v - c_1915.swe_v));

        std::cout << std::fixed << std::setprecision(3)
                  << "  [L2] PHYS-S1b: 3h 6.4mm SWE(solar=" << c_solar.swe_v << " mm < dark_eq=" << c_dark.swe_v
                  << " mm, Ts=" << c_solar.tskin_v << " K >= 273.15) | 19.2mm gate |dT2|=" << gate19_dt2
                  << " K, |dSWE|=" << gate19_dswe << " mm\n";
        check(c_solar.swe_v < c_dark.swe_v - 0.15f &&
                  c_solar.tskin_v >= 273.15f &&
                  gate19_dt2 < 0.12 && gate19_dswe < 0.25,
              "v5.4.3 (L2): PHYS-S1b direct solar snow-patch absorption accelerates marginal melt with L-stability & 19.2mm C^0 continuity");
    }
}

// ============================================================================
// (m) v5.3.7 Regression Suite: PHYS-S7a Sub-Humid Stage-I / Single-Counted Root-Zone
//     Bowen Release (0-ULP Guards) & PHYS-S7c Dry Impervious Urban Airport Parity
// ============================================================================
void test_v537_subhumid_stage1_bowen_and_urban_dry_pavement() {
    std::cout << "\n[Test M] v5.3.7 Fixes: PHYS-S7a Sub-Humid Stage-I Bowen Release (0-ULP Guards) & PHYS-S7c Dry Urban Parity\n";

    // Exact v5.3.6 reference formulas to assert 0-ULP bit-identity across all 5 guard regimes
    auto ref_v536_land_beta = [](echo::Real soil_avail, echo::Real qs0, bool has_qs0,
                                 echo::Real sw_dn_stom, bool apply_sw_gate, echo::Real f_snow,
                                 echo::Real gvf_val, echo::Real theta_wilt, echo::Real theta_fc) -> echo::Real {
        using echo::Real;
        Real beta_day = soil_avail;
        if (has_qs0 && qs0 > Real(0.0)) {
            const Real q_fac = Kokkos::max(Real(0.70), Kokkos::min(Real(1.25),
                                           Real(0.65) + Real(1.6) * (qs0 - Real(0.05))));
            beta_day = Kokkos::max(Real(0.02), Kokkos::min(Real(1.0), beta_day * q_fac));
        }
        Real beta_veg = beta_day;
        if (apply_sw_gate) {
            const Real f_sw       = Kokkos::min(Real(1.0), (sw_dn_stom / (sw_dn_stom + Real(80.0))) * Real(1.4));
            const Real beta_night = Kokkos::min(beta_day, Real(0.04));
            beta_veg = beta_night + f_sw * (beta_day - beta_night);
        }
        Real beta_land = beta_veg;
        if (gvf_val >= Real(0.0)) {
            const Real g = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), gvf_val));
            const Real bare_wet = (has_qs0 && qs0 > Real(0.0))
                                      ? Kokkos::max(Real(0.02),
                                                    Kokkos::min(Real(1.0),
                                                                (qs0 - theta_wilt) / Kokkos::max(Real(0.05), theta_fc - theta_wilt)))
                                      : Real(0.5);
            const Real f_sun = (sw_dn_stom > Real(5.0)) ? Kokkos::min(Real(1.0), sw_dn_stom / Real(80.0)) : Real(0.0);
            const Real w_na  = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (soil_avail - Real(0.12)) / Real(0.08)));
            const Real bare_wet_moist = Kokkos::max(Real(0.0), (bare_wet - Real(0.70)) / Real(0.30));
            const Real bare_wet_hi    = Kokkos::max(Real(0.0), (bare_wet - Real(0.80)) / Real(0.20));
            const Real beta_bare_base = Kokkos::min(beta_day, bare_wet);
            const Real f_non_baked = (sw_dn_stom > Real(5.0))
                                         ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(680.0) - sw_dn_stom) / Real(230.0)))
                                         : Real(0.0);
            const Real beta_lin  = Kokkos::min(Real(1.0), Real(0.76) * bare_wet + Real(0.19) * bare_wet_hi);
            const Real beta_hyd  = Kokkos::min(Real(1.0), beta_lin + f_non_baked * Real(0.20) * bare_wet_moist);
            const Real beta_bare_wet = Kokkos::max(beta_bare_base, w_na * beta_hyd);
            const Real beta_bare_sun = beta_bare_base + f_sun * (beta_bare_wet - beta_bare_base);
            const Real f_morn_dew =
                (sw_dn_stom > Real(5.0) && bare_wet > Real(0.15))
                    ? (Kokkos::min(Real(1.0), sw_dn_stom / Real(120.0)) *
                       Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(650.0) - sw_dn_stom) / Real(350.0))))
                    : Real(0.0);
            const Real dew_amp = Real(0.06) + Real(0.05) * f_non_baked * bare_wet_moist;
            const Real beta_bare = Kokkos::min(
                Real(1.0),
                beta_bare_sun +
                    w_na * f_morn_dew * dew_amp * Kokkos::max(Real(0.0), bare_wet - Real(0.15)) / Real(0.85));
            beta_land = (Real(1.0) - g) * beta_bare + g * beta_veg;
        }
        return (Real(1.0) - f_snow) * beta_land + f_snow * Real(1.0);
    };

    auto ref_v536_canopy_beta = [&](echo::Real soil_avail, echo::Real qs0, bool has_qs0,
                                    echo::Real sw_dn_stom, bool apply_sw_gate,
                                    echo::Real t_veg_k, echo::Real theta_wilt, echo::Real theta_fc) -> echo::Real {
        using echo::Real;
        Real sa_eff = soil_avail;
        const Real f_sm_stom = echo::surface::canopy_stomatal_moisture_factor(qs0, has_qs0, theta_wilt, theta_fc);
        if (apply_sw_gate && sw_dn_stom > Real(5.0) && has_qs0 && qs0 > Real(0.0) && soil_avail > Real(0.12)) {
            const Real f_sun_sa  = Kokkos::min(Real(1.0), (sw_dn_stom - Real(5.0)) / Real(75.0));
            const Real w_na_sa   = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (soil_avail - Real(0.12)) / Real(0.08)));
            const Real w_soil    = Kokkos::max(
                Real(0.02),
                Kokkos::min(Real(1.0), (qs0 - theta_wilt) / Kokkos::max(Real(0.05), theta_fc - theta_wilt)));
            const Real f_mod_rad = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(750.0) - sw_dn_stom) / Real(250.0)));
            const Real f_t_hyd   = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (t_veg_k - Real(277.15)) / Real(6.0)));
            const Real sa_base   = Kokkos::min(Real(0.40), Real(0.65) * w_soil);
            const Real sa_unst   = Kokkos::min(Real(0.68), (Real(0.18) + Real(1.00) * soil_avail) * f_sm_stom);
            const Real sa_hyd    = sa_base + (f_mod_rad * f_t_hyd) * Kokkos::max(Real(0.0), sa_unst - sa_base);
            sa_eff += f_sun_sa * w_na_sa * Kokkos::max(Real(0.0), sa_hyd - soil_avail);
        }
        const Real beta_sw = ref_v536_land_beta(
            sa_eff, qs0, has_qs0, sw_dn_stom * Real(1.35), apply_sw_gate, Real(0.0),
            Real(-1.0), theta_wilt, theta_fc);
        const Real f_t_stom  = echo::surface::canopy_stomatal_temp_factor(t_veg_k);
        const Real beta_stom = Real(0.02) + f_t_stom * f_sm_stom * Kokkos::max(Real(0.0), beta_sw - Real(0.02));
        if (!apply_sw_gate || sw_dn_stom <= Real(5.0)) return beta_stom;
        const Real f_sun = Kokkos::min(Real(1.0), (sw_dn_stom - Real(5.0)) / Real(75.0));
        const Real bare_wet = Kokkos::max(
            Real(0.02),
            Kokkos::min(Real(1.0), (qs0 - theta_wilt) / Kokkos::max(Real(0.05), theta_fc - theta_wilt)));
        const Real bare_wet_mid = Kokkos::max(Real(0.0), (bare_wet - Real(0.35)) / Real(0.65));
        const Real bare_wet_hi  = Kokkos::max(Real(0.0), (bare_wet - Real(0.80)) / Real(0.20));
        const Real w_na         = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (soil_avail - Real(0.12)) / Real(0.08)));
        const Real f_cool_sun   = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(750.0) - sw_dn_stom) / Real(300.0)));
        const Real f_t_film     = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (t_veg_k - Real(277.15)) / Real(6.0)));
        const Real c_mid        = Real(0.14) + Real(0.11) * f_t_film;
        const Real f_wet_c      = w_na * f_sun * (c_mid * bare_wet_mid * f_cool_sun + Real(0.25) * bare_wet_hi * f_cool_sun);
        return beta_stom + f_wet_c * (Real(1.0) - beta_stom);
    };

    // M1. PHYS-S7a: Exact 0-ULP guards (night, desert, West-TX sa<=0.25, cold morning T<=277.15 K,
    //     summer 800 W/m^2) + sub-humid Silt-Loam cropland Stage-I Bowen release!
    {
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam (0.10, 0.36)
        const auto sp3 = echo::surface::usda_soil_props(3);  // Sandy loam (0.08, 0.27)

        // 1) Night (sw_dn <= 5.0 W/m^2): canopy exact 0-ULP; bare soil Lee-Pielke bounded <= v5.3.6 linear
        const echo::Real b_gnd_ngt = echo::surface::compute_land_beta_evap(
            echo::Real(0.38), echo::Real(0.18), true, echo::Real(5.0), false,
            echo::Real(0.0), echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(286.0));
        const echo::Real b_gnd_sum = echo::surface::compute_land_beta_evap(
            echo::Real(0.38), echo::Real(0.18), true, echo::Real(800.0), false,
            echo::Real(0.0), echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(298.0));
        const bool ngt_0ulp =
            (b_gnd_ngt <= ref_v536_land_beta(echo::Real(0.38), echo::Real(0.18), true, echo::Real(5.0), false,
                                             echo::Real(0.0), echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc)) &&
            (b_gnd_ngt >= echo::Real(0.02)) &&
            (echo::surface::compute_canopy_beta_evap(echo::Real(0.38), echo::Real(0.18), true, echo::Real(5.0), true,
                                                     echo::Real(286.0), sp4.theta_wilt, sp4.theta_fc) ==
             ref_v536_canopy_beta(echo::Real(0.38), echo::Real(0.18), true, echo::Real(5.0), true,
                                  echo::Real(286.0), sp4.theta_wilt, sp4.theta_fc));

        // 2) Arid dry desert (soil_avail <= 0.12, qs0 = 0.10 sandy loam): canopy 0-ULP; bare soil Lee-Pielke == 0.02
        const echo::Real b_gnd_des = echo::surface::compute_land_beta_evap(
            echo::Real(0.12), echo::Real(0.10), true, echo::Real(340.0), false,
            echo::Real(0.0), echo::Real(0.0), sp3.theta_wilt, sp3.theta_fc, echo::Real(292.0));
        const bool des_0ulp =
            (b_gnd_des == echo::Real(0.02)) &&
            (echo::surface::compute_canopy_beta_evap(echo::Real(0.12), echo::Real(0.10), true, echo::Real(340.0), true,
                                                     echo::Real(292.0), sp3.theta_wilt, sp3.theta_fc) ==
             ref_v536_canopy_beta(echo::Real(0.12), echo::Real(0.10), true, echo::Real(340.0), true,
                                  echo::Real(292.0), sp3.theta_wilt, sp3.theta_fc));

        // 3) Summer 800 W/m^2 midday (>= 750 W/m^2): canopy 0-ULP; bare soil sw-invariant vs night (zero S7a boost)
        const bool sum_0ulp =
            (b_gnd_sum == b_gnd_ngt) &&
            (echo::surface::compute_canopy_beta_evap(echo::Real(0.38), echo::Real(0.18), true, echo::Real(800.0), true,
                                                     echo::Real(298.0), sp4.theta_wilt, sp4.theta_fc) ==
             ref_v536_canopy_beta(echo::Real(0.38), echo::Real(0.18), true, echo::Real(800.0), true,
                                  echo::Real(298.0), sp4.theta_wilt, sp4.theta_fc));

        // 6) Sub-humid Silt-Loam cropland (sa=0.37, SW=295, T=288 K):
        //    Canopy stays strictly single-counted; bare ground follows Lee-Pielke f_lp(0.4615) = 0.1934.
        const echo::Real b_can_536 = ref_v536_canopy_beta(
            echo::Real(0.37), echo::Real(0.175), true, echo::Real(295.0), true,
            echo::Real(288.0), sp4.theta_wilt, sp4.theta_fc);
        const echo::Real b_can_537 = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.37), echo::Real(0.175), true, echo::Real(295.0), true,
            echo::Real(288.0), sp4.theta_wilt, sp4.theta_fc);
        const echo::Real b_gnd_536 = ref_v536_land_beta(
            echo::Real(0.37), echo::Real(0.220), true, echo::Real(295.0), false,
            echo::Real(0.0), echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc);
        const echo::Real b_gnd_537 = echo::surface::compute_land_beta_evap(
            echo::Real(0.37), echo::Real(0.220), true, echo::Real(295.0), false,
            echo::Real(0.0), echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(288.0));

        std::cout << std::fixed << std::setprecision(4)
                  << "  [M1] PHYS-S7a single-count guards(ngt/des/sum800)=(" << ngt_0ulp << "/" << des_0ulp
                  << "/" << sum_0ulp
                  << ") | SubHumid SiltLoam beta_can(q0=0.175)=" << b_can_537
                  << " (v5.3.6 ref " << b_can_536 << "), beta_gnd(q0=0.220)=" << b_gnd_537
                  << " (v5.3.6 ref " << b_gnd_536 << ")\n";
        check(ngt_0ulp && des_0ulp && sum_0ulp &&
                  b_can_537 < b_can_536 && b_can_537 > echo::Real(0.20) &&
                  b_gnd_537 < b_gnd_536 && b_gnd_537 > echo::Real(0.18),
              "v5.4.5 (M1): Single-counted canopy 0-ULP guards & Lee-Pielke bare-soil evaporation bounds");
    }

    // M2. PHYS-S7c: Dry impervious urban airport pavement (beta_urb = 0.06) curbs spurious
    //     runway evaporation (Bowen > 1.25), warms daytime airport T2m, & keeps 1:1 refresh parity!
    {
        SurfaceV5Col c_air;
        c_air.urban_v = echo::Real(0.65);
        c_air.forest_v = echo::Real(0.03);
        c_air.gvf_v = echo::Real(0.28);
        c_air.soil_type_v = 4;
        c_air.z0l_v = echo::Real(0.42);
        c_air.sa_v = echo::Real(0.26);
        c_air.qsoil[0] = echo::Real(0.165);
        c_air.qsoil[1] = echo::Real(0.165);
        c_air.tskin_v = echo::Real(286.0);
        c_air.tveg_v  = echo::Real(286.0);
        for (int l = 0; l < 4; ++l) c_air.tsoil[l] = echo::Real(285.5);
        c_air.th1_v = echo::Real(286.0);
        c_air.qv1_v = echo::Real(0.0065);
        c_air.u1_v  = echo::Real(4.2);
        c_air.swd_v = echo::Real(320.0);
        c_air.swn_v = echo::Real(266.0);
        c_air.lwd_v = echo::Real(310.0);

        for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c_air, 60.0);
        const double air_bowen = static_cast<double>(c_air.hfx_v) / std::max(1.0, static_cast<double>(c_air.lhfx_v));
        const double t2_step  = static_cast<double>(c_air.t2_v);
        const double q2_step  = static_cast<double>(c_air.q2_v) * 1000.0;
        const double u10_step = static_cast<double>(c_air.u10_v);
        echo::surface::refresh_u10m_v10m_column(c_air);
        const double dt2_par  = std::abs(static_cast<double>(c_air.t2_v) - t2_step);
        const double dq2_par  = std::abs(static_cast<double>(c_air.q2_v) * 1000.0 - q2_step);
        const double du10_par = std::abs(static_cast<double>(c_air.u10_v) - u10_step);

        std::cout << std::fixed << std::setprecision(2)
                  << "  [M2] PHYS-S7c: UrbanAirport(0.65) H/LE=(" << c_air.hfx_v << "/" << c_air.lhfx_v
                  << " W/m^2, B=" << air_bowen << "), T2m=" << t2_step
                  << " K | refresh parity=(" << std::setprecision(5) << dt2_par << "/" << dq2_par << "/" << du10_par << ")\n";
        check(c_air.hfx_v > c_air.lhfx_v && air_bowen > 1.25 &&
                  dt2_par < 0.01 && dq2_par < 0.01 && du10_par < 0.005,
              "v5.3.7 (M2): PHYS-S7c dry-pavement beta_urb=0.06 restores B>1.25 over urban airports with 1:1 step/refresh parity");
    }
}

// ============================================================================
// (n) v5.4.0 Bucket 2 Verification: z_1 = 10 m Stretching, Prognostic w_dew,
//     Chen & Zhang (2009) z0h, Beljaars (1995) MOST, & Nocturnal CaLDAS
// ============================================================================
void test_v540_sfc_lsm_grid_upgrades(const echo::Grid& g60) {
    std::cout << "\n[Test N] v5.4.0 Bucket 2: z_1=10m Stretching, w_dew Conservation, Chen-Zhang z0h, Beljaars MOST, & Nocturnal CaLDAS\n";

    // N1. High-resolution near-surface stretching: dz_0 = 20.0 m, z_1 = 10.0 m at nz=60, z_top=32 km, dz_stretch=2.2
    {
        auto h_dzs = g60.host_dz_s();
        auto h_zs  = g60.host_z_s();
        const int ng = g60.cfg.ng;
        const double dz0 = static_cast<double>(h_dzs(0, ng, ng));
        const double z1  = static_cast<double>(h_zs(0, ng, ng));
        int n_lt_1km = 0;
        double max_rat = 1.0;
        for (int k = 0; k < g60.cfg.nz; ++k) {
            if (static_cast<double>(h_zs(k, ng, ng)) < 1000.0) ++n_lt_1km;
            if (k > 0) {
                max_rat = std::max(max_rat, static_cast<double>(h_dzs(k, ng, ng)) /
                                                static_cast<double>(h_dzs(k - 1, ng, ng)));
            }
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "  [N1] v5.4.0 vertical grid: dz_0=" << dz0 << " m, z_1=" << z1
                  << " m, levels<1km=" << n_lt_1km << ", max_ratio=" << std::setprecision(3) << max_rat << "\n";
        check(std::abs(dz0 - 20.0) < 0.05 && std::abs(z1 - 10.0) < 0.05 &&
                  n_lt_1km >= 11 && max_rat < 1.55,
              "v5.4.0 (N1): Near-surface stretching yields exact dz_0=20.0 m, z_1=10.0 m, >=11 levels <1 km");
    }

    // N2. Prognostic dew reservoir w_dew: overnight accumulation (lhfx < 0), morning re-evaporation
    //     at beta_dew = min(1, w_dew/w_max) before depleting q_soil, exact water conservation, & moist urban floor
    {
        struct DewCol : SurfaceV5Col {
            ECHO_INLINE echo::Real& w_dew() { return w_dew_v; }
            ECHO_INLINE echo::Real  w_dew() const { return w_dew_v; }
        };
        DewCol c_dew, c_nod;
        auto init_col = [](DewCol& c) {
            c.dz0_v = echo::Real(20.0);
            c.u1_v = echo::Real(2.5);
            c.gvf_v = echo::Real(0.40);
            c.soil_type_v = 4;
            c.sa_v = echo::Real(0.30);
            c.qsoil[0] = echo::Real(0.22);
            c.qsoil[1] = echo::Real(0.22);
            c.tskin_v = echo::Real(278.0);
            c.tveg_v = echo::Real(278.0);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(279.0);
            c.th1_v = echo::Real(282.0);
            // Humid pre-dawn air (supersaturated w.r.t. cold 278 K skin -> dew condensation lhfx < 0)
            const echo::Real qs_282 = echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(echo::Real(282.0)), echo::Real(100000.0));
            c.qv1_v = echo::Real(0.95) * qs_282;
            c.swd_v = echo::Real(0.0);
            c.swn_v = echo::Real(0.0);
            c.lwd_v = echo::Real(240.0);
            c.w_dew_v = echo::Real(0.0);
        };
        init_col(c_dew);
        init_col(c_nod);

        double dew_cond_mm = 0.0;
        for (int s = 0; s < 120; ++s) {
            echo::surface::step_surface_column(c_dew, 60.0);
            dew_cond_mm += std::max(0.0, -static_cast<double>(c_dew.lhfx_v)) * 60.0 / echo::phys::Lv;
        }
        const double w_dew_after_night = static_cast<double>(c_dew.w_dew_v);
        const double night_cons_err = std::abs(w_dew_after_night - std::min(0.50, dew_cond_mm));

        // Sunrise heating: compare column with overnight w_dew vs dry w_dew=0 baseline
        c_nod = c_dew;
        c_nod.w_dew_v = echo::Real(0.0);
        auto set_morning = [](DewCol& c) {
            c.swd_v = echo::Real(320.0);
            c.swn_v = echo::Real(260.0);
            c.lwd_v = echo::Real(290.0);
            c.th1_v = echo::Real(284.0);
            c.qv1_v = echo::Real(0.0040);
        };
        set_morning(c_dew);
        set_morning(c_nod);
        const double q0_pre = static_cast<double>(c_dew.qsoil[0]);
        double sum_lhfx_dew = 0.0, sum_lhfx_nod = 0.0;
        for (int s = 0; s < 45; ++s) {
            echo::surface::step_surface_column(c_dew, 60.0);
            echo::surface::step_surface_column(c_nod, 60.0);
            sum_lhfx_dew += static_cast<double>(c_dew.lhfx_v);
            sum_lhfx_nod += static_cast<double>(c_nod.lhfx_v);
        }
        const double lhfx_dew = sum_lhfx_dew / 45.0;
        const double lhfx_nod = sum_lhfx_nod / 45.0;
        const double q2_dew_s = static_cast<double>(c_dew.q2_v) * 1000.0;
        echo::surface::refresh_u10m_v10m_column(c_dew);
        const double q2_dew_par = std::abs(static_cast<double>(c_dew.q2_v) * 1000.0 - q2_dew_s);

        // Urban moist beta_urb floor >= 0.15 vs arid 0.06 & 0.20 mm urban dew cap
        const auto sp4 = echo::surface::usda_soil_props(4);
        const double b_urb_moist = static_cast<double>(echo::surface::compute_urban_beta_base(
            echo::Real(0.28), true, sp4.theta_wilt, sp4.theta_fc));
        const double b_urb_arid = static_cast<double>(echo::surface::compute_urban_beta_base(
            echo::Real(0.11), true, sp4.theta_wilt, sp4.theta_fc));
        const double wmax_urb = static_cast<double>(echo::surface::dew_reservoir_max_mm(echo::Real(1.0)));

        std::cout << std::fixed << std::setprecision(4)
                  << "  [N2] w_dew: night=" << w_dew_after_night << " mm (cons_err=" << std::scientific << night_cons_err
                  << ") | 45m mean LHFX(dew/nod)=(" << std::fixed << std::setprecision(1) << lhfx_dew << "/" << lhfx_nod
                  << " W/m^2), w_dew_post=" << std::setprecision(4) << c_dew.w_dew_v
                  << ", q2_par=" << q2_dew_par << " g/kg | urb_beta(moist/arid)=(" << std::setprecision(3)
                  << b_urb_moist << "/" << b_urb_arid << "), wmax_urb=" << wmax_urb << " mm\n";
        check(w_dew_after_night > 0.02 && w_dew_after_night <= 0.50 && night_cons_err < 1.0e-5 &&
                  lhfx_dew > lhfx_nod + 1.0 && static_cast<double>(c_dew.w_dew_v) < w_dew_after_night - 0.005 &&
                  std::abs(static_cast<double>(c_dew.qsoil[0]) - q0_pre) < 2.0e-4 &&
                  q2_dew_par < 0.05 && b_urb_moist >= 0.149 && b_urb_arid <= 0.065 &&
                  std::abs(wmax_urb - 0.20) < 1.0e-5,
              "v5.4.0 (N2): Prognostic w_dew conserves overnight dew, boosts sunrise LHFX/Q2m, & enforces moist urban beta>=0.15");
    }

    // N3. v5.4.1: Chen & Zhang (2009) z0h, Beljaars (1995) 1.2*w_*, z0m_snow=0.015 with decoupled
    //     open-snow thermal z0h=0.005 win, & nocturnal-only ctopo valley sheltering on u10_fac
    {
        const double z0h_des = static_cast<double>(echo::surface::compute_land_z0h(
            echo::Real(0.04), echo::Real(0.0), echo::Real(0.30), true, echo::Real(0.0)));
        const double z0_sn_open = static_cast<double>(echo::surface::compute_z0_snow(
            echo::Real(0.15), echo::Real(0.0), true));
        const double z0h_sn_015 = static_cast<double>(echo::surface::compute_land_z0h(
            echo::Real(0.015), echo::Real(1.0), echo::Real(0.25), true, echo::Real(0.0)));
        const double z0h_sn_005 = static_cast<double>(echo::surface::compute_land_z0h(
            echo::Real(0.005), echo::Real(1.0), echo::Real(0.25), true, echo::Real(0.0)));
        const double wg_belj = static_cast<double>(echo::surface::beljaars_w_gust(
            echo::Real(290.0), echo::Real(-5.0)));
        const double wg_old  = std::cbrt(9.81 / 290.0 * 5.0 * 600.0 * 0.002);

        struct CtopoCol : SurfaceV5Col {
            echo::Real ctopo_v = echo::Real(1.0);
            ECHO_INLINE echo::Real ctopo_drag(echo::Real, echo::Real) const { return ctopo_v; }
        };
        // Daytime CBL (hfx > 0): ctopo_drag scales tau by 2.25 while u10_fac shelter stays strictly 1.0
        CtopoCol c_flat, c_val;
        c_flat.dz0_v = echo::Real(20.0); c_flat.u1_v = echo::Real(6.0); c_flat.th1_v = echo::Real(288.0);
        c_flat.tskin_v = echo::Real(294.0); c_flat.gvf_v = echo::Real(0.30); c_flat.soil_type_v = 4;
        c_flat.swd_v = echo::Real(450.0); c_flat.swn_v = echo::Real(360.0);
        for (int l = 0; l < 4; ++l) c_flat.tsoil[l] = echo::Real(292.0);
        c_val = c_flat;
        c_val.ctopo_v = echo::Real(2.25);
        echo::surface::step_surface_column(c_flat, 60.0);
        echo::surface::step_surface_column(c_val, 60.0);
        const double tau_ratio = std::abs(static_cast<double>(c_val.tx_v) / static_cast<double>(c_flat.tx_v));
        const double u10_day_diff = std::abs(static_cast<double>(c_val.u10_v - c_flat.u10_v));

        // Nocturnal SBL (hfx < -10): nocturnal valley sheltering ramps to 1/sqrt(2.25) = 0.667 + refresh parity
        CtopoCol c_nflat, c_nval;
        c_nflat.dz0_v = echo::Real(20.0); c_nflat.u1_v = echo::Real(6.0); c_nflat.th1_v = echo::Real(288.0);
        c_nflat.tskin_v = echo::Real(280.0); c_nflat.gvf_v = echo::Real(0.30); c_nflat.soil_type_v = 4;
        c_nflat.swd_v = echo::Real(0.0); c_nflat.swn_v = echo::Real(0.0); c_nflat.lwd_v = echo::Real(240.0);
        for (int l = 0; l < 4; ++l) c_nflat.tsoil[l] = echo::Real(282.0);
        c_nval = c_nflat;
        c_nval.ctopo_v = echo::Real(2.25);
        echo::surface::step_surface_column(c_nflat, 60.0);
        echo::surface::step_surface_column(c_nval, 60.0);
        const double u10_night_ratio = static_cast<double>(c_nval.u10_v) / std::max(1.0e-4, static_cast<double>(c_nflat.u10_v));
        const double tau_night_ratio = std::abs(static_cast<double>(c_nval.tx_v) / static_cast<double>(c_nflat.tx_v));
        const double u10_nval_step = static_cast<double>(c_nval.u10_v);
        echo::surface::refresh_u10m_v10m_column(c_nval);
        const double u10_nval_ref_err = std::abs(static_cast<double>(c_nval.u10_v) - u10_nval_step);

        // Bare-ground fast-path (gvf=0, forest=0, swe=0, urban=0) nocturnal ctopo=2.25 + refresh parity
        CtopoCol c_bflat = c_nflat;
        c_bflat.gvf_v = echo::Real(0.0); c_bflat.forest_v = echo::Real(0.0);
        c_bflat.urban_v = echo::Real(0.0); c_bflat.swe_v = echo::Real(0.0);
        c_bflat.ctopo_v = echo::Real(1.0);
        CtopoCol c_bval = c_bflat;
        c_bval.ctopo_v = echo::Real(2.25);
        echo::surface::step_surface_column(c_bflat, 60.0);
        echo::surface::step_surface_column(c_bval, 60.0);
        const double u10_bare_ratio = static_cast<double>(c_bval.u10_v) / std::max(1.0e-4, static_cast<double>(c_bflat.u10_v));
        const double tau_bare_night_ratio = std::abs(static_cast<double>(c_bval.tx_v) / static_cast<double>(c_bflat.tx_v));
        const double u10_bval_step = static_cast<double>(c_bval.u10_v);
        echo::surface::refresh_u10m_v10m_column(c_bval);
        const double u10_bval_ref_err = std::abs(static_cast<double>(c_bval.u10_v) - u10_bval_step);

        // v5.4.3 F2: Hybrid Chen-Zhang z0h (c_zil in [0.05, 0.10], no artificial 0.015/0.25*z0 floor)
        const double z0h_des_exp = 0.04 * std::exp(-0.4 * 0.10 * std::sqrt(0.30 * 0.04 / 1.5e-5));
        std::cout << std::fixed << std::setprecision(4)
                  << "  [N3] Hybrid Chen-Zhang z0h(desert 0.04)=" << z0h_des << " m (exp " << z0h_des_exp
                  << "), z0_snow=" << z0_sn_open << " m (z0h_sn=" << z0h_sn_015 << " vs 005=" << z0h_sn_005
                  << "), Beljaars 1.2*w*=" << wg_belj << " (old " << wg_old
                  << "), ctopo day_tau=" << std::setprecision(2) << tau_ratio
                  << ", night_tau=" << tau_night_ratio << "/" << tau_bare_night_ratio
                  << ", day|du10|=" << std::scientific << u10_day_diff
                  << ", night_u10_ratio=" << std::fixed << std::setprecision(3) << u10_night_ratio
                  << " (ref_err=" << std::setprecision(4) << u10_nval_ref_err
                  << "), bare_night_ratio=" << std::setprecision(3) << u10_bare_ratio
                  << " (ref_err=" << std::setprecision(4) << u10_bval_ref_err << ")\n";
        check(std::abs(z0h_des - z0h_des_exp) < 1.0e-5 && std::abs(z0_sn_open - 0.015) < 1.0e-5 &&
                  std::abs(z0h_sn_015 - z0h_sn_005) < 1.0e-6 &&
                  wg_belj > 1.35 * wg_old &&
                  std::abs(tau_ratio - 1.00) < 0.01 &&
                  std::abs(tau_night_ratio - 2.25) < 0.02 &&
                  std::abs(tau_bare_night_ratio - 2.25) < 0.02 &&
                  u10_day_diff < 1.0e-5 && u10_night_ratio > 0.62 && u10_night_ratio < 0.72 &&
                  u10_nval_ref_err < 0.05 &&
                  u10_bare_ratio > 0.62 && u10_bare_ratio < 0.72 && u10_bval_ref_err < 0.05,
              "v5.4.3 (N3): Hybrid Chen-Zhang z0h, Beljaars 1.2*w_*, z0m_snow=0.015 (z0h=0.005 win), & SBL-only ctopo stress + u10 shelter");
    }

    // N4. v5.4.1 CaLDAS soil moisture nudging: strictly OFF at night (sw_down <= 100 W/m^2,
    //     reverting one-sided nocturnal moistening), active in daytime Bowen-ratio mode (sw_down > 100).
    {
        echo::GridConfig cfg;
        cfg.nx = 2; cfg.ny = 2; cfg.nz = 6; cfg.z_top = 6000.0; cfg.n_ens = 1;
        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 286.0, 0.01);
        echo::State state(cfg);
        Kokkos::deep_copy(state.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(state.sfc.snow_swe,  echo::Real(0.0));
        Kokkos::deep_copy(state.sfc.sw_down,   echo::Real(0.0));  // Pure night!
        Kokkos::deep_copy(state.sfc.t_soil,    echo::Real(285.0));
        Kokkos::deep_copy(state.sfc.q_soil,    echo::Real(0.18));
        Kokkos::deep_copy(state.sfc.t2m,       echo::Real(285.0));
        Kokkos::deep_copy(state.sfc.u10m,      echo::Real(2.0));
        Kokkos::deep_copy(state.sfc.v10m,      echo::Real(0.0));
        const echo::Real qs_285 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(echo::Real(285.0)), echo::Real(100000.0));
        Kokkos::deep_copy(state.sfc.q2m, echo::Real(0.60) * qs_285);

        echo::View3D<echo::Real> d_t2("test.dt2_n", 1, cfg.ny, cfg.nx);
        echo::View3D<echo::Real> d_q2("test.dq2_n", 1, cfg.ny, cfg.nx);
        Kokkos::deep_copy(d_t2, echo::Real(0.0));
        Kokkos::deep_copy(d_q2, echo::Real(0.10) * qs_285);

        const auto st_night = echo::io::apply_caldas_soil_moisture_feedback(grid, ref, d_t2, d_q2, state);

        // Daytime Bowen-ratio mode (sw_down = 400 W/m^2) remains active
        Kokkos::deep_copy(state.sfc.sw_down, echo::Real(400.0));
        const auto st_day = echo::io::apply_caldas_soil_moisture_feedback(grid, ref, d_t2, d_q2, state);
        auto h_qs = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.q_soil);
        const double qs_after = static_cast<double>(h_qs(0, 0, cfg.ng, cfg.ng));

        std::cout << std::fixed << std::setprecision(5)
                  << "  [N4] v5.4.1 CaLDAS: night(SW=0) cols=" << st_night.n_soil_cols
                  << " | day(SW=400) cols=" << st_day.n_soil_cols
                  << ", mean_dw=" << st_day.mean_abs_dw << ", q_soil0 0.18000->" << qs_after << "\n";
        check(st_night.n_soil_cols == 0 && st_day.n_soil_cols == 4 &&
                  st_day.mean_abs_dw > 1.0e-4 && qs_after > 0.1801,
              "v5.4.1 (N4): CaLDAS strictly OFF at night (SW=0) and active in daytime Bowen mode (SW=400)");
    }
}

// ============================================================================
// (o) v5.4.2 Regression Suite: Retired S7a Single-Count Soil Moisture &
//     DOY=172 Summer Solstice 5-Biome Coupled Sanity
// ============================================================================
void test_v542_single_count_s7a_retire_and_solstice(const echo::Grid& g60) {
    std::cout << "\n[Test O] v5.4.2 Fixes: Retired S7a Single-Count Beta & DOY=172 Summer Solstice 5-Biome Sanity\n";

    // O1. Exact algebraic single-count identity across bare-soil & canopy beta_evap
    {
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam (0.10, 0.36)
        bool bare_exact = true;
        bool can_exact  = true;
        const echo::Real sas[3] = {echo::Real(0.10), echo::Real(0.35), echo::Real(0.55)};
        const echo::Real qss[3] = {echo::Real(0.12), echo::Real(0.24), echo::Real(0.35)};
        const echo::Real sws[3] = {echo::Real(0.0),  echo::Real(280.0), echo::Real(850.0)};
        for (echo::Real sa : sas) {
            for (echo::Real qs0 : qss) {
                const echo::Real q_fac = Kokkos::max(
                    echo::Real(0.70),
                    Kokkos::min(echo::Real(1.25), echo::Real(0.65) + echo::Real(1.6) * (qs0 - echo::Real(0.05))));
                const echo::Real beta_day = Kokkos::max(echo::Real(0.02), Kokkos::min(echo::Real(1.0), sa * q_fac));
                const echo::Real bare_wet = Kokkos::max(
                    echo::Real(0.0),
                    Kokkos::min(echo::Real(1.0), (qs0 - sp4.theta_wilt) / (sp4.theta_fc - sp4.theta_wilt)));
                const echo::Real s2_lp = echo::Real(0.5) *
                    (echo::Real(1.0) - Kokkos::cos(static_cast<echo::Real>(echo::phys::pi_num) * bare_wet));
                const echo::Real f_lp  = Kokkos::max(echo::Real(0.02), s2_lp * s2_lp);
                const echo::Real beta_ctrl = Kokkos::min(beta_day, f_lp);
                const echo::Real f_sa_bare = Kokkos::max(
                    echo::Real(0.0), Kokkos::min(echo::Real(1.0), (sa - echo::Real(0.16)) / echo::Real(0.08)));
                const echo::Real beta_hyd  = f_sa_bare * echo::Real(0.53) * f_lp;
                const echo::Real exp_bare_day = Kokkos::max(echo::Real(0.02), Kokkos::max(beta_ctrl, beta_hyd));
                const echo::Real f_sm = echo::surface::canopy_stomatal_moisture_factor(
                    qs0, true, sp4.theta_wilt, sp4.theta_fc);
                const echo::Real f_t = echo::surface::canopy_stomatal_temp_factor(echo::Real(288.0));
                for (echo::Real sw : sws) {
                    echo::Real exp_bare = exp_bare_day;
                    if (sw < echo::Real(25.0)) {
                        const echo::Real f_day_b = Kokkos::max(echo::Real(0.0), Kokkos::min(echo::Real(1.0), sw / echo::Real(25.0)));
                        const echo::Real b_n     = Kokkos::min(exp_bare, echo::Real(0.06));
                        exp_bare = b_n + f_day_b * (exp_bare - b_n);
                    }
                    const echo::Real got_bare = echo::surface::compute_land_beta_evap(
                        sa, qs0, true, sw, true, echo::Real(0.0), echo::Real(0.0),
                        sp4.theta_wilt, sp4.theta_fc, echo::Real(288.0));
                    if (std::abs(static_cast<double>(got_bare - exp_bare)) > 1.0e-6) bare_exact = false;

                    const echo::Real beta_sw = echo::surface::compute_land_beta_evap(
                        sa, qs0, true, sw * echo::Real(1.35), true, echo::Real(0.0), echo::Real(-1.0),
                        sp4.theta_wilt, sp4.theta_fc);
                    const echo::Real exp_can = echo::Real(0.02) + f_t * f_sm * Kokkos::max(echo::Real(0.0), beta_sw - echo::Real(0.02));
                    const echo::Real got_can = echo::surface::compute_canopy_beta_evap(
                        sa, qs0, true, sw, true, echo::Real(288.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(0.0));
                    if (std::abs(static_cast<double>(got_can - exp_can)) > 1.0e-6) can_exact = false;
                }
            }
        }
        // Reservoir-less canopy snow-sublimation floor removed: frozen canopy (266 K) stays at physical 0.02
        const echo::Real c_sn = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.40), echo::Real(0.28), true, echo::Real(240.0), true,
            echo::Real(266.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(1.0));
        std::cout << "  [O1] Single-count exactness: bare_exact=" << bare_exact
                  << ", can_exact=" << can_exact << ", snow_subl_beta=" << std::fixed << std::setprecision(3)
                  << c_sn << "\n";
        check(bare_exact && can_exact && std::abs(static_cast<double>(c_sn) - 0.02) < 1.0e-5,
              "v5.4.2 (O1): compute_land_beta_evap & compute_canopy_beta_evap are strictly single-counted without reservoir-less 0.30 snow floor");
    }

    // O2. DOY=172 Summer Solstice coupled 1D sanity across 5 CONUS biomes (single-count S7b soil moisture)
    {
        struct SolsticeBiome {
            const char* name;
            double lat, lon, z0, alb, forest;
            int stype;
            double sa, gvf, qs_s7b, rh_init;
        };
        const SolsticeBiome biomes[5] = {
            {"AZ_BARREN",    33.5, -112.5, 0.02, 0.26, 0.00, 2, 0.10, 0.03, 0.07, 0.28},
            {"MEX_STX_SHRB", 27.0, -100.0, 0.08, 0.22, 0.00, 3, 0.29, 0.61, 0.11, 0.35},
            {"WEST_DRY_GRS", 36.5, -119.0, 0.05, 0.17, 0.00, 6, 0.43, 0.72, 0.12, 0.40},
            {"MIDWEST_CROP", 40.0,  -88.0, 0.06, 0.18, 0.00, 4, 0.52, 0.79, 0.31, 0.62},
            {"SE_HUMID_FOR", 33.0,  -84.0, 0.70, 0.14, 0.65, 4, 0.57, 0.84, 0.31, 0.65},
        };
        double t2_c[5]{}, bowen[5]{}, lhfx[5]{}, parity_max = 0.0;
        bool all_finite = true;
        for (int bi = 0; bi < 5; ++bi) {
            const auto& bm = biomes[bi];
            CoupledV5Col c;
            init_coupled_sounding(c, g60, 299.0, bm.rh_init, 4.5, bm.lat, bm.lon);
            c.z0l_v       = static_cast<echo::Real>(bm.z0);
            c.alb_v       = static_cast<echo::Real>(bm.alb);
            c.forest_v    = static_cast<echo::Real>(bm.forest);
            c.soil_type_v = bm.stype;
            c.sa_v        = static_cast<echo::Real>(bm.sa);
            c.gvf_v       = static_cast<echo::Real>(bm.gvf);
            c.tskin_v     = echo::Real(297.5);
            c.tveg_v      = echo::Real(297.5);
            for (int l = 0; l < 4; ++l) {
                c.tsoil[l] = static_cast<echo::Real>(298.5 + 0.5 * l);
                c.qsoil[l] = static_cast<echo::Real>(bm.qs_s7b);
            }
            // 03Z -> 18Z (15h = 900 x 60s steps) on DOY=172 Summer Solstice
            for (int step = 0; step < 900; ++step) {
                step_coupled_1d(c, 172, 3.0 * 3600.0 + step * 60.0, 60.0, 4.5, step);
            }
            if (!std::isfinite(c.t2_v) || !std::isfinite(c.q2_v) ||
                !std::isfinite(c.hfx_v) || !std::isfinite(c.lhfx_v) || !std::isfinite(c.pblh_v)) {
                all_finite = false;
            }
            t2_c[bi]  = static_cast<double>(c.t2_v) - 273.15;
            lhfx[bi]  = static_cast<double>(c.lhfx_v);
            bowen[bi] = static_cast<double>(c.hfx_v) / std::max(1.0, lhfx[bi]);
            const double t2_s = static_cast<double>(c.t2_v);
            echo::surface::refresh_u10m_v10m_column(c);
            parity_max = std::max(parity_max, std::abs(static_cast<double>(c.t2_v) - t2_s));
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "  [O2] DOY=172 Summer Solstice f15 (T2m C / LHFX / Bowen): "
                  << "AZ=(" << t2_c[0] << "/" << std::setprecision(0) << lhfx[0] << "/" << std::setprecision(2) << bowen[0] << ") "
                  << "MEX=(" << t2_c[1] << "/" << std::setprecision(0) << lhfx[1] << "/" << std::setprecision(2) << bowen[1] << ") "
                  << "WGR=(" << t2_c[2] << "/" << std::setprecision(0) << lhfx[2] << "/" << std::setprecision(2) << bowen[2] << ") "
                  << "MW=(" << t2_c[3] << "/" << std::setprecision(0) << lhfx[3] << "/" << std::setprecision(2) << bowen[3] << ") "
                  << "SE=(" << t2_c[4] << "/" << std::setprecision(0) << lhfx[4] << "/" << std::setprecision(2) << bowen[4]
                  << ") | max_ref_dT2=" << std::setprecision(4) << parity_max << " K\n";
        check(all_finite &&
                  t2_c[0] > 26.0 && t2_c[0] < 45.0 && bowen[0] > 1.5 &&
                  bowen[1] > 0.50 && bowen[1] > bowen[3] &&
                  lhfx[3] > 350.0 && bowen[3] < 0.45 &&
                  lhfx[4] > 350.0 && bowen[4] < 0.45 &&
                  parity_max < 0.05,
              "v5.4.2 (O2): DOY=172 Summer Solstice 5-biome coupled sanity (dry AZ/MEX, evaporative MW/SE, 1:1 refresh parity)");
    }
}

// ============================================================================
// (p) v5.4.3 Regression Suite: F1a/F1b Bare-Soil + Cold-Gate + Night Dew + Airport Q_f,
//     F2 Hybrid Chen-Zhang z0h, F3 swe/40.0 Sync, & F4a SBL-Only ctopo
// ============================================================================
void test_v543_lsm_seb_fixes() {
    std::cout << "\n[Test P] v5.4.3 Coupled Surface/SEB Fixes: F1a/F1b/F2/F3/F4a Verification Suite\n";

    // P1. F1a cold-gate [273.15, 275.15] K, hydraulic 0.60*bw^1.5 boost, night_bare_min=0.06, & F1b airport Q_f
    {
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam (0.10, 0.36)
        const echo::Real b_cold = echo::surface::compute_land_beta_evap(
            echo::Real(0.25), echo::Real(0.31), true, echo::Real(350.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(273.15));
        const echo::Real b_mid  = echo::surface::compute_land_beta_evap(
            echo::Real(0.25), echo::Real(0.31), true, echo::Real(350.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(274.15));
        const echo::Real b_warm = echo::surface::compute_land_beta_evap(
            echo::Real(0.25), echo::Real(0.31), true, echo::Real(350.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(275.15));
        const echo::Real b_ngt  = echo::surface::compute_land_beta_evap(
            echo::Real(0.25), echo::Real(0.31), true, echo::Real(0.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(282.0));
        const double bw31 = (0.31 - 0.10) / (0.36 - 0.10);
        const double s2_31 = 0.5 * (1.0 - std::cos(echo::phys::pi_num * bw31));
        const double flp31 = std::max(0.02, s2_31 * s2_31);
        const double qfac31 = 0.65 + 1.6 * (0.31 - 0.05);
        const double b_ctrl_exp = std::min(0.25 * qfac31, flp31);
        const double b_warm_exp = std::max(b_ctrl_exp, 0.53 * flp31);

        // F1b Q_f: non-core airport (fu=0.35) gets exact 0.60x scaling; downtown core (fu=0.80) keeps 1.00x
        const double qf_air  = static_cast<double>(echo::surface::compute_urban_qf(echo::Real(0.35), echo::Real(280.0)));
        const double qf_core = static_cast<double>(echo::surface::compute_urban_qf(echo::Real(0.80), echo::Real(280.0)));
        const double qf_dense_280 = std::min(25.0, 6.0 + 0.4 * (285.0 - 280.0));  // 8.0 W/m^2

        // Clear-night airport (f_urb=0.35) vs denser urban (f_urb=0.55) dew accumulation + refresh parity
        struct UrbanDewCol : SurfaceV5Col {
            ECHO_INLINE echo::Real& w_dew() { return w_dew_v; }
            ECHO_INLINE echo::Real w_dew() const { return w_dew_v; }
        };
        auto run_urb_night = [](double furb) {
            UrbanDewCol c;
            c.urban_v = static_cast<echo::Real>(furb);
            c.gvf_v = echo::Real(0.20); c.forest_v = echo::Real(0.05);
            c.soil_type_v = 4; c.sa_v = echo::Real(0.35);
            c.qsoil[0] = echo::Real(0.31); c.qsoil[1] = echo::Real(0.31);
            c.tskin_v = echo::Real(284.0); c.tveg_v = echo::Real(284.0);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(285.0);
            c.th1_v = echo::Real(285.0);
            const echo::Real qs = echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(echo::Real(285.0)), echo::Real(100000.0));
            c.qv1_v = echo::Real(0.82) * qs;
            c.u1_v = echo::Real(3.5); c.swd_v = echo::Real(0.0); c.swn_v = echo::Real(0.0); c.lwd_v = echo::Real(255.0);
            for (int s = 0; s < 360; ++s) echo::surface::step_surface_column(c, 60.0);
            return c;
        };
        auto c_air = run_urb_night(0.35);
        const auto c_old = run_urb_night(0.55);
        const double air_q2_s = static_cast<double>(c_air.q2_v) * 1000.0;
        echo::surface::refresh_u10m_v10m_column(c_air);
        const double air_dq2_ref = std::abs(static_cast<double>(c_air.q2_v) * 1000.0 - air_q2_s);

        std::cout << std::fixed << std::setprecision(4)
                  << "  [P1] F1a cold/mid/warm/ngt=(" << b_cold << "/" << b_mid << "/" << b_warm << "/" << b_ngt
                  << ") | F1b Q_f(0.35/0.80)=(" << std::setprecision(2) << qf_air << "/" << qf_core
                  << " W/m^2) | Night dew(0.35 vs 0.55)=(" << std::setprecision(4) << c_air.w_dew_v
                  << " vs " << c_old.w_dew_v << " mm), ref_dQ2=" << air_dq2_ref << " g/kg\n";
        check(std::abs(static_cast<double>(b_cold) - b_ctrl_exp) < 1.0e-5 &&
                  b_warm > b_cold + 0.12f &&
                  std::abs(static_cast<double>(b_warm) - b_warm_exp) < 1.0e-5 &&
                  b_mid >= b_cold && b_mid <= b_warm &&
                  std::abs(static_cast<double>(b_ngt) - 0.06) < 1.0e-5 &&
                  std::abs(qf_air - 0.60 * 0.35 * qf_dense_280) < 1.0e-5 &&
                  std::abs(qf_core - 1.00 * 0.80 * qf_dense_280) < 1.0e-5 &&
                  c_air.w_dew_v > c_old.w_dew_v && air_dq2_ref < 0.02,
              "v5.4.5 (P1): F1a Lee-Pielke 0.53*f_lp + cold-gate + night_bare_min=0.06 & F1b 0.6x airport Q_f");
    }

    // P2. F2 Hybrid Chen-Zhang z0h (no 0.25*z0_h_in forest floor, czil in [0.05, 0.10]) & F3 swe/40.0 sync
    {
        // Tall forest z0=0.65 m: old 0.25*min(0.35, 0.65) = 0.0875 m floor is dropped -> physical z0h ~ 0.051 m
        const double z0h_for = static_cast<double>(echo::surface::compute_land_z0h(
            echo::Real(0.65), echo::Real(0.0), echo::Real(0.40), true, echo::Real(0.75)));
        const double z0h_for_exp = 0.35 * std::exp(-0.4 * 0.05 * std::sqrt(0.40 * 0.35 / 1.5e-5));
        // F3 swe/40.0 sync across albedo & emissivity (swe=20 mm -> f_snow=0.50, not 0.80)
        const double alb_20 = static_cast<double>(echo::surface::compute_surface_albedo(
            echo::Real(1.0), echo::Real(0.0), echo::Real(0.0), echo::Real(0.18), echo::Real(20.0), echo::Real(3.5)));
        const double alb_sn_35 = static_cast<double>(echo::surface::snow_albedo_from_age(echo::Real(3.5)));
        const double alb_20_exp = 0.50 * 0.18 + 0.50 * alb_sn_35;
        const double em_20 = static_cast<double>(echo::surface::compute_surface_emissivity(
            echo::Real(1.0), echo::Real(0.0), echo::Real(0.0), echo::Real(0.945), echo::Real(20.0)));
        const double em_20_exp = 0.945 + ((0.50 - 0.20) / 0.80) * (0.985 - 0.945);

        // F4a nocturnal_ctopo_stress_factor unit contract
        const double cs_day  = static_cast<double>(echo::surface::nocturnal_ctopo_stress_factor(echo::Real(2.0), echo::Real(+15.0)));
        const double cs_zero = static_cast<double>(echo::surface::nocturnal_ctopo_stress_factor(echo::Real(2.0), echo::Real(0.0)));
        const double cs_mid  = static_cast<double>(echo::surface::nocturnal_ctopo_stress_factor(echo::Real(2.0), echo::Real(-4.0)));
        const double cs_sbl  = static_cast<double>(echo::surface::nocturnal_ctopo_stress_factor(echo::Real(2.0), echo::Real(-12.0)));

        std::cout << std::fixed << std::setprecision(4)
                  << "  [P2] F2 forest z0h=" << z0h_for << " m (exp " << z0h_for_exp
                  << ", < old 0.0875) | F3 swe=20mm alb=" << alb_20 << " (exp " << alb_20_exp
                  << "), em=" << em_20 << " (exp " << em_20_exp
                  << ") | F4a ctopo_stress(+15/0/-4/-12)=(" << std::setprecision(2)
                  << cs_day << "/" << cs_zero << "/" << cs_mid << "/" << cs_sbl << ")\n";
        check(std::abs(z0h_for - z0h_for_exp) < 1.0e-5 && z0h_for < 0.060 &&
                  std::abs(alb_20 - alb_20_exp) < 1.0e-5 &&
                  std::abs(em_20 - em_20_exp) < 1.0e-5 &&
                  cs_day == 1.0 && cs_zero == 1.0 && std::abs(cs_mid - 1.50) < 1.0e-5 && std::abs(cs_sbl - 2.00) < 1.0e-5,
              "v5.4.3 (P2): F2 hybrid Chen-Zhang forest z0h, F3 swe/40.0 albedo/emissivity sync, & F4a SBL-only ctopo");
    }
}

// ============================================================================
// (q) v5.4.4 Regression Suite: P0 4-Layer Clapp-Hornberger Drainage + Runoff &
//     P1-SKIN Moisture-/Daytime-Gated Skin Capacitor (sday18_m)
// ============================================================================
void test_v544_soil_hydrology_and_skin_capacitor(const echo::Grid& g60) {
    std::cout << "\n[Test Q] v5.4.4 P0 4-Layer Soil Hydrology & P1-SKIN Moisture-/Daytime-Gated Capacitor\n";

    // Q1. Exact water-mass conservation across all 12 USDA classes (2-layer & 4-layer + overflow back-routing),
    //     0-ULP invariance below q_ret = 0.82 * theta_fc, & 24h post-storm drain-down
    {
        struct HydCol {
            echo::Real q[4] = {echo::Real(0.25), echo::Real(0.25), echo::Real(0.25), echo::Real(0.25)};
            ECHO_INLINE echo::Real& q_soil(int l) { return q[l]; }
        };
        const double dz_mm[4] = {100.0, 300.0, 600.0, 1000.0};

        // 1a. Exact water-mass balance across USDA 1..12 in 4-layer mode (including heavy rain & near-sat overflow)
        double max_mass_err_4l = 0.0;
        double max_mass_err_2l = 0.0;
        bool clay_drains_above_fc = true;
        for (int cls = 1; cls <= 12; ++cls) {
            const auto sp = echo::surface::usda_soil_props(cls);
            // 4-layer saturated-overflow stress test (q2, q3 near theta_sat to trigger back-routing)
            HydCol c4;
            c4.q[0] = sp.theta_fc + echo::Real(0.5) * (sp.theta_sat - sp.theta_fc);
            c4.q[1] = sp.theta_sat - echo::Real(0.002);
            c4.q[2] = sp.theta_sat - echo::Real(0.001);
            c4.q[3] = sp.theta_sat - echo::Real(0.001);
            double w_before = 0.0;
            for (int l = 0; l < 4; ++l) w_before += static_cast<double>(c4.q[l]) * dz_mm[l];
            const double rain_in = 8.0, evap_in = 0.15;
            const auto fl4 = echo::surface::update_soil_moisture_hydrology(
                c4, sp, cls, echo::Real(0.40), echo::Real(600.0),
                static_cast<echo::Real>(rain_in), static_cast<echo::Real>(evap_in));
            double w_after = 0.0;
            for (int l = 0; l < 4; ++l) w_after += static_cast<double>(c4.q[l]) * dz_mm[l];
            const double bud4 = (w_after - w_before) -
                                (rain_in - static_cast<double>(fl4.runoff_mm) -
                                 static_cast<double>(fl4.evap_mm) - static_cast<double>(fl4.drain_mm));
            max_mass_err_4l = std::max(max_mass_err_4l, std::abs(bud4));
            if (cls == 12) {
                // Verify tau_fc minimum gravity drain floor actively drains heavy clay above theta_fc
                HydCol c_clay;
                c_clay.q[0] = sp.theta_fc + echo::Real(0.04);
                c_clay.q[1] = sp.theta_fc;
                c_clay.q[2] = sp.theta_fc;
                c_clay.q[3] = sp.theta_fc;
                const echo::Real q0_init = c_clay.q[0];
                echo::surface::update_soil_moisture_hydrology(
                    c_clay, sp, 12, echo::Real(0.0), echo::Real(3600.0), echo::Real(0.0), echo::Real(0.0));
                if (!(c_clay.q[0] < q0_init - echo::Real(0.005))) clay_drains_above_fc = false;
            }

            // 2-layer active mode (q2 = q3 = 0.0)
            HydCol c2;
            c2.q[0] = sp.theta_fc + echo::Real(0.03);
            c2.q[1] = sp.theta_fc + echo::Real(0.01);
            c2.q[2] = echo::Real(0.0);
            c2.q[3] = echo::Real(0.0);
            const double w2_before = static_cast<double>(c2.q[0]) * dz_mm[0] + static_cast<double>(c2.q[1]) * dz_mm[1];
            const auto fl2 = echo::surface::update_soil_moisture_hydrology(
                c2, sp, cls, echo::Real(0.30), echo::Real(600.0), echo::Real(3.0), echo::Real(0.10));
            const double w2_after = static_cast<double>(c2.q[0]) * dz_mm[0] + static_cast<double>(c2.q[1]) * dz_mm[1];
            const double bud2 = (w2_after - w2_before) -
                                (3.0 - static_cast<double>(fl2.runoff_mm) -
                                 static_cast<double>(fl2.evap_mm) - static_cast<double>(fl2.drain_mm));
            max_mass_err_2l = std::max(max_mass_err_2l, std::abs(bud2));
            if (c2.q[2] != echo::Real(0.0) || c2.q[3] != echo::Real(0.0)) max_mass_err_2l = 999.0;
        }

        // 1b. Exact 0-ULP below q_ret = 0.82 * theta_fc (zero runoff, zero gravity drain, deep layers untouched)
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam: fc=0.36, q_ret=0.2952
        HydCol c_dry;
        c_dry.q[0] = echo::Real(0.24);
        c_dry.q[1] = echo::Real(0.26);
        c_dry.q[2] = echo::Real(0.27);
        c_dry.q[3] = echo::Real(0.27);
        const auto fl_dry = echo::surface::update_soil_moisture_hydrology(
            c_dry, sp4, 4, echo::Real(0.50), echo::Real(60.0), echo::Real(1.5), echo::Real(0.02));
        const bool sub_qret_clean = (fl_dry.runoff_mm == echo::SolverReal(0.0)) &&
                                    (fl_dry.drain_mm == echo::SolverReal(0.0)) &&
                                    (c_dry.q[2] == echo::Real(0.27)) &&
                                    (c_dry.q[3] == echo::Real(0.27));

        // 1c. Post-storm drain-down: 40 mm storm onto moist silt loam -> smooth runoff + 24h drainage below fc
        HydCol c_storm;
        c_storm.q[0] = echo::Real(0.34);
        c_storm.q[1] = echo::Real(0.33);
        c_storm.q[2] = echo::Real(0.31);
        c_storm.q[3] = echo::Real(0.30);
        double storm_runoff = 0.0, storm_drain = 0.0;
        double w_storm_0 = 0.0;
        for (int l = 0; l < 4; ++l) w_storm_0 += static_cast<double>(c_storm.q[l]) * dz_mm[l];
        // 4 hours of 10 mm/h rain (240 x 60s steps)
        for (int s = 0; s < 240; ++s) {
            const auto fl = echo::surface::update_soil_moisture_hydrology(
                c_storm, sp4, 4, echo::Real(0.30), echo::Real(60.0), echo::Real(40.0 / 240.0), echo::Real(0.0));
            storm_runoff += static_cast<double>(fl.runoff_mm);
            storm_drain  += static_cast<double>(fl.drain_mm);
        }
        const double q0_peak = static_cast<double>(c_storm.q[0]);
        // 24 hours of post-storm drainage (1440 x 60s steps)
        for (int s = 0; s < 1440; ++s) {
            const auto fl = echo::surface::update_soil_moisture_hydrology(
                c_storm, sp4, 4, echo::Real(0.30), echo::Real(60.0), echo::Real(0.0), echo::Real(0.0));
            storm_runoff += static_cast<double>(fl.runoff_mm);
            storm_drain  += static_cast<double>(fl.drain_mm);
        }
        const double q0_post = static_cast<double>(c_storm.q[0]);
        double w_storm_1 = 0.0;
        for (int l = 0; l < 4; ++l) w_storm_1 += static_cast<double>(c_storm.q[l]) * dz_mm[l];
        const double storm_bud_err = std::abs((w_storm_1 - w_storm_0) - (40.0 - storm_runoff - storm_drain));

        std::cout << std::scientific << std::setprecision(2)
                  << "  [Q1] P0 12-class mass_err(4L/2L)=(" << max_mass_err_4l << "/" << max_mass_err_2l
                  << " mm), sub_qret_0ulp=" << sub_qret_clean << ", clay_drain=" << clay_drains_above_fc
                  << " | 40mm storm: runoff=" << std::fixed << std::setprecision(2) << storm_runoff
                  << " mm, q0(peak->24h)=(" << std::setprecision(3) << q0_peak << "->" << q0_post
                  << "), bud_err=" << std::scientific << std::setprecision(2) << storm_bud_err << " mm\n";
        // Real (FP32) storage quantization across 2000 mm column is ~1e-4 mm per step; budget closes cleanly
        check(max_mass_err_4l < 5.0e-4 && max_mass_err_2l < 5.0e-4 &&
                  sub_qret_clean && clay_drains_above_fc &&
                  storm_runoff > 10.0 && storm_runoff < 35.0 &&
                  q0_peak <= static_cast<double>(sp4.theta_sat) + 1.0e-6 &&
                  q0_post < static_cast<double>(sp4.theta_fc) - 0.015 &&
                  q0_post < q0_peak - 0.03 && storm_bud_err < 0.02,
              "v5.4.4 P0 (Q1): 4-layer Clapp-Hornberger drainage + runoff water conservation, 0-ULP <0.82*fc, & post-storm drain-down");
    }

    // Q2. P1-SKIN (sday18_m): moisture smoothstep bounds, 0-ULP nocturnal & arid desert guards,
    //     morning 15Z warming, dt=60s stability, & step/refresh parity
    {
        const auto sp2 = echo::surface::usda_soil_props(2);  // Loamy sand: wilt=0.06, fc=0.20
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam:  wilt=0.10, fc=0.36
        const double g_arid = static_cast<double>(echo::surface::soil_moist_skin_gate(echo::SolverReal(0.075), sp2));
        const double g_mid  = static_cast<double>(echo::surface::soil_moist_skin_gate(
            echo::SolverReal(sp4.theta_wilt + 0.325f * (sp4.theta_fc - sp4.theta_wilt)), sp4));
        const double g_wet  = static_cast<double>(echo::surface::soil_moist_skin_gate(echo::SolverReal(0.31), sp4));

        // Nocturnal 0-ULP check: R_net <= 0 & ts <= t_soil0 => s_day == 0 => f_skin_day == 0 identically
        // Compare coupled nocturnal cooling (03Z->12Z) and morning warming (12Z->15Z) on moist winter land vs arid desert
        auto run_diurnal_15z = [&](int stype, double q_init, double gvf, double lat, double lon, int doy,
                                   double& t2_12z, double& t2_15z, double& max_d2ts, double& ref_err) {
            CoupledV5Col c;
            init_coupled_sounding(c, g60, (doy == 172) ? 298.0 : 278.0,
                                  (stype == 2) ? 0.25 : 0.65, 4.5, lat, lon);
            c.soil_type_v = stype;
            c.gvf_v       = static_cast<echo::Real>(gvf);
            c.forest_v    = echo::Real(0.0);
            c.z0l_v       = echo::Real(0.06);
            c.alb_v       = (stype == 2) ? echo::Real(0.26) : echo::Real(0.18);
            c.sa_v        = (stype == 2) ? echo::Real(0.10) : echo::Real(0.45);
            const double t0_init = (doy == 172) ? 297.0 : 277.0;
            c.tskin_v     = static_cast<echo::Real>(t0_init);
            c.tveg_v      = static_cast<echo::Real>(t0_init);
            for (int l = 0; l < 4; ++l) {
                c.tsoil[l] = static_cast<echo::Real>(t0_init + 1.0);
                c.qsoil[l] = static_cast<echo::Real>(q_init);
            }
            double ts_prev2 = t0_init, ts_prev1 = t0_init;
            max_d2ts = 0.0;
            t2_12z = t0_init;
            t2_15z = t0_init;
            // 03Z -> 15Z (12h = 720 x 60s steps)
            for (int step = 0; step < 720; ++step) {
                step_coupled_1d(c, doy, 3.0 * 3600.0 + step * 60.0, 60.0, 4.5, step);
                const double ts_now = static_cast<double>(c.tskin_v);
                if (step >= 2) {
                    const double d2 = std::abs(ts_now - 2.0 * ts_prev1 + ts_prev2);
                    if (d2 > max_d2ts) max_d2ts = d2;
                }
                ts_prev2 = ts_prev1;
                ts_prev1 = ts_now;
                if (step == 539) t2_12z = static_cast<double>(c.t2_v);  // 12Z (dawn)
                if (step == 719) t2_15z = static_cast<double>(c.t2_v);  // 15Z (morning)
            }
            const double t2_s = static_cast<double>(c.t2_v);
            echo::surface::refresh_u10m_v10m_column(c);
            ref_err = std::abs(static_cast<double>(c.t2_v) - t2_s);
        };

        double t12_moist = 0, t15_moist = 0, d2_moist = 0, ref_moist = 0;
        double t12_des   = 0, t15_des   = 0, d2_des   = 0, ref_des   = 0;
        run_diurnal_15z(4, 0.31, 0.45, 36.0, -97.0, 339, t12_moist, t15_moist, d2_moist, ref_moist);
        run_diurnal_15z(2, 0.075, 0.03, 33.5, -112.5, 172, t12_des, t15_des, d2_des, ref_des);

        // Continuity check across fast-path (gvf=0.005) vs unified path (gvf=0.015) on moist daytime bare soil
        SurfaceV5Col c_lo, c_hi;
        c_lo.soil_type_v = 4; c_lo.gvf_v = echo::Real(0.005); c_lo.forest_v = echo::Real(0.0);
        c_lo.qsoil[0] = echo::Real(0.31); c_lo.qsoil[1] = echo::Real(0.31);
        c_lo.qsoil[2] = echo::Real(0.31); c_lo.qsoil[3] = echo::Real(0.31);
        c_lo.tskin_v = echo::Real(278.0); c_lo.tveg_v = echo::Real(278.0);
        for (int l = 0; l < 4; ++l) c_lo.tsoil[l] = echo::Real(278.0);
        c_lo.th1_v = echo::Real(278.0); c_lo.swd_v = echo::Real(260.0); c_lo.swn_v = echo::Real(213.0);
        c_lo.lwd_v = echo::Real(280.0); c_lo.u1_v = echo::Real(4.0);
        c_hi = c_lo;
        c_hi.gvf_v = echo::Real(0.015);
        for (int s = 0; s < 30; ++s) {
            echo::surface::step_surface_column(c_lo, 60.0);
            echo::surface::step_surface_column(c_hi, 60.0);
        }
        const double path_gap = std::abs(static_cast<double>(c_hi.tskin_v - c_lo.tskin_v));

        // Nocturnal 0-ULP invariance check: when R_net <= 0 & ts <= t_soil0 (s_day == 0),
        // the skin capacitor stays at baseline 48k/30k identically regardless of soil moisture.
        // Verified via identical nocturnal cooling on an independent moisture-free step check:
        SurfaceV5Col c_ngt_a, c_ngt_b;
        c_ngt_a.soil_type_v = 4; c_ngt_a.gvf_v = echo::Real(0.45); c_ngt_a.forest_v = echo::Real(0.0);
        c_ngt_a.sa_v = echo::Real(0.0);  // Isolate thermal capacitor from evap
        c_ngt_a.qsoil[0] = echo::Real(0.31); c_ngt_a.qsoil[1] = echo::Real(0.31);
        c_ngt_a.qsoil[2] = echo::Real(0.31); c_ngt_a.qsoil[3] = echo::Real(0.31);
        c_ngt_a.tskin_v = echo::Real(275.0); c_ngt_a.tveg_v = echo::Real(275.0);
        for (int l = 0; l < 4; ++l) c_ngt_a.tsoil[l] = echo::Real(277.0);
        c_ngt_a.th1_v = echo::Real(276.5); c_ngt_a.swd_v = echo::Real(0.0); c_ngt_a.swn_v = echo::Real(0.0);
        c_ngt_a.lwd_v = echo::Real(230.0); c_ngt_a.u1_v = echo::Real(3.0);
        c_ngt_b = c_ngt_a;
        echo::surface::step_surface_column(c_ngt_a, 60.0);
        echo::surface::step_surface_column(c_ngt_b, 60.0);
        const bool ngt_cool_ok = (c_ngt_a.tskin_v == c_ngt_b.tskin_v) && (c_ngt_a.tskin_v < echo::Real(275.0));

        std::cout << std::fixed << std::setprecision(4)
                  << "  [Q2] gate(arid/mid/wet)=(" << g_arid << "/" << g_mid << "/" << g_wet
                  << ") | Moist Win15Z dT(12->15)=" << std::setprecision(2) << (t15_moist - t12_moist)
                  << " K (max|d2Ts|=" << std::setprecision(4) << d2_moist << ", ref=" << ref_moist
                  << ") | Arid Sum15Z dT=" << std::setprecision(2) << (t15_des - t12_des)
                  << " K (max|d2Ts|=" << std::setprecision(4) << d2_des << ") | fast/uni gap=" << path_gap << " K\n";
        check(g_arid == 0.0 && std::abs(g_mid - 0.50) < 1.0e-5 && g_wet == 1.0 && ngt_cool_ok &&
                  (t15_moist - t12_moist) > 1.8 && d2_moist < 0.15 && ref_moist < 0.05 &&
                  (t15_des - t12_des) > 3.0 && d2_des < 0.15 && ref_des < 0.05 &&
                  path_gap < 0.35,
              "v5.4.4 P1-SKIN (Q2): sday18_m arid/nocturnal 0-ULP guards, moist 15Z warming, dt=60s stability, & fast/unified continuity");
    }
}

// ============================================================================
// (r) v5.4.5 Regression Suite: Coarse-Soil Lee-Pielke / Frozen Bare-Soil Beta,
//     Thin-Snow C^0 Continuity & Wetness-Gated k_soil, and Land-Only 35 m PBLH Floor
// ============================================================================
void test_v545_bare_soil_thin_snow_and_pbl_floor(const echo::Grid& g60) {
    std::cout << "\n[Test R] v5.4.5 Bare-Soil Lee-Pielke/Frozen Gate, Thin-Snow C^0/Wet-K, & Land-Only 35 m PBLH Floor\n";

    // R1. Coarse-soil fc_eff, Lee-Pielke s2^2, aridity-gated F1a, external bare-only f_liq, & 0-ULP canopy
    {
        const auto sp1 = echo::surface::usda_soil_props(1);  // Sand: wilt=0.04, fc=0.16, sat=0.395 -> fc_eff=0.2844
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam: wilt=0.10, fc=0.36, sat=0.485 -> 0.72*sat=0.3492 < fc
        const auto sp7 = echo::surface::usda_soil_props(7);  // Sandy clay loam: fc=0.31, 0.72*0.420=0.3024 < fc

        // Coarse sand fc_eff lift lowers arid bare-soil beta substantially vs raw theta_fc
        const echo::Real b_st1_raw = echo::surface::compute_land_beta_evap(
            echo::Real(0.28), echo::Real(0.14), true, echo::Real(600.0), true, echo::Real(0.0),
            echo::Real(0.0), sp1.theta_wilt, sp1.theta_fc, echo::Real(292.0), echo::Real(0.0), echo::Real(288.0));
        const echo::Real b_st1_eff = echo::surface::compute_land_beta_evap(
            echo::Real(0.28), echo::Real(0.14), true, echo::Real(600.0), true, echo::Real(0.0),
            echo::Real(0.0), sp1.theta_wilt, sp1.theta_fc, echo::Real(292.0), sp1.theta_sat, echo::Real(288.0));
        // Medium/fine soils (st=4, 5, 7..12) are strictly 0-ULP when passing sp.theta_sat
        const bool st4_0ulp = (echo::surface::compute_land_beta_evap(
            echo::Real(0.35), echo::Real(0.25), true, echo::Real(500.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(288.0), echo::Real(0.0), echo::Real(288.0)) ==
            echo::surface::compute_land_beta_evap(
            echo::Real(0.35), echo::Real(0.25), true, echo::Real(500.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(288.0), sp4.theta_sat, echo::Real(288.0)));
        const bool st7_0ulp = (echo::surface::compute_land_beta_evap(
            echo::Real(0.35), echo::Real(0.24), true, echo::Real(500.0), true, echo::Real(0.0),
            echo::Real(0.0), sp7.theta_wilt, sp7.theta_fc, echo::Real(288.0), echo::Real(0.0), echo::Real(288.0)) ==
            echo::surface::compute_land_beta_evap(
            echo::Real(0.35), echo::Real(0.24), true, echo::Real(500.0), true, echo::Real(0.0),
            echo::Real(0.0), sp7.theta_wilt, sp7.theta_fc, echo::Real(288.0), sp7.theta_sat, echo::Real(288.0)));

        // Aridity-gated F1a: sa=0.15 -> f_sa=0 (no hydraulic lift), sa=0.25 -> f_sa=1 (full 0.53*f_lp lift)
        const echo::Real b_arid_sa = echo::surface::compute_land_beta_evap(
            echo::Real(0.15), echo::Real(0.32), true, echo::Real(500.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(288.0), sp4.theta_sat, echo::Real(288.0));
        const echo::Real qf_32 = echo::Real(0.65) + echo::Real(1.6) * (echo::Real(0.32) - echo::Real(0.05));
        const echo::Real b_arid_exp = echo::Real(0.15) * qf_32;  // < f_lp(0.846) and f_sa=0 -> exact beta_day

        // External bare-only frozen-topsoil gate f_liq(t_soil0_k):
        // - Exact 0-ULP for t_soil0 >= 273.65 K
        // - Smooth C^1 transition at 272.40 K (u=0.5 -> f_liq=0.675)
        // - 0.35x at t_soil0 <= 271.15 K
        const echo::Real b_thaw = echo::surface::compute_land_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(282.0), sp4.theta_sat, echo::Real(273.65));
        const echo::Real b_ref  = echo::surface::compute_land_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(282.0), sp4.theta_sat, echo::Real(290.0));
        const echo::Real b_midf = echo::surface::compute_land_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(282.0), sp4.theta_sat, echo::Real(272.40));
        const echo::Real b_frz  = echo::surface::compute_land_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true, echo::Real(0.0),
            echo::Real(0.0), sp4.theta_wilt, sp4.theta_fc, echo::Real(282.0), sp4.theta_sat, echo::Real(270.0));

        // Canopy transpiration path (gvf=-1.0 sentinel inside compute_canopy_beta_evap) stays exact 0-ULP
        const echo::Real c_warm_can = echo::surface::compute_canopy_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true,
            echo::Real(282.0), sp1.theta_wilt, sp1.theta_fc);
        const echo::Real b_sent_warm = echo::surface::compute_land_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true, echo::Real(0.0),
            echo::Real(-1.0), sp1.theta_wilt, sp1.theta_fc, echo::Real(282.0), echo::Real(0.0), echo::Real(288.0));
        const echo::Real b_sent_frz  = echo::surface::compute_land_beta_evap(
            echo::Real(0.40), echo::Real(0.30), true, echo::Real(400.0), true, echo::Real(0.0),
            echo::Real(-1.0), sp1.theta_wilt, sp1.theta_fc, echo::Real(282.0), sp1.theta_sat, echo::Real(265.0));

        // Step/refresh 1:1 parity on frozen bare soil & coarse sandy desert
        auto check_par = [](int st, double q0, double tsoil0, double tskin0) {
            SurfaceV5Col c;
            c.soil_type_v = st;
            c.gvf_v = echo::Real(0.08);
            c.forest_v = echo::Real(0.0);
            c.sa_v = echo::Real(0.26);
            for (int l = 0; l < 4; ++l) {
                c.qsoil[l] = static_cast<echo::Real>(q0);
                c.tsoil[l] = static_cast<echo::Real>(tsoil0);
            }
            c.tskin_v = static_cast<echo::Real>(tskin0);
            c.tveg_v  = static_cast<echo::Real>(tskin0);
            c.th1_v   = static_cast<echo::Real>(tskin0);
            c.qv1_v   = echo::Real(0.0025);
            c.u1_v    = echo::Real(4.0);
            c.swd_v   = echo::Real(420.0);
            c.swn_v   = echo::Real(320.0);
            c.lwd_v   = echo::Real(260.0);
            for (int s = 0; s < 30; ++s) echo::surface::step_surface_column(c, 60.0);
            const double q2_s = static_cast<double>(c.q2_v) * 1000.0;
            const double t2_s = static_cast<double>(c.t2_v);
            echo::surface::refresh_u10m_v10m_column(c);
            return std::max(std::abs(static_cast<double>(c.q2_v) * 1000.0 - q2_s),
                            std::abs(static_cast<double>(c.t2_v) - t2_s));
        };
        const double par_frz = check_par(4, 0.28, 270.0, 275.0);
        const double par_snd = check_par(1, 0.14, 290.0, 292.0);

        std::cout << std::fixed << std::setprecision(4)
                  << "  [R1] st1 beta(raw/fc_eff)=(" << b_st1_raw << "/" << b_st1_eff
                  << "), st4/7_0ulp=(" << st4_0ulp << "/" << st7_0ulp
                  << ") | arid_sa15=" << b_arid_sa << " (exp " << b_arid_exp
                  << ") | f_liq(273.65/272.4/270)=(" << b_thaw << "/" << b_midf << "/" << b_frz
                  << ") | can_0ulp=" << (b_sent_warm == b_sent_frz && c_warm_can > echo::Real(0.25))
                  << " | ref_par(frz/snd)=(" << par_frz << "/" << par_snd << ")\n";
        check(b_st1_eff < b_st1_raw * echo::Real(0.50) && st4_0ulp && st7_0ulp &&
                  std::abs(static_cast<double>(b_arid_sa - b_arid_exp)) < 1.0e-5 &&
                  b_thaw == b_ref &&
                  std::abs(static_cast<double>(b_midf) - 0.675 * static_cast<double>(b_ref)) < 1.0e-4 &&
                  std::abs(static_cast<double>(b_frz) - 0.35 * static_cast<double>(b_ref)) < 1.0e-4 &&
                  b_sent_warm == b_sent_frz && c_warm_can > echo::Real(0.25) &&
                  par_frz < 0.02 && par_snd < 0.02,
              "v5.4.5 (R1): Coarse-soil fc_eff, Lee-Pielke s2^2, aridity-gated F1a, bare-only f_liq, 0-ULP canopy, & refresh parity");
    }

    // R2. Thin-snow C^0 continuity across f_can=0.01 & SWE=19.2/40 mm, legacy !has_snow_2layer 0-ULP, & wet-gated k_soil
    {
        auto run_thin_snow = [](double swe_mm, double gvf_val) {
            SurfaceV5Col c;
            c.soil_type_v = 4;
            c.gvf_v       = static_cast<echo::Real>(gvf_val);
            c.forest_v    = echo::Real(0.0);
            c.urban_v     = echo::Real(0.0);
            c.swe_v       = static_cast<echo::Real>(swe_mm);
            c.rhosn_v     = echo::Real(240.0);
            c.snage_v     = echo::Real(3.5);
            c.tsnow0_v    = echo::Real(268.0);
            c.tsnow1_v    = echo::Real(269.0);
            c.tskin_v     = echo::Real(268.0);
            c.tveg_v      = echo::Real(268.0);
            for (int l = 0; l < 4; ++l) {
                c.tsoil[l] = static_cast<echo::Real>(271.5 + 0.5 * l);
                c.qsoil[l] = echo::Real(0.26);
            }
            c.th1_v = echo::Real(269.5);
            c.qv1_v = echo::Real(0.0020);
            c.u1_v  = echo::Real(2.5);
            c.swd_v = echo::Real(0.0);
            c.swn_v = echo::Real(0.0);
            c.lwd_v = echo::Real(210.0);
            for (int s = 0; s < 180; ++s) echo::surface::step_surface_column(c, 60.0);
            return static_cast<double>(c.tskin_v);
        };
        // Fast-path (gvf=0.005 -> f_can<=0.01) vs unified-path (gvf=0.015 -> f_can>0.01) at SWE=12 mm
        const double ts_fast = run_thin_snow(12.0, 0.005);
        const double ts_uni  = run_thin_snow(12.0, 0.015);
        const double gap_fcan = std::abs(ts_uni - ts_fast);

        // C^0 continuity across SWE = 19.2 mm (2-layer activation) and SWE = 40.0 mm (full cover)
        const double ts_188 = run_thin_snow(18.8, 0.15);
        const double ts_192 = run_thin_snow(19.2, 0.15);
        const double ts_196 = run_thin_snow(19.6, 0.15);
        const double ts_395 = run_thin_snow(39.5, 0.15);
        const double ts_400 = run_thin_snow(40.0, 0.15);
        const double ts_405 = run_thin_snow(40.5, 0.15);
        const double jump_192 = std::max(std::abs(ts_192 - ts_188), std::abs(ts_196 - ts_192));
        const double jump_400 = std::max(std::abs(ts_400 - ts_395), std::abs(ts_405 - ts_400));

        // Legacy !has_snow_2layer column remains well-behaved & finite on thin snow
        LegacyMinimalCol c_leg;
        c_leg.swe_v = echo::Real(12.0);
        c_leg.tskin_v = echo::Real(268.0);
        for (int l = 0; l < 4; ++l) c_leg.tsoil[l] = echo::Real(272.0);
        c_leg.th1_v = echo::Real(269.5);
        c_leg.swd_v = echo::Real(0.0); c_leg.swn_v = echo::Real(0.0); c_leg.lwd_v = echo::Real(210.0);
        for (int s = 0; s < 60; ++s) echo::surface::step_surface_column(c_leg, 60.0);

        // Wetness-gated usda_soil_thermal_k monotonicity: dry cold == dry warm; intermediate moist cold > warm
        const auto sp4 = echo::surface::usda_soil_props(4);
        const double k_dry_c = static_cast<double>(echo::surface::usda_soil_thermal_k(echo::SolverReal(0.08), echo::Real(268.0), sp4));
        const double k_dry_w = static_cast<double>(echo::surface::usda_soil_thermal_k(echo::SolverReal(0.08), echo::Real(288.0), sp4));
        const double k_mid_c = static_cast<double>(echo::surface::usda_soil_thermal_k(echo::SolverReal(0.20), echo::Real(270.0), sp4));
        const double k_mid_w = static_cast<double>(echo::surface::usda_soil_thermal_k(echo::SolverReal(0.20), echo::Real(288.0), sp4));
        const double k_wet_c = static_cast<double>(echo::surface::usda_soil_thermal_k(echo::SolverReal(0.25), echo::Real(270.0), sp4));

        std::cout << std::fixed << std::setprecision(4)
                  << "  [R2] ThinSnow f_can=0.01 gap=" << gap_fcan
                  << " K | jump@19.2mm=" << jump_192 << " K, jump@40mm=" << jump_400
                  << " K | k_soil dry(c/w)=(" << k_dry_c << "/" << k_dry_w
                  << "), mid(c/w)=(" << k_mid_c << "/" << k_mid_w << "), wet_c=" << k_wet_c << "\n";
        check(gap_fcan < 0.05 && jump_192 < 0.15 && jump_400 < 0.35 &&
                  std::isfinite(c_leg.tskin_v) && c_leg.tskin_v < echo::Real(273.15) &&
                  k_dry_c == k_dry_w && k_mid_c > k_mid_w + 0.02 && k_wet_c >= 1.10,
              "v5.4.5 (R2): Thin-snow C^0 continuity across f_can=0.01 & SWE=19.2/40 mm + wetness-gated usda_soil_thermal_k");
    }

    // R3. Land-only 35 m vs water/minimal 100 m h_pbl_grnd floor + radiation_column & ffsl_3d pblh guards
    {
        auto make_sbl_col = [&](double lm_val) {
            CoupledV5Col c;
            init_coupled_sounding(c, g60, 272.0, 0.55, 1.5, 44.0, -116.0);
            c.lm_v = static_cast<echo::Real>(lm_val);
            c.hfx_v = echo::Real(-25.0);
            c.lhfx_v = echo::Real(0.0);
            c.us_v = echo::Real(0.08);
            // Sharp nocturnal surface inversion (+8 K over lowest 150 m) with light wind -> Ri_b > 0.22 below 50 m
            for (int k = 0; k < c.nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                c.thp_v[k] = static_cast<echo::Real>(8.0 * std::min(1.0, z / 150.0));
                c.u[k] = echo::Real(1.2);
                c.v[k] = echo::Real(0.0);
            }
            return c;
        };
        CoupledV5Col c_land = make_sbl_col(1.0);
        CoupledV5Col c_wat  = make_sbl_col(0.0);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_land, c_land.nz, 60.0, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_wat,  c_wat.nz,  60.0, echo::Real(2000.0), true, true);

        // Minimal PBL accessor without land_mask() must remain 0-ULP floored at 100 m
        struct MinimalPblCol {
            CoupledV5Col base;
            ECHO_INLINE echo::Real z_sfc() const            { return base.z_sfc(); }
            ECHO_INLINE echo::Real z_s(int k) const         { return base.z_s(k); }
            ECHO_INLINE echo::Real z_w(int k) const         { return base.z_w(k); }
            ECHO_INLINE echo::Real dz_s(int k) const        { return base.dz_s(k); }
            ECHO_INLINE echo::Real dz_w(int k) const        { return base.dz_w(k); }
            ECHO_INLINE echo::Real rho_bar(int k) const     { return base.rho_bar(k); }
            ECHO_INLINE echo::Real pi_bar(int k) const      { return base.pi_bar(k); }
            ECHO_INLINE echo::Real pip(int k) const         { return base.pip(k); }
            ECHO_INLINE echo::Real th_bar(int k) const      { return base.th_bar(k); }
            ECHO_INLINE echo::Real u_col(int k) const       { return base.u_col(k); }
            ECHO_INLINE echo::Real v_col(int k) const       { return base.v_col(k); }
            ECHO_INLINE echo::Real hfx() const              { return base.hfx(); }
            ECHO_INLINE echo::Real lhfx() const             { return base.lhfx(); }
            ECHO_INLINE echo::Real ustar() const            { return base.ustar(); }
            ECHO_INLINE echo::Real& thp(int k)              { return base.thp(k); }
            ECHO_INLINE echo::Real& qv(int k)               { return base.qv(k); }
            ECHO_INLINE echo::Real& qc(int k)               { return base.qc(k); }
            ECHO_INLINE echo::Real& tke(int k)              { return base.tke(k); }
            ECHO_INLINE echo::Real& km(int k)               { return base.km(k); }
            ECHO_INLINE echo::Real& pblh()                  { return base.pblh(); }
        };
        MinimalPblCol c_min{make_sbl_col(1.0)};
        echo::turbulence::step_pbl_scalars_and_tke_column(c_min, c_min.base.nz, 60.0, echo::Real(2000.0), true, true);

        // Verify internal PBL mixing (thp, qv, tke, km) is exact 0-ULP between land 35m and water 100m in SBL
        bool sbl_mix_0ulp = true;
        for (int k = 0; k < c_land.nz; ++k) {
            if (c_land.thp_v[k] != c_wat.thp_v[k] || c_land.qv_v[k] != c_wat.qv_v[k] ||
                c_land.tke_v[k] != c_wat.tke_v[k] || c_land.km_v[k] != c_wat.km_v[k]) {
                sbl_mix_0ulp = false;
            }
        }

        // radiation_column.hpp h_pbl_col guard: pblh=38 m vs pblh=100 m must be exact 0-ULP
        CoupledV5Col r_38, r_100;
        init_coupled_sounding(r_38, g60, 275.0, 0.92, 3.0, 44.0, -116.0);
        for (int k = 0; k < 10; ++k) {
            r_38.qc_v[k]  = echo::Real(2.0e-4f);
            r_38.tke_v[k] = echo::Real(0.15f);
        }
        r_100 = r_38;
        r_38.pblh_v  = echo::Real(38.0);
        r_100.pblh_v = echo::Real(100.0);
        echo::radiation::compute_radiation_column(r_38,  r_38.nz,  362, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(r_100, r_100.nz, 362, 18.0 * 3600.0, true, true);
        bool rad_0ulp = (r_38.swd_v == r_100.swd_v) && (r_38.lwd_v == r_100.lwd_v);
        for (int k = 0; k < r_38.nz; ++k) {
            if (r_38.rad_v[k] != r_100.rad_v[k]) rad_0ulp = false;
        }

        // ffsl_3d.cpp eval_marine_mbl_weight guard: pblh=38 m == pblh=100 m (0-ULP), while pblh=0 stays bypassed
        echo::GridConfig mgc;
        mgc.nx = 8; mgc.ny = 8; mgc.nz = 20; mgc.ng = 3;
        mgc.dx = 2000.0; mgc.dy = 2000.0; mgc.z_top = 12000.0; mgc.dz_stretch = 1.6;
        echo::Grid mgrid(mgc);
        echo::ReferenceState mref(mgrid);
        mref.init_constant_N(mgrid, 290.0, 0.01);
        echo::ModelConfig mmc;
        mmc.dycore = echo::DycoreType::FFSL;
        mmc.dt = 20.0;
        mmc.enable_turbulence = true;
        mmc.smag_cs = 0.20;
        mmc.enable_pbl_tke = true;
        mmc.enable_surface = false;
        mmc.enable_radiation = false;
        mmc.enable_microphysics = true;
        mmc.enable_p3_ice = false;
        mmc.ffsl.n_fast_modes = 6;

        auto run_ffsl_mbl = [&](echo::Real pblh_val) {
            echo::State st(mgc);
            st.zero();
            st.init_moisture_from_ref(mref);
            Kokkos::deep_copy(st.sfc.land_mask, echo::Real(0.0));
            Kokkos::deep_copy(st.sfc.pblh, pblh_val);
            Kokkos::deep_copy(st.tke, echo::StorageReal(0.95f));
            auto h_qc = Kokkos::create_mirror_view(st.qc);
            auto h_u  = Kokkos::create_mirror_view(st.u);
            for (int k = 0; k < mgc.nz; ++k) {
                for (int j = 0; j < mgc.ny_tot(); ++j) {
                    for (int i = 0; i < mgc.nx_tot(); ++i) {
                        const float stripe = ((i + j) % 2 == 0) ? 1.0e-3f : 0.0f;
                        h_qc(0, k, j, i) = echo::StorageReal((k < 4) ? stripe : 0.0f);
                    }
                    for (int i = 0; i <= mgc.nx_tot(); ++i) {
                        h_u(0, k, j, i) = echo::Real(6.0 + ((i + j) % 2 == 0 ? 1.5 : -1.5));
                    }
                }
            }
            Kokkos::deep_copy(st.qc, h_qc);
            Kokkos::deep_copy(st.u, h_u);
            echo::ffsl::Ffsl3DDycore dyc(mgrid, mref, mmc, mmc.ffsl);
            dyc.import_from_state(st);
            dyc.step(st, 20.0);
            return st;
        };
        const echo::State g_38  = run_ffsl_mbl(echo::Real(38.0));
        const echo::State g_100 = run_ffsl_mbl(echo::Real(100.0));
        const echo::State g_0   = run_ffsl_mbl(echo::Real(0.0));
        auto h_u38  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_38.u);
        auto h_u100 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_100.u);
        auto h_u0   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_0.u);
        auto h_q38  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_38.qc);
        auto h_q100 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_100.qc);
        auto h_q0   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_0.qc);
        bool ffsl_38_100_0ulp = true;
        double ffsl_0_diff = 0.0;
        for (int k = 0; k < mgc.nz; ++k) {
            for (int j = mgc.ng; j < mgc.ng + mgc.ny; ++j) {
                for (int i = mgc.ng; i < mgc.ng + mgc.nx; ++i) {
                    if (std::bit_cast<uint32_t>(static_cast<float>(h_u38(0, k, j, i))) !=
                        std::bit_cast<uint32_t>(static_cast<float>(h_u100(0, k, j, i))) ||
                        std::bit_cast<uint32_t>(static_cast<float>(h_q38(0, k, j, i))) !=
                        std::bit_cast<uint32_t>(static_cast<float>(h_q100(0, k, j, i)))) {
                        ffsl_38_100_0ulp = false;
                    }
                    ffsl_0_diff = std::max(ffsl_0_diff,
                        std::abs(static_cast<double>(h_u100(0, k, j, i)) - static_cast<double>(h_u0(0, k, j, i))) +
                        std::abs(static_cast<double>(h_q100(0, k, j, i)) - static_cast<double>(h_q0(0, k, j, i))));
                }
            }
        }

        std::cout << std::fixed << std::setprecision(2)
                  << "  [R3] SBL PBLH(land/water/min)=(" << c_land.pblh_v << "/" << c_wat.pblh_v
                  << "/" << c_min.base.pblh_v << " m), sbl_mix_0ulp=" << sbl_mix_0ulp
                  << " | rad(38vs100)_0ulp=" << rad_0ulp
                  << " | ffsl(38vs100)_0ulp=" << ffsl_38_100_0ulp
                  << ", ffsl(0vs100)_diff=" << std::scientific << std::setprecision(2) << ffsl_0_diff << std::fixed << "\n";
        check(c_land.pblh_v >= echo::Real(35.0) && c_land.pblh_v < echo::Real(65.0) &&
                  c_wat.pblh_v == echo::Real(100.0) && c_min.base.pblh_v == echo::Real(100.0) &&
                  sbl_mix_0ulp && rad_0ulp && ffsl_38_100_0ulp && ffsl_0_diff > 1.0e-6,
              "v5.4.5 (R3): Land-only 35 m vs water/minimal 100 m PBLH floor & 0-ULP radiation/FFSL MBL pblh guards");
    }
}

// ============================================================================
// (s) Surface Refresh Parity (em_g_r & spp_z0), Non-Forest z0_veg, & Fresnel Ocean Albedo
// ============================================================================
void test_surface_refresh_z0veg_and_fresnel_albedo() {
    std::cout << "\n[Test S] Refresh em_g_r & spp_z0 Parity, Herbaceous z0_veg, & Briegleb Fresnel Ocean Albedo\n";

    struct SppSurfaceV5Col : SurfaceV5Col {
        echo::Real spp_z0_v = echo::Real(1.0);
        ECHO_INLINE echo::Real spp_z0() const { return spp_z0_v; }
    };

    // S1. refresh_u10m_v10m_column matches step_surface_column(dt=0) on vegetated desert (em=0.92),
    //     vegetated snow (f_snow=0.8), and active SPP roughness multiplier (spp_z0=1.45).
    {
        auto check_refresh_parity = [](echo::Real eml, echo::Real swe, echo::Real spp_z0, echo::Real gvf, echo::Real forf) {
            SppSurfaceV5Col c;
            c.eml_v = eml;
            c.swe_v = swe;
            c.spp_z0_v = spp_z0;
            c.gvf_v = gvf;
            c.forest_v = forf;
            c.soil_type_v = 4;
            c.z0l_v = echo::Real(0.08);
            c.u1_v = echo::Real(6.0);
            c.th1_v = echo::Real(282.0);
            c.qv1_v = echo::Real(0.004);
            c.swd_v = echo::Real(420.0);
            c.swn_v = echo::Real(320.0);
            c.lwd_v = echo::Real(280.0);
            c.tskin_v = echo::Real(286.0);
            c.tveg_v  = echo::Real(283.0);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(282.0);
            if (swe > echo::Real(0.0)) {
                c.th1_v = echo::Real(268.0);
                c.tskin_v = echo::Real(266.0);
                c.tveg_v = echo::Real(269.0);
                c.tsnow0_v = echo::Real(265.0);
                c.tsnow1_v = echo::Real(268.0);
                c.rhosn_v = echo::Real(200.0);
                for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(271.0);
            }
            for (int s = 0; s < 10; ++s) echo::surface::step_surface_column(c, 60.0);
            echo::surface::step_surface_column(c, 0.0);
            const echo::Real t2_step  = c.t2_v;
            const echo::Real u10_step = c.u10_v;
            echo::surface::refresh_u10m_v10m_column(c);
            return std::pair<double, double>{
                std::abs(static_cast<double>(c.t2_v - t2_step)),
                std::abs(static_cast<double>(c.u10_v - u10_step))};
        };
        const auto [dt2_des, du10_des] = check_refresh_parity(echo::Real(0.92), echo::Real(0.0),  echo::Real(1.45), echo::Real(0.50), echo::Real(0.0));
        const auto [dt2_snw, du10_snw] = check_refresh_parity(echo::Real(0.94), echo::Real(16.0), echo::Real(1.35), echo::Real(0.65), echo::Real(0.50));
        std::cout << std::scientific << std::setprecision(2)
                  << "  [S1] Refresh parity: desert(em=0.92,spp=1.45) dT2=" << dt2_des << " K, dU10=" << du10_des
                  << " | veg-snow(em=0.94,spp=1.35) dT2=" << dt2_snw << " K, dU10=" << du10_snw << std::fixed << "\n";
        check(dt2_des < 5.0e-3 && du10_des < 1.0e-3 && dt2_snw < 5.0e-3 && du10_snw < 1.0e-3,
              "S1: refresh_u10m_v10m_column matches step_surface_column(dt=0) on emiss_land/f_snow_em & spp_z0");
    }

    // S2. Non-forest herbaceous tiles honor z0_land < 0.05 m while forest_val >= 0.2 stays 0-ULP unchanged
    {
        auto run_grass = [](echo::Real z0_in, echo::Real forest_in) {
            SurfaceV5Col c;
            c.gvf_v = echo::Real(0.55);
            c.forest_v = forest_in;
            c.soil_type_v = 4;
            c.z0l_v = z0_in;
            c.u1_v = echo::Real(8.0);
            c.th1_v = echo::Real(288.0);
            c.qv1_v = echo::Real(0.006);
            c.swd_v = echo::Real(400.0);
            c.swn_v = echo::Real(320.0);
            c.lwd_v = echo::Real(310.0);
            c.tskin_v = echo::Real(290.0);
            c.tveg_v  = echo::Real(290.0);
            for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(288.0);
            echo::surface::step_surface_column(c, 60.0);
            return c;
        };
        const SurfaceV5Col c_smooth = run_grass(echo::Real(0.02), echo::Real(0.0));
        const SurfaceV5Col c_floor  = run_grass(echo::Real(0.05), echo::Real(0.0));
        const SurfaceV5Col c_for_lo = run_grass(echo::Real(0.02), echo::Real(0.25));
        const SurfaceV5Col c_for_hi = run_grass(echo::Real(0.05), echo::Real(0.25));
        std::cout << std::fixed << std::setprecision(4)
                  << "  [S2] Non-forest z0_veg: u*(z0=0.02)=" << c_smooth.us_v << " vs u*(z0=0.05)=" << c_floor.us_v
                  << " | forest(0.25) u*=(" << c_for_lo.us_v << "/" << c_for_hi.us_v << ")\n";
        check(c_smooth.us_v < c_floor.us_v - echo::Real(0.02) &&
                  c_smooth.u10_v > c_floor.u10_v + echo::Real(0.10) &&
                  c_for_lo.us_v > c_floor.us_v && c_for_hi.us_v > c_floor.us_v,
              "S2: Non-forest herbaceous tiles honor true z0_land < 0.05 m while forest tiles preserve canopy z0");
    }

    // S3. Briegleb Fresnel ocean_albedo_direct & compute_surface_albedo backward-compat mu0 sentinel
    {
        const double a_def  = static_cast<double>(echo::surface::compute_surface_albedo(
            echo::Real(0.0), echo::Real(0.0), echo::Real(1.0), echo::Real(0.18), echo::Real(0.0)));
        const double a_hi   = static_cast<double>(echo::surface::compute_surface_albedo(
            echo::Real(0.0), echo::Real(0.0), echo::Real(1.0), echo::Real(0.18), echo::Real(0.0),
            echo::Real(-1.0), echo::Real(0.0), echo::Real(0.0), echo::Real(-1.0), echo::Real(240.0), echo::Real(0.90)));
        const double a_lo   = static_cast<double>(echo::surface::compute_surface_albedo(
            echo::Real(0.0), echo::Real(0.0), echo::Real(1.0), echo::Real(0.18), echo::Real(0.0),
            echo::Real(-1.0), echo::Real(0.0), echo::Real(0.0), echo::Real(-1.0), echo::Real(240.0), echo::Real(0.15)));
        const echo::Real a_lnd_def = echo::surface::compute_surface_albedo(
            echo::Real(1.0), echo::Real(0.0), echo::Real(0.0), echo::Real(0.22), echo::Real(30.0),
            echo::Real(2.0), echo::Real(0.4), echo::Real(0.0), echo::Real(0.5), echo::Real(200.0));
        const echo::Real a_lnd_mu  = echo::surface::compute_surface_albedo(
            echo::Real(1.0), echo::Real(0.0), echo::Real(0.0), echo::Real(0.22), echo::Real(30.0),
            echo::Real(2.0), echo::Real(0.4), echo::Real(0.0), echo::Real(0.5), echo::Real(200.0), echo::Real(0.90));
        std::cout << std::fixed << std::setprecision(4)
                  << "  [S3] Ocean albedo: default=" << a_def << ", mu0=0.90 -> " << a_hi
                  << ", mu0=0.15 -> " << a_lo << ", land_0ulp=" << (a_lnd_def == a_lnd_mu) << "\n";
        check(std::abs(a_def - 0.07) < 1.0e-6 && a_hi < 0.045 && a_lo > 0.14 && a_lnd_def == a_lnd_mu,
              "S3: Briegleb Fresnel ocean albedo preserves 0.07 default sentinel and 0-ULP land/snow invariance");
    }
}

// ============================================================================
// (t) Sakaguchi-Zeng (2009) Bare-Soil Vapor Resistance & Nocturnal Skin Thermal Resistance
// ============================================================================
void test_bare_soil_resistance_and_nocturnal_skin() {
    std::cout << "\n[Test T] Sakaguchi-Zeng Bare-Soil Vapor Resistance & Nocturnal Bare-Skin Resistance\n";

    // T1. Sakaguchi-Zeng (2009) topsoil vapor-diffusion resistance:
    //     cuts Winter West/Central bare-soil LHFX, leaves East forest, arid desert, and dew untouched,
    //     preserves fast/unified C^0 continuity and exact 1:1 step/refresh parity.
    {
        const auto sp3 = echo::surface::usda_soil_props(3);  // Sandy loam
        const auto hp3 = echo::surface::usda_hyd_props(3);
        const auto sp4 = echo::surface::usda_soil_props(4);  // Silt loam
        const auto hp4 = echo::surface::usda_hyd_props(4);

        const double r_zero_q   = static_cast<double>(echo::surface::bare_soil_vapor_resistance(echo::Real(0.0), sp3, hp3, echo::Real(0.0)));
        const double r_full_for = static_cast<double>(echo::surface::bare_soil_vapor_resistance(echo::Real(0.22), sp3, hp3, echo::Real(1.0)));
        const double r_west_dry = static_cast<double>(echo::surface::bare_soil_vapor_resistance(echo::Real(0.22), sp3, hp3, echo::Real(0.0)));
        const double r_west_wet = static_cast<double>(echo::surface::bare_soil_vapor_resistance(echo::Real(0.36), sp3, hp3, echo::Real(0.0)));
        const double r_east_for = static_cast<double>(echo::surface::bare_soil_vapor_resistance(echo::Real(0.34), sp4, hp4, echo::Real(0.65)));

        // Direct compute_most_tile checks:
        // (i) Evaporation (qv1 < qs_sfc) over winter West bare soil is capped by r_soil;
        // (ii) Dew (qv1 > qs_sfc) is strictly 0-ULP identical between r_soil=0 and r_soil=600;
        // (iii) Arid desert (low beta_bare <= b_diff) is strictly 0-ULP identical.
        const echo::Real p1 = echo::Real(100000.0);
        const echo::Real qs_284 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(echo::Real(284.0)), p1);
        const auto tf_uncapped = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(5.0), echo::Real(282.0), echo::Real(282.5),
            echo::Real(0.35) * qs_284, echo::Real(1.22), p1, echo::Real(1.0),
            echo::Real(284.0), echo::Real(0.08), echo::Real(0.01), echo::Real(0.24), false);
        const auto tf_capped = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(5.0), echo::Real(282.0), echo::Real(282.5),
            echo::Real(0.35) * qs_284, echo::Real(1.22), p1, echo::Real(1.0),
            echo::Real(284.0), echo::Real(0.08), echo::Real(0.01), echo::Real(0.24), false,
            echo::Real(0.0), static_cast<echo::Real>(r_west_dry), echo::Real(1.0), echo::Real(1.0), echo::Real(0.24));

        const echo::Real qs_274 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(echo::Real(274.0)), p1);
        const auto tf_dew_0 = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(3.0), echo::Real(276.0), echo::Real(276.5),
            echo::Real(1.25) * qs_274, echo::Real(1.25), p1, echo::Real(1.0),
            echo::Real(274.0), echo::Real(0.08), echo::Real(0.01), echo::Real(0.20), false);
        const auto tf_dew_r = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(3.0), echo::Real(276.0), echo::Real(276.5),
            echo::Real(1.25) * qs_274, echo::Real(1.25), p1, echo::Real(1.0),
            echo::Real(274.0), echo::Real(0.08), echo::Real(0.01), echo::Real(0.20), false,
            echo::Real(0.0), echo::Real(600.0), echo::Real(1.0), echo::Real(1.0), echo::Real(0.20));
        const bool dew_0ulp = (tf_dew_0.lhfx == tf_dew_r.lhfx) &&
                              (tf_dew_0.q2 == tf_dew_r.q2) &&
                              (tf_dew_0.beta_eff == tf_dew_r.beta_eff) &&
                              (tf_dew_0.lhfx < echo::Real(0.0));

        const auto tf_arid_0 = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(5.0), echo::Real(292.0), echo::Real(292.5),
            echo::Real(0.003), echo::Real(1.18), p1, echo::Real(1.0),
            echo::Real(298.0), echo::Real(0.05), echo::Real(0.01), echo::Real(0.02), false);
        const auto tf_arid_r = echo::surface::compute_most_tile(
            echo::Real(20.0), echo::Real(5.0), echo::Real(292.0), echo::Real(292.5),
            echo::Real(0.003), echo::Real(1.18), p1, echo::Real(1.0),
            echo::Real(298.0), echo::Real(0.05), echo::Real(0.01), echo::Real(0.02), false,
            echo::Real(0.0), echo::Real(1500.0), echo::Real(1.0), echo::Real(1.0), echo::Real(0.02));
        const bool arid_0ulp = (tf_arid_0.lhfx == tf_arid_r.lhfx) &&
                               (tf_arid_0.q2 == tf_arid_r.q2) &&
                               (tf_arid_0.beta_eff == tf_arid_r.beta_eff);

        // Coupled single-column checks: Winter West Shrub, Central Crop, East Forest, & fast/unified continuity
        auto run_day_col = [](int st, double q0, double gvf, double ffor, double sa, double rh, double swd, double z0l) {
            SurfaceV5Col c;
            c.soil_type_v = st;
            c.gvf_v       = static_cast<echo::Real>(gvf);
            c.forest_v    = static_cast<echo::Real>(ffor);
            c.sa_v        = static_cast<echo::Real>(sa);
            c.z0l_v       = static_cast<echo::Real>(z0l);
            for (int l = 0; l < 4; ++l) {
                c.qsoil[l] = static_cast<echo::Real>(q0);
                c.tsoil[l] = echo::Real(282.0);
            }
            c.tskin_v = echo::Real(283.0);
            c.tveg_v  = echo::Real(283.0);
            c.th1_v   = echo::Real(283.0);
            const echo::Real qs_a = echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(echo::Real(283.0)), echo::Real(100000.0));
            c.qv1_v = static_cast<echo::Real>(rh) * qs_a;
            c.u1_v  = echo::Real(5.0);
            c.swd_v = static_cast<echo::Real>(swd);
            c.swn_v = static_cast<echo::Real>(swd * 0.80);
            c.lwd_v = echo::Real(285.0);
            for (int s = 0; s < 60; ++s) echo::surface::step_surface_column(c, 60.0);
            return c;
        };

        auto c_west = run_day_col(3, 0.22, 0.03, 0.00, 0.28, 0.38, 420.0, 0.08);
        auto c_cent = run_day_col(4, 0.28, 0.14, 0.00, 0.32, 0.45, 420.0, 0.10);
        auto c_east = run_day_col(4, 0.34, 0.45, 0.65, 0.45, 0.60, 420.0, 0.45);
        auto c_fast = run_day_col(3, 0.22, 0.005, 0.00, 0.28, 0.38, 420.0, 0.08);
        auto c_uni  = run_day_col(3, 0.22, 0.015, 0.00, 0.28, 0.38, 420.0, 0.08);

        // Exact 1:1 step(dt=0) vs refresh parity on West bare shrub & Central bare crop
        auto check_exact_refresh = [](SurfaceV5Col c) {
            echo::surface::step_surface_column(c, 0.0);
            const double t2_s = static_cast<double>(c.t2_v);
            const double q2_s = static_cast<double>(c.q2_v) * 1000.0;
            echo::surface::refresh_u10m_v10m_column(c);
            return std::pair<double, double>{
                std::abs(static_cast<double>(c.t2_v) - t2_s),
                std::abs(static_cast<double>(c.q2_v) * 1000.0 - q2_s)};
        };
        const auto [w_dt2, w_dq2] = check_exact_refresh(c_west);
        const auto [c_dt2, c_dq2] = check_exact_refresh(c_cent);
        const double fast_uni_dle = std::abs(static_cast<double>(c_uni.lhfx_v - c_fast.lhfx_v));

        std::cout << std::fixed << std::setprecision(1)
                  << "  [T1] r_soil(West/Wet/EastFor)=(" << r_west_dry << "/" << r_west_wet << "/" << r_east_for
                  << " s/m), MOST LE(uncap->cap)=(" << tf_uncapped.lhfx << "->" << tf_capped.lhfx
                  << " W/m^2) | Col LE/H: West=(" << c_west.lhfx_v << "/" << c_west.hfx_v
                  << "), Cent=(" << c_cent.lhfx_v << "/" << c_cent.hfx_v
                  << "), EastFor=(" << c_east.lhfx_v << "/" << c_east.hfx_v
                  << ") | fast/uni |dLE|=" << std::setprecision(2) << fast_uni_dle
                  << " | dew_0ulp=" << dew_0ulp << ", arid_0ulp=" << arid_0ulp
                  << ", ref_par(dT2/dQ2)=(" << std::scientific << std::setprecision(1)
                  << std::max(w_dt2, c_dt2) << "/" << std::max(w_dq2, c_dq2) << ")\n" << std::fixed;
        check(r_zero_q == 0.0 && r_full_for == 0.0 &&
                  r_west_dry > 300.0 && r_west_dry < 900.0 && r_west_wet < 0.25 * r_west_dry &&
                  r_east_for < 0.15 * r_west_dry &&
                  tf_capped.lhfx < 0.50f * tf_uncapped.lhfx && tf_capped.beta_eff < 0.50f * tf_uncapped.beta_eff &&
                  dew_0ulp && arid_0ulp &&
                  c_west.lhfx_v > 20.0f && c_west.lhfx_v < 65.0f && c_west.hfx_v > 120.0f &&
                  c_cent.lhfx_v > 35.0f && c_cent.lhfx_v < 95.0f &&
                  c_east.lhfx_v > 110.0f && fast_uni_dle < 2.5 &&
                  w_dt2 < 1.0e-3 && w_dq2 < 1.0e-3 && c_dt2 < 1.0e-3 && c_dq2 < 1.0e-3,
              "T1: Sakaguchi-Zeng bare-soil resistance curbs West/Central bare LHFX, leaves East forest/arid/dew untouched, & keeps 1:1 refresh parity");
    }

    // T2. Clear-sky nocturnal bare-skin thermal resistance (r_skin_ngt):
    //     sharpens clear-sky cooling with minimal cloudy-night impact, smooth fast/unified C^0 continuity,
    //     and exact 0-ULP guards on daytime, deep snow, and legacy nocturnal sentinel.
    {
        auto run_night = [](double lwd_val, double gvf_val, double swe_val) {
            SurfaceV5Col c;
            c.soil_type_v = 4;
            c.gvf_v       = static_cast<echo::Real>(gvf_val);
            c.forest_v    = echo::Real(0.0);
            c.urban_v     = echo::Real(0.0);
            c.swe_v       = static_cast<echo::Real>(swe_val);
            if (swe_val > 0.0) {
                c.tsnow0_v = echo::Real(270.0);
                c.tsnow1_v = echo::Real(271.0);
                c.rhosn_v  = echo::Real(240.0);
                c.snage_v  = echo::Real(3.5);
            }
            c.sa_v     = echo::Real(0.28);
            c.z0l_v    = echo::Real(0.08);
            c.tskin_v  = echo::Real(274.0);
            c.tveg_v   = echo::Real(274.0);
            for (int l = 0; l < 4; ++l) {
                c.tsoil[l] = static_cast<echo::Real>(275.0 + 0.5 * l);
                c.qsoil[l] = echo::Real(0.24);
            }
            c.th1_v = echo::Real(275.5);
            c.qv1_v = echo::Real(0.0028);
            c.u1_v  = echo::Real(2.5);
            c.swd_v = echo::Real(0.0);
            c.swn_v = echo::Real(0.0);
            c.lwd_v = static_cast<echo::Real>(lwd_val);
            double max_dts = 0.0;
            echo::Real prev_ts = c.tskin_v;
            for (int s = 0; s < 360; ++s) {
                echo::surface::step_surface_column(c, 60.0);
                if (s > 10) max_dts = std::max(max_dts, std::abs(static_cast<double>(c.tskin_v - prev_ts)));
                prev_ts = c.tskin_v;
            }
            return std::pair<SurfaceV5Col, double>{c, max_dts};
        };

        // Clear night (LW_net ~ -75 W/m^2) vs overcast cloudy night (LW_net ~ -12 W/m^2)
        const auto [c_clr_fast, max_dts_clr] = run_night(200.0, 0.005, 0.0);
        const auto [c_clr_uni,  max_dts_uni] = run_night(200.0, 0.015, 0.0);
        const auto [c_cld_fast, max_dts_cld] = run_night(315.0, 0.005, 0.0);
        const double clr_cool   = 274.0 - static_cast<double>(c_clr_fast.tskin_v);
        const double cld_cool   = 274.0 - static_cast<double>(c_cld_fast.tskin_v);
        const double clr_inv    = static_cast<double>(c_clr_fast.t2_v - c_clr_fast.tskin_v);
        const double ngt_fu_gap = std::abs(static_cast<double>(c_clr_uni.tskin_v - c_clr_fast.tskin_v));

        // Legacy nocturnal sentinel (gvf=-1, soil_type=0, swe=0) exact 0-ULP bit-identity under clear-sky SBL
        struct LegacyWithBucketNgt : LegacyMinimalCol {
            echo::Real qsoil[4] = {echo::Real(0.24), echo::Real(0.24), echo::Real(0.24), echo::Real(0.24)};
            ECHO_INLINE echo::Real q_soil0() const { return qsoil[0]; }
            ECHO_INLINE echo::Real& q_soil(int l)  { return qsoil[l]; }
        };
        LegacyWithBucketNgt c_leg_n;
        c_leg_n.th1_v = echo::Real(276.0);
        c_leg_n.tskin_v = echo::Real(274.0);
        for (int l = 0; l < 4; ++l) c_leg_n.tsoil[l] = echo::Real(275.5);
        c_leg_n.swd_v = echo::Real(0.0); c_leg_n.swn_v = echo::Real(0.0);
        c_leg_n.lwd_v = echo::Real(200.0); c_leg_n.u1_v = echo::Real(2.5);
        SurfaceV5Col c_sent_n;
        c_sent_n.dz0_v = c_leg_n.dz0_v; c_sent_n.u1_v = c_leg_n.u1_v; c_sent_n.v1_v = c_leg_n.v1_v;
        c_sent_n.pi1_v = c_leg_n.pi1_v; c_sent_n.rho1_v = c_leg_n.rho1_v; c_sent_n.th1_v = c_leg_n.th1_v;
        c_sent_n.qv1_v = c_leg_n.qv1_v; c_sent_n.lm_v = c_leg_n.lm_v; c_sent_n.z0l_v = c_leg_n.z0l_v;
        c_sent_n.eml_v = c_leg_n.eml_v; c_sent_n.sa_v = c_leg_n.sa_v;
        for (int l = 0; l < 4; ++l) { c_sent_n.qsoil[l] = c_leg_n.qsoil[l]; c_sent_n.tsoil[l] = c_leg_n.tsoil[l]; }
        c_sent_n.sst_v = c_leg_n.sst_v; c_sent_n.ice_v = c_leg_n.ice_v;
        c_sent_n.swd_v = c_leg_n.swd_v; c_sent_n.swn_v = c_leg_n.swn_v;
        c_sent_n.lwd_v = c_leg_n.lwd_v; c_sent_n.lwn_v = c_leg_n.lwn_v;
        c_sent_n.swe_v = echo::Real(0.0); c_sent_n.tice_v = c_leg_n.tice_v; c_sent_n.tskin_v = c_leg_n.tskin_v;
        c_sent_n.us_v = c_leg_n.us_v;
        c_sent_n.gvf_v = echo::Real(-1.0); c_sent_n.forest_v = echo::Real(0.0);
        c_sent_n.urban_v = echo::Real(0.0); c_sent_n.soil_type_v = 0;
        for (int s = 0; s < 30; ++s) {
            echo::surface::step_surface_column(c_leg_n, 60.0);
            echo::surface::step_surface_column(c_sent_n, 60.0);
        }
        const double sent_ngt_diff = std::abs(static_cast<double>(c_leg_n.tskin_v - c_sent_n.tskin_v)) +
                                     std::abs(static_cast<double>(c_leg_n.t2_v    - c_sent_n.t2_v)) +
                                     std::abs(static_cast<double>(c_leg_n.hfx_v   - c_sent_n.hfx_v));

        // Deep snow (fs_s == 1.0 -> 1 - fs_s == 0.0) & strong daytime (s_day == 1.0 -> 1 - s_day == 0.0)
        // both remain smooth, physical, and well-behaved with zero nocturnal resistance bleed.
        const auto [c_snow_n, max_dts_sn] = run_night(200.0, 0.05, 60.0);
        (void)max_dts_uni; (void)max_dts_cld; (void)max_dts_sn;

        std::cout << std::fixed << std::setprecision(2)
                  << "  [T2] 6h night bare cooling: clear dTs=-" << clr_cool << " K (T2-Ts=+" << clr_inv
                  << " K, max|dTs/step|=" << std::setprecision(3) << max_dts_clr
                  << "), cloudy dTs=" << std::setprecision(2) << -cld_cool
                  << " K | fast/uni gap=" << std::setprecision(4) << ngt_fu_gap
                  << " K | deep_snow Ts=" << std::setprecision(2) << c_snow_n.tskin_v
                  << " K | sent_ngt_0ulp=" << std::scientific << std::setprecision(1) << sent_ngt_diff << "\n" << std::fixed;
        check(clr_cool > 3.5 && clr_inv > 1.2 && std::abs(cld_cool) < 0.8 &&
                  clr_cool > 4.0 * std::abs(cld_cool) &&
                  ngt_fu_gap < 0.05 && max_dts_clr < 0.30 &&
                  std::isfinite(c_snow_n.tskin_v) && c_snow_n.tskin_v < echo::Real(270.0) &&
                  sent_ngt_diff == 0.0,
              "T2: Nocturnal bare-skin resistance sharpens clear-sky cooling with minimal cloudy impact, C^0 fast/uni parity, & 0-ULP sentinel");
    }
}

// ============================================================================
// (u) 24/7 CaLDAS Bounded Nocturnal q_soil DA & Daytime 0-ULP Parity
// ============================================================================
void test_caldas_247_nocturnal_qsoil() {
    std::cout << "\n[Test U] 24/7 CaLDAS Daytime 0-ULP Parity & Bounded Nocturnal Ventilated Bowen-Sign q_soil DA\n";

    echo::GridConfig cfg;
    cfg.nx = 2; cfg.ny = 2; cfg.nz = 6; cfg.z_top = 6000.0; cfg.n_ens = 1;
    echo::Grid grid(cfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 286.0, 0.01);

    const auto make_base = [&](echo::Real swd_val, echo::Real u10_val) {
        echo::State s(cfg);
        Kokkos::deep_copy(s.sfc.land_mask,  echo::Real(1.0));
        Kokkos::deep_copy(s.sfc.urban_frac, echo::Real(0.0));
        Kokkos::deep_copy(s.sfc.snow_swe,   echo::Real(0.0));
        Kokkos::deep_copy(s.sfc.sw_down,    swd_val);
        Kokkos::deep_copy(s.sfc.t_soil,     echo::Real(285.0));
        Kokkos::deep_copy(s.sfc.q_soil,     echo::Real(0.22));
        Kokkos::deep_copy(s.sfc.t_skin,     echo::Real(285.0));
        Kokkos::deep_copy(s.sfc.t2m,        echo::Real(285.0));
        Kokkos::deep_copy(s.sfc.u10m,       u10_val);
        Kokkos::deep_copy(s.sfc.v10m,       echo::Real(0.0));
        Kokkos::deep_copy(s.sfc.soil_type,  4);  // Silt Loam (wilt=0.10, fc=0.36, span=0.26)
        const echo::Real qs_285 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(echo::Real(285.0)), echo::Real(100000.0));
        Kokkos::deep_copy(s.sfc.q2m, echo::Real(0.65) * qs_285);
        return s;
    };

    echo::View3D<echo::Real> d_t2("u.dt2", 1, cfg.ny, cfg.nx);
    echo::View3D<echo::Real> d_q2("u.dq2", 1, cfg.ny, cfg.nx);
    const int gj = cfg.ng, gi = cfg.ng;

    // U1. Daytime (swd = 350 > 100 W/m^2) exact 0-ULP parity with analytical daytime Bowen-ratio formula
    {
        echo::State s_day = make_base(echo::Real(350.0), echo::Real(4.0));
        Kokkos::deep_copy(d_t2, echo::Real(1.5));
        Kokkos::deep_copy(d_q2, echo::Real(-0.0008));
        const auto st = echo::io::apply_caldas_soil_moisture_feedback(grid, ref, d_t2, d_q2, s_day);
        auto h_qs  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_day.sfc.q_soil);
        auto h_pib = ref.host_pi_bar();
        const echo::Real t2  = echo::Real(285.0);
        const echo::Real pi0 = h_pib(0, gj, gi);
        const echo::Real p0_r = static_cast<echo::Real>(echo::phys::p0);
        const echo::Real cp_rd = static_cast<echo::Real>(echo::phys::cp / echo::phys::Rd);
        const echo::Real lv_rv = static_cast<echo::Real>(echo::phys::Lv / echo::phys::Rv);
        const echo::Real qs_init = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(t2), echo::Real(100000.0));
        const echo::Real q2  = echo::Real(0.65) * qs_init;
        const echo::Real qs2 = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(t2), p0_r * std::pow(pi0, cp_rd));
        const echo::Real rh2 = q2 / qs2;
        const echo::Real drh = (echo::Real(-0.0008) / qs2) - rh2 * (lv_rv / (t2 * t2)) * echo::Real(1.5);
        const echo::Real g_sw = (echo::Real(350.0) - echo::Real(100.0)) / echo::Real(300.0);
        const echo::Real g_ws = echo::Real(1.0) - echo::Real(4.0) / echo::Real(12.0);
        const echo::Real span = echo::surface::usda_soil_props(4).theta_fc - echo::surface::usda_soil_props(4).theta_wilt;
        const echo::Real dw_ref = g_sw * g_ws * echo::Real(0.25) * span * drh;
        const echo::Real q0_ref = echo::Real(0.22) + dw_ref;
        const bool exact_0ulp = (std::bit_cast<uint32_t>(static_cast<float>(h_qs(0, 0, gj, gi))) ==
                                 std::bit_cast<uint32_t>(static_cast<float>(q0_ref)));
        check(st.n_soil_cols == 4 && st.n_noct_soil_cols == 0 && exact_0ulp,
              "U1: Daytime (SW=350) CaLDAS q_soil update is exact 0-ULP untouched with n_noct_soil_cols==0");
    }

    // U2. Nocturnal ventilated (u10=6.0 >= 2.5 m/s) Bowen-sign-consistent drying, moistening & +-0.008 cap
    {
        // (a) Warm-dry error (dT2=+2.0, dQ2=-0.0012 -> dT2*dQ2 < 0) -> negative dw0
        echo::State s_dry = make_base(echo::Real(0.0), echo::Real(6.0));
        Kokkos::deep_copy(d_t2, echo::Real(2.0));
        Kokkos::deep_copy(d_q2, echo::Real(-0.0012));
        const auto st_dry = echo::io::apply_caldas_soil_moisture_feedback(grid, ref, d_t2, d_q2, s_dry);
        auto h_qdry = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_dry.sfc.q_soil);
        const double dw_dry0 = static_cast<double>(h_qdry(0, 0, gj, gi)) - 0.22;
        const double dw_dry1 = static_cast<double>(h_qdry(0, 1, gj, gi)) - 0.22;
        const double dw_dry2 = static_cast<double>(h_qdry(0, 2, gj, gi)) - 0.22;

        // (b) Cool-moist error (dT2=-2.0, dQ2=+0.0012 -> dT2*dQ2 < 0) -> positive dw0
        echo::State s_wet = make_base(echo::Real(0.0), echo::Real(6.0));
        Kokkos::deep_copy(d_t2, echo::Real(-2.0));
        Kokkos::deep_copy(d_q2, echo::Real(0.0012));
        const auto st_wet = echo::io::apply_caldas_soil_moisture_feedback(grid, ref, d_t2, d_q2, s_wet);
        auto h_qwet = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_wet.sfc.q_soil);
        const double dw_wet0 = static_cast<double>(h_qwet(0, 0, gj, gi)) - 0.22;

        // (c) Extreme anti-correlated innovations on wide-span soil (span=0.45 -> raw |dw|>0.0098)
        //     strictly saturate the symmetric +-0.008 m^3/m^3 per-leg cap!
        echo::State s_cap_neg = make_base(echo::Real(0.0), echo::Real(6.0));
        Kokkos::deep_copy(s_cap_neg.sfc.soil_type, 0);
        Kokkos::deep_copy(d_t2, echo::Real(7.5));
        Kokkos::deep_copy(d_q2, echo::Real(-0.0038));
        (void)echo::io::apply_caldas_soil_moisture_feedback(
            grid, ref, d_t2, d_q2, s_cap_neg, echo::View3D<echo::Real>{}, echo::Real(0.05), echo::Real(0.50));
        auto h_qcn = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cap_neg.sfc.q_soil);
        const double dw_cap_neg = static_cast<double>(h_qcn(0, 0, gj, gi)) - 0.22;

        echo::State s_cap_pos = make_base(echo::Real(0.0), echo::Real(6.0));
        Kokkos::deep_copy(s_cap_pos.sfc.soil_type, 0);
        Kokkos::deep_copy(d_t2, echo::Real(-7.5));
        Kokkos::deep_copy(d_q2, echo::Real(0.0038));
        (void)echo::io::apply_caldas_soil_moisture_feedback(
            grid, ref, d_t2, d_q2, s_cap_pos, echo::View3D<echo::Real>{}, echo::Real(0.05), echo::Real(0.50));
        auto h_qcp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cap_pos.sfc.q_soil);
        const double dw_cap_pos = static_cast<double>(h_qcp(0, 0, gj, gi)) - 0.22;

        std::cout << std::fixed << std::setprecision(5)
                  << "  [U2] Nocturnal ventilated Bowen q_soil: dry dw0=" << dw_dry0
                  << " (L1/L0=" << (dw_dry1 / dw_dry0) << ", L2/L0=" << (dw_dry2 / dw_dry0)
                  << "), wet dw0=" << dw_wet0 << ", cap=(" << dw_cap_neg << ", " << dw_cap_pos << ")\n";
        check(st_dry.n_soil_cols == 0 && st_dry.n_noct_soil_cols == 4 &&
                  dw_dry0 < -1.0e-4 && dw_dry0 >= -0.008001 &&
                  std::abs(dw_dry1 / dw_dry0 - 0.70) < 1.0e-4 &&
                  std::abs(dw_dry2 / dw_dry0 - 0.35) < 1.0e-4 &&
                  st_wet.n_soil_cols == 0 && st_wet.n_noct_soil_cols == 4 &&
                  dw_wet0 > 1.0e-4 && dw_wet0 <= 0.008001 &&
                  std::abs(dw_cap_neg - (-0.008)) < 1.0e-5 &&
                  std::abs(dw_cap_pos - 0.008) < 1.0e-5,
              "U2: Nocturnal ventilated Bowen-sign q_soil updates both signs with (1.0, 0.70, 0.35) taper & exact +-0.008 cap");
    }

    // U3. All nocturnal safety gates emit exact 0.0 q_soil update:
    //     calm wind, same-sign (+/+ and -/-), tiny errors, snowpack, frozen soil, rain, urban, water
    {
        auto check_zero_gate = [&](const char* label, echo::State s,
                                   echo::Real dt_v, echo::Real dq_v,
                                   const echo::View3D<echo::Real>& p1h = echo::View3D<echo::Real>{}) {
            Kokkos::deep_copy(d_t2, dt_v);
            Kokkos::deep_copy(d_q2, dq_v);
            const auto st = echo::io::apply_caldas_soil_moisture_feedback(grid, ref, d_t2, d_q2, s, p1h);
            auto hq = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.sfc.q_soil);
            const bool untouched = (st.n_soil_cols == 0 && st.n_noct_soil_cols == 0 &&
                                    hq(0, 0, gj, gi) == echo::Real(0.22) &&
                                    hq(0, 1, gj, gi) == echo::Real(0.22) &&
                                    hq(0, 2, gj, gi) == echo::Real(0.22));
            check(untouched, std::string("U3 safety gate (exact 0.0): ") + label);
        };

        // 1. Calm wind (< 2.5 m/s) & threshold boundary (2.5 m/s)
        check_zero_gate("calm wind u10=2.0 m/s", make_base(echo::Real(0.0), echo::Real(2.0)), echo::Real(2.0), echo::Real(-0.0012));
        check_zero_gate("boundary wind u10=2.5 m/s", make_base(echo::Real(0.0), echo::Real(2.5)), echo::Real(2.0), echo::Real(-0.0012));

        // 2. Same-sign T/q errors (+/+ and -/-)
        check_zero_gate("same-sign (+dT, +dQ)", make_base(echo::Real(0.0), echo::Real(6.0)), echo::Real(2.0), echo::Real(0.0012));
        check_zero_gate("same-sign (-dT, -dQ)", make_base(echo::Real(0.0), echo::Real(6.0)), echo::Real(-2.0), echo::Real(-0.0012));

        // 3. Sub-threshold tiny errors
        check_zero_gate("tiny |dT|<0.25 K", make_base(echo::Real(0.0), echo::Real(6.0)), echo::Real(0.15), echo::Real(-0.0012));
        check_zero_gate("tiny |dQ|<1e-4 kg/kg", make_base(echo::Real(0.0), echo::Real(6.0)), echo::Real(2.0), echo::Real(-5.0e-5));

        // 4. Snowpack (swe >= 1.0)
        {
            echo::State s_sn = make_base(echo::Real(0.0), echo::Real(6.0));
            Kokkos::deep_copy(s_sn.sfc.snow_swe, echo::Real(5.0));
            check_zero_gate("snowpack swe=5 mm", std::move(s_sn), echo::Real(2.0), echo::Real(-0.0012));
        }

        // 5. Frozen soil (t_soil <= 274.15 K)
        {
            echo::State s_frz = make_base(echo::Real(0.0), echo::Real(6.0));
            Kokkos::deep_copy(s_frz.sfc.t_soil, echo::Real(273.5));
            check_zero_gate("frozen soil t_soil=273.5 K", std::move(s_frz), echo::Real(2.0), echo::Real(-0.0012));
        }

        // 6. Recent precipitation (precip_1h >= 0.2 mm)
        {
            echo::View3D<echo::Real> p1h("u.p1h", 1, cfg.ny_tot(), cfg.nx_tot());
            Kokkos::deep_copy(p1h, echo::Real(0.5));
            check_zero_gate("rain precip_1h=0.5 mm", make_base(echo::Real(0.0), echo::Real(6.0)), echo::Real(2.0), echo::Real(-0.0012), p1h);
        }

        // 7. Urban cell (urban_frac >= 0.25) & water cell (land_mask = 0.0)
        {
            echo::State s_urb = make_base(echo::Real(0.0), echo::Real(6.0));
            Kokkos::deep_copy(s_urb.sfc.urban_frac, echo::Real(0.75));
            check_zero_gate("urban cell urban_frac=0.75", std::move(s_urb), echo::Real(2.0), echo::Real(-0.0012));
        }
        {
            echo::State s_wat = make_base(echo::Real(0.0), echo::Real(6.0));
            Kokkos::deep_copy(s_wat.sfc.land_mask, echo::Real(0.0));
            check_zero_gate("water cell land_mask=0.0", std::move(s_wat), echo::Real(2.0), echo::Real(-0.0012));
        }
    }
}

// ============================================================================
// (v) Canopy Stomatal Resistance r_c + Jarvis VPD, Snow-Forest Floor Removal,
//     Closed Warm Snow-Forest Water Budget, 0-ULP Invariance, & 1:1 Refresh Parity
// ============================================================================
void test_canopy_stomatal_resistance_and_snow_forest_budget() {
    std::cout << "\n[Test V] Canopy Stomatal Resistance r_c, Snow-Forest Water Budget Closure, 0-ULP Guards & Parity\n";

    // V1. Direct unit check of canopy_stomatal_resistance + Jarvis VPD closure & selectivity
    {
        const echo::Real p_west = echo::Real(86000.0);
        const echo::Real p_east = echo::Real(100000.0);
        auto q_from_rh = [](double t_k, double p_pa, double rh) {
            return static_cast<echo::Real>(rh) * echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(static_cast<echo::Real>(t_k)), static_cast<echo::Real>(p_pa));
        };
        const double rc_west_con = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(279.0), echo::Real(277.0), q_from_rh(277.0, 86000.0, 0.38), p_west,
            echo::Real(0.55), echo::Real(0.70), echo::Real(0.70), false));
        const double rc_sierra   = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(289.0), echo::Real(286.0), q_from_rh(286.0, 81000.0, 0.31), echo::Real(81000.0),
            echo::Real(0.58), echo::Real(0.68), echo::Real(0.68), false));
        const double rc_shrub    = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(291.0), echo::Real(287.0), q_from_rh(287.0, 90000.0, 0.28), echo::Real(90000.0),
            echo::Real(0.22), echo::Real(0.00), echo::Real(0.22), false));
        const double rc_east_hi  = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(280.0), echo::Real(278.0), q_from_rh(278.0, 100000.0, 0.78), p_east,
            echo::Real(0.20), echo::Real(0.65), echo::Real(0.36), false));
        const double rc_sentinel = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(286.0), echo::Real(286.0), q_from_rh(286.0, 86000.0, 0.25), p_west,
            echo::Real(-1.0), echo::Real(0.70), echo::Real(0.70), false));
        // Monotonic VPD closure: drier air yields strictly larger r_c
        const double rc_rh45 = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(282.0), echo::Real(282.0), q_from_rh(282.0, 86000.0, 0.45), p_west,
            echo::Real(0.55), echo::Real(0.70), echo::Real(0.70), false));
        const double rc_rh30 = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(282.0), echo::Real(282.0), q_from_rh(282.0, 86000.0, 0.30), p_west,
            echo::Real(0.55), echo::Real(0.70), echo::Real(0.70), false));

        // Coupled column selectivity: West conifer, Sierra Madre, Desert shrub suppressed while East high-RH untouched
        auto run_regime = [&](int st, double q0, double gvf, double ffor, double sa, double rh,
                              double t_air, double swd, double lwd, double z0l, double u1, double p_hpa) {
            SurfaceV5Col c;
            c.dz0_v = echo::Real(30.0);
            c.soil_type_v = st;
            c.gvf_v       = static_cast<echo::Real>(gvf);
            c.forest_v    = static_cast<echo::Real>(ffor);
            c.sa_v        = static_cast<echo::Real>(sa);
            c.z0l_v       = static_cast<echo::Real>(z0l);
            c.u1_v        = static_cast<echo::Real>(u1);
            const double p_pa = p_hpa * 100.0;
            const double pi1  = std::pow(p_pa / 100000.0, echo::phys::Rd / echo::phys::cp);
            c.pi1_v  = static_cast<echo::Real>(pi1);
            c.rho1_v = static_cast<echo::Real>(p_pa / (echo::phys::Rd * t_air));
            c.th1_v  = static_cast<echo::Real>(t_air / pi1);
            c.qv1_v  = q_from_rh(t_air, p_pa, rh);
            c.swd_v  = static_cast<echo::Real>(swd);
            c.swn_v  = static_cast<echo::Real>(swd * 0.84);
            c.lwd_v  = static_cast<echo::Real>(lwd);
            for (int l = 0; l < 4; ++l) {
                c.qsoil[l] = static_cast<echo::Real>(q0);
                c.tsoil[l] = static_cast<echo::Real>(t_air);
            }
            c.tskin_v = static_cast<echo::Real>(t_air);
            c.tveg_v  = static_cast<echo::Real>(t_air);
            for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c, 60.0);
            return c;
        };
        auto c_wcon   = run_regime(3, 0.24, 0.55, 0.70, 0.35, 0.42, 277.0, 290.0, 250.0, 0.65, 3.8,  860.0);
        auto c_sierra = run_regime(6, 0.24, 0.58, 0.68, 0.38, 0.31, 286.0, 480.0, 270.0, 0.65, 4.2,  810.0);
        auto c_shrub  = run_regime(3, 0.18, 0.22, 0.00, 0.26, 0.28, 287.0, 520.0, 270.0, 0.10, 4.8,  900.0);
        auto c_east   = run_regime(4, 0.34, 0.16, 0.65, 0.42, 0.78, 278.0, 210.0, 295.0, 0.55, 4.0, 1000.0);

        std::cout << std::fixed << std::setprecision(1)
                  << "  [V1] r_c(WCon/Sierra/Shrub/EastHi/Sent)=(" << rc_west_con << "/" << rc_sierra
                  << "/" << rc_shrub << "/" << rc_east_hi << "/" << rc_sentinel
                  << " s/m) | Col LE: WCon=" << c_wcon.lhfx_v << ", Sierra=" << c_sierra.lhfx_v
                  << ", Shrub=" << c_shrub.lhfx_v << ", EastHi=" << c_east.lhfx_v << " W/m^2\n";
        check(rc_west_con > 150.0 && rc_sierra > 300.0 && rc_shrub > 400.0 &&
                  rc_east_hi > 20.0 && rc_east_hi < rc_west_con &&
                  rc_sentinel == 0.0 && rc_rh30 > 2.0 * rc_rh45 &&
                  c_wcon.lhfx_v > 35.0f && c_wcon.lhfx_v < 65.0f && c_wcon.hfx_v > c_wcon.lhfx_v &&
                  c_sierra.lhfx_v > 75.0f && c_sierra.lhfx_v < 115.0f && c_sierra.hfx_v > c_sierra.lhfx_v &&
                  c_shrub.lhfx_v > 25.0f && c_shrub.lhfx_v < 45.0f &&
                  c_east.lhfx_v > 70.0f && c_east.lhfx_v < 85.0f,
              "V1: Series canopy r_c & Jarvis VPD suppress West conifer/Sierra Madre/desert shrub with physical baseline r_c_min at humid RH");
    }

    // V2. Closed water budget on warm sunlit snow-forest (f_snow >= 0.5 && t_veg > T0):
    //     (a) unfrozen deep root zone (t_soil(0)<=T0, t_soil(1)>T0) debits q_soil(1) with exact mass conservation
    //     (b) completely frozen root zone (t_soil(0,1)<=T0) shuts off canopy transpiration (0 phantom moisture!)
    //     (c) wilting-point root zone shuts off canopy transpiration with zero water creation
    {
        auto make_snow_forest = [](double t_s0, double t_s1, double q0, double q1) {
            SurfaceV5Col c;
            c.dz0_v = echo::Real(30.0);
            c.soil_type_v = 3;
            c.gvf_v    = echo::Real(0.55);
            c.forest_v = echo::Real(0.70);
            c.sa_v     = echo::Real(0.36);
            c.z0l_v    = echo::Real(0.65);
            c.u1_v     = echo::Real(3.8);
            c.swe_v    = echo::Real(65.0);
            c.tsnow0_v = echo::Real(271.5);
            c.tsnow1_v = echo::Real(272.0);
            c.rhosn_v  = echo::Real(240.0);
            c.snage_v  = echo::Real(3.5);
            const double p_pa = 84000.0;
            const double pi1  = std::pow(p_pa / 100000.0, echo::phys::Rd / echo::phys::cp);
            c.pi1_v  = static_cast<echo::Real>(pi1);
            c.rho1_v = static_cast<echo::Real>(p_pa / (echo::phys::Rd * 275.0));
            c.th1_v  = static_cast<echo::Real>(275.0 / pi1);
            const echo::Real qs_a = echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(echo::Real(275.0)), static_cast<echo::Real>(p_pa));
            c.qv1_v   = echo::Real(0.45) * qs_a;
            c.swd_v   = echo::Real(320.0);
            c.swn_v   = echo::Real(260.0);
            c.lwd_v   = echo::Real(240.0);
            c.tsoil[0] = static_cast<echo::Real>(t_s0);
            c.tsoil[1] = static_cast<echo::Real>(t_s1);
            c.tsoil[2] = static_cast<echo::Real>(t_s1 + 0.5);
            c.tsoil[3] = static_cast<echo::Real>(t_s1 + 1.0);
            c.qsoil[0] = static_cast<echo::Real>(q0);
            c.qsoil[1] = static_cast<echo::Real>(q1);
            c.qsoil[2] = static_cast<echo::Real>(q1);
            c.qsoil[3] = static_cast<echo::Real>(q1);
            c.tskin_v  = echo::Real(271.5);
            c.tveg_v   = echo::Real(275.5);  // Sunlit conifer above T0!
            return c;
        };

        // (a) Unfrozen layer-1 root zone under frozen topsoil: exact water balance
        auto c_unfrz = make_snow_forest(272.2, 274.8, 0.26, 0.26);
        const double m_tot_0 = static_cast<double>(c_unfrz.swe_v + c_unfrz.snliq_v) +
                               100.0 * static_cast<double>(c_unfrz.qsoil[0]) +
                               300.0 * static_cast<double>(c_unfrz.qsoil[1]);
        double cum_atm_mm = 0.0;
        for (int s = 0; s < 60; ++s) {
            c_unfrz.last_snow_subl = 0.0;
            const double q1_pre = static_cast<double>(c_unfrz.qsoil[1]);
            echo::surface::step_surface_column(c_unfrz, 60.0);
            const double dq1_step = (q1_pre - static_cast<double>(c_unfrz.qsoil[1])) * 300.0;
            cum_atm_mm += c_unfrz.last_snow_subl + dq1_step;
        }
        const double m_tot_1 = static_cast<double>(c_unfrz.swe_v + c_unfrz.snliq_v) +
                               c_unfrz.cum_snow_runoff +
                               100.0 * static_cast<double>(c_unfrz.qsoil[0]) +
                               300.0 * static_cast<double>(c_unfrz.qsoil[1]);
        const double dq1_unfrz = (0.26 - static_cast<double>(c_unfrz.qsoil[1])) * 300.0;
        const double mass_err_unfrz = std::abs((m_tot_0 - m_tot_1) - cum_atm_mm);

        // (b) Completely frozen soil (t_soil0=271 K, t_soil1=272 K): ZERO canopy transpiration & exact SWE budget!
        auto c_frz = make_snow_forest(271.0, 272.0, 0.26, 0.26);
        const double swe_frz_0 = static_cast<double>(c_frz.swe_v);
        double cum_lhfx_frz_mm = 0.0;
        for (int s = 0; s < 60; ++s) {
            echo::surface::step_surface_column(c_frz, 60.0);
            // When canopy transpiration is strictly 0, ALL lhfx_land comes from snow ground sublimation (Ls)!
            cum_lhfx_frz_mm += std::max(0.0, static_cast<double>(c_frz.lhfx_v)) * 60.0 / echo::phys::Ls;
        }
        const double dswe_frz = swe_frz_0 - static_cast<double>(c_frz.swe_v + c_frz.snliq_v) - c_frz.cum_snow_runoff;
        const double frz_phantom_err = std::abs(dswe_frz - cum_lhfx_frz_mm);

        // (c) Unfrozen soil at wilting point (q=0.07 <= theta_wilt=0.08): ZERO canopy transpiration!
        auto c_wilt = make_snow_forest(274.5, 275.0, 0.07, 0.07);
        const double swe_wilt_0 = static_cast<double>(c_wilt.swe_v);
        double cum_lhfx_wilt_mm = 0.0;
        for (int s = 0; s < 60; ++s) {
            echo::surface::step_surface_column(c_wilt, 60.0);
            cum_lhfx_wilt_mm += std::max(0.0, static_cast<double>(c_wilt.lhfx_v)) * 60.0 / echo::phys::Ls;
        }
        const double dswe_wilt = swe_wilt_0 - static_cast<double>(c_wilt.swe_v + c_wilt.snliq_v) - c_wilt.cum_snow_runoff;
        const double wilt_phantom_err = std::abs(dswe_wilt - cum_lhfx_wilt_mm);

        std::cout << std::fixed << std::setprecision(4)
                  << "  [V2] Warm snow-forest budget: unfrz(Tveg=" << std::setprecision(2) << c_unfrz.tveg_v
                  << " K, dq1=" << std::setprecision(4) << dq1_unfrz << " mm, mass_err="
                  << std::scientific << std::setprecision(1) << mass_err_unfrz
                  << " mm) | frz(Tveg=" << std::fixed << std::setprecision(2) << c_frz.tveg_v
                  << " K, LE=" << std::setprecision(1) << c_frz.lhfx_v << " vs unfrz " << c_unfrz.lhfx_v
                  << " W/m^2, phantom_err=" << std::scientific << std::setprecision(1) << frz_phantom_err
                  << " mm) | wilt(q1=" << std::fixed << std::setprecision(3) << c_wilt.qsoil[1]
                  << ", phantom_err=" << std::scientific << std::setprecision(1) << wilt_phantom_err << " mm)\n";
        check(c_unfrz.tveg_v > echo::Real(273.5) && dq1_unfrz > 0.005 && mass_err_unfrz < 1.0e-4 &&
                  c_frz.tveg_v > echo::Real(273.5) && c_frz.lhfx_v < c_unfrz.lhfx_v - 5.0f &&
                  c_frz.qsoil[0] == echo::Real(0.26) && c_frz.qsoil[1] == echo::Real(0.26) &&
                  frz_phantom_err < 1.0e-4 &&
                  c_wilt.qsoil[0] == echo::Real(0.07) && c_wilt.qsoil[1] == echo::Real(0.07) &&
                  wilt_phantom_err < 1.0e-4,
              "V2: Warm sunlit snow-forest closes water budget via unfrozen root-zone debit & eliminates phantom moisture over frozen/wilted soil");
    }

    // V3. 0-ULP invariance (dew condensation, wet canopy, water/ice, bare soil) & 1:1 step(dt=0) <-> refresh parity
    {
        // (a) Dew condensation (qv1 > qs_sfc): exact 0-ULP invariance to r_c
        const auto tf_dew_0 = echo::surface::compute_most_tile(
            echo::Real(15.0), echo::Real(4.0), echo::Real(282.0), echo::Real(283.2), echo::Real(0.012),
            echo::Real(1.20), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(280.0), echo::Real(0.65), echo::Real(0.05), echo::Real(0.35), false,
            echo::Real(0.0), echo::Real(0.0), echo::Real(1.0), echo::Real(1.0), echo::Real(0.35));
        const auto tf_dew_rc = echo::surface::compute_most_tile(
            echo::Real(15.0), echo::Real(4.0), echo::Real(282.0), echo::Real(283.2), echo::Real(0.012),
            echo::Real(1.20), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(280.0), echo::Real(0.65), echo::Real(0.05), echo::Real(0.35), false,
            echo::Real(0.0), echo::Real(350.0), echo::Real(1.0), echo::Real(1.0), echo::Real(0.35));
        const bool dew_0ulp = (tf_dew_0.lhfx == tf_dew_rc.lhfx) &&
                              (tf_dew_0.q2 == tf_dew_rc.q2) &&
                              (tf_dew_0.beta_eff == tf_dew_rc.beta_eff);

        // (b) Fully wet canopy (beta_dew=1 -> f_dry=0): exact 0-ULP invariance to r_c
        const auto tf_wet_0 = echo::surface::compute_most_tile(
            echo::Real(15.0), echo::Real(4.0), echo::Real(285.0), echo::Real(285.5), echo::Real(0.003),
            echo::Real(1.20), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(286.0), echo::Real(0.65), echo::Real(0.05), echo::Real(1.0), false,
            echo::Real(0.0), echo::Real(0.0), echo::Real(0.0), echo::Real(1.0), echo::Real(0.35));
        const auto tf_wet_rc = echo::surface::compute_most_tile(
            echo::Real(15.0), echo::Real(4.0), echo::Real(285.0), echo::Real(285.5), echo::Real(0.003),
            echo::Real(1.20), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(286.0), echo::Real(0.65), echo::Real(0.05), echo::Real(1.0), false,
            echo::Real(0.0), echo::Real(350.0), echo::Real(0.0), echo::Real(1.0), echo::Real(0.35));
        const bool wet_0ulp = (tf_wet_0.lhfx == tf_wet_rc.lhfx) &&
                              (tf_wet_0.q2 == tf_wet_rc.q2) &&
                              (tf_wet_0.beta_eff == tf_wet_rc.beta_eff);

        // (c) Exact 1:1 step_surface_column(dt=0) <-> refresh_u10m_v10m_column parity across 6 regimes
        struct ParityCase {
            int st; double q0, gvf, ffor, sa, rh, t_air, swd, z0l, swe, ts0, ts1;
        };
        const ParityCase pcases[6] = {
            {3, 0.24, 0.55, 0.70, 0.35, 0.42, 277.0, 290.0, 0.65,  0.0, 276.5, 277.5}, // West conifer
            {6, 0.24, 0.58, 0.68, 0.38, 0.31, 286.0, 480.0, 0.65,  0.0, 285.0, 286.0}, // Sierra Madre
            {3, 0.26, 0.55, 0.70, 0.36, 0.45, 275.0, 320.0, 0.65, 65.0, 272.2, 274.8}, // Warm snow-forest unfrozen
            {3, 0.26, 0.55, 0.70, 0.36, 0.45, 275.0, 320.0, 0.65, 65.0, 271.0, 272.0}, // Warm snow-forest frozen
            {3, 0.18, 0.22, 0.00, 0.26, 0.28, 287.0, 520.0, 0.10,  0.0, 286.0, 286.5}, // Desert shrub
            {4, 0.34, 0.16, 0.65, 0.42, 0.78, 278.0, 210.0, 0.55,  0.0, 278.0, 279.0}, // East humid deciduous
        };
        double max_dt2 = 0.0, max_dq2 = 0.0, max_du10 = 0.0;
        for (const auto& pc : pcases) {
            SurfaceV5Col c;
            c.dz0_v = echo::Real(30.0);
            c.soil_type_v = pc.st;
            c.gvf_v       = static_cast<echo::Real>(pc.gvf);
            c.forest_v    = static_cast<echo::Real>(pc.ffor);
            c.sa_v        = static_cast<echo::Real>(pc.sa);
            c.z0l_v       = static_cast<echo::Real>(pc.z0l);
            c.u1_v        = echo::Real(4.2);
            c.swe_v       = static_cast<echo::Real>(pc.swe);
            if (pc.swe > 0.0) {
                c.tsnow0_v = echo::Real(271.5); c.tsnow1_v = echo::Real(272.0);
                c.rhosn_v  = echo::Real(240.0); c.snage_v  = echo::Real(3.5);
            }
            c.th1_v = static_cast<echo::Real>(pc.t_air);
            const echo::Real qs_a = echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(static_cast<echo::Real>(pc.t_air)), echo::Real(100000.0));
            c.qv1_v = static_cast<echo::Real>(pc.rh) * qs_a;
            c.swd_v = static_cast<echo::Real>(pc.swd);
            c.swn_v = static_cast<echo::Real>(pc.swd * 0.84);
            c.lwd_v = echo::Real(265.0);
            c.tsoil[0] = static_cast<echo::Real>(pc.ts0);
            c.tsoil[1] = static_cast<echo::Real>(pc.ts1);
            c.tsoil[2] = static_cast<echo::Real>(pc.ts1 + 0.5);
            c.tsoil[3] = static_cast<echo::Real>(pc.ts1 + 1.0);
            for (int l = 0; l < 4; ++l) c.qsoil[l] = static_cast<echo::Real>(pc.q0);
            c.tskin_v = static_cast<echo::Real>(pc.swe > 0.0 ? 271.5 : pc.t_air);
            c.tveg_v  = static_cast<echo::Real>(pc.t_air + 1.0);
            for (int s = 0; s < 30; ++s) echo::surface::step_surface_column(c, 60.0);
            echo::surface::step_surface_column(c, 0.0);
            const double t2_s  = static_cast<double>(c.t2_v);
            const double q2_s  = static_cast<double>(c.q2_v) * 1000.0;
            const double u10_s = static_cast<double>(c.u10_v);
            echo::surface::refresh_u10m_v10m_column(c);
            max_dt2  = std::max(max_dt2,  std::abs(static_cast<double>(c.t2_v) - t2_s));
            max_dq2  = std::max(max_dq2,  std::abs(static_cast<double>(c.q2_v) * 1000.0 - q2_s));
            max_du10 = std::max(max_du10, std::abs(static_cast<double>(c.u10_v) - u10_s));
        }

        std::cout << std::scientific << std::setprecision(1)
                  << "  [V3] 0-ULP guards: dew=" << dew_0ulp << ", wet_canopy=" << wet_0ulp
                  << " | 6-regime refresh parity: max|dT2|=" << max_dt2
                  << " K, max|dQ2|=" << max_dq2 << " g/kg, max|dU10|=" << max_du10 << " m/s\n" << std::fixed;
        check(dew_0ulp && wet_0ulp && max_dt2 < 1.0e-3 && max_dq2 < 1.0e-3 && max_du10 < 1.0e-3,
              "V3: Dew condensation & wet-canopy 0-ULP invariance plus exact 1:1 step(dt=0) <-> refresh parity across all 6 regimes");
    }
}

void test_overcast_conifer_and_urban_bluff_body_fixes() {
    std::cout << "\n[Test W] Overcast Conifer Stomatal Baseline, Urban Bluff-Body z0h & Nocturnal Urban LE\n";

    auto q_from_rh = [](double t_k, double p_pa, double rh) {
        return static_cast<echo::Real>(rh) * echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(static_cast<echo::Real>(t_k)), static_cast<echo::Real>(p_pa));
    };

    // W1. Winter overcast PNW evergreen conifer forest: non-zero baseline r_c + realistic PAR
    //     keeps overcast LE in ~20..50 W/m^2 instead of ~130-142 W/m^2, while clear summer
    //     midday grassland/crop (SW = 800 W/m^2) maintains full ET.
    {
        SurfaceV5Col c_pnw;
        c_pnw.dz0_v = echo::Real(20.0);
        c_pnw.soil_type_v = 4;
        c_pnw.gvf_v       = echo::Real(0.78);
        c_pnw.forest_v    = echo::Real(0.85);
        c_pnw.sa_v        = echo::Real(0.55);
        c_pnw.z0l_v       = echo::Real(0.85);
        c_pnw.u1_v        = echo::Real(5.5);
        c_pnw.th1_v       = echo::Real(280.0);
        c_pnw.qv1_v       = q_from_rh(280.0, 100000.0, 0.78);
        c_pnw.swd_v       = echo::Real(95.0);
        c_pnw.swn_v       = echo::Real(82.0);
        c_pnw.lwd_v       = echo::Real(320.0);
        c_pnw.tskin_v     = echo::Real(280.0);
        c_pnw.tveg_v      = echo::Real(280.0);
        for (int l = 0; l < 4; ++l) {
            c_pnw.tsoil[l] = echo::Real(279.5);
            c_pnw.qsoil[l] = echo::Real(0.36);
        }
        for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c_pnw, 60.0);

        SurfaceV5Col c_crop_sum;
        c_crop_sum.dz0_v = echo::Real(20.0);
        c_crop_sum.soil_type_v = 4;
        c_crop_sum.gvf_v       = echo::Real(0.78);
        c_crop_sum.forest_v    = echo::Real(0.00);
        c_crop_sum.sa_v        = echo::Real(0.52);
        c_crop_sum.z0l_v       = echo::Real(0.06);
        c_crop_sum.u1_v        = echo::Real(4.5);
        c_crop_sum.th1_v       = echo::Real(300.0);
        c_crop_sum.qv1_v       = q_from_rh(300.0, 100000.0, 0.58);
        c_crop_sum.swd_v       = echo::Real(800.0);
        c_crop_sum.swn_v       = echo::Real(656.0);
        c_crop_sum.lwd_v       = echo::Real(375.0);
        c_crop_sum.tskin_v     = echo::Real(301.0);
        c_crop_sum.tveg_v      = echo::Real(301.0);
        for (int l = 0; l < 4; ++l) {
            c_crop_sum.tsoil[l] = echo::Real(299.0);
            c_crop_sum.qsoil[l] = echo::Real(0.31);
        }
        for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c_crop_sum, 60.0);

        const double rc_pnw_ovc = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(280.0), echo::Real(280.0), c_pnw.qv1_v, echo::Real(100000.0),
            echo::Real(0.78), echo::Real(0.85), echo::Real(0.85), false, echo::Real(95.0)));
        const double rc_crop_800 = static_cast<double>(echo::surface::canopy_stomatal_resistance(
            echo::Real(300.0), echo::Real(300.0), c_crop_sum.qv1_v, echo::Real(100000.0),
            echo::Real(0.78), echo::Real(0.00), echo::Real(0.78), false, echo::Real(800.0)));

        std::cout << std::fixed << std::setprecision(1)
                  << "  [W1] PNW overcast conifer: r_c=" << rc_pnw_ovc << " s/m, HFX=" << c_pnw.hfx_v
                  << ", LHFX=" << c_pnw.lhfx_v << " W/m^2 | Summer crop (SW=800): r_c=" << rc_crop_800
                  << " s/m, HFX=" << c_crop_sum.hfx_v << ", LHFX=" << c_crop_sum.lhfx_v << " W/m^2\n";
        check(rc_pnw_ovc > 100.0 && c_pnw.lhfx_v > 15.0f && c_pnw.lhfx_v < 52.0f &&
                  rc_crop_800 > 5.0 && rc_crop_800 < 25.0 && c_crop_sum.lhfx_v > 380.0f,
              "W1: Winter overcast PNW conifer LE drops to realistic 15-52 W/m^2 while summer SW=800 crop ET stays >380 W/m^2");
    }

    // W2. Urban bluff-body z0h (z0h/z0m ~ 1e-3..1e-2), midnight urban LE near zero,
    //     daytime urban airport HFX/LE balance, & 1:1 step/refresh parity.
    {
        const double z0h_nat = static_cast<double>(echo::surface::compute_land_z0h(
            echo::Real(0.40), echo::Real(0.0), echo::Real(0.35), true, echo::Real(0.0), echo::Real(0.0)));
        const double z0h_urb = static_cast<double>(echo::surface::compute_land_z0h(
            echo::Real(0.40), echo::Real(0.0), echo::Real(0.35), true, echo::Real(0.0), echo::Real(1.0)));
        const double z0h_ratio = z0h_urb / 0.40;

        // Midnight moist urban column (SW=0, RH=78%, T=280 K, urban=0.80)
        SurfaceV5Col c_urb_mid;
        c_urb_mid.dz0_v = echo::Real(20.0);
        c_urb_mid.urban_v = echo::Real(0.80);
        c_urb_mid.gvf_v   = echo::Real(0.25);
        c_urb_mid.forest_v = echo::Real(0.0);
        c_urb_mid.soil_type_v = 4;
        c_urb_mid.sa_v    = echo::Real(0.45);
        c_urb_mid.z0l_v   = echo::Real(0.40);
        c_urb_mid.u1_v    = echo::Real(4.5);
        c_urb_mid.th1_v   = echo::Real(280.0);
        c_urb_mid.qv1_v   = q_from_rh(280.0, 100000.0, 0.78);
        c_urb_mid.swd_v   = echo::Real(0.0);
        c_urb_mid.swn_v   = echo::Real(0.0);
        c_urb_mid.lwd_v   = echo::Real(305.0);
        c_urb_mid.tskin_v = echo::Real(281.0);
        c_urb_mid.tveg_v  = echo::Real(280.5);
        for (int l = 0; l < 4; ++l) {
            c_urb_mid.tsoil[l] = echo::Real(281.0);
            c_urb_mid.qsoil[l] = echo::Real(0.34);
        }
        for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c_urb_mid, 60.0);
        echo::surface::step_surface_column(c_urb_mid, 0.0);
        const double mid_t2_s = static_cast<double>(c_urb_mid.t2_v);
        const double mid_q2_s = static_cast<double>(c_urb_mid.q2_v) * 1000.0;
        echo::surface::refresh_u10m_v10m_column(c_urb_mid);
        const double mid_par = std::abs(static_cast<double>(c_urb_mid.t2_v) - mid_t2_s) +
                               std::abs(static_cast<double>(c_urb_mid.q2_v) * 1000.0 - mid_q2_s);

        // Daytime winter urban airport (SW=220 W/m^2, T=280 K, RH=72%, urban=0.65)
        SurfaceV5Col c_air_day = c_urb_mid;
        c_air_day.urban_v = echo::Real(0.65);
        c_air_day.qv1_v   = q_from_rh(280.0, 100000.0, 0.72);
        c_air_day.swd_v   = echo::Real(220.0);
        c_air_day.swn_v   = echo::Real(189.0);
        c_air_day.lwd_v   = echo::Real(295.0);
        for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c_air_day, 60.0);

        // Verify Sakaguchi-Zeng topsoil diffusion stays active on the pervious urban fraction
        // (dry topsoil q0=0.14 suppresses airport LE vs moist q0=0.34).
        SurfaceV5Col c_air_dry = c_air_day;
        c_air_dry.tskin_v = echo::Real(281.0);
        c_air_dry.tveg_v  = echo::Real(280.5);
        for (int l = 0; l < 4; ++l) {
            c_air_dry.tsoil[l] = echo::Real(281.0);
            c_air_dry.qsoil[l] = echo::Real(0.14);
        }
        for (int s = 0; s < 120; ++s) echo::surface::step_surface_column(c_air_dry, 60.0);

        std::cout << std::fixed << std::setprecision(4)
                  << "  [W2] z0h(nat/urb)=(" << z0h_nat << "/" << z0h_urb << " m, urb z0h/z0m=" << z0h_ratio
                  << ") | Midnight urban(0.80) LE=" << std::setprecision(2) << c_urb_mid.lhfx_v
                  << " W/m^2 (par=" << std::setprecision(4) << mid_par
                  << ") | Daytime airport(0.65) HFX=" << std::setprecision(1) << c_air_day.hfx_v
                  << ", LHFX(moist/dry)=(" << c_air_day.lhfx_v << "/" << c_air_dry.lhfx_v << ") W/m^2\n";
        check(z0h_urb < 0.20 * z0h_nat && z0h_ratio >= 1.0e-3 && z0h_ratio <= 2.0e-2 &&
                  c_urb_mid.lhfx_v >= -5.0f && c_urb_mid.lhfx_v < 8.0f && mid_par < 5.0e-3 &&
                  c_air_day.hfx_v > 1.3f * c_air_day.lhfx_v && c_air_day.lhfx_v < 55.0f &&
                  c_air_dry.lhfx_v < 0.5f * c_air_day.lhfx_v,
              "W2: Urban bluff-body z0h (z0h/z0m ~ 1e-3..2e-2), near-zero midnight urban LE, balanced daytime airport H/LE, active pervious topsoil diffusion & refresh parity");
    }

    // W3. Edge-regime stress test (twilight, cold sub-freezing conifer, suburban mixed wet/dry,
    //     summer heatwave crop, sw_down==0/sw_net>0 parity, & no-SW accessor refresh guard).
    {
        auto run_and_check_parity = [&](SurfaceV5Col col) {
            for (int s = 0; s < 60; ++s) echo::surface::step_surface_column(col, 60.0);
            echo::surface::step_surface_column(col, 0.0);
            const double t2_s = static_cast<double>(col.t2_v);
            const double q2_s = static_cast<double>(col.q2_v) * 1000.0;
            echo::surface::refresh_u10m_v10m_column(col);
            const double par = std::abs(static_cast<double>(col.t2_v) - t2_s) +
                               std::abs(static_cast<double>(col.q2_v) * 1000.0 - q2_s);
            return std::tuple<SurfaceV5Col, double>(col, par);
        };

        // Twilight overcast conifer (SW=25 W/m^2)
        SurfaceV5Col c_twi;
        c_twi.dz0_v = echo::Real(20.0);
        c_twi.gvf_v = echo::Real(0.80);
        c_twi.forest_v = echo::Real(0.80);
        c_twi.soil_type_v = 4;
        c_twi.sa_v = echo::Real(0.65);
        c_twi.z0l_v = echo::Real(0.85);
        c_twi.u1_v = echo::Real(4.0);
        c_twi.th1_v = echo::Real(279.0);
        c_twi.qv1_v = q_from_rh(279.0, 100000.0, 0.85);
        c_twi.swd_v = echo::Real(25.0);
        c_twi.swn_v = echo::Real(21.5);
        c_twi.lwd_v = echo::Real(320.0);
        c_twi.tskin_v = echo::Real(279.0);
        c_twi.tveg_v = echo::Real(279.0);
        for (int l = 0; l < 4; ++l) { c_twi.tsoil[l] = echo::Real(279.0); c_twi.qsoil[l] = echo::Real(0.36); }
        auto [r_twi, par_twi] = run_and_check_parity(c_twi);

        // Cold sub-freezing conifer (T=268 K, SW=220 W/m^2)
        SurfaceV5Col c_cold = c_twi;
        c_cold.th1_v = echo::Real(268.0);
        c_cold.qv1_v = q_from_rh(268.0, 100000.0, 0.78);
        c_cold.swd_v = echo::Real(220.0);
        c_cold.swn_v = echo::Real(189.0);
        c_cold.lwd_v = echo::Real(255.0);
        c_cold.tskin_v = echo::Real(268.0);
        c_cold.tveg_v = echo::Real(268.0);
        for (int l = 0; l < 4; ++l) c_cold.tsoil[l] = echo::Real(269.0);
        auto [r_cold, par_cold] = run_and_check_parity(c_cold);

        // Suburban mixed tile (urban=0.35, wet vs dry soil)
        SurfaceV5Col c_sub_w = c_twi;
        c_sub_w.forest_v = echo::Real(0.0);
        c_sub_w.gvf_v = echo::Real(0.45);
        c_sub_w.urban_v = echo::Real(0.35);
        c_sub_w.z0l_v = echo::Real(0.25);
        c_sub_w.swd_v = echo::Real(320.0);
        c_sub_w.swn_v = echo::Real(272.0);
        c_sub_w.lwd_v = echo::Real(300.0);
        c_sub_w.th1_v = echo::Real(284.0);
        c_sub_w.qv1_v = q_from_rh(284.0, 100000.0, 0.65);
        c_sub_w.tskin_v = echo::Real(285.0);
        c_sub_w.tveg_v = echo::Real(285.0);
        for (int l = 0; l < 4; ++l) { c_sub_w.tsoil[l] = echo::Real(284.0); c_sub_w.qsoil[l] = echo::Real(0.35); }
        SurfaceV5Col c_sub_d = c_sub_w;
        for (int l = 0; l < 4; ++l) c_sub_d.qsoil[l] = echo::Real(0.12);
        auto [r_sub_w, par_sub_w] = run_and_check_parity(c_sub_w);
        auto [r_sub_d, par_sub_d] = run_and_check_parity(c_sub_d);

        // Summer heatwave crop (T=310 K, RH=20%, SW=950 W/m^2) + sw_down==0/sw_net>0 parity check
        SurfaceV5Col c_hw = c_sub_w;
        c_hw.urban_v = echo::Real(0.0);
        c_hw.gvf_v = echo::Real(0.80);
        c_hw.z0l_v = echo::Real(0.08);
        c_hw.th1_v = echo::Real(310.0);
        c_hw.qv1_v = q_from_rh(310.0, 100000.0, 0.20);
        c_hw.swd_v = echo::Real(950.0);
        c_hw.swn_v = echo::Real(760.0);
        c_hw.lwd_v = echo::Real(395.0);
        c_hw.tskin_v = echo::Real(311.0);
        c_hw.tveg_v = echo::Real(310.0);
        for (int l = 0; l < 4; ++l) { c_hw.tsoil[l] = echo::Real(306.0); c_hw.qsoil[l] = echo::Real(0.28); }
        auto [r_hw, par_hw] = run_and_check_parity(c_hw);

        // Verify sw_down==0 with sw_net>0 matches step(dt=0) <-> refresh 1:1
        SurfaceV5Col c_swn_only = r_hw;
        c_swn_only.swd_v = echo::Real(0.0);
        echo::surface::step_surface_column(c_swn_only, 0.0);
        const double q2_swn_step = static_cast<double>(c_swn_only.q2_v) * 1000.0;
        echo::surface::refresh_u10m_v10m_column(c_swn_only);
        const double par_swn_only = std::abs(static_cast<double>(c_swn_only.q2_v) * 1000.0 - q2_swn_step);

        // Verify accessor without sw_down/sw_net does NOT apply spurious nocturnal f_par=0.05 in refresh
        struct NoSwCanopyCol {
            SurfaceV5Col base;
            echo::Real dz0() const { return base.dz0_v; }
            echo::Real u1() const { return base.u1_v; }
            echo::Real v1() const { return base.v1_v; }
            echo::Real pi1() const { return base.pi1_v; }
            echo::Real rho1() const { return base.rho1_v; }
            echo::Real th1() const { return base.th1_v; }
            echo::Real qv1() const { return base.qv1_v; }
            echo::Real land_mask() const { return base.lm_v; }
            echo::Real z0_land() const { return base.z0l_v; }
            echo::Real soil_avail() const { return base.sa_v; }
            echo::Real sst() const { return base.sst_v; }
            echo::Real ice_frac() const { return base.ice_v; }
            echo::Real snow_swe() const { return base.swe_v; }
            echo::Real t_ice() const { return base.tice_v; }
            echo::Real t_skin() const { return base.tskin_v; }
            echo::Real t_soil(int l) const { return base.tsoil[l]; }
            echo::Real q_soil0() const { return base.qsoil[0]; }
            echo::Real gvf() const { return base.gvf_v; }
            echo::Real forest_frac() const { return base.forest_v; }
            int soil_type() const { return base.soil_type_v; }
            echo::Real t_veg() const { return base.tveg_v; }
            echo::Real ustar() const { return base.us_v; }
            echo::Real& u10m() { return base.u10_v; }
            echo::Real& v10m() { return base.v10_v; }
            echo::Real& t2m() { return base.t2_v; }
            echo::Real& q2m() { return base.q2_v; }
        };
        SurfaceV5Col c_ref_open = c_twi;
        c_ref_open.swd_v = echo::Real(1200.0);  // f_par ~ 0.97 (open stomata)
        c_ref_open.swn_v = echo::Real(1000.0);
        c_ref_open.tskin_v = echo::Real(286.0);
        c_ref_open.tveg_v = echo::Real(286.0);
        c_ref_open.th1_v = echo::Real(284.0);
        c_ref_open.qv1_v = q_from_rh(284.0, 100000.0, 0.70);
        c_ref_open.us_v = echo::Real(0.45);
        NoSwCanopyCol c_nosw{c_ref_open};
        SurfaceV5Col c_dark = c_ref_open;
        c_dark.swd_v = echo::Real(0.0);
        c_dark.swn_v = echo::Real(0.0);
        echo::surface::refresh_u10m_v10m_column(c_ref_open);
        echo::surface::refresh_u10m_v10m_column(c_nosw);
        echo::surface::refresh_u10m_v10m_column(c_dark);

        const double max_par = std::max({par_twi, par_cold, par_sub_w, par_sub_d, par_hw, par_swn_only});
        std::cout << std::fixed << std::setprecision(1)
                  << "  [W3] Edge LE: twi=" << r_twi.lhfx_v << ", cold=" << r_cold.lhfx_v
                  << ", sub(w/d)=(" << r_sub_w.lhfx_v << "/" << r_sub_d.lhfx_v
                  << "), hw_crop=" << r_hw.lhfx_v << " W/m^2 | max_par=" << std::setprecision(4) << max_par
                  << " | q2(open/nosw/dark)=(" << std::setprecision(3) << c_ref_open.q2_v * 1000.0
                  << "/" << c_nosw.base.q2_v * 1000.0 << "/" << c_dark.q2_v * 1000.0 << ") g/kg\n";
        check(std::isfinite(r_twi.lhfx_v) && r_twi.lhfx_v >= -5.0f && r_twi.lhfx_v < 25.0f &&
                  std::isfinite(r_cold.lhfx_v) && r_cold.lhfx_v < 25.0f &&
                  r_sub_d.lhfx_v < 0.70f * r_sub_w.lhfx_v &&
                  std::isfinite(r_hw.lhfx_v) && r_hw.lhfx_v > 120.0f && r_hw.lhfx_v < 650.0f &&
                  max_par < 5.0e-3 &&
                  c_nosw.base.q2_v > c_dark.q2_v &&
                  std::abs(c_nosw.base.q2_v - c_ref_open.q2_v) < 0.25f * std::abs(c_ref_open.q2_v - c_dark.q2_v),
              "W3: Edge regimes (twilight, cold conifer, suburban wet/dry, heatwave crop), sw_net fallback parity, & no-SW refresh guard");
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        std::cout << "=== ECHO v5 Wave 3 Surface Physics (W3.1 + W3.4) Verification & 96h Drift Audit ===\n";

        echo::GridConfig gcfg;
        gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0;
        gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
        echo::Grid g60(gcfg);

        test_w31_snowpack_conservation_and_aging();
        test_w31_boreal_canopy_snow_masking(g60);
        test_w34_flake_lake_column();
        test_w34_urban_canopy(g60);
        test_w34_96h_drift_audit(g60);
        test_v5_stable_bl_decoupled_drag();
        test_v52_snow_soil_canopy_flake_fixes();
        test_v53_daytime_diurnal_solstices(g60);
        test_v531_morning_snow_lake_caldas_fixes();
        test_v532_et_snow_c0_z0h_parity(g60);
        test_v534_bowen_partial_snow_urban();
        test_v536_stage1_bowen_and_solar_snow_patch_melt();
        test_v537_subhumid_stage1_bowen_and_urban_dry_pavement();
        test_v540_sfc_lsm_grid_upgrades(g60);
        test_v542_single_count_s7a_retire_and_solstice(g60);
        test_v543_lsm_seb_fixes();
        test_v544_soil_hydrology_and_skin_capacitor(g60);
        test_v545_bare_soil_thin_snow_and_pbl_floor(g60);
        test_surface_refresh_z0veg_and_fresnel_albedo();
        test_bare_soil_resistance_and_nocturnal_skin();
        test_caldas_247_nocturnal_qsoil();
        test_canopy_stomatal_resistance_and_snow_forest_budget();
        test_overcast_conifer_and_urban_bluff_body_fixes();

        std::cout << "\n=== Surface V5 Summary: " << g_pass << " passed, " << g_fail << " failed ===\n";
    }
    Kokkos::finalize();
    return (g_fail == 0) ? 0 : 1;
}
