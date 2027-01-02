#pragma once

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

namespace echo_test_sfc {

inline int g_pass = 0;
inline int g_fail = 0;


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

inline void check(bool cond, const std::string& msg) {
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

inline void init_coupled_sounding(CoupledV5Col& col, const echo::Grid& g60,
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

inline void step_coupled_1d(CoupledV5Col& col, int doy, double utc_s, double dt,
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
// (a) 2-Layer Snowpack Conservation, Refreezing, Densification, Albedo, & 96h Zero Ringing
// ============================================================================

void test_v536_stage1_bowen_and_solar_snow_patch_melt();
void test_v537_subhumid_stage1_bowen_and_urban_dry_pavement();
void test_v540_sfc_lsm_grid_upgrades(const echo::Grid& g60);
void test_v542_single_count_s7a_retire_and_solstice(const echo::Grid& g60);
void test_v543_lsm_seb_fixes();
void test_v544_soil_hydrology_and_skin_capacitor(const echo::Grid& g60);
void test_v545_bare_soil_thin_snow_and_pbl_floor(const echo::Grid& g60);
void test_surface_refresh_z0veg_and_fresnel_albedo();
void test_bare_soil_resistance_and_nocturnal_skin();
void test_caldas_247_nocturnal_qsoil();
void test_canopy_stomatal_resistance_and_snow_forest_budget();
void test_overcast_conifer_and_urban_bluff_body_fixes();

}  // namespace echo_test_sfc
