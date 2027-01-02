#pragma once

#include "core/grid.hpp"
#include "core/map_projection.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_da.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"
#include "ensemble/stochastic.hpp"
#include "physics/microphysics/p3.hpp"
#include "physics/microphysics/p3_column.hpp"
#include "physics/radiation/radiation.hpp"
#include "physics/radiation/radiation_column.hpp"
#include "physics/surface/surface_column.hpp"
#include "physics/surface/surface_layer.hpp"
#include "physics/turbulence/pbl_column.hpp"
#include "physics/turbulence/pbl_tke.hpp"
#include "physics/turbulence/smagorinsky.hpp"

#include <Kokkos_Core.hpp>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace echo_test_phys {

inline int g_pass = 0;
inline int g_fail = 0;


// Value-copyable fixed-capacity column buffer with device-safe ECHO_INLINE indexing
// (avoids host-only std::vector::operator[] under GCC 11 / NVCC #20011-D and shallow-pointer aliasing).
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
    [[maybe_unused]] ECHO_INLINE bool empty() const { return n_ == 0; }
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
// 1. Conservative Delta-Eddington SW Radiation (R + T == 1 for omega0 == 1)
// ============================================================================
// ============================================================================
// 9. Clear-Sky LW Radiation Calibration (McClatchey) & Coupled Nocturnal/Diurnal Column Suite
// ============================================================================
struct StandalonePBLCol {
    int nz;
    ColVec<echo::Real> zs, zw, dzs, dzw;
    ColVec<echo::Real> thb, pib, rhob, u, v, pip_v;
    ColVec<echo::Real> thp_v, qv_v, qc_v, nc_v, tke_v, km_v, kh_v;
    echo::Real hfx_v = 0.0f, lhfx_v = 0.0f, ustar_v = 0.4f, pblh_v = 500.0f;
    echo::Real lat_sfc_v = static_cast<echo::Real>(echo::phys::Lv);

    [[maybe_unused]] ECHO_INLINE echo::Real z_sfc() const { return zw[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real z_s(int k) const { return zs[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real z_w(int k) const { return zw[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real dz_s(int k) const { return dzs[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real dz_w(int k) const { return dzw[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real th_bar(int k) const { return thb[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real pi_bar(int k) const { return pib[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real rho_bar(int k) const { return rhob[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real u_col(int k) const { return u[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real v_col(int k) const { return v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real pip(int k) const { return pip_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& thp(int k) { return thp_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& qv(int k) { return qv_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& qc(int k) { return qc_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& nc(int k) { return nc_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& tke(int k) { return tke_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& km(int k) { return km_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& kh(int k) { return kh_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real hfx() const { return hfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real lhfx() const { return lhfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real ustar() const { return ustar_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real latent_sfc() const { return lat_sfc_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& pblh() { return pblh_v; }
};

struct StandaloneMomCol {
    const echo::Real* rhob;
    const echo::Real* km_v;
    const echo::Real* dzs;
    const echo::Real* dzw;
    echo::Real* u;

    template <typename V1, typename V2, typename V3, typename V4, typename V5>
    StandaloneMomCol(const V1& r, const V2& km_in, const V3& ds, const V4& dw, V5& u_in)
        : rhob(r.data()), km_v(km_in.data()), dzs(ds.data()), dzw(dw.data()), u(u_in.data()) {}

    [[maybe_unused]] ECHO_INLINE echo::SolverReal rho(int k) const { return static_cast<echo::SolverReal>(rhob[k]); }
    [[maybe_unused]] ECHO_INLINE echo::SolverReal km(int k) const { return static_cast<echo::SolverReal>(km_v[k]); }
    [[maybe_unused]] ECHO_INLINE echo::SolverReal dz_s(int k) const { return static_cast<echo::SolverReal>(dzs[k]); }
    [[maybe_unused]] ECHO_INLINE echo::SolverReal dz_w(int k) const { return static_cast<echo::SolverReal>(dzw[k]); }
    [[maybe_unused]] ECHO_INLINE echo::Real& vel(int k) { return u[k]; }
};

struct StandaloneP3Col {
    int nz;
    ColVec<echo::Real> thp_v, pip_v, w_v;
    ColVec<echo::Real> qv_v, qc_v, nc_v, qr_v, nr_v;
    ColVec<echo::Real> qi_v, qir_v, bir_v, ni_v;
    ColVec<echo::Real> thb, pib, rhob, dzs;
    echo::Real pr_rain = 0.0f, pr_ice = 0.0f;
    echo::Real lf_v = 1.0f;

    [[maybe_unused]] ECHO_INLINE echo::Real& thp(int k) { return thp_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real  pip(int k) const { return pip_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real  w_half(int k) const { return w_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& qv(int k) { return qv_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& qc(int k) { return qc_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& nc(int k) { return nc_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& qr(int k) { return qr_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& nr(int k) { return nr_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& qi(int k) { return qi_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& qir(int k) { return qir_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& bir(int k) { return bir_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& ni(int k) { return ni_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real  th_bar(int k) const { return thb[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real  pi_bar(int k) const { return pib[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real  rho_bar(int k) const { return rhob[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real  dz_s(int k) const { return dzs[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real  land_frac() const { return lf_v; }
    [[maybe_unused]] ECHO_INLINE void add_precip_rain(echo::Real dmm) { pr_rain += dmm; }
    [[maybe_unused]] ECHO_INLINE void add_precip_ice(echo::Real dmm) { pr_ice += dmm; }
};

struct StandaloneSurfaceCol {
    echo::Real dz0_v = 40.0f, u1_v = 6.0f, v1_v = 0.0f;
    echo::Real pi1_v = 0.90f, rho1_v = 1.05f, th1_v = 290.0f, qv1_v = 0.005f;
    echo::Real lm_v = 1.0f, z0l_v = 0.15f, eml_v = 0.96f, sa_v = 0.45f, qs0_v = 0.28f;
    echo::Real sst_v = 285.0f, ice_v = 0.0f;
    echo::Real swn_v = 0.0f, lwd_v = 300.0f, lwn_v = 0.0f;
    echo::Real tsoil[4] = {295.0f, 294.0f, 293.0f, 292.0f};
    echo::Real swe_v = 0.0f, tice_v = 268.0f, tskin_v = 295.0f;
    echo::Real hfx_v = 0.0f, lhfx_v = 0.0f, us_v = 0.25f, tx_v = 0.0f, ty_v = 0.0f;
    echo::Real t2_v = 290.0f, q2_v = 0.005f, u10_v = 5.0f, v10_v = 0.0f;

    [[maybe_unused]] ECHO_INLINE echo::Real dz0() const { return dz0_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real u1() const { return u1_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real v1() const { return v1_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real pi1() const { return pi1_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real rho1() const { return rho1_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real th1() const { return th1_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real qv1() const { return qv1_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real land_mask() const { return lm_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real z0_land() const { return z0l_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real emiss_land() const { return eml_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real soil_avail() const { return sa_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real q_soil0() const { return qs0_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real sst() const { return sst_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real ice_frac() const { return ice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real sw_net() const { return swn_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real lw_down() const { return lwd_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lw_net() { return lwn_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_soil(int l) { return tsoil[l]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& snow_swe() { return swe_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_ice() { return tice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_skin() { return tskin_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& hfx() { return hfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lhfx() { return lhfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& ustar() { return us_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& taux() { return tx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& tauy() { return ty_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t2m() { return t2_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& q2m() { return q2_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& u10m() { return u10_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& v10m() { return v10_v; }
};

struct CoupledDiurnalCol {
    int nz = 60;
    ColVec<echo::Real> zs, zw, dzs, dzw;
    ColVec<echo::Real> thb, pib, rhob;
    ColVec<echo::Real> u, v, thp_v, pip_v, qv_v, qc_v, nc_v;
    ColVec<echo::Real> qi_v, qir_v, bir_v, ni_v;
    ColVec<echo::Real> tke_v, km_v, rad_v;

    echo::Real lat_v = 50.0f, lon_v = -100.0f;
    echo::Real lm_v = 1.0f, z0l_v = 0.05f, alb_v = 0.70f, eml_v = 0.96f;
    echo::Real sa_v = 0.35f, qs0_v = 0.25f, sst_v = 273.15f, ice_v = 0.0f;
    echo::Real slx_v = 0.0f, sly_v = 0.0f, svf_v = 1.0f;
    echo::Real swd_v = 0.0f, swn_v = 0.0f, lwd_v = 200.0f, lwn_v = -80.0f;
    echo::Real tsoil[4] = {268.0f, 270.0f, 272.0f, 273.0f};
    echo::Real swe_v = 60.0f, tice_v = 268.0f, tskin_v = 268.0f;
    echo::Real hfx_v = 0.0f, lhfx_v = 0.0f, us_v = 0.2f, tx_v = 0.0f, ty_v = 0.0f;
    echo::Real pblh_v = 200.0f, t2_v = 268.0f, q2_v = 0.0015f, u10_v = 3.0f, v10_v = 0.0f;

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
    [[maybe_unused]] ECHO_INLINE echo::Real dz0() const  { return dzs[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real u1() const   { return u[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real v1() const   { return v[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real pi1() const  { return pib[0] + pip_v[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real rho1() const { return rhob[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real th1() const  { return thb[0] + thp_v[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real qv1() const  { return qv_v[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real z0_land() const    { return z0l_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real soil_avail() const { return sa_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real q_soil0() const    { return qs0_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real sst() const        { return sst_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real sw_net() const     { return swn_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real lw_down() const    { return lwd_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lw_net()          { return lwn_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_soil(int l)     { return tsoil[l]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& snow_swe()        { return swe_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_ice()           { return tice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_skin()          { return tskin_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& hfx()             { return hfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lhfx()            { return lhfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& ustar()           { return us_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& taux()            { return tx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& tauy()            { return ty_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t2m()             { return t2_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& q2m()             { return q2_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& u10m()            { return u10_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& v10m()            { return v10_v; }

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

    [[maybe_unused]] double T_at(int k) const {
        return static_cast<double>(thb[k] + thp_v[k]) * static_cast<double>(pib[k] + pip_v[k]);
    }
    [[maybe_unused]] double T_interp(double z_m) const {
        if (z_m <= zs[0]) return T_at(0);
        for (int k = 1; k < nz; ++k) {
            if (zs[k] >= z_m) {
                double f = (z_m - zs[k - 1]) / std::max(1.0e-6, static_cast<double>(zs[k] - zs[k - 1]));
                return (1.0 - f) * T_at(k - 1) + f * T_at(k);
            }
        }
        return T_at(nz - 1);
    }
};

struct DiurnalMomCol {
    const echo::Real* rhob;
    const echo::Real* km_v;
    const echo::Real* dzs;
    const echo::Real* dzw;
    echo::Real* v_arr;

    template <typename V1, typename V2, typename V3, typename V4, typename V5>
    DiurnalMomCol(const V1& r, const V2& km_in, const V3& ds, const V4& dw, V5& v_in)
        : rhob(r.data()), km_v(km_in.data()), dzs(ds.data()), dzw(dw.data()), v_arr(v_in.data()) {}

    [[maybe_unused]] ECHO_INLINE echo::SolverReal rho(int k) const  { return static_cast<echo::SolverReal>(rhob[k]); }
    [[maybe_unused]] ECHO_INLINE echo::SolverReal km(int k) const   { return static_cast<echo::SolverReal>(km_v[k]); }
    [[maybe_unused]] ECHO_INLINE echo::SolverReal dz_s(int k) const { return static_cast<echo::SolverReal>(dzs[k]); }
    [[maybe_unused]] ECHO_INLINE echo::SolverReal dz_w(int k) const { return static_cast<echo::SolverReal>(dzw[k]); }
    [[maybe_unused]] ECHO_INLINE echo::Real& vel(int k)             { return v_arr[k]; }
};

inline void init_stretched_60_metrics(CoupledDiurnalCol& col, const echo::Grid& g60) {
    const int nz = g60.cfg.nz;
    const int ng = g60.cfg.ng;
    auto h_zs  = g60.host_z_s();
    auto h_zw  = g60.host_z_w();
    auto h_dzs = g60.host_dz_s();
    auto h_dzw = g60.host_dz_w();
    col.nz = nz;
    col.zs.resize(nz); col.dzs.resize(nz);
    col.zw.resize(nz + 1); col.dzw.resize(nz + 1);
    for (int k = 0; k < nz; ++k) {
        col.zs[k]  = h_zs(k, ng, ng);
        col.dzs[k] = h_dzs(k, ng, ng);
    }
    for (int k = 0; k <= nz; ++k) {
        col.zw[k]  = h_zw(k, ng, ng);
        col.dzw[k] = h_dzw(k, ng, ng);
    }
    col.thb.assign(nz, 280.0f);
    col.pib.assign(nz, 1.0f);
    col.rhob.assign(nz, 1.2f);
    col.u.assign(nz, 0.0f);
    col.v.assign(nz, 0.0f);
    col.thp_v.assign(nz, 0.0f);
    col.pip_v.assign(nz, 0.0f);
    col.qv_v.assign(nz, 0.0f);
    col.qc_v.assign(nz, 0.0f);
    col.nc_v.assign(nz, 0.0f);
    col.qi_v.assign(nz, 0.0f);
    col.qir_v.assign(nz, 0.0f);
    col.bir_v.assign(nz, 0.0f);
    col.ni_v.assign(nz, 0.0f);
    col.tke_v.assign(nz, 0.05f);
    col.km_v.assign(nz, 0.5f);
    col.rad_v.assign(nz, 0.0f);
}

inline void init_mcclatchey_col(CoupledDiurnalCol& col, const echo::Grid& g60,
                         const std::vector<double>& z_km,
                         const std::vector<double>& p_hpa,
                         const std::vector<double>& t_k,
                         const std::vector<double>& rhov_gm3) {
    init_stretched_60_metrics(col, g60);
    const int ntab = static_cast<int>(z_km.size());
    auto interp_lin = [&](double zk, const std::vector<double>& y) {
        if (zk <= z_km.front()) return y.front();
        if (zk >= z_km.back())  return y.back();
        for (int i = 1; i < ntab; ++i) {
            if (z_km[i] >= zk) {
                double f = (zk - z_km[i - 1]) / (z_km[i] - z_km[i - 1]);
                return (1.0 - f) * y[i - 1] + f * y[i];
            }
        }
        return y.back();
    };
    auto interp_log = [&](double zk, const std::vector<double>& y) {
        if (zk <= z_km.front()) return y.front();
        if (zk >= z_km.back())  return y.back();
        for (int i = 1; i < ntab; ++i) {
            if (z_km[i] >= zk) {
                double f = (zk - z_km[i - 1]) / (z_km[i] - z_km[i - 1]);
                return std::exp((1.0 - f) * std::log(std::max(1.0e-12, y[i - 1])) +
                                f * std::log(std::max(1.0e-12, y[i])));
            }
        }
        return y.back();
    };
    const double rd_cp = echo::phys::Rd / echo::phys::cp;
    for (int k = 0; k < col.nz; ++k) {
        double zk   = static_cast<double>(col.zs[k]) * 1.0e-3;
        double pk   = interp_log(zk, p_hpa) * 100.0;
        double tk   = interp_lin(zk, t_k);
        double rv_g = interp_log(zk, rhov_gm3);
        double pik  = std::pow(pk / echo::phys::p0, rd_cp);
        double rhok = pk / (echo::phys::Rd * tk);
        double qvk  = std::max(0.0, (rv_g * 1.0e-3) / rhok);
        col.pib[k]  = static_cast<echo::Real>(pik);
        col.thb[k]  = static_cast<echo::Real>(tk / pik);
        col.rhob[k] = static_cast<echo::Real>(rhok);
        col.qv_v[k] = static_cast<echo::Real>(qvk);
        col.tke_v[k] = 0.01f;
    }
    col.lm_v = 1.0f;
    col.swe_v = 0.0f;
    col.eml_v = 1.0f;  // Blackbody surface for exact ICRCCM LW_dn / OLR reference
    col.tskin_v = static_cast<echo::Real>(t_k.front());
    col.lat_v = 50.0f;
    col.lon_v = -100.0f;
}

inline double compute_olr_from_col(const CoupledDiurnalCol& col) {
    // At night (SW = 0): F_net[k+1] - F_net[k] = rho*dz*cp*pi*dth_dt, F_net[0] = lw_net, F_net[nz] = -OLR
    double sum_df = 0.0;
    for (int k = 0; k < col.nz; ++k) {
        double pik = static_cast<double>(col.pib[k] + col.pip_v[k]);
        sum_df += static_cast<double>(col.rhob[k]) * static_cast<double>(col.dzs[k]) *
                  echo::phys::cp * pik * static_cast<double>(col.rad_v[k]);
    }
    return -(static_cast<double>(col.lwn_v) + sum_df);
}

inline void init_winter_sounding(CoupledDiurnalCol& col, const echo::Grid& g60,
                          double t_sfc, double rh_sfc, double u_geo,
                          double lat_deg, double lon_deg,
                          double swe_mm, double z0_m, double alb, double emiss,
                          double soil_avail, double q_soil0,
                          const double t_soil_init[4]) {
    init_stretched_60_metrics(col, g60);
    col.lat_v = static_cast<echo::Real>(lat_deg);
    col.lon_v = static_cast<echo::Real>(lon_deg);
    col.lm_v  = 1.0f;
    col.swe_v = static_cast<echo::Real>(swe_mm);
    col.z0l_v = static_cast<echo::Real>(z0_m);
    col.alb_v = static_cast<echo::Real>(alb);
    col.eml_v = static_cast<echo::Real>(emiss);
    col.sa_v  = static_cast<echo::Real>(soil_avail);
    col.qs0_v = static_cast<echo::Real>(q_soil0);
    col.tskin_v = static_cast<echo::Real>(t_sfc);
    for (int l = 0; l < 4; ++l) col.tsoil[l] = static_cast<echo::Real>(t_soil_init[l]);

    // Hydrostatic integration from p_sfc = 101325 Pa with realistic winter lapse & tropopause at 10.5 km
    const double rd_cp = echo::phys::Rd / echo::phys::cp;
    const double pi_sfc = std::pow(101325.0 / echo::phys::p0, rd_cp);
    double pi_cur = pi_sfc;
    double z_prev = 0.0;
    for (int k = 0; k < col.nz; ++k) {
        double z = static_cast<double>(col.zs[k]);
        double th_k = 0.0;
        if (z <= 2000.0) {
            th_k = (t_sfc / pi_sfc) + 0.0035 * z;
        } else if (z <= 10500.0) {
            th_k = (t_sfc / pi_sfc) + 7.0 + 0.0045 * (z - 2000.0);
        } else {
            // Isothermal stratosphere above 10.5 km
            double th_trop = (t_sfc / pi_sfc) + 7.0 + 0.0045 * 8500.0;
            th_k = th_trop * std::exp((echo::phys::g / (echo::phys::cp * 218.0)) * (z - 10500.0));
        }
        double dz_step = z - z_prev;
        // Two-step hydrostatic Exner update
        double pi_mid = std::max(0.15, pi_cur - (echo::phys::g / (echo::phys::cp * th_k)) * dz_step);
        double tk = std::max(210.0, th_k * pi_mid);
        double pk = echo::phys::p0 * std::pow(pi_mid, 1.0 / rd_cp);
        double rh_k = (z <= 10500.0) ? (rh_sfc * std::exp(-z / 6500.0)) : 0.02;
        double qs_k = static_cast<double>(echo::radiation::qsat_liquid(static_cast<echo::Real>(tk),
                                                                       static_cast<echo::Real>(pk)));
        double qv_k = std::max(3.0e-6, rh_k * qs_k);
        double thv_k = th_k * (1.0 + echo::phys::rv_rd_m1 * qv_k);
        pi_cur = std::max(0.15, pi_cur - (echo::phys::g / (echo::phys::cp * thv_k)) * dz_step);
        pk = echo::phys::p0 * std::pow(pi_cur, 1.0 / rd_cp);
        tk = th_k * pi_cur;
        double rhok = pk / (echo::phys::Rd * tk * (1.0 + echo::phys::rv_rd_m1 * qv_k));

        col.thb[k]  = static_cast<echo::Real>(th_k);
        col.pib[k]  = static_cast<echo::Real>(pi_cur);
        col.rhob[k] = static_cast<echo::Real>(rhok);
        col.qv_v[k] = static_cast<echo::Real>(qv_k);
        col.u[k]    = static_cast<echo::Real>(u_geo);
        col.v[k]    = 0.0f;
        col.tke_v[k] = 0.05f;
        z_prev = z;
    }
    col.t2_v = static_cast<echo::Real>(t_sfc);
    col.q2_v = col.qv_v[0];
    col.u10_v = static_cast<echo::Real>(0.8 * u_geo);
    col.v10_v = 0.0f;
}

struct DiurnalRunStats {
    double tskin_0 = 0.0, tskin_end = 0.0, tskin_min = 1e9, tskin_max = -1e9;
    double t2m_0 = 0.0, t2m_end = 0.0, t2m_min = 1e9, t2m_max = -1e9, t2m_midday_max = -1e9;
    double tk0_end = 0.0, t150_end = 0.0;
    double lwd_0 = 0.0, lwd_end = 0.0, lwn_0 = 0.0, lwn_end = 0.0;
    double swd_max = 0.0;
    double hfx_end = 0.0, kh0_end = 0.0, pblh_end = 0.0, u10_end = 0.0;
    double max_step_dtskin = 0.0;
    double max_t2m_bound_err = 0.0;
    bool all_finite = true;
};

inline DiurnalRunStats run_coupled_column(CoupledDiurnalCol& col, int doy, double utc_start_s,
                                   int n_hours, double u_geo, const std::string& label,
                                   bool keep_cloud_fixed = false) {
    const double dt = 60.0;
    const int n_steps = n_hours * 60;
    const double f_cor = 1.0e-4;  // Mid-latitude Coriolis [s^-1]
    std::vector<echo::Real> qc_fixed = col.qc_v;

    // Initial radiation & surface diagnostics at t = 0
    echo::radiation::compute_radiation_column(col, col.nz, doy, utc_start_s, true, true);
    echo::surface::refresh_u10m_v10m_column(col);

    DiurnalRunStats st;
    st.tskin_0 = col.tskin_v;
    st.t2m_0   = col.t2_v;
    st.lwd_0   = col.lwd_v;
    st.lwn_0   = col.lwn_v;

    std::cout << "  --- " << label << " ---\n";
    std::cout << std::fixed << std::setprecision(2)
              << "    t= 0h: Tskin=" << col.tskin_v << " T2m=" << col.t2_v
              << " Tk0=" << col.T_at(0) << " T150=" << col.T_interp(150.0)
              << " LWdn=" << col.lwd_v << " LWnet=" << col.lwn_v
              << " SWdn=" << col.swd_v << "\n";

    echo::Real prev_tskin = col.tskin_v;
    for (int step = 1; step <= n_steps; ++step) {
        double sim_t = (step - 1) * dt;
        if ((step - 1) % 5 == 0) {  // rad_dt = 300 s
            echo::radiation::compute_radiation_column(col, col.nz, doy, utc_start_s + sim_t, true, true);
            st.swd_max = std::max(st.swd_max, static_cast<double>(col.swd_v));
        }

        echo::surface::step_surface_column(col, dt, 0.0f);
        echo::turbulence::step_pbl_scalars_and_tke_column(col, col.nz, dt, 2000.0f, true, true);

        // Implicit momentum diffusion + scalar surface drag conductance (mirrors pbl_tke.cpp)
        double spd0 = std::hypot(static_cast<double>(col.u[0]), static_cast<double>(col.v[0]));
        double tmag = std::hypot(static_cast<double>(col.tx_v), static_cast<double>(col.ty_v));
        double c_drag = (spd0 > 0.05) ? (tmag / spd0) : 0.0;
        DiurnalMomCol ucol{col.rhob, col.km_v, col.dzs, col.dzw, col.u};
        DiurnalMomCol vcol{col.rhob, col.km_v, col.dzs, col.dzw, col.v};
        echo::turbulence::step_pbl_momentum_column(ucol, col.nz, dt, 0.0, c_drag);
        echo::turbulence::step_pbl_momentum_column(vcol, col.nz, dt, 0.0, c_drag);

        // Exact inertial-oscillation rotation around geostrophic wind (u_geo, 0) + radiative heating
        const double ang = f_cor * dt;
        const double ca = std::cos(ang), sa = std::sin(ang);
        for (int k = 0; k < col.nz; ++k) {
            double du = static_cast<double>(col.u[k]) - u_geo;
            double dv = static_cast<double>(col.v[k]);
            col.u[k] = static_cast<echo::Real>(u_geo + ca * du + sa * dv);
            col.v[k] = static_cast<echo::Real>(-sa * du + ca * dv);
            col.thp_v[k] += static_cast<echo::Real>(static_cast<double>(col.rad_v[k]) * dt);
            if (keep_cloud_fixed) col.qc_v[k] = qc_fixed[k];
        }

        echo::surface::refresh_u10m_v10m_column(col);

        if (!std::isfinite(col.tskin_v) || !std::isfinite(col.t2_v) || !std::isfinite(col.thp_v[0])) {
            st.all_finite = false;
        }
        if (step > 60) {
            st.max_step_dtskin = std::max(st.max_step_dtskin,
                                          std::abs(static_cast<double>(col.tskin_v - prev_tskin)));
        }
        prev_tskin = col.tskin_v;
        st.tskin_min = std::min(st.tskin_min, static_cast<double>(col.tskin_v));
        st.tskin_max = std::max(st.tskin_max, static_cast<double>(col.tskin_v));
        st.t2m_min   = std::min(st.t2m_min, static_cast<double>(col.t2_v));
        st.t2m_max   = std::max(st.t2m_max, static_cast<double>(col.t2_v));
        if (step >= 240 && step <= 720) {  // Hours 4..12 (daytime solar peak)
            st.t2m_midday_max = std::max(st.t2m_midday_max, static_cast<double>(col.t2_v));
        }

        double tk0 = col.T_at(0);
        double lo_b = std::min(static_cast<double>(col.tskin_v), tk0) - 0.5;
        double hi_b = std::max(static_cast<double>(col.tskin_v), tk0) + 0.5;
        if (col.t2_v < lo_b) st.max_t2m_bound_err = std::max(st.max_t2m_bound_err, lo_b - col.t2_v);
        if (col.t2_v > hi_b) st.max_t2m_bound_err = std::max(st.max_t2m_bound_err, col.t2_v - hi_b);

        if (step % 180 == 0) {
            int hr = step / 60;
            std::cout << "    t=" << std::setw(2) << hr << "h: Tskin=" << col.tskin_v
                      << " T2m=" << col.t2_v << " Tk0=" << tk0
                      << " T150=" << col.T_interp(150.0)
                      << " LWdn=" << col.lwd_v << " LWnet=" << col.lwn_v
                      << " HFX=" << col.hfx_v << " Km0=" << col.km_v[0]
                      << " U10=" << std::hypot(col.u10_v, col.v10_v) << "\n";
        }
    }

    st.tskin_end = col.tskin_v;
    st.t2m_end   = col.t2_v;
    st.tk0_end   = col.T_at(0);
    st.t150_end  = col.T_interp(150.0);
    st.lwd_end   = col.lwd_v;
    st.lwn_end   = col.lwn_v;
    st.hfx_end   = col.hfx_v;
    st.kh0_end   = col.km_v[0];
    st.pblh_end  = col.pblh_v;
    st.u10_end   = std::hypot(static_cast<double>(col.u10_v), static_cast<double>(col.v10_v));
    return st;
}


void test_phase_b2_edmf_moist_shallow_cu();
void test_phase_b2_gvf_usda_soil_and_bucket();
void test_phase_b2_ogwd_blocking_and_rotational_symmetry();
void test_phase_c1_p3_2cat_ice_invariants();
void test_wave3_unified_subgrid_variance();
void test_wave3_wildfire_smoke_radiation();
void test_stable_bl_decoupled_llj_invariants();

void test_v52_sw_clear_sky_optics_and_snow_albedo();
void test_v53_daytime_ephemeris_and_cbl_cap();
void test_v532_rad_two_stream_fu96_and_pblh_diag();
void test_v533_rad_aerosol_fu96_and_subgrid_pbl();
void test_v534_edmf_cu_option_e_and_lwdn();
void test_v535_cbl_entrainment_and_coupled_budget();
void test_v536_eml_lid_seal_and_low_sun_3d_cloud_sw();
void test_v537_seb_0ulp_guards_and_urban_refresh_parity();
void test_v542_cb2002_dawn_fog_and_stratus_invariance();
void test_v543_f5_bounded_stratus_and_pbl_tofd();
void test_v544_band0_ultradry_lw_rebalance();
void test_tripleclouds_3m_optics_kirchhoff_and_rescaling();
void test_sleve_qv_slope_damping_invariants();
void test_crm_cloud_overlap_and_sbl_pblh_diag();

}  // namespace echo_test_phys
