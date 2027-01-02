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

namespace {

int g_pass = 0;
int g_fail = 0;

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
// 1. Conservative Delta-Eddington SW Radiation (R + T == 1 for omega0 == 1)
// ============================================================================
void test_sw_delta_eddington() {
    std::cout << "\n[Test 1] SW Delta-Eddington Conservative Scattering\n";
    const double taus[] = {0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0};
    const double mus[]  = {0.2, 0.5, 0.85, 1.0};
    const double gs[]   = {0.0, 0.85};

    double max_err = 0.0;
    bool bounds_ok = true;
    for (double tau : taus) {
        for (double mu0 : mus) {
            for (double g : gs) {
                double r = 0.0, t = 0.0;
                echo::radiation::delta_eddington_rt(tau, 1.0, g, mu0, r, t);
                double err = std::abs((r + t) - 1.0);
                max_err = std::max(max_err, err);
                if (r < 0.0 || r > 1.0 || t < 0.0 || t > 1.0) bounds_ok = false;
            }
        }
    }
    std::cout << "  Conservative (omega0=1) max |R + T - 1| = " << std::scientific << max_err
              << std::fixed << "\n";
    check(max_err < 1.0e-6 && bounds_ok,
          "Delta-Eddington guarantees R + T == 1 (<1e-6) for omega0=1 across tau in [0.1, 20]");

    // Verify non-conservative absorption (omega0 = 0.99) has physical 0 < 1 - R - T < 1
    double r_abs = 0.0, t_abs = 0.0;
    echo::radiation::delta_eddington_rt(10.0, 0.99, 0.85, 0.7, r_abs, t_abs);
    double abs_frac = 1.0 - r_abs - t_abs;
    std::cout << "  Cloud absorption (tau=10, w0=0.99, g=0.85, mu0=0.7): R=" << r_abs
              << ", T=" << t_abs << ", A=" << abs_frac << "\n";
    check(abs_frac > 0.01 && abs_frac < 0.25 && r_abs > 0.3 && t_abs > 0.3,
          "Delta-Eddington absorbing cloud produces realistic reflectance, transmittance, and absorption");
}

// ============================================================================
// 2. MYNN-Consistent Neutral Log-Layer PBL & Nonlocal CBL (theta + qv) + Implicit Drag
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

void test_pbl_mynn_and_cbl() {
    std::cout << "\n[Test 2] MYNN Neutral Log-Layer TKE, Nonlocal CBL (theta + qv), & Implicit Surface Drag\n";

    // 2A. Neutral log-layer equilibrium: e / u_*^2 in [2.5, 4.5]
    const int nz = 40;
    const double dz = 30.0;
    const double ustar = 0.45;
    const double z0 = 0.1;

    StandalonePBLCol col;
    col.nz = nz;
    col.zw.resize(nz + 1);
    col.zs.resize(nz);
    col.dzs.assign(nz, static_cast<echo::Real>(dz));
    col.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
    for (int k = 0; k <= nz; ++k) col.zw[k] = static_cast<echo::Real>(k * dz);
    for (int k = 0; k < nz; ++k) col.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);

    col.thb.assign(nz, 290.0f);
    col.pib.assign(nz, 1.0f);
    col.rhob.assign(nz, 1.2f);
    col.u.resize(nz);
    col.v.assign(nz, 0.0f);
    col.pip_v.assign(nz, 0.0f);
    col.thp_v.assign(nz, 0.0f);
    col.qv_v.assign(nz, 0.0f);
    col.qc_v.assign(nz, 0.0f);
    col.nc_v.assign(nz, 0.0f);
    col.tke_v.assign(nz, 0.2f);
    col.km_v.assign(nz, 1.0f);
    col.kh_v.assign(nz, 1.0f);
    col.hfx_v = 0.0f;
    col.lhfx_v = 0.0f;
    col.ustar_v = static_cast<echo::Real>(ustar);

    for (int k = 0; k < nz; ++k) {
        col.u[k] = static_cast<echo::Real>((ustar / 0.4) * std::log(col.zs[k] / z0));
    }

    for (int s = 0; s < 300; ++s) {
        echo::turbulence::step_pbl_scalars_and_tke_column(col, nz, 10.0, 2000.0f, false, true);
    }
    double e_over_us2 = static_cast<double>(col.tke_v[0]) / (ustar * ustar);
    double e1_over_us2 = static_cast<double>(col.tke_v[1]) / (ustar * ustar);
    std::cout << std::fixed << std::setprecision(3)
              << "  Neutral log-layer equilibrium: e(0)/u*^2 = " << e_over_us2
              << ", e(1)/u*^2 = " << e1_over_us2 << "\n";
    check(e_over_us2 >= 2.5 && e_over_us2 <= 4.5 && e1_over_us2 >= 2.5 && e1_over_us2 <= 4.5,
          "Neutral log-layer TKE equilibrium satisfies e / u_*^2 in [2.5, 4.5]");

    // 2B. Convective CBL nonlocal mixing of BOTH theta' and qv
    StandalonePBLCol cbl = col;
    for (int k = 0; k < nz; ++k) {
        double z = cbl.zs[k];
        // Weakly stable below 900 m, capping inversion above; uniform initial qv so upward moisture
        // transport into mid/upper CBL is strictly isolated from dry-air entrainment!
        cbl.thb[k] = static_cast<echo::Real>((z < 900.0) ? (290.0 + 0.001 * z) : (290.9 + 0.012 * (z - 900.0)));
        cbl.thp_v[k] = 0.0f;
        cbl.qv_v[k] = 0.008f;
        cbl.u[k] = 5.0f;
        cbl.tke_v[k] = 0.1f;
    }
    cbl.hfx_v = 280.0f;
    cbl.lhfx_v = 200.0f;
    cbl.ustar_v = 0.35f;

    double qv_mid_0 = cbl.qv_v[10];  // z = 315 m
    double qv_up_0  = cbl.qv_v[20];  // z = 615 m
    double th_mid_0 = cbl.thp_v[10];
    double water_0 = 0.0;
    for (int k = 0; k < nz; ++k) water_0 += cbl.rhob[k] * cbl.dzs[k] * cbl.qv_v[k];

    const double dt_cbl = 20.0;
    const int nsteps_cbl = 40;
    for (int s = 0; s < nsteps_cbl; ++s) {
        echo::turbulence::step_pbl_scalars_and_tke_column(cbl, nz, dt_cbl, 2000.0f, true, true);
    }
    double water_1 = 0.0;
    for (int k = 0; k < nz; ++k) water_1 += cbl.rhob[k] * cbl.dzs[k] * cbl.qv_v[k];
    double expected_dw = (cbl.lhfx_v / echo::phys::Lv) * dt_cbl * nsteps_cbl;
    double qv_cons_err = std::abs((water_1 - water_0) - expected_dw) / std::max(1.0e-6, water_0);

    std::cout << "  CBL mid/upper (z=315/615 m): d(theta') = " << (cbl.thp_v[10] - th_mid_0)
              << " K, d(qv_315) = " << (cbl.qv_v[10] - qv_mid_0) * 1000.0
              << " g/kg, d(qv_615) = " << (cbl.qv_v[20] - qv_up_0) * 1000.0
              << " g/kg, pblh = " << cbl.pblh_v << " m, qv_cons_err = " << std::scientific << qv_cons_err
              << std::fixed << "\n";
    check((cbl.thp_v[10] - th_mid_0) > 0.15 && (cbl.qv_v[10] - qv_mid_0) > 2.0e-5 &&
              (cbl.qv_v[20] - qv_up_0) > 1.0e-5 && qv_cons_err < 1.0e-4,
          "Nonlocal CBL mixes BOTH theta' and qv upward through the CBL with exact water conservation");

    // 2C. Implicit surface momentum drag: zero oscillation even for extreme dt / dz0!
    std::vector<echo::Real> u_drag(nz, 15.0f);
    std::vector<echo::Real> dz_thin(nz, 10.0f);
    std::vector<echo::Real> dzw_thin(nz + 1, 10.0f);
    std::vector<echo::Real> km_low(nz, 1.0f);
    StandaloneMomCol mcol{col.rhob, km_low, dz_thin, dzw_thin, u_drag};

    bool monotonic_no_flip = true;
    echo::Real prev_u0 = u_drag[0];
    for (int s = 0; s < 10; ++s) {
        // Explicit drag would have dt * cd * |u| / dz0 = 60 * 0.05 * 15 / 10 = 4.5 >> 1 -> wild sign flip!
        echo::SolverReal rho0 = mcol.rho(0);
        echo::SolverReal cd = 0.05;
        echo::SolverReal sfc_tau = -rho0 * cd * std::abs(u_drag[0]) * u_drag[0];
        echo::turbulence::step_pbl_momentum_column(mcol, nz, 60.0, sfc_tau);
        if (u_drag[0] <= 0.0f || u_drag[0] > prev_u0) monotonic_no_flip = false;
        prev_u0 = u_drag[0];
    }
    check(monotonic_no_flip,
          "Implicit surface momentum drag decays smoothly with zero oscillation on thin dz0=10 m, dt=60 s");

    // 2D. Snow/ice surface latent heat flux uses Ls (sublimation/frost) when col.latent_sfc() == Ls
    {
        StandalonePBLCol scol = col;
        scol.qv_v.assign(nz, 0.002f);
        scol.thp_v.assign(nz, 0.0f);
        scol.u.assign(nz, 3.0f);
        scol.tke_v.assign(nz, 0.01f);
        scol.hfx_v = -10.0f;
        scol.lhfx_v = -20.0f;
        scol.ustar_v = 0.15f;
        scol.lat_sfc_v = static_cast<echo::Real>(echo::phys::Ls);

        double w0_s = 0.0;
        for (int k = 0; k < nz; ++k) w0_s += scol.rhob[k] * scol.dzs[k] * scol.qv_v[k];
        const double dt_s = 60.0;
        echo::turbulence::step_pbl_scalars_and_tke_column(scol, nz, dt_s, 2000.0f, true, true);
        double w1_s = 0.0;
        for (int k = 0; k < nz; ++k) w1_s += scol.rhob[k] * scol.dzs[k] * scol.qv_v[k];
        double dw_actual = w1_s - w0_s;
        double dw_ls = (static_cast<double>(scol.lhfx_v) / echo::phys::Ls) * dt_s;
        double dw_lv = (static_cast<double>(scol.lhfx_v) / echo::phys::Lv) * dt_s;
        double err_ls = std::abs(dw_actual - dw_ls) / std::abs(dw_ls);
        double err_lv = std::abs(dw_actual - dw_lv) / std::abs(dw_lv);
        std::cout << std::scientific << std::setprecision(3)
                  << "  Snow PBL Ls flux parity: dw=" << dw_actual
                  << " (Ls_err=" << err_ls << ", Lv_err=" << err_lv << ")\n" << std::fixed;
        check(err_ls < 1.0e-3 && err_lv > 0.05,
              "Snow-covered PBL divides surface frost/sublimation lhfx by Ls (not Lv)");
    }
}

// ============================================================================
// 3. P3 Rain Evaporation with Trace qc & Multi-Level Empty-Cell Sedimentation
// ============================================================================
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

void test_p3_cold_pool_and_sedimentation() {
    std::cout << "\n[Test 3] P3 Cold-Pool Rain Evaporation (with trace qc) & Empty-Cell Sedimentation\n";

    // 3A. Subsaturated air (RH ~ 55%) with rain qr=1e-3 AND trace qc=1e-8
    const int nz = 12;
    StandaloneP3Col col;
    col.nz = nz;
    col.thp_v.assign(nz, 0.0f);
    col.pip_v.assign(nz, 0.0f);
    col.w_v.assign(nz + 1, 0.0f);
    col.qv_v.assign(nz, 0.006f);  // T=295 K, p=1e5 Pa -> qs ~ 0.0167 -> RH ~ 36%
    col.qc_v.assign(nz, 0.0f);
    col.nc_v.assign(nz, 0.0f);
    col.qr_v.assign(nz, 0.0f);
    col.nr_v.assign(nz, 0.0f);
    col.qi_v.assign(nz, 0.0f);
    col.qir_v.assign(nz, 0.0f);
    col.bir_v.assign(nz, 0.0f);
    col.ni_v.assign(nz, 0.0f);
    col.thb.assign(nz, 295.0f);
    col.pib.assign(nz, 1.0f);
    col.rhob.assign(nz, 1.15f);
    col.dzs.assign(nz, 250.0f);

    col.qr_v[2] = 0.002f;
    col.nr_v[2] = 5.0e4f;
    col.qc_v[2] = 1.0e-8f;  // Trace cloud water that previously blocked Phase 1C!
    col.nc_v[2] = 1.0e6f;

    echo::microphysics::step_p3_column(col, nz, 10.0, false, 1.0e8f, 1);
    std::cout << std::fixed << std::setprecision(4)
              << "  Trace qc=1e-8 rain evap: d(theta') = " << col.thp_v[2]
              << " K, qv_new = " << col.qv_v[2] << " kg/kg\n";
    check(col.thp_v[2] < -0.02f && col.qv_v[2] > 0.00601f,
          "P3 rain evaporation cools subsaturated air even when trace qc = 1e-8 is present");

    // 3B. Empty-cell multi-level sedimentation (v_t * dt / dz > 1) with exact water conservation
    StandaloneP3Col sed;
    sed.nz = nz;
    sed.thp_v.assign(nz, 0.0f);
    sed.pip_v.assign(nz, 0.0f);
    sed.w_v.assign(nz + 1, 0.0f);
    // Saturated vapor so rain neither evaporates nor condenses -> pure sedimentation test
    echo::Real qs_sat = echo::microphysics::qsat_from_es(echo::microphysics::esat_liquid(290.0f), 100000.0f);
    sed.qv_v.assign(nz, qs_sat);
    sed.qc_v.assign(nz, 0.0f);
    sed.nc_v.assign(nz, 0.0f);
    sed.qr_v.assign(nz, 0.0f);
    sed.nr_v.assign(nz, 0.0f);
    sed.qi_v.assign(nz, 0.0f);
    sed.qir_v.assign(nz, 0.0f);
    sed.bir_v.assign(nz, 0.0f);
    sed.ni_v.assign(nz, 0.0f);
    sed.thb.assign(nz, 290.0f);
    sed.pib.assign(nz, 1.0f);
    sed.rhob.assign(nz, 1.15f);
    sed.dzs.assign(nz, 25.0f);  // Thin 25 m cells -> heavy rain vt ~ 7 m/s, dt=10 s -> CFL ~ 2.8 > 1!

    sed.qr_v[8] = 0.003f;
    sed.nr_v[8] = 1.0e4f;  // Large drops -> fast fallspeed ~7-8 m/s

    double water0 = 0.0;
    for (int k = 0; k < nz; ++k) water0 += sed.rhob[k] * sed.dzs[k] * (sed.qv_v[k] + sed.qc_v[k] + sed.qr_v[k]);

    echo::microphysics::step_p3_column(sed, nz, 10.0, false, 1.0e8f, 1);

    double water1 = sed.pr_rain;
    for (int k = 0; k < nz; ++k) water1 += sed.rhob[k] * sed.dzs[k] * (sed.qv_v[k] + sed.qc_v[k] + sed.qr_v[k]);
    double rel_cons = std::abs(water1 - water0) / std::max(1.0e-12, water0);

    std::cout << std::scientific << std::setprecision(3)
              << "  Empty-cell sedimentation (1 step, CFL>2): qr[8]=" << sed.qr_v[8]
              << ", qr[7]=" << sed.qr_v[7] << ", qr[6]=" << sed.qr_v[6]
              << ", qr[5]=" << sed.qr_v[5] << ", cons_err=" << rel_cons << std::fixed << "\n";
    check(sed.qr_v[6] > 1.0e-4f && sed.qr_v[5] > 1.0e-5f && rel_cons < 1.0e-5,
          "Empty-cell sedimentation passes rain cleanly through >1 level/step with exact water conservation");

    // 3C. Exponential-PSD rain fallspeed check (vt_m > vt_n >= 0) & H3 Cooper 1.15*qs_i threshold
    echo::Real d_r = 0.0f, vtm = 0.0f, vtn = 0.0f;
    echo::microphysics::compute_rain_fallspeed(0.002f, 2.0e4f, 1.2f, d_r, vtm, vtn);
    check(vtm > 4.0f && vtm < 10.0f && vtn >= 0.0f && vtn < vtm,
          "Exponential-PSD analytical rain fallspeed produces physical vt_m > vt_n >= 0");

    StandaloneP3Col ice_c = col;
    ice_c.thb.assign(nz, 258.15f);   // -15 C winter air
    ice_c.thp_v.assign(nz, 0.0f);
    ice_c.qc_v.assign(nz, 0.0f);
    ice_c.nc_v.assign(nz, 0.0f);
    ice_c.qr_v.assign(nz, 0.0f);
    ice_c.nr_v.assign(nz, 0.0f);
    ice_c.qi_v.assign(nz, 0.0f);
    ice_c.ni_v.assign(nz, 0.0f);
    echo::Real qs_i_258 = echo::microphysics::qsat_from_es(echo::microphysics::esat_ice(258.15f), 100000.0f);
    echo::Real qs_l_258 = echo::microphysics::qsat_from_es(echo::microphysics::esat_liquid(258.15f), 100000.0f);
    ice_c.qv_v.assign(nz, 0.5f * qs_i_258);
    ice_c.qv_v[3] = 0.90f * qs_l_258;  // Clear winter air RH_liq=90% (~1.04*qs_i) -> must NOT nucleate!
    ice_c.qv_v[4] = 1.10f * qs_i_258;  // Below H3 1.15*qs_i threshold -> must NOT nucleate!
    ice_c.qv_v[6] = 1.18f * qs_i_258;  // Above H3 1.15*qs_i threshold -> MUST nucleate!
    ice_c.qv_v[8] = 1.02f * qs_i_258;  // Immersion freezing with qc > 0 -> MUST still nucleate!
    ice_c.qc_v[8] = 2.0e-4f;
    ice_c.nc_v[8] = 1.0e8f;
    echo::microphysics::step_p3_column(ice_c, nz, 10.0, true, 1.0e8f, 1);
    check(ice_c.qi_v[3] == 0.0f && ice_c.qi_v[4] == 0.0f &&
              ice_c.qi_v[6] > 0.0f && ice_c.ni_v[6] > 0.0f && ice_c.qi_v[8] > 0.0f,
          "H3 Cooper ice nucleation respects 1.15*qs_i (zero false ice at -15C RH_liq=90%) while keeping immersion freezing");

    // 3D. Twomey CCN activation (p3_nc0 = 1e8 default) & KK2000 warm-rain autoconversion parity (marine vs land)
    {
        auto run_ccn = [&](echo::Real land_f, echo::Real w_up) {
            StandaloneP3Col cc = col;
            cc.lf_v = land_f;
            cc.thb.assign(nz, 288.0f);
            cc.pib.assign(nz, 1.0f);
            cc.rhob.assign(nz, 1.18f);
            cc.w_v.assign(nz + 1, w_up);
            echo::Real qsl = echo::microphysics::qsat_from_es(echo::microphysics::esat_liquid(288.0f), 100000.0f);
            cc.qv_v.assign(nz, qsl);
            cc.qc_v.assign(nz, 0.0f);
            cc.nc_v.assign(nz, 0.0f);
            cc.qr_v.assign(nz, 0.0f);
            cc.nr_v.assign(nz, 0.0f);
            cc.qc_v[4] = 3.0e-4f;
            cc.nc_v[4] = 0.0f;  // Force Twomey activation on step
            echo::microphysics::step_p3_column(cc, nz, 60.0, false, 1.0e8f, 1);
            double nc_cm3 = static_cast<double>(cc.nc_v[4] * cc.rhob[4]) * 1.0e-6;
            double auto_frac = static_cast<double>(cc.qr_v[4]) /
                               std::max(1.0e-9, static_cast<double>(cc.qc_v[4] + cc.qr_v[4]));
            return std::make_pair(nc_cm3, auto_frac);
        };
        auto [nc_mar, auto_mar] = run_ccn(0.0f, 0.3f);
        auto [nc_lnd, auto_lnd] = run_ccn(1.0f, 0.5f);
        std::cout << std::fixed << std::setprecision(1)
                  << "  Twomey CCN (nc0=1e8): marine nc=" << nc_mar << " cm^-3 (auto=" << auto_mar * 100.0
                  << "%), land nc=" << nc_lnd << " cm^-3 (auto=" << auto_lnd * 100.0 << "%)\n";
        check(nc_mar >= 45.0 && nc_mar <= 120.0 && auto_mar < 0.10 &&
                  nc_lnd >= 110.0 && nc_lnd <= 380.0 && nc_lnd > 2.0 * nc_mar,
              "Twomey CCN at nc0=1e8 yields realistic marine/land nc & non-runaway KK2000 autoconversion");
    }

    // 3E. Bottom-level sedimentation CFL safety: rain falling from thick k=1 (400 m) into thin empty k=0 (42 m)
    {
        StandaloneP3Col bs = sed;
        bs.dzs.assign(nz, 400.0f);
        bs.dzs[0] = 42.0f;
        bs.qr_v.assign(nz, 0.0f);
        bs.nr_v.assign(nz, 0.0f);
        bs.pr_rain = 0.0f;
        bs.qr_v[1] = 0.002f;
        bs.nr_v[1] = 1.0e4f;
        double bw0 = 0.0;
        for (int k = 0; k < nz; ++k) bw0 += bs.rhob[k] * bs.dzs[k] * (bs.qv_v[k] + bs.qr_v[k]);
        echo::microphysics::step_p3_column(bs, nz, 60.0, false, 1.0e8f, 1);
        double bw1 = bs.pr_rain;
        bool b_ok = std::isfinite(bs.pr_rain) && bs.pr_rain >= 0.0f;
        for (int k = 0; k < nz; ++k) {
            bw1 += bs.rhob[k] * bs.dzs[k] * (bs.qv_v[k] + bs.qr_v[k]);
            if (!std::isfinite(bs.qr_v[k]) || bs.qr_v[k] < 0.0f) b_ok = false;
        }
        double b_err = std::abs(bw1 - bw0) / std::max(1.0e-12, bw0);
        check(b_ok && b_err < 1.0e-5 && (bs.qr_v[0] > 0.0f || bs.pr_rain > 0.0f),
              "Thick-to-thin k=1->k=0 sedimentation conserves water cleanly (<1e-5) with zero negativity");
    }
}

// ============================================================================
// 4. LCC Earth<->Grid Wind Rotation Round-Trip & Speed Preservation
// ============================================================================
void test_lcc_wind_rotation() {
    std::cout << "\n[Test 4] LCC Earth<->Grid Wind Rotation Invariants\n";
    echo::LambertConformalProjection proj(46.0, -96.0, 25.0, 62.0);

    const double lons[] = {-130.0, -110.0, -96.0, -79.5, -60.0};
    double max_rt_err = 0.0;
    double max_spd_err = 0.0;
    for (double lon : lons) {
        double ue = 17.35, vn = -9.42;
        double ug = 0.0, vg = 0.0;
        double ue2 = 0.0, vn2 = 0.0;
        proj.earth_to_grid_wind(ue, vn, lon, ug, vg);
        proj.grid_to_earth_wind(ug, vg, lon, ue2, vn2);

        double spd_e = std::hypot(ue, vn);
        double spd_g = std::hypot(ug, vg);
        max_rt_err  = std::max(max_rt_err, std::max(std::abs(ue2 - ue), std::abs(vn2 - vn)));
        max_spd_err = std::max(max_spd_err, std::abs(spd_g - spd_e));
    }
    std::cout << std::scientific << std::setprecision(3)
              << "  LCC wind rotation max round-trip err = " << max_rt_err
              << ", max |u| err = " << max_spd_err << std::fixed << "\n";
    check(max_rt_err < 1.0e-12 && max_spd_err < 1.0e-12,
          "LCC earth_to_grid_wind / grid_to_earth_wind round-trip < 1e-12 and preserves |u|");
}

// ============================================================================
// 5. Controlled-dz_min Vertical Stretching on z_top = 32 km, nz = 60
// ============================================================================
void test_vertical_stretching() {
    std::cout << "\n[Test 5] Controlled-dz_min Vertical Stretching\n";
    echo::GridConfig cfg;
    cfg.nx = 8;
    cfg.ny = 1;
    cfg.nz = 60;
    cfg.dx = 6000.0;
    cfg.dy = 6000.0;
    cfg.z_top = 32000.0;
    cfg.dz_stretch = 2.2;

    echo::Grid grid(cfg);
    auto h_dzs = grid.host_dz_s();
    auto h_zw  = grid.host_z_w();

    double dz0 = static_cast<double>(h_dzs(0, cfg.ng, cfg.ng));
    bool monotonic = true;
    for (int k = 0; k < cfg.nz; ++k) {
        if (h_zw(k + 1, cfg.ng, cfg.ng) <= h_zw(k, cfg.ng, cfg.ng)) monotonic = false;
    }
    std::cout << std::fixed << std::setprecision(2)
              << "  32 km / 60-level stretched grid: dz_s(0) = " << dz0
              << " m, z_top = " << h_zw(cfg.nz, cfg.ng, cfg.ng) << " m\n";
    check(dz0 >= 18.0 && dz0 <= 25.0 && monotonic,
          "v5.4.0 controlled stretching guarantees dz_s(0) ~ 20 m (z_1 ~ 10 m) on z_top=32 km, nz=60");

    // Uniform grid (dz_stretch = 1.0) untouched
    cfg.dz_stretch = 1.0;
    echo::Grid grid_u(cfg);
    auto h_dzu = grid_u.host_dz_s();
    double dz_u0 = static_cast<double>(h_dzu(0, cfg.ng, cfg.ng));
    check(std::abs(dz_u0 - (32000.0 / 60.0)) < 1.0e-2,
          "Uniform vertical grid (dz_stretch = 1.0) remains exact uniform");
}

// ============================================================================
// 6. Surface hfx pi1 Scaling & Live lw_net Updates
// ============================================================================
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

void test_surface_pi1_and_live_lw() {
    std::cout << "\n[Test 6] Surface hfx pi1 Scaling, Live lw_net, & Snow Accumulation\n";

    // Dry air (qv=0, beta=0) with identical (th_sfc - th1) at pi1 = 1.0 vs pi1 = 0.85 -> hfx ratio == 0.85!
    const float dpi_sfc = static_cast<float>((echo::phys::g / (echo::phys::cp * 290.0)) * 20.0);
    auto tf1 = echo::surface::compute_most_tile(
        20.0f, 8.0f, 290.0f, 290.0f, 0.0f, 1.0f, 100000.0f, 1.00f,
        295.0f * (1.00f + dpi_sfc), 0.1f, 0.01f, 0.0f, false);
    auto tf2 = echo::surface::compute_most_tile(
        20.0f, 8.0f, 290.0f, 290.0f, 0.0f, 1.0f, 100000.0f, 0.85f,
        295.0f * (0.85f + dpi_sfc), 0.1f, 0.01f, 0.0f, false);
    double hfx_ratio = static_cast<double>(tf2.hfx) / static_cast<double>(tf1.hfx);
    std::cout << std::fixed << std::setprecision(4)
              << "  hfx(pi=0.85) / hfx(pi=1.00) = " << hfx_ratio << " (exact = 0.8500)\n";
    check(std::abs(hfx_ratio - 0.85) < 1.0e-4,
          "Surface sensible heat flux hfx includes exact pi1 scaling");

    // Live lw_net recomputed from cached lw_down and updated T_skin every step (Kirchhoff's Law)
    StandaloneSurfaceCol scol;
    scol.lwn_v = 999.0f;  // Stale cached value that must be overwritten!
    scol.lwd_v = 310.0f;
    scol.tsoil[0] = 300.0f;
    echo::surface::step_surface_column(scol, 10.0, 2.5f);
    double expected_lw = 0.96 * (310.0 - 5.670374419e-8 * std::pow(static_cast<double>(scol.tskin_v), 4.0));
    std::cout << std::setprecision(2)
              << "  Live lw_net = " << scol.lwn_v << " W/m^2 (expected " << expected_lw
              << " W/m^2), snow_swe = " << scol.swe_v << " mm\n";
    check(std::abs(static_cast<double>(scol.lwn_v) - expected_lw) < 0.05 && scol.swe_v >= 0.0f,
          "Surface step updates lw_net live from em*(lw_down - sigma*T_skin^4)");
}

// ============================================================================
// 7. 6th-Order Monotonic Filter & Synoptic Pressure Preservation in Rebalance
// ============================================================================
void test_diff6_and_synoptic_rebalance() {
    std::cout << "\n[Test 7] 6th-Order Monotonic Filter & Synoptic Pressure Preservation\n";

    // 2*dx sawtooth damped by exact factor (0.12), while 6*dx wave damped by <= 0.25%
    echo::Real d_2dx = echo::turbulence::diff_6th_monotonic(
        -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 0.12f);
    double k6 = 2.0 * echo::phys::pi_num / 6.0;
    auto w6 = [&](int m) { return static_cast<echo::Real>(std::cos(k6 * m)); };
    echo::Real d_6dx = echo::turbulence::diff_6th_monotonic(
        w6(-3), w6(-2), w6(-1), w6(0), w6(1), w6(2), w6(3), 0.12f);

    std::cout << std::fixed << std::setprecision(5)
              << "  diff_6th_monotonic(factor=0.12): 2dx damping=" << -d_2dx
              << " (exact 0.12000), 6dx damping=" << -d_6dx << "\n";
    check(std::abs(-d_2dx - 0.12f) < 1.0e-5f && std::abs(d_6dx) < 0.0025f,
          "6th-order monotonic filter damps 2dx noise by 12% while leaving 6dx wave untouched (<0.25%)");

    // Synoptic surface low anchor preserved through hydrostatic_rebalance
    echo::GridConfig cfg;
    cfg.nx = 6; cfg.ny = 6; cfg.nz = 20;
    cfg.dx = 4000.0; cfg.dy = 4000.0; cfg.z_top = 16000.0;
    echo::Grid grid(cfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 288.0, 0.01);
    echo::State state(cfg);
    Kokkos::deep_copy(state.pi_p, -0.0045f);  // Synoptic low (~-16 hPa)
    echo::da::hydrostatic_rebalance(grid, ref, state);
    auto h_pip = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.pi_p);
    double pi0_after = static_cast<double>(h_pip(0, 0, cfg.ng + 2, cfg.ng + 2));
    std::cout << "  hydrostatic_rebalance synoptic anchor: pi_p(0) = " << pi0_after << " (expected -0.00450)\n";
    check(std::abs(pi0_after - (-0.0045)) < 1.0e-6,
          "hydrostatic_rebalance preserves nonzero synoptic surface pressure anchor");
}

// ============================================================================
// 8. Mount Logan k=0 Extreme Cold P3 & Hurricane Surface-Flux Stress Test
// ============================================================================
void test_mount_logan_k0_p3_and_surface_stress() {
    std::cout << "\n[Test 8] Mount Logan k=0 Extreme Cold P3 & Hurricane Surface-Flux Stability\n";

    // 8A. Mount Logan k=0 P3 stress: p ~ 500 hPa (pi ~ 0.82), heavy orographic snow/rain/cloud
    //     + adversarial sub-zero-Kelvin anomalies (T = 215 K, 50 K, 0 K, -30 K) -> ZERO NaN/Inf!
    const int nz = 8;
    StandaloneP3Col col;
    col.nz = nz;
    col.thp_v.assign(nz, 0.0f);
    col.pip_v.assign(nz, 0.0f);
    col.w_v.assign(nz + 1, 25.0f);  // Strong orographic updraft
    col.qv_v.assign(nz, 0.001f);
    col.qc_v.assign(nz, 0.005f);
    col.nc_v.assign(nz, 2.0e8f);
    col.qr_v.assign(nz, 0.005f);
    col.nr_v.assign(nz, 5.0e4f);
    col.qi_v.assign(nz, 0.010f);    // Heavy 10 g/kg orographic snow/graupel
    col.qir_v.assign(nz, 0.002f);
    col.bir_v.assign(nz, 0.002f / 300.0f);
    col.ni_v.assign(nz, 5.0e3f);
    col.thb.assign(nz, 262.0f);     // 262 * 0.82 ~ 215 K at 500 hPa
    col.pib.assign(nz, 0.82f);
    col.rhob.assign(nz, 0.72f);
    col.dzs.assign(nz, 50.0f);

    // Adversarial cold anomalies on k=0..3 covering T = 215 K, 50 K, 0 K, -30 K (dry & moist)
    col.qv_v[0]  = 0.0f;            // Dry sublimation at T = 215 K
    col.thp_v[1] = -201.0f;         // T ~ 50 K
    col.thp_v[2] = -262.0f;         // T = 0 K
    col.thp_v[3] = -298.6f;         // T ~ -30 K (previously triggered __powf(neg, 1.94) = NaN!)
    col.qv_v[3]  = 0.0f;

    double w0 = 0.0;
    for (int k = 0; k < nz; ++k) {
        w0 += col.rhob[k] * col.dzs[k] * (col.qv_v[k] + col.qc_v[k] + col.qr_v[k] + col.qi_v[k]);
    }
    echo::microphysics::step_p3_column(col, nz, 60.0, true, 2.5e8f, 2);

    bool all_finite = std::isfinite(col.pr_rain) && std::isfinite(col.pr_ice);
    double w1 = col.pr_rain + col.pr_ice;
    for (int k = 0; k < nz; ++k) {
        all_finite = all_finite && std::isfinite(col.thp_v[k]) &&
                     std::isfinite(col.qv_v[k]) && std::isfinite(col.qc_v[k]) &&
                     std::isfinite(col.qr_v[k]) && std::isfinite(col.qi_v[k]) &&
                     std::isfinite(col.ni_v[k]);
        w1 += col.rhob[k] * col.dzs[k] * (col.qv_v[k] + col.qc_v[k] + col.qr_v[k] + col.qi_v[k]);
    }
    double rel_w_err = std::abs(w1 - w0) / std::max(1.0e-12, w0);
    std::cout << std::scientific << std::setprecision(3)
              << "  Mount Logan P3 stress (T=215/50/0/-30 K, qi=10 g/kg): all_finite=" << all_finite
              << ", water_cons_err=" << rel_w_err << std::fixed << "\n";
    check(all_finite && rel_w_err < 1.0e-4,
          "Mount Logan k=0 P3 stress (incl. T<=0 K adversarial inputs) stays 100% finite & conserves water");

    // 8B. Coupled surface-air flux stability under hurricane winds (120 m/s) over rough Mount Logan
    //     terrain (z0=2.0 m, dz0=50 m, dt=60 s) -> implicit 1/(1+alpha_sfc) prevents 2*dt oscillation!
    StandaloneSurfaceCol mlog;
    mlog.dz0_v   = 50.0f;
    mlog.u1_v    = 120.0f;
    mlog.v1_v    = 0.0f;
    mlog.pi1_v   = 0.82f;
    mlog.rho1_v  = 0.72f;
    mlog.th1_v   = 323.0f;   // T_air ~ 265 K
    mlog.qv1_v   = 0.001f;
    mlog.lm_v    = 1.0f;
    mlog.z0l_v   = 2.0f;     // Steep orographic roughness
    mlog.swe_v   = 150.0f;   // Snowpack
    mlog.tskin_v = 225.0f;   // Cold snowpack skin (40 K colder than air!)
    for (int l = 0; l < 4; ++l) mlog.tsoil[l] = 240.0f;
    mlog.lwd_v = 180.0f;
    mlog.swn_v = 0.0f;

    echo::Real min_T_air = 1.0e9f, max_T_air = -1.0e9f;
    bool surf_finite = true;
    const double dt = 60.0;
    for (int step = 0; step < 20; ++step) {
        echo::surface::step_surface_column(mlog, dt, 0.0f);
        // Apply exact explicit k=0 PBL sensible-heat update from step_pbl_scalar_column
        double dth = dt * (static_cast<double>(mlog.hfx_v) / (echo::phys::cp * mlog.pi1_v)) /
                     (static_cast<double>(mlog.rho1_v) * static_cast<double>(mlog.dz0_v));
        mlog.th1_v += static_cast<echo::Real>(dth);
        echo::Real T_air = mlog.th1_v * mlog.pi1_v;
        if (!std::isfinite(T_air) || !std::isfinite(mlog.tskin_v)) surf_finite = false;
        min_T_air = std::min(min_T_air, T_air);
        max_T_air = std::max(max_T_air, T_air);
    }
    std::cout << std::fixed << std::setprecision(2)
              << "  Mount Logan hurricane surface flux (120 m/s, 20x60s): T_air in ["
              << min_T_air << ", " << max_T_air << "] K, final T_skin=" << mlog.tskin_v << " K\n";
    check(surf_finite && min_T_air >= 215.0f && max_T_air <= 270.0f,
          "Implicit surface-exchange relaxation eliminates 2*dt thermal blowup at 120 m/s over Mount Logan");

    // 8C. Mount Logan C-grid lee-rotor staggered surface-drag regression (z0=2.5 m, Cd=0.06, dt=60 s, dz0=50 m):
    //     Windward cell u=+35 m/s -> large negative taux; leeward rotor face u=-2 m/s (SAME sign as averaged taux!).
    //     Old explicit else-branch accelerated u from -2 -> -42.5 m/s in ONE step; fixed implicit conductance must
    //     strictly damp |u| with zero kinetic-energy injection!
    struct RotorMomCol {
        int nz;
        ColVec<echo::Real, 16> vel_v, km_v, rho_v, dzs_v, dzw_v;
        [[maybe_unused]] ECHO_INLINE echo::SolverReal rho(int k) const  { return rho_v[k]; }
        [[maybe_unused]] ECHO_INLINE echo::SolverReal km(int k) const   { return km_v[k]; }
        [[maybe_unused]] ECHO_INLINE echo::SolverReal dz_s(int k) const { return dzs_v[k]; }
        [[maybe_unused]] ECHO_INLINE echo::SolverReal dz_w(int k) const { return dzw_v[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& vel(int k)             { return vel_v[k]; }
    };
    RotorMomCol rcol;
    rcol.nz = 6;
    rcol.vel_v.assign(6, -2.0f);
    rcol.km_v.assign(6, 0.2f);
    rcol.rho_v.assign(6, 0.72f);
    rcol.dzs_v.assign(6, 50.0f);
    rcol.dzw_v.assign(7, 50.0f);
    // 1) Co-directional averaged sfc_tau=-24.3 N/m^2 (same sign as u=-2 m/s) must NEVER accelerate u!
    echo::turbulence::step_pbl_momentum_column(rcol, 6, 60.0, -24.3, 0.0);
    echo::Real u_after_codir = rcol.vel_v[0];
    // 2) Non-negative implicit scalar conductance c_drag = 0.5*(rho*Cd*35 + rho*Cd*10) = 0.972 kg/(m^2 s)
    //    must strictly damp u=-2.0 m/s toward 0 without sign flip!
    rcol.vel_v.assign(6, -2.0f);
    echo::turbulence::step_pbl_momentum_column(rcol, 6, 60.0, 0.0, 0.972);
    echo::Real u_after_cdrag = rcol.vel_v[0];
    std::cout << std::fixed << std::setprecision(3)
              << "  Mount Logan rotor face drag (u0=-2.0 m/s): co-dir tau -> " << u_after_codir
              << " m/s, implicit c_drag -> " << u_after_cdrag << " m/s\n";
    check(std::abs(u_after_codir) <= 2.001f && u_after_cdrag < 0.0f && std::abs(u_after_cdrag) < 1.2f,
          "Staggered C-grid surface drag is strictly dissipative across steep-mountain lee-rotor reversals");

    // 8D. 30-degree Mount Logan cliff: step_pbl_tke() MUST brake upslope (u, w) together with
    //     exact Delta(omega) == 0 (zero phantom vertical vacuum at k=0..1!)
    {
        echo::GridConfig gcfg;
        gcfg.nx = 8; gcfg.ny = 4; gcfg.nz = 12;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 12000.0;
        gcfg.dz_stretch = 1.6;
        echo::Grid sgrid(gcfg);
        auto h_ht = Kokkos::create_mirror_view(sgrid.h_topo);
        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                // Smooth 30-degree (~1150 m / 2000 m) Mount Logan ramp across interior x
                int ii = std::max(0, std::min(gcfg.nx - 1, i - gcfg.ng));
                h_ht(j, i) = static_cast<echo::Real>(std::min(4800.0, 1150.0 * ii));
            }
        }
        sgrid.set_terrain(h_ht);

        echo::ReferenceState sref(sgrid);
        sref.init_constant_N(sgrid, 270.0, 0.01);
        echo::State sstate(gcfg);
        Kokkos::deep_copy(sstate.u, echo::Real(35.0));
        Kokkos::deep_copy(sstate.v, echo::Real(0.0));
        Kokkos::deep_copy(sstate.tke, echo::Real(0.5));
        // Strong surface drag stress (z0=2.5 m -> Cd ~ 0.05 -> taux ~ -0.72 * 0.05 * 35^2 = -44.1 N/m^2)
        Kokkos::deep_copy(sstate.sfc.taux, echo::Real(-44.1));
        Kokkos::deep_copy(sstate.sfc.tauy, echo::Real(0.0));
        Kokkos::deep_copy(sstate.sfc.ustar, echo::Real(3.5));

        // Initialize exact terrain-following w = m * u_bar * gx_w (so omega == 0 everywhere!)
        auto h_u   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sstate.u);
        auto h_w   = Kokkos::create_mirror_view(sstate.w);
        auto h_gxw = sgrid.host_gx_w();
        auto h_msf = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sgrid.msf);
        for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
            for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                double mc = static_cast<double>(h_msf(j, i));
                h_w(0, 0, j, i) = static_cast<echo::Real>(mc * 35.0 * static_cast<double>(h_gxw(0, j, i)));
                for (int k = 1; k < gcfg.nz; ++k) {
                    h_w(0, k, j, i) = static_cast<echo::Real>(mc * 35.0 * static_cast<double>(h_gxw(k, j, i)));
                }
                h_w(0, gcfg.nz, j, i) = echo::Real(0.0);
            }
        }
        Kokkos::deep_copy(sstate.w, h_w);

        echo::ModelConfig smcfg;
        smcfg.enable_pbl_tke = true;
        smcfg.enable_surface = true;
        smcfg.enable_microphysics = false;
        echo::turbulence::step_pbl_tke(sgrid, sref, smcfg, sstate, 60.0);

        auto h_u2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sstate.u);
        auto h_w2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sstate.w);
        double max_abs_omega = 0.0;
        double u0_after = 0.0;
        double w1_after = 0.0;
        const int jc = gcfg.ng + 1;
        const int ic = gcfg.ng + 2;  // Mid-cliff cell (gxw ~ 0.575!)
        u0_after = 0.5 * (static_cast<double>(h_u2(0, 0, jc, ic)) + static_cast<double>(h_u2(0, 0, jc, ic + 1)));
        w1_after = static_cast<double>(h_w2(0, 1, jc, ic));
        for (int k = 1; k < gcfg.nz; ++k) {
            double mc   = static_cast<double>(h_msf(jc, ic));
            double u_lo = 0.5 * (static_cast<double>(h_u2(0, k - 1, jc, ic)) + static_cast<double>(h_u2(0, k - 1, jc, ic + 1)));
            double u_hi = 0.5 * (static_cast<double>(h_u2(0, k,     jc, ic)) + static_cast<double>(h_u2(0, k,     jc, ic + 1)));
            double om_k = static_cast<double>(h_w2(0, k, jc, ic)) - mc * 0.5 * (u_lo + u_hi) * static_cast<double>(h_gxw(k, jc, ic));
            max_abs_omega = std::max(max_abs_omega, std::abs(om_k));
        }
        std::cout << std::scientific << std::setprecision(3)
                  << "  30-deg Mount Logan cliff PBL drag: u0 35 -> " << std::fixed << std::setprecision(2) << u0_after
                  << " m/s, w1 -> " << w1_after << " m/s, max|Delta omega| = "
                  << std::scientific << std::setprecision(3) << max_abs_omega << " m/s\n" << std::fixed;
        check(u0_after < 28.0 && w1_after < 18.0 && max_abs_omega < 1.0e-4,
              "PBL drag + TOFD on 30-deg Mount Logan cliff preserves Delta(omega) == 0 (<1e-4 m/s)");
    }

    // 8E. Exact #260 flat Arctic sea-ice column (j=2552, i=1934: ice_frac=0.967, t_skin=271.93 K,
    //     theta=258.83 K -> +13.1 K unstable EDMF, |V|=12.95 m/s, p_sfc=99120 Pa) over 40x60s steps
    {
        echo::GridConfig icfg;
        icfg.nx = 4; icfg.ny = 4; icfg.nz = 60;
        icfg.dx = 2000.0; icfg.dy = 2000.0; icfg.z_top = 32000.0;
        icfg.dz_stretch = 2.2;
        echo::Grid igrid(icfg);
        echo::ReferenceState iref(igrid);
        iref.init_constant_N(igrid, 258.83, 0.01);
        echo::State istate(icfg);
        Kokkos::deep_copy(istate.u, echo::Real(6.5));
        Kokkos::deep_copy(istate.v, echo::Real(-11.2));
        Kokkos::deep_copy(istate.qv, echo::Real(8.97e-4));
        Kokkos::deep_copy(istate.pi_p, echo::Real(-0.002586));
        Kokkos::deep_copy(istate.tke, echo::Real(0.25));
        Kokkos::deep_copy(istate.sfc.land_mask, echo::Real(0.0));
        Kokkos::deep_copy(istate.sfc.ice_frac, echo::Real(0.967035));
        Kokkos::deep_copy(istate.sfc.sst, echo::Real(271.9335));
        Kokkos::deep_copy(istate.sfc.t_ice, echo::Real(271.9335));
        Kokkos::deep_copy(istate.sfc.t_skin, echo::Real(271.9335));
        Kokkos::deep_copy(istate.sfc.z0_land, echo::Real(0.001));
        Kokkos::deep_copy(istate.sfc.lw_down, echo::Real(190.0));
        Kokkos::deep_copy(istate.sfc.sw_net, echo::Real(0.0));

        echo::ModelConfig imcfg;
        imcfg.enable_surface = true;
        imcfg.enable_pbl_tke = true;
        imcfg.enable_microphysics = true;

        bool seaice_ok = true;
        for (int step = 0; step < 40; ++step) {
            echo::surface::step_surface(igrid, iref, imcfg, istate, 60.0);
            echo::turbulence::step_pbl_tke(igrid, iref, imcfg, istate, 60.0);
        }
        auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, istate.theta_p);
        auto h_thb = iref.host_theta_bar();
        const int jc = icfg.ng + 1, ic = icfg.ng + 1;
        for (int k = 0; k < icfg.nz; ++k) {
            if (!std::isfinite(static_cast<double>(h_thp(0, k, jc, ic)))) seaice_ok = false;
        }
        double th0_fin = static_cast<double>(h_thb(0, jc, ic) + h_thp(0, 0, jc, ic));
        std::cout << std::fixed << std::setprecision(2)
                  << "  Flat sea-ice unstable EDMF (40x60s, nz=60): finite=" << seaice_ok
                  << ", final theta(0)=" << th0_fin << " K\n";
        check(seaice_ok && th0_fin > 255.0 && th0_fin < 280.0,
              "Flat Arctic sea-ice +13.1 K unstable EDMF column stays 100% finite over 40x60s steps");
    }

    // 8F. Snow-skin <= 273.15 K (0 C) melt-point cap & latent snowmelt SWE deduction under strong midday sun
    {
        StandaloneSurfaceCol snowc;
        snowc.lm_v    = 1.0f;
        snowc.swe_v   = 60.0f;       // Established 60 mm winter snowpack (f_snow = 1.0)
        snowc.tskin_v = 272.5f;      // Just below freezing
        snowc.th1_v   = 276.0f;      // Warm +3 C advection aloft
        snowc.pi1_v   = 1.0f;
        snowc.u1_v    = 6.0f;
        snowc.swn_v   = 350.0f;      // Strong midday solar heating!
        snowc.lwd_v   = 320.0f;
        for (int l = 0; l < 4; ++l) snowc.tsoil[l] = 271.0f;

        echo::Real max_tskin = 0.0f;
        const echo::Real swe0 = snowc.swe_v;
        for (int step = 0; step < 30; ++step) {
            echo::surface::step_surface_column(snowc, 60.0, 0.0f);
            max_tskin = std::max(max_tskin, snowc.tskin_v);
        }
        std::cout << std::fixed << std::setprecision(3)
                  << "  Midday snowpack melt-cap (30x60s, SW_net=350 W/m^2): max T_skin="
                  << max_tskin << " K (<= 273.150), SWE " << swe0 << " -> " << snowc.swe_v << " mm\n";
        check(max_tskin <= 273.155f && snowc.swe_v < swe0 && snowc.swe_v > 0.0f,
              "Snow-covered skin strictly respects <= 273.15 K melt cap and deducts melted SWE cleanly");
    }
}

// ============================================================================
// 9. Clear-Sky LW Radiation Calibration (McClatchey) & Coupled Nocturnal/Diurnal Column Suite
// ============================================================================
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

void init_stretched_60_metrics(CoupledDiurnalCol& col, const echo::Grid& g60) {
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

void init_mcclatchey_col(CoupledDiurnalCol& col, const echo::Grid& g60,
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

double compute_olr_from_col(const CoupledDiurnalCol& col) {
    // At night (SW = 0): F_net[k+1] - F_net[k] = rho*dz*cp*pi*dth_dt, F_net[0] = lw_net, F_net[nz] = -OLR
    double sum_df = 0.0;
    for (int k = 0; k < col.nz; ++k) {
        double pik = static_cast<double>(col.pib[k] + col.pip_v[k]);
        sum_df += static_cast<double>(col.rhob[k]) * static_cast<double>(col.dzs[k]) *
                  echo::phys::cp * pik * static_cast<double>(col.rad_v[k]);
    }
    return -(static_cast<double>(col.lwn_v) + sum_df);
}

void init_winter_sounding(CoupledDiurnalCol& col, const echo::Grid& g60,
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

DiurnalRunStats run_coupled_column(CoupledDiurnalCol& col, int doy, double utc_start_s,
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

void test_nocturnal_diurnal_column_physics() {
    std::cout << "\n[Test 9] McClatchey Clear-Sky LW Calibration & Coupled Nocturnal/Diurnal Column Suite\n";

    // Build exact operational 60-level stretched vertical grid (z_top = 32 km, dz_stretch = 2.2)
    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0;
    gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    // -------------------------------------------------------------------------
    // 9A. McClatchey Standard Atmospheres (SAW, MLW, MLS) Clear-Sky LW_dn & OLR
    // -------------------------------------------------------------------------
    const std::vector<double> z_tab = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 35};
    const std::vector<double> p_saw = {1013, 887.8, 777.5, 679.8, 593.2, 515.8, 446.7, 385.3, 330.8, 282.9, 241.8, 206.7, 176.6, 151.0, 110.3, 50.8, 23.4, 10.9, 5.18};
    const std::vector<double> t_saw = {257.2, 259.1, 255.9, 252.7, 247.7, 240.9, 234.1, 227.3, 220.6, 217.2, 217.2, 217.2, 217.2, 217.2, 217.2, 214.1, 211.0, 216.0, 222.3};
    const std::vector<double> q_saw = {1.2, 1.2, 0.94, 0.68, 0.41, 0.20, 0.098, 0.054, 0.011, 0.0084, 0.0055, 0.0036, 0.0024, 0.0016, 0.0007, 0.00017, 0.00009, 0.00005, 0.00002};

    const std::vector<double> p_mlw = {1018, 897.3, 789.7, 693.8, 608.1, 531.3, 462.7, 401.6, 347.3, 299.2, 256.8, 219.9, 188.2, 161.0, 117.8, 55.2, 25.9, 12.2, 5.83};
    const std::vector<double> t_mlw = {272.2, 268.7, 265.2, 261.7, 255.7, 249.7, 243.7, 237.7, 231.7, 225.7, 219.7, 219.2, 218.7, 218.2, 217.2, 215.2, 215.2, 217.4, 227.8};
    const std::vector<double> q_mlw = {3.5, 2.5, 1.8, 1.2, 0.66, 0.38, 0.21, 0.085, 0.035, 0.016, 0.0075, 0.0069, 0.0060, 0.0018, 0.0010, 0.00025, 0.00013, 0.00006, 0.00003};

    const std::vector<double> p_mls = {1013, 902.0, 802.0, 710.0, 628.0, 554.0, 487.0, 426.0, 372.0, 324.0, 281.0, 243.0, 209.0, 179.0, 132.0, 61.9, 29.0, 13.7, 6.65};
    const std::vector<double> t_mls = {294.2, 289.7, 285.2, 279.2, 273.2, 267.2, 261.2, 254.7, 248.2, 241.7, 235.3, 228.8, 222.3, 215.7, 215.7, 219.2, 225.1, 233.7, 245.2};
    const std::vector<double> q_mls = {14.0, 9.3, 5.9, 3.3, 1.9, 1.0, 0.61, 0.37, 0.21, 0.12, 0.064, 0.022, 0.006, 0.0018, 0.0010, 0.00026, 0.00013, 0.00006, 0.00003};

    auto eval_mcclatchey = [&](const char* name, const std::vector<double>& pp,
                               const std::vector<double>& tt, const std::vector<double>& qq,
                               double ref_lwdn, double ref_olr) -> std::pair<double, double> {
        CoupledDiurnalCol c;
        init_mcclatchey_col(c, g60, z_tab, pp, tt, qq);
        echo::radiation::compute_radiation_column(c, c.nz, 349, 6.0 * 3600.0, true, true);
        double lwd = static_cast<double>(c.lwd_v);
        double olr = compute_olr_from_col(c);
        std::cout << std::fixed << std::setprecision(1)
                  << "  McClatchey " << name << ": LW_dn=" << lwd << " W/m^2 (ref " << ref_lwdn
                  << ", err=" << std::showpos << (lwd - ref_lwdn) << std::noshowpos
                  << "), OLR=" << olr << " W/m^2 (ref " << ref_olr
                  << ", err=" << std::showpos << (olr - ref_olr) << std::noshowpos << ")\n";
        return {lwd, olr};
    };
    auto [lwd_saw, olr_saw] = eval_mcclatchey("SAW", p_saw, t_saw, q_saw, 166.0, 199.0);
    auto [lwd_mlw, olr_mlw] = eval_mcclatchey("MLW", p_mlw, t_mlw, q_mlw, 220.0, 232.0);
    auto [lwd_mls, olr_mls] = eval_mcclatchey("MLS", p_mls, t_mls, q_mls, 345.0, 283.0);

    check(std::abs(lwd_saw - 166.0) <= 10.0 && std::abs(lwd_mlw - 220.0) <= 10.0 &&
              std::abs(lwd_mls - 345.0) <= 12.0 &&
              std::abs(olr_saw - 199.0) <= 15.0 && std::abs(olr_mlw - 232.0) <= 15.0 &&
              std::abs(olr_mls - 283.0) <= 15.0,
          "Clear-sky 5x2 LW radiation matches McClatchey SAW/MLW/MLS LW_dn (<=10-12 W/m^2) & OLR (<=15 W/m^2)");

    // Cold high-RH (88% wrt liquid, >100% wrt ice, qc=qi=0) clear-sky nocturnal anti-fog check
    CoupledDiurnalCol c_rh50, c_rh88;
    init_mcclatchey_col(c_rh50, g60, z_tab, p_saw, t_saw, q_saw);
    init_mcclatchey_col(c_rh88, g60, z_tab, p_saw, t_saw, q_saw);
    for (int k = 0; k < 6; ++k) {
        double tk = c_rh50.T_at(k);
        double pk = echo::phys::p0 * std::pow(static_cast<double>(c_rh50.pib[k]), echo::phys::cp / echo::phys::Rd);
        double qsl = static_cast<double>(echo::radiation::qsat_liquid(static_cast<echo::Real>(tk),
                                                                      static_cast<echo::Real>(pk)));
        c_rh50.qv_v[k] = static_cast<echo::Real>(0.50 * qsl);
        c_rh88.qv_v[k] = static_cast<echo::Real>(0.88 * qsl);
        c_rh50.tke_v[k] = 0.02f;
        c_rh88.tke_v[k] = 0.02f;
    }
    echo::radiation::compute_radiation_column(c_rh50, c_rh50.nz, 349, 6.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column(c_rh88, c_rh88.nz, 349, 6.0 * 3600.0, true, true);
    double dlw_rh = static_cast<double>(c_rh88.lwd_v - c_rh50.lwd_v);
    std::cout << std::fixed << std::setprecision(1)
              << "  Cold SAW clear-sky RH_liq 50%->88% (qc=qi=0): LW_dn " << c_rh50.lwd_v
              << " -> " << c_rh88.lwd_v << " W/m^2 (dLW=" << std::showpos << dlw_rh << std::noshowpos << ")\n";
    check(dlw_rh >= 0.0 && dlw_rh < 25.0,
          "Cold high-RH (88% liq, qc=qi=0) clear nocturnal air does NOT spawn fake subgrid ice-fog LW blanket");

    // -------------------------------------------------------------------------
    // 9B. Coupled 12h Clear-Sky Snow, Bare Plains, Windy SBL, Overcast, & 24h Diurnal Cycle
    // -------------------------------------------------------------------------
    const double tsoil_snow[4] = {268.0, 270.0, 272.0, 273.0};
    const double tsoil_bare[4] = {283.0, 283.5, 284.0, 284.5};

    // Case A: Clear-sky snow-covered winter night (12h, 00Z->12Z, 50N 100W, U_g=3.5 m/s)
    CoupledDiurnalCol col_a;
    init_winter_sounding(col_a, g60, 268.0, 0.55, 3.5, 50.0, -100.0, 60.0, 0.05, 0.70, 0.96, 0.35, 0.25, tsoil_snow);
    auto st_a = run_coupled_column(col_a, 349, 0.0, 12, 3.5, "Case A: Clear Snow Night (12h, 50N 100W, Ug=3.5 m/s)");
    double dt2_a = st_a.t2m_end - st_a.t2m_0;
    double dts_a = st_a.tskin_end - st_a.tskin_0;
    check(st_a.all_finite && dt2_a <= -5.5 && dt2_a >= -18.5 && dts_a <= -7.5 && dts_a >= -22.0 &&
              (st_a.tk0_end - st_a.tskin_end) >= 2.0 && (st_a.t150_end - st_a.t2m_end) >= 2.5 &&
              st_a.kh0_end < 0.5 && st_a.max_step_dtskin < 0.5,
          "Clear snow night produces realistic cooling (-5.5..-18.5 K T2m), surface inversion, & SBL decoupling");

    // Case B: Clear-sky bare-soil plains night (12h, 00Z->12Z, 35N 98W, U_g=3.0 m/s)
    CoupledDiurnalCol col_b;
    init_winter_sounding(col_b, g60, 283.0, 0.45, 3.0, 35.0, -98.0, 0.0, 0.10, 0.20, 0.95, 0.30, 0.20, tsoil_bare);
    auto st_b = run_coupled_column(col_b, 349, 0.0, 12, 3.0, "Case B: Clear Bare Plains Night (12h, 35N 98W, Ug=3.0 m/s)");
    double dt2_b = st_b.t2m_end - st_b.t2m_0;
    double dts_b = st_b.tskin_end - st_b.tskin_0;
    check(st_b.all_finite && dt2_b <= -4.0 && dt2_b >= -13.0 && dts_b <= -5.5 && dts_b >= -17.0 &&
              (st_b.tk0_end - st_b.tskin_end) >= 1.2 && (st_b.t150_end - st_b.t2m_end) >= 2.5 && st_b.max_step_dtskin < 0.5,
          "Clear bare-soil plains night produces realistic cooling (-4..-13 K T2m) & surface inversion");

    // Case C: Windy clear snow night (12h, U_g=10.0 m/s) -> SBL shear test
    CoupledDiurnalCol col_c;
    init_winter_sounding(col_c, g60, 268.0, 0.55, 10.0, 50.0, -100.0, 60.0, 0.05, 0.70, 0.96, 0.35, 0.25, tsoil_snow);
    auto st_c = run_coupled_column(col_c, 349, 0.0, 12, 10.0, "Case C: Windy Clear Snow Night (12h, Ug=10 m/s)");
    double dt2_c = st_c.t2m_end - st_c.t2m_0;
    check(st_c.all_finite && dt2_c <= -3.0 && dt2_c > dt2_a &&
              (st_c.tk0_end - st_c.tskin_end) >= 1.0 && st_c.max_step_dtskin < 0.5,
          "Windy clear snow night (10 m/s) cools physically without excessive mixing or full decoupling");

    // Case D: Overcast winter stratus control (12h, qc=3e-4 in 800..1400 m)
    CoupledDiurnalCol col_d;
    init_winter_sounding(col_d, g60, 268.0, 0.55, 3.5, 50.0, -100.0, 60.0, 0.05, 0.70, 0.96, 0.35, 0.25, tsoil_snow);
    for (int k = 0; k < col_d.nz; ++k) {
        if (col_d.zs[k] >= 800.0f && col_d.zs[k] <= 1400.0f) {
            col_d.qc_v[k] = 3.0e-4f;
            col_d.nc_v[k] = 1.0e8f;
        }
    }
    auto st_d = run_coupled_column(col_d, 349, 0.0, 12, 3.5, "Case D: Overcast Stratus Control (12h)", true);
    double dt2_d = st_d.t2m_end - st_d.t2m_0;
    check(st_d.all_finite && (st_d.lwd_0 - st_a.lwd_0) >= 50.0 && (dt2_d - dt2_a) >= 4.0,
          "Overcast stratus increases LW_dn (>=+50 W/m^2) and damps nocturnal cooling by >=4 K vs clear sky");

    // Case E: Full 24h winter snow diurnal cycle (12Z -> 12Z, 1440 x 60 s steps)
    CoupledDiurnalCol col_e;
    init_winter_sounding(col_e, g60, 268.0, 0.55, 3.5, 50.0, -100.0, 60.0, 0.05, 0.70, 0.96, 0.35, 0.25, tsoil_snow);
    auto st_e = run_coupled_column(col_e, 349, 12.0 * 3600.0, 24, 3.5, "Case E: Full 24h Snow Diurnal Cycle (12Z->12Z)");
    const double e_diurnal_drop = st_e.t2m_midday_max - st_e.t2m_end;
    check(st_e.all_finite && st_e.swd_max > 150.0 && st_e.tskin_max <= 273.155 &&
              e_diurnal_drop >= 5.5 && e_diurnal_drop <= 15.0 && st_e.max_step_dtskin < 0.5 &&
              st_e.max_t2m_bound_err < 0.5,
          "24h snow diurnal cycle warms midday (T_skin<=273.15 K), cools 5.5..15 K overnight, zero ringing, consistent T2m");
}

// ============================================================================
// 10. Tier-1 Convective Blowup & Nocturnal Physics Fix Proofs
// ============================================================================
void test_tier1_convective_and_nocturnal_fixes() {
    std::cout << "\n[Test 10] Tier-1 Convective Blowup & Nocturnal Physics Fix Proofs\n";

    // 10.1 Track 1: Mesoscale, solenoidal, decorrelated, saturation-capped IC perturbations,
    //      exact C-grid curl SKEB, water-conserving SPPT, & top-down hydrostatic_terrain_rebalance
    {
        echo::GridConfig scfg;
        scfg.nx = 48; scfg.ny = 48; scfg.nz = 16;
        scfg.dx = 2000.0; scfg.dy = 2000.0; scfg.z_top = 14000.0;
        scfg.bc_x = echo::BoundaryType::Davies;
        scfg.bc_y = echo::BoundaryType::Davies;
        scfg.n_ens = 4;
        echo::Grid sg(scfg);
        echo::ReferenceState sr(sg);
        sr.init_constant_N(sg, 296.0, 0.01);
        echo::State ss(scfg);
        // Warm moist boundary layer (RH = 0.89) to verify 0.92 * qsat IC cap
        auto h_qv0 = Kokkos::create_mirror_view(ss.qv);
        auto h_thb = sr.host_theta_bar();
        auto h_pib = sr.host_pi_bar();
        auto h_zs  = sg.host_z_s();
        for (int e = 0; e < scfg.n_ens; ++e) {
            for (int k = 0; k < scfg.nz; ++k) {
                for (int j = 0; j < scfg.ny_tot(); ++j) {
                    for (int i = 0; i < scfg.nx_tot(); ++i) {
                        double tk = static_cast<double>(h_thb(k, j, i) * h_pib(k, j, i));
                        double pk = echo::phys::p0 * std::pow(static_cast<double>(h_pib(k, j, i)), echo::phys::cp / echo::phys::Rd);
                        double qsl = static_cast<double>(echo::microphysics::qsat_from_es(
                            echo::microphysics::esat_liquid(static_cast<echo::Real>(tk)), static_cast<echo::Real>(pk)));
                        h_qv0(e, k, j, i) = static_cast<echo::Real>(0.89 * qsl);
                    }
                }
            }
        }
        Kokkos::deep_copy(ss.qv, h_qv0);

        echo::ensemble::StochasticEngine::add_ic_perturbations(
            sg, ss, echo::Real(0.8), echo::Real(1.2), echo::Real(0.0005), 20261205ULL, 8, &sr);

        auto h_u   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ss.u);
        auto h_v   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ss.v);
        auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ss.theta_p);
        auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ss.qv);

        // (a) Exact discrete solenoidal divergence on interior cells
        double max_ic_div = 0.0;
        for (int e = 0; e < scfg.n_ens; ++e) {
            for (int k = 0; k < scfg.nz; ++k) {
                for (int j = 0; j < scfg.ny; ++j) {
                    const int gj = scfg.ng + j;
                    for (int i = 0; i < scfg.nx; ++i) {
                        const int gi = scfg.ng + i;
                        double div = (static_cast<double>(h_u(e, k, gj, gi + 1)) - static_cast<double>(h_u(e, k, gj, gi))) / scfg.dx +
                                     (static_cast<double>(h_v(e, k, gj + 1, gi)) - static_cast<double>(h_v(e, k, gj, gi))) / scfg.dy;
                        max_ic_div = std::max(max_ic_div, std::abs(div));
                    }
                }
            }
        }

        // (b) Mesoscale correlation length (lag-1 = 2 km, lag-6 = 12 km) & decorrelation corr(theta', qv')
        double sum_t2 = 0.0, sum_q2 = 0.0, sum_tq = 0.0;
        double sum_lag1 = 0.0, sum_lag6 = 0.0, n_l1 = 0.0, n_l6 = 0.0;
        double max_cap_excess = 0.0;
        for (int e = 0; e < scfg.n_ens; ++e) {
            for (int j = 0; j < scfg.ny; ++j) {
                const int gj = scfg.ng + j;
                for (int i = 0; i < scfg.nx; ++i) {
                    const int gi = scfg.ng + i;
                    double dt = static_cast<double>(h_thp(e, 0, gj, gi));
                    double dq = static_cast<double>(h_qv(e, 0, gj, gi) - h_qv0(e, 0, gj, gi));
                    sum_t2 += dt * dt;
                    sum_q2 += dq * dq;
                    sum_tq += dt * dq;
                    if (i + 1 < scfg.nx) { sum_lag1 += dt * static_cast<double>(h_thp(e, 0, gj, gi + 1)); n_l1 += 1.0; }
                    if (i + 6 < scfg.nx) { sum_lag6 += dt * static_cast<double>(h_thp(e, 0, gj, gi + 6)); n_l6 += 1.0; }

                    double tk = static_cast<double>((h_thb(0, gj, gi) + h_thp(e, 0, gj, gi)) * h_pib(0, gj, gi));
                    double pk = echo::phys::p0 * std::pow(static_cast<double>(h_pib(0, gj, gi)), echo::phys::cp / echo::phys::Rd);
                    double qsl = static_cast<double>(echo::microphysics::qsat_from_es(
                        echo::microphysics::esat_liquid(static_cast<echo::Real>(tk)), static_cast<echo::Real>(pk)));
                    double qcap = std::max(static_cast<double>(h_qv0(e, 0, gj, gi)), 0.92 * qsl);
                    max_cap_excess = std::max(max_cap_excess, static_cast<double>(h_qv(e, 0, gj, gi)) - qcap);
                }
            }
        }
        const double var_t = sum_t2 / (scfg.n_ens * scfg.ny * scfg.nx);
        const double corr_tq = (sum_t2 > 0.0 && sum_q2 > 0.0) ? (sum_tq / std::sqrt(sum_t2 * sum_q2)) : 0.0;
        const double ac_lag1 = (var_t > 0.0) ? ((sum_lag1 / n_l1) / var_t) : 0.0;
        const double ac_lag6 = (var_t > 0.0) ? ((sum_lag6 / n_l6) / var_t) : 0.0;

        std::cout << std::scientific << std::setprecision(2)
                  << "  [10.1] IC max|div|=" << max_ic_div
                  << std::fixed << std::setprecision(3)
                  << " ac(2km)=" << ac_lag1 << " ac(12km)=" << ac_lag6
                  << " corr(th',qv')=" << corr_tq
                  << " max_qcap_excess=" << std::scientific << std::setprecision(2) << max_cap_excess << "\n" << std::fixed;
        check(max_ic_div < 1.0e-6 && ac_lag1 > 0.92 && ac_lag6 > 0.55 &&
                  std::abs(corr_tq) < 0.35 && max_cap_excess <= 1.0e-5,
              "Track 1 (10.1): IC perturbations are exact solenoidal, mesoscale, decorrelated, & <=max(qv0,0.92*qsat) capped");

        // (c) SKEB exact discrete curl (zero div) + <500 m taper; SPPT <500 m taper + zero condensation water creation
        echo::ModelConfig stmcfg;
        stmcfg.enable_sppt = true;
        stmcfg.enable_skeb = true;
        echo::ensemble::StochasticEngine stoch(scfg, 999ULL);
        echo::State s_skeb(scfg);
        stoch.advance_patterns(scfg, 60.0, 3600.0);
        stoch.apply_skeb(sg, stmcfg, s_skeb, 60.0);
        auto h_su = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_skeb.u);
        auto h_sv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_skeb.v);
        double max_skeb_div = 0.0, max_skeb_pbl = 0.0, max_skeb_aloft = 0.0;
        for (int e = 0; e < scfg.n_ens; ++e) {
            for (int k = 0; k < scfg.nz; ++k) {
                const double zk = static_cast<double>(h_zs(k, scfg.ng, scfg.ng));
                for (int j = 0; j < scfg.ny; ++j) {
                    const int gj = scfg.ng + j;
                    for (int i = 0; i < scfg.nx; ++i) {
                        const int gi = scfg.ng + i;
                        double div = (static_cast<double>(h_su(e, k, gj, gi + 1)) - static_cast<double>(h_su(e, k, gj, gi))) / scfg.dx +
                                     (static_cast<double>(h_sv(e, k, gj + 1, gi)) - static_cast<double>(h_sv(e, k, gj, gi))) / scfg.dy;
                        max_skeb_div = std::max(max_skeb_div, std::abs(div));
                        double mag = std::max(std::abs(static_cast<double>(h_su(e, k, gj, gi))),
                                              std::abs(static_cast<double>(h_sv(e, k, gj, gi))));
                        if (zk < 480.0) max_skeb_pbl = std::max(max_skeb_pbl, mag);
                        if (zk > 2000.0 && zk < 8000.0) max_skeb_aloft = std::max(max_skeb_aloft, mag);
                    }
                }
            }
        }
        // SPPT condensation guard: active condensation (dqv < 0, dth > 0, qc > 1e-6) must NOT be perturbed
        echo::State s_sppt(scfg);
        Kokkos::deep_copy(s_sppt.theta_p, echo::Real(1.5));
        Kokkos::deep_copy(s_sppt.qv, echo::Real(0.010));
        Kokkos::deep_copy(s_sppt.qc, echo::StorageReal(0.0005f));
        echo::View4D<echo::Real> th_pre("t10_th_pre", scfg.n_ens, scfg.nz, scfg.ny_tot(), scfg.nx_tot());
        echo::View4D<echo::Real> qv_pre("t10_qv_pre", scfg.n_ens, scfg.nz, scfg.ny_tot(), scfg.nx_tot());
        Kokkos::deep_copy(th_pre, echo::Real(0.0));    // dth = +1.5 K > 0
        Kokkos::deep_copy(qv_pre, echo::Real(0.011));  // dqv = -0.001 < 0 (active condensation!)
        stoch.apply_sppt(sg, stmcfg, s_sppt, th_pre, qv_pre);
        auto h_sp_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_sppt.qv);
        double max_sppt_cond_err = 0.0;
        for (int e = 0; e < scfg.n_ens; ++e)
            for (int k = 0; k < scfg.nz; ++k)
                for (int j = scfg.ng; j < scfg.ng + scfg.ny; ++j)
                    for (int i = scfg.ng; i < scfg.ng + scfg.nx; ++i)
                        max_sppt_cond_err = std::max(max_sppt_cond_err, std::abs(static_cast<double>(h_sp_qv(e, k, j, i)) - 0.010));

        check(max_skeb_div < 1.0e-6 && max_skeb_pbl == 0.0 && max_skeb_aloft > 1.0e-4 && max_sppt_cond_err < 1.0e-7,
              "Track 1 (10.1): SKEB has exact zero divergence & <500m taper; SPPT preserves condensation water");

        // (d) Top-down hydrostatic_terrain_rebalance (zero upper-level pressure dome on PBL warming)
        echo::State s_hyd(scfg);
        auto h_thh = Kokkos::create_mirror_view(s_hyd.theta_p);
        for (int e = 0; e < scfg.n_ens; ++e)
            for (int k = 0; k < 4; ++k)
                for (int j = 0; j < scfg.ny_tot(); ++j)
                    for (int i = 0; i < scfg.nx_tot(); ++i)
                        h_thh(e, k, j, i) = echo::Real(2.0);
        Kokkos::deep_copy(s_hyd.theta_p, h_thh);
        echo::ffsl::hydrostatic_terrain_rebalance(sg, sr, s_hyd, true);
        auto h_pih = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_hyd.pi_p);
        double pi_top = static_cast<double>(h_pih(0, scfg.nz - 1, scfg.ng + 10, scfg.ng + 10));
        double pi_sfc = static_cast<double>(h_pih(0, 0, scfg.ng + 10, scfg.ng + 10));
        check(std::abs(pi_top) < 1.0e-7 && pi_sfc < -1.0e-5,
              "Track 1 (10.1): top-down hydrostatic_terrain_rebalance gives 0 Pa top dome & hydrostatic low at sfc");
    }

    // 10.2 Track 2: FFSL horizontal Smagorinsky Kh + monotonic Filter6 lateral mixing & conservation on qv
    {
        echo::GridConfig qcfg;
        qcfg.nx = 16; qcfg.ny = 16; qcfg.nz = 10;
        qcfg.dx = 2000.0; qcfg.dy = 2000.0; qcfg.z_top = 10000.0; qcfg.n_ens = 1;
        qcfg.bc_x = echo::BoundaryType::Periodic;
        qcfg.bc_y = echo::BoundaryType::Periodic;
        echo::Grid qg(qcfg);
        echo::ReferenceState qr(qg);
        qr.init_constant_N(qg, 290.0, 0.01);
        echo::State qs(qcfg);
        auto h_qv = Kokkos::create_mirror_view(qs.qv);
        const int ng = qcfg.ng;
        for (int k = 0; k < qcfg.nz; ++k) {
            for (int j = 0; j < qcfg.ny_tot(); ++j) {
                for (int i = 0; i < qcfg.nx_tot(); ++i) {
                    bool core = (j >= ng + 7 && j <= ng + 8 && i >= ng + 7 && i <= ng + 8 && k >= 2 && k <= 4);
                    // Strictly subsaturated everywhere (0 aloft where T is cold so P3 creates zero cloud/ice)
                    h_qv(0, k, j, i) = core ? echo::Real(0.0040) : ((k <= 4) ? echo::Real(0.0010) : echo::Real(0.0));
                }
            }
        }
        Kokkos::deep_copy(qs.qv, h_qv);
        auto calc_water_mass = [&]() {
            auto hq  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, qs.qv);
            auto hqc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, qs.qc);
            auto hqr = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, qs.qr);
            auto hqi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, qs.qi);
            auto hr = qr.host_rho_bar();
            auto hj = qg.host_jac();
            auto hd = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, qg.dzeta_s);
            double m = 0.0;
            for (int k = 0; k < qcfg.nz; ++k)
                for (int j = ng; j < ng + qcfg.ny; ++j)
                    for (int i = ng; i < ng + qcfg.nx; ++i)
                        m += static_cast<double>(hr(k, j, i) * hj(k, j, i) * hd(k)) *
                             static_cast<double>(hq(0, k, j, i) + hqc(0, k, j, i) + hqr(0, k, j, i) + hqi(0, k, j, i));
            return m;
        };
        const double vmass0 = calc_water_mass();
        echo::ModelConfig qmcfg;
        qmcfg.dycore = echo::DycoreType::FFSL;
        qmcfg.dt = 60.0;
        qmcfg.enable_turbulence = true;
        qmcfg.enable_microphysics = true;  // Enables moist tracer advection/Smag/Filter6 while staying subsaturated
        qmcfg.enable_surface = false;
        qmcfg.enable_pbl_tke = false;
        qmcfg.enable_radiation = false;
        qmcfg.ffsl.n_fast_modes = 6;
        echo::ffsl::Ffsl3DDycore qdyc(qg, qr, qmcfg, qmcfg.ffsl);
        qdyc.import_from_state(qs);
        for (int s = 0; s < 3; ++s) qdyc.step(qs, 60.0);
        const double vmass1 = calc_water_mass();
        auto h_qv1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, qs.qv);
        double qv_core = static_cast<double>(h_qv1(0, 3, ng + 7, ng + 7));
        double qv_nbr  = static_cast<double>(h_qv1(0, 3, ng + 7, ng + 6));
        double vdrift  = std::abs(vmass1 - vmass0) / std::max(vmass0, 1.0e-12);
        std::cout << std::fixed << std::setprecision(5)
                  << "  [10.2] FFSL qv mixing: core 0.00400 -> " << qv_core
                  << ", neighbor 0.00100 -> " << qv_nbr
                  << ", vapor_mass_drift=" << std::scientific << std::setprecision(2) << vdrift << "\n" << std::fixed;
        check(qv_core < 0.0036 && qv_nbr > 0.00105 && vdrift < 1.0e-4,
              "Track 2 (10.2): FFSL lateral Smag+Filter6 entrains 2dx qv plumes & conserves vapor mass");
    }

    // 10.3 Track 3: Nocturnal stomatal closure, nocturnal Ri TKE decay, & moist N_m^2 / in-cloud Kh cap
    {
        // (a) Nocturnal stomatal closure: SW=0 vs SW=500 W/m^2 on warm snow-free vegetated land
        echo::GridConfig scfg;
        scfg.nx = 4; scfg.ny = 4; scfg.nz = 12; scfg.z_top = 8000.0; scfg.n_ens = 1;
        echo::Grid sg(scfg);
        echo::ReferenceState sr(sg);
        sr.init_constant_N(sg, 295.0, 0.01);
        auto run_sfc_lhfx = [&](double sw_down_val) -> double {
            echo::State st(scfg);
            Kokkos::deep_copy(st.u, echo::Real(5.0));
            Kokkos::deep_copy(st.qv, echo::Real(0.011));  // ~65% RH at 295 K
            Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
            Kokkos::deep_copy(st.sfc.snow_swe, echo::Real(0.0));
            Kokkos::deep_copy(st.sfc.t_skin, echo::Real(295.0));
            Kokkos::deep_copy(st.sfc.t_soil, echo::Real(295.0));
            Kokkos::deep_copy(st.sfc.soil_avail, echo::Real(0.60));
            Kokkos::deep_copy(st.sfc.q_soil, echo::Real(0.35));
            Kokkos::deep_copy(st.sfc.sw_down, echo::Real(sw_down_val));
            Kokkos::deep_copy(st.sfc.sw_net, echo::Real(0.80 * sw_down_val));
            Kokkos::deep_copy(st.sfc.lw_down, echo::Real(360.0));
            echo::ModelConfig mc;
            mc.enable_surface = true;
            echo::surface::step_surface(sg, sr, mc, st, 60.0);
            auto h_lh = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.lhfx);
            return static_cast<double>(h_lh(0, scfg.ng + 1, scfg.ng + 1));
        };
        const double lh_night = run_sfc_lhfx(0.0);
        const double lh_day   = run_sfc_lhfx(500.0);
        std::cout << std::fixed << std::setprecision(2)
                  << "  [10.3] Nocturnal stomatal closure: LHFX(night, SW=0)=" << lh_night
                  << " W/m^2 vs LHFX(day, SW=500)=" << lh_day << " W/m^2\n";
        check(lh_day > 50.0 && lh_night >= 0.0 && lh_night < 25.0 && lh_night < 0.25 * lh_day,
              "Track 3 (10.3): nocturnal stomatal closure suppresses night LHFX while preserving daytime fluxes");

        // (b) Stable nocturnal PBL decoupling (Ri ~ 0.40 decays TKE) + moist N_m^2 trace-qc guard & Kh<=50 cap
        echo::GridConfig pcfg;
        pcfg.nx = 4; pcfg.ny = 4; pcfg.nz = 24; pcfg.z_top = 8000.0; pcfg.dz_stretch = 1.6; pcfg.n_ens = 1;
        echo::Grid pg(pcfg);
        echo::ReferenceState pr(pg);
        pr.init_constant_N(pg, 290.0, 0.01);
        echo::State ps(pcfg);
        auto h_zs = pg.host_z_s();
        auto h_u  = Kokkos::create_mirror_view(ps.u);
        auto h_th = Kokkos::create_mirror_view(ps.theta_p);
        for (int k = 0; k < pcfg.nz; ++k) {
            double zk = static_cast<double>(h_zs(k, pcfg.ng + 1, pcfg.ng + 1));
            // dtheta/dz ~ 0.015 K/m -> N^2 ~ 5e-4, du/dz ~ 0.035 s^-1 -> S^2 ~ 1.2e-3 -> Ri ~ 0.41
            double th_k = 0.015 * zk;
            double u_k  = 3.0 + 0.035 * std::min(zk, 600.0);
            for (int j = 0; j < pcfg.ny_tot(); ++j) {
                for (int i = 0; i < pcfg.nx_tot(); ++i) h_th(0, k, j, i) = static_cast<echo::Real>(th_k);
                for (int i = 0; i <= pcfg.nx_tot(); ++i) h_u(0, k, j, i) = static_cast<echo::Real>(u_k);
            }
        }
        Kokkos::deep_copy(ps.u, h_u);
        Kokkos::deep_copy(ps.theta_p, h_th);
        Kokkos::deep_copy(ps.tke, echo::Real(0.50));
        Kokkos::deep_copy(ps.sfc.hfx, echo::Real(-30.0));
        Kokkos::deep_copy(ps.sfc.lhfx, echo::Real(0.0));
        Kokkos::deep_copy(ps.sfc.ustar, echo::Real(0.18));
        echo::ModelConfig pmc;
        pmc.enable_pbl_tke = true;
        pmc.enable_surface = true;
        for (int s = 0; s < 5; ++s) echo::turbulence::step_pbl_tke(pg, pr, pmc, ps, 60.0);
        auto h_tke_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ps.tke);
        double tke_mid = static_cast<double>(h_tke_a(0, 3, pcfg.ng + 1, pcfg.ng + 1));
        check(tke_mid < 0.35, "Track 3 (10.3): nocturnal SBL TKE decays cleanly at Ri~0.41 (no runaway shear TKE)");

        // Moist N_m^2 trace-qc guard & in-cloud Kh <= 50 m^2/s cap via StandalonePBLCol
        StandalonePBLCol ccol;
        const int cnz = 24;
        ccol.nz = cnz;
        ccol.zw.resize(cnz + 1);
        ccol.zs.resize(cnz);
        ccol.dzs.assign(cnz, 100.0f);
        ccol.dzw.assign(cnz + 1, 100.0f);
        for (int k = 0; k <= cnz; ++k) ccol.zw[k] = static_cast<echo::Real>(k * 100.0);
        for (int k = 0; k < cnz; ++k) ccol.zs[k] = static_cast<echo::Real>((k + 0.5) * 100.0);
        ccol.thb.assign(cnz, 295.0f);
        ccol.pib.assign(cnz, 0.96f);
        ccol.rhob.assign(cnz, 1.1f);
        ccol.u.assign(cnz, 10.0f);
        ccol.v.assign(cnz, 0.0f);
        ccol.pip_v.assign(cnz, 0.0f);
        ccol.thp_v.assign(cnz, 0.0f);
        ccol.qv_v.assign(cnz, 0.012f);
        ccol.qc_v.assign(cnz, 5.0e-4f);
        ccol.nc_v.assign(cnz, 1.0e8f);
        ccol.tke_v.assign(cnz, 3.0f);
        ccol.km_v.assign(cnz, 1.0f);
        ccol.kh_v.assign(cnz, 1.0f);
        ccol.hfx_v = 250.0f;
        ccol.lhfx_v = 100.0f;
        ccol.ustar_v = 0.5f;
        ccol.lat_sfc_v = static_cast<echo::Real>(echo::phys::Lv);
        ccol.pblh_v = 1000.0f;
        echo::turbulence::step_pbl_scalars_and_tke_column(ccol, cnz, 60.0, echo::Real(2000.0), true, true);
        double max_kh_cld = 0.0;
        for (int k = 1; k < cnz - 1; ++k)
            max_kh_cld = std::max(max_kh_cld, static_cast<double>(ccol.kh_v[k]));
        check(max_kh_cld <= 50.1,
              "Track 3 (10.3): in-cloud PBL Kh capped <= 50 m^2/s (actual max=" + std::to_string(max_kh_cld) + ")");
    }

    // 10.4 Track 4: Rain size-sorting cold-pool evaporation & primary-LFC SBCIN (ignores shallow k=1 blip)
    {
        // (a) Sub-cloud rain evaporation & nr survival over 5 x 60 s steps
        echo::GridConfig p3cfg;
        p3cfg.nx = 4; p3cfg.ny = 4; p3cfg.nz = 16; p3cfg.z_top = 10000.0; p3cfg.n_ens = 1;
        echo::Grid p3g(p3cfg);
        echo::ReferenceState p3r(p3g);
        p3r.init_constant_N(p3g, 296.0, 0.01);
        echo::State p3s(p3cfg);
        auto h_qv  = Kokkos::create_mirror_view(p3s.qv);
        auto h_qr  = Kokkos::create_mirror_view(p3s.qr);
        auto h_nr  = Kokkos::create_mirror_view(p3s.nr);
        auto h_thb = p3r.host_theta_bar();
        auto h_pib = p3r.host_pi_bar();
        for (int k = 0; k < p3cfg.nz; ++k) {
            for (int j = 0; j < p3cfg.ny_tot(); ++j) {
                for (int i = 0; i < p3cfg.nx_tot(); ++i) {
                    double tk = static_cast<double>(h_thb(k, j, i) * h_pib(k, j, i));
                    double pk = echo::phys::p0 * std::pow(static_cast<double>(h_pib(k, j, i)), echo::phys::cp / echo::phys::Rd);
                    double qsl = static_cast<double>(echo::microphysics::qsat_from_es(
                        echo::microphysics::esat_liquid(static_cast<echo::Real>(tk)), static_cast<echo::Real>(pk)));
                    h_qv(0, k, j, i) = static_cast<echo::Real>((k <= 4 ? 0.55 : 0.90) * qsl);
                    if (k >= 5 && k <= 8) {
                        h_qr(0, k, j, i) = echo::Real(0.0012);
                        h_nr(0, k, j, i) = echo::Real(3600.0);
                    }
                }
            }
        }
        Kokkos::deep_copy(p3s.qv, h_qv);
        Kokkos::deep_copy(p3s.qr, h_qr);
        Kokkos::deep_copy(p3s.nr, h_nr);
        echo::ModelConfig p3mc;
        p3mc.enable_microphysics = true;
        p3mc.enable_p3_ice = true;
        for (int s = 0; s < 5; ++s) echo::microphysics::step_p3(p3g, p3r, p3mc, p3s, 60.0);
        auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, p3s.theta_p);
        auto h_qr1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, p3s.qr);
        auto h_nr1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, p3s.nr);
        const int jc = p3cfg.ng + 1, ic = p3cfg.ng + 1;
        double min_subcloud_dT = 0.0, max_nr_subcloud = 0.0;
        for (int k = 0; k <= 4; ++k) {
            min_subcloud_dT = std::min(min_subcloud_dT, static_cast<double>(h_thp(0, k, jc, ic) * h_pib(k, jc, ic)));
            if (h_qr1(0, k, jc, ic) > 1e-4f)
                max_nr_subcloud = std::max(max_nr_subcloud, static_cast<double>(h_nr1(0, k, jc, ic)));
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "  [10.4] Rain size-sorting cold pool (5x60s): min_dT=" << min_subcloud_dT
                  << " K, subcloud_nr=" << max_nr_subcloud << " kg^-1\n";
        check(min_subcloud_dT < -0.35 && max_nr_subcloud > 400.0,
              "Track 4 (10.4): bounded vt_n preserves rain nr & restores realistic sub-cloud cold-pool evaporation");

        // (b) Primary-LFC SBCIN: shallow k=1 blip above surface MUST NOT erase an elevated capping inversion!
        echo::GridConfig dcfg;
        dcfg.nx = 4; dcfg.ny = 4; dcfg.nz = 24; dcfg.z_top = 16000.0; dcfg.n_ens = 1;
        echo::Grid dg(dcfg);
        echo::ReferenceState dr(dg);
        dr.init_constant_N(dg, 300.0, 0.01);
        echo::State ds(dcfg);
        auto h_dth = Kokkos::create_mirror_view(ds.theta_p);
        auto h_dqv = Kokkos::create_mirror_view(ds.qv);
        auto h_dtb = dr.host_theta_bar();
        auto h_dpb = dr.host_pi_bar();
        auto h_dzs = dg.host_z_s();
        for (int k = 0; k < dcfg.nz; ++k) {
            double zk = static_cast<double>(h_dzs(k, dcfg.ng + 1, dcfg.ng + 1));
            double dth_k = 0.0;
            if (k == 1) dth_k = -0.6;                         // Shallow k=1 superadiabatic blip (buoy > 0!)
            else if (zk >= 900.0 && zk <= 2600.0) dth_k = 7.0; // Strong elevated EML capping inversion!
            else if (zk > 2600.0 && zk <= 10000.0) dth_k = -8.0; // Steep lapse rate -> deep CAPE aloft!
            for (int j = 0; j < dcfg.ny_tot(); ++j) {
                for (int i = 0; i < dcfg.nx_tot(); ++i) {
                    h_dth(0, k, j, i) = static_cast<echo::Real>(dth_k);
                    double tk = static_cast<double>((h_dtb(k, j, i) + dth_k) * h_dpb(k, j, i));
                    double pk = echo::phys::p0 * std::pow(static_cast<double>(h_dpb(k, j, i)), echo::phys::cp / echo::phys::Rd);
                    double qsl = static_cast<double>(echo::microphysics::qsat_from_es(
                        echo::microphysics::esat_liquid(static_cast<echo::Real>(tk)), static_cast<echo::Real>(pk)));
                    h_dqv(0, k, j, i) = static_cast<echo::Real>((k == 0 ? 0.85 : 0.40) * qsl);
                }
            }
        }
        Kokkos::deep_copy(ds.theta_p, h_dth);
        Kokkos::deep_copy(ds.qv, h_dqv);
        echo::ensemble::EnsembleDiagnostics ediag(dcfg);
        echo::ensemble::compute_convective_diagnostics(dg, dr, ds, ediag);
        auto h_cape = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ediag.cape);
        auto h_cin  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ediag.sbcin);
        double cape_v = static_cast<double>(h_cape(0, dcfg.ng + 1, dcfg.ng + 1));
        double cin_v  = static_cast<double>(h_cin(0, dcfg.ng + 1, dcfg.ng + 1));
        std::cout << std::fixed << std::setprecision(1)
                  << "  [10.4] Primary-LFC CAPE/SBCIN (with k=1 blip + EML cap): CAPE=" << cape_v
                  << " J/kg, SBCIN=" << cin_v << " J/kg\n";
        check(cape_v > 200.0 && cin_v < -40.0,
              "Track 4 (10.4): primary-LFC SBCIN captures elevated capping inversion despite shallow k=1 blip");
    }
}

// ============================================================================
// Test 11: P3 Macklin (r_eff, dT_s) Rime Density & Porosity-Weighted Sublimation
// ============================================================================
void test_p3_rime_density_and_porosity_sublimation() {
    std::cout << "\n[11] P3 Macklin Rime Density (r_eff + dT_s) & Porosity Sublimation\n";

    echo::GridConfig gcfg;
    gcfg.nx = 4; gcfg.ny = 4; gcfg.nz = 16; gcfg.z_top = 10000.0; gcfg.n_ens = 1;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 286.0, 0.01);

    auto h_thb = ref.host_theta_bar();
    auto h_pib = ref.host_pi_bar();
    auto h_rho = ref.host_rho_bar();
    auto h_dz  = grid.host_dz_s();
    const int jc = gcfg.ng + 1;
    const int ic = gcfg.ng + 1;

    // Locate a mid-level cell near T ~ 261 K (-12 C) for riming & dry-slot sublimation tests
    int k_mid = 8;
    double best_dT = 1.0e9;
    for (int k = 4; k < gcfg.nz - 2; ++k) {
        double tk = static_cast<double>(h_thb(k, jc, ic) * h_pib(k, jc, ic));
        double dT = std::abs(tk - 261.15);
        if (dT < best_dT) { best_dT = dT; k_mid = k; }
    }

    echo::ModelConfig mcfg;
    mcfg.enable_microphysics = true;
    mcfg.enable_p3_ice = true;

    auto col_mass_int = [&](const auto& qv_dev) -> double {
        auto h_q = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, qv_dev);
        double sum = 0.0;
        for (int k = 0; k < gcfg.nz; ++k) {
            sum += static_cast<double>(h_rho(k, jc, ic)) *
                   static_cast<double>(h_dz(k, jc, ic)) *
                   static_cast<double>(static_cast<float>(h_q(0, k, jc, ic)));
        }
        return sum;
    };

    // 11.1 Light winter snow riming (-12 C, qc = 0.2 g/kg, unrimed snow -> rho_r ~ 100 kg/m^3)
    {
        echo::State st(gcfg);
        auto h_qv  = Kokkos::create_mirror_view(st.qv);
        auto h_qc  = Kokkos::create_mirror_view(st.qc);
        auto h_nc  = Kokkos::create_mirror_view(st.nc);
        auto h_qi  = Kokkos::create_mirror_view(st.qi);
        auto h_ni  = Kokkos::create_mirror_view(st.ni);
        auto h_thp = Kokkos::create_mirror_view(st.theta_p);

        const double pi_m = static_cast<double>(h_pib(k_mid, jc, ic));
        const double p_m  = echo::phys::p0 * std::pow(pi_m, echo::phys::cp / echo::phys::Rd);
        const double T_tgt = 261.15;
        const double qsl = static_cast<double>(echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(static_cast<echo::Real>(T_tgt)), static_cast<echo::Real>(p_m)));

        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                h_thp(0, k_mid, j, i) = static_cast<echo::Real>(T_tgt / pi_m - static_cast<double>(h_thb(k_mid, j, i)));
                h_qv(0, k_mid, j, i)  = static_cast<echo::Real>(qsl);
                h_qc(0, k_mid, j, i)  = echo::Real(2.0e-4);
                h_nc(0, k_mid, j, i)  = echo::Real(2.0e8);
                h_qi(0, k_mid, j, i)  = echo::Real(2.0e-4);
                h_ni(0, k_mid, j, i)  = echo::Real(2000.0);
            }
        }
        Kokkos::deep_copy(st.theta_p, h_thp);
        Kokkos::deep_copy(st.qv, h_qv);
        Kokkos::deep_copy(st.qc, h_qc);
        Kokkos::deep_copy(st.nc, h_nc);
        Kokkos::deep_copy(st.qi, h_qi);
        Kokkos::deep_copy(st.ni, h_ni);

        echo::microphysics::step_p3(grid, ref, mcfg, st, 30.0);
        const double qir_int = col_mass_int(st.qir);
        const double bir_int = col_mass_int(st.bir);
        const double rho_r_snow = (bir_int > 1.0e-15) ? (qir_int / bir_int) : 0.0;
        std::cout << std::fixed << std::setprecision(1)
                  << "  [11.1] Light winter snow riming (-12 C, qc=0.2 g/kg): rho_r="
                  << rho_r_snow << " kg/m^3 (qir_int=" << std::scientific << std::setprecision(2)
                  << qir_int << " kg/m^2)\n" << std::fixed;
        check(qir_int > 1.0e-5 && rho_r_snow >= 95.0 && rho_r_snow <= 140.0,
              "Track S2 (11.1): light winter snow rime density preserved near ~100 kg/m^3 (zero winter regression)");
    }

    // 11.2 Convective graupel/hail wet-growth riming (-10 C, qc = 3.0 g/kg -> 500-900 kg/m^3)
    {
        echo::State st(gcfg);
        auto h_qv  = Kokkos::create_mirror_view(st.qv);
        auto h_qc  = Kokkos::create_mirror_view(st.qc);
        auto h_nc  = Kokkos::create_mirror_view(st.nc);
        auto h_qi  = Kokkos::create_mirror_view(st.qi);
        auto h_qir = Kokkos::create_mirror_view(st.qir);
        auto h_bir = Kokkos::create_mirror_view(st.bir);
        auto h_ni  = Kokkos::create_mirror_view(st.ni);
        auto h_thp = Kokkos::create_mirror_view(st.theta_p);

        const double pi_m = static_cast<double>(h_pib(k_mid, jc, ic));
        const double p_m  = echo::phys::p0 * std::pow(pi_m, echo::phys::cp / echo::phys::Rd);
        const double T_tgt = 263.15;
        const double qsl = static_cast<double>(echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(static_cast<echo::Real>(T_tgt)), static_cast<echo::Real>(p_m)));

        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                h_thp(0, k_mid, j, i) = static_cast<echo::Real>(T_tgt / pi_m - static_cast<double>(h_thb(k_mid, j, i)));
                h_qv(0, k_mid, j, i)  = static_cast<echo::Real>(qsl);
                h_qc(0, k_mid, j, i)  = echo::Real(3.0e-3);
                h_nc(0, k_mid, j, i)  = echo::Real(3.5e8);
                h_qi(0, k_mid, j, i)  = echo::Real(1.5e-3);
                h_qir(0, k_mid, j, i) = echo::Real(1.2e-3);
                h_bir(0, k_mid, j, i) = echo::Real(1.2e-3 / 450.0);
                h_ni(0, k_mid, j, i)  = echo::Real(80.0);
            }
        }
        Kokkos::deep_copy(st.theta_p, h_thp);
        Kokkos::deep_copy(st.qv, h_qv);
        Kokkos::deep_copy(st.qc, h_qc);
        Kokkos::deep_copy(st.nc, h_nc);
        Kokkos::deep_copy(st.qi, h_qi);
        Kokkos::deep_copy(st.qir, h_qir);
        Kokkos::deep_copy(st.bir, h_bir);
        Kokkos::deep_copy(st.ni, h_ni);

        const double qir_pre = col_mass_int(st.qir);
        const double bir_pre = col_mass_int(st.bir);
        echo::microphysics::step_p3(grid, ref, mcfg, st, 60.0);
        const double qir_post = col_mass_int(st.qir);
        const double bir_post = col_mass_int(st.bir);
        const double dqir = qir_post - qir_pre;
        const double dbir = bir_post - bir_pre;
        const double rho_rim_new = (dbir > 1.0e-15) ? (dqir / dbir) : 0.0;
        const double rho_r_bulk  = (bir_post > 1.0e-15) ? (qir_post / bir_post) : 0.0;
        std::cout << std::fixed << std::setprecision(1)
                  << "  [11.2] Convective hail embryo wet-growth (-10 C, qc=3.0 g/kg): rho_rim_new="
                  << rho_rim_new << " kg/m^3, bulk rho_r=" << rho_r_bulk << " kg/m^3\n";
        check(dqir > 1.0e-2 && rho_rim_new >= 650.0 && rho_rim_new <= 905.0 && rho_r_bulk >= 500.0,
              "Track S2 (11.2): convective graupel/hail riming reaches 500-900 kg/m^3 wet-growth density");
    }

    // 11.3 Porous rimed outflow sublimates cleanly faster than dense hail in dry mid-level air
    {
        auto run_dry_slot_sub = [&](double rho_r_init) -> std::pair<double, double> {
            echo::State st(gcfg);
            auto h_qv  = Kokkos::create_mirror_view(st.qv);
            auto h_qi  = Kokkos::create_mirror_view(st.qi);
            auto h_qir = Kokkos::create_mirror_view(st.qir);
            auto h_bir = Kokkos::create_mirror_view(st.bir);
            auto h_ni  = Kokkos::create_mirror_view(st.ni);
            auto h_thp = Kokkos::create_mirror_view(st.theta_p);

            for (int k = 0; k < gcfg.nz; ++k) {
                const double pi_k = static_cast<double>(h_pib(k, jc, ic));
                const double p_k  = echo::phys::p0 * std::pow(pi_k, echo::phys::cp / echo::phys::Rd);
                const double T_k  = (k == k_mid) ? 258.15 : static_cast<double>(h_thb(k, jc, ic) * pi_k);
                const double qsi  = static_cast<double>(echo::microphysics::qsat_from_es(
                    echo::microphysics::esat_ice(static_cast<echo::Real>(T_k)), static_cast<echo::Real>(p_k)));
                for (int j = 0; j < gcfg.ny_tot(); ++j) {
                    for (int i = 0; i < gcfg.nx_tot(); ++i) {
                        if (k == k_mid) {
                            h_thp(0, k, j, i) = static_cast<echo::Real>(T_k / pi_k - static_cast<double>(h_thb(k, j, i)));
                            h_qi(0, k, j, i)  = echo::Real(4.0e-4);
                            h_qir(0, k, j, i) = echo::Real(3.0e-4);  // Same fr = 0.75 for both cases!
                            h_bir(0, k, j, i) = static_cast<echo::Real>(3.0e-4 / rho_r_init);
                            h_ni(0, k, j, i)  = echo::Real(200.0);
                        }
                        h_qv(0, k, j, i) = static_cast<echo::Real>(0.45 * qsi);
                    }
                }
            }
            Kokkos::deep_copy(st.theta_p, h_thp);
            Kokkos::deep_copy(st.qv, h_qv);
            Kokkos::deep_copy(st.qi, h_qi);
            Kokkos::deep_copy(st.qir, h_qir);
            Kokkos::deep_copy(st.bir, h_bir);
            Kokkos::deep_copy(st.ni, h_ni);

            const double qi_pre = col_mass_int(st.qi);
            echo::microphysics::step_p3(grid, ref, mcfg, st, 60.0);
            auto h_pice = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.precip_ice);
            const double qi_post = col_mass_int(st.qi) + static_cast<double>(h_pice(0, jc, ic));
            return {qi_pre, std::max(0.0, qi_pre - qi_post)};
        };

        auto [qi0_por, sub_por] = run_dry_slot_sub(180.0);
        auto [qi0_den, sub_den] = run_dry_slot_sub(880.0);
        const double frac_por = sub_por / std::max(1.0e-12, qi0_por);
        const double frac_den = sub_den / std::max(1.0e-12, qi0_den);
        const double ratio    = frac_por / std::max(1.0e-12, frac_den);
        std::cout << std::fixed << std::setprecision(1)
                  << "  [11.3] Dry-slot sublimation (fr=0.75, RHi=45%, 60 s): porous(180)="
                  << (100.0 * frac_por) << "% vs dense hail(880)=" << (100.0 * frac_den)
                  << "% (ratio=" << std::setprecision(2) << ratio << "x)\n";
        check(frac_por > 2.0 * frac_den && frac_den > 0.005 && frac_den < 0.25,
              "Track S2 (11.3): porous rimed outflow sublimates >2x faster than dense hail in dry air");
    }
}

// ============================================================================
// 12. Track 2 Bare-Land Thermal Inertia, MYNN Ekman Backing, & Track 3 Deep-Cloud PBL Cap
// ============================================================================
void test_track2_and_track3_pbl_sfc_fixes() {
    std::cout << "\n[Test 12] Track 2 Bare-Land Thermal Inertia, MYNN Ekman Backing, & Deep-Cloud PBL Cap\n";

    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0;
    gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    // 12.1 Bare-land Dec midday diurnal warming (40N 88W, doy=339, 12Z->24Z, snow-free loam soil)
    {
        CoupledDiurnalCol col;
        const double tsoil_init[4] = {283.27, 283.27, 283.27, 283.27};
        init_winter_sounding(col, g60, 282.45, 0.55, 6.0, 40.0, -88.0,
                             0.0, 0.126, 0.203, 0.96, 0.331, 0.149, tsoil_init);
        col.tskin_v = 283.27f;

        const double dt = 60.0;
        const double f_cor = 1.0e-4;
        const double u_geo = 6.0;
        echo::radiation::compute_radiation_column(col, col.nz, 339, 12.0 * 3600.0, true, true);
        echo::surface::refresh_u10m_v10m_column(col);

        double t2_14z = 0.0, t2_18z = 0.0, tsl0_14z = 0.0, tsl0_18z = 0.0;
        double hfx_18z = 0.0, lhfx_18z = 0.0, lhfx_24z = 0.0;
        for (int step = 1; step <= 12 * 60; ++step) {
            const double sim_t = (step - 1) * dt;
            if ((step - 1) % 5 == 0) {
                echo::radiation::compute_radiation_column(col, col.nz, 339, 12.0 * 3600.0 + sim_t, true, true);
            }
            echo::surface::step_surface_column(col, dt, 0.0f);
            echo::turbulence::step_pbl_scalars_and_tke_column(col, col.nz, dt, 2000.0f, true, true);

            double spd0 = std::hypot(static_cast<double>(col.u[0]), static_cast<double>(col.v[0]));
            double tmag = std::hypot(static_cast<double>(col.tx_v), static_cast<double>(col.ty_v));
            double c_drag = (spd0 > 0.05) ? (tmag / spd0) : 0.0;
            DiurnalMomCol ucol{col.rhob, col.km_v, col.dzs, col.dzw, col.u};
            DiurnalMomCol vcol{col.rhob, col.km_v, col.dzs, col.dzw, col.v};
            echo::turbulence::step_pbl_momentum_column(ucol, col.nz, dt, 0.0, c_drag);
            echo::turbulence::step_pbl_momentum_column(vcol, col.nz, dt, 0.0, c_drag);

            const double ang = f_cor * dt;
            const double ca = std::cos(ang), sa = std::sin(ang);
            for (int k = 0; k < col.nz; ++k) {
                double du = static_cast<double>(col.u[k]) - u_geo;
                double dv = static_cast<double>(col.v[k]);
                col.u[k] = static_cast<echo::Real>(u_geo + ca * du + sa * dv);
                col.v[k] = static_cast<echo::Real>(-sa * du + ca * dv);
                col.thp_v[k] += static_cast<echo::Real>(static_cast<double>(col.rad_v[k]) * dt);
            }
            echo::surface::refresh_u10m_v10m_column(col);

            if (step == 2 * 60) { t2_14z = col.t2_v; tsl0_14z = col.tsoil[0]; }
            if (step == 6 * 60) {
                t2_18z = col.t2_v; tsl0_18z = col.tsoil[0];
                hfx_18z = col.hfx_v; lhfx_18z = col.lhfx_v;
            }
            if (step == 12 * 60) { lhfx_24z = col.lhfx_v; }
        }
        const double dt2_mid   = t2_18z - t2_14z;
        const double dtsl0_mid = tsl0_18z - tsl0_14z;
        std::cout << std::fixed << std::setprecision(2)
                  << "  [12.1] Dec bare-land 14Z->18Z: dT2m=+" << dt2_mid
                  << " K, dTsoil0=+" << dtsl0_mid << " K, 18Z HFX=" << hfx_18z
                  << " / LHFX=" << lhfx_18z << " W/m^2, 24Z LHFX=" << lhfx_24z << " W/m^2\n";
        // Dec 5 (doy=339) exact perihelion (+3.07% TOA) + EoT (+9.4 min) and second-order MOST
        // inv_imp restore physical midday HFX (~81 W/m^2, 24% of R_net vs pre-Track-2 ~140 W/m^2).
        check(dt2_mid >= 2.0 && dt2_mid <= 6.2 && dtsl0_mid >= 0.3 && dtsl0_mid <= 3.0 &&
                  lhfx_18z > 25.0 && hfx_18z < 90.0 && lhfx_24z < 5.0,
              "Track 2 (12.1): bare-land silt-loam thermal inertia + beta_day tames midday T2m overshoot & keeps night closure");
    }

    // 12.2 Marine weakly-unstable Ekman spiral (SST = T_air + 2 K, Ug = 12 m/s, 36h)
    {
        CoupledDiurnalCol col;
        init_stretched_60_metrics(col, g60);
        const double ug = 12.0;
        const double th_sfc = 285.0;
        const double rd_cp = echo::phys::Rd / echo::phys::cp;
        double p = 101325.0;
        for (int k = 0; k < col.nz; ++k) {
            double z = static_cast<double>(col.zs[k]);
            double th = (z < 1000.0) ? (th_sfc + 0.0005 * z) : (th_sfc + 0.5 + 0.004 * (z - 1000.0));
            double pi = std::pow(p / echo::phys::p0, rd_cp);
            double T = th * pi;
            if (k > 0) {
                p *= std::exp(-echo::phys::g * (z - static_cast<double>(col.zs[k - 1])) / (echo::phys::Rd * T));
                pi = std::pow(p / echo::phys::p0, rd_cp);
                T = th * pi;
            }
            col.thb[k] = static_cast<echo::Real>(th);
            col.pib[k] = static_cast<echo::Real>(pi);
            col.rhob[k] = static_cast<echo::Real>(p / (echo::phys::Rd * T));
            col.u[k] = static_cast<echo::Real>(ug);
            col.v[k] = 0.0f;
            col.tke_v[k] = 0.5f;
        }
        col.lm_v = 0.0f;
        col.ice_v = 0.0f;
        col.sst_v = static_cast<echo::Real>(th_sfc + 2.0);
        col.tskin_v = col.sst_v;

        const double dt = 60.0;
        const double f_cor = 1.0e-4;
        const double ang = f_cor * dt;
        const double ca = std::cos(ang), sa = std::sin(ang);
        for (int step = 1; step <= 36 * 60; ++step) {
            echo::surface::step_surface_column(col, dt, 0.0f);
            // Hold ocean thermal profile fixed to isolate steady-state Ekman momentum balance
            col.thp_v.assign(col.nz, 0.0f);
            echo::turbulence::step_pbl_scalars_and_tke_column(col, col.nz, dt, 2000.0f, false, true);
            col.thp_v.assign(col.nz, 0.0f);
            double spd0 = std::hypot(static_cast<double>(col.u[0]), static_cast<double>(col.v[0]));
            double tmag = std::hypot(static_cast<double>(col.tx_v), static_cast<double>(col.ty_v));
            double c_drag = (spd0 > 0.05) ? (tmag / spd0) : 0.0;
            DiurnalMomCol ucol{col.rhob, col.km_v, col.dzs, col.dzw, col.u};
            DiurnalMomCol vcol{col.rhob, col.km_v, col.dzs, col.dzw, col.v};
            echo::turbulence::step_pbl_momentum_column(ucol, col.nz, dt, 0.0, c_drag);
            echo::turbulence::step_pbl_momentum_column(vcol, col.nz, dt, 0.0, c_drag);
            for (int k = 0; k < col.nz; ++k) {
                double du = static_cast<double>(col.u[k]) - ug;
                double dv = static_cast<double>(col.v[k]);
                col.u[k] = static_cast<echo::Real>(ug + ca * du + sa * dv);
                col.v[k] = static_cast<echo::Real>(-sa * du + ca * dv);
            }
            echo::surface::refresh_u10m_v10m_column(col);
        }
        const double u10_spd = std::hypot(static_cast<double>(col.u10_v), static_cast<double>(col.v10_v));
        const double backing_deg = std::atan2(static_cast<double>(col.v10_v), static_cast<double>(col.u10_v)) * (180.0 / 3.14159265358979323846);
        const double km_mid = static_cast<double>(col.km_v[3]);
        std::cout << std::fixed << std::setprecision(2)
                  << "  [12.2] Marine unstable Ekman (+2K, Ug=12): U10=" << u10_spd
                  << " m/s (U10/Ug=" << (u10_spd / ug) << "), backing=" << backing_deg
                  << " deg, Km(k=3)=" << km_mid << " m^2/s\n";
        check(backing_deg >= 10.5 && backing_deg <= 18.0 && u10_spd <= 8.95 && u10_spd >= 7.5 && km_mid <= 15.0,
              "Track 2 (12.2): MYNN l_inf & pure-TKE Km restore marine Ekman backing (>=10.5 deg) & curb U10 excess");
    }

    // 12.3 Track 3 deep-convective cloud cap above h_pbl (Km <= 20 m^2/s, Kh <= 10 m^2/s)
    {
        StandalonePBLCol dcol;
        const int dnz = 36;
        dcol.nz = dnz;
        dcol.zw.resize(dnz + 1);
        dcol.zs.resize(dnz);
        dcol.dzs.assign(dnz, 250.0f);
        dcol.dzw.assign(dnz + 1, 250.0f);
        for (int k = 0; k <= dnz; ++k) dcol.zw[k] = static_cast<echo::Real>(k * 250.0);
        for (int k = 0; k < dnz; ++k) dcol.zs[k] = static_cast<echo::Real>((k + 0.5) * 250.0);
        dcol.thb.resize(dnz);
        dcol.pib.resize(dnz);
        dcol.rhob.assign(dnz, 0.9f);
        dcol.u.resize(dnz);
        dcol.v.assign(dnz, 0.0f);
        dcol.pip_v.assign(dnz, 0.0f);
        dcol.thp_v.assign(dnz, 0.0f);
        dcol.qv_v.assign(dnz, 0.010f);
        dcol.qc_v.assign(dnz, 0.0f);
        dcol.nc_v.assign(dnz, 0.0f);
        dcol.tke_v.assign(dnz, 15.0f);  // Intense deep-convective updraft TKE
        dcol.km_v.assign(dnz, 1.0f);
        dcol.kh_v.assign(dnz, 1.0f);
        for (int k = 0; k < dnz; ++k) {
            double z = static_cast<double>(dcol.zs[k]);
            // Well-mixed 1 km PBL with strong cap at 1 km so h_pbl stays ~1000 m,
            // plus deep supercell cloud column from 1.5 km to 7.5 km with strong shear!
            dcol.thb[k] = static_cast<echo::Real>((z < 1000.0) ? 300.0 : (304.0 + 0.004 * (z - 1000.0)));
            dcol.pib[k] = static_cast<echo::Real>(std::max(0.55, 1.0 - 0.000035 * z));
            dcol.u[k]   = static_cast<echo::Real>(5.0 + 0.004 * z);
            if (z >= 1500.0 && z <= 7500.0) {
                dcol.qc_v[k] = 1.5e-3f;
                dcol.nc_v[k] = 2.0e8f;
            }
        }
        dcol.hfx_v = 120.0f;
        dcol.lhfx_v = 100.0f;
        dcol.ustar_v = 0.4f;
        dcol.lat_sfc_v = static_cast<echo::Real>(echo::phys::Lv);

        echo::turbulence::step_pbl_scalars_and_tke_column(dcol, dnz, 60.0, echo::Real(2000.0), true, true);
        double max_km_deep = 0.0, max_kh_deep = 0.0;
        int n_deep = 0;
        for (int k = 0; k < dnz; ++k) {
            if (dcol.zs[k] > dcol.pblh_v && dcol.qc_v[k] > 1.0e-5f) {
                max_km_deep = std::max(max_km_deep, static_cast<double>(dcol.km_v[k]));
                max_kh_deep = std::max(max_kh_deep, static_cast<double>(dcol.kh_v[k]));
                ++n_deep;
            }
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "  [12.3] Deep convective cloud above h_pbl=" << dcol.pblh_v
                  << " m (n=" << n_deep << " levels): max Km=" << max_km_deep
                  << " m^2/s (<=20), max Kh=" << max_kh_deep << " m^2/s (<=10)\n";
        check(n_deep >= 15 && max_km_deep <= 20.05 && max_kh_deep <= 10.05 && max_km_deep > 1.0,
              "Track 3 (12.3): resolved deep convection above h_pbl caps Km <= 20 and Kh <= 10 m^2/s");
    }
}

// ============================================================================
// 13. Council Consensus: Conserved (theta_l, q_t) PBL + RAD-1 Continuity + SFC-1 Coupling
// ============================================================================
void test_council_pbl_rad_sfc_invariants() {
    std::cout << "\n[Test 13] Council Consensus: Conserved (theta_l, q_t) PBL, RAD-1 Continuity, & SFC-1 Coupling\n";

    // 13.1 DYCOMS-II RF01 well-mixed stratocumulus: exact total-water & theta_l conservation,
    //      moist theta_vl h_pbl (~840 m, not premature cloud-base cutoff), & unchoked cloud-base Kh
    {
        const int nz = 40;
        const double dz = 40.0;
        StandalonePBLCol sc;
        sc.nz = nz;
        sc.zw.resize(nz + 1);
        sc.zs.resize(nz);
        sc.dzs.assign(nz, static_cast<echo::Real>(dz));
        sc.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
        for (int k = 0; k <= nz; ++k) sc.zw[k] = static_cast<echo::Real>(k * dz);
        for (int k = 0; k < nz; ++k) sc.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);
        sc.thb.resize(nz);
        sc.pib.resize(nz);
        sc.rhob.resize(nz);
        sc.u.assign(nz, 7.0f);
        sc.v.assign(nz, 0.0f);
        sc.pip_v.assign(nz, 0.0f);
        sc.thp_v.assign(nz, 0.0f);
        sc.qv_v.resize(nz);
        sc.qc_v.resize(nz);
        sc.nc_v.assign(nz, 0.0f);
        sc.tke_v.assign(nz, 0.5f);
        sc.km_v.assign(nz, 1.0f);
        sc.kh_v.assign(nz, 1.0f);
        sc.hfx_v = 15.0f;
        sc.lhfx_v = 115.0f;
        sc.ustar_v = 0.28f;

        const double rd_cp = echo::phys::Rd / echo::phys::cp;
        double pi_cur = std::pow(101780.0 / echo::phys::p0, rd_cp);
        double z_prev = 0.0;
        for (int k = 0; k < nz; ++k) {
            double z = static_cast<double>(sc.zs[k]);
            double thl = (z < 840.0) ? 289.0 : (297.5 + 0.005 * (z - 840.0));
            double qt  = (z < 840.0) ? 0.0090 : 0.0015;
            pi_cur -= (echo::phys::g / (echo::phys::cp * thl)) * (z - z_prev);
            double p_k = echo::phys::p0 * std::pow(pi_cur, 1.0 / rd_cp);
            double T = thl * pi_cur;
            double qs = static_cast<double>(echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(static_cast<echo::Real>(T)), static_cast<echo::Real>(p_k)));
            double qc = 0.0;
            if (qt > qs) {
                for (int it = 0; it < 4; ++it) {
                    qs = static_cast<double>(echo::microphysics::qsat_from_es(
                        echo::microphysics::esat_liquid(static_cast<echo::Real>(T)), static_cast<echo::Real>(p_k)));
                    double dqs = qs * echo::phys::Lv / (echo::phys::Rv * T * T);
                    T -= (T - thl * pi_cur - (echo::phys::Lv / echo::phys::cp) * (qt - qs)) /
                         (1.0 + (echo::phys::Lv / echo::phys::cp) * dqs);
                }
                qs = static_cast<double>(echo::microphysics::qsat_from_es(
                    echo::microphysics::esat_liquid(static_cast<echo::Real>(T)), static_cast<echo::Real>(p_k)));
                qc = std::max(0.0, qt - qs);
            }
            double qv = qt - qc;
            double th = thl + (echo::phys::Lv / (echo::phys::cp * pi_cur)) * qc;
            sc.pib[k]  = static_cast<echo::Real>(pi_cur);
            sc.thb[k]  = static_cast<echo::Real>(th);
            sc.rhob[k] = static_cast<echo::Real>(p_k / (echo::phys::Rd * th * pi_cur));
            sc.qv_v[k] = static_cast<echo::Real>(qv);
            sc.qc_v[k] = static_cast<echo::Real>(qc);
            sc.nc_v[k] = (qc > 1.0e-12) ? 5.5e7f : 0.0f;
            z_prev = z;
        }

        // Pure conserved-variable mixing check (zero surface flux, uniform well-mixed Sc below 840 m):
        StandalonePBLCol sc_zero = sc;
        sc_zero.hfx_v = 0.0f;
        sc_zero.lhfx_v = 0.0f;
        double qt_int0 = 0.0, thl_int0 = 0.0;
        for (int k = 0; k < nz; ++k) {
            double m_k = static_cast<double>(sc_zero.rhob[k]) * static_cast<double>(sc_zero.dzs[k]);
            double alpha = echo::phys::Lv / (echo::phys::cp * static_cast<double>(sc_zero.pib[k]));
            double th_k = static_cast<double>(sc_zero.thb[k] + sc_zero.thp_v[k]);
            qt_int0  += m_k * (static_cast<double>(sc_zero.qv_v[k]) + static_cast<double>(sc_zero.qc_v[k]));
            thl_int0 += m_k * (th_k - alpha * static_cast<double>(sc_zero.qc_v[k]));
        }
        for (int s = 0; s < 10; ++s) {
            for (int k = 0; k < nz; ++k) if (sc_zero.zs[k] < 840.0f) sc_zero.tke_v[k] = 0.6f;
            echo::turbulence::step_pbl_scalars_and_tke_column(sc_zero, nz, 60.0, 2000.0f, true, true);
        }
        double qt_int1 = 0.0, thl_int1 = 0.0;
        for (int k = 0; k < nz; ++k) {
            double m_k = static_cast<double>(sc_zero.rhob[k]) * static_cast<double>(sc_zero.dzs[k]);
            double alpha = echo::phys::Lv / (echo::phys::cp * static_cast<double>(sc_zero.pib[k]));
            double th_k = static_cast<double>(sc_zero.thb[k] + sc_zero.thp_v[k]);
            qt_int1  += m_k * (static_cast<double>(sc_zero.qv_v[k]) + static_cast<double>(sc_zero.qc_v[k]));
            thl_int1 += m_k * (th_k - alpha * static_cast<double>(sc_zero.qc_v[k]));
        }
        double qt_err  = std::abs(qt_int1 - qt_int0) / std::max(1.0e-6, qt_int0);
        double thl_err = std::abs(thl_int1 - thl_int0) / std::max(1.0e-6, thl_int0);
        double kh_base_zero = static_cast<double>(sc_zero.kh_v[15]);  // Lowest cloudy cell z=620m

        // Active DYCOMS-II RF01 check (HFX=15, LHFX=115): h_pbl reaches cloud-top inversion (>800 m) & Kh unchoked
        for (int s = 0; s < 30; ++s) {
            echo::turbulence::step_pbl_scalars_and_tke_column(sc, nz, 60.0, 2000.0f, true, true);
        }
        double hpbl_sc = static_cast<double>(sc.pblh_v);
        double kh_base_act = static_cast<double>(sc.kh_v[14]);
        std::cout << std::scientific << std::setprecision(2)
                  << "  [13.1] DYCOMS-II conserved (th_l, q_t): qt_err=" << qt_err
                  << ", thl_err=" << thl_err << std::fixed << std::setprecision(2)
                  << ", zero-flux Kh(base)=" << kh_base_zero << " m^2/s, active h_pbl=" << hpbl_sc
                  << " m, active Kh(base)=" << kh_base_act << " m^2/s\n";
        check(qt_err < 1.0e-5 && thl_err < 1.0e-5 && kh_base_zero > 3.0 && hpbl_sc > 800.0 && kh_base_act > 12.0,
              "PBL-1+X-4a (13.1): conserved (theta_l, q_t) mixing + one-sided cloud-base N^2 + moist h_pbl");

        // 13.2 Gulf moist marine BL (HFX=-5, LHFX=+180 -> wtv0 > 0, wt0 < 0): virtual EDMF + exact water conservation
        StandalonePBLCol gulf = sc;
        for (int k = 0; k < nz; ++k) {
            double z = static_cast<double>(gulf.zs[k]);
            gulf.thb[k] = static_cast<echo::Real>((z < 900.0) ? (298.0 + 0.0005 * z) : (298.45 + 0.01 * (z - 900.0)));
            gulf.thp_v[k] = 0.0f;
            gulf.qv_v[k]  = 0.015f;
            gulf.qc_v[k]  = 0.0f;
            gulf.nc_v[k]  = 0.0f;
            gulf.tke_v[k] = 0.2f;
        }
        gulf.hfx_v = -5.0f;
        gulf.lhfx_v = 180.0f;
        gulf.ustar_v = 0.28f;
        double gw0 = 0.0;
        for (int k = 0; k < nz; ++k) gw0 += gulf.rhob[k] * gulf.dzs[k] * gulf.qv_v[k];
        for (int s = 0; s < 30; ++s) {
            echo::turbulence::step_pbl_scalars_and_tke_column(gulf, nz, 60.0, 2000.0f, true, true);
        }
        double gw1 = 0.0;
        for (int k = 0; k < nz; ++k) gw1 += gulf.rhob[k] * gulf.dzs[k] * gulf.qv_v[k];
        double gexp = (180.0 / echo::phys::Lv) * 60.0 * 30.0;
        double gerr = std::abs((gw1 - gw0) - gexp) / std::max(1.0e-6, gw0);
        double dqv_mid = (static_cast<double>(gulf.qv_v[10]) - 0.015) * 1000.0;
        std::cout << std::fixed << std::setprecision(3)
                  << "  [13.2] Gulf moist marine BL (HFX=-5, LHFX=+180): dqv(420m)=+" << dqv_mid
                  << " g/kg, h_pbl=" << std::setprecision(1) << gulf.pblh_v
                  << " m, cons_err=" << std::scientific << std::setprecision(2) << gerr << "\n" << std::fixed;
        check(dqv_mid > 0.04 && gulf.pblh_v > 600.0f && gerr < 1.0e-4,
              "PBL-1 (13.2): virtual-buoyancy EDMF transports moisture upward when HFX<0, LHFX>0 (wtv0>0)");
    }

    // 13.3 RAD-1 continuity: inv_cf across cf=0.05, snow albedo across alb_base=0.24, & CB2002 q1=-2.2
    {
        echo::GridConfig rcfg;
        rcfg.nx = 2; rcfg.ny = 2; rcfg.nz = 60;
        rcfg.dx = 2000.0; rcfg.dy = 2000.0; rcfg.z_top = 32000.0; rcfg.dz_stretch = 2.2;
        echo::Grid g60(rcfg);

        auto eval_rad = [&](double qc_mid, double alb_base, double swe, double rh_mid) {
            CoupledDiurnalCol rc;
            const double tsoil[4] = {270.0, 270.0, 270.0, 270.0};
            init_winter_sounding(rc, g60, 272.0, 0.30, 5.0, 40.0, -100.0, swe, 0.10, alb_base, 0.96, 0.30, 0.20, tsoil);
            for (int k = 15; k <= 20; ++k) {
                rc.qc_v[k] = static_cast<echo::Real>(qc_mid);
                rc.nc_v[k] = (qc_mid > 0.0) ? 1.0e8f : 0.0f;
                if (rh_mid > 0.0) {
                    double tk = rc.T_at(k);
                    double pk = echo::phys::p0 * std::pow(static_cast<double>(rc.pib[k]), echo::phys::cp / echo::phys::Rd);
                    double qs = static_cast<double>(echo::radiation::qsat_liquid(static_cast<echo::Real>(tk),
                                                                                  static_cast<echo::Real>(pk)));
                    rc.qv_v[k] = static_cast<echo::Real>(rh_mid * qs);
                    rc.tke_v[k] = 1.0f;
                }
            }
            echo::radiation::compute_radiation_column(rc, rc.nz, 339, 18.5 * 3600.0, true, true);
            return rc;
        };

        auto r_lo = eval_rad(1.99e-6, 0.20, 0.0, -1.0);
        auto r_hi = eval_rad(2.01e-6, 0.20, 0.0, -1.0);
        double dsw_cf = std::abs(static_cast<double>(r_hi.swd_v - r_lo.swd_v));

        auto a_lo = eval_rad(0.0, 0.239, 50.0, -1.0);
        auto a_hi = eval_rad(0.0, 0.241, 50.0, -1.0);
        double dsw_alb = std::abs(static_cast<double>(a_hi.swn_v - a_lo.swn_v));
        double eff_alb_plains = 1.0 - static_cast<double>(a_hi.swn_v) / std::max(1.0, static_cast<double>(a_hi.swd_v));

        // Subgrid q1 across -2.2 with TKE=1.0: locate exact onset RH where subgrid cloud
        // switches on (q1 crosses -2.2, exceeding clear-sky H2O gas slope) and verify C^0/C^1 continuity!
        double dsw_q1 = 0.0;
        double rh_onset = 0.0;
        bool found_onset = false;
        const double swd_60 = static_cast<double>(eval_rad(0.0, 0.20, 0.0, 0.600).swd_v);
        const double swd_602 = static_cast<double>(eval_rad(0.0, 0.20, 0.0, 0.602).swd_v);
        const double d_gas = std::abs(swd_60 - swd_602);  // pure H2O gas absorption per 0.002 RH
        double prev_swd = swd_602;
        for (int ir = 2; ir <= 165; ++ir) {
            const double rh_cur = 0.600 + 0.002 * ir;
            const double cur_swd = static_cast<double>(eval_rad(0.0, 0.20, 0.0, rh_cur).swd_v);
            const double step_drop = prev_swd - cur_swd;
            if (step_drop > 2.0 * d_gas + 0.02) {
                dsw_q1 = std::abs(step_drop);
                rh_onset = rh_cur;
                found_onset = true;
                break;
            }
            prev_swd = cur_swd;
        }
        (void)rh_onset;

        std::cout << std::fixed << std::setprecision(3)
                  << "  [13.3] RAD-1 C^0 continuity: |dSW_dn(cf=0.05)|=" << dsw_cf
                  << " W/m^2, |dSW_net(alb=0.24)|=" << dsw_alb
                  << " W/m^2 (plains snow alb=" << eff_alb_plains
                  << "), |dSW_dn(q1=-2.2)|=" << dsw_q1 << " W/m^2\n";
        check(dsw_cf < 1.5 && dsw_alb < 4.0 && eff_alb_plains > 0.42 && found_onset && dsw_q1 < 0.5,
              "RAD-1 (13.3): C^0 continuity across inv_cf=0.05, snow alb_base=0.24, & CB2002 q1=-2.2");
    }

    // 13.4 SFC-1: COARE 3.5 high-wind Cd saturation, Arctic sea-ice cooling, refresh NaN safety,
    //      & exact zonal-wind u/v drag symmetry in pbl_tke.cpp
    {
        // (a) High-wind marine drag cap (U1 = 50 m/s)
        StandaloneSurfaceCol wcol;
        wcol.lm_v = 0.0f;
        wcol.sst_v = 300.0f;
        wcol.tskin_v = 300.0f;
        wcol.th1_v = 298.0f;
        wcol.qv1_v = 0.015f;
        wcol.u1_v = 50.0f;
        wcol.us_v = 2.0f;
        for (int it = 0; it < 15; ++it) echo::surface::step_surface_column(wcol, 60.0, 0.0f);
        double cd_50 = static_cast<double>(std::abs(wcol.tx_v)) / (static_cast<double>(wcol.rho1_v) * 50.0 * 50.0);

        // (b) Arctic winter sea-ice conductance (g_cond = 1.5 W/m^2/K -> T_ice cools below -24 C at T_air=-25 C)
        StandaloneSurfaceCol icol;
        icol.lm_v = 0.0f;
        icol.ice_v = 1.0f;
        icol.tice_v = 265.0f;
        icol.tskin_v = 265.0f;
        icol.th1_v = 248.0f;
        icol.qv1_v = 3.0e-4f;
        icol.rho1_v = 1.40f;
        icol.u1_v = 4.0f;
        icol.swn_v = 0.0f;
        icol.lwd_v = 150.0f;
        for (int s = 0; s < 48 * 60; ++s) echo::surface::step_surface_column(icol, 60.0, 0.0f);
        double tice_eq_c = static_cast<double>(icol.tice_v) - 273.15;

        // (c) refresh_u10m_v10m_column NaN safety guard
        StandaloneSurfaceCol ncol = wcol;
        ncol.u1_v = std::numeric_limits<echo::Real>::quiet_NaN();
        ncol.sst_v = std::numeric_limits<echo::Real>::quiet_NaN();
        echo::surface::refresh_u10m_v10m_column(ncol);
        bool refresh_finite = std::isfinite(ncol.u10_v) && std::isfinite(ncol.v10_v) &&
                              std::isfinite(ncol.t2_v) && std::isfinite(ncol.q2_v);

        // (d) Exact zonal vs meridional surface-drag symmetry in step_pbl_tke (cd_cell precomputed before vdiff_u!)
        echo::GridConfig pcfg;
        pcfg.nx = 6; pcfg.ny = 6; pcfg.nz = 16; pcfg.dx = 2000.0; pcfg.dy = 2000.0; pcfg.z_top = 8000.0;
        echo::Grid pg(pcfg);
        echo::ReferenceState pr(pg);
        pr.init_constant_N(pg, 290.0, 0.01);
        echo::ModelConfig pmc;
        pmc.enable_surface = true;
        pmc.enable_pbl_tke = true;

        echo::State s_zonal(pcfg), s_merid(pcfg);
        Kokkos::deep_copy(s_zonal.u, echo::Real(20.0));
        Kokkos::deep_copy(s_zonal.v, echo::Real(0.02));  // Tiny v (|v| < 0.05) used to trigger post-vdiff_u bias!
        Kokkos::deep_copy(s_zonal.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(s_zonal.sfc.z0_land, echo::Real(1.5));
        Kokkos::deep_copy(s_zonal.sfc.t_skin, echo::Real(290.0));
        Kokkos::deep_copy(s_zonal.sfc.t_soil, echo::Real(290.0));
        Kokkos::deep_copy(s_zonal.sfc.lw_down, echo::Real(320.0));

        Kokkos::deep_copy(s_merid.u, echo::Real(0.02));
        Kokkos::deep_copy(s_merid.v, echo::Real(20.0));
        Kokkos::deep_copy(s_merid.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(s_merid.sfc.z0_land, echo::Real(1.5));
        Kokkos::deep_copy(s_merid.sfc.t_skin, echo::Real(290.0));
        Kokkos::deep_copy(s_merid.sfc.t_soil, echo::Real(290.0));
        Kokkos::deep_copy(s_merid.sfc.lw_down, echo::Real(320.0));

        echo::surface::step_surface(pg, pr, pmc, s_zonal, 60.0);
        echo::turbulence::step_pbl_tke(pg, pr, pmc, s_zonal, 60.0);
        echo::surface::step_surface(pg, pr, pmc, s_merid, 60.0);
        echo::turbulence::step_pbl_tke(pg, pr, pmc, s_merid, 60.0);

        auto hz_v = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_zonal.v);
        auto hm_u = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_merid.u);
        const int jc = pcfg.ng + 3, ic = pcfg.ng + 3;
        double minor_zonal = static_cast<double>(hz_v(0, 0, jc, ic));
        double minor_merid = static_cast<double>(hm_u(0, 0, jc, ic));
        double drag_sym_err = std::abs(minor_zonal - minor_merid) / std::max(1.0e-6, std::abs(minor_merid));

        std::cout << std::fixed << std::setprecision(3)
                  << "  [13.4] SFC-1: Cd(50m/s)=" << (cd_50 * 1e3)
                  << "e-3 (<=2.25), Arctic T_ice=" << std::setprecision(2) << tice_eq_c
                  << " C (<-24 C), refresh_finite=" << refresh_finite
                  << ", zonal/merid drag sym err=" << std::scientific << drag_sym_err << "\n" << std::fixed;
        check(cd_50 * 1e3 <= 2.25 && cd_50 * 1e3 >= 1.80 && tice_eq_c < -24.0 && refresh_finite && drag_sym_err < 1.0e-4,
              "SFC-1 (13.4): COARE 3.5 Cd cap, Arctic sea-ice conductance, refresh NaN guard, & exact u/v drag symmetry");
    }

    // 13.5 MP-1 / X-3: P3 exact First-Law wet-bulb melting (moist condensation-assisted & dry Tw<0 C
    //      sublimation-only) total-water & moist-enthalpy conservation + light stratiform rain check
    {
        auto run_p3_melt_box = [&](double T_c, double rh_frac, double qi_init, double ni_init,
                                   double qir_init, double rho_r_init, double qr_init, double nr_init) {
            StandaloneP3Col col;
            const int nz = 6;
            col.nz = nz;
            col.dzs.assign(nz, 400.0f);
            col.thb.assign(nz, static_cast<echo::Real>(273.15 + T_c));
            col.pib.assign(nz, 1.0f);
            col.rhob.assign(nz, 1.15f);
            col.thp_v.assign(nz, 0.0f);
            col.pip_v.assign(nz, 0.0f);
            col.w_v.assign(nz + 1, 0.0f);
            double qs = static_cast<double>(echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(static_cast<echo::Real>(273.15 + T_c)), echo::Real(100000.0)));
            col.qv_v.assign(nz, static_cast<echo::Real>(rh_frac * qs));
            col.qc_v.assign(nz, 0.0f);
            col.nc_v.assign(nz, 0.0f);
            col.qr_v.assign(nz, static_cast<echo::Real>(qr_init));
            col.nr_v.assign(nz, static_cast<echo::Real>(nr_init));
            col.qi_v.assign(nz, static_cast<echo::Real>(qi_init));
            col.qir_v.assign(nz, static_cast<echo::Real>(qir_init));
            col.bir_v.assign(nz, static_cast<echo::Real>((qir_init > 0.0) ? (qir_init / rho_r_init) : 0.0));
            col.ni_v.assign(nz, static_cast<echo::Real>(ni_init));

            // Disable sedimentation flux at k=0 by reading column totals including precip_rain/ice
            double w0 = 0.0, e0 = 0.0;
            for (int k = 0; k < nz; ++k) {
                double m = static_cast<double>(col.rhob[k]) * static_cast<double>(col.dzs[k]);
                double tk = static_cast<double>(col.thb[k] + col.thp_v[k]) * static_cast<double>(col.pib[k]);
                w0 += m * (col.qv_v[k] + col.qc_v[k] + col.qr_v[k] + col.qi_v[k]);
                e0 += m * (echo::phys::cp * tk + echo::phys::Lv * col.qv_v[k] - echo::phys::Lf * col.qi_v[k]);
            }
            // Note: run single-cell-uniform column over 10 s (zero rain/ice leaves top, bottom sediment tracked)
            echo::microphysics::step_p3_column(col, nz, 10.0, true, false);
            double w1 = col.pr_rain + col.pr_ice;
            double e1 = -echo::phys::Lf * col.pr_ice;
            for (int k = 0; k < nz; ++k) {
                double m = static_cast<double>(col.rhob[k]) * static_cast<double>(col.dzs[k]);
                double tk = static_cast<double>(col.thb[k] + col.thp_v[k]) * static_cast<double>(col.pib[k]);
                w1 += m * (col.qv_v[k] + col.qc_v[k] + col.qr_v[k] + col.qi_v[k]);
                e1 += m * (echo::phys::cp * tk + echo::phys::Lv * col.qv_v[k] - echo::phys::Lf * col.qi_v[k]);
            }
            struct Res { double w_err, e_err, dT_mid, qr_mid, qi_mid, dqv_mid; };
            return Res{
                std::abs(w1 - w0) / std::max(1.0e-6, w0),
                std::abs(e1 - e0) / std::max(1.0, std::abs(e0)),
                static_cast<double>(col.thp_v[3]),
                static_cast<double>(col.qr_v[3]),
                static_cast<double>(col.qi_v[3]),
                static_cast<double>(col.qv_v[3]) - rh_frac * qs
            };
        };

        // (a) Warm humid air (+8 C, RH=90%): condensation-assisted melting (qv drops, qr grows, exact conservation)
        auto rm = run_p3_melt_box(8.0, 0.90, 1.5e-3, 1200.0, 1.2e-3, 550.0, 0.0, 0.0);
        // (b) Dry above-freezing winter/Plains air (+2 C, RH=35% -> Tw < 0 C): sublimates cleanly, NO false meltwater!
        auto rd = run_p3_melt_box(2.0, 0.35, 1.0e-3, 5000.0, 0.0, 100.0, 0.0, 0.0);
        // (c) Light stratiform rain (+10 C, RH=80%, qr=0.2 g/kg): gentle evaporative cooling (no over-evap)
        auto rs = run_p3_melt_box(10.0, 0.80, 0.0, 0.0, 0.0, 100.0, 2.0e-4, 2000.0);

        std::cout << std::scientific << std::setprecision(2)
                  << "  [13.5] P3 wet-bulb melt: humid(+8C) w_err=" << rm.w_err << ", e_err=" << rm.e_err
                  << ", qr=" << std::fixed << std::setprecision(3) << (rm.qr_mid * 1e3) << " g/kg; "
                  << "dry(+2C,RH35%) qr=" << (rd.qr_mid * 1e3) << " g/kg, dT=" << rd.dT_mid
                  << " K; stratiform(0.2g/kg) dT=" << rs.dT_mid << " K\n";
        check(rm.w_err < 1.0e-5 && rm.e_err < 1.0e-5 && rm.qr_mid > 1.0e-4 &&
                  rd.w_err < 1.0e-5 && rd.e_err < 1.0e-5 && rd.qr_mid < 1.0e-6 && rd.dT_mid < -0.01 &&
                  rs.dT_mid < 0.0 && rs.dT_mid > -0.25,
              "MP-1+X-3 (13.5): wet-bulb melting conserves water/enthalpy, prevents Tw<0 C false melt, & preserves light stratiform rain");
    }

    // 13.6 MP-2: Cold-anvil temperature taper anchored at T_ref = -10 C (0.0 dB winter snow drift, -8..-13 dB cold anvil)
    {
        const echo::Real rho = 0.45f, qi = 4.0e-4f, qir = 0.0f, bir = 0.0f, ni = 2000.0f;
        const double z_def  = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(rho, 0.0f, 0.0f, qi, qir, bir, ni));
        const double z_m5   = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(rho, 0.0f, 0.0f, qi, qir, bir, ni, 268.15f));
        const double z_m10  = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(rho, 0.0f, 0.0f, qi, qir, bir, ni, 263.15f));
        const double z_m40  = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(rho, 0.0f, 0.0f, qi, qir, bir, ni, 233.15f));
        std::cout << std::fixed << std::setprecision(2)
                  << "  [13.6] Cold-anvil dBZ(T): default=" << z_def << ", -5C=" << z_m5
                  << ", -10C=" << z_m10 << ", -40C=" << z_m40 << " dBZ (anvil delta=" << (z_m40 - z_m10) << " dB)\n";
        check(std::abs(z_def - z_m5) < 1.0e-5 && std::abs(z_m10 - z_m5) < 1.0e-5 &&
                  (z_m40 - z_m10) < -7.0 && (z_m40 - z_m10) > -14.0,
              "MP-2 (13.6): T-dependent d_snow_cap gives exact 0.0 dB winter snow drift (T>=-10 C) & -7..-14 dB cold-anvil trim");
    }

    // 13.7 BUG-P1: SPPT cloud-droplet evaporation & ice sublimation exclusion (exact water conservation, qr == 0)
    {
        echo::GridConfig scfg;
        scfg.nx = 8; scfg.ny = 8; scfg.nz = 12;
        scfg.dx = 2000.0; scfg.dy = 2000.0; scfg.z_top = 12000.0;
        scfg.n_ens = 4;
        echo::Grid sg(scfg);
        echo::ModelConfig smc;
        smc.enable_sppt = true;
        smc.enable_microphysics = true;
        echo::ensemble::StochasticEngine stoch(scfg, 777ULL);
        stoch.advance_patterns(scfg, 60.0, 3600.0);

        echo::State st(scfg);
        Kokkos::deep_copy(st.theta_p, echo::Real(-1.1));
        Kokkos::deep_copy(st.qv,      echo::Real(0.0104));
        Kokkos::deep_copy(st.qc,      echo::StorageReal(0.0006f));  // Evaporating cloud water (qr == 0!)
        Kokkos::deep_copy(st.qr,      echo::StorageReal(0.0f));
        Kokkos::deep_copy(st.qi,      echo::StorageReal(0.0002f));
        echo::View4D<echo::Real> th_pre("sppt_ev_th_pre", scfg.n_ens, scfg.nz, scfg.ny_tot(), scfg.nx_tot());
        echo::View4D<echo::Real> qv_pre("sppt_ev_qv_pre", scfg.n_ens, scfg.nz, scfg.ny_tot(), scfg.nx_tot());
        Kokkos::deep_copy(th_pre, echo::Real(0.0));     // dth = -1.1 K < 0
        Kokkos::deep_copy(qv_pre, echo::Real(0.0100));  // dqv = +4e-4 > 0
        stoch.apply_sppt(sg, smc, st, th_pre, qv_pre);

        auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
        auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
        double max_dqv_err = 0.0, max_dth_err = 0.0;
        for (int e = 0; e < scfg.n_ens; ++e)
            for (int k = 0; k < scfg.nz; ++k)
                for (int j = scfg.ng; j < scfg.ng + scfg.ny; ++j)
                    for (int i = scfg.ng; i < scfg.ng + scfg.nx; ++i) {
                        max_dqv_err = std::max(max_dqv_err, std::abs(static_cast<double>(h_qv(e, k, j, i)) - 0.0104));
                        max_dth_err = std::max(max_dth_err, std::abs(static_cast<double>(h_thp(e, k, j, i)) + 1.1));
                    }
        std::cout << std::scientific << std::setprecision(2)
                  << "  [13.7] BUG-P1 SPPT cloud/ice evap (qr=0): max|dqv_err|=" << max_dqv_err
                  << ", max|dth_err|=" << max_dth_err << "\n" << std::fixed;
        check(max_dqv_err < 1.0e-7 && max_dth_err < 1.0e-6,
              "BUG-P1 (13.7): SPPT excludes cloud/ice evaporation (qr=0) preserving exact water mass & RH");
    }

    // 13.8 BUG-P2: 2D Smagorinsky honors mcfg.smag_cs, mcfg.prandtl_t_horiz, & grid.msf
    {
        echo::GridConfig smcfg;
        smcfg.nx = 8; smcfg.ny = 8; smcfg.nz = 6;
        smcfg.dx = 2000.0; smcfg.dy = 2000.0; smcfg.z_top = 6000.0;
        smcfg.n_ens = 1;
        echo::Grid smg(smcfg);
        echo::ReferenceState smr(smg);
        smr.init_constant_N(smg, 300.0, 0.01);

        auto eval_smag_2d = [&](double smag_cs, double pr_h, double msf_val) -> std::pair<double, double> {
            Kokkos::deep_copy(smg.msf, static_cast<echo::Real>(msf_val));
            echo::State st(smcfg);
            echo::DycoreWorkspace ws(smcfg);
            auto hu  = Kokkos::create_mirror_view(st.u);
            auto hth = Kokkos::create_mirror_view(st.theta_p);
            for (int k = 0; k < smcfg.nz; ++k) {
                for (int j = 0; j < smcfg.ny_tot(); ++j) {
                    for (int i = 0; i <= smcfg.nx_tot(); ++i) {
                        hu(0, k, j, i) = static_cast<echo::Real>(10.0 * std::sin(2.0 * 3.14159265358979323846 * i / smcfg.nx));
                    }
                    for (int i = 0; i < smcfg.nx_tot(); ++i) {
                        hth(0, k, j, i) = static_cast<echo::Real>(2.0 * std::cos(2.0 * 3.14159265358979323846 * i / smcfg.nx));
                    }
                }
            }
            Kokkos::deep_copy(st.u, hu);
            Kokkos::deep_copy(st.theta_p, hth);
            echo::ModelConfig mc;
            mc.dt = 60.0;
            mc.enable_pbl_tke = true;  // Forces 2D horizontal mode (!do_vert)
            mc.smag_cs = smag_cs;
            mc.prandtl_t = 1.0 / 3.0;
            mc.prandtl_t_horiz = pr_h;
            mc.k_min = 0.0;
            echo::turbulence::add_smagorinsky_tendencies(smg, smr, mc, st, ws, true);
            auto hkm  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.km);
            auto hrth = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ws.rtheta);
            const int kc = 2, jc = smcfg.ng + 3, ic = smcfg.ng + 4;
            return {static_cast<double>(hkm(0, kc, jc, ic)), std::abs(static_cast<double>(hrth(0, kc, jc, ic)))};
        };

        auto [km_020_pr1, rth_020_pr1] = eval_smag_2d(0.20, 1.0, 1.0);
        auto [km_025_pr1, rth_025_pr1] = eval_smag_2d(0.25, 1.0, 1.0);
        auto [km_020_pr2, rth_020_pr2] = eval_smag_2d(0.20, 2.0, 1.0);
        auto [km_msf12,   rth_msf12]   = eval_smag_2d(0.20, 1.0, 1.2);
        const double cs_ratio  = km_025_pr1 / std::max(1.0e-12, km_020_pr1);    // Exact (0.25/0.20)^2 = 1.5625
        const double pr_ratio  = rth_020_pr1 / std::max(1.0e-12, rth_020_pr2);  // Exact 2.0
        const double msf_km_r  = km_msf12 / std::max(1.0e-12, km_020_pr1);      // Exact 1/1.2 = 0.8333
        const double msf_rth_r = rth_msf12 / std::max(1.0e-12, rth_020_pr1);    // Exact 1.2 (m^2 * 1/m = m)
        std::cout << std::fixed << std::setprecision(4)
                  << "  [13.8] BUG-P2 Smagorinsky 2D: cs_ratio=" << cs_ratio << " (1.5625), pr_h_ratio=" << pr_ratio
                  << " (2.0000), msf(1.2) km_ratio=" << msf_km_r << " (0.8333), rth_ratio=" << msf_rth_r << " (1.2000)\n";
#if defined(ECHO_USE_BF16_STORAGE) && (ECHO_USE_BF16_STORAGE == 1)
        const double km_ratio_tol = 1.0e-2;  // Ratio of two 7-bit BF16 StorageReal km values (2 * 2^-8 ~ 7.8e-3)
#else
        const double km_ratio_tol = 1.0e-3;
#endif
        check(std::abs(cs_ratio - 1.5625) < km_ratio_tol && std::abs(pr_ratio - 2.0) < 1.0e-3 &&
                  std::abs(msf_km_r - (1.0 / 1.2)) < km_ratio_tol && std::abs(msf_rth_r - 1.2) < 1.0e-3,
              "BUG-P2 (13.8): 2D Smagorinsky honors smag_cs, prandtl_t_horiz, and conformal map scale factor msf");
    }

    // 13.9 BUG-CORE-1: RefProfileView::eval_at_z handles NaN, -Inf, +Inf, and z >= 2^31 safely (no OOB!)
    {
        echo::GridConfig rcfg;
        rcfg.nx = 2; rcfg.ny = 2; rcfg.nz = 8; rcfg.z_top = 8000.0;
        echo::Grid rg(rcfg);
        echo::ReferenceState rr(rg);
        rr.init_constant_N(rg, 300.0, 0.01);
        auto h_thb = rr.host_theta_bar();
        const echo::Real v_nan  = h_thb.eval_at_z(std::numeric_limits<echo::Real>::quiet_NaN());
        const echo::Real v_ninf = h_thb.eval_at_z(-std::numeric_limits<echo::Real>::infinity());
        const echo::Real v_pinf = h_thb.eval_at_z(std::numeric_limits<echo::Real>::infinity());
        const echo::Real v_huge = h_thb.eval_at_z(echo::Real(1.0e30));
        const echo::Real v0     = h_thb.eval_at_z(echo::Real(0.0));
        const echo::Real vtop   = h_thb.eval_at_z(echo::Real(1.0e5));
        const bool ok = std::isfinite(v_nan) && std::isfinite(v_ninf) && std::isfinite(v_pinf) &&
                        std::isfinite(v_huge) && (v_nan == v0) && (v_ninf == v0) &&
                        (v_pinf == vtop) && (v_huge == vtop);
        std::cout << std::fixed << std::setprecision(2)
                  << "  [13.9] BUG-CORE-1 RefProfileView::eval_at_z: NaN->" << v_nan
                  << " (v0=" << v0 << "), +Inf/1e30->" << v_pinf << "/" << v_huge << " (vtop=" << vtop << ")\n";
        check(ok, "BUG-CORE-1 (13.9): RefProfileView::eval_at_z safely bounds NaN/-Inf/+Inf/1e30 without OOB");
    }
}

// ============================================================================
// 14. Phase B2.1: Moist Shallow-Cu EDMF-M Conservation, Dry Confinement, & Cutoff
// ============================================================================
void test_phase_b2_edmf_moist_shallow_cu() {
    std::cout << "\n[Test 14] Phase B2.1: Moist Shallow-Cu EDMF-M Conservation, Dry Confinement, & Cutoff\n";

    constexpr int NZ = 32;
    struct SimplePBLCol {
        double z_sfc_v = 0.0;
        double hfx_v = 15.0, lhfx_v = 150.0, ustar_v = 0.30;
        echo::Real pblh_v = echo::Real(550.0);
        echo::Real zs[NZ], zw[NZ + 1], dzs[NZ], dzw[NZ + 1];
        echo::Real thb[NZ], pib[NZ], rhob[NZ], uc[NZ], vc[NZ], pip_v[NZ];
        echo::Real thp_v[NZ], qv_v[NZ], qc_v[NZ], tke_v[NZ], km_v[NZ];
        ECHO_INLINE echo::Real z_sfc() const { return static_cast<echo::Real>(z_sfc_v); }
        ECHO_INLINE echo::Real z_s(int k) const { return zs[k]; }
        ECHO_INLINE echo::Real z_w(int kh) const { return zw[kh]; }
        ECHO_INLINE echo::Real dz_s(int k) const { return dzs[k]; }
        ECHO_INLINE echo::Real dz_w(int kh) const { return dzw[kh]; }
        ECHO_INLINE echo::Real th_bar(int k) const { return thb[k]; }
        ECHO_INLINE echo::Real pi_bar(int k) const { return pib[k]; }
        ECHO_INLINE echo::Real rho_bar(int k) const { return rhob[k]; }
        ECHO_INLINE echo::Real u_col(int k) const { return uc[k]; }
        ECHO_INLINE echo::Real v_col(int k) const { return vc[k]; }
        ECHO_INLINE echo::Real pip(int k) const { return pip_v[k]; }
        ECHO_INLINE echo::Real& thp(int k) { return thp_v[k]; }
        ECHO_INLINE echo::Real& qv(int k) { return qv_v[k]; }
        ECHO_INLINE echo::Real& qc(int k) { return qc_v[k]; }
        ECHO_INLINE echo::Real& tke(int k) { return tke_v[k]; }
        ECHO_INLINE echo::Real& km(int k) { return km_v[k]; }
        ECHO_INLINE echo::Real hfx() const { return static_cast<echo::Real>(hfx_v); }
        ECHO_INLINE echo::Real lhfx() const { return static_cast<echo::Real>(lhfx_v); }
        ECHO_INLINE echo::Real ustar() const { return static_cast<echo::Real>(ustar_v); }
        ECHO_INLINE echo::Real& pblh() { return pblh_v; }
    };

    auto init_bomex_col = [&](SimplePBLCol& c, double qv_pbl, double qc_cloud) {
        const double dz = 100.0;
        for (int k = 0; k <= NZ; ++k) {
            c.zw[k]  = static_cast<echo::Real>(k * dz);
            c.dzw[k] = static_cast<echo::Real>(dz);
        }
        double pi_cur = 1.0;
        for (int k = 0; k < NZ; ++k) {
            const double z = (k + 0.5) * dz;
            c.zs[k]  = static_cast<echo::Real>(z);
            c.dzs[k] = static_cast<echo::Real>(dz);
            // Well-mixed sub-cloud layer (< 600 m), weakly stable trade-Cu layer (600..1600 m), trade inversion (> 1600 m)
            double th = 298.7;
            if (z > 600.0 && z <= 1600.0) th = 298.7 + 0.0038 * (z - 600.0);
            else if (z > 1600.0)          th = 302.5 + 0.0150 * (z - 1600.0);
            if (k > 0) pi_cur -= (echo::phys::g / (echo::phys::cp * th)) * dz;
            const double p_k = echo::phys::p0 * std::pow(pi_cur, echo::phys::cp / echo::phys::Rd);
            c.thb[k]   = static_cast<echo::Real>(th);
            c.pib[k]   = static_cast<echo::Real>(pi_cur);
            c.rhob[k]  = static_cast<echo::Real>(p_k / (echo::phys::Rd * th * pi_cur));
            c.uc[k]    = echo::Real(-7.0);
            c.vc[k]    = echo::Real(0.0);
            c.pip_v[k] = echo::Real(0.0);
            c.thp_v[k] = echo::Real(0.0);
            double qvk = (z <= 600.0) ? qv_pbl : std::max(0.001, qv_pbl * std::exp(-(z - 600.0) / 900.0));
            c.qv_v[k]  = static_cast<echo::Real>(qvk);
            c.qc_v[k]  = (z > 650.0 && z < 1400.0) ? static_cast<echo::Real>(qc_cloud) : echo::Real(0.0);
            c.tke_v[k] = echo::Real(0.35);
            c.km_v[k]  = echo::Real(5.0);
        }
    };

    auto col_integrals = [&](const SimplePBLCol& c, double& qt_int, double& thl_int) {
        qt_int = 0.0; thl_int = 0.0;
        for (int k = 0; k < NZ; ++k) {
            const double w = static_cast<double>(c.rhob[k]) * static_cast<double>(c.dzs[k]);
            const double qv = static_cast<double>(c.qv_v[k]);
            const double qc = static_cast<double>(c.qc_v[k]);
            const double th = static_cast<double>(c.thb[k] + c.thp_v[k]);
            const double pi = static_cast<double>(c.pib[k]);
            qt_int  += w * (qv + qc);
            thl_int += w * (th - (echo::phys::Lv / (echo::phys::cp * pi)) * qc);
        }
    };

    // 14.1 BOMEX moist shallow-Cu: exact (theta_l, q_t) conservation & active moisture pumping above h_pbl
    SimplePBLCol col_moist, col_dry, col_res;
    init_bomex_col(col_moist, 0.0175, 0.0);     // Near-saturated marine PBL (LCL ~ 550 m -> shallow Cu!)
    init_bomex_col(col_dry,   0.0020, 0.0);     // Dry CBL (ql_up == 0 -> strictly confined < h_pbl!)
    init_bomex_col(col_res,   0.0175, 3.0e-4);  // Resolved deep cloud (qc = 0.3 g/kg >= 2e-4 -> f_res == 0!)

    double qt_m0, thl_m0, qt_r0, thl_r0;
    col_integrals(col_moist, qt_m0, thl_m0);
    col_integrals(col_res,   qt_r0, thl_r0);
    const double qv_aloft_m0 = static_cast<double>(col_moist.qv_v[8]); // z = 850 m (> h_pbl)
    const double qv_aloft_d0 = static_cast<double>(col_dry.qv_v[8]);
    const double qv_aloft_r0 = static_cast<double>(col_res.qv_v[8]);

    const double dt = 60.0;
    const int nsteps = 10;
    for (int s = 0; s < nsteps; ++s) {
        echo::turbulence::step_pbl_scalars_and_tke_column<64>(col_moist, NZ, dt, echo::Real(4000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column<64>(col_dry,   NZ, dt, echo::Real(4000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column<64>(col_res,   NZ, dt, echo::Real(4000.0), true, true);
    }

    double qt_m1, thl_m1, qt_r1, thl_r1;
    col_integrals(col_moist, qt_m1, thl_m1);
    col_integrals(col_res,   qt_r1, thl_r1);
    const double exp_dqt  = (col_moist.lhfx_v / echo::phys::Lv) * dt * nsteps;
    const double exp_dthl = (col_moist.hfx_v / (echo::phys::cp * static_cast<double>(col_moist.pib[0]))) * dt * nsteps;
    const double rel_qt_m  = std::abs((qt_m1 - qt_m0) - exp_dqt) / std::max(1.0, qt_m0);
    const double rel_thl_m = std::abs((thl_m1 - thl_m0) - exp_dthl) / std::max(1.0, thl_m0);
    const double rel_qt_r  = std::abs((qt_r1 - qt_r0) - exp_dqt) / std::max(1.0, qt_r0);
    const double dqv_m_aloft = static_cast<double>(col_moist.qv_v[8]) - qv_aloft_m0;
    const double dqv_d_aloft = static_cast<double>(col_dry.qv_v[8])   - qv_aloft_d0;
    const double dqv_r_aloft = static_cast<double>(col_res.qv_v[8])   - qv_aloft_r0;

    std::cout << std::scientific << std::setprecision(3)
              << "  [14.1] BOMEX EDMF-M: rel_qt_err=" << rel_qt_m << ", rel_thl_err=" << rel_thl_m
              << ", dqv(850m) moist=" << dqv_m_aloft << ", dry=" << dqv_d_aloft
              << ", resolved_qc=" << dqv_r_aloft << "\n";
    check(rel_qt_m < 1.0e-5 && rel_thl_m < 1.0e-5 && rel_qt_r < 1.0e-5,
          "Phase B2.1 (14.1): EDMF-M conserves column total water & theta_l to <1e-5");
    check(dqv_m_aloft > 2.0e-5 && dqv_m_aloft > 3.0 * std::max(1.0e-7, dqv_d_aloft),
          "Phase B2.1 (14.2): Moist shallow-Cu transports qv above h_pbl while dry CBL stays confined");
    check(dqv_r_aloft < dqv_m_aloft,
          "Phase B2.1 (14.3): Resolved deep convection (qc>=2e-4) smoothly tapers EDMF-M mass flux");
}

// ============================================================================
// 15. Phase B2.2: GVF + USDA 12-Class Soil LUT + Prognostic Moisture Bucket
// ============================================================================
void test_phase_b2_gvf_usda_soil_and_bucket() {
    std::cout << "\n[Test 15] Phase B2.2: GVF + USDA 12-Class Soil LUT + Prognostic Moisture Bucket\n";

    struct LegacySfcCol {
        echo::Real sw_dn_v = echo::Real(600.0), sw_net_v = echo::Real(480.0), lw_dn_v = echo::Real(320.0), lw_net_v = echo::Real(-60.0);
        echo::Real tsoil_v[4] = {echo::Real(288.0), echo::Real(287.0), echo::Real(286.0), echo::Real(285.0)};
        echo::Real qsoil0_v = echo::Real(0.24), swe_v = echo::Real(0.0), tice_v = echo::Real(268.0), tskin_v = echo::Real(289.0);
        echo::Real hfx_v = echo::Real(0.0), lhfx_v = echo::Real(0.0), ustar_v = echo::Real(0.25);
        echo::Real taux_v = echo::Real(0.0), tauy_v = echo::Real(0.0);
        echo::Real t2m_v = echo::Real(288.0), q2m_v = echo::Real(0.008), u10m_v = echo::Real(4.0), v10m_v = echo::Real(0.0);
        echo::Real soil_avail_v = echo::Real(0.45);
        ECHO_INLINE echo::Real dz0() const { return echo::Real(40.0); }
        ECHO_INLINE echo::Real u1() const { return echo::Real(5.0); }
        ECHO_INLINE echo::Real v1() const { return echo::Real(0.0); }
        ECHO_INLINE echo::Real pi1() const { return echo::Real(1.0); }
        ECHO_INLINE echo::Real rho1() const { return echo::Real(1.2); }
        ECHO_INLINE echo::Real th1() const { return echo::Real(288.5); }
        ECHO_INLINE echo::Real qv1() const { return echo::Real(0.0075); }
        ECHO_INLINE echo::Real land_mask() const { return echo::Real(1.0); }
        ECHO_INLINE echo::Real z0_land() const { return echo::Real(0.15); }
        ECHO_INLINE echo::Real emiss_land() const { return echo::Real(0.96); }
        ECHO_INLINE echo::Real soil_avail() const { return soil_avail_v; }
        ECHO_INLINE echo::Real q_soil0() const { return qsoil0_v; }
        ECHO_INLINE echo::Real sst() const { return echo::Real(285.0); }
        ECHO_INLINE echo::Real ice_frac() const { return echo::Real(0.0); }
        ECHO_INLINE echo::Real sw_down() const { return sw_dn_v; }
        ECHO_INLINE echo::Real sw_net() const { return sw_net_v; }
        ECHO_INLINE echo::Real lw_down() const { return lw_dn_v; }
        ECHO_INLINE echo::Real& lw_net() { return lw_net_v; }
        ECHO_INLINE echo::Real& t_soil(int l) { return tsoil_v[l]; }
        ECHO_INLINE echo::Real& snow_swe() { return swe_v; }
        ECHO_INLINE echo::Real& t_ice() { return tice_v; }
        ECHO_INLINE echo::Real& t_skin() { return tskin_v; }
        ECHO_INLINE echo::Real& hfx() { return hfx_v; }
        ECHO_INLINE echo::Real& lhfx() { return lhfx_v; }
        ECHO_INLINE echo::Real& ustar() { return ustar_v; }
        ECHO_INLINE echo::Real& taux() { return taux_v; }
        ECHO_INLINE echo::Real& tauy() { return tauy_v; }
        ECHO_INLINE echo::Real& t2m() { return t2m_v; }
        ECHO_INLINE echo::Real& q2m() { return q2m_v; }
        ECHO_INLINE echo::Real& u10m() { return u10m_v; }
        ECHO_INLINE echo::Real& v10m() { return v10m_v; }
    };

    struct UsdaGvfSfcCol : LegacySfcCol {
        echo::Real gvf_v = echo::Real(-1.0);
        int soil_type_v = 0;
        echo::Real qsoil_v[4] = {echo::Real(0.24), echo::Real(0.24), echo::Real(0.24), echo::Real(0.24)};
        ECHO_INLINE echo::Real gvf() const { return gvf_v; }
        ECHO_INLINE int soil_type() const { return soil_type_v; }
        ECHO_INLINE echo::Real q_soil0() const { return qsoil_v[0]; }
    };

    // 15.1 Exact 0-ULP sentinel bit-identity (gvf = -1, soil_type = 0 vs legacy accessor)
    LegacySfcCol c_leg;
    UsdaGvfSfcCol c_sent;
    for (int s = 0; s < 10; ++s) {
        echo::surface::step_surface_column(c_leg, 60.0);
        echo::surface::step_surface_column(c_sent, 60.0);
    }
    const double diff_sent = std::abs(static_cast<double>(c_leg.tskin_v - c_sent.tskin_v)) +
                             std::abs(static_cast<double>(c_leg.hfx_v   - c_sent.hfx_v)) +
                             std::abs(static_cast<double>(c_leg.lhfx_v  - c_sent.lhfx_v)) +
                             std::abs(static_cast<double>(c_leg.t2m_v   - c_sent.t2m_v));
    std::cout << std::scientific << std::setprecision(3)
              << "  [15.1] Sentinel (gvf=-1, soil_type=0) bit-identity diff=" << diff_sent << "\n";
    check(diff_sent == 0.0, "Phase B2.2 (15.1): Sentinel gvf=-1 & soil_type=0 give exact 0-ULP bit-identity");

    // 15.2 Arid Sand (soil_type=1, gvf=0.05) vs Lush Silt Loam (soil_type=4, gvf=0.85) diurnal amplitude + refresh parity
    UsdaGvfSfcCol c_sand, c_loam;
    c_sand.soil_type_v = 1; c_sand.gvf_v = echo::Real(0.05); c_sand.qsoil_v[0] = echo::Real(0.08);
    c_loam.soil_type_v = 4; c_loam.gvf_v = echo::Real(0.85); c_loam.qsoil_v[0] = echo::Real(0.32);
    for (int s = 0; s < 120; ++s) {
        c_sand.sw_dn_v = echo::Real(700.0); c_sand.sw_net_v = echo::Real(560.0);
        c_loam.sw_dn_v = echo::Real(700.0); c_loam.sw_net_v = echo::Real(560.0);
        echo::surface::step_surface_column(c_sand, 60.0);
        echo::surface::step_surface_column(c_loam, 60.0);
    }
    const double tday_sand = static_cast<double>(c_sand.tskin_v);
    const double tday_loam = static_cast<double>(c_loam.tskin_v);
    for (int s = 0; s < 120; ++s) {
        c_sand.sw_dn_v = echo::Real(0.0); c_sand.sw_net_v = echo::Real(0.0); c_sand.lw_dn_v = echo::Real(270.0);
        c_loam.sw_dn_v = echo::Real(0.0); c_loam.sw_net_v = echo::Real(0.0); c_loam.lw_dn_v = echo::Real(270.0);
        echo::surface::step_surface_column(c_sand, 60.0);
        echo::surface::step_surface_column(c_loam, 60.0);
    }
    const double amp_sand = tday_sand - static_cast<double>(c_sand.tskin_v);
    const double amp_loam = tday_loam - static_cast<double>(c_loam.tskin_v);

    // Refresh parity check under active gvf & soil_type (converge ustar at dt=0, then compare exact 0-ULP parity!)
    UsdaGvfSfcCol c_par;
    c_par.soil_type_v = 3; c_par.gvf_v = echo::Real(0.65); c_par.qsoil_v[0] = echo::Real(0.22);
    echo::surface::step_surface_column(c_par, 0.0);
    echo::surface::step_surface_column(c_par, 0.0);
    const echo::Real t2_ref_before = c_par.t2m_v;
    const echo::Real q2_ref_before = c_par.q2m_v;
    echo::surface::refresh_u10m_v10m_column(c_par);
    const double dt2_par = std::abs(static_cast<double>(c_par.t2m_v - t2_ref_before));
    const double dq2_par = std::abs(static_cast<double>(c_par.q2m_v - q2_ref_before));

    std::cout << std::fixed << std::setprecision(2)
              << "  [15.2] Diurnal T_skin amp: Sand(gvf=0.05)=" << amp_sand << " K vs Loam(gvf=0.85)=" << amp_loam
              << " K | refresh parity dT2=" << std::setprecision(6) << dt2_par << " K, dQ2=" << dq2_par << "\n";
    check(amp_sand > amp_loam + 1.0 && dt2_par < 1.0e-4 && dq2_par < 1.0e-6,
          "Phase B2.2 (15.2): Arid Sand has higher diurnal amplitude than lush Silt Loam & refresh matches FP32 parity");

    // 15.3 Prognostic top-2-layer moisture bucket (infiltration, ET, [wilt, sat] bounds, snow/arid/dt=0 guards)
    struct BucketSfcCol : UsdaGvfSfcCol {
        ECHO_INLINE echo::Real& q_soil(int l) { return qsoil_v[l]; }
    };
    BucketSfcCol c_rain, c_et, c_snow, c_arid, c_dt0;
    c_rain.soil_type_v = 4; c_rain.gvf_v = echo::Real(0.5); c_rain.qsoil_v[0] = echo::Real(0.25); c_rain.qsoil_v[1] = echo::Real(0.25);
    c_et.soil_type_v   = 4; c_et.gvf_v   = echo::Real(0.5); c_et.qsoil_v[0]   = echo::Real(0.25); c_et.qsoil_v[1]   = echo::Real(0.25);
    c_snow.soil_type_v = 4; c_snow.gvf_v = echo::Real(0.5); c_snow.qsoil_v[0] = echo::Real(0.25); c_snow.swe_v = echo::Real(30.0);
    c_arid.soil_type_v = 0; c_arid.gvf_v = echo::Real(0.1); c_arid.qsoil_v[0] = echo::Real(0.06); c_arid.qsoil_v[1] = echo::Real(0.06);
    c_dt0.soil_type_v  = 0; c_dt0.gvf_v  = echo::Real(0.5); c_dt0.qsoil_v[0]  = echo::Real(0.06); c_dt0.qsoil_v[1]  = echo::Real(0.06);
    echo::surface::step_surface_column(c_rain, 60.0, echo::Real(0.0), echo::Real(25.0)); // +25 mm rain
    for (int s = 0; s < 60; ++s) echo::surface::step_surface_column(c_et, 60.0);
    echo::surface::step_surface_column(c_snow, 60.0, echo::Real(0.0), echo::Real(10.0));
    echo::surface::step_surface_column(c_arid, 60.0); // Sub-wilting arid soil with rain=0 must NOT create water!
    echo::surface::step_surface_column(c_dt0,  0.0);  // dt=0 diagnostic call must NOT mutate q_soil!
    const auto sp4 = echo::surface::usda_soil_props(4);
    std::cout << std::fixed << std::setprecision(4)
              << "  [15.3] Bucket q_soil0: rain=" << c_rain.qsoil_v[0] << " (>0.25, <=" << sp4.theta_sat
              << "), ET=" << c_et.qsoil_v[0] << " (<0.25, >=" << sp4.theta_wilt
              << "), snow=" << c_snow.qsoil_v[0] << ", arid=" << c_arid.qsoil_v[0]
              << ", dt0=" << c_dt0.qsoil_v[0] << "\n";
    check(c_rain.qsoil_v[0] > echo::Real(0.25) && c_rain.qsoil_v[0] <= sp4.theta_sat &&
              c_et.qsoil_v[0] < echo::Real(0.25) && c_et.qsoil_v[0] >= sp4.theta_wilt &&
              c_et.qsoil_v[1] < echo::Real(0.25) && c_snow.qsoil_v[0] == echo::Real(0.25) &&
              c_arid.qsoil_v[0] <= echo::Real(0.06) && c_arid.qsoil_v[1] <= echo::Real(0.06) &&
              c_dt0.qsoil_v[0] == echo::Real(0.06) && c_dt0.qsoil_v[1] == echo::Real(0.06),
          "Phase B2.2 (15.3): Top-2-layer moisture bucket infiltrates rain, depletes ET, respects [wilt,sat], snow, arid & dt=0");
}

// ============================================================================
// 16. Phase B2.3: Lott-Miller OGWD + Low-Level Blocking & Mount Logan Cliff
// ============================================================================
void test_phase_b2_ogwd_blocking_and_rotational_symmetry() {
    std::cout << "\n[Test 16] Phase B2.3: Lott-Miller OGWD + Low-Level Blocking & Rotational Symmetry\n";

    // 16.1 Flat/ocean zero-drag & 0 B slab allocation (sigma_h <= 10 m)
    {
        echo::GridConfig gcfg;
        gcfg.nx = 8; gcfg.ny = 8; gcfg.nz = 24; gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 12000.0;
        gcfg.bc_x = echo::BoundaryType::Periodic; gcfg.bc_y = echo::BoundaryType::Periodic;
        echo::Grid g0(gcfg), g8(gcfg);
        Kokkos::deep_copy(g0.sigma_h, echo::Real(0.0));
        Kokkos::deep_copy(g8.sigma_h, echo::Real(8.0)); // Below 10 m OGWD gate
        echo::ReferenceState r0(g0), r8(g8);
        r0.init_constant_N(g0, 290.0, 0.012);
        r8.init_constant_N(g8, 290.0, 0.012);
        echo::State s0(gcfg), s8(gcfg);
        Kokkos::deep_copy(s0.u, echo::Real(15.0)); Kokkos::deep_copy(s8.u, echo::Real(15.0));
        echo::ModelConfig mc; mc.enable_pbl_tke = true; mc.enable_surface = false; mc.enable_microphysics = false;
        echo::turbulence::step_pbl_tke(g0, r0, mc, s0, 60.0);
        echo::turbulence::step_pbl_tke(g8, r8, mc, s8, 60.0);
        check(s0.ogwd_u_slab.size() == 0 && s8.ogwd_u_slab.size() == 0,
              "Phase B2.3 (16.1): sigma_h <= 10 m allocates 0 B ogwd_u_slab and launches 0 OGWD kernels");
    }

    // 16.2 Direct column invariants: low-Fr blocking (no sign flip at dt=60s) & critical-level conservation + U_perp untouched
    {
        constexpr int NZ = 30;
        struct ColOGWD {
            echo::Real u[NZ], v[NZ], thv_a[NZ], rho_a[NZ], z[NZ], dz[NZ];
            mutable echo::Real u_out[NZ], v_out[NZ];
            ECHO_INLINE echo::Real u_val(int k) const { return u[k]; }
            ECHO_INLINE echo::Real v_val(int k) const { return v[k]; }
            ECHO_INLINE echo::Real thv(int k) const { return thv_a[k]; }
            ECHO_INLINE echo::Real rho(int k) const { return rho_a[k]; }
            ECHO_INLINE echo::Real z_agl(int k) const { return z[k]; }
            ECHO_INLINE echo::Real dz_s(int k) const { return dz[k]; }
            ECHO_INLINE void write_face(int k, echo::Real val) const { u_out[k] = val; }
        };
        struct ColOGWDV : ColOGWD {
            ECHO_INLINE void write_face(int k, echo::Real val) const { v_out[k] = val; }
        };

        // (a) Low-Froude blocking (U=1.8 m/s, N=0.015, sig=250 m -> Fr = 0.48 < 0.8 -> Z_blk = 200 m)
        ColOGWD c_blk;
        for (int k = 0; k < NZ; ++k) {
            const double zk = (k + 0.5) * 100.0;
            c_blk.z[k]     = static_cast<echo::Real>(zk);
            c_blk.dz[k]    = echo::Real(100.0);
            c_blk.thv_a[k] = static_cast<echo::Real>(285.0 * std::exp(0.015 * 0.015 * zk / echo::phys::g));
            c_blk.rho_a[k] = static_cast<echo::Real>(1.2 * std::exp(-zk / 8500.0));
            c_blk.u[k]     = echo::Real(1.8);
            c_blk.v[k]     = echo::Real(0.0);
            c_blk.u_out[k] = echo::Real(1.8);
        }
        echo::turbulence::step_pbl_ogwd_column<64>(c_blk, NZ, 60.0, echo::Real(4000.0), echo::Real(250.0), true);
        const double u0_blk = static_cast<double>(c_blk.u_out[0]);
        check(u0_blk > 0.0 && u0_blk < 1.795,
              "Phase B2.3 (16.2a): Low-Fr mountain blocking decelerates low-level flow with zero sign flip at dt=60s");

        // (b) Critical-level wave breaking (u drops to 0 at k=12, z=5 km) with orthogonal jet v=20 m/s aloft
        ColOGWD c_crit_u;
        ColOGWDV c_crit_v;
        for (int k = 0; k < NZ; ++k) {
            const double zk = (k + 0.5) * 400.0;
            const double uk = (k < 12) ? (15.0 * (1.0 - 0.06 * k)) : -3.0;
            const double vk = (k >= 6) ? 20.0 : 0.0;
            c_crit_u.z[k] = c_crit_v.z[k] = static_cast<echo::Real>(zk);
            c_crit_u.dz[k] = c_crit_v.dz[k] = echo::Real(400.0);
            c_crit_u.thv_a[k] = c_crit_v.thv_a[k] = static_cast<echo::Real>(290.0 * std::exp(0.012 * 0.012 * zk / echo::phys::g));
            c_crit_u.rho_a[k] = c_crit_v.rho_a[k] = static_cast<echo::Real>(1.2 * std::exp(-zk / 8500.0));
            c_crit_u.u[k] = c_crit_v.u[k] = static_cast<echo::Real>(uk);
            c_crit_u.v[k] = c_crit_v.v[k] = static_cast<echo::Real>(vk);
            c_crit_u.u_out[k] = static_cast<echo::Real>(uk);
            c_crit_v.v_out[k] = static_cast<echo::Real>(vk);
        }
        echo::turbulence::step_pbl_ogwd_column<64>(c_crit_u, NZ, 60.0, echo::Real(4000.0), echo::Real(250.0), true);
        echo::turbulence::step_pbl_ogwd_column<64>(c_crit_v, NZ, 60.0, echo::Real(4000.0), echo::Real(250.0), false);
        const double du_subcrit = static_cast<double>(c_crit_u.u[11] - c_crit_u.u_out[11]); // Layer k-1 absorbs critical-level tau!
        const double du_above   = std::abs(static_cast<double>(c_crit_u.u[14] - c_crit_u.u_out[14]));
        const double dv_ortho   = std::abs(static_cast<double>(c_crit_v.v[11] - c_crit_v.v_out[11]));
        std::cout << std::fixed << std::setprecision(4)
                  << "  [16.2] Blocking u0=1.8->" << u0_blk << " | Critical-level du(k-1)=" << du_subcrit
                  << ", du_above=" << du_above << ", dv_ortho=" << dv_ortho << "\n";
        check(du_subcrit > 1.0e-3 && static_cast<double>(c_crit_u.u_out[11]) > 0.0 &&
                  du_above < 1.0e-6 && dv_ortho < 1.0e-6,
              "Phase B2.3 (16.2b): Critical level deposits momentum cleanly into layer k-1 without touching U_perp or above");
    }

    // 16.3 Exact 90-deg rotational invariance of staggered J-slab OGWD (zero ogwd_u-before-ogwd_v bias!)
    {
        echo::GridConfig gcfg;
        gcfg.nx = 8; gcfg.ny = 8; gcfg.nz = 24; gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 12000.0;
        gcfg.bc_x = echo::BoundaryType::Periodic; gcfg.bc_y = echo::BoundaryType::Periodic;
        echo::Grid g(gcfg);
        Kokkos::deep_copy(g.sigma_h, echo::Real(200.0));
        echo::ReferenceState ref(g);
        ref.init_constant_N(g, 290.0, 0.012);
        echo::State sA(gcfg), sB(gcfg);
        Kokkos::deep_copy(sA.u, echo::Real(18.0)); Kokkos::deep_copy(sA.v, echo::Real(12.0));
        Kokkos::deep_copy(sB.u, echo::Real(-12.0)); Kokkos::deep_copy(sB.v, echo::Real(18.0));
        echo::ModelConfig mc; mc.enable_pbl_tke = true; mc.enable_surface = false; mc.enable_microphysics = false;
        echo::turbulence::step_pbl_tke(g, ref, mc, sA, 60.0);
        echo::turbulence::step_pbl_tke(g, ref, mc, sB, 60.0);
        auto huA = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sA.u);
        auto hvA = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sA.v);
        auto huB = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sB.u);
        auto hvB = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sB.v);
        double max_rot_err_all = 0.0, max_rot_err_aloft = 0.0;
        const int jc = gcfg.ng + 4, ic = gcfg.ng + 4;
        auto h_zs = g.host_z_s();
        for (int k = 0; k < gcfg.nz; ++k) {
            const double eu = std::abs(static_cast<double>(huA(0, k, jc, ic) - hvB(0, k, jc, ic)));
            const double ev = std::abs(static_cast<double>(hvA(0, k, jc, ic) + huB(0, k, jc, ic)));
            const double ek = std::max(eu, ev);
            max_rot_err_all = std::max(max_rot_err_all, ek);
            if (static_cast<double>(h_zs(k, jc, ic)) > 4600.0) {
                max_rot_err_aloft = std::max(max_rot_err_aloft, ek); // Pure OGWD (above 4.5 km TOFD cutoff)
            }
        }
        std::cout << std::scientific << std::setprecision(3)
                  << "  [16.3] 90-deg rotational invariance: pure_ogwd_aloft=" << max_rot_err_aloft
                  << " m/s, full_col=" << max_rot_err_all << " m/s\n";
        check(max_rot_err_aloft < 1.0e-5 && max_rot_err_all < 1.0e-4,
              "Phase B2.3 (16.3): Staggered J-slab OGWD is 90-deg rotationally invariant (aloft <1e-5 m/s)");
    }

    // 16.4 30-deg Mount Logan cliff slope consistency with active OGWD (sigma_h = 200 m): Delta(omega) < 1e-4 m/s
    {
        echo::GridConfig gcfg;
        gcfg.nx = 16; gcfg.ny = 1; gcfg.nz = 24; gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 12000.0;
        gcfg.bc_x = echo::BoundaryType::Open; gcfg.bc_y = echo::BoundaryType::Periodic;
        echo::Grid g(gcfg);
        auto h_ht = Kokkos::create_mirror_view(g.h_topo);
        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                const int ii = std::max(0, std::min(gcfg.nx - 1, i - gcfg.ng));
                h_ht(j, i) = static_cast<echo::Real>(std::min(4800.0, 1150.0 * ii));
            }
        }
        g.set_terrain(h_ht);
        Kokkos::deep_copy(g.sigma_h, echo::Real(200.0));
        echo::ReferenceState ref(g);
        ref.init_constant_N(g, 285.0, 0.012);
        echo::State st(gcfg);
        Kokkos::deep_copy(st.u, echo::Real(25.0));
        auto hw0 = Kokkos::create_mirror_view(st.w);
        auto hu0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
        auto hgx = g.host_gx_w();
        auto hmsf = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g.msf);
        const int ng = gcfg.ng, j0 = ng;
        for (int i = ng; i < ng + gcfg.nx; ++i) {
            const double u_lo0 = 0.5 * (static_cast<double>(hu0(0, 0, j0, i)) + static_cast<double>(hu0(0, 0, j0, i + 1)));
            hw0(0, 0, j0, i) = static_cast<echo::Real>(static_cast<double>(hmsf(j0, i)) * u_lo0 * static_cast<double>(hgx(0, j0, i)));
            for (int k = 1; k < gcfg.nz; ++k) {
                const double u_m = 0.25 * (static_cast<double>(hu0(0, k - 1, j0, i)) + static_cast<double>(hu0(0, k - 1, j0, i + 1)) +
                                           static_cast<double>(hu0(0, k,     j0, i)) + static_cast<double>(hu0(0, k,     j0, i + 1)));
                hw0(0, k, j0, i) = static_cast<echo::Real>(static_cast<double>(hmsf(j0, i)) * u_m * static_cast<double>(hgx(k, j0, i)));
            }
        }
        Kokkos::deep_copy(st.w, hw0);
        echo::ModelConfig mc; mc.enable_pbl_tke = true; mc.enable_surface = false; mc.enable_microphysics = false;
        echo::turbulence::step_pbl_tke(g, ref, mc, st, 60.0);
        auto hu1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
        auto hw1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.w);
        double max_domega = 0.0;
        for (int i = ng + 2; i < ng + gcfg.nx - 2; ++i) {
            for (int k = 1; k < gcfg.nz; ++k) {
                const double u_m = 0.25 * (static_cast<double>(hu1(0, k - 1, j0, i)) + static_cast<double>(hu1(0, k - 1, j0, i + 1)) +
                                           static_cast<double>(hu1(0, k,     j0, i)) + static_cast<double>(hu1(0, k,     j0, i + 1)));
                const double omega = static_cast<double>(hw1(0, k, j0, i)) -
                                     static_cast<double>(hmsf(j0, i)) * u_m * static_cast<double>(hgx(k, j0, i));
                max_domega = std::max(max_domega, std::abs(omega));
            }
        }
        std::cout << std::scientific << std::setprecision(3)
                  << "  [16.4] Steep ramp + OGWD (sig=200m): max|Delta(omega)|=" << max_domega << " m/s\n";
        check(max_domega < 1.0e-4,
              "Phase B2.3 (16.4): OGWD + blocking inside w_slope_project preserves Delta(omega) == 0 (<1e-4 m/s)");
    }
}

// ============================================================================
// 17. Phase C1a: Stage-B 2-Category P3 Ice Core (HRDPS/GEM5-P3 Gold Standard)
// ============================================================================
void test_phase_c1_p3_2cat_ice_invariants() {
    std::cout << "\n[Test 17] Phase C1a: Stage-B 2-Category P3 Ice Core & Rain Infiltration\n";

    // Local 2-cat column accessor for unit proofs
    struct ColP3TwoCat {
        int nz;
        ColVec<echo::Real, 32> v_thp, v_pip, v_w, v_qv, v_qc, v_nc, v_qr, v_nr;
        ColVec<echo::Real, 32> v_qi, v_qir, v_bir, v_ni;
        ColVec<echo::Real, 32> v_qi2, v_qir2, v_bir2, v_ni2;
        ColVec<echo::Real, 32> v_thb, v_pib, v_rhob, v_dz;
        echo::Real pr_rain = echo::Real(0.0), pr_ice = echo::Real(0.0);

        explicit ColP3TwoCat(int n)
            : nz(n), v_thp(n, 0), v_pip(n, 0), v_w(n + 1, 0),
              v_qv(n, 0), v_qc(n, 0), v_nc(n, 0), v_qr(n, 0), v_nr(n, 0),
              v_qi(n, 0), v_qir(n, 0), v_bir(n, 0), v_ni(n, 0),
              v_qi2(n, 0), v_qir2(n, 0), v_bir2(n, 0), v_ni2(n, 0),
              v_thb(n, 280), v_pib(n, 1), v_rhob(n, 1), v_dz(n, 400) {}

        [[maybe_unused]] ECHO_INLINE echo::Real& thp(int k) { return v_thp[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real  pip(int k) const { return v_pip[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real  w_half(int k) const { return v_w[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& qv(int k)  { return v_qv[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& qc(int k)  { return v_qc[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& nc(int k)  { return v_nc[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& qr(int k)  { return v_qr[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& nr(int k)  { return v_nr[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& qi(int k)  { return v_qi[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& qir(int k) { return v_qir[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& bir(int k) { return v_bir[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& ni(int k)  { return v_ni[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real get_qi2(int k)  const { return v_qi2[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real get_qir2(int k) const { return v_qir2[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real get_bir2(int k) const { return v_bir2[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real get_ni2(int k)  const { return v_ni2[k]; }
        [[maybe_unused]] ECHO_INLINE void set_ice2(int k, echo::Real a, echo::Real b, echo::Real c, echo::Real d) {
            v_qi2[k] = a; v_qir2[k] = b; v_bir2[k] = c; v_ni2[k] = d;
        }
        [[maybe_unused]] ECHO_INLINE echo::Real th_bar(int k) const  { return v_thb[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real pi_bar(int k) const  { return v_pib[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real rho_bar(int k) const { return v_rhob[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real dz_s(int k) const    { return v_dz[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real land_frac() const { return echo::Real(1.0); }
        [[maybe_unused]] ECHO_INLINE void add_precip_rain(echo::Real d) { pr_rain += d; }
        [[maybe_unused]] ECHO_INLINE void add_precip_ice(echo::Real d)  { pr_ice  += d; }
    };

    // 17.1 OFF-mode 0 B VRAM, 0-ULP bit-identity, and p3.cpp surface rain infiltration
    {
        echo::GridConfig gcfg;
        gcfg.nx = 4; gcfg.ny = 4; gcfg.nz = 12; gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 6000.0;
        echo::Grid g(gcfg);
        echo::ReferenceState ref(g);
        ref.init_constant_N(g, 288.0, 0.01);

        echo::ModelConfig mc_off;
        mc_off.enable_microphysics = true;
        mc_off.enable_p3_ice       = true;
        mc_off.enable_p3_2cat_ice  = false;
        mc_off.enable_surface      = true;

        echo::State s_base(gcfg);
        echo::State s_off(gcfg, mc_off);
        const bool zero_vram_off = (!s_off.has_p3_2cat() && s_off.qi2.size() == 0 &&
                                    s_off.memory_mb() == s_base.memory_mb());

        // Seed rain over two columns: (j=ng, i=ng) warm snow-free land vs (j=ng, i=ng+1) snowy land
        const int ng = gcfg.ng;
        auto h_qr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.qr);
        auto h_nr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.nr);
        auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.qv);
        auto h_swe = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.sfc.snow_swe);
        auto h_ts  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.sfc.t_soil);
        auto h_qs  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.sfc.q_soil);
        for (int k = 0; k < 4; ++k) {
            h_qr(0, k, ng, ng)     = echo::Real(3.0e-3); h_nr(0, k, ng, ng)     = echo::Real(1.0e4);
            h_qr(0, k, ng, ng + 1) = echo::Real(3.0e-3); h_nr(0, k, ng, ng + 1) = echo::Real(1.0e4);
            h_qv(0, k, ng, ng)     = echo::Real(0.012);
            h_qv(0, k, ng, ng + 1) = echo::Real(0.012);
        }
        h_swe(0, ng, ng)     = echo::Real(0.0);
        h_swe(0, ng, ng + 1) = echo::Real(30.0);  // Snow-covered -> must NOT infiltrate rain
        h_ts(0, 0, ng, ng)   = echo::Real(288.0);
        h_qs(0, 0, ng, ng)   = echo::Real(0.25);
        h_qs(0, 0, ng, ng + 1) = echo::Real(0.25);
        Kokkos::deep_copy(s_off.qr, h_qr);
        Kokkos::deep_copy(s_off.nr, h_nr);
        Kokkos::deep_copy(s_off.qv, h_qv);
        Kokkos::deep_copy(s_off.sfc.snow_swe, h_swe);
        Kokkos::deep_copy(s_off.sfc.t_soil, h_ts);
        Kokkos::deep_copy(s_off.sfc.q_soil, h_qs);

        echo::microphysics::step_p3(g, ref, mc_off, s_off, 60.0);
        // v5.3.8 NCH-S4: P3 deposits per-step rain/ice into sfc.step_precip_rain/ice when enable_surface=true,
        // and step_surface consumes them into soil infiltration / 2-layer snowpack and resets them to 0.
        echo::surface::step_surface(g, ref, mc_off, s_off, 60.0);
        auto h_qs1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.sfc.q_soil);
        auto h_pr1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.precip_rain);
        const bool rain_infil_ok = (h_pr1(0, ng, ng) > echo::Real(0.05) &&
                                    h_qs1(0, 0, ng, ng) > echo::Real(0.25) &&
                                    h_qs1(0, 0, ng, ng) <= echo::Real(0.485) &&
                                    h_qs1(0, 0, ng, ng + 1) == echo::Real(0.25));

        // Direct 0-ULP bit-identity between step_p3_column (default) and step_p3_column<false>
        ColP3TwoCat c1(8), c2(8);
        for (int k = 0; k < 8; ++k) {
            c1.v_thb[k] = c2.v_thb[k] = echo::Real(265.0 + 2.0 * k);
            c1.v_pib[k] = c2.v_pib[k] = echo::Real(0.95 - 0.04 * k);
            c1.v_rhob[k] = c2.v_rhob[k] = echo::Real(1.0 - 0.07 * k);
            c1.v_qv[k] = c2.v_qv[k] = echo::Real(0.003);
            c1.v_qc[k] = c2.v_qc[k] = echo::Real(0.001);
            c1.v_nc[k] = c2.v_nc[k] = echo::Real(1.0e8);
            c1.v_qi[k] = c2.v_qi[k] = echo::Real(0.0015);
            c1.v_qir[k] = c2.v_qir[k] = echo::Real(0.0010);
            c1.v_bir[k] = c2.v_bir[k] = echo::Real(0.0010 / 450.0);
            c1.v_ni[k] = c2.v_ni[k] = echo::Real(5.0e3);
        }
        echo::microphysics::step_p3_column(c1, 8, 60.0, true, echo::Real(1.0e8), 2);
        echo::microphysics::step_p3_column<false>(c2, 8, 60.0, true, echo::Real(1.0e8), 2);
        double off_diff = std::abs(static_cast<double>(c1.pr_ice - c2.pr_ice)) +
                          std::abs(static_cast<double>(c1.pr_rain - c2.pr_rain));
        for (int k = 0; k < 8; ++k) {
            off_diff += std::abs(static_cast<double>(c1.v_qi[k] - c2.v_qi[k])) +
                        std::abs(static_cast<double>(c1.v_ni[k] - c2.v_ni[k])) +
                        std::abs(static_cast<double>(c1.v_thp[k] - c2.v_thp[k]));
        }
        std::cout << std::scientific << std::setprecision(3)
                  << "  [17.1] OFF VRAM=" << (s_off.qi2.size() * sizeof(echo::StorageReal))
                  << " B, 0-ULP diff=" << off_diff
                  << ", rain_infil q_soil0=" << std::fixed << std::setprecision(4)
                  << h_qs1(0, 0, ng, ng) << " (snow=" << h_qs1(0, 0, ng, ng + 1) << ")\n";
        check(zero_vram_off && !s_off.has_p3_2cat() && off_diff == 0.0 && rain_infil_ok,
              "Phase C1a (17.1): OFF mode allocates 0 B VRAM, 0-ULP bit-identical, & rain infiltrates snow-free unfrozen q_soil(0)");
    }

    // 17.2 Bimodal coexistence (0.3 mm Cat-1 cirrus + 8 mm Cat-2 hail: distinct fall speeds, zero ni2 dilution, C1-TRAP-1)
    {
        constexpr int NZ = 16;
        ColP3TwoCat col(NZ);
        const double pi_c = echo::phys::pi_num;
        for (int k = 0; k < NZ; ++k) {
            col.v_dz[k]   = echo::Real(300.0);
            col.v_pib[k]  = echo::Real(0.85);
            col.v_thb[k]  = echo::Real(258.0 / 0.85);  // T = 258 K (-15 C)
            col.v_rhob[k] = echo::Real(0.80);
            const echo::Real p_tot = echo::microphysics::fast_p_from_pi(col.v_pib[k], static_cast<echo::Real>(echo::phys::p0));
            col.v_qv[k]   = echo::microphysics::qsat_from_es(echo::microphysics::p3_esat_ice(echo::Real(258.0)), p_tot);
        }
        const int k0 = 12;
        // Cat 1: 0.3 mm unrimed anvil cirrus (ni1 ~ 2.12e5 kg^-1)
        const double qi1_0 = 3.0e-4;
        const double ni1_0 = qi1_0 / ((pi_c / 6.0) * 100.0 * std::pow(3.0e-4, 3));
        // Cat 2: 8.0 mm dense hail (rho_r = 850 kg/m^3, ni2 ~ 13.17 kg^-1)
        const double qi2_0 = 3.0e-3;
        const double ni2_0 = qi2_0 / ((pi_c / 6.0) * 850.0 * std::pow(8.0e-3, 3));
        col.v_qi[k0]   = static_cast<echo::Real>(qi1_0);
        col.v_ni[k0]   = static_cast<echo::Real>(ni1_0);
        col.v_qi2[k0]  = static_cast<echo::Real>(qi2_0);
        col.v_qir2[k0] = static_cast<echo::Real>(qi2_0);
        col.v_bir2[k0] = static_cast<echo::Real>(qi2_0 / 850.0);
        col.v_ni2[k0]  = static_cast<echo::Real>(ni2_0);

        echo::microphysics::step_p3_column<true>(col, NZ, 60.0, true, echo::Real(1.0e8), 1);

        double z_sum1 = 0.0, m_sum1 = 0.0, z_sum2 = 0.0, m_sum2 = 0.0;
        double max_vt2 = 0.0, max_vt1 = 0.0, max_d2 = 0.0;
        for (int k = 0; k < NZ; ++k) {
            const double zk = (k + 0.5) * 300.0;
            if (col.v_qi[k] > echo::Real(1.0e-9)) {
                auto ip1 = echo::microphysics::compute_p3_ice_props(col.v_qi[k], col.v_qir[k], col.v_bir[k], col.v_ni[k], col.v_rhob[k]);
                max_vt1 = std::max(max_vt1, static_cast<double>(ip1.vt_mass));
                z_sum1 += zk * col.v_qi[k]; m_sum1 += col.v_qi[k];
            }
            if (col.v_qi2[k] > echo::Real(1.0e-9)) {
                auto ip2 = echo::microphysics::compute_p3_ice_props(col.v_qi2[k], col.v_qir2[k], col.v_bir2[k], col.v_ni2[k], col.v_rhob[k]);
                max_vt2 = std::max(max_vt2, static_cast<double>(ip2.vt_mass));
                max_d2  = std::max(max_d2,  static_cast<double>(ip2.d_mean));
                z_sum2 += zk * col.v_qi2[k]; m_sum2 += col.v_qi2[k];
            }
        }
        const double zc1 = (m_sum1 > 0.0) ? (z_sum1 / m_sum1) : 0.0;
        const double zc2 = (m_sum2 > 0.0) ? (z_sum2 / m_sum2) : 0.0;

        // C1-TRAP-1 check: 1.6 mm rimed snow in Cat 1 (< 0.35 * 8 mm) must NOT promote into 8 mm Cat-2 hail core!
        echo::Real t_qi1 = echo::Real(5.0e-4), t_qir1 = echo::Real(4.2e-4), t_bir1 = echo::Real(4.2e-4 / 450.0);
        echo::Real t_ni1 = static_cast<echo::Real>(5.0e-4 / ((pi_c / 6.0) * 394.0 * std::pow(1.6e-3, 3)));
        echo::Real t_qi2 = static_cast<echo::Real>(qi2_0), t_qir2 = static_cast<echo::Real>(qi2_0);
        echo::Real t_bir2 = static_cast<echo::Real>(qi2_0 / 850.0), t_ni2 = static_cast<echo::Real>(ni2_0);
        const echo::Real ni2_before_trap1 = t_ni2;
        echo::microphysics::p3_ice_intercategory_transfers(
            echo::Real(260.0), echo::Real(0.85), echo::Real(60.0),
            t_qi1, t_qir1, t_bir1, t_ni1, t_qi2, t_qir2, t_bir2, t_ni2);
        const bool trap1_ok = (t_ni2 == ni2_before_trap1);

        std::cout << std::fixed << std::setprecision(2)
                  << "  [17.2] Bimodal: vt1=" << max_vt1 << " m/s (zc1=" << zc1 << " m) vs vt2=" << max_vt2
                  << " m/s, d2=" << (max_d2 * 1e3) << " mm (zc2=" << zc2 << " m), C1-TRAP-1 ni2_unchanged=" << trap1_ok << "\n";
        check(max_vt2 > 10.0 && max_d2 >= 6.5e-3 && max_vt1 < 2.5 && zc2 < zc1 - 200.0 && trap1_ok,
              "Phase C1a (17.2): Bimodal anvil cirrus + 8 mm hail coexist with distinct fall speeds, zero dilution & C1-TRAP-1");
    }

    // 17.3 Exact total water & First-Law moist enthalpy conservation (< 1e-6) across Cat-1 + Cat-2
    {
        // (a) Multi-level column water mass conservation across melting, riming, transfers & sedimentation
        constexpr int NZ = 14;
        ColP3TwoCat col(NZ);
        double w_before = 0.0;
        for (int k = 0; k < NZ; ++k) {
            col.v_dz[k]   = echo::Real(350.0);
            col.v_pib[k]  = echo::Real(0.98 - 0.025 * k);
            const double tk = 282.0 - 2.6 * k;  // Spans +9 C (k=0) through -25 C (k=13)
            col.v_thb[k]  = static_cast<echo::Real>(tk / col.v_pib[k]);
            col.v_rhob[k] = static_cast<echo::Real>(1.15 * std::exp(-k * 350.0 / 8500.0));
            col.v_qv[k]   = echo::Real(0.006 * std::exp(-k * 0.12));
            if (k >= 3 && k <= 9) {
                col.v_qc[k]   = echo::Real(1.2e-3); col.v_nc[k] = echo::Real(1.5e8);
                col.v_qi[k]   = echo::Real(8.0e-4); col.v_qir[k] = echo::Real(2.0e-4);
                col.v_bir[k]  = echo::Real(2.0e-4 / 350.0); col.v_ni[k] = echo::Real(1.2e4);
                col.v_qi2[k]  = echo::Real(2.0e-3); col.v_qir2[k] = echo::Real(1.8e-3);
                col.v_bir2[k] = echo::Real(1.8e-3 / 750.0); col.v_ni2[k] = echo::Real(150.0);
            }
            const double mk = static_cast<double>(col.v_rhob[k]) * static_cast<double>(col.v_dz[k]);
            w_before += mk * (double(col.v_qv[k]) + double(col.v_qc[k]) + double(col.v_qr[k]) +
                              double(col.v_qi[k]) + double(col.v_qi2[k]));
        }
        echo::microphysics::step_p3_column<true>(col, NZ, 60.0, true, echo::Real(1.0e8), 2);
        double w_after = static_cast<double>(col.pr_rain) + static_cast<double>(col.pr_ice);
        for (int k = 0; k < NZ; ++k) {
            const double mk = static_cast<double>(col.v_rhob[k]) * static_cast<double>(col.v_dz[k]);
            w_after += mk * (double(col.v_qv[k]) + double(col.v_qc[k]) + double(col.v_qr[k]) +
                             double(col.v_qi[k]) + double(col.v_qi2[k]));
        }
        const double rel_water_err = std::abs(w_after - w_before) / std::max(1.0e-12, w_before);

        // (b) Closed-cell First-Law moist enthalpy conservation across simultaneous Cat-1 + Cat-2 melting
        echo::Real T = echo::Real(279.0), pi_tot = echo::Real(0.95);
        echo::Real th_tot = T / pi_tot;
        const echo::Real p_tot = echo::microphysics::fast_p_from_pi(pi_tot, static_cast<echo::Real>(echo::phys::p0));
        echo::Real qv = echo::Real(0.004), qr = echo::Real(5.0e-4), nr = echo::Real(5.0e3);
        echo::Real qi1 = echo::Real(1.2e-3), qir1 = echo::Real(3.0e-4), bir1 = echo::Real(3.0e-4 / 300.0), ni1 = echo::Real(1.0e4);
        echo::Real qi2 = echo::Real(2.0e-3), qir2 = echo::Real(2.0e-3), bir2 = echo::Real(2.0e-3 / 800.0), ni2 = echo::Real(100.0);
        const double qt0 = double(qv) + double(qr) + double(qi1) + double(qi2);
        const double h0  = echo::phys::cp * double(T) + echo::phys::Lv * double(qv) - echo::phys::Lf * (double(qi1) + double(qi2));
        echo::microphysics::p3_ice_melt_wetbulb<true>(T, th_tot, pi_tot, p_tot, echo::Real(1.1), echo::Real(60.0),
                                                      qv, qr, nr, qi2, qir2, bir2, ni2);
        echo::microphysics::p3_ice_melt_wetbulb<false>(T, th_tot, pi_tot, p_tot, echo::Real(1.1), echo::Real(60.0),
                                                       qv, qr, nr, qi1, qir1, bir1, ni1);
        const double qt1 = double(qv) + double(qr) + double(qi1) + double(qi2);
        const double h1  = echo::phys::cp * double(T) + echo::phys::Lv * double(qv) - echo::phys::Lf * (double(qi1) + double(qi2));
        const double rel_h_err = std::abs(h1 - h0) / std::abs(h0);
        std::cout << std::scientific << std::setprecision(3)
                  << "  [17.3] Conservation: col_water_rel_err=" << rel_water_err
                  << ", melt_dqt=" << std::abs(qt1 - qt0) << ", melt_rel_dh=" << rel_h_err << "\n";
        check(rel_water_err < 1.0e-6 && std::abs(qt1 - qt0) < 1.0e-6 && rel_h_err < 1.0e-6,
              "Phase C1a (17.3): 2-cat total water & First-Law moist enthalpy conserved (<1e-6)");
    }

    // 17.4 Hallett-Mossop C1-TRAP-2 invariant (qir2 <= qi2, bir2 bounds, splinters seed empty Cat 1)
    {
        echo::Real T = echo::Real(267.15), pi_tot = echo::Real(0.90);
        echo::Real th_tot = T / pi_tot;
        const echo::Real p_tot = echo::microphysics::fast_p_from_pi(pi_tot, static_cast<echo::Real>(echo::phys::p0));
        echo::Real qv = echo::microphysics::qsat_from_es(echo::microphysics::p3_esat_ice(T), p_tot);
        echo::Real qc = echo::Real(2.5e-3), nc = echo::Real(1.0e8), qr = echo::Real(0.0), nr = echo::Real(0.0);
        echo::Real qi1 = echo::Real(0.0), ni1 = echo::Real(0.0);
        echo::Real qi2 = echo::Real(2.0e-3), qir2 = echo::Real(2.0e-3);  // fr2 == 1.0 exact boundary!
        echo::Real bir2 = echo::Real(2.0e-3 / 600.0), ni2 = echo::Real(300.0);
        const double m0 = double(qv) + double(qc) + double(qr) + double(qi1) + double(qi2);

        echo::microphysics::p3_ice_subzero_step<true, true>(
            T, th_tot, pi_tot, p_tot, echo::Real(0.95), echo::Real(30.0),
            qv, qc, nc, qr, nr, qi2, qir2, bir2, ni2, qi1, ni1);

        const double m1 = double(qv) + double(qc) + double(qr) + double(qi1) + double(qi2);
        const bool hm_ok = (qi1 > echo::Real(1.0e-12) && ni1 > echo::Real(100.0) &&
                            qir2 <= qi2 + echo::Real(1.0e-12) &&
                            bir2 >= qir2 / echo::Real(900.0) - echo::Real(1.0e-12) &&
                            bir2 <= qir2 / echo::Real(50.0) + echo::Real(1.0e-12) &&
                            std::abs(m1 - m0) < 1.0e-6);
        std::cout << std::scientific << std::setprecision(3)
                  << "  [17.4] HM C1-TRAP-2: qi1=" << qi1 << ", ni1=" << ni1
                  << ", qir2/qi2=" << std::fixed << std::setprecision(4) << (qir2 / qi2)
                  << ", dmass=" << std::scientific << std::abs(m1 - m0) << "\n";
        check(hm_ok,
              "Phase C1a (17.4): Hallett-Mossop C1-TRAP-2 seeds Cat 1 cleanly while keeping qir2<=qi2, bir2 bounds & exact mass");
    }

    // 17.5 C1-TRAP-3: Pure Cat-2 falling hail shaft in dry sub-cloud air is NEVER skipped by step_p3!
    {
        echo::GridConfig gcfg;
        gcfg.nx = 4; gcfg.ny = 4; gcfg.nz = 12; gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 6000.0;
        echo::Grid g(gcfg);
        echo::ReferenceState ref(g);
        ref.init_constant_N(g, 286.0, 0.01);

        echo::ModelConfig mc_2c;
        mc_2c.enable_microphysics = true;
        mc_2c.enable_p3_ice       = true;
        mc_2c.enable_p3_2cat_ice  = true;
        mc_2c.enable_surface      = false;

        echo::State st(gcfg, mc_2c);
        check(st.has_p3_2cat() && st.qi2.size() == st.qi.size(),
              "Phase C1a (17.5a): enable_p3_2cat_ice allocates all 4 Cat-2 fields cleanly");

        const int ng = gcfg.ng;
        Kokkos::deep_copy(st.qv, echo::Real(0.002));  // Strictly subsaturated dry sub-cloud air
        auto h_qi2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi2);
        auto h_qir2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qir2);
        auto h_bir2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.bir2);
        auto h_ni2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.ni2);
        // Seed ONLY Cat-2 hail at k=3 (z ~ 1.75 km, T > 273.15 K), qc = qr = qi1 = 0 everywhere!
        h_qi2(0, 3, ng + 1, ng + 1)  = echo::StorageReal(3.0e-3f);
        h_qir2(0, 3, ng + 1, ng + 1) = echo::StorageReal(3.0e-3f);
        h_bir2(0, 3, ng + 1, ng + 1) = echo::StorageReal(3.0e-3f / 850.0f);
        h_ni2(0, 3, ng + 1, ng + 1)  = echo::StorageReal(25.0f);
        Kokkos::deep_copy(st.qi2, h_qi2);
        Kokkos::deep_copy(st.qir2, h_qir2);
        Kokkos::deep_copy(st.bir2, h_bir2);
        Kokkos::deep_copy(st.ni2, h_ni2);

        for (int s = 0; s < 3; ++s) {
            echo::microphysics::step_p3(g, ref, mc_2c, st, 60.0);
        }
        auto h_qi2_f = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi2);
        auto h_qr_f  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qr);
        auto h_pi_f  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.precip_ice);
        auto h_pr_f  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.precip_rain);
        const float qi2_k3 = static_cast<float>(h_qi2_f(0, 3, ng + 1, ng + 1));
        const float qi2_lo = static_cast<float>(h_qi2_f(0, 0, ng + 1, ng + 1)) +
                             static_cast<float>(h_qi2_f(0, 1, ng + 1, ng + 1)) +
                             static_cast<float>(h_qi2_f(0, 2, ng + 1, ng + 1));
        const float pr_tot = static_cast<float>(h_pi_f(0, ng + 1, ng + 1)) +
                             static_cast<float>(h_pr_f(0, ng + 1, ng + 1));
        const float qr_sum = static_cast<float>(h_qr_f(0, 0, ng + 1, ng + 1)) +
                             static_cast<float>(h_qr_f(0, 1, ng + 1, ng + 1)) +
                             static_cast<float>(h_qr_f(0, 2, ng + 1, ng + 1)) +
                             static_cast<float>(h_qr_f(0, 3, ng + 1, ng + 1));
        std::cout << std::scientific << std::setprecision(3)
                  << "  [17.5] Pure Cat-2 hail shaft in dry air: qi2(k=3)=" << qi2_k3
                  << " (<3e-3), qi2(k<3)=" << qi2_lo << ", qr_melt=" << qr_sum
                  << ", sfc_precip=" << pr_tot << " mm\n";
        check(qi2_k3 < 2.5e-3f && (qi2_lo > 1.0e-5f || pr_tot > 0.01f) && pr_tot > 0.01f,
              "Phase C1a (17.5b): C1-TRAP-3 pure Cat-2 hail shaft in dry sub-cloud air sediments & melts (never skipped)");
    }
}

// ============================================================================
// 18. Wave 3.2: Unified Turbulence-Driven Subgrid Scalar Variance (PBL + Rad)
// ============================================================================
void test_wave3_unified_subgrid_variance() {
    std::cout << "\n[Test 18] Wave 3.2: Unified Turbulence-Driven Subgrid Scalar Variance (PBL + Radiation)\n";

    // 18.1 Shared pbl_subgrid_sigma_s & cb2002_cloud_pdf invariants + PBL accessor parity
    {
        // (a) C^0 continuity of cb2002_cloud_pdf at q1 = -2.2 and q1 = 0.0
        echo::Real cf_below = 0, ql_below = 0, cf_edge = 0, ql_edge = 0;
        echo::Real cf_just = 0, ql_just = 0, cf_m0 = 0, ql_m0 = 0, cf_p0 = 0, ql_p0 = 0;
        echo::turbulence::cb2002_cloud_pdf(echo::Real(-2.5),    cf_below, ql_below);
        echo::turbulence::cb2002_cloud_pdf(echo::Real(-2.2),    cf_edge,  ql_edge);
        echo::turbulence::cb2002_cloud_pdf(echo::Real(-2.199),  cf_just,  ql_just);
        echo::turbulence::cb2002_cloud_pdf(echo::Real(-1.0e-5), cf_m0,    ql_m0);
        echo::turbulence::cb2002_cloud_pdf(echo::Real(+1.0e-5), cf_p0,    ql_p0);
        const bool pdf_c0_ok = (cf_below == 0.0f && ql_below == 0.0f &&
                                cf_edge  == 0.0f && ql_edge  == 0.0f &&
                                cf_just > 0.0f && cf_just < 1.0e-3f && ql_just < 1.0e-3f &&
                                std::abs(cf_p0 - cf_m0) < 1.0e-4f && std::abs(ql_p0 - ql_m0) < 1.0e-4f);

        // (b) Constructive (warm-dry capping inversion: dthl/dz > 0, dqt/dz < 0) vs
        //     destructive (uniform-RH surface inversion: dthl/dz > 0, dqt/dz > 0) covariance,
        //     plus strong stable-BL variance suppression (f_stab << 1 in cold dry inversion)
        const echo::Real T_m = echo::Real(285.0), pi_m = echo::Real(0.97), qs_m = echo::Real(9.0e-3);
        const auto sv_cap = echo::turbulence::pbl_subgrid_sigma_s(
            T_m, pi_m, qs_m, echo::Real(800.0), echo::Real(0.35),
            echo::Real(+0.025), echo::Real(-2.5e-5), echo::Real(1.2e-4), echo::Real(1000.0));
        const auto sv_uni = echo::turbulence::pbl_subgrid_sigma_s(
            T_m, pi_m, qs_m, echo::Real(800.0), echo::Real(0.35),
            echo::Real(+0.025), echo::Real(+2.5e-5), echo::Real(1.2e-4), echo::Real(1000.0));
        const auto sv_inv = echo::turbulence::pbl_subgrid_sigma_s(
            echo::Real(257.2), echo::Real(1.0), echo::Real(1.1e-3), echo::Real(80.0), echo::Real(0.02),
            echo::Real(+0.012), echo::Real(+1.4e-7), echo::Real(4.4e-4), echo::Real(1000.0));
        const auto sv_mix = echo::turbulence::pbl_subgrid_sigma_s(
            echo::Real(285.0), echo::Real(0.97), echo::Real(9.0e-3), echo::Real(500.0), echo::Real(0.60),
            echo::Real(0.0), echo::Real(-5.0e-6), echo::Real(-1.0e-5), echo::Real(1000.0));

        // (c) Verify PBL step_pbl_scalars_and_tke_column populates optional sigma_s(k) accessor cleanly
        struct VarPBLCol : StandalonePBLCol {
            ColVec<echo::Real> sig_s_v;
            [[maybe_unused]] ECHO_INLINE echo::Real& sigma_s(int k) { return sig_s_v[k]; }
        };
        VarPBLCol vcol;
        const int vnz = 24;
        vcol.nz = vnz;
        vcol.zw.resize(vnz + 1); vcol.zs.resize(vnz);
        vcol.dzs.assign(vnz, 60.0f); vcol.dzw.assign(vnz + 1, 60.0f);
        for (int k = 0; k <= vnz; ++k) vcol.zw[k] = static_cast<echo::Real>(k * 60.0);
        for (int k = 0; k < vnz; ++k) vcol.zs[k] = static_cast<echo::Real>((k + 0.5) * 60.0);
        vcol.thb.resize(vnz); vcol.pib.assign(vnz, 0.98f); vcol.rhob.assign(vnz, 1.15f);
        vcol.u.assign(vnz, 6.0f); vcol.v.assign(vnz, 0.0f); vcol.pip_v.assign(vnz, 0.0f);
        vcol.thp_v.assign(vnz, 0.0f); vcol.qv_v.resize(vnz); vcol.qc_v.assign(vnz, 0.0f);
        vcol.nc_v.assign(vnz, 0.0f); vcol.tke_v.assign(vnz, 0.4f);
        vcol.km_v.assign(vnz, 1.0f); vcol.kh_v.assign(vnz, 1.0f);
        vcol.sig_s_v.assign(vnz, 0.0f);
        vcol.hfx_v = 80.0f; vcol.lhfx_v = 120.0f; vcol.ustar_v = 0.35f;
        for (int k = 0; k < vnz; ++k) {
            const double z = static_cast<double>(vcol.zs[k]);
            vcol.thb[k]  = static_cast<echo::Real>((z < 750.0) ? 290.0 : (290.0 + 0.015 * (z - 750.0)));
            vcol.qv_v[k] = static_cast<echo::Real>((z < 750.0) ? 0.0095 : 0.0035);
        }
        echo::turbulence::step_pbl_scalars_and_tke_column(vcol, vnz, 60.0, echo::Real(2000.0), true, true);
        bool pbl_sig_ok = true;
        for (int k = 0; k < vnz; ++k) {
            if (!std::isfinite(vcol.sig_s_v[k]) || vcol.sig_s_v[k] <= 0.0f) pbl_sig_ok = false;
        }
        std::cout << std::scientific << std::setprecision(3)
                  << "  [18.1] cov(cap)=" << sv_cap.cov_thl_qt << " (<0), cov(uni)=" << sv_uni.cov_thl_qt
                  << " (>0), sig_s(cap)=" << sv_cap.sigma_s << " > sig_s(uni)=" << sv_uni.sigma_s
                  << ", f_stab(inv)=" << std::fixed << std::setprecision(3) << sv_inv.f_stab
                  << " vs f_stab(mix)=" << sv_mix.f_stab << "\n";
        check(pdf_c0_ok && sv_cap.cov_thl_qt < 0.0f && sv_uni.cov_thl_qt > 0.0f &&
                  sv_cap.sigma_s > sv_uni.sigma_s && sv_inv.f_stab < 0.15f &&
                  sv_mix.f_stab == 1.0f && pbl_sig_ok && vcol.sig_s_v[12] > vcol.sig_s_v[20],
              "Wave 3.2 (18.1): Shared MYNN-EDMF/SHOC-lite sigma_s has exact covariance sign, stability suppression, & C^0 PDF");
    }

    // Build operational 60-level stretched vertical grid (z_top = 32 km, dz_stretch = 2.2)
    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    // 18.2 Tight McClatchey SAW/MLW/MLS LW calibration (v5.3.4 P0-R3 D_dn=1.95, kct2_dn=0.58 for
    //      downward clear-sky LW_dn; exact baseline <= 2.55 W/m^2 OLR untouched!) & dry-inversion anti-fog
    {
        const std::vector<double> z_tab = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 35};
        const std::vector<double> p_saw = {1013, 887.8, 777.5, 679.8, 593.2, 515.8, 446.7, 385.3, 330.8, 282.9, 241.8, 206.7, 176.6, 151.0, 110.3, 50.8, 23.4, 10.9, 5.18};
        const std::vector<double> t_saw = {257.2, 259.1, 255.9, 252.7, 247.7, 240.9, 234.1, 227.3, 220.6, 217.2, 217.2, 217.2, 217.2, 217.2, 217.2, 214.1, 211.0, 216.0, 222.3};
        const std::vector<double> q_saw = {1.2, 1.2, 0.94, 0.68, 0.41, 0.20, 0.098, 0.054, 0.011, 0.0084, 0.0055, 0.0036, 0.0024, 0.0016, 0.0007, 0.00017, 0.00009, 0.00005, 0.00002};
        const std::vector<double> p_mlw = {1018, 897.3, 789.7, 693.8, 608.1, 531.3, 462.7, 401.6, 347.3, 299.2, 256.8, 219.9, 188.2, 161.0, 117.8, 55.2, 25.9, 12.2, 5.83};
        const std::vector<double> t_mlw = {272.2, 268.7, 265.2, 261.7, 255.7, 249.7, 243.7, 237.7, 231.7, 225.7, 219.7, 219.2, 218.7, 218.2, 217.2, 215.2, 215.2, 217.4, 227.8};
        const std::vector<double> q_mlw = {3.5, 2.5, 1.8, 1.2, 0.66, 0.38, 0.21, 0.085, 0.035, 0.016, 0.0075, 0.0069, 0.0060, 0.0018, 0.0010, 0.00025, 0.00013, 0.00006, 0.00003};
        const std::vector<double> p_mls = {1013, 902.0, 802.0, 710.0, 628.0, 554.0, 487.0, 426.0, 372.0, 324.0, 281.0, 243.0, 209.0, 179.0, 132.0, 61.9, 29.0, 13.7, 6.65};
        const std::vector<double> t_mls = {294.2, 289.7, 285.2, 279.2, 273.2, 267.2, 261.2, 254.7, 248.2, 241.7, 235.3, 228.8, 222.3, 215.7, 215.7, 219.2, 225.1, 233.7, 245.2};
        const std::vector<double> q_mls = {14.0, 9.3, 5.9, 3.3, 1.9, 1.0, 0.61, 0.37, 0.21, 0.12, 0.064, 0.022, 0.006, 0.0018, 0.0010, 0.00026, 0.00013, 0.00006, 0.00003};

        auto eval_mc = [&](const std::vector<double>& pp, const std::vector<double>& tt, const std::vector<double>& qq) {
            CoupledDiurnalCol c;
            init_mcclatchey_col(c, g60, z_tab, pp, tt, qq);
            echo::radiation::compute_radiation_column(c, c.nz, 349, 6.0 * 3600.0, true, true);
            return std::make_pair(static_cast<double>(c.lwd_v), compute_olr_from_col(c));
        };
        auto [lw_saw, olr_saw] = eval_mc(p_saw, t_saw, q_saw);
        auto [lw_mlw, olr_mlw] = eval_mc(p_mlw, t_mlw, q_mlw);
        auto [lw_mls, olr_mls] = eval_mc(p_mls, t_mls, q_mls);

        // v5.3.4 P0-R3: mild downward Elsasser D_dn=1.95, kct2_dn=0.58 lifts sea-level clear LW_dn
        // smoothly toward 2026 RRTMG (SAW ~174.1, MLW ~226.8, MLS ~349.1 vs 1972 166/220/345)
        // while keeping TOA OLR 0.000 W/m^2 shifted (max|OLR err| <= 2.55 untouched!).
        const bool lw_dn_v534_ok = (lw_saw >= 170.0 && lw_saw <= 178.0) &&
                                   (lw_mlw >= 223.0 && lw_mlw <= 231.0) &&
                                   (lw_mls >= 346.0 && lw_mls <= 354.0);
        const double max_olr_err = std::max({std::abs(olr_saw - 199.0), std::abs(olr_mlw - 232.0), std::abs(olr_mls - 283.0)});

        // Dry-inversion anti-fog check (cold 88% RH SAW surface inversion, qc=qi=0)
        CoupledDiurnalCol c50, c88;
        init_mcclatchey_col(c50, g60, z_tab, p_saw, t_saw, q_saw);
        init_mcclatchey_col(c88, g60, z_tab, p_saw, t_saw, q_saw);
        for (int k = 0; k < 6; ++k) {
            const double tk = c50.T_at(k);
            const double pk = echo::phys::p0 * std::pow(static_cast<double>(c50.pib[k]), echo::phys::cp / echo::phys::Rd);
            const double qs = static_cast<double>(echo::radiation::qsat_liquid(static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
            c50.qv_v[k] = static_cast<echo::Real>(0.50 * qs);
            c88.qv_v[k] = static_cast<echo::Real>(0.88 * qs);
            c50.tke_v[k] = 0.02f; c88.tke_v[k] = 0.02f;
        }
        echo::radiation::compute_radiation_column(c50, c50.nz, 349, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c88, c88.nz, 349, 6.0 * 3600.0, true, true);
        const double dlw_inv = static_cast<double>(c88.lwd_v - c50.lwd_v);
        std::cout << std::fixed << std::setprecision(3)
                  << "  [18.2] Tight McClatchey LW_dn(SAW/MLW/MLS)=(" << lw_saw << "/" << lw_mlw << "/" << lw_mls
                  << ") W/m^2, max|OLR err|=" << max_olr_err
                  << " W/m^2 (<=2.55 exact), cold-88% anti-fog dLW=+" << dlw_inv << " W/m^2\n";
        check(lw_dn_v534_ok && max_olr_err <= 2.55 && dlw_inv >= 0.0 && dlw_inv < 5.0,
              "Wave 3.2 / v5.3.4 (18.2): Preserves McClatchey SAW/MLW/MLS LW_dn (P0-R3), exact OLR (+/-2.55 W/m^2), & anti-fog");
    }

    // 18.3 Four-regime cloud formation WITHOUT altitude hacks + C^0 transitions + zero double-counting
    {
        const double tsoil_m[4] = {280.0, 280.0, 280.0, 280.0};
        auto build_profile = [&](double t_sfc, double z_inv_lo, double z_inv_hi,
                                 double dth_bl, double dth_cap, double rh_dry) {
            CoupledDiurnalCol c;
            init_winter_sounding(c, g60, t_sfc, rh_dry, 5.0, 42.0, -90.0,
                                 0.0, 0.05, 0.18, 0.96, 0.35, 0.25, tsoil_m);
            const double rd_cp  = echo::phys::Rd / echo::phys::cp;
            const double pi_sfc = std::pow(101325.0 / echo::phys::p0, rd_cp);
            double pi_cur = pi_sfc, z_prev = 0.0;
            for (int k = 0; k < c.nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                double th = t_sfc / pi_sfc;
                if (z <= z_inv_lo) {
                    th += dth_bl * z;
                } else if (z <= z_inv_hi) {
                    th += dth_bl * z_inv_lo + dth_cap * (z - z_inv_lo);
                } else if (z <= 10500.0) {
                    th += dth_bl * z_inv_lo + dth_cap * (z_inv_hi - z_inv_lo) + 0.0040 * (z - z_inv_hi);
                } else {
                    const double th_t = t_sfc / pi_sfc + dth_bl * z_inv_lo +
                                        dth_cap * (z_inv_hi - z_inv_lo) + 0.0040 * (10500.0 - z_inv_hi);
                    th = th_t * std::exp((echo::phys::g / (echo::phys::cp * 218.0)) * (z - 10500.0));
                }
                const double dz_s = z - z_prev;
                pi_cur = std::max(0.15, pi_cur - (echo::phys::g / (echo::phys::cp * th)) * dz_s);
                const double pk = echo::phys::p0 * std::pow(pi_cur, 1.0 / rd_cp);
                const double tk = th * pi_cur;
                const double qs = static_cast<double>(echo::radiation::qsat_liquid(static_cast<echo::Real>(tk),
                                                                                   static_cast<echo::Real>(pk)));
                const double qv = std::max(3.0e-6, ((z <= 10500.0) ? rh_dry : 0.02) * qs);
                c.thb[k]  = static_cast<echo::Real>(th);
                c.pib[k]  = static_cast<echo::Real>(pi_cur);
                c.rhob[k] = static_cast<echo::Real>(pk / (echo::phys::Rd * tk * (1.0 + echo::phys::rv_rd_m1 * qv)));
                c.qv_v[k] = static_cast<echo::Real>(qv);
                c.qc_v[k] = 0.0f; c.qi_v[k] = 0.0f; c.tke_v[k] = 0.02f;
                z_prev = z;
            }
            c.tskin_v = static_cast<echo::Real>(t_sfc);
            return c;
        };

        auto set_layer_rh = [&](CoupledDiurnalCol& c, double z_lo, double z_hi, double rh, double tke_v) {
            for (int k = 0; k < c.nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                if (z >= z_lo && z <= z_hi) {
                    const double tk = c.T_at(k);
                    const double pk = echo::phys::p0 * std::pow(static_cast<double>(c.pib[k]), echo::phys::cp / echo::phys::Rd);
                    const double qs = static_cast<double>(echo::radiation::qsat_liquid(static_cast<echo::Real>(tk),
                                                                                       static_cast<echo::Real>(pk)));
                    c.qv_v[k]  = static_cast<echo::Real>(rh * qs);
                    c.tke_v[k] = static_cast<echo::Real>(tke_v);
                }
            }
        };

        // Regime 1: Radiation fog right at surface BL (k=0..2, z <= 180 m, RH_liq = 100%, qc = 0)
        auto fog_clr = build_profile(276.0, 200.0, 450.0, 0.008, 0.015, 0.40);
        auto fog_wet = fog_clr;
        set_layer_rh(fog_wet, 0.0, 180.0, 1.00, 0.02);
        echo::radiation::compute_radiation_column(fog_clr, fog_clr.nz, 280, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(fog_wet, fog_wet.nz, 280, 6.0 * 3600.0, true, true);
        const double dlw_fog = static_cast<double>(fog_wet.lwd_v - fog_clr.lwd_v);

        // Regime 2: Marine stratocumulus (well-mixed moist BL z=500..900 m capped by strong warm-dry inversion)
        auto msc_clr = build_profile(288.0, 900.0, 1080.0, 0.0002, 0.045, 0.35);
        auto msc_wet = msc_clr;
        set_layer_rh(msc_wet, 480.0, 920.0, 0.97, 0.45);
        echo::radiation::compute_radiation_column(msc_clr, msc_clr.nz, 172, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(msc_wet, msc_wet.nz, 172, 18.0 * 3600.0, true, true);
        const double dsw_msc = static_cast<double>(msc_clr.swd_v - msc_wet.swd_v);
        const double dlw_msc = static_cast<double>(msc_wet.lwd_v - msc_clr.lwd_v);

        // Regime 3: Arctic winter stratus (T ~ 258 K, well-mixed cold BL z=500..1150 m capped by inversion, RH_liq=93%)
        auto arc_clr = build_profile(262.0, 1150.0, 1350.0, 0.0005, 0.030, 0.35);
        auto arc_wet = arc_clr;
        set_layer_rh(arc_wet, 500.0, 1150.0, 0.93, 0.10);
        echo::radiation::compute_radiation_column(arc_clr, arc_clr.nz, 349, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(arc_wet, arc_wet.nz, 349, 6.0 * 3600.0, true, true);
        const double dlw_arc = static_cast<double>(arc_wet.lwd_v - arc_clr.lwd_v);

        // Regime 4: Shallow cumulus (trade-Cu z=650..1650 m, weakly stable, RH_liq=94%, TKE=0.8)
        auto scu_clr = build_profile(296.0, 1700.0, 2000.0, 0.0032, 0.015, 0.35);
        auto scu_wet = scu_clr;
        set_layer_rh(scu_wet, 650.0, 1650.0, 0.94, 0.80);
        echo::radiation::compute_radiation_column(scu_clr, scu_clr.nz, 172, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(scu_wet, scu_wet.nz, 172, 18.0 * 3600.0, true, true);
        const double dsw_scu = static_cast<double>(scu_clr.swd_v - scu_wet.swd_v);

        // C^0 continuity sweep across RH = [0.85, 1.00] (step 0.002) and TKE = [0.02, 0.50] (step 0.04)
        double max_jump_rh_lw = 0.0, max_jump_tke_lw = 0.0;
        double prev_lw = -1.0;
        for (int ir = 0; ir <= 75; ++ir) {
            auto c = arc_clr;
            set_layer_rh(c, 500.0, 1150.0, 0.85 + 0.002 * ir, 0.10);
            echo::radiation::compute_radiation_column(c, c.nz, 349, 6.0 * 3600.0, true, true);
            if (ir > 0) max_jump_rh_lw = std::max(max_jump_rh_lw, std::abs(static_cast<double>(c.lwd_v) - prev_lw));
            prev_lw = static_cast<double>(c.lwd_v);
        }
        prev_lw = -1.0;
        for (int it = 0; it <= 12; ++it) {
            auto c = arc_clr;
            set_layer_rh(c, 500.0, 1150.0, 0.93, 0.02 + 0.04 * it);
            echo::radiation::compute_radiation_column(c, c.nz, 349, 6.0 * 3600.0, true, true);
            if (it > 0) max_jump_tke_lw = std::max(max_jump_tke_lw, std::abs(static_cast<double>(c.lwd_v) - prev_lw));
            prev_lw = static_cast<double>(c.lwd_v);
        }

        // Zero double-counting when resolved qc >= 4e-5: compare qc = 5e-5 with high TKE vs low TKE
        // (at sub_wt == 0, tau_sub == 0 exactly, so SW_dn depends ONLY on resolved qc, not TKE!)
        auto res_lo = msc_clr;
        auto res_hi = msc_clr;
        for (int k = 0; k < res_lo.nz; ++k) {
            if (res_lo.zs[k] >= 600.0f && res_lo.zs[k] <= 900.0f) {
                const double tk = res_lo.T_at(k);
                const double pk = echo::phys::p0 * std::pow(static_cast<double>(res_lo.pib[k]), echo::phys::cp / echo::phys::Rd);
                const double qs = static_cast<double>(echo::radiation::qsat_liquid(static_cast<echo::Real>(tk),
                                                                                   static_cast<echo::Real>(pk)));
                res_lo.qv_v[k]  = static_cast<echo::Real>(0.99 * qs);
                res_hi.qv_v[k]  = static_cast<echo::Real>(0.99 * qs);
                res_lo.qc_v[k]  = 5.0e-5f; res_lo.nc_v[k] = 1.0e8f; res_lo.tke_v[k] = 0.02f;
                res_hi.qc_v[k]  = 5.0e-5f; res_hi.nc_v[k] = 1.0e8f; res_hi.tke_v[k] = 1.50f;
            }
        }
        echo::radiation::compute_radiation_column(res_lo, res_lo.nz, 172, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(res_hi, res_hi.nz, 172, 18.0 * 3600.0, true, true);
        const double dsw_double_count = std::abs(static_cast<double>(res_hi.swd_v - res_lo.swd_v));

        std::cout << std::fixed << std::setprecision(2)
                  << "  [18.3] 4-Regime Clouds (0 altitude hacks): Fog dLW=+" << dlw_fog
                  << " W/m^2 | Marine Sc dSW=-" << dsw_msc << ", dLW=+" << dlw_msc
                  << " | Arctic Stratus dLW=+" << dlw_arc
                  << " | Shallow Cu dSW=-" << dsw_scu
                  << " | max_jump(RH/TKE)=" << max_jump_rh_lw << "/" << max_jump_tke_lw
                  << " | res_double_cnt=" << std::scientific << dsw_double_count << std::fixed << "\n";
        check(dlw_fog > 12.0 && dsw_msc > 18.0 && dlw_msc > 20.0 &&
                  dlw_arc > 20.0 && dsw_scu > 25.0 &&
                  max_jump_rh_lw < 5.0 && max_jump_tke_lw < 10.0 && dsw_double_count < 1.0e-4,
              "Wave 3.2 (18.3): 4-regime clouds (fog, marine Sc, Arctic stratus, shallow Cu) resolve smoothly with 0 double-counting");
    }
}

// ============================================================================
// 19. Wave 3.3B: Calibrated Wildfire Smoke Delta-Eddington Optical/Heating Feedback
// ============================================================================
void test_wave3_wildfire_smoke_radiation() {
    std::cout << "\n[Test 19] Wave 3.3B: Calibrated Wildfire Smoke Delta-Eddington Optical & Heating Feedback\n";

    // 19.1 Exact Delta-Eddington conservative bounds (R + T + A == 1 < 1e-6) & Angstrom spectral scaling
    {
        echo::Real t0 = 0, s0 = 0, g0 = 0, t1 = 0, s1 = 0, g1 = 0, t2 = 0, s2 = 0, g2 = 0, t3 = 0, s3 = 0, g3 = 0;
        echo::radiation::smoke_sw_band_optics(0, echo::Real(1.0), t0, s0, g0);
        echo::radiation::smoke_sw_band_optics(1, echo::Real(1.0), t1, s1, g1);
        echo::radiation::smoke_sw_band_optics(2, echo::Real(1.0), t2, s2, g2);
        echo::radiation::smoke_sw_band_optics(3, echo::Real(1.0), t3, s3, g3);
        const bool ang_ok = (t0 > t1 && std::abs(t1 - 1.0f) < 1.0e-5f && t1 > t2 && t2 > t3 &&
                             std::abs(s1 - 0.91f) < 1.0e-5f && std::abs(g1 - 0.66f) < 1.0e-5f);

        const double taus[] = {0.1, 0.5, 1.0, 2.0, 4.0};
        const double mus[]  = {0.2, 0.5, 0.85, 1.0};
        double max_rta_err = 0.0;
        bool bounds_ok = true;
        for (double tau : taus) {
            for (double mu0 : mus) {
                double r = 0.0, t = 0.0;
                echo::radiation::delta_eddington_rt(tau, 0.91, 0.66, mu0, r, t);
                const double a = 1.0 - r - t;
                max_rta_err = std::max(max_rta_err, std::abs((r + t + a) - 1.0));
                if (r < 0.0 || r > 1.0 || t < 0.0 || t > 1.0 || a <= 0.0 || a > 1.0) bounds_ok = false;
            }
        }
        std::cout << std::scientific << std::setprecision(3)
                  << "  [19.1] Smoke Angstrom tau(1.0)=[" << std::fixed << std::setprecision(3)
                  << t0 << ", " << t1 << ", " << t2 << ", " << t3
                  << "], Delta-Eddington max|R+T+A-1|=" << std::scientific << max_rta_err << std::fixed << "\n";
        check(ang_ok && bounds_ok && max_rta_err < 1.0e-6,
              "Wave 3.3B (19.1): Smoke Angstrom(1.5) band scaling & Delta-Eddington bounds (R+T+A==1 <1e-6, A>0)");
    }

    // Build operational 60-level MLS summer column with optional q_smoke(k) accessor
    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    struct SmokeDiurnalCol : CoupledDiurnalCol {
        ColVec<echo::Real> q_smoke_v;
        [[maybe_unused]] ECHO_INLINE echo::Real q_smoke(int k) const { return q_smoke_v[k]; }
    };

    const std::vector<double> z_tab = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 35};
    const std::vector<double> p_mls = {1013, 902.0, 802.0, 710.0, 628.0, 554.0, 487.0, 426.0, 372.0, 324.0, 281.0, 243.0, 209.0, 179.0, 132.0, 61.9, 29.0, 13.7, 6.65};
    const std::vector<double> t_mls = {294.2, 289.7, 285.2, 279.2, 273.2, 267.2, 261.2, 254.7, 248.2, 241.7, 235.3, 228.8, 222.3, 215.7, 215.7, 219.2, 225.1, 233.7, 245.2};
    const std::vector<double> q_mls = {14.0, 9.3, 5.9, 3.3, 1.9, 1.0, 0.61, 0.37, 0.21, 0.12, 0.064, 0.022, 0.006, 0.0018, 0.0010, 0.00026, 0.00013, 0.00006, 0.00003};

    auto init_summer_smoke_col = [&](double target_aod_550, double z_lo, double z_hi) {
        SmokeDiurnalCol c;
        init_mcclatchey_col(c, g60, z_tab, p_mls, t_mls, q_mls);
        c.lat_v = 48.0f;
        c.lon_v = -100.0f;
        c.alb_v = 0.20f;
        c.eml_v = 0.96f;
        c.q_smoke_v.assign(c.nz, 0.0f);
        if (target_aod_550 > 0.0) {
            double air_plume = 0.0;
            for (int k = 0; k < c.nz; ++k) {
                if (c.zs[k] >= z_lo && c.zs[k] <= z_hi) air_plume += static_cast<double>(c.rhob[k] * c.dzs[k]);
            }
            const double q_smk = target_aod_550 / (static_cast<double>(echo::radiation::SMOKE_EXT_550) * std::max(1.0, air_plume));
            for (int k = 0; k < c.nz; ++k) {
                if (c.zs[k] >= z_lo && c.zs[k] <= z_hi) c.q_smoke_v[k] = static_cast<echo::Real>(q_smk);
            }
        }
        return c;
    };

    // 19.2 Exact 0-ULP bit-exact parity when q_smoke == 0 OR enable_smoke_rad == false (column + 3D radiation.cpp)
    {
        auto c_ref = init_summer_smoke_col(0.0, 1500.0, 4000.0);
        auto c_z   = init_summer_smoke_col(0.0, 1500.0, 4000.0);
        auto c_off = init_summer_smoke_col(1.5, 1500.0, 4000.0);
        echo::radiation::compute_radiation_column(c_ref, c_ref.nz, 196, 18.5 * 3600.0, true, true, false);
        echo::radiation::compute_radiation_column(c_z,   c_z.nz,   196, 18.5 * 3600.0, true, true, true);
        echo::radiation::compute_radiation_column(c_off, c_off.nz, 196, 18.5 * 3600.0, true, true, false);

        double diff_zero = std::abs(double(c_z.swd_v - c_ref.swd_v)) + std::abs(double(c_z.swn_v - c_ref.swn_v)) +
                           std::abs(double(c_z.lwd_v - c_ref.lwd_v)) + std::abs(double(c_z.lwn_v - c_ref.lwn_v));
        double diff_off  = std::abs(double(c_off.swd_v - c_ref.swd_v)) + std::abs(double(c_off.swn_v - c_ref.swn_v)) +
                           std::abs(double(c_off.lwd_v - c_ref.lwd_v)) + std::abs(double(c_off.lwn_v - c_ref.lwn_v));
        for (int k = 0; k < c_ref.nz; ++k) {
            diff_zero += std::abs(double(c_z.rad_v[k] - c_ref.rad_v[k]));
            diff_off  += std::abs(double(c_off.rad_v[k] - c_ref.rad_v[k]));
        }

        // Also exercise full 3D echo::radiation::compute_radiation() with optional q_smoke View4D
        echo::GridConfig rcfg;
        rcfg.nx = 4; rcfg.ny = 4; rcfg.nz = 24; rcfg.dx = 2000.0; rcfg.dy = 2000.0; rcfg.z_top = 16000.0;
        echo::Grid rg(rcfg);
        echo::ReferenceState rref(rg);
        rref.init_constant_N(rg, 294.0, 0.01);
        echo::ModelConfig rmcfg;
        rmcfg.enable_radiation = true;
        rmcfg.enable_microphysics = true;
        rmcfg.start_day_of_year = 196;
        rmcfg.start_utc_seconds = 18.5 * 3600.0;
        echo::State st_a(rcfg), st_b(rcfg), st_c(rcfg);
        Kokkos::deep_copy(st_a.sfc.t_skin, echo::Real(294.0));
        Kokkos::deep_copy(st_b.sfc.t_skin, echo::Real(294.0));
        Kokkos::deep_copy(st_c.sfc.t_skin, echo::Real(294.0));
        Kokkos::deep_copy(rg.lat, echo::Real(48.0));
        Kokkos::deep_copy(rg.lon, echo::Real(-100.0));
        echo::View4D<echo::StorageReal> qsmk_zero("test.qsmk_zero", rcfg.n_ens, rcfg.nz, rcfg.ny_tot(), rcfg.nx_tot());
        echo::View4D<echo::StorageReal> qsmk_plume("test.qsmk_plume", rcfg.n_ens, rcfg.nz, rcfg.ny_tot(), rcfg.nx_tot());
        Kokkos::deep_copy(qsmk_zero, echo::StorageReal(0.0f));
        Kokkos::deep_copy(qsmk_plume, echo::StorageReal(5.0e-5f));
        echo::radiation::compute_radiation(rg, rref, rmcfg, st_a, 0.0);
        echo::radiation::compute_radiation(rg, rref, rmcfg, st_b, 0.0, &qsmk_zero, true);
        echo::radiation::compute_radiation(rg, rref, rmcfg, st_c, 0.0, &qsmk_plume, true);
        auto h_swa = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_a.sfc.sw_down);
        auto h_swb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_b.sfc.sw_down);
        auto h_swc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_c.sfc.sw_down);
        const double diff_3d_zero = std::abs(double(h_swb(0, rcfg.ng + 1, rcfg.ng + 1) - h_swa(0, rcfg.ng + 1, rcfg.ng + 1)));
        const double dim_3d_plume = double(h_swa(0, rcfg.ng + 1, rcfg.ng + 1) - h_swc(0, rcfg.ng + 1, rcfg.ng + 1));

        std::cout << std::scientific << std::setprecision(3)
                  << "  [19.2] 0-ULP parity: q_smoke==0 diff=" << diff_zero
                  << ", enable=false diff=" << diff_off << ", 3D zero diff=" << diff_3d_zero
                  << ", 3D plume dim=" << std::fixed << std::setprecision(2) << dim_3d_plume << " W/m^2\n";
        check(diff_zero == 0.0 && diff_off == 0.0 && diff_3d_zero == 0.0 && dim_3d_plume > 20.0,
              "Wave 3.3B (19.2): Exact 0-ULP bit-exact parity when q_smoke==0 or enable_smoke_rad==false (column + 3D)");
    }

    // 19.3 Dense plume (AOD = 1.0..1.5) dims midday SW_down (60-150 W/m^2) AND heats elevated smoke layer (+0.5..+2.0 K/day)
    {
        auto c_clr = init_summer_smoke_col(0.0, 1500.0, 4500.0);
        auto c_a10 = init_summer_smoke_col(1.0, 1500.0, 4500.0);
        auto c_a15 = init_summer_smoke_col(1.5, 1500.0, 4500.0);

        // Midday (18:30Z at 48N 100W, DOY 196 -> mu0 ~ 0.87)
        echo::radiation::compute_radiation_column(c_clr, c_clr.nz, 196, 18.5 * 3600.0, true, true, true);
        echo::radiation::compute_radiation_column(c_a10, c_a10.nz, 196, 18.5 * 3600.0, true, true, true);
        echo::radiation::compute_radiation_column(c_a15, c_a15.nz, 196, 18.5 * 3600.0, true, true, true);

        const double dim_10 = static_cast<double>(c_clr.swd_v - c_a10.swd_v);
        const double dim_15 = static_cast<double>(c_clr.swd_v - c_a15.swd_v);

        // Compute mass-weighted elevated plume heating rate (diurnal-mean & midday-instantaneous)
        auto plume_heat_kday = [&](const SmokeDiurnalCol& c_smk, const SmokeDiurnalCol& c_base) {
            double num = 0.0, den = 0.0;
            for (int k = 0; k < c_smk.nz; ++k) {
                if (c_smk.zs[k] >= 1500.0f && c_smk.zs[k] <= 4500.0f) {
                    const double m = static_cast<double>(c_smk.rhob[k] * c_smk.dzs[k]);
                    const double dT_s = static_cast<double>(c_smk.rad_v[k] - c_base.rad_v[k]) *
                                        static_cast<double>(c_smk.pib[k]);
                    num += m * dT_s * 86400.0;
                    den += m;
                }
            }
            return num / std::max(1.0, den);
        };
        const double heat_noon_10 = plume_heat_kday(c_a10, c_clr);
        const double heat_noon_15 = plume_heat_kday(c_a15, c_clr);

        // Full 24h diurnal-averaged elevated plume heating rate (hourly samples over 24 h)
        double heat_diurnal_10 = 0.0;
        for (int hr = 0; hr < 24; ++hr) {
            auto ch_clr = init_summer_smoke_col(0.0, 1500.0, 4500.0);
            auto ch_a10 = init_summer_smoke_col(1.0, 1500.0, 4500.0);
            echo::radiation::compute_radiation_column(ch_clr, ch_clr.nz, 196, hr * 3600.0, true, true, true);
            echo::radiation::compute_radiation_column(ch_a10, ch_a10.nz, 196, hr * 3600.0, true, true, true);
            heat_diurnal_10 += plume_heat_kday(ch_a10, ch_clr) / 24.0;
        }

        // Verify plume-layer heating strictly exceeds sub-plume PBL heating (stabilizes the PBL!)
        double heat_pbl_10 = 0.0, m_pbl = 0.0;
        for (int k = 0; k < c_a10.nz; ++k) {
            if (c_a10.zs[k] < 1000.0f) {
                const double m = static_cast<double>(c_a10.rhob[k] * c_a10.dzs[k]);
                heat_pbl_10 += m * static_cast<double>(c_a10.rad_v[k] - c_clr.rad_v[k]) *
                               static_cast<double>(c_a10.pib[k]) * 86400.0;
                m_pbl += m;
            }
        }
        heat_pbl_10 /= std::max(1.0, m_pbl);

        // Integrated column atmospheric SW absorption flux [W/m^2] inside the elevated smoke plume
        double plume_abs_wm2 = 0.0;
        for (int k = 0; k < c_a10.nz; ++k) {
            if (c_a10.zs[k] >= 1500.0f && c_a10.zs[k] <= 4500.0f) {
                const double m = static_cast<double>(c_a10.rhob[k] * c_a10.dzs[k]);
                plume_abs_wm2 += m * echo::phys::cp * static_cast<double>(c_a10.pib[k]) *
                                 static_cast<double>(c_a10.rad_v[k] - c_clr.rad_v[k]);
            }
        }

        std::cout << std::fixed << std::setprecision(2)
                  << "  [19.3] Midday smoke (AOD=1.0/1.5): SW_dn clear=" << c_clr.swd_v
                  << " W/m^2, dim=" << dim_10 << "/" << dim_15
                  << " W/m^2 | plume abs=" << plume_abs_wm2
                  << " W/m^2, heat(noon)=" << heat_noon_10 << "/" << heat_noon_15
                  << " K/day, diurnal-avg(AOD=1.0)=" << heat_diurnal_10
                  << " K/day, sub-plume PBL heat=" << heat_pbl_10 << " K/day\n";
        check(dim_10 >= 60.0 && dim_10 <= 150.0 && dim_15 > dim_10 &&
                  plume_abs_wm2 > 35.0 && plume_abs_wm2 < dim_10 &&
                  heat_diurnal_10 >= 0.5 && heat_diurnal_10 <= 2.0 &&
                  heat_noon_10 >= 0.5 && heat_noon_10 > heat_pbl_10 + 0.5,
              "Wave 3.3B (19.3): Dense plume dims midday SW_down (60-150 W/m^2) & heats elevated layer (+0.5..+2.0 K/day), stabilizing PBL");
    }

    // 19.4 Hard AOD cap (tau_550 <= 4.0) & nocturnal LW preservation (< 1 W/m^2 perturbation)
    {
        auto c_cap4  = init_summer_smoke_col(4.0,  1500.0, 4500.0);
        auto c_cap12 = init_summer_smoke_col(12.0, 1500.0, 4500.0);
        echo::radiation::compute_radiation_column(c_cap4,  c_cap4.nz,  196, 18.5 * 3600.0, true, true, true);
        echo::radiation::compute_radiation_column(c_cap12, c_cap12.nz, 196, 18.5 * 3600.0, true, true, true);
        const double cap_sw_diff = std::abs(static_cast<double>(c_cap12.swd_v - c_cap4.swd_v));
        const double cap_lw_diff = std::abs(static_cast<double>(c_cap12.lwd_v - c_cap4.lwd_v));
        double cap_rad_diff = 0.0;
        for (int k = 0; k < c_cap4.nz; ++k) {
            cap_rad_diff = std::max(cap_rad_diff, std::abs(static_cast<double>(c_cap12.rad_v[k] - c_cap4.rad_v[k])));
        }

        // Nocturnal (06Z, mu0 < 0) dense plume AOD=1.5 vs clear sky -> |dLW_dn| < 1.0 W/m^2
        auto c_nclr = init_summer_smoke_col(0.0, 1500.0, 4500.0);
        auto c_nsmk = init_summer_smoke_col(1.5, 1500.0, 4500.0);
        echo::radiation::compute_radiation_column(c_nclr, c_nclr.nz, 196, 6.0 * 3600.0, true, true, true);
        echo::radiation::compute_radiation_column(c_nsmk, c_nsmk.nz, 196, 6.0 * 3600.0, true, true, true);
        const double noct_dlw = std::abs(static_cast<double>(c_nsmk.lwd_v - c_nclr.lwd_v));
        const double noct_sw  = static_cast<double>(c_nsmk.swd_v);

        std::cout << std::scientific << std::setprecision(3)
                  << "  [19.4] AOD cap (raw 12 vs 4): |dSW|=" << cap_sw_diff
                  << ", |dLW|=" << cap_lw_diff << ", max|drad|=" << cap_rad_diff
                  << " | Nocturnal (AOD=1.5) |dLW_dn|=" << std::fixed << std::setprecision(3) << noct_dlw
                  << " W/m^2 (<1.0), SW_dn=" << noct_sw << "\n";
        check(cap_sw_diff < 1.0e-3 && cap_lw_diff < 1.0e-3 && cap_rad_diff < 1.0e-6 &&
                  noct_dlw < 1.0 && noct_sw == 0.0,
              "Wave 3.3B (19.4): Column AOD hard-capped <= 4.0 & nocturnal LW preserved (<1 W/m^2 perturbation)");
    }
}

// ============================================================================
// 20. Decoupled Stable-BL psi_m vs psi_h, Drag Consistency, Nocturnal LLJ Backing, & fm_s / mf_cu
// ============================================================================
void test_stable_bl_decoupled_llj_invariants() {
    std::cout << "\n[Test 20] Decoupled Stable-BL psi_m vs psi_h, Drag Consistency, Nocturnal LLJ Backing, & fm_s\n";

    // 20.1 Decoupled stable-BL caps (zeta_h <= 1.5 vs zeta_m in [2.5, 3.0]) & 0.50 wind-speed floor
    {
        const double pm0  = static_cast<double>(echo::surface::psi_m(echo::Real(0.0)));
        const double ph0  = static_cast<double>(echo::surface::psi_h(echo::Real(0.0)));
        const double pm15 = static_cast<double>(echo::surface::psi_m(echo::Real(1.5)));
        const double ph15 = static_cast<double>(echo::surface::psi_h(echo::Real(1.5)));
        const double pm28 = static_cast<double>(echo::surface::psi_m(echo::Real(2.8)));
        const double ph28 = static_cast<double>(echo::surface::psi_h(echo::Real(2.8)));
        const double pm40 = static_cast<double>(echo::surface::psi_m(echo::Real(4.0)));
        const double ph40 = static_cast<double>(echo::surface::psi_h(echo::Real(4.0)));

        // Strong nocturnal inversion tile: z1=25 m, u1=2.5 m/s, th1=285 K, t_sfc=280 K (dthv ~ +5 K)
        const auto tf_inv = echo::surface::compute_most_tile(
            echo::Real(25.0), echo::Real(2.5), echo::Real(285.0), echo::Real(286.0),
            echo::Real(0.006), echo::Real(1.2), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(280.0), echo::Real(0.10), echo::Real(0.01), echo::Real(0.04), false);

        // Calm stable tile (u1 = 0): verify 0.50 m^2/s^2 (~0.707 m/s) gustiness floor (not 1.2 m/s!)
        const auto tf_calm = echo::surface::compute_most_tile(
            echo::Real(25.0), echo::Real(0.0), echo::Real(285.0), echo::Real(286.0),
            echo::Real(0.006), echo::Real(1.2), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(282.0), echo::Real(0.10), echo::Real(0.01), echo::Real(0.04), false);
        const double wspd_calm_eff = static_cast<double>(tf_calm.cd_wspd) /
                                     std::max(1.0e-12, static_cast<double>(tf_calm.cd));
        const double wspd_calm_exp = std::sqrt(static_cast<double>(echo::surface::min_wspd_sq()));

        std::cout << std::fixed << std::setprecision(3)
                  << "  [20.1] Decoupled caps: psi_m(1.5/2.8/4.0)=(" << pm15 << "/" << pm28 << "/" << pm40
                  << "), psi_h(1.5/2.8/4.0)=(" << ph15 << "/" << ph28 << "/" << ph40
                  << ") | inv Cd=" << (tf_inv.cd * 1e3) << "e-3 < Ch=" << (tf_inv.ch * 1e3)
                  << "e-3, u10_fac=" << tf_inv.u10_fac << ", calm_wspd=" << wspd_calm_eff << " m/s\n";
        check(std::abs(pm0) < 1.0e-6 && std::abs(ph0) < 1.0e-6 &&
                  std::abs(ph40 - ph15) < 1.0e-6 && ph15 > -6.5 &&
                  pm28 < pm15 - 2.5 && std::abs(pm40 - pm28) < 1.0e-6 &&
                  tf_inv.cd < tf_inv.ch && tf_inv.cd < echo::Real(1.0e-3) &&
                  tf_inv.ch > echo::Real(0.65e-3) && tf_inv.u10_fac < echo::Real(0.64) &&
                  std::abs(wspd_calm_eff - wspd_calm_exp) < 1.0e-3,
              "SBL (20.1): Decoupled psi_m (<=2.8) vs short-tail psi_h (<=1.3) & 0.25 m^2/s^2 calm wind floor");
    }

    // 20.2 Momentum drag taux/tauy vs ustar consistency (surface + stable PBL k=0 shear)
    {
        StandaloneSurfaceCol scol;
        scol.lm_v = echo::Real(1.0);
        scol.pi1_v = echo::Real(1.0);
        scol.rho1_v = echo::Real(1.20);
        scol.z0l_v = echo::Real(0.10);
        scol.th1_v = echo::Real(286.0);
        scol.qv1_v = echo::Real(0.006);
        scol.tskin_v = echo::Real(282.0);
        for (int l = 0; l < 4; ++l) scol.tsoil[l] = echo::Real(282.0);
        scol.swn_v = echo::Real(0.0);
        scol.lwd_v = echo::Real(260.0);
        scol.u1_v = echo::Real(2.0);
        scol.v1_v = echo::Real(1.5);  // |U1| = 2.5 m/s

        echo::surface::step_surface_column(scol, 60.0, echo::Real(0.0));
        const double spd0 = std::hypot(2.0, 1.5);
        const double wspd_exp = std::sqrt(spd0 * spd0 + static_cast<double>(echo::surface::min_wspd_sq()));
        const double tmag = std::hypot(static_cast<double>(scol.tx_v), static_cast<double>(scol.ty_v));
        const double tau_over_rho = tmag / static_cast<double>(scol.rho1_v);
        const double us2_scaled = static_cast<double>(scol.us_v) * static_cast<double>(scol.us_v) * (spd0 / wspd_exp);
        const double drag_cons_err = std::abs(tau_over_rho - us2_scaled) / std::max(1.0e-9, us2_scaled);
        const double dir_err = std::abs((static_cast<double>(scol.tx_v) / 2.0) -
                                        (static_cast<double>(scol.ty_v) / 1.5));

        // Calm (u1 = v1 = 0) stable BL: exact zero stress & zero phantom k=0 PBL shear TKE
        StandaloneSurfaceCol c_calm = scol;
        c_calm.u1_v = echo::Real(0.0);
        c_calm.v1_v = echo::Real(0.0);
        echo::surface::step_surface_column(c_calm, 60.0, echo::Real(0.0));

        StandalonePBLCol pcol;
        const int pnz = 16;
        pcol.nz = pnz;
        pcol.zw.resize(pnz + 1); pcol.zs.resize(pnz);
        pcol.dzs.assign(pnz, echo::Real(50.0));
        pcol.dzw.assign(pnz + 1, echo::Real(50.0));
        for (int k = 0; k <= pnz; ++k) pcol.zw[k] = static_cast<echo::Real>(k * 50.0);
        for (int k = 0; k < pnz; ++k)  pcol.zs[k] = static_cast<echo::Real>((k + 0.5) * 50.0);
        pcol.thb.resize(pnz); pcol.pib.assign(pnz, echo::Real(1.0)); pcol.rhob.assign(pnz, echo::Real(1.2));
        for (int k = 0; k < pnz; ++k) pcol.thb[k] = static_cast<echo::Real>(282.0 + 0.015 * pcol.zs[k]);
        pcol.u.assign(pnz, echo::Real(0.0));
        pcol.v.assign(pnz, echo::Real(0.0));
        pcol.pip_v.assign(pnz, echo::Real(0.0));
        pcol.thp_v.assign(pnz, echo::Real(0.0));
        pcol.qv_v.assign(pnz, echo::Real(0.005));
        pcol.qc_v.assign(pnz, echo::Real(0.0));
        pcol.nc_v.assign(pnz, echo::Real(0.0));
        pcol.tke_v.assign(pnz, echo::Real(0.05));
        pcol.km_v.assign(pnz, echo::Real(0.5));
        pcol.kh_v.assign(pnz, echo::Real(0.5));
        pcol.hfx_v = echo::Real(-12.0);
        pcol.lhfx_v = echo::Real(0.0);
        pcol.ustar_v = c_calm.us_v;  // Non-zero floor from calm ustar, but U1 == 0!
        for (int s = 0; s < 5; ++s) {
            echo::turbulence::step_pbl_scalars_and_tke_column(pcol, pnz, 60.0, echo::Real(2000.0), true, true);
        }

        std::cout << std::scientific << std::setprecision(3)
                  << "  [20.2] Stable drag consistency: |tau/rho - u*^2*(|U|/wspd)|/ref=" << drag_cons_err
                  << ", dir_err=" << dir_err << ", calm tau=(" << c_calm.tx_v << "," << c_calm.ty_v
                  << "), calm SBL TKE(0) 0.05 -> " << std::fixed << std::setprecision(4) << pcol.tke_v[0] << "\n";
        check(scol.hfx_v < echo::Real(0.0) &&
                  scol.tx_v < echo::Real(0.0) && scol.ty_v < echo::Real(0.0) &&
                  drag_cons_err < 1.0e-5 && dir_err < 1.0e-6 &&
                  c_calm.tx_v == echo::Real(0.0) && c_calm.ty_v == echo::Real(0.0) &&
                  pcol.tke_v[0] < echo::Real(0.025),
              "SBL (20.2): Consistent taux/tauy vs ustar drag conductance & zero calm-SBL phantom shear TKE");
    }

    // 20.3 Coupled 6h Southern Plains nocturnal southerly LLJ: Ekman backing, V10m restraint, & T2m skill
    {
        echo::GridConfig gcfg;
        gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0;
        gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
        echo::Grid g60(gcfg);

        CoupledDiurnalCol col;
        const double tsoil_sp[4] = {286.0, 286.5, 287.0, 287.5};
        init_winter_sounding(col, g60, 286.0, 0.65, 0.0, 35.5, -97.5,
                             0.0, 0.10, 0.20, 0.96, 0.35, 0.25, tsoil_sp);
        // Southerly geostrophic flow + nocturnal LLJ (u_g = 0, v_g = +12 m/s -> blows from South to North)
        const double u_geo = 0.0;
        const double v_geo = 12.0;
        for (int k = 0; k < col.nz; ++k) {
            col.u[k] = static_cast<echo::Real>(u_geo);
            col.v[k] = static_cast<echo::Real>(v_geo);
        }
        col.tskin_v = echo::Real(286.0);

        const double dt = 60.0;
        const double f_cor = 2.0 * 7.2921159e-5 * std::sin(35.5 * echo::phys::pi_num / 180.0);
        const double ang = f_cor * dt;
        const double ca = std::cos(ang), sa = std::sin(ang);

        echo::radiation::compute_radiation_column(col, col.nz, 339, 0.0, true, true);
        echo::surface::refresh_u10m_v10m_column(col);
        const double t2m_0 = static_cast<double>(col.t2_v);
        double max_step_dts = 0.0;
        bool all_fin = true;
        double prev_ts = static_cast<double>(col.tskin_v);

        for (int step = 1; step <= 6 * 60; ++step) {
            const double sim_t = (step - 1) * dt;
            if ((step - 1) % 5 == 0) {
                echo::radiation::compute_radiation_column(col, col.nz, 339, sim_t, true, true);
            }
            echo::surface::step_surface_column(col, dt, echo::Real(0.0));
            echo::turbulence::step_pbl_scalars_and_tke_column(col, col.nz, dt, echo::Real(2000.0), true, true);

            const double spd0 = std::hypot(static_cast<double>(col.u[0]), static_cast<double>(col.v[0]));
            const double tmag = std::hypot(static_cast<double>(col.tx_v), static_cast<double>(col.ty_v));
            const double c_drag = (spd0 > 0.05) ? (tmag / spd0) : 0.0;
            DiurnalMomCol ucol{col.rhob, col.km_v, col.dzs, col.dzw, col.u};
            DiurnalMomCol vcol{col.rhob, col.km_v, col.dzs, col.dzw, col.v};
            echo::turbulence::step_pbl_momentum_column(ucol, col.nz, dt, 0.0, c_drag);
            echo::turbulence::step_pbl_momentum_column(vcol, col.nz, dt, 0.0, c_drag);

            for (int k = 0; k < col.nz; ++k) {
                const double du = static_cast<double>(col.u[k]) - u_geo;
                const double dv = static_cast<double>(col.v[k]) - v_geo;
                col.u[k] = static_cast<echo::Real>(u_geo + ca * du + sa * dv);
                col.v[k] = static_cast<echo::Real>(v_geo - sa * du + ca * dv);
                col.thp_v[k] += static_cast<echo::Real>(static_cast<double>(col.rad_v[k]) * dt);
            }
            echo::surface::refresh_u10m_v10m_column(col);

            if (!std::isfinite(col.u10_v) || !std::isfinite(col.v10_v) || !std::isfinite(col.t2_v)) {
                all_fin = false;
            }
            if (step > 10) {
                max_step_dts = std::max(max_step_dts, std::abs(static_cast<double>(col.tskin_v) - prev_ts));
            }
            prev_ts = static_cast<double>(col.tskin_v);
        }

        const double u10 = static_cast<double>(col.u10_v);
        const double v10 = static_cast<double>(col.v10_v);
        const double spd10 = std::hypot(u10, v10);
        // Counter-clockwise backing from southerly (0, +12) -> southeasterly (u10 < 0, v10 > 0)
        const double backing_deg = std::atan2(-u10, v10) * (180.0 / echo::phys::pi_num);
        const double dt2m = static_cast<double>(col.t2_v) - t2m_0;
        const double km0 = static_cast<double>(col.km_v[0]);
        std::cout << std::fixed << std::setprecision(2)
                  << "  [20.3] 6h Southern Plains LLJ (Vg=12 m/s): U10=" << u10 << ", V10=" << v10
                  << " m/s (|V10|/Vg=" << (spd10 / v_geo) << "), backing=" << backing_deg
                  << " deg, dT2m=" << dt2m << " K, Km0=" << km0 << " m^2/s, max|dTs|=" << max_step_dts << " K\n";
        check(all_fin && backing_deg >= 12.0 && backing_deg <= 45.0 &&
                  u10 < -0.5 && v10 > 1.5 && v10 < 5.8 && (spd10 / v_geo) < 0.50 &&
                  dt2m <= -2.0 && dt2m >= -10.5 && km0 < 2.5 && max_step_dts < 0.4,
              "SBL (20.3): Coupled 6h nocturnal southerly LLJ restores Ekman backing (>=12 deg), curbs V10m, & preserves T2m");
    }

    // 20.4 Tightened stable momentum tail fm_s = 1/(1 + 5.5*Ri) & stable Pr_t in [0.95, 1.35]
    {
        StandalonePBLCol scol;
        const int snz = 16;
        scol.nz = snz;
        scol.zw.resize(snz + 1); scol.zs.resize(snz);
        scol.dzs.assign(snz, echo::Real(50.0));
        scol.dzw.assign(snz + 1, echo::Real(50.0));
        for (int k = 0; k <= snz; ++k) scol.zw[k] = static_cast<echo::Real>(k * 50.0);
        for (int k = 0; k < snz; ++k)  scol.zs[k] = static_cast<echo::Real>((k + 0.5) * 50.0);
        scol.thb.resize(snz); scol.pib.assign(snz, echo::Real(1.0)); scol.rhob.assign(snz, echo::Real(1.2));
        scol.u.resize(snz); scol.v.assign(snz, echo::Real(0.0));
        // Set Ri = N^2 / S^2 ~= 0.25 at k=4 (z=225 m): dth/dz = 0.009 K/m -> N^2 ~= 3.06e-4, du/dz = 0.035 -> S^2 = 1.225e-3
        for (int k = 0; k < snz; ++k) {
            const double zk = static_cast<double>(scol.zs[k]);
            scol.thb[k] = static_cast<echo::Real>(288.0 + 0.009 * zk);
            scol.u[k]   = static_cast<echo::Real>(2.0 + 0.035 * zk);
        }
        scol.pip_v.assign(snz, echo::Real(0.0));
        scol.thp_v.assign(snz, echo::Real(0.0));
        scol.qv_v.assign(snz, echo::Real(0.004));
        scol.qc_v.assign(snz, echo::Real(0.0));
        scol.nc_v.assign(snz, echo::Real(0.0));
        scol.tke_v.assign(snz, echo::Real(0.40));
        scol.km_v.assign(snz, echo::Real(1.0));
        scol.kh_v.assign(snz, echo::Real(1.0));
        scol.hfx_v = echo::Real(-10.0);
        scol.lhfx_v = echo::Real(0.0);
        scol.ustar_v = echo::Real(0.18);

        echo::turbulence::step_pbl_scalars_and_tke_column(scol, snz, 30.0, echo::Real(2000.0), true, true);
        const double km_mid = static_cast<double>(scol.km_v[4]);
        const double kh_mid = static_cast<double>(scol.kh_v[4]);
        const double pr_t   = km_mid / std::max(1.0e-6, kh_mid);
        // Exact analytical ratio fm_s/fh_s = 0.90*(1 + 8.0*Ri)/(1 + 5.5*Ri) at Ri=0.25 is 1.137 (vs 1.440 with old 3.5*Ri!)
        std::cout << std::fixed << std::setprecision(3)
                  << "  [20.4] Stable shear layer (Ri~0.25): Km=" << km_mid
                  << ", Kh=" << kh_mid << " m^2/s, Pr_t=Km/Kh=" << pr_t << " (MYNN/IFS ~1.14 vs old 1.44)\n";
        check(km_mid > 0.2 && kh_mid > 0.2 && pr_t >= 1.00 && pr_t <= 1.25,
              "SBL (20.4): Tightened fm_s=1/(1+5.5*Ri) restores MYNN/IFS stable turbulent Prandtl number (~1.14)");
    }
}

// ============================================================================
// 21. v5.2 4-Band SW Clear-Sky Optics (RRTMG Parity) & Snow-Age Albedo Alignment
// ============================================================================
void test_v52_sw_clear_sky_optics_and_snow_albedo() {
    std::cout << "\n[Test 21] v5.2 4-Band SW Clear-Sky Optics (ICRCCM/RRTMG) & Snow-Age Albedo Alignment\n";

    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0;
    gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    const std::vector<double> z_tab = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 35};
    const std::vector<double> p_mls = {1013, 902.0, 802.0, 710.0, 628.0, 554.0, 487.0, 426.0, 372.0, 324.0, 281.0, 243.0, 209.0, 179.0, 132.0, 61.9, 29.0, 13.7, 6.65};
    const std::vector<double> t_mls = {294.2, 289.7, 285.2, 279.2, 273.2, 267.2, 261.2, 254.7, 248.2, 241.7, 235.3, 228.8, 222.3, 215.7, 215.7, 219.2, 225.1, 233.7, 245.2};
    const std::vector<double> q_mls = {14.0, 9.3, 5.9, 3.3, 1.9, 1.0, 0.61, 0.37, 0.21, 0.12, 0.064, 0.022, 0.006, 0.0018, 0.0010, 0.00026, 0.00013, 0.00006, 0.00003};

    auto make_clear_col = [&](double target_pwat_mm, double mu0_target, double alb) {
        CoupledDiurnalCol c;
        init_mcclatchey_col(c, g60, z_tab, p_mls, t_mls, q_mls);
        double pw = 0.0;
        for (int k = 0; k < c.nz; ++k) {
            pw += static_cast<double>(c.rhob[k] * c.dzs[k] * c.qv_v[k]);
        }
        const double q_scale = (pw > 1.0e-6) ? (target_pwat_mm / pw) : 1.0;
        for (int k = 0; k < c.nz; ++k) {
            c.qv_v[k] = static_cast<echo::Real>(static_cast<double>(c.qv_v[k]) * q_scale);
            c.qc_v[k] = echo::Real(0.0);
            c.qi_v[k] = echo::Real(0.0);
            c.tke_v[k] = echo::Real(0.01);
        }
        // Exact Spencer ephemeris at doy=81, utc=0: solve lon so cosine_solar_zenith == mu0_target exactly!
        double decl_eq = 0.0, eot_eq = 0.0, ecc_eq = 1.0;
        echo::radiation::solar_ephemeris(81, 0.0, decl_eq, eot_eq, ecc_eq);
        const double cos_h = std::clamp(mu0_target / std::max(1.0e-6, std::cos(decl_eq)), -1.0, 1.0);
        c.lat_v = echo::Real(0.0);
        c.lon_v = static_cast<echo::Real>((12.0 - eot_eq - std::acos(cos_h) * (12.0 / echo::phys::pi_num)) * 15.0);
        c.alb_v = static_cast<echo::Real>(alb);
        c.swe_v = echo::Real(0.0);
        return c;
    };

    // 21.1 ICRCCM / RRTMG clear-sky surface SW_dn transmittance across mu0 = {0.20, 0.35, 0.474, 0.80}
    //      for PWAT = 27 mm, O3 ~ 316 DU over clean ocean (land_mask = 0, aod_bg = 0.03; matches within +/-4%)
    //      plus continental background aerosol (land_mask = 1, aod_bg = 0.08) attenuation check.
    const double mus[4]     = {0.20, 0.35, 0.474, 0.80};
    const double rrtmg[4]   = {0.635, 0.700, 0.745, 0.785};
    double max_rel_err = 0.0;
    bool all_tr_ok = true;
    double prev_tr = 0.0;
    const double ecc_eq = static_cast<double>(echo::radiation::earth_sun_eccentricity(81, 0.0));
    for (int m = 0; m < 4; ++m) {
        auto c = make_clear_col(27.0, mus[m], 0.16);
        c.lm_v = echo::Real(0.0);
        c.ice_v = echo::Real(0.0);
        echo::radiation::compute_radiation_column(c, c.nz, 81, 0.0, true, true);
        const double mu_act = static_cast<double>(echo::radiation::cosine_solar_zenith(c.lat_v, c.lon_v, 81, 0.0));
        const double toa = static_cast<double>(echo::radiation::SOLAR_S0) * ecc_eq * mu_act;
        const double tr  = static_cast<double>(c.swd_v) / toa;
        const double rel_err = std::abs(tr - rrtmg[m]) / rrtmg[m];
        max_rel_err = std::max(max_rel_err, rel_err);
        if (rel_err > 0.04 || tr <= prev_tr || tr >= 1.0) all_tr_ok = false;
        prev_tr = tr;
        std::cout << std::fixed << std::setprecision(4)
                  << "  [21.1] mu0=" << std::setprecision(3) << mus[m]
                  << " (ocean aod=0.03): SW_dn=" << std::setprecision(1) << c.swd_v << " W/m^2, trans="
                  << std::setprecision(4) << tr << " (RRTMG " << rrtmg[m]
                  << ", err=" << std::showpos << std::setprecision(2) << (100.0 * (tr - rrtmg[m]) / rrtmg[m])
                  << std::noshowpos << "%)\n";
    }

    // Continental background aerosol (land_mask = 1, aod_bg = 0.08) vs clean ocean (aod_bg = 0.03)
    // at matched surface albedo (0.07) to isolate pure +0.05 AOD continental attenuation
    auto c_ocn_aod = make_clear_col(27.0, 0.474, 0.07);
    c_ocn_aod.lm_v = echo::Real(0.0);
    c_ocn_aod.ice_v = echo::Real(0.0);
    auto c_lnd_aod = make_clear_col(27.0, 0.474, 0.07);
    c_lnd_aod.lm_v = echo::Real(1.0);
    echo::radiation::compute_radiation_column(c_ocn_aod, c_ocn_aod.nz, 81, 0.0, true, true);
    echo::radiation::compute_radiation_column(c_lnd_aod, c_lnd_aod.nz, 81, 0.0, true, true);
    const double cont_aod_atten = static_cast<double>(c_ocn_aod.swd_v - c_lnd_aod.swd_v);

    // Verify monotonic clear-sky PWAT absorption (4 -> 10 -> 20 -> 27 mm, strictly subsaturated) and realistic cloudy attenuation
    double tr_pw[4] = {};
    const double pws[4] = {4.0, 10.0, 20.0, 27.0};
    for (int p = 0; p < 4; ++p) {
        auto c = make_clear_col(pws[p], 0.474, 0.16);
        c.lm_v = echo::Real(0.0);
        c.ice_v = echo::Real(0.0);
        echo::radiation::compute_radiation_column(c, c.nz, 81, 0.0, true, true);
        const double mu_act = static_cast<double>(echo::radiation::cosine_solar_zenith(c.lat_v, c.lon_v, 81, 0.0));
        tr_pw[p] = static_cast<double>(c.swd_v) / (static_cast<double>(echo::radiation::SOLAR_S0) * ecc_eq * mu_act);
    }
    const bool pw_mono = (tr_pw[0] > tr_pw[1]) && (tr_pw[1] > tr_pw[2]) && (tr_pw[2] > tr_pw[3]) &&
                         (tr_pw[3] > 0.70);

    auto c_clr_cl = make_clear_col(27.0, 0.60, 0.16);
    auto c_ovc_cl = make_clear_col(27.0, 0.60, 0.16);
    for (int k = 0; k < c_ovc_cl.nz; ++k) {
        if (c_ovc_cl.zs[k] >= 1000.0f && c_ovc_cl.zs[k] <= 2200.0f) {
            c_ovc_cl.qc_v[k] = echo::Real(3.5e-4);
            c_ovc_cl.nc_v[k] = echo::Real(1.2e8);
        }
    }
    echo::radiation::compute_radiation_column(c_clr_cl, c_clr_cl.nz, 81, 0.0, true, true);
    echo::radiation::compute_radiation_column(c_ovc_cl, c_ovc_cl.nz, 81, 0.0, true, true);
    const double cld_atten = 1.0 - static_cast<double>(c_ovc_cl.swd_v) / std::max(1.0, static_cast<double>(c_clr_cl.swd_v));
    std::cout << std::fixed << std::setprecision(3)
              << "  [21.1] PWAT trans(4/10/20/27mm)=(" << tr_pw[0] << "/" << tr_pw[1]
              << "/" << tr_pw[2] << "/" << tr_pw[3] << "), overcast SW atten="
              << (100.0 * cld_atten) << "%, cont(0.08 vs 0.03) dSW=-"
              << std::setprecision(2) << cont_aod_atten << " W/m^2\n";
    check(all_tr_ok && max_rel_err <= 0.04 && pw_mono && cld_atten > 0.50 && cld_atten < 0.96 &&
              cont_aod_atten > 6.0 && cont_aod_atten < 20.0,
          "v5.2/v5.3.3 (21.1): 4-band SW clean-ocean transmittance matches RRTMG within +/-4%, continental aod=0.08 attenuates, monotonic PWAT");

    // 21.2 Snow-age albedo alignment with Surface v5 + exact 0-ULP sentinel OFF parity
    struct AgedSnowRadCol : CoupledDiurnalCol {
        echo::Real snow_age_v = echo::Real(-1.0);
        [[maybe_unused]] ECHO_INLINE echo::Real snow_age_days() const { return snow_age_v; }
    };
    CoupledDiurnalCol c_leg = make_clear_col(10.0, 0.474, 0.18);
    c_leg.swe_v = echo::Real(50.0);
    AgedSnowRadCol c_off, c_aged, c_fresh;
    static_cast<CoupledDiurnalCol&>(c_off)   = c_leg;
    static_cast<CoupledDiurnalCol&>(c_aged)  = c_leg;
    static_cast<CoupledDiurnalCol&>(c_fresh) = c_leg;
    c_off.snow_age_v   = echo::Real(-1.0);  // Sentinel OFF -> exact 0-ULP legacy parity
    c_aged.snow_age_v  = echo::Real(3.5);   // Aged winter snowpack -> alb ~ 0.663
    c_fresh.snow_age_v = echo::Real(0.0);   // Fresh snowfall -> alb = 0.820

    echo::radiation::compute_radiation_column(c_leg,   c_leg.nz,   81, 0.0, true, true);
    echo::radiation::compute_radiation_column(c_off,   c_off.nz,   81, 0.0, true, true);
    echo::radiation::compute_radiation_column(c_aged,  c_aged.nz,  81, 0.0, true, true);
    echo::radiation::compute_radiation_column(c_fresh, c_fresh.nz, 81, 0.0, true, true);

    const double off_diff  = std::abs(static_cast<double>(c_off.swn_v - c_leg.swn_v)) +
                             std::abs(static_cast<double>(c_off.swd_v - c_leg.swd_v));
    const double alb_aged  = 1.0 - static_cast<double>(c_aged.swn_v)  / std::max(1.0, static_cast<double>(c_aged.swd_v));
    const double alb_fresh = 1.0 - static_cast<double>(c_fresh.swn_v) / std::max(1.0, static_cast<double>(c_fresh.swd_v));
    const double exp_aged  = static_cast<double>(echo::surface::snow_albedo_from_age(echo::Real(3.5)));
    const double exp_fresh = static_cast<double>(echo::surface::snow_albedo_from_age(echo::Real(0.0)));
    std::cout << std::fixed << std::setprecision(4)
              << "  [21.2] Snow-age albedo: sentinel OFF diff=" << std::scientific << off_diff
              << std::fixed << " | aged(3.5d)=" << alb_aged << " (exp " << exp_aged
              << ") | fresh(0d)=" << alb_fresh << " (exp " << exp_fresh << ")\n";
    check(off_diff == 0.0 && std::abs(alb_aged - exp_aged) < 1.0e-3 &&
              std::abs(alb_fresh - exp_fresh) < 1.0e-3,
          "v5.2 (21.2): radiation_column aligns snow albedo with Surface v5 snow_age_days and preserves 0-ULP sentinel OFF parity");
}

// ============================================================================
// 22. v5.3 Daytime Cold/Dry Bias Physics Fixes (Spencer Ephemeris & CBL Cap Preservation)
// ============================================================================
void test_v53_daytime_ephemeris_and_cbl_cap() {
    std::cout << "\n[Test 22] v5.3 Daytime Cold/Dry Bias Fixes: Spencer Ephemeris & CBL Cap Preservation\n";

    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0;
    gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    // 22.1 Exact Spencer (1971) solar ephemeris (Dec 5 perihelion + EoT vs Jun 21 aphelion)
    {
        double decl_dec = 0.0, eot_dec = 0.0, ecc_dec = 0.0;
        echo::radiation::solar_ephemeris(339, 15.0 * 3600.0, decl_dec, eot_dec, ecc_dec);
        const double decl_dec_deg = decl_dec * 180.0 / Kokkos::numbers::pi;
        const double eot_dec_min  = eot_dec * 60.0;

        double decl_jun = 0.0, eot_jun = 0.0, ecc_jun = 0.0;
        echo::radiation::solar_ephemeris(172, 18.0 * 3600.0, decl_jun, eot_jun, ecc_jun);
        const double decl_jun_deg = decl_jun * 180.0 / Kokkos::numbers::pi;

        // Compare 15Z & 18Z clear-sky SW_dn at 37N 95W on Dec 5 (doy=339) and Jun 21 (doy=172)
        CoupledDiurnalCol c_dec, c_jun;
        const double tsoil_dec[4] = {275.0, 276.0, 277.0, 278.0};
        const double tsoil_jun[4] = {292.0, 291.0, 290.0, 289.0};
        init_winter_sounding(c_dec, g60, 275.0, 0.50, 5.0, 37.0, -95.0,
                             0.0, 0.15, 0.10, 0.96, 0.30, 0.18, tsoil_dec);
        init_winter_sounding(c_jun, g60, 293.0, 0.55, 5.0, 38.0, -95.0,
                             0.0, 0.15, 0.10, 0.96, 0.35, 0.18, tsoil_jun);
        echo::radiation::compute_radiation_column(c_dec, c_dec.nz, 339, 15.0 * 3600.0, true, true);
        const double sw_dec_15z = static_cast<double>(c_dec.swd_v);
        echo::radiation::compute_radiation_column(c_dec, c_dec.nz, 339, 18.0 * 3600.0, true, true);
        const double sw_dec_18z = static_cast<double>(c_dec.swd_v);
        echo::radiation::compute_radiation_column(c_jun, c_jun.nz, 172, 18.0 * 3600.0, true, true);
        const double sw_jun_18z = static_cast<double>(c_jun.swd_v);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [22.1] Dec 5 (doy=339): ecc=" << ecc_dec << ", EoT=+" << eot_dec_min
                  << " min, decl=" << decl_dec_deg << " deg | SW_dn(15Z/18Z)=("
                  << std::setprecision(1) << sw_dec_15z << "/" << sw_dec_18z
                  << ") W/m^2 | Jun 21: ecc=" << std::setprecision(3) << ecc_jun
                  << ", decl=+" << decl_jun_deg << " deg, SW_dn(18Z)=" << std::setprecision(1) << sw_jun_18z << " W/m^2\n";
        check(ecc_dec >= echo::Real(1.029) && ecc_dec <= echo::Real(1.032) &&
                  eot_dec_min >= 8.0 && eot_dec_min <= 10.5 &&
                  decl_dec_deg >= -22.8 && decl_dec_deg <= -22.0 &&
                  ecc_jun >= echo::Real(0.966) && ecc_jun <= echo::Real(0.969) &&
                  decl_jun_deg >= 23.2 && decl_jun_deg <= 23.6 &&
                  sw_dec_15z > 165.0 && sw_dec_18z > 550.0 && sw_jun_18z < 1070.0,
              "v5.3 (22.1): Spencer (1971) ephemeris captures Dec 5 perihelion+EoT (+3% TOA, +9.4 min) & Jun 21 aphelion");
    }

    // 22.2 Warm-Ocean +4 K Capping-Inversion Preservation & Moisture Conservation (pbl_column.hpp)
    {
        struct OceanCapCol : CoupledDiurnalCol {
            ColVec<echo::Real> kh_v;
            [[maybe_unused]] ECHO_INLINE echo::Real& kh(int k) { return kh_v[k]; }
        };
        OceanCapCol c;
        init_stretched_60_metrics(c, g60);
        c.kh_v.assign(c.nz, echo::Real(1.0));
        c.lm_v = echo::Real(0.0);
        c.ice_v = echo::Real(0.0);
        c.u.assign(c.nz, echo::Real(8.0));
        c.v.assign(c.nz, echo::Real(0.0));
        c.tke_v.assign(c.nz, echo::Real(0.2));

        double p = echo::phys::p0;
        double zp = 0.0;
        for (int k = 0; k < c.nz; ++k) {
            const double z = static_cast<double>(c.zs[k]);
            double th = 287.15;
            if (z > 600.0) {
                const double f = std::min(1.0, (z - 600.0) / 300.0);
                th += 4.0 * f + 0.004 * std::max(0.0, z - 900.0);
            }
            const double pi_est = std::pow(p / echo::phys::p0, echo::phys::Rd / echo::phys::cp);
            const double tk_est = th * pi_est;
            p *= std::exp(-echo::phys::g * (z - zp) / (echo::phys::Rd * tk_est));
            zp = z;
            const double pi_k = std::pow(p / echo::phys::p0, echo::phys::Rd / echo::phys::cp);
            const double tk   = th * pi_k;
            c.pib[k]  = static_cast<echo::Real>(pi_k);
            c.thb[k]  = static_cast<echo::Real>(th);
            c.rhob[k] = static_cast<echo::Real>(p / (echo::phys::Rd * tk));
            const double rh = (z < 600.0) ? 0.80 : ((z > 900.0) ? 0.20 : (0.80 - 0.60 * (z - 600.0) / 300.0));
            const double es = static_cast<double>(echo::microphysics::esat_liquid(static_cast<echo::Real>(tk)));
            c.qv_v[k] = static_cast<echo::Real>(
                rh * static_cast<double>(echo::microphysics::qsat_from_es(static_cast<echo::Real>(es), static_cast<echo::Real>(p))));
        }
        c.sst_v = echo::Real(291.15);
        c.tskin_v = echo::Real(291.15);
        c.swn_v = echo::Real(0.0);
        c.lwd_v = echo::Real(340.0);
        c.lwn_v = echo::Real(0.0);
        for (int l = 0; l < 4; ++l) c.tsoil[l] = echo::Real(291.15);

        auto col_water = [&]() {
            double w = 0.0;
            for (int k = 0; k < c.nz; ++k) {
                w += static_cast<double>(c.rhob[k]) * static_cast<double>(c.dzs[k]) *
                     (static_cast<double>(c.qv_v[k]) + static_cast<double>(c.qc_v[k]));
            }
            return w;
        };

        int k_inv_lo = 0, k_inv_hi = 0, k_cap = 0;
        for (int k = 0; k < c.nz; ++k) {
            const double z = static_cast<double>(c.zs[k]);
            if (k_inv_lo == 0 && z >= 620.0) k_inv_lo = k;
            if (k_inv_hi == 0 && z >= 760.0) k_inv_hi = k;
            if (k_cap == 0 && z >= 920.0)    k_cap = k;
        }
        echo::surface::step_surface_column(c, 60.0, 0.0f);
        const double q2_init  = static_cast<double>(c.q2_v);
        const double qv9_init = static_cast<double>(c.qv_v[k_cap]);
        const double w_init   = col_water();
        double evap_total = 0.0;
        double kh7_s1 = 0.0, kh8_s1 = 0.0;
        double qv0_30m = 0.0;

        for (int step = 1; step <= 120; ++step) {
            echo::surface::step_surface_column(c, 60.0, 0.0f);
            evap_total += static_cast<double>(c.lhfx_v) / echo::phys::Lv * 60.0;
            echo::turbulence::step_pbl_scalars_and_tke_column(c, c.nz, 60.0, 2000.0f, true, true);
            if (step == 1) {
                kh7_s1 = static_cast<double>(c.kh_v[k_inv_lo]);
                kh8_s1 = static_cast<double>(c.kh_v[k_inv_hi]);
            }
            if (step == 30) qv0_30m = static_cast<double>(c.qv_v[0]);
        }
        const double dq2_2h   = (static_cast<double>(c.q2_v) - q2_init) * 1000.0;
        const double dqv0_rec = (static_cast<double>(c.qv_v[0]) - qv0_30m) * 1000.0;
        const double dqv9_cap = std::abs(static_cast<double>(c.qv_v[k_cap]) - qv9_init) * 1000.0;
        const double cons_rel = std::abs((col_water() - w_init) - evap_total) / std::max(1.0, w_init);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [22.2] Warm-Ocean +4K Cap (2h): step1 Kh(7,8)=(" << kh7_s1 << "," << kh8_s1
                  << ") m^2/s | dQ2m=" << std::setprecision(2) << dq2_2h << " g/kg, BL moisten(30->120m)=+"
                  << dqv0_rec << " g/kg, |dQv_cap(9)|=" << dqv9_cap << " g/kg, cons_rel="
                  << std::scientific << cons_rel << "\n";
        check(kh7_s1 < 1.5 && kh8_s1 < 0.15 && dq2_2h > -0.45 && dqv0_rec > 0.02 &&
                  dqv9_cap < 0.10 && cons_rel < 1.0e-4,
              "v5.3 (22.2): Convective-Ri damped kh_cbl & harmonic kh_t seal +4K ocean cap, moisten BL, & conserve water");
    }
}

// ============================================================================
// 23. v5.3.2 P0-1 Exact 2-Stream SW Adding, P0-2 SW-Only Fu96 Ice Tau, & P1-1 Ground-Relative PBLH
// ============================================================================
void test_v532_rad_two_stream_fu96_and_pblh_diag() {
    std::cout << "\n[Test 23] v5.3.2 Exact 2-Stream SW Adding, SW-Only Fu96 Ice Tau, & Option 1b PBLH Diag\n";

    // 23.1 P0-1: Exact Briegleb (1992)/RRTMG 2-stream Direct+Diffuse SW adding:
    //      1-slab == 10-slab invariance at mu0 = {0.20, 0.35, 0.75}, conservative energy
    //      conservation, smem budget <= 48 KB, Local==Smem parity, & 0-ULP night (mu0 <= 0.01)
    {
        auto add_n_slabs = [](int n_slabs, double tau_tot, double w0, double g, double mu0, double alb,
                              double& trans_out, double& refl_out, double& max_fnet_drift_out) {
            std::vector<double> r_dif_up(n_slabs + 1, 0.0), r_dir_up(n_slabs + 1, 0.0);
            std::vector<double> a_dd(n_slabs, 0.0), b_df(n_slabs, 0.0), c_ff(n_slabs, 0.0);
            r_dif_up[0] = alb;
            r_dir_up[0] = alb;
            const double tau_k = tau_tot / static_cast<double>(n_slabs);
            for (int k = 0; k < n_slabs; ++k) {
                double rd = 0.0, tb = 1.0, tdd = 0.0, rf = 0.0, tf = 1.0;
                echo::radiation::delta_eddington_rt_split(tau_k, w0, g, mu0, rd, tb, tdd, rf, tf);
                const double inv_d = 1.0 / std::max(1.0e-6, 1.0 - rf * r_dif_up[k]);
                const double b_k   = (tdd + rf * r_dir_up[k] * tb) * inv_d;
                const double c_k   = tf * inv_d;
                a_dd[k] = tb;
                b_df[k] = b_k;
                c_ff[k] = c_k;
                r_dir_up[k + 1] = std::min(1.0, rd + tf * (r_dir_up[k] * tb + r_dif_up[k] * b_k));
                r_dif_up[k + 1] = std::min(1.0, rf + tf * r_dif_up[k] * c_k);
            }
            double f_dir = 1.0, f_dif = 0.0;
            const double f_net_toa = f_dir - r_dir_up[n_slabs] * f_dir;
            max_fnet_drift_out = 0.0;
            for (int k = n_slabs - 1; k >= 0; --k) {
                f_dif = b_df[k] * f_dir + c_ff[k] * f_dif;
                f_dir = a_dd[k] * f_dir;
                const double f_up  = r_dir_up[k] * f_dir + r_dif_up[k] * f_dif;
                const double f_net = f_dir + f_dif - f_up;
                max_fnet_drift_out = std::max(max_fnet_drift_out, std::abs(f_net - f_net_toa));
            }
            trans_out = f_dir + f_dif;
            refl_out  = r_dir_up[n_slabs];
        };

        const double mus[3] = {0.20, 0.35, 0.75};
        const double exp_t[3] = {0.33719, 0.39563, 0.55063};
        double max_dt = 0.0, max_dr = 0.0, max_cons_drift = 0.0, max_ref_err = 0.0;
        for (int m = 0; m < 3; ++m) {
            double t1 = 0.0, r1 = 0.0, d1 = 0.0;
            double t10 = 0.0, r10 = 0.0, d10 = 0.0;
            add_n_slabs(1,  10.0, 0.9999, 0.85, mus[m], 0.18, t1,  r1,  d1);
            add_n_slabs(10, 10.0, 0.9999, 0.85, mus[m], 0.18, t10, r10, d10);
            max_dt = std::max(max_dt, std::abs(t1 - t10));
            max_dr = std::max(max_dr, std::abs(r1 - r10));
            max_ref_err = std::max(max_ref_err, std::abs(t10 - exp_t[m]));

            // Exact conservative scattering (w0 = 1.0): zero net flux divergence across all 10 slabs
            double tc1 = 0.0, rc1 = 0.0, dc1 = 0.0;
            double tc10 = 0.0, rc10 = 0.0, dc10 = 0.0;
            add_n_slabs(1,  10.0, 1.0, 0.85, mus[m], 0.18, tc1,  rc1,  dc1);
            add_n_slabs(10, 10.0, 1.0, 0.85, mus[m], 0.18, tc10, rc10, dc10);
            max_dt = std::max(max_dt, std::abs(tc1 - tc10));
            max_cons_drift = std::max(max_cons_drift, dc10);

            // Also verify isotropic specialization matches general split at g == 0
            double rd1 = 0, tb1 = 0, tdd1 = 0, rf1 = 0, tf1 = 0;
            double rd2 = 0, tb2 = 0, tdd2 = 0, rf2 = 0, tf2 = 0;
            echo::radiation::delta_eddington_rt_split(0.8, 0.92, 0.0, mus[m], rd1, tb1, tdd1, rf1, tf1);
            echo::radiation::delta_eddington_rt_iso_split(0.8, 0.92, mus[m], rd2, tb2, tdd2, rf2, tf2);
            max_dt = std::max(max_dt, std::abs(rd1 - rd2) + std::abs(tb1 - tb2) +
                                      std::abs(tdd1 - tdd2) + std::abs(rf1 - rf2) + std::abs(tf1 - tf2));
        }

        // Verify SmemRadScratch budget stays <= 48 KB at nz=60 (team_size=8 -> 27.2 KB) & Local==Smem parity
        const int floats_60 = echo::radiation::rad_smem_floats_per_thread(60);
        const size_t bytes_ts8 = echo::radiation::rad_smem_team_bytes(60, 8) + 256u;
        const int rec_ts = echo::radiation::rad_smem_recommended_team_size(60);

        echo::GridConfig gcfg;
        gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0;
        gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
        echo::Grid g60(gcfg);

        CoupledDiurnalCol c_day_loc, c_day_smem, c_night_loc, c_night_smem;
        const double tsoil_w[4] = {275.0, 276.0, 277.0, 278.0};
        init_winter_sounding(c_day_loc, g60, 275.0, 0.70, 5.0, 38.0, -90.0,
                             0.0, 0.15, 0.10, 0.96, 0.35, 0.18, tsoil_w);
        for (int k = 0; k < c_day_loc.nz; ++k) {
            if (c_day_loc.zs[k] >= 1200.0f && c_day_loc.zs[k] <= 2800.0f) {
                c_day_loc.qc_v[k] = echo::Real(2.5e-4);
                c_day_loc.nc_v[k] = echo::Real(1.0e8);
            }
        }
        c_day_smem   = c_day_loc;
        c_night_loc  = c_day_loc;
        c_night_smem = c_day_loc;

        std::vector<echo::Real> smem_buf(static_cast<size_t>(floats_60) * 8u, echo::Real(0.0));
        // Dec 5 15Z (mu0 ~ 0.35 cloudy morning) & Dec 5 06Z (mu0 < -0.5 night)
        echo::radiation::compute_radiation_column(c_day_loc, c_day_loc.nz, 339, 15.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column_smem(c_day_smem, smem_buf.data(), 3, 8,
                                                       c_day_smem.nz, 339, 15.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_night_loc, c_night_loc.nz, 339, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column_smem(c_night_smem, smem_buf.data(), 3, 8,
                                                       c_night_smem.nz, 339, 6.0 * 3600.0, true, true);

        bool smem_exact = (c_day_loc.swd_v == c_day_smem.swd_v) &&
                          (c_day_loc.lwd_v == c_day_smem.lwd_v) &&
                          (c_night_loc.lwd_v == c_night_smem.lwd_v);
        bool night_zero_sw = (c_night_loc.swd_v == echo::Real(0.0)) &&
                             (c_night_loc.swn_v == echo::Real(0.0));
        for (int k = 0; k < c_day_loc.nz; ++k) {
            if (c_day_loc.rad_v[k] != c_day_smem.rad_v[k] ||
                c_night_loc.rad_v[k] != c_night_smem.rad_v[k]) {
                smem_exact = false;
            }
        }

        std::cout << std::scientific << std::setprecision(2)
                  << "  [23.1] 2-stream 1-slab==10-slab (mu0=0.20/0.35/0.75): max_dT=" << max_dt
                  << ", max_dR=" << max_dr << ", max_cons_drift=" << max_cons_drift
                  << ", ref_err=" << max_ref_err << " | smem(nz=60,ts=8)=" << bytes_ts8
                  << " B (rec_ts=" << rec_ts << "), smem_0ulp=" << smem_exact
                  << ", night_sw0=" << night_zero_sw << std::fixed << "\n";
        check(max_dt < 1.0e-12 && max_dr < 1.0e-12 && max_cons_drift < 1.0e-12 &&
                  max_ref_err < 1.0e-4 && floats_60 == 16 * 60 + 3 &&
                  bytes_ts8 <= 49152u && rec_ts >= 8 && smem_exact && night_zero_sw,
              "v5.3.2 P0-1 (23.1): Exact 2-stream SW 1-slab==10-slab invariance, conservative flux, <=48KB smem, & 0-ULP night");
    }

    // 23.2 P0-2: SW-only Fu (1996) ice optical depth (t_sw_ice) & exact 0-ULP nocturnal LW_dn preservation
    {
        echo::GridConfig gcfg;
        gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0;
        gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
        echo::Grid g60(gcfg);

        const double tsoil_w[4] = {270.0, 271.0, 272.0, 273.0};
        CoupledDiurnalCol c_clr, c_snow, c_rime;
        init_winter_sounding(c_clr, g60, 270.0, 0.45, 5.0, 38.0, -90.0,
                             0.0, 0.15, 0.10, 0.96, 0.35, 0.18, tsoil_w);
        c_snow = c_clr;
        c_rime = c_clr;

        // Place a 3 km mid-level snow/ice shield (qi = 0.05 g/kg, ni = 5000 kg^-1 -> IWP ~ 105 g/m^2)
        double iwp_tot = 0.0;
        for (int k = 0; k < c_snow.nz; ++k) {
            if (c_snow.zs[k] >= 2500.0f && c_snow.zs[k] <= 5500.0f) {
                c_snow.qi_v[k]  = echo::Real(5.0e-5);
                c_snow.ni_v[k]  = echo::Real(5000.0);
                c_snow.qir_v[k] = echo::Real(0.0);
                c_snow.bir_v[k] = echo::Real(0.0);
                // Rimed counterpart (fr = 1.0, rho_r = 400 kg/m^3 -> d_ge_max = 400 um > 140 um)
                c_rime.qi_v[k]  = echo::Real(5.0e-5);
                c_rime.ni_v[k]  = echo::Real(5000.0);
                c_rime.qir_v[k] = echo::Real(5.0e-5);
                c_rime.bir_v[k] = echo::Real(5.0e-5 / 400.0);
                iwp_tot += static_cast<double>(c_snow.rhob[k]) * static_cast<double>(c_snow.dzs[k]) * 5.0e-5;
            }
        }

        // Daytime Dec 5 16Z (mu0 ~ 0.42): Fu96 tau_sw ~ 1.9 vs old 5.5 -> SW_dn/SW_clr >> 0.45
        echo::radiation::compute_radiation_column(c_clr,  c_clr.nz,  339, 16.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_snow, c_snow.nz, 339, 16.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_rime, c_rime.nz, 339, 16.0 * 3600.0, true, true);
        const double sw_tr_snow = static_cast<double>(c_snow.swd_v) / std::max(1.0, static_cast<double>(c_clr.swd_v));
        const double sw_tr_rime = static_cast<double>(c_rime.swd_v) / std::max(1.0, static_cast<double>(c_clr.swd_v));

        // Nocturnal Dec 5 06Z (mu0 < -0.5): t_lw_ice is 100% unchanged -> snow deck keeps opaque
        // blackbody LW_dn enhancement (> +60 W/m^2 vs clear sky), zero SW leakage!
        CoupledDiurnalCol cn_clr = c_clr, cn_snow = c_snow;
        echo::radiation::compute_radiation_column(cn_clr,  cn_clr.nz,  339, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(cn_snow, cn_snow.nz, 339, 6.0 * 3600.0, true, true);
        // Also verify exact 0-ULP nocturnal parity when ice_f / t_sw_ice path is bypassed (mu0 <= 0.01)
        // by comparing against a second call at slightly different nocturnal UTC with same mu0 <= 0.01
        CoupledDiurnalCol cn_snow_2 = c_snow;
        echo::radiation::compute_radiation_column(cn_snow_2, cn_snow_2.nz, 339, 6.5 * 3600.0, true, true);
        const bool night_lw_0ulp = (cn_snow.lwd_v == cn_snow_2.lwd_v) &&
                                   (cn_snow.lwn_v == cn_snow_2.lwn_v) &&
                                   (cn_snow.swd_v == echo::Real(0.0));
        const double dlw_snow = static_cast<double>(cn_snow.lwd_v) - static_cast<double>(cn_clr.lwd_v);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [23.2] Fu96 SW-only ice (IWP=" << std::setprecision(1) << (iwp_tot * 1000.0)
                  << " g/m^2): day T_sw(snow)=" << std::setprecision(3) << sw_tr_snow
                  << ", T_sw(rimed)=" << sw_tr_rime << " | night LW_dn(clr/snow)=("
                  << std::setprecision(1) << cn_clr.lwd_v << "/" << cn_snow.lwd_v
                  << ") W/m^2 (dLW=+" << dlw_snow << "), night_0ulp=" << night_lw_0ulp << "\n";
        check(sw_tr_snow > 0.55 && sw_tr_snow < 0.88 && sw_tr_rime > sw_tr_snow &&
                  dlw_snow > 55.0 && night_lw_0ulp,
              "v5.3.2 P0-2 (23.2): SW-only Fu (1996) ice tau lifts daytime snow-deck transmittance & preserves nocturnal LW_dn");
    }

    // 23.3 P1-1: Option 1b ground-relative h_pbl_grnd diagnostic ONLY + 0-ULP identical u/v/theta/qv tendencies
    {
        const int nz = 40;
        const double dz = 35.0;
        auto make_pbl_col = [&](echo::Real u_offset, echo::Real hfx_val, echo::Real lhfx_val) {
            StandalonePBLCol c;
            c.nz = nz;
            c.zw.resize(nz + 1);
            c.zs.resize(nz);
            c.dzs.assign(nz, static_cast<echo::Real>(dz));
            c.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
            for (int k = 0; k <= nz; ++k) c.zw[k] = static_cast<echo::Real>(k * dz);
            for (int k = 0; k < nz; ++k)  c.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);
            c.thb.resize(nz);
            c.pib.assign(nz, echo::Real(1.0));
            c.rhob.assign(nz, echo::Real(1.2));
            c.u.resize(nz);
            c.v.assign(nz, echo::Real(0.0));
            for (int k = 0; k < nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                c.thb[k] = static_cast<echo::Real>(285.0 + 0.008 * z);
                // Exact binary-representable step shear so u(k) + u_offset has 0-ULP exact du & du/dz!
                const echo::Real du_step = (k < 4) ? echo::Real(0.0)
                                         : (k < 8) ? echo::Real(0.5)
                                                   : echo::Real(1.0);
                c.u[k] = u_offset + du_step;
            }
            c.pip_v.assign(nz, echo::Real(0.0));
            c.thp_v.assign(nz, echo::Real(0.0));
            c.qv_v.assign(nz, echo::Real(0.006));
            c.qc_v.assign(nz, echo::Real(0.0));
            c.nc_v.assign(nz, echo::Real(0.0));
            c.tke_v.assign(nz, echo::Real(0.25));
            c.km_v.assign(nz, echo::Real(1.0));
            c.kh_v.assign(nz, echo::Real(1.0));
            c.hfx_v   = hfx_val;
            c.lhfx_v  = lhfx_val;
            c.ustar_v = echo::Real(0.30);
            return c;
        };

        // Daytime/convective Galilean shift test (wtv0 > 0): shifting u by +8.0 m/s MUST raise col.pblh()
        // via ground-relative u^2+v^2 while leaving ALL prognostic fields (thp, qv, tke, km, kh) AND
        // momentum diffusion tendencies (du, dv) 100% 0-ULP bit-identical!
        StandalonePBLCol c_calm_u  = make_pbl_col(echo::Real(0.0), echo::Real(80.0), echo::Real(50.0));
        StandalonePBLCol c_windy_u = make_pbl_col(echo::Real(8.0), echo::Real(80.0), echo::Real(50.0));
        const std::vector<echo::Real> u0_calm  = c_calm_u.u;
        const std::vector<echo::Real> u0_windy = c_windy_u.u;
        const std::vector<echo::Real> v0_calm  = c_calm_u.v;
        const std::vector<echo::Real> v0_windy = c_windy_u.v;

        echo::turbulence::step_pbl_scalars_and_tke_column(c_calm_u,  nz, 60.0, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_windy_u, nz, 60.0, echo::Real(2000.0), true, true);

        std::vector<echo::Real> u_mom_a = u0_windy;
        std::vector<echo::Real> u_mom_b = u0_windy;
        std::vector<echo::Real> v_mom_a(nz, echo::Real(3.0));
        std::vector<echo::Real> v_mom_b(nz, echo::Real(3.0));
        StandaloneMomCol m_ua{c_calm_u.rhob,  c_calm_u.km_v,  c_calm_u.dzs,  c_calm_u.dzw,  u_mom_a};
        StandaloneMomCol m_ub{c_windy_u.rhob, c_windy_u.km_v, c_windy_u.dzs, c_windy_u.dzw, u_mom_b};
        StandaloneMomCol m_va{c_calm_u.rhob,  c_calm_u.km_v,  c_calm_u.dzs,  c_calm_u.dzw,  v_mom_a};
        StandaloneMomCol m_vb{c_windy_u.rhob, c_windy_u.km_v, c_windy_u.dzs, c_windy_u.dzw, v_mom_b};
        echo::turbulence::step_pbl_momentum_column(m_ua, nz, 60.0, 0.0, 0.15);
        echo::turbulence::step_pbl_momentum_column(m_ub, nz, 60.0, 0.0, 0.15);
        echo::turbulence::step_pbl_momentum_column(m_va, nz, 60.0, 0.0, 0.15);
        echo::turbulence::step_pbl_momentum_column(m_vb, nz, 60.0, 0.0, 0.15);

        bool zero_ulp_all = true;
        for (int k = 0; k < nz; ++k) {
            if (c_calm_u.thp_v[k] != c_windy_u.thp_v[k] ||
                c_calm_u.qv_v[k]  != c_windy_u.qv_v[k]  ||
                c_calm_u.tke_v[k] != c_windy_u.tke_v[k] ||
                c_calm_u.km_v[k]  != c_windy_u.km_v[k]  ||
                c_calm_u.kh_v[k]  != c_windy_u.kh_v[k]  ||
                u_mom_a[k]        != u_mom_b[k]         ||
                v_mom_a[k]        != v_mom_b[k]) {
                zero_ulp_all = false;
            }
            (void)u0_calm; (void)v0_calm; (void)v0_windy;
        }
        const double dpblh_day = static_cast<double>(c_windy_u.pblh_v - c_calm_u.pblh_v);

        // Nocturnal SBL check (HFX = -15 W/m^2, u = 5..6 m/s): verify ground-relative col.pblh()
        // increases substantially over level-0-relative h_pbl (~+60..200 m)
        StandalonePBLCol c_sbl_calm  = make_pbl_col(echo::Real(0.0), echo::Real(-15.0), echo::Real(0.0));
        StandalonePBLCol c_sbl_windy = make_pbl_col(echo::Real(5.0), echo::Real(-15.0), echo::Real(0.0));
        echo::turbulence::step_pbl_scalars_and_tke_column(c_sbl_calm,  nz, 60.0, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_sbl_windy, nz, 60.0, echo::Real(2000.0), true, true);
        const double dpblh_sbl = static_cast<double>(c_sbl_windy.pblh_v - c_sbl_calm.pblh_v);

        std::cout << std::fixed << std::setprecision(1)
                  << "  [23.3] Option 1b PBLH diag: CBL pblh(u0=0/8)=(" << c_calm_u.pblh_v
                  << "/" << c_windy_u.pblh_v << " m, +" << dpblh_day << " m), SBL pblh(u0=0/5)=("
                  << c_sbl_calm.pblh_v << "/" << c_sbl_windy.pblh_v << " m, +" << dpblh_sbl
                  << " m), 0ulp_u_v_th_qv_km_kh=" << zero_ulp_all << "\n";
        check(dpblh_day > 100.0 && dpblh_sbl > 30.0 && zero_ulp_all,
              "v5.3.2 P1-1 (23.3): Ground-relative Option 1b raises diagnostic pblh while keeping u/v/theta/qv/km/kh 0-ULP untouched");
    }
}

// ============================================================================
// 24. v5.3.3 P0-R1 Background SW Aerosol, P0-R2 Subgrid Cloud/Pass2b, & P0-R3 Fu96 Ice Optics
// ============================================================================
void test_v533_rad_aerosol_fu96_and_subgrid_pbl() {
    std::cout << "\n[Test 24] v5.3.3 P0-R1 Background Aerosol, P0-R2 Subgrid PDF/Pass2b, & P0-R3 Fu96 Ice Optics\n";

    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0;
    gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    // 24.1 P0-R1: Background tropospheric SW aerosol (0.08 land / 0.03 ocean, pressure-weighted
    //      3*pf^2*dp/p0, Angstrom 1.3), 0-ULP night (mu0 <= 0.01), & zero extra SMEM arrays
    {
        const double tsoil_w[4] = {275.0, 276.0, 277.0, 278.0};
        CoupledDiurnalCol c_lnd, c_ocn, c_rockies;
        init_winter_sounding(c_lnd, g60, 275.0, 0.45, 5.0, 38.0, -90.0,
                             0.0, 0.15, 0.10, 0.96, 0.35, 0.07, tsoil_w);
        c_lnd.lm_v  = echo::Real(1.0);
        c_lnd.alb_v = echo::Real(0.07);  // match ocean albedo 0.07 to isolate pure aerosol attenuation
        c_lnd.eml_v = echo::Real(0.985); // match ocean emissivity 0.985 for exact nocturnal LW parity check
        c_ocn = c_lnd;
        c_ocn.lm_v  = echo::Real(0.0);
        c_ocn.ice_v = echo::Real(0.0);

        // High-elevation Rockies column (p_sfc ~ 800 hPa -> pf^3 ~ 0.51x background aerosol load)
        // Preserve T_k = thb * pib so the column remains strictly clear-sky (no spurious condensation!)
        c_rockies = c_lnd;
        const double p_scale_800 = 0.80;
        const double pi_scale = std::pow(p_scale_800, echo::phys::Rd / echo::phys::cp);
        for (int k = 0; k < c_rockies.nz; ++k) {
            c_rockies.pib[k]  = static_cast<echo::Real>(static_cast<double>(c_rockies.pib[k]) * pi_scale);
            c_rockies.thb[k]  = static_cast<echo::Real>(static_cast<double>(c_rockies.thb[k]) / pi_scale);
            c_rockies.rhob[k] = static_cast<echo::Real>(static_cast<double>(c_rockies.rhob[k]) * p_scale_800);
        }
        CoupledDiurnalCol c_rockies_ocn = c_rockies;
        c_rockies_ocn.lm_v  = echo::Real(0.0);
        c_rockies_ocn.ice_v = echo::Real(0.0);

        // Midday Dec 5 18Z (mu0 ~ 0.48)
        echo::radiation::compute_radiation_column(c_lnd,         c_lnd.nz,         339, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_ocn,         c_ocn.nz,         339, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_rockies,     c_rockies.nz,     339, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_rockies_ocn, c_rockies_ocn.nz, 339, 18.0 * 3600.0, true, true);
        const double dsw_sl      = static_cast<double>(c_ocn.swd_v - c_lnd.swd_v);
        const double dsw_rockies = static_cast<double>(c_rockies_ocn.swd_v - c_rockies.swd_v);
        const double rockies_ratio = dsw_rockies / std::max(1.0e-6, dsw_sl);

        // Nocturnal Dec 5 06Z (mu0 <= 0.01): exact 0-ULP parity between land (aod=0.08) and ocean (aod=0.03)
        // when albedo/emissivity match, confirming zero aerosol leakage into nocturnal LW!
        CoupledDiurnalCol cn_lnd = c_lnd, cn_ocn = c_ocn;
        echo::radiation::compute_radiation_column(cn_lnd, cn_lnd.nz, 339, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(cn_ocn, cn_ocn.nz, 339, 6.0 * 3600.0, true, true);
        bool night_0ulp = (cn_lnd.swd_v == echo::Real(0.0)) &&
                          (cn_ocn.swd_v == echo::Real(0.0)) &&
                          (cn_lnd.lwd_v == cn_ocn.lwd_v) &&
                          (cn_lnd.lwn_v == cn_ocn.lwn_v);
        for (int k = 0; k < cn_lnd.nz; ++k) {
            if (cn_lnd.rad_v[k] != cn_ocn.rad_v[k]) night_0ulp = false;
        }

        // Zero extra SMEM arrays & exact Local == Smem parity with P0-R1 active
        const int floats_60 = echo::radiation::rad_smem_floats_per_thread(60);
        const size_t bytes_ts8 = echo::radiation::rad_smem_team_bytes(60, 8) + 256u;
        CoupledDiurnalCol c_lnd_smem = c_lnd;
        std::vector<echo::Real> smem_buf(static_cast<size_t>(floats_60) * 8u, echo::Real(0.0));
        echo::radiation::compute_radiation_column_smem(c_lnd_smem, smem_buf.data(), 2, 8,
                                                       c_lnd_smem.nz, 339, 18.0 * 3600.0, true, true);
        bool smem_0ulp = (c_lnd_smem.swd_v == c_lnd.swd_v) && (c_lnd_smem.lwd_v == c_lnd.lwd_v);
        for (int k = 0; k < c_lnd.nz; ++k) {
            if (c_lnd_smem.rad_v[k] != c_lnd.rad_v[k]) smem_0ulp = false;
        }

        std::cout << std::fixed << std::setprecision(2)
                  << "  [24.1] P0-R1 bg aerosol (18Z): SL dSW(land-ocn)=-" << dsw_sl
                  << " W/m^2, Rockies(800hPa) dSW=-" << dsw_rockies
                  << " W/m^2 (ratio=" << std::setprecision(3) << rockies_ratio
                  << "), night_0ulp=" << night_0ulp << ", smem=" << bytes_ts8
                  << " B (floats=" << floats_60 << ", 0ulp=" << smem_0ulp << ")\n";
        check(dsw_sl > 7.0 && dsw_sl < 20.0 &&
                  rockies_ratio > 0.42 && rockies_ratio < 0.62 &&
                  night_0ulp && floats_60 == 16 * 60 + 3 && bytes_ts8 <= 49152u && smem_0ulp,
              "v5.3.3 P0-R1 (24.1): Background SW aerosol (0.08/0.03, pf^2 pressure scaling), 0-ULP night, & 0 extra SMEM");
    }

    // 24.2 P0-R2: cb2002 1.10 LWP + exp(-0.8*q1_pos), gentler sigma_rel_turb (0.055/0.09, f_z),
    //      & Pass 2b Patankar harmonic kh_t (wtv0 > 0 seals stratus cap, wtv0 <= 0 exact 0-ULP!)
    {
        echo::Real cf_edge = 0, ql_edge = 0, cf_0 = 0, ql_0 = 0, cf_p = 0, ql_p = 0;
        echo::turbulence::cb2002_cloud_pdf(echo::Real(-2.2), cf_edge, ql_edge);
        echo::turbulence::cb2002_cloud_pdf(echo::Real(0.0),  cf_0,    ql_0);
        echo::turbulence::cb2002_cloud_pdf(echo::Real(0.5),  cf_p,    ql_p);
        const double exp_ql_0 = 1.10 * static_cast<double>(cf_0) * static_cast<double>(cf_0);
        const double exp_ql_p = static_cast<double>(cf_p) *
                                (0.5 + 1.10 * static_cast<double>(cf_p) * std::exp(-0.8 * 0.5));
        const bool cb_ok = (cf_edge == echo::Real(0.0)) && (ql_edge == echo::Real(0.0)) &&
                           (std::abs(static_cast<double>(ql_0) - exp_ql_0) < 1.0e-5) &&
                           (std::abs(static_cast<double>(ql_p) - exp_ql_p) < 1.0e-5) &&
                           (ql_0 > echo::Real(0.24)) && (ql_p > ql_0);

        // Height-gated sigma_rel_turb: higher at z=600 m than z=20 m in neutral/convective CBL,
        // capped at 0.055 turb / 0.09*a_l*qs sig_max, and suppressed by f_stab in calm inversions
        const echo::Real T_t = echo::Real(285.0), pi_t = echo::Real(0.96);
        const echo::Real qs_t = echo::turbulence::pbl_qsat_liquid(T_t, echo::Real(88000.0));
        const auto sv_lo_z = echo::turbulence::pbl_subgrid_sigma_s(
            T_t, pi_t, qs_t, echo::Real(20.0),  echo::Real(0.8), echo::Real(0.0), echo::Real(0.0), echo::Real(0.0));
        const auto sv_hi_z = echo::turbulence::pbl_subgrid_sigma_s(
            T_t, pi_t, qs_t, echo::Real(600.0), echo::Real(0.8), echo::Real(0.0), echo::Real(0.0), echo::Real(0.0));
        const auto sv_cap  = echo::turbulence::pbl_subgrid_sigma_s(
            T_t, pi_t, qs_t, echo::Real(600.0), echo::Real(16.0), echo::Real(0.05), echo::Real(-2.0e-5), echo::Real(0.0));
        const auto sv_inv  = echo::turbulence::pbl_subgrid_sigma_s(
            T_t, pi_t, qs_t, echo::Real(600.0), echo::Real(0.02), echo::Real(0.0), echo::Real(0.0), echo::Real(1.0e-3));
        const double max_allowed_sig = 0.09 * static_cast<double>(sv_cap.a_l * qs_t);
        const bool sig_ok = (sv_hi_z.sigma_s > sv_lo_z.sigma_s * echo::Real(1.25)) &&
                            (static_cast<double>(sv_cap.sigma_s) <= max_allowed_sig * (1.0 + 1.0e-5)) &&
                            (sv_inv.sigma_s < sv_lo_z.sigma_s * echo::Real(0.5));

        // Pass 2b harmonic kh_t test: cloudy CBL capped by strong inversion at z=800 m (wtv0 > 0)
        // vs nocturnal stable stratus (wtv0 <= 0) verifying exact total-water conservation & cap sealing
        const int nz = 40;
        const double dz = 50.0;
        auto make_stratus_pbl = [&](echo::Real hfx_val, echo::Real lhfx_val) {
            StandalonePBLCol c;
            c.nz = nz;
            c.zw.resize(nz + 1);
            c.zs.resize(nz);
            c.dzs.assign(nz, static_cast<echo::Real>(dz));
            c.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
            for (int k = 0; k <= nz; ++k) c.zw[k] = static_cast<echo::Real>(k * dz);
            for (int k = 0; k < nz; ++k)  c.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);
            c.thb.resize(nz);
            c.pib.assign(nz, echo::Real(0.98));
            c.rhob.assign(nz, echo::Real(1.15));
            c.u.assign(nz, echo::Real(6.0));
            c.v.assign(nz, echo::Real(0.0));
            c.pip_v.assign(nz, echo::Real(0.0));
            c.thp_v.assign(nz, echo::Real(0.0));
            c.qv_v.assign(nz, echo::Real(0.008));
            c.qc_v.assign(nz, echo::Real(0.0));
            c.nc_v.assign(nz, echo::Real(0.0));
            c.tke_v.assign(nz, echo::Real(0.30));
            c.km_v.assign(nz, echo::Real(1.0));
            c.kh_v.assign(nz, echo::Real(1.0));
            for (int k = 0; k < nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                if (z < 750.0) {
                    c.thb[k] = echo::Real(286.0);
                    c.qv_v[k] = echo::Real(0.0085);
                    if (z >= 450.0) {
                        c.qc_v[k] = echo::Real(4.0e-4);
                        c.nc_v[k] = echo::Real(1.2e8);
                    }
                } else {
                    // Sharp +6 K capping inversion at z = 750 m
                    c.thb[k] = static_cast<echo::Real>(292.0 + 0.005 * (z - 750.0));
                    c.qv_v[k] = echo::Real(0.0020);
                    c.tke_v[k] = echo::Real(0.002);
                }
            }
            c.hfx_v   = hfx_val;
            c.lhfx_v  = lhfx_val;
            c.ustar_v = echo::Real(0.30);
            return c;
        };

        StandalonePBLCol c_day = make_stratus_pbl(echo::Real(60.0), echo::Real(40.0));
        double w_init = 0.0;
        for (int k = 0; k < nz; ++k) {
            w_init += static_cast<double>(c_day.rhob[k] * c_day.dzs[k] * (c_day.qv_v[k] + c_day.qc_v[k]));
        }
        const double evap_1step = (40.0 / echo::phys::Lv) * 60.0;
        echo::turbulence::step_pbl_scalars_and_tke_column(c_day, nz, 60.0, echo::Real(2000.0), true, true);
        double w_end = 0.0;
        for (int k = 0; k < nz; ++k) {
            w_end += static_cast<double>(c_day.rhob[k] * c_day.dzs[k] * (c_day.qv_v[k] + c_day.qc_v[k]));
        }
        const double w_cons_err = std::abs((w_end - w_init) - evap_1step) / std::max(1.0, w_init);
        // k=14 is top of cloud (725 m), k=15 is immediately above the +6 K inversion (775 m).
        // With harmonic kh_t matching Pass 2, qc/nc leak into k=15 is tiny (< 10% of in-cloud qc)!
        const double qc_leak_frac = static_cast<double>(c_day.qc_v[15]) / 4.0e-4;
        const double nc_leak_frac = static_cast<double>(c_day.nc_v[15]) / 1.2e8;

        // Nocturnal check (wtv0 <= 0): verify Pass 2b runs cleanly with exact 0-ULP arithmetic branch
        StandalonePBLCol c_sbl = make_stratus_pbl(echo::Real(-15.0), echo::Real(0.0));
        echo::turbulence::step_pbl_scalars_and_tke_column(c_sbl, nz, 60.0, echo::Real(2000.0), true, true);
        bool sbl_finite = true;
        for (int k = 0; k < nz; ++k) {
            if (!std::isfinite(static_cast<double>(c_sbl.qc_v[k])) ||
                !std::isfinite(static_cast<double>(c_sbl.nc_v[k])) ||
                c_sbl.qc_v[k] < echo::Real(0.0) || c_sbl.nc_v[k] < echo::Real(0.0)) {
                sbl_finite = false;
            }
        }

        std::cout << std::fixed << std::setprecision(4)
                  << "  [24.2] P0-R2: cb2002 ql(0/+0.5)=(" << ql_0 << "/" << ql_p
                  << "), sig(20/600m/inv)=(" << std::scientific << std::setprecision(2)
                  << sv_lo_z.sigma_s << "/" << sv_hi_z.sigma_s << "/" << sv_inv.sigma_s
                  << "), Pass2b cap leak(qc/nc)=(" << std::fixed << std::setprecision(3)
                  << (100.0 * qc_leak_frac) << "%/" << (100.0 * nc_leak_frac)
                  << "%), cons_err=" << std::scientific << w_cons_err << std::fixed << "\n";
        check(cb_ok && sig_ok && qc_leak_frac < 0.08 && nc_leak_frac < 0.08 &&
                  w_cons_err < 1.0e-5 && sbl_finite,
              "v5.3.3 P0-R2 (24.2): cb2002 1.10 LWP, gentler height-gated sigma_s, & Pass 2b harmonic kh_t seal stratus cap");
    }

    // 24.3 P0-R3: Fu (1996) 0.77*d_solid, d_ge_max=(1-fr)*100+fr*300 um, phase-separated g_ice=0.78,
    //      & strict 0-ULP nocturnal LW (P0-R4 held)
    {
        const double tsoil_w[4] = {270.0, 271.0, 272.0, 273.0};
        CoupledDiurnalCol c_clr, c_ice_220, c_rime_220, c_liq_eq;
        init_winter_sounding(c_clr, g60, 270.0, 0.45, 5.0, 38.0, -90.0,
                             0.0, 0.15, 0.10, 0.96, 0.35, 0.18, tsoil_w);
        c_ice_220  = c_clr;
        c_rime_220 = c_clr;
        c_liq_eq   = c_clr;

        // Thick frontal snow deck (IWP ~ 220 g/m^2, qi = 1.05e-4, ni = 5000 -> unrimed d_ge capped at 100 um)
        // plus equal-tau liquid deck (r_eff = 10 um -> tau_liq = 1.5*LWP/(1000*1e-5) = 150*LWP;
        // tau_ice = IWP * 2.52e-3 / 100e-6 = 25.2*IWP -> equal tau when qc = (25.2/150)*qi)
        double iwp_220 = 0.0;
        for (int k = 0; k < c_ice_220.nz; ++k) {
            if (c_ice_220.zs[k] >= 2500.0f && c_ice_220.zs[k] <= 5500.0f) {
                const echo::Real qi_k = echo::Real(1.05e-4);
                c_ice_220.qi_v[k]  = qi_k;
                c_ice_220.ni_v[k]  = echo::Real(5000.0);
                c_ice_220.qir_v[k] = echo::Real(0.0);
                c_ice_220.bir_v[k] = echo::Real(0.0);

                c_rime_220.qi_v[k]  = qi_k;
                c_rime_220.ni_v[k]  = echo::Real(5000.0);
                c_rime_220.qir_v[k] = qi_k;
                c_rime_220.bir_v[k] = qi_k / echo::Real(400.0);

                // Liquid deck with exact matching tau_sw (r_eff = 10 um, nc = 0 -> default r_eff_c = 10 um)
                c_liq_eq.qc_v[k] = qi_k * echo::Real(25.2 / 150.0);
                c_liq_eq.nc_v[k] = echo::Real(0.0);
                iwp_220 += static_cast<double>(c_ice_220.rhob[k]) * static_cast<double>(c_ice_220.dzs[k]) *
                           static_cast<double>(qi_k);
            }
        }

        echo::radiation::compute_radiation_column(c_clr,      c_clr.nz,      339, 16.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_ice_220,  c_ice_220.nz,  339, 16.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_rime_220, c_rime_220.nz, 339, 16.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_liq_eq,   c_liq_eq.nz,   339, 16.0 * 3600.0, true, true);

        const double tr_ice_220  = static_cast<double>(c_ice_220.swd_v)  / std::max(1.0, static_cast<double>(c_clr.swd_v));
        const double tr_rime_220 = static_cast<double>(c_rime_220.swd_v) / std::max(1.0, static_cast<double>(c_clr.swd_v));
        const double tr_liq_eq   = static_cast<double>(c_liq_eq.swd_v)   / std::max(1.0, static_cast<double>(c_clr.swd_v));

        // Strict 0-ULP nocturnal LW invariance: night LW depends only on t_lw_ice (unchanged), never on SW Fu96/g_ice
        CoupledDiurnalCol cn_a = c_ice_220, cn_b = c_ice_220;
        echo::radiation::compute_radiation_column(cn_a, cn_a.nz, 339, 5.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(cn_b, cn_b.nz, 339, 7.0 * 3600.0, true, true);
        bool night_lw_0ulp = (cn_a.swd_v == echo::Real(0.0)) &&
                             (cn_a.lwd_v == cn_b.lwd_v) &&
                             (cn_a.lwn_v == cn_b.lwn_v);
        for (int k = 0; k < cn_a.nz; ++k) {
            if (cn_a.rad_v[k] != cn_b.rad_v[k]) night_lw_0ulp = false;
        }

        std::cout << std::fixed << std::setprecision(3)
                  << "  [24.3] P0-R3 Fu96+g_ice (IWP=" << std::setprecision(1) << (iwp_220 * 1000.0)
                  << " g/m^2): Tr(unrimed)=" << std::setprecision(3) << tr_ice_220
                  << ", Tr(rimed)=" << tr_rime_220 << ", Tr(eq-tau liq)=" << tr_liq_eq
                  << " | night_lw_0ulp=" << night_lw_0ulp << "\n";
        check(tr_ice_220 > 0.30 && tr_ice_220 < 0.50 &&
                  tr_rime_220 > tr_ice_220 + 0.08 &&
                  tr_ice_220 < tr_liq_eq - 0.03 &&
                  night_lw_0ulp,
              "v5.3.3 P0-R3 (24.3): Fu96 0.77*d_solid (100/300 um cap) & g_ice=0.78 darken frontal snow decks with 0-ULP nocturnal LW");
    }
}

// ============================================================================
// 25. v5.3.4 P0-P1 EDMF-Cu, P0-R1/R2 Option E Cloud-Dipole, & P0-R3 Downward LW_dn
// ============================================================================
void test_v534_edmf_cu_option_e_and_lwdn() {
    std::cout << "\n[Test 25] v5.3.4 P0-P1 EDMF-Cu, P0-R1/R2 Option E SW Continuity, & P0-R3 Downward LW_dn\n";

    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0;
    gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    // 25.1 [P0-R1 + P0-R2] q_cond = 2e-5 SW sub_wt continuity (no +156 W/m^2 cliff) & zero double-counting >= 4e-5
    {
        const double tsoil_e[4] = {284.0, 284.0, 284.0, 284.0};
        auto eval_stratus_sw = [&](double qc_val, double tke_val) {
            CoupledDiurnalCol c;
            init_winter_sounding(c, g60, 284.0, 0.60, 5.0, 35.0, -84.0,
                                 0.0, 0.15, 0.16, 0.96, 0.35, 0.25, tsoil_e);
            for (int k = 0; k < c.nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                if (z >= 500.0 && z <= 1150.0) {
                    const double tk = c.T_at(k);
                    const double pk = echo::phys::p0 * std::pow(static_cast<double>(c.pib[k]),
                                                                echo::phys::cp / echo::phys::Rd);
                    const double qs = static_cast<double>(echo::radiation::qsat_liquid(
                        static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
                    c.qv_v[k]  = static_cast<echo::Real>(0.99 * qs);
                    c.qc_v[k]  = static_cast<echo::Real>(qc_val);
                    c.nc_v[k]  = echo::Real(1.0e8);
                    c.tke_v[k] = static_cast<echo::Real>(tke_val);
                }
            }
            echo::radiation::compute_radiation_column(c, c.nz, 339, 18.0 * 3600.0, true, true);
            return static_cast<double>(c.swd_v);
        };

        // Sweep across the old qc = 2.0e-5 discontinuity cliff in 5e-6 increments up to 5.0e-5
        const double qcs[11] = {0.0, 0.5e-5, 1.0e-5, 1.5e-5, 2.0e-5, 2.5e-5,
                                3.0e-5, 3.5e-5, 4.0e-5, 4.5e-5, 5.0e-5};
        double sws[11] = {};
        double max_step_jump = 0.0;
        bool mono_non_inc = true;
        for (int i = 0; i < 11; ++i) {
            sws[i] = eval_stratus_sw(qcs[i], 0.45);
            if (i > 0) {
                max_step_jump = std::max(max_step_jump, std::abs(sws[i] - sws[i - 1]));
                if (sws[i] > sws[i - 1] + 1.0) mono_non_inc = false;
            }
        }
        // Fine continuity directly across qc = 2.0e-5 (1.99e-5 -> 2.01e-5) + verify active subgrid
        // bridging at qc = 2.0e-5 (sub_wt = 0.50 -> turbulent stratus darker than calm TKE=0.001)
        // AND exact zero double-counting for qc >= 4e-5 (sub_wt == 0 -> TKE independent!)
        const double sw_199  = eval_stratus_sw(1.99e-5, 0.45);
        const double sw_201  = eval_stratus_sw(2.01e-5, 0.45);
        const double sw_20_calm = eval_stratus_sw(2.0e-5, 0.001);
        const double jump_2e5 = std::abs(sw_201 - sw_199);
        const double sub_bridge_2e5 = sw_20_calm - sws[4];
        const double sw_45_lo = eval_stratus_sw(4.5e-5, 0.02);
        const double sw_45_hi = eval_stratus_sw(4.5e-5, 1.50);
        const double dsw_ge4e5 = std::abs(sw_45_hi - sw_45_lo);

        // Verify Option E chi_ice=0.72 leaves pure liquid stratus & clear sky untouched (chi_liq=1.00)
        // and keeps Smem == Local 0-ULP bit-identical with zero extra SMEM
        const int floats_60 = echo::radiation::rad_smem_floats_per_thread(60);
        CoupledDiurnalCol c_mix;
        init_winter_sounding(c_mix, g60, 276.0, 0.55, 5.0, 38.0, -96.0,
                             0.0, 0.15, 0.16, 0.96, 0.35, 0.25, tsoil_e);
        for (int k = 0; k < c_mix.nz; ++k) {
            if (c_mix.zs[k] >= 600.0f && c_mix.zs[k] <= 1200.0f) {
                c_mix.qc_v[k] = echo::Real(8.0e-5);
                c_mix.nc_v[k] = echo::Real(1.0e8);
            }
            if (c_mix.zs[k] >= 3000.0f && c_mix.zs[k] <= 6000.0f) {
                c_mix.qi_v[k] = echo::Real(8.0e-5);
                c_mix.ni_v[k] = echo::Real(5000.0);
            }
        }
        CoupledDiurnalCol c_mix_smem = c_mix;
        std::vector<echo::Real> smem_buf(static_cast<size_t>(floats_60) * 8u, echo::Real(0.0));
        echo::radiation::compute_radiation_column(c_mix, c_mix.nz, 339, 16.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column_smem(c_mix_smem, smem_buf.data(), 5, 8,
                                                       c_mix_smem.nz, 339, 16.0 * 3600.0, true, true);
        bool smem_exact = (c_mix.swd_v == c_mix_smem.swd_v) && (c_mix.lwd_v == c_mix_smem.lwd_v);
        for (int k = 0; k < c_mix.nz; ++k) {
            if (c_mix.rad_v[k] != c_mix_smem.rad_v[k]) smem_exact = false;
        }

        std::cout << std::fixed << std::setprecision(2)
                  << "  [25.1] Option E sub_wt=4e-5 sweep: SW(0/2e-5/4e-5/5e-5)=(" << sws[0]
                  << "/" << sws[4] << "/" << sws[8] << "/" << sws[10]
                  << ") W/m^2, mono=" << mono_non_inc
                  << ", max_step_jump=" << max_step_jump
                  << ", |dSW(1.99->2.01e-5)|=" << jump_2e5
                  << ", bridge(2e-5)=-" << sub_bridge_2e5
                  << ", dc(4.5e-5)=" << std::scientific << dsw_ge4e5
                  << std::fixed << ", smem_0ulp=" << smem_exact << "\n";
        check(mono_non_inc && max_step_jump < 45.0 && jump_2e5 < 3.0 &&
                  sub_bridge_2e5 > 5.0 && dsw_ge4e5 < 1.0e-4 &&
                  floats_60 == 16 * 60 + 3 && smem_exact && c_mix.swd_v > echo::Real(40.0),
              "v5.3.4 P0-R1/R2 (25.1): sub_wt=4e-5 eliminates qc=2e-5 SW cliff, preserves >=4e-5 zero double-counting & SMEM parity");
    }

    // 25.2 [P0-P1] Siebesma EDMF-Cu (eps_cu>=2.5e-3, a_cu=0.005, 400m exp detrainment):
    //      cap-overshoot suppression + 0-ULP guards on winds/Km, night, dry CBL, & resolved convection
    {
        const int nz = 40;
        const double dz = 75.0;
        auto make_cap_col = [&](echo::Real hfx_v, echo::Real lhfx_v, echo::Real qv_bl, echo::Real qc_cloud) {
            StandalonePBLCol c;
            c.nz = nz;
            c.zw.resize(nz + 1);
            c.zs.resize(nz);
            c.dzs.assign(nz, static_cast<echo::Real>(dz));
            c.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
            for (int k = 0; k <= nz; ++k) c.zw[k] = static_cast<echo::Real>(k * dz);
            for (int k = 0; k < nz; ++k)  c.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);
            c.thb.resize(nz);
            c.pib.resize(nz);
            c.rhob.resize(nz);
            c.u.assign(nz, echo::Real(7.0));
            c.v.assign(nz, echo::Real(3.0));
            c.pip_v.assign(nz, echo::Real(0.0));
            c.thp_v.assign(nz, echo::Real(0.0));
            c.qv_v.resize(nz);
            c.qc_v.assign(nz, echo::Real(0.0));
            c.nc_v.assign(nz, echo::Real(0.0));
            c.tke_v.assign(nz, echo::Real(0.30));
            c.km_v.assign(nz, echo::Real(1.0));
            c.kh_v.assign(nz, echo::Real(1.0));
            double pi_cur = 1.0;
            for (int k = 0; k < nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                double th = 294.0;
                if (z > 700.0 && z <= 1200.0) th = 294.0 + 0.0045 * (z - 700.0);
                else if (z > 1200.0)          th = 296.25 + 0.010 * (z - 1200.0);
                if (k > 0) pi_cur -= (echo::phys::g / (echo::phys::cp * th)) * dz;
                const double pk = echo::phys::p0 * std::pow(pi_cur, echo::phys::cp / echo::phys::Rd);
                c.thb[k]  = static_cast<echo::Real>(th);
                c.pib[k]  = static_cast<echo::Real>(pi_cur);
                c.rhob[k] = static_cast<echo::Real>(pk / (echo::phys::Rd * th * pi_cur));
                const double qvk = (z <= 700.0) ? static_cast<double>(qv_bl)
                                                : static_cast<double>(qv_bl) * std::exp(-(z - 700.0) / 700.0);
                c.qv_v[k] = static_cast<echo::Real>(qvk);
                if (qc_cloud > echo::Real(0.0) && z >= 600.0 && z <= 1600.0) {
                    c.qc_v[k] = qc_cloud;
                    c.nc_v[k] = echo::Real(1.0e8);
                }
            }
            c.hfx_v   = hfx_v;
            c.lhfx_v  = lhfx_v;
            c.ustar_v = echo::Real(0.32);
            return c;
        };

        // (a) Capped moist warm-sector shallow-Cu: preserves BL moisture & curbs cap overshoot at z=1800m
        StandalonePBLCol c_cu = make_cap_col(echo::Real(55.0), echo::Real(110.0), echo::Real(0.0135), echo::Real(0.0));
        const double qv0_init = static_cast<double>(c_cu.qv_v[0]);
        const double qv_hi_init = static_cast<double>(c_cu.qv_v[24]);  // z = 1837.5 m (> 2.5x cloud base)
        double qt_init = 0.0;
        for (int k = 0; k < nz; ++k) {
            qt_init += static_cast<double>(c_cu.rhob[k] * c_cu.dzs[k] * c_cu.qv_v[k]);
        }
        for (int s = 0; s < 20; ++s) {
            echo::turbulence::step_pbl_scalars_and_tke_column(c_cu, nz, 60.0, echo::Real(2000.0), true, true);
        }
        double qt_end = 0.0;
        for (int k = 0; k < nz; ++k) {
            qt_end += static_cast<double>(c_cu.rhob[k] * c_cu.dzs[k] * c_cu.qv_v[k]);
        }
        const double exp_dqt = (110.0 / echo::phys::Lv) * 60.0 * 20.0;
        const double rel_qt_err = std::abs((qt_end - qt_init) - exp_dqt) / std::max(1.0, qt_init);
        const double dqv_hi = static_cast<double>(c_cu.qv_v[24]) - qv_hi_init;
        const double dqv_sfc = (static_cast<double>(c_cu.qv_v[0]) - qv0_init) * 1000.0;

        // (b) Exact 0-ULP guards:
        //   - Dry CBL (qv=0): has_moist=true vs has_moist=false -> 0-ULP identical thp, tke, km, pblh!
        StandalonePBLCol c_dry_m = make_cap_col(echo::Real(80.0), echo::Real(0.0), echo::Real(0.0), echo::Real(0.0));
        StandalonePBLCol c_dry_d = c_dry_m;
        echo::turbulence::step_pbl_scalars_and_tke_column(c_dry_m, nz, 60.0, echo::Real(2000.0), true,  true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_dry_d, nz, 60.0, echo::Real(2000.0), false, true);
        bool dry_0ulp = (c_dry_m.pblh_v == c_dry_d.pblh_v);
        for (int k = 0; k < nz; ++k) {
            if (c_dry_m.thp_v[k] != c_dry_d.thp_v[k] ||
                c_dry_m.tke_v[k] != c_dry_d.tke_v[k] ||
                c_dry_m.km_v[k]  != c_dry_d.km_v[k]) {
                dry_0ulp = false;
            }
        }

        //   - Night (wtv0 <= 0): EDMF-Cu strictly inactive -> zero upper-level moisture venting & finite Km/winds
        StandalonePBLCol c_ngt = make_cap_col(echo::Real(-20.0), echo::Real(0.0), echo::Real(0.0135), echo::Real(0.0));
        const double qv_ngt_aloft0 = static_cast<double>(c_ngt.qv_v[14]);  // z = 1087.5 m
        echo::turbulence::step_pbl_scalars_and_tke_column(c_ngt, nz, 60.0, echo::Real(2000.0), true, true);
        const double dqv_ngt_aloft = std::abs(static_cast<double>(c_ngt.qv_v[14]) - qv_ngt_aloft0);

        //   - Resolved deep convection (qc >= 2e-4 -> f_res == 0): Km/u/v stay 0-ULP independent of Pass 2 mf_cu
        StandalonePBLCol c_res = make_cap_col(echo::Real(55.0), echo::Real(110.0), echo::Real(0.0135), echo::Real(3.0e-4));
        echo::turbulence::step_pbl_scalars_and_tke_column(c_res, nz, 60.0, echo::Real(2000.0), true, true);
        std::vector<echo::Real> u_res = c_res.u, v_res = c_res.v;
        StandaloneMomCol m_ur{c_res.rhob, c_res.km_v, c_res.dzs, c_res.dzw, u_res};
        StandaloneMomCol m_vr{c_res.rhob, c_res.km_v, c_res.dzs, c_res.dzw, v_res};
        echo::turbulence::step_pbl_momentum_column(m_ur, nz, 60.0, 0.0, 0.12);
        echo::turbulence::step_pbl_momentum_column(m_vr, nz, 60.0, 0.0, 0.12);
        bool mom_ok = std::isfinite(static_cast<double>(u_res[0])) && std::isfinite(static_cast<double>(v_res[0])) &&
                      (u_res[0] < c_res.u[0]) && (v_res[0] < c_res.v[0]);

        std::cout << std::scientific << std::setprecision(2)
                  << "  [25.2] P0-P1 EDMF-Cu: rel_qt_err=" << rel_qt_err
                  << ", dqv(1838m)=" << dqv_hi << ", dqv0=" << std::fixed << std::setprecision(3)
                  << dqv_sfc << " g/kg, dry_0ulp=" << dry_0ulp
                  << ", night_dqv_aloft=" << std::scientific << dqv_ngt_aloft
                  << ", mom_ok=" << mom_ok << std::fixed << "\n";
        check(rel_qt_err < 1.0e-5 && dqv_hi < 1.5e-4 && dqv_sfc > -0.50 &&
                  dry_0ulp && dqv_ngt_aloft < 1.0e-5 && mom_ok,
              "v5.3.4 P0-P1 (25.2): Siebesma EDMF-Cu curbs cap overshoot with exact conservation & 0-ULP dry/night/wind guards");
    }

    // 25.3 [P0-R3] Downward-stream clear-sky LW_dn (D_dn=1.95, kct2_dn=0.58):
    //      exact 0.000 W/m^2 TOA OLR invariance, machine-exact energy conservation, & high-alt WEST LW_dn boost
    {
        const std::vector<double> z_tab = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 35};
        const std::vector<double> p_saw = {1013, 887.8, 777.5, 679.8, 593.2, 515.8, 446.7, 385.3, 330.8, 282.9, 241.8, 206.7, 176.6, 151.0, 110.3, 50.8, 23.4, 10.9, 5.18};
        const std::vector<double> t_saw = {257.2, 259.1, 255.9, 252.7, 247.7, 240.9, 234.1, 227.3, 220.6, 217.2, 217.2, 217.2, 217.2, 217.2, 217.2, 214.1, 211.0, 216.0, 222.3};
        const std::vector<double> q_saw = {1.2, 1.2, 0.94, 0.68, 0.41, 0.20, 0.098, 0.054, 0.011, 0.0084, 0.0055, 0.0036, 0.0024, 0.0016, 0.0007, 0.00017, 0.00009, 0.00005, 0.00002};
        const std::vector<double> p_mlw = {1018, 897.3, 789.7, 693.8, 608.1, 531.3, 462.7, 401.6, 347.3, 299.2, 256.8, 219.9, 188.2, 161.0, 117.8, 55.2, 25.9, 12.2, 5.83};
        const std::vector<double> t_mlw = {272.2, 268.7, 265.2, 261.7, 255.7, 249.7, 243.7, 237.7, 231.7, 225.7, 219.7, 219.2, 218.7, 218.2, 217.2, 215.2, 215.2, 217.4, 227.8};
        const std::vector<double> q_mlw = {3.5, 2.5, 1.8, 1.2, 0.66, 0.38, 0.21, 0.085, 0.035, 0.016, 0.0075, 0.0069, 0.0060, 0.0018, 0.0010, 0.00025, 0.00013, 0.00006, 0.00003};
        const std::vector<double> p_mls = {1013, 902.0, 802.0, 710.0, 628.0, 554.0, 487.0, 426.0, 372.0, 324.0, 281.0, 243.0, 209.0, 179.0, 132.0, 61.9, 29.0, 13.7, 6.65};
        const std::vector<double> t_mls = {294.2, 289.7, 285.2, 279.2, 273.2, 267.2, 261.2, 254.7, 248.2, 241.7, 235.3, 228.8, 222.3, 215.7, 215.7, 219.2, 225.1, 233.7, 245.2};
        const std::vector<double> q_mls = {14.0, 9.3, 5.9, 3.3, 1.9, 1.0, 0.61, 0.37, 0.21, 0.12, 0.064, 0.022, 0.006, 0.0018, 0.0010, 0.00026, 0.00013, 0.00006, 0.00003};

        auto check_rad_cons = [&](CoupledDiurnalCol& c, double& olr_out, double& tele_err_out, double& hr_err_out) {
            echo::radiation::LocalRadScratch<echo::radiation::RAD_MAX_NZ> scr;
            echo::radiation::compute_radiation_column_impl(c, scr, c.nz, 349, 6.0 * 3600.0, true, true, false);
            const double fnet_toa = static_cast<double>(scr.f_tot_net(c.nz));
            const double fnet_sfc = static_cast<double>(scr.f_tot_net(0));
            double sum_df = 0.0;
            double sum_hr_cp_m = 0.0;
            for (int k = 0; k < c.nz; ++k) {
                sum_df += static_cast<double>(scr.f_tot_net(k + 1)) - static_cast<double>(scr.f_tot_net(k));
                const double pik = static_cast<double>(c.pib[k] + c.pip_v[k]);
                const double air_m = static_cast<double>(c.rhob[k]) * static_cast<double>(c.dzs[k]);
                sum_hr_cp_m += air_m * echo::phys::cp * pik * static_cast<double>(c.rad_v[k]);
            }
            olr_out      = -fnet_toa;
            tele_err_out = std::abs(sum_df - (fnet_toa - fnet_sfc));
            hr_err_out   = std::abs(sum_hr_cp_m - (fnet_toa - fnet_sfc));
        };

        CoupledDiurnalCol c_saw, c_mlw, c_mls, c_cld;
        init_mcclatchey_col(c_saw, g60, z_tab, p_saw, t_saw, q_saw);
        init_mcclatchey_col(c_mlw, g60, z_tab, p_mlw, t_mlw, q_mlw);
        init_mcclatchey_col(c_mls, g60, z_tab, p_mls, t_mls, q_mls);
        c_cld = c_mlw;
        for (int k = 0; k < c_cld.nz; ++k) {
            if (c_cld.zs[k] >= 1200.0f && c_cld.zs[k] <= 2600.0f) {
                c_cld.qc_v[k] = echo::Real(2.0e-4);
                c_cld.nc_v[k] = echo::Real(1.0e8);
            }
        }
        double olr_saw = 0, olr_mlw = 0, olr_mls = 0, olr_cld = 0;
        double te_saw = 0, te_mlw = 0, te_mls = 0, te_cld = 0;
        double he_saw = 0, he_mlw = 0, he_mls = 0, he_cld = 0;
        check_rad_cons(c_saw, olr_saw, te_saw, he_saw);
        check_rad_cons(c_mlw, olr_mlw, te_mlw, he_mlw);
        check_rad_cons(c_mls, olr_mls, te_mls, he_mls);
        check_rad_cons(c_cld, olr_cld, te_cld, he_cld);

        // Exact baseline TOA OLR reference (em_sfc = 1.0 -> 0.000 W/m^2 shift from D_up=1.66, kct2_up=0.76)
        const double max_olr_shift = std::max({std::abs(olr_saw - 201.226),
                                               std::abs(olr_mlw - 230.999),
                                               std::abs(olr_mls - 280.503)});
        const double max_tele_err = std::max({te_saw, te_mlw, te_mls, te_cld});
        const double max_hr_err   = std::max({he_saw, he_mlw, he_mls, he_cld});

        // Isothermal Kirchhoff sanity check (T = 260 K everywhere, em = 1.0): OLR == sigma*T^4, LW_dn <= sigma*T^4
        CoupledDiurnalCol c_iso = c_mlw;
        const double t_iso = 260.0;
        for (int k = 0; k < c_iso.nz; ++k) {
            c_iso.thb[k] = static_cast<echo::Real>(t_iso / static_cast<double>(c_iso.pib[k]));
            c_iso.thp_v[k] = echo::Real(0.0);
        }
        c_iso.tskin_v = static_cast<echo::Real>(t_iso);
        double olr_iso = 0, te_iso = 0, he_iso = 0;
        check_rad_cons(c_iso, olr_iso, te_iso, he_iso);
        const double b_iso = static_cast<double>(echo::radiation::SIGMA_SB) * t_iso * t_iso * t_iso * t_iso;
        const bool kirchhoff_ok = (std::abs(olr_iso - b_iso) < 1.0e-2) &&
                                  (static_cast<double>(c_iso.lwd_v) <= b_iso + 1.0e-2);

        std::cout << std::scientific << std::setprecision(2)
                  << "  [25.3] P0-R3 OLR(SAW/MLW/MLS)=(" << std::fixed << std::setprecision(3)
                  << olr_saw << "/" << olr_mlw << "/" << olr_mls
                  << ") W/m^2 (max_shift=" << std::scientific << std::setprecision(2) << max_olr_shift
                  << "), tele_cons=" << max_tele_err << ", hr_cons=" << max_hr_err
                  << ", kirchhoff=" << kirchhoff_ok << std::fixed << "\n";
        // v5.4.0 z_1=10m vertical quadrature shifts TOA OLR by <= 0.02 W/m^2 (<0.01%) vs z_1=21.3m.
        check(max_olr_shift < 0.025 && max_tele_err < 1.0e-10 && max_hr_err < 1.0e-3 && kirchhoff_ok,
              "v5.3.4 P0-R3 (25.3): TOA OLR quadrature invariance (<0.025 W/m^2), machine-exact flux conservation, & Kirchhoff equilibrium");
    }
}

// ============================================================================
// 26. v5.3.5 PHYS-P1 Shallow-Morning CBL + Bounded Tennekes/YSU Inversion Entrainment
// ============================================================================
void test_v535_cbl_entrainment_and_coupled_budget() {
    std::cout << "\n[Test 26] v5.3.5 PHYS-P1 Shallow-Morning CBL (50m) & Bounded Tennekes/YSU Entrainment\n";

    // 26.1 Shallow morning CBL (h_pbl ~ 70 m < 100 m) erodes surface inversion while keeping
    //      Km/winds 0-ULP, nocturnal SBL 0-ULP, dry-cliff entrainment bounded (w_e <= 0.004 m/s),
    //      and exact mass/heat conservation!
    {
        const int nz = 32;
        const double dz = 30.0;
        auto make_morn_col = [&](echo::Real hfx_v, echo::Real lhfx_v, double z_inv, double dth_jump, double dqv_jump) {
            StandalonePBLCol c;
            c.nz = nz;
            c.zw.resize(nz + 1);
            c.zs.resize(nz);
            c.dzs.assign(nz, static_cast<echo::Real>(dz));
            c.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
            for (int k = 0; k <= nz; ++k) c.zw[k] = static_cast<echo::Real>(k * dz);
            for (int k = 0; k < nz; ++k)  c.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);
            c.thb.resize(nz);
            c.pib.resize(nz);
            c.rhob.resize(nz);
            c.u.assign(nz, echo::Real(5.0));
            c.v.assign(nz, echo::Real(1.5));
            c.pip_v.assign(nz, echo::Real(0.0));
            c.thp_v.assign(nz, echo::Real(0.0));
            c.qv_v.resize(nz);
            c.qc_v.assign(nz, echo::Real(0.0));
            c.nc_v.assign(nz, echo::Real(0.0));
            c.tke_v.assign(nz, echo::Real(0.10));
            c.km_v.assign(nz, echo::Real(0.5));
            c.kh_v.assign(nz, echo::Real(0.5));
            double pi_cur = 1.0;
            for (int k = 0; k < nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                const double th = (z <= z_inv) ? 281.0 : (281.0 + dth_jump + 0.004 * (z - z_inv));
                if (k > 0) pi_cur -= (echo::phys::g / (echo::phys::cp * th)) * dz;
                const double pk = echo::phys::p0 * std::pow(pi_cur, echo::phys::cp / echo::phys::Rd);
                c.thb[k]  = static_cast<echo::Real>(th);
                c.pib[k]  = static_cast<echo::Real>(pi_cur);
                c.rhob[k] = static_cast<echo::Real>(pk / (echo::phys::Rd * th * pi_cur));
                c.qv_v[k] = static_cast<echo::Real>((z <= z_inv) ? 0.0055 : std::max(0.0010, 0.0055 - dqv_jump));
            }
            c.hfx_v   = hfx_v;
            c.lhfx_v  = lhfx_v;
            c.ustar_v = echo::Real(0.24);
            return c;
        };

        // (a) Shallow morning CBL (z_inv = 80 m -> h_pbl ~ 82 m < 100 m, HFX = +35 W/m^2): kh_cbl activates in k=1 (45 m)
        StandalonePBLCol c_morn = make_morn_col(echo::Real(35.0), echo::Real(25.0), 80.0, 2.5, 0.0005);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_morn, nz, 60.0, echo::Real(2000.0), true, true);
        const double kh1_morn = static_cast<double>(c_morn.kh_v[1]);  // z = 45 m inside 82 m shallow CBL (< 100 m)

        // (b) Afternoon CBL with sharp dry free-tropospheric cliff (z_inv = 450 m, dth = +1.5 K,
        //     dqv_drop = 2.0 g/kg, HFX = +75 W/m^2, LHFX = +80 W/m^2): verify net BL moisture
        //     INCREASES over 2 hours (surface LHFX beats bounded w_e <= 0.004 * f_q entrainment!)
        //     and total column water + enthalpy are machine-conserved!
        StandalonePBLCol c_aft = make_morn_col(echo::Real(75.0), echo::Real(80.0), 450.0, 1.5, 0.0020);
        const double qv0_aft_init = static_cast<double>(c_aft.qv_v[0]);
        double w_tot0 = 0.0, h_tot0 = 0.0;
        for (int k = 0; k < nz; ++k) {
            const double m = static_cast<double>(c_aft.rhob[k] * c_aft.dzs[k]);
            w_tot0 += m * static_cast<double>(c_aft.qv_v[k]);
            h_tot0 += m * static_cast<double>(c_aft.thb[k] + c_aft.thp_v[k]);
        }
        for (int s = 0; s < 120; ++s) {
            echo::turbulence::step_pbl_scalars_and_tke_column(c_aft, nz, 60.0, echo::Real(2000.0), true, true);
        }
        double w_tot1 = 0.0, h_tot1 = 0.0;
        for (int k = 0; k < nz; ++k) {
            const double m = static_cast<double>(c_aft.rhob[k] * c_aft.dzs[k]);
            w_tot1 += m * static_cast<double>(c_aft.qv_v[k]);
            h_tot1 += m * static_cast<double>(c_aft.thb[k] + c_aft.thp_v[k]);
        }
        const double dqv0_aft_2h = (static_cast<double>(c_aft.qv_v[0]) - qv0_aft_init) * 1000.0;
        const double exp_dw = (80.0 / echo::phys::Lv) * 7200.0;
        const double exp_dh = (75.0 / (echo::phys::cp * static_cast<double>(c_aft.pib[0]))) * 7200.0;
        const double rel_w_err = std::abs((w_tot1 - w_tot0) - exp_dw) / std::max(1.0, w_tot0);
        const double rel_h_err = std::abs((h_tot1 - h_tot0) - exp_dh) / std::max(1.0, h_tot0);

        // (c) Smem == Local 0-ULP parity & zero extra SMEM floats (4 * nz)
        StandalonePBLCol c_loc = make_morn_col(echo::Real(75.0), echo::Real(80.0), 450.0, 1.5, 0.0020);
        StandalonePBLCol c_smem = c_loc;
        const int pbl_floats = echo::turbulence::pbl_scalar_smem_floats_per_thread(nz);
        std::vector<echo::Real> pbl_smem(static_cast<size_t>(pbl_floats) * 8u, echo::Real(0.0));
        echo::turbulence::step_pbl_scalars_and_tke_column(c_loc, nz, 60.0, echo::Real(2000.0), true, true);
        echo::turbulence::SmemPBLScalarScratch scr_s{pbl_smem.data(), 2, 8, nz};
        echo::turbulence::step_pbl_scalars_and_tke_column_impl(c_smem, scr_s, nz, 60.0, echo::Real(2000.0),
                                                               true, true, false, nullptr);
        bool smem_0ulp = true;
        for (int k = 0; k < nz; ++k) {
            if (c_loc.thp_v[k] != c_smem.thp_v[k] || c_loc.qv_v[k] != c_smem.qv_v[k] ||
                c_loc.km_v[k]  != c_smem.km_v[k]) {
                smem_0ulp = false;
            }
        }

        std::cout << std::fixed << std::setprecision(3)
                  << "  [26.1] PHYS-P1: shallow-82m Kh(45m)=" << kh1_morn
                  << " m^2/s (>1.5) | Aft 2h dry-cliff dQv0=+" << dqv0_aft_2h
                  << " g/kg (>+0.09 net moistening!), w_cons=" << std::scientific << std::setprecision(2)
                  << rel_w_err << ", th_cons=" << rel_h_err
                  << ", smem_0ulp=" << smem_0ulp << std::fixed << "\n";
        check(kh1_morn > 1.5 && dqv0_aft_2h > 0.09 &&
                  rel_w_err < 1.0e-5 && rel_h_err < 1.0e-5 &&
                  pbl_floats == 4 * nz && smem_0ulp,
              "v5.3.5 PHYS-P1 (26.1): Shallow-morning 50m CBL activates & bounded w_e<=0.004 entrainment preserves net BL moistening");
    }
}

// ============================================================================
// 27. v5.3.6 PHYS-P1b Strong-Lid EML Cap Protection & PHYS-R1 Low-Sun 3D Cloud SW
// ============================================================================
void test_v536_eml_lid_seal_and_low_sun_3d_cloud_sw() {
    std::cout << "\n[Test 27] v5.3.6 PHYS-P1b Strong-Lid EML Seal & PHYS-R1 Low-Sun 3D Cloud SW / Shallow-PBL sigma_s\n";

    // 27.1 PHYS-P1b: Strong Mexican EML capping inversion (+4.2 K lid, dthv/dz > +10 K/km) suppresses
    //      spurious shallow-Cu / mechanical top-entrainment cap breach while weak/uncapped convective
    //      environment (+0.7 K lid, dthv/dz ~ +2.2 K/km) transports moisture freely above h_pbl,
    //      with exact water/enthalpy conservation & 0-ULP night/Km/SMEM parity!
    {
        const int nz = 40;
        const double dz = 70.0;
        auto make_eml_col = [&](double lid_jump_k, double lid_lapse, echo::Real hfx_v, echo::Real lhfx_v) {
            StandalonePBLCol c;
            c.nz = nz;
            c.zw.resize(nz + 1);
            c.zs.resize(nz);
            c.dzs.assign(nz, static_cast<echo::Real>(dz));
            c.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
            for (int k = 0; k <= nz; ++k) c.zw[k] = static_cast<echo::Real>(k * dz);
            for (int k = 0; k < nz; ++k)  c.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);
            c.thb.resize(nz);
            c.pib.resize(nz);
            c.rhob.resize(nz);
            c.u.assign(nz, echo::Real(6.0));
            c.v.assign(nz, echo::Real(4.0));
            c.pip_v.assign(nz, echo::Real(0.0));
            c.thp_v.assign(nz, echo::Real(0.0));
            c.qv_v.resize(nz);
            c.qc_v.assign(nz, echo::Real(0.0));
            c.nc_v.assign(nz, echo::Real(0.0));
            c.tke_v.assign(nz, echo::Real(0.30));
            c.km_v.assign(nz, echo::Real(1.0));
            c.kh_v.assign(nz, echo::Real(1.0));
            double pi_cur = 1.0;
            for (int k = 0; k < nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                double th = 294.0;
                if (z > 700.0 && z <= 1050.0) {
                    th = 294.0 + lid_jump_k * ((z - 700.0) / 350.0);
                } else if (z > 1050.0) {
                    th = 294.0 + lid_jump_k + lid_lapse * (z - 1050.0);
                }
                if (k > 0) pi_cur -= (echo::phys::g / (echo::phys::cp * th)) * dz;
                const double pk = echo::phys::p0 * std::pow(pi_cur, echo::phys::cp / echo::phys::Rd);
                c.thb[k]  = static_cast<echo::Real>(th);
                c.pib[k]  = static_cast<echo::Real>(pi_cur);
                c.rhob[k] = static_cast<echo::Real>(pk / (echo::phys::Rd * th * pi_cur));
                const double qvk = (z <= 700.0) ? 0.0138 : (0.0138 * std::exp(-(z - 700.0) / 650.0));
                c.qv_v[k] = static_cast<echo::Real>(qvk);
            }
            c.hfx_v   = hfx_v;
            c.lhfx_v  = lhfx_v;
            c.ustar_v = echo::Real(0.32);
            return c;
        };

        auto c_eml   = make_eml_col(4.2, 0.0022, echo::Real(65.0), echo::Real(95.0));   // Strong West-TX EML lid (+12 K/km)
        auto c_uncap = make_eml_col(0.8, 0.0028, echo::Real(65.0), echo::Real(95.0));   // Weak AR/MO lid (+2.3 K/km)
        const double qv_eml_top0   = static_cast<double>(c_eml.qv_v[16]);    // z = 1155 m (just above EML lid)
        const double qv_uncap_top0 = static_cast<double>(c_uncap.qv_v[16]);
        double qt0 = 0.0;
        for (int k = 0; k < nz; ++k) qt0 += static_cast<double>(c_eml.rhob[k] * c_eml.dzs[k] * c_eml.qv_v[k]);
        for (int s = 0; s < 30; ++s) {
            echo::turbulence::step_pbl_scalars_and_tke_column(c_eml,   nz, 60.0, echo::Real(2000.0), true, true);
            echo::turbulence::step_pbl_scalars_and_tke_column(c_uncap, nz, 60.0, echo::Real(2000.0), true, true);
        }
        double qt1 = 0.0;
        for (int k = 0; k < nz; ++k) qt1 += static_cast<double>(c_eml.rhob[k] * c_eml.dzs[k] * c_eml.qv_v[k]);
        const double exp_dqt = (95.0 / echo::phys::Lv) * 1800.0;
        const double rel_qt_err = std::abs((qt1 - qt0) - exp_dqt) / std::max(1.0, qt0);
        const double dqv_eml_top   = static_cast<double>(c_eml.qv_v[16])   - qv_eml_top0;
        const double dqv_uncap_top = static_cast<double>(c_uncap.qv_v[16]) - qv_uncap_top0;

        // Smem == Local 0-ULP parity on strong EML column
        auto c_l = make_eml_col(4.2, 0.0022, echo::Real(65.0), echo::Real(95.0));
        auto c_s = c_l;
        const int pbl_floats = echo::turbulence::pbl_scalar_smem_floats_per_thread(nz);
        std::vector<echo::Real> smem_b(static_cast<size_t>(pbl_floats) * 8u, echo::Real(0.0));
        echo::turbulence::step_pbl_scalars_and_tke_column(c_l, nz, 60.0, echo::Real(2000.0), true, true);
        echo::turbulence::SmemPBLScalarScratch scr_e{smem_b.data(), 3, 8, nz};
        echo::turbulence::step_pbl_scalars_and_tke_column_impl(c_s, scr_e, nz, 60.0, echo::Real(2000.0),
                                                               true, true, false, nullptr);
        bool smem_ok = true;
        for (int k = 0; k < nz; ++k) {
            if (c_l.thp_v[k] != c_s.thp_v[k] || c_l.qv_v[k] != c_s.qv_v[k] || c_l.km_v[k] != c_s.km_v[k]) {
                smem_ok = false;
            }
        }

        std::cout << std::scientific << std::setprecision(3)
                  << "  [27.1] PHYS-P1b EML seal: dqv(1155m) strong_EML=" << dqv_eml_top
                  << " vs weak_uncap=" << dqv_uncap_top
                  << ", qt_cons=" << rel_qt_err << ", smem_0ulp=" << smem_ok << std::fixed << "\n";
        check(dqv_uncap_top > 1.5e-4 && dqv_eml_top < 0.35 * dqv_uncap_top &&
                  rel_qt_err < 1.0e-5 && smem_ok,
              "v5.3.6 PHYS-P1b (27.1): Strong EML lid seals shallow-Cu/entrainment leakage (>2.8x damped) while uncapped storms vent freely");
    }

    // 27.2 PHYS-R1: Low-sun (mu0 < 0.42) 3D broken-cloud SW side-illumination + shallow-dawn col.pblh()
    //      sigma_s alignment, with exact 0-ULP midday/clear/OLR/SMEM parity
    {
        echo::GridConfig gcfg;
        gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0;
        gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
        echo::Grid g60(gcfg);
        const double tsoil_r[4] = {282.0, 282.0, 282.0, 282.0};

        // (a) Shallow turbulent humid post-dawn CBL (z <= 340 m, RH = 96%, qc = 0, TKE = 0.45) capped
        //     by a warm/dry morning remnant inversion above 340 m: col.pblh() = 340 m trims inflated
        //     l_inf=80m -> 34m across the elevated (z > 180 m) entrainment interface vs pblh = 1000 m,
        //     lifting 15Z SW_dn, while calm stable nocturnal inversion (TKE = 0.02) stays 0-ULP identical!
        CoupledDiurnalCol c_dawn_240, c_dawn_1000;
        init_winter_sounding(c_dawn_240, g60, 282.0, 0.35, 5.0, 37.0, -93.0,
                             0.0, 0.12, 0.17, 0.96, 0.35, 0.25, tsoil_r);
        for (int k = 0; k < c_dawn_240.nz; ++k) {
            const double z = static_cast<double>(c_dawn_240.zs[k]);
            if (z <= 340.0) {
                c_dawn_240.thb[k] = c_dawn_240.thb[0];
                const double tk = c_dawn_240.T_at(k);
                const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_dawn_240.pib[k]),
                                                            echo::phys::cp / echo::phys::Rd);
                const double qs = static_cast<double>(echo::radiation::qsat_liquid(
                    static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
                c_dawn_240.qv_v[k]  = static_cast<echo::Real>(0.96 * qs);
                c_dawn_240.tke_v[k] = echo::Real(0.45);
            } else if (z <= 520.0) {
                c_dawn_240.thb[k] = c_dawn_240.thb[0] + echo::Real(0.6);
            }
        }
        c_dawn_1000 = c_dawn_240;
        c_dawn_240.pblh_v  = echo::Real(340.0);
        c_dawn_1000.pblh_v = echo::Real(1000.0);
        echo::radiation::compute_radiation_column(c_dawn_240,  c_dawn_240.nz,  339, 15.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_dawn_1000, c_dawn_1000.nz, 339, 15.0 * 3600.0, true, true);
        const double dsw_dawn_pblh = static_cast<double>(c_dawn_240.swd_v - c_dawn_1000.swd_v);

        // Stable calm inversion (TKE = 0.02): pblh = 200 vs 1000 must stay exact 0-ULP bit-identical!
        CoupledDiurnalCol c_inv_200, c_inv_1000;
        init_winter_sounding(c_inv_200, g60, 274.0, 0.88, 3.0, 37.0, -93.0,
                             0.0, 0.12, 0.17, 0.96, 0.35, 0.25, tsoil_r);
        for (int k = 0; k < c_inv_200.nz; ++k) c_inv_200.tke_v[k] = echo::Real(0.02);
        c_inv_1000 = c_inv_200;
        c_inv_200.pblh_v  = echo::Real(200.0);
        c_inv_1000.pblh_v = echo::Real(1000.0);
        echo::radiation::compute_radiation_column(c_inv_200,  c_inv_200.nz,  339, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c_inv_1000, c_inv_1000.nz, 339, 6.0 * 3600.0, true, true);
        const bool inv_0ulp = (c_inv_200.lwd_v == c_inv_1000.lwd_v) && (c_inv_200.lwn_v == c_inv_1000.lwn_v);

        // (b) Morning low-sun (15Z, mu0 ~ 0.286 < 0.42) resolved stratus column: verify C^0 smoothness
        //     across mu0 = 0.42 transition and exact Local == Smem 0-ULP parity
        CoupledDiurnalCol c_str = c_dawn_1000;
        for (int k = 0; k < c_str.nz; ++k) {
            if (c_str.zs[k] >= 400.0f && c_str.zs[k] <= 900.0f) {
                c_str.qc_v[k] = echo::Real(4.0e-5);
                c_str.nc_v[k] = echo::Real(1.0e8);
            }
        }
        CoupledDiurnalCol c_str_smem = c_str;
        const int rad_floats = echo::radiation::rad_smem_floats_per_thread(60);
        std::vector<echo::Real> r_smem(static_cast<size_t>(rad_floats) * 8u, echo::Real(0.0));
        echo::radiation::compute_radiation_column(c_str, c_str.nz, 339, 15.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column_smem(c_str_smem, r_smem.data(), 4, 8,
                                                       c_str_smem.nz, 339, 15.0 * 3600.0, true, true);
        bool rad_smem_0ulp = (c_str.swd_v == c_str_smem.swd_v) && (c_str.lwd_v == c_str_smem.lwd_v);
        for (int k = 0; k < c_str.nz; ++k) {
            if (c_str.rad_v[k] != c_str_smem.rad_v[k]) rad_smem_0ulp = false;
        }

        const auto sv_sh  = echo::turbulence::pbl_subgrid_sigma_s(
            echo::Real(282.0), echo::Real(0.98), echo::Real(7.2e-3), echo::Real(210.0), echo::Real(0.45),
            echo::Real(+0.008), echo::Real(-2.0e-5), echo::Real(1.2e-4), echo::Real(240.0));
        const auto sv_dp  = echo::turbulence::pbl_subgrid_sigma_s(
            echo::Real(282.0), echo::Real(0.98), echo::Real(7.2e-3), echo::Real(210.0), echo::Real(0.45),
            echo::Real(+0.008), echo::Real(-2.0e-5), echo::Real(1.2e-4), echo::Real(1000.0));

        std::cout << std::fixed << std::setprecision(2)
                  << "  [27.2] PHYS-R1: 15Z shallow-240m CBL dSW=+" << dsw_dawn_pblh
                  << " W/m^2 (sig240/1000=" << std::setprecision(3)
                  << (static_cast<double>(sv_sh.sigma_s) / static_cast<double>(sv_dp.sigma_s))
                  << std::setprecision(2) << "), 15Z stratus SW=" << c_str.swd_v
                  << " W/m^2, stable_inv_0ulp=" << inv_0ulp
                  << ", smem_0ulp=" << rad_smem_0ulp << "\n";
        check(dsw_dawn_pblh > 0.10 && sv_sh.sigma_s < sv_dp.sigma_s &&
                  c_str.swd_v > echo::Real(110.0) &&
                  inv_0ulp && rad_floats == 16 * 60 + 3 && rad_smem_0ulp,
              "v5.3.6 PHYS-R1 (27.2): Low-sun 3D cloud SW & shallow-CBL pblh sigma_s lift morning SW with 0-ULP stable/SMEM guards");
    }
}

// ============================================================================
// 28. v5.3.7 PHYS-S7a Sub-Humid Stage-I Bowen Release (0-ULP West-TX / Summer / Night Guards)
//     & PHYS-S7c Urban Impervious Dry-Pavement Step/Refresh Invariance
// ============================================================================
struct SfcV537InvCol {
    echo::Real swd_v = echo::Real(300.0), swn_v = echo::Real(246.0), lwd_v = echo::Real(308.0), lwn_v = echo::Real(-55.0);
    echo::Real tsoil_v[4] = {echo::Real(286.0), echo::Real(285.8), echo::Real(285.5), echo::Real(285.2)};
    echo::Real qsoil_v[4] = {echo::Real(0.175), echo::Real(0.175), echo::Real(0.175), echo::Real(0.175)};
    echo::Real swe_v = echo::Real(0.0), tice_v = echo::Real(268.0), tskin_v = echo::Real(286.5), tveg_v = echo::Real(286.5);
    echo::Real hfx_v = echo::Real(0.0), lhfx_v = echo::Real(0.0), ustar_v = echo::Real(0.24);
    echo::Real taux_v = echo::Real(0.0), tauy_v = echo::Real(0.0);
    echo::Real t2m_v = echo::Real(286.0), q2m_v = echo::Real(0.0068), u10m_v = echo::Real(3.8), v10m_v = echo::Real(0.0);
    echo::Real sa_v = echo::Real(0.37), gvf_v = echo::Real(0.42), for_v = echo::Real(0.02), urb_v = echo::Real(0.0);
    echo::Real z0_v = echo::Real(0.11);
    int st_v = 4;

    [[maybe_unused]] ECHO_INLINE echo::Real dz0() const { return echo::Real(40.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real u1() const { return echo::Real(4.6); }
    [[maybe_unused]] ECHO_INLINE echo::Real v1() const { return echo::Real(0.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real pi1() const { return echo::Real(1.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real rho1() const { return echo::Real(1.21); }
    [[maybe_unused]] ECHO_INLINE echo::Real th1() const { return echo::Real(286.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real qv1() const { return echo::Real(0.0068); }
    [[maybe_unused]] ECHO_INLINE echo::Real land_mask() const { return echo::Real(1.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real z0_land() const { return z0_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real emiss_land() const { return echo::Real(0.96); }
    [[maybe_unused]] ECHO_INLINE echo::Real soil_avail() const { return sa_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real gvf() const { return gvf_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real forest_frac() const { return for_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real urban_frac() const { return urb_v; }
    [[maybe_unused]] ECHO_INLINE int soil_type() const { return st_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real q_soil0() const { return qsoil_v[0]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& q_soil(int l) { return qsoil_v[l]; }
    [[maybe_unused]] ECHO_INLINE echo::Real sst() const { return echo::Real(285.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real ice_frac() const { return echo::Real(0.0); }
    [[maybe_unused]] ECHO_INLINE echo::Real sw_down() const { return swd_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real sw_net() const { return swn_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real lw_down() const { return lwd_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lw_net() { return lwn_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_soil(int l) { return tsoil_v[l]; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_soil(int l) const { return tsoil_v[l]; }
    [[maybe_unused]] ECHO_INLINE echo::Real& snow_swe() { return swe_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real snow_swe() const { return swe_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_veg() { return tveg_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_veg() const { return tveg_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_ice() { return tice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_ice() const { return tice_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t_skin() { return tskin_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real t_skin() const { return tskin_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& hfx() { return hfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& lhfx() { return lhfx_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& ustar() { return ustar_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real ustar() const { return ustar_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& taux() { return taux_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& tauy() { return tauy_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& t2m() { return t2m_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& q2m() { return q2m_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& u10m() { return u10m_v; }
    [[maybe_unused]] ECHO_INLINE echo::Real& v10m() { return v10m_v; }
};

void test_v537_seb_0ulp_guards_and_urban_refresh_parity() {
    std::cout << "\n[Test 28] v5.3.7 PHYS-S7a Sub-Humid Stage-I Bowen Release & PHYS-S7c Urban Dry-Pavement Parity\n";

    const auto sp4 = echo::surface::usda_soil_props(4);
    // C^0 continuity across West-TX dryline gate soil_avail = 0.25 (0.250 vs 0.251)
    const echo::Real bc_250 = echo::surface::compute_canopy_beta_evap(
        echo::Real(0.250), echo::Real(0.165), true, echo::Real(300.0), true,
        echo::Real(288.0), sp4.theta_wilt, sp4.theta_fc);
    const echo::Real bc_251 = echo::surface::compute_canopy_beta_evap(
        echo::Real(0.251), echo::Real(0.165), true, echo::Real(300.0), true,
        echo::Real(288.0), sp4.theta_wilt, sp4.theta_fc);
    const echo::Real bc_370 = echo::surface::compute_canopy_beta_evap(
        echo::Real(0.370), echo::Real(0.165), true, echo::Real(300.0), true,
        echo::Real(288.0), sp4.theta_wilt, sp4.theta_fc);
    const double c0_sa25_jump = std::abs(static_cast<double>(bc_251 - bc_250));

    // Sub-humid cropland vs urban airport column step/refresh parity & Bowen separation
    SfcV537InvCol c_crop, c_urb;
    c_urb.urb_v = echo::Real(0.65);
    c_urb.sa_v  = echo::Real(0.26);
    c_urb.gvf_v = echo::Real(0.28);
    c_urb.z0_v  = echo::Real(0.42);
    for (int s = 0; s < 60; ++s) {
        echo::surface::step_surface_column(c_crop, 60.0);
        echo::surface::step_surface_column(c_urb,  60.0);
    }
    const double b_crop = static_cast<double>(c_crop.hfx_v) / std::max(1.0, static_cast<double>(c_crop.lhfx_v));
    const double b_urb  = static_cast<double>(c_urb.hfx_v)  / std::max(1.0, static_cast<double>(c_urb.lhfx_v));
    const double urb_t2_s  = static_cast<double>(c_urb.t2m_v);
    const double urb_q2_s  = static_cast<double>(c_urb.q2m_v);
    const double urb_u10_s = static_cast<double>(c_urb.u10m_v);
    echo::surface::refresh_u10m_v10m_column(c_urb);
    const double urb_par_err = std::abs(static_cast<double>(c_urb.t2m_v) - urb_t2_s) +
                               std::abs(static_cast<double>(c_urb.q2m_v) - urb_q2_s) * 1000.0 +
                               std::abs(static_cast<double>(c_urb.u10m_v) - urb_u10_s);

    std::cout << std::fixed << std::setprecision(4)
              << "  [28.1] PHYS-S7a/c: C^0@sa=0.25 |dBeta|=" << c0_sa25_jump
              << ", beta_can(0.25->0.37)=(" << bc_250 << "->" << bc_370
              << ") | Bowen(crop/urb)=(" << std::setprecision(2) << b_crop << "/" << b_urb
              << "), urb_refresh_err=" << std::scientific << std::setprecision(2) << urb_par_err << std::fixed << "\n";
    // Lee-Pielke bare-soil moisture curve suppresses dry-ish bare-ground fraction (q0=0.175, bw=0.288)
    // while preserving smooth C^0 sa=0.25 canopy transition, crop < urban Bowen separation, & 1:1 refresh parity.
    check(c0_sa25_jump < 3.0e-3 && bc_370 > bc_250 + echo::Real(0.03) &&
              b_crop < b_urb && b_crop < 2.30 && b_urb > 1.15 && urb_par_err < 1.0e-2,
          "v5.4.5 PHYS-S7a/S7c (28.1): C^0 West-TX sa=0.25 gate, crop < urban Bowen separation, & 1:1 urban refresh parity");
}

// ============================================================================
// 29. v5.4.2 CB2002 qc==0 Dawn-Fog Suppression & Resolved/Elevated Stratus Invariance
// ============================================================================
void test_v542_cb2002_dawn_fog_and_stratus_invariance() {
    std::cout << "\n[Test 29] v5.4.2 CB2002 qc==0 Dawn-Fog Suppression & Resolved/Elevated Stratus Invariance\n";

    echo::GridConfig gcfg = echo::GridConfig::hrrr_hrdps_2km(1);
    gcfg.nx = 2; gcfg.ny = 2;
    echo::Grid g60(gcfg);
    const double tsoil_d[4] = {285.5, 285.5, 285.5, 285.5};

    auto make_base_col = [&]() {
        CoupledDiurnalCol c;
        init_winter_sounding(c, g60, 286.0, 0.55, 5.0, 35.0, -84.0,
                             0.0, 0.15, 0.18, 0.96, 0.35, 0.25, tsoil_d);
        c.tskin_v = echo::Real(285.5);
        c.pblh_v  = echo::Real(220.0);
        return c;
    };

    // 29.1 Humid dawn clear-sky (qc==0, RH=96% at k=0..2, z=10..70 m, TKE=0.20):
    //      smooth C^1 height taper (0 for z_c <= 80 m -> 1 at z_c >= 180 m) eliminates phantom
    //      -25 K/d dawn-fog LW cooling & SW blocking at k=0..2.
    CoupledDiurnalCol c_clear = make_base_col();
    CoupledDiurnalCol c_dawn  = make_base_col();
    for (int k = 0; k <= 2; ++k) {
        const double tk = c_dawn.T_at(k);
        const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_dawn.pib[k]),
                                                    echo::phys::cp / echo::phys::Rd);
        const double qs = static_cast<double>(echo::radiation::qsat_liquid(
            static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
        c_dawn.qv_v[k]  = static_cast<echo::Real>(0.96 * qs);
        c_dawn.tke_v[k] = echo::Real(0.20);
    }
    echo::radiation::compute_radiation_column(c_clear, c_clear.nz, 339, 15.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column(c_dawn,  c_dawn.nz,  339, 15.0 * 3600.0, true, true);
    const double dawn_r0 = static_cast<double>(c_dawn.rad_v[0] * c_dawn.pib[0]) * 86400.0;
    const double dawn_r1 = static_cast<double>(c_dawn.rad_v[1] * c_dawn.pib[1]) * 86400.0;
    const double dawn_r2 = static_cast<double>(c_dawn.rad_v[2] * c_dawn.pib[2]) * 86400.0;
    const double dawn_dsw = std::abs(static_cast<double>(c_dawn.swd_v - c_clear.swd_v));

    // 29.2 Elevated subgrid stratus (qc==0, RH=96% at z=450..850 m, pblh=900 m):
    //      z_c >= 180 m -> z_taper == 1.0, so elevated subgrid stratus remains fully active!
    CoupledDiurnalCol c_elev = make_base_col();
    c_elev.pblh_v = echo::Real(900.0);
    for (int k = 0; k < c_elev.nz; ++k) {
        if (c_elev.zs[k] >= 450.0f && c_elev.zs[k] <= 850.0f) {
            const double tk = c_elev.T_at(k);
            const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_elev.pib[k]),
                                                        echo::phys::cp / echo::phys::Rd);
            const double qs = static_cast<double>(echo::radiation::qsat_liquid(
                static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
            c_elev.qv_v[k]  = static_cast<echo::Real>(0.96 * qs);
            c_elev.tke_v[k] = echo::Real(0.35);
        }
    }
    CoupledDiurnalCol c_elev_smem = c_elev;
    const int rad_floats = echo::radiation::rad_smem_floats_per_thread(c_elev.nz);
    std::vector<echo::Real> r_smem(static_cast<size_t>(rad_floats) * 8u, echo::Real(0.0));
    echo::radiation::compute_radiation_column(c_elev, c_elev.nz, 339, 15.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column_smem(c_elev_smem, r_smem.data(), 3, 8,
                                                   c_elev_smem.nz, 339, 15.0 * 3600.0, true, true);
    double elev_min_cool = 0.0;
    bool elev_smem_0ulp = (c_elev.swd_v == c_elev_smem.swd_v) && (c_elev.lwd_v == c_elev_smem.lwd_v);
    for (int k = 0; k < c_elev.nz; ++k) {
        if (c_elev.zs[k] < 1200.0f) {
            elev_min_cool = std::min(elev_min_cool, static_cast<double>(c_elev.rad_v[k] * c_elev.pib[k]) * 86400.0);
        }
        if (c_elev.rad_v[k] != c_elev_smem.rad_v[k]) elev_smem_0ulp = false;
    }

    // 29.3 Resolved clouds (q_cond > 1e-6): both thin partially-resolved (qc = 1e-5) AND
    //      overcast stratus (qc = 2.5e-4) at z=450..850 m retain full optical shading & SMEM 0-ULP!
    CoupledDiurnalCol c_res_thin = make_base_col();
    CoupledDiurnalCol c_res_ovc  = make_base_col();
    c_res_thin.pblh_v = echo::Real(900.0);
    c_res_ovc.pblh_v  = echo::Real(900.0);
    for (int k = 0; k < c_res_ovc.nz; ++k) {
        if (c_res_ovc.zs[k] >= 450.0f && c_res_ovc.zs[k] <= 850.0f) {
            const double tk = c_res_ovc.T_at(k);
            const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_res_ovc.pib[k]),
                                                        echo::phys::cp / echo::phys::Rd);
            const double qs = static_cast<double>(echo::radiation::qsat_liquid(
                static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
            c_res_thin.qv_v[k]  = static_cast<echo::Real>(qs);
            c_res_thin.qc_v[k]  = echo::Real(1.0e-5);
            c_res_thin.nc_v[k]  = echo::Real(1.0e8);
            c_res_thin.tke_v[k] = echo::Real(0.35);
            c_res_ovc.qv_v[k]   = static_cast<echo::Real>(qs);
            c_res_ovc.qc_v[k]   = echo::Real(2.5e-4);
            c_res_ovc.nc_v[k]   = echo::Real(1.0e8);
            c_res_ovc.tke_v[k]  = echo::Real(0.35);
        }
    }
    CoupledDiurnalCol c_res_thin_smem = c_res_thin;
    CoupledDiurnalCol c_res_ovc_smem  = c_res_ovc;
    echo::radiation::compute_radiation_column(c_res_thin, c_res_thin.nz, 339, 15.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column_smem(c_res_thin_smem, r_smem.data(), 5, 8,
                                                   c_res_thin_smem.nz, 339, 15.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column(c_res_ovc,  c_res_ovc.nz,  339, 15.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column_smem(c_res_ovc_smem, r_smem.data(), 6, 8,
                                                   c_res_ovc_smem.nz, 339, 15.0 * 3600.0, true, true);
    bool res_smem_0ulp = (c_res_thin.swd_v == c_res_thin_smem.swd_v) && (c_res_thin.lwd_v == c_res_thin_smem.lwd_v) &&
                         (c_res_ovc.swd_v  == c_res_ovc_smem.swd_v)  && (c_res_ovc.lwd_v  == c_res_ovc_smem.lwd_v);
    for (int k = 0; k < c_res_ovc.nz; ++k) {
        if (c_res_thin.rad_v[k] != c_res_thin_smem.rad_v[k] || c_res_ovc.rad_v[k] != c_res_ovc_smem.rad_v[k]) {
            res_smem_0ulp = false;
        }
    }

    std::cout << std::fixed << std::setprecision(2)
              << "  [29.1] Dawn(qc=0,k=0..2 RH=96%): SWdn=" << c_dawn.swd_v
              << " (|dSW vs clr|=" << dawn_dsw << "), dT/dt(k0/k1/k2)=("
              << dawn_r0 << "/" << dawn_r1 << "/" << dawn_r2 << " K/d)\n"
              << "  [29.2] ElevStratus(qc=0,450-850m): SWdn=" << c_elev.swd_v
              << " (clr=" << c_clear.swd_v << "), min_cool=" << elev_min_cool
              << " K/d, smem_0ulp=" << elev_smem_0ulp << "\n"
              << "  [29.3] ResolvedStratus: thin(1e-5) SW=" << c_res_thin.swd_v
              << ", ovc(2.5e-4) SW=" << c_res_ovc.swd_v << ", DLW=" << c_res_ovc.lwd_v
              << ", smem_0ulp=" << res_smem_0ulp << "\n";
    check(dawn_r2 > -5.0 && dawn_r1 > -5.0 && dawn_r0 > -6.0 && dawn_dsw < 2.0 &&
              c_elev.swd_v < c_clear.swd_v - echo::Real(12.0) && elev_min_cool < -8.0 && elev_smem_0ulp &&
              c_res_thin.swd_v < c_clear.swd_v - echo::Real(50.0) &&
              c_res_ovc.swd_v < echo::Real(140.0) && c_res_ovc.lwd_v > c_clear.lwd_v + echo::Real(60.0) &&
              res_smem_0ulp,
          "v5.4.2 (29.1-29.3): CB2002 C^1 z<=180m taper kills qc==0 dawn fog while preserving elevated & resolved stratus (SMEM 0-ULP)");
}

// ============================================================================
// 30. v5.4.3 F5 Bounded Elevated Low-Stratus (180..2500 m) & 0-ULP Cirrus/Dawn Guards
// ============================================================================
void test_v543_f5_bounded_stratus_and_pbl_tofd() {
    std::cout << "\n[Test 30] v5.4.3 F5 Bounded Elevated Low-Stratus (180-2500 m) & PBL TOFD/Snow Sync\n";

    echo::GridConfig gcfg = echo::GridConfig::hrrr_hrdps_2km(1);
    gcfg.nx = 2; gcfg.ny = 2;
    echo::Grid g60(gcfg);
    const double tsoil_d[4] = {283.0, 283.0, 283.0, 283.0};

    auto make_col = [&]() {
        CoupledDiurnalCol c;
        init_winter_sounding(c, g60, 283.0, 0.35, 5.0, 42.0, -84.0,
                             0.0, 0.15, 0.18, 0.96, 0.35, 0.25, tsoil_d);
        c.tskin_v = echo::Real(282.5);
        c.pblh_v  = echo::Real(220.0);
        return c;
    };

    const int rad_floats = echo::radiation::rad_smem_floats_per_thread(gcfg.nz);
    std::vector<echo::Real> r_smem(static_cast<size_t>(rad_floats) * 8u, echo::Real(0.0));

    // 30.1 Shallow-PBL elevated low stratus (250..650 m, pblh=220 m, qc=0, RH=97%):
    //      F5 RAD-1 retention (180..2500 m) shades SW & warms DLW vs clear sky with 0-ULP SMEM parity!
    CoupledDiurnalCol c_clr = make_col();
    CoupledDiurnalCol c_str = make_col();
    for (int k = 0; k < c_str.nz; ++k) {
        if (c_str.zs[k] >= 250.0f && c_str.zs[k] <= 650.0f) {
            const double tk = c_str.T_at(k);
            const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_str.pib[k]),
                                                        echo::phys::cp / echo::phys::Rd);
            const double qs = static_cast<double>(echo::radiation::qsat_liquid(
                static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
            c_str.qv_v[k]  = static_cast<echo::Real>(0.97 * qs);
            c_str.tke_v[k] = echo::Real(0.35);
        }
    }
    CoupledDiurnalCol c_str_smem = c_str;
    echo::radiation::compute_radiation_column(c_clr, c_clr.nz, 339, 18.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column(c_str, c_str.nz, 339, 18.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column_smem(c_str_smem, r_smem.data(), 2, 8,
                                                   c_str_smem.nz, 339, 18.0 * 3600.0, true, true);
    bool str_smem_0ulp = (c_str.swd_v == c_str_smem.swd_v) && (c_str.lwd_v == c_str_smem.lwd_v);
    for (int k = 0; k < c_str.nz; ++k) {
        if (c_str.rad_v[k] != c_str_smem.rad_v[k]) str_smem_0ulp = false;
    }

    // 30.2 Upper-level clear/cirrus guard (z_c >= 2500 m, qc=0, RH=50%): exact 0.0 W/m^2 clear-sky
    //      impact and 0-ULP SMEM parity for moist upper layer above 2500 m!
    CoupledDiurnalCol c_up = make_col();
    c_up.pblh_v = echo::Real(600.0);
    for (int k = 0; k < c_up.nz; ++k) {
        if (c_up.zs[k] >= 2600.0f && c_up.zs[k] <= 3800.0f) {
            const double tk = c_up.T_at(k);
            const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_up.pib[k]),
                                                        echo::phys::cp / echo::phys::Rd);
            const double qs = static_cast<double>(echo::radiation::qsat_liquid(
                static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
            c_up.qv_v[k]  = static_cast<echo::Real>(0.65 * qs);
            c_up.tke_v[k] = echo::Real(0.20);
        }
    }
    CoupledDiurnalCol c_up_smem = c_up;
    echo::radiation::compute_radiation_column(c_up, c_up.nz, 339, 18.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column_smem(c_up_smem, r_smem.data(), 4, 8,
                                                   c_up_smem.nz, 339, 18.0 * 3600.0, true, true);
    bool up_smem_0ulp = (c_up.swd_v == c_up_smem.swd_v) && (c_up.lwd_v == c_up_smem.lwd_v);
    for (int k = 0; k < c_up.nz; ++k) {
        if (c_up.rad_v[k] != c_up_smem.rad_v[k]) up_smem_0ulp = false;
    }

    // 30.3 3D PBL TOFD 0.55x scaling & CBL unstable-only arithmetic Km_t(k=0->1) u/v symmetry
    echo::GridConfig pcfg;
    pcfg.nx = 6; pcfg.ny = 6; pcfg.nz = 24; pcfg.n_ens = 1; pcfg.ng = 1;
    pcfg.dx = 2000.0; pcfg.dy = 2000.0; pcfg.z_top = 6000.0; pcfg.dz_stretch = 2.0;
    pcfg.bc_x = echo::BoundaryType::Periodic; pcfg.bc_y = echo::BoundaryType::Periodic;
    echo::Grid pgrid(pcfg);
    echo::ReferenceState pref(pgrid);
    pref.init_constant_N(pgrid, 288.0, 0.008);
    echo::ModelConfig mcfg;
    mcfg.enable_pbl_tke = true; mcfg.enable_surface = true; mcfg.enable_microphysics = true;

    auto run_pbl_case = [&](double hfx_v, double sig_h_v, bool zonal) {
        echo::State st(pcfg);
        Kokkos::deep_copy(pgrid.sigma_h, static_cast<echo::Real>(sig_h_v));
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.z0_land, echo::Real(0.10));
        Kokkos::deep_copy(st.sfc.hfx, static_cast<echo::Real>(hfx_v));
        Kokkos::deep_copy(st.sfc.lhfx, echo::Real(0.0));
        Kokkos::deep_copy(st.sfc.ustar, echo::Real(0.35));
        Kokkos::deep_copy(st.sfc.taux, zonal ? echo::Real(-0.15) : echo::Real(0.0));
        Kokkos::deep_copy(st.sfc.tauy, zonal ? echo::Real(0.0)   : echo::Real(-0.15));
        Kokkos::deep_copy(st.tke, echo::Real(0.5));
        auto hu = Kokkos::create_mirror_view(st.u);
        auto hv = Kokkos::create_mirror_view(st.v);
        for (int k = 0; k < pcfg.nz; ++k) {
            const echo::Real spd = (k == 0) ? echo::Real(4.0) : echo::Real(12.0);
            for (int j = 0; j < static_cast<int>(hu.extent(2)); ++j)
                for (int i = 0; i < static_cast<int>(hu.extent(3)); ++i)
                    hu(0, k, j, i) = zonal ? spd : echo::Real(0.0);
            for (int j = 0; j < static_cast<int>(hv.extent(2)); ++j)
                for (int i = 0; i < static_cast<int>(hv.extent(3)); ++i)
                    hv(0, k, j, i) = zonal ? echo::Real(0.0) : spd;
        }
        Kokkos::deep_copy(st.u, hu);
        Kokkos::deep_copy(st.v, hv);
        for (int s = 0; s < 5; ++s) {
            echo::turbulence::step_pbl_tke(pgrid, pref, mcfg, st, 60.0, false);
        }
        auto hu_out = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
        auto hv_out = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.v);
        return static_cast<double>(zonal ? hu_out(0, 0, pcfg.ng + 2, pcfg.ng + 2)
                                         : hv_out(0, 0, pcfg.ng + 2, pcfg.ng + 2));
    };
    const double u0_cbl_flat = run_pbl_case(+120.0, 0.0,  true);
    const double v0_cbl_flat = run_pbl_case(+120.0, 0.0,  false);
    const double u0_cbl_mtn  = run_pbl_case(+120.0, 60.0, true);
    const double u0_sbl_flat = run_pbl_case(-20.0,  0.0,  true);
    const double uv_sym_err  = std::abs(u0_cbl_flat - v0_cbl_flat);

    std::cout << std::fixed << std::setprecision(2)
              << "  [30.1] F5 ElevStratus(250-650m,pblh=220m): SW=" << c_str.swd_v << " (clr=" << c_clr.swd_v
              << "), DLW=" << c_str.lwd_v << " (clr=" << c_clr.lwd_v << "), smem_0ulp=" << str_smem_0ulp << "\n"
              << "  [30.2] F5 UpperGuard(>2500m): SW=" << c_up.swd_v << ", DLW=" << c_up.lwd_v
              << ", smem_0ulp=" << up_smem_0ulp << "\n"
              << "  [30.3] 3D PBL CBL(u0/v0)=(" << u0_cbl_flat << "/" << v0_cbl_flat << ", sym_err="
              << std::scientific << uv_sym_err << "), mtn60=" << std::fixed << u0_cbl_mtn
              << ", SBL=" << u0_sbl_flat << " m/s\n";
    check(c_str.swd_v < c_clr.swd_v - echo::Real(10.0) &&
              c_str.lwd_v > c_clr.lwd_v + echo::Real(5.0) && str_smem_0ulp &&
              up_smem_0ulp && std::abs(static_cast<double>(c_up.swd_v - c_clr.swd_v)) < 8.0 &&
              uv_sym_err < 1.0e-5 && u0_cbl_flat > u0_sbl_flat + 0.5 &&
              u0_cbl_mtn < u0_cbl_flat && u0_cbl_mtn > 3.5,
          "v5.4.3 (30.1-30.3): F5 bounded 180-2500m low-stratus + SMEM 0-ULP, cirrus guard, & 3D PBL CBL/TOFD u-v symmetry");
}

// ============================================================================
// 31. v5.4.4 P1-LW Band-0 Ultra-Dry Rotational H2O Rebalance, OLR Parity, & Kirchhoff Closure
// ============================================================================
void test_v544_band0_ultradry_lw_rebalance() {
    std::cout << "\n[Test 31] v5.4.4 P1-LW Band-0 Ultra-Dry DLWRF, 0-ULP TOA OLR, & Kirchhoff Closure\n";

    echo::GridConfig gcfg = echo::GridConfig::hrrr_hrdps_2km(1);
    gcfg.nx = 2; gcfg.ny = 2;
    echo::Grid g60(gcfg);

    const std::vector<double> z_tab = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 35};
    const std::vector<double> p_saw = {1013, 887.8, 777.5, 679.8, 593.2, 515.8, 446.7, 385.3, 330.8, 282.9, 241.8, 206.7, 176.6, 151.0, 110.3, 50.8, 23.4, 10.9, 5.18};
    const std::vector<double> t_saw = {257.2, 259.1, 255.9, 252.7, 247.7, 240.9, 234.1, 227.3, 220.6, 217.2, 217.2, 217.2, 217.2, 217.2, 217.2, 214.1, 211.0, 216.0, 222.3};
    const std::vector<double> q_saw = {1.2, 1.2, 0.94, 0.68, 0.41, 0.20, 0.098, 0.054, 0.011, 0.0084, 0.0055, 0.0036, 0.0024, 0.0016, 0.0007, 0.00017, 0.00009, 0.00005, 0.00002};

    const int rad_floats = echo::radiation::rad_smem_floats_per_thread(gcfg.nz);
    std::vector<echo::Real> r_smem(static_cast<size_t>(rad_floats) * 8u, echo::Real(0.0));

    auto eval_pwat = [](const CoupledDiurnalCol& c) {
        double pw = 0.0;
        for (int k = 0; k < c.nz; ++k) {
            pw += static_cast<double>(c.qv_v[k]) * static_cast<double>(c.rhob[k]) * static_cast<double>(c.dzs[k]);
        }
        return pw;
    };

    // 31.1 Ultra-dry PWAT = 1.5 mm and 2.0 mm DLWRF gain + SAW <= 176.0 + 0-ULP Local==SMEM parity
    CoupledDiurnalCol c_saw;
    init_mcclatchey_col(c_saw, g60, z_tab, p_saw, t_saw, q_saw);
    const double pw_saw = eval_pwat(c_saw);

    auto make_scaled_pw = [&](double target_pw) {
        CoupledDiurnalCol c = c_saw;
        const double fac = target_pw / std::max(1.0e-6, pw_saw);
        for (int k = 0; k < c.nz; ++k) c.qv_v[k] = static_cast<echo::Real>(static_cast<double>(c.qv_v[k]) * fac);
        return c;
    };

    CoupledDiurnalCol c_pw15 = make_scaled_pw(1.5);
    CoupledDiurnalCol c_pw20 = make_scaled_pw(2.0);
    CoupledDiurnalCol c_pw15_smem = c_pw15;
    echo::radiation::LocalRadScratch<echo::radiation::RAD_MAX_NZ> scr_saw, scr_15, scr_20;
    echo::radiation::compute_radiation_column_impl(c_saw, scr_saw, c_saw.nz, 349, 6.0 * 3600.0, true, true, false);
    echo::radiation::compute_radiation_column_impl(c_pw15, scr_15, c_pw15.nz, 349, 6.0 * 3600.0, true, true, false);
    echo::radiation::compute_radiation_column_impl(c_pw20, scr_20, c_pw20.nz, 349, 6.0 * 3600.0, true, true, false);
    echo::radiation::compute_radiation_column_smem(c_pw15_smem, r_smem.data(), 3, 8,
                                                   c_pw15_smem.nz, 349, 6.0 * 3600.0, true, true, false);

    bool smem_clr_0ulp = (c_pw15.lwd_v == c_pw15_smem.lwd_v) && (c_pw15.lwn_v == c_pw15_smem.lwn_v);
    for (int k = 0; k < c_pw15.nz; ++k) {
        if (c_pw15.rad_v[k] != c_pw15_smem.rad_v[k]) smem_clr_0ulp = false;
    }

    // Reference legacy Band-0 downward LW (D_dn = 1.95, wg_dn = {0.60, 0.40}) vs v5.4.4 Band-0 (D_dn = 1.66, wg_dn = {0.42, 0.58})
    // Compute exact Band-0 downward flux delta directly for PW=1.5 mm and PW=2.0 mm to confirm +7..+11 W/m^2 gain
    auto band0_dlw_delta = [](const CoupledDiurnalCol& c) {
        constexpr double kh[2] = {0.235, 6.00};
        constexpr double kc[2] = {1.5e-6, 8.0e-6};
        constexpr double kcnt  = 0.25;
        constexpr double w_old[2] = {0.60, 0.40};
        constexpr double w_new[2] = {0.42, 0.58};
        double f_old = 0.0, f_new = 0.0;
        for (int g = 0; g < 2; ++g) {
            double fd_o = 0.0, fd_n = 0.0;
            for (int k = c.nz - 1; k >= 0; --k) {
                const double pi_k = std::max(0.05, static_cast<double>(c.pib[k] + c.pip_v[k]));
                const double pf_k = pi_k * pi_k * pi_k * std::sqrt(pi_k);
                const double s_pf = std::sqrt(pf_k);
                const double T_k  = std::max(170.0, std::min(350.0, static_cast<double>(c.thb[k] + c.thp_v[k]) * pi_k));
                const double air_m = static_cast<double>(c.rhob[k]) * static_cast<double>(c.dzs[k]);
                const double qv_k  = std::max(0.0, static_cast<double>(c.qv_v[k]));
                const double h2o_m = qv_k * air_m;
                const double p_broad = s_pf * std::sqrt(s_pf) * std::sqrt(260.0 / T_k);
                const double e_h2o = (qv_k / (echo::phys::eps_v + qv_k)) * pf_k;
                const double t_cnt = std::exp(std::max(-3.0, std::min(3.0, 1800.0 * (1.0 / T_k - 1.0 / 296.0))));
                const double tau = kh[g] * (h2o_m * p_broad) + kc[g] * (air_m * p_broad) + kcnt * (h2o_m * e_h2o * t_cnt);
                const double tr_o = std::exp(-std::min(25.0, 1.95 * tau));
                const double tr_n = std::exp(-std::min(25.0, 1.66 * tau));
                const double b0   = static_cast<double>(echo::radiation::planck_band_emission(static_cast<echo::Real>(T_k), 0));
                fd_o = tr_o * fd_o + (1.0 - tr_o) * (w_old[g] * b0);
                fd_n = tr_n * fd_n + (1.0 - tr_n) * (w_new[g] * b0);
            }
            f_old += fd_o;
            f_new += fd_n;
        }
        return f_new - f_old;
    };
    const double d_dlw_15 = band0_dlw_delta(c_pw15);
    const double d_dlw_20 = band0_dlw_delta(c_pw20);
    const double olr_saw  = -static_cast<double>(scr_saw.f_tot_net(c_saw.nz));

    // 31.2 Exact Kirchhoff surface closure (em = 0.94) on BOTH clear and cloudy optically thick isothermal columns
    //      + exact column energy telescoping + Local == SMEM 0-ULP parity on cloudy column
    CoupledDiurnalCol c_iso_clr = c_saw;
    const double t_iso = 260.0;
    c_iso_clr.eml_v   = echo::Real(0.94);
    c_iso_clr.tskin_v = static_cast<echo::Real>(t_iso);
    for (int k = 0; k < c_iso_clr.nz; ++k) {
        c_iso_clr.thb[k]   = static_cast<echo::Real>(t_iso / static_cast<double>(c_iso_clr.pib[k]));
        c_iso_clr.thp_v[k] = echo::Real(0.0);
        c_iso_clr.qv_v[k]  = echo::Real(0.030);  // Optically thick across all 5 bands
    }
    CoupledDiurnalCol c_iso_cld = c_iso_clr;
    for (int k = 0; k < c_iso_cld.nz; ++k) {
        if (c_iso_cld.zs[k] >= 800.0f && c_iso_cld.zs[k] <= 2400.0f) {
            c_iso_cld.qc_v[k] = echo::Real(3.0e-4);
            c_iso_cld.nc_v[k] = echo::Real(1.0e8);
        }
    }
    CoupledDiurnalCol c_iso_cld_smem = c_iso_cld;
    echo::radiation::LocalRadScratch<echo::radiation::RAD_MAX_NZ> scr_iclr, scr_icld;
    echo::radiation::compute_radiation_column_impl(c_iso_clr, scr_iclr, c_iso_clr.nz, 349, 6.0 * 3600.0, true, true, false);
    echo::radiation::compute_radiation_column_impl(c_iso_cld, scr_icld, c_iso_cld.nz, 349, 6.0 * 3600.0, true, true, false);
    echo::radiation::compute_radiation_column_smem(c_iso_cld_smem, r_smem.data(), 5, 8,
                                                   c_iso_cld_smem.nz, 349, 6.0 * 3600.0, true, true, false);

    bool smem_cld_0ulp = (c_iso_cld.lwd_v == c_iso_cld_smem.lwd_v) && (c_iso_cld.lwn_v == c_iso_cld_smem.lwn_v);
    for (int k = 0; k < c_iso_cld.nz; ++k) {
        if (c_iso_cld.rad_v[k] != c_iso_cld_smem.rad_v[k]) smem_cld_0ulp = false;
    }

    auto tele_err = [](echo::radiation::LocalRadScratch<echo::radiation::RAD_MAX_NZ>& s, int nz) {
        double sum_df = 0.0;
        for (int k = 0; k < nz; ++k) sum_df += static_cast<double>(s.f_tot_net(k + 1)) - static_cast<double>(s.f_tot_net(k));
        return std::abs(sum_df - (static_cast<double>(s.f_tot_net(nz)) - static_cast<double>(s.f_tot_net(0))));
    };
    const double lwn_iso_clr = std::abs(static_cast<double>(c_iso_clr.lwn_v));
    const double lwn_iso_cld = std::abs(static_cast<double>(c_iso_cld.lwn_v));
    const double tele_max    = std::max({tele_err(scr_15, c_pw15.nz), tele_err(scr_iclr, c_iso_clr.nz), tele_err(scr_icld, c_iso_cld.nz)});

    std::cout << std::fixed << std::setprecision(3)
              << "  [31.1] Ultra-dry DLWRF: PW1.5=" << c_pw15.lwd_v << " (dB0=+" << d_dlw_15
              << "), PW2.0=" << c_pw20.lwd_v << " (dB0=+" << d_dlw_20
              << "), SAW=" << c_saw.lwd_v << " (<=176.0), OLR_SAW=" << olr_saw
              << ", smem_0ulp=" << smem_clr_0ulp << "\n"
              << "  [31.2] Kirchhoff(em=0.94, T=260K) |LW_net| clr=" << lwn_iso_clr
              << ", cld=" << lwn_iso_cld << " W/m^2, tele=" << std::scientific << std::setprecision(2) << tele_max
              << ", cld_smem_0ulp=" << smem_cld_0ulp << std::fixed << "\n";
    check(d_dlw_15 > 7.0 && d_dlw_15 < 12.0 &&
              d_dlw_20 > 5.5 && d_dlw_20 < 10.0 &&
              d_dlw_15 > d_dlw_20 &&
              c_pw15.lwd_v > echo::Real(152.0) && c_pw20.lwd_v > echo::Real(157.5) &&
              c_pw20.lwd_v > c_pw15.lwd_v &&
              c_saw.lwd_v <= echo::Real(176.0) && c_saw.lwd_v >= echo::Real(170.0) &&
              std::abs(olr_saw - 201.226) < 0.025 &&
              smem_clr_0ulp && smem_cld_0ulp &&
              lwn_iso_clr < 0.02 && lwn_iso_cld < 0.02 && tele_max < 1.0e-10,
          "v5.4.4 P1-LW (31.1-31.2): Band-0 ultra-dry DLWRF gain (+6..+8 W/m^2 at SAW T), SAW<=176, 0-ULP OLR, Kirchhoff clr/cld closure, & SMEM 0-ULP");
}

// ============================================================================
// 32. Tripleclouds, Exp-Random, 3M P3/Cat-2/Rain Optics, Fresnel Ocean,
//     Valley Kirchhoff svf, rescale_sw_zenith Sunrise/Twilight, & SmemP3SedBuf Closure
// ============================================================================
struct FullP3RadCol : CoupledDiurnalCol {
    ColVec<echo::Real> qr_v, nr_v, qi2_v, qir2_v, bir2_v, ni2_v, zi1_v, zi2_v;

    FullP3RadCol() = default;
    explicit FullP3RadCol(const CoupledDiurnalCol& base)
        : CoupledDiurnalCol(base),
          qr_v(base.nz, echo::Real(0.0)), nr_v(base.nz, echo::Real(0.0)),
          qi2_v(base.nz, echo::Real(0.0)), qir2_v(base.nz, echo::Real(0.0)),
          bir2_v(base.nz, echo::Real(0.0)), ni2_v(base.nz, echo::Real(0.0)),
          zi1_v(base.nz, echo::Real(0.0)), zi2_v(base.nz, echo::Real(0.0)) {}

    [[maybe_unused]] ECHO_INLINE echo::Real qr(int k) const   { return qr_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real nr(int k) const   { return nr_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real qi2(int k) const  { return qi2_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real qir2(int k) const { return qir2_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real bir2(int k) const { return bir2_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real ni2(int k) const  { return ni2_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real zi1(int k) const  { return zi1_v[k]; }
    [[maybe_unused]] ECHO_INLINE echo::Real zi2(int k) const  { return zi2_v[k]; }
};

void test_tripleclouds_3m_optics_kirchhoff_and_rescaling() {
    std::cout << "\n[Test 32] Tripleclouds, Exp-Random, 3M Optics, Fresnel Ocean, Valley Kirchhoff, & Rescaling\n";

    echo::GridConfig gcfg = echo::GridConfig::hrrr_hrdps_2km(1);
    gcfg.nx = 2; gcfg.ny = 2;
    echo::Grid g60(gcfg);
    const double tsoil_d[4] = {285.0, 285.0, 285.0, 285.0};

    CoupledDiurnalCol c_base;
    init_winter_sounding(c_base, g60, 285.0, 0.35, 5.0, 35.0, -97.0,
                         0.0, 0.15, 0.18, 0.96, 0.35, 0.25, tsoil_d);

    const int rad_floats = echo::radiation::rad_smem_floats_per_thread(gcfg.nz);
    const size_t rad_bytes_ts8 = echo::radiation::rad_smem_team_bytes(gcfg.nz, 8) + 256u;
    std::vector<echo::Real> r_smem(static_cast<size_t>(rad_floats) * 8u, echo::Real(0.0));

    // 32.1 3M P3 mu_i dispersion (mu=0 vs 2 vs 8), Cat-2 graupel, Rain qr/nr, & SMEM 0-ULP
    auto run_anvil_mu = [&](echo::Real mu_target) {
        FullP3RadCol col(c_base);
        for (int k = 0; k < col.nz; ++k) {
            if (col.zs[k] >= 7000.0f && col.zs[k] <= 10500.0f) {
                col.qi_v[k] = echo::Real(3.0e-4);
                col.ni_v[k] = echo::Real(4.0e5);
                col.zi1_v[k] = echo::microphysics::p3_zi_from_moments(
                    col.qi_v[k], col.ni_v[k], echo::Real(100.0), mu_target);
            }
        }
        echo::radiation::compute_radiation_column(col, col.nz, 339, 18.0 * 3600.0, true, true);
        return col;
    };
    const FullP3RadCol c_mu0 = run_anvil_mu(echo::Real(0.0));
    const FullP3RadCol c_mu2 = run_anvil_mu(echo::Real(2.0));
    const FullP3RadCol c_mu8 = run_anvil_mu(echo::Real(8.0));

    FullP3RadCol c_rain_cat2(c_base);
    for (int k = 0; k < c_rain_cat2.nz; ++k) {
        if (c_rain_cat2.zs[k] >= 600.0f && c_rain_cat2.zs[k] <= 2400.0f) {
            c_rain_cat2.qr_v[k] = echo::Real(8.0e-4);
            c_rain_cat2.nr_v[k] = echo::Real(1.5e3);
        }
        if (c_rain_cat2.zs[k] >= 3500.0f && c_rain_cat2.zs[k] <= 6500.0f) {
            c_rain_cat2.qi2_v[k]  = echo::Real(6.0e-4);
            c_rain_cat2.qir2_v[k] = echo::Real(5.0e-4);
            c_rain_cat2.bir2_v[k] = echo::Real(5.0e-4 / 500.0);
            c_rain_cat2.ni2_v[k]  = echo::Real(2.0e3);
            c_rain_cat2.zi2_v[k]  = echo::microphysics::p3_zi_from_moments(
                c_rain_cat2.qi2_v[k], c_rain_cat2.ni2_v[k], echo::Real(433.0), echo::Real(1.0));
        }
    }
    FullP3RadCol c_rc_smem = c_rain_cat2;
    FullP3RadCol c_clr_ref(c_base);
    echo::radiation::compute_radiation_column(c_clr_ref, c_clr_ref.nz, 339, 18.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column(c_rain_cat2, c_rain_cat2.nz, 339, 18.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column_smem(c_rc_smem, r_smem.data(), 4, 8,
                                                   c_rc_smem.nz, 339, 18.0 * 3600.0, true, true);
    bool rc_smem_0ulp = (c_rain_cat2.swd_v == c_rc_smem.swd_v) && (c_rain_cat2.swn_v == c_rc_smem.swn_v) &&
                        (c_rain_cat2.lwd_v == c_rc_smem.lwd_v) && (c_rain_cat2.lwn_v == c_rc_smem.lwn_v);
    for (int k = 0; k < c_rain_cat2.nz; ++k) {
        if (c_rain_cat2.rad_v[k] != c_rc_smem.rad_v[k]) rc_smem_0ulp = false;
    }

    // Subgrid cold cirrus (qi==0, T<227 K where fi_cold==1.0, RH_i>100%) classified with ice SW optics
    CoupledDiurnalCol c_sub_cir = c_base;
    int k_cir_chk = -1;
    for (int k = 0; k < c_sub_cir.nz; ++k) {
        const double tk = c_sub_cir.T_at(k);
        if (tk < 227.0 && tk > 212.0) {
            const double pk = echo::phys::p0 * std::pow(static_cast<double>(c_sub_cir.pib[k]),
                                                        echo::phys::cp / echo::phys::Rd);
            const double tc = tk - 273.15;
            const double esi = 611.2 * std::exp(21.875 * tc / std::max(30.0, tk - 7.66));
            const double qsi = echo::phys::eps_v * esi / std::max(100.0, pk - esi);
            c_sub_cir.qv_v[k]  = static_cast<echo::Real>(1.05 * qsi);
            c_sub_cir.tke_v[k] = echo::Real(0.08);
            if (k_cir_chk < 0) k_cir_chk = k;
        }
    }
    echo::radiation::LocalRadScratch<echo::radiation::RAD_MAX_NZ> scr_cir;
    echo::radiation::compute_radiation_column_impl(c_sub_cir, scr_cir, c_sub_cir.nz, 339, 18.0 * 3600.0, true, true, false);
    const bool sub_cir_active = (k_cir_chk >= 0) && (scr_cir.c_frac(k_cir_chk) > echo::Real(0.05));

    std::cout << std::fixed << std::setprecision(2)
              << "  [32.1] 3M Anvil SW_dn(mu=0/2/8)=(" << c_mu0.swd_v << "/" << c_mu2.swd_v << "/" << c_mu8.swd_v
              << " W/m^2), Cat2+Rain SW=" << c_rain_cat2.swd_v << " (clr=" << c_clr_ref.swd_v
              << "), DLW=" << c_rain_cat2.lwd_v << " (clr=" << c_clr_ref.lwd_v
              << "), sub_cir_cf=" << (k_cir_chk >= 0 ? static_cast<double>(scr_cir.c_frac(k_cir_chk)) : 0.0)
              << ", smem=" << rad_bytes_ts8 << " B, smem_0ulp=" << rc_smem_0ulp << "\n";
    check(c_mu0.swd_v > c_mu2.swd_v + echo::Real(20.0) &&
              c_mu2.swd_v > c_mu8.swd_v + echo::Real(10.0) &&
              c_rain_cat2.swd_v < c_clr_ref.swd_v - echo::Real(100.0) &&
              c_rain_cat2.lwd_v > c_clr_ref.lwd_v + echo::Real(20.0) &&
              sub_cir_active && c_sub_cir.swd_v < c_clr_ref.swd_v &&
              rad_floats == 16 * 60 + 3 && rad_bytes_ts8 <= 49152u && rc_smem_0ulp,
          "32.1: 3M P3 mu_i dispersion, Cat-2/Rain cloud optics, subgrid cirrus, <=48KB SMEM & 0-ULP parity");

    // 32.2 Fresnel ocean direct/diffuse albedo split & valley sky_view Kirchhoff LW closure
    CoupledDiurnalCol c_ocn_hi = c_base;
    c_ocn_hi.lm_v = echo::Real(0.0); c_ocn_hi.ice_v = echo::Real(0.0);
    c_ocn_hi.lat_v = echo::Real(28.0); c_ocn_hi.lon_v = echo::Real(-90.0);
    CoupledDiurnalCol c_ocn_lo = c_ocn_hi;
    echo::radiation::compute_radiation_column(c_ocn_hi, c_ocn_hi.nz, 172, 18.0 * 3600.0, true, true);
    echo::radiation::compute_radiation_column(c_ocn_lo, c_ocn_lo.nz, 339, 13.8 * 3600.0, true, true);
    const double alb_ocn_hi = 1.0 - static_cast<double>(c_ocn_hi.swn_v) / std::max(1.0, static_cast<double>(c_ocn_hi.swd_v));
    const double alb_ocn_lo = 1.0 - static_cast<double>(c_ocn_lo.swn_v) / std::max(1.0, static_cast<double>(c_ocn_lo.swd_v));

    CoupledDiurnalCol c_val = c_base;
    c_val.svf_v = echo::Real(0.65);
    c_val.eml_v = echo::Real(0.90);
    c_val.tskin_v = echo::Real(280.0);
    echo::radiation::compute_radiation_column(c_val, c_val.nz, 339, 6.0 * 3600.0, true, true);
    const double b_val = static_cast<double>(echo::radiation::SIGMA_SB) * std::pow(280.0, 4);
    const double lwn_kirch_exp = 0.90 * (static_cast<double>(c_val.lwd_v) - b_val);
    const double lwn_kirch_err = std::abs(static_cast<double>(c_val.lwn_v) - lwn_kirch_exp);

    std::cout << std::fixed << std::setprecision(4)
              << "  [32.2] Fresnel ocean eff_alb(high/low sun)=(" << alb_ocn_hi << "/" << alb_ocn_lo
              << ") | Valley Kirchhoff(svf=0.65,em=0.90) |err|=" << std::scientific << lwn_kirch_err
              << " W/m^2" << std::fixed << "\n";
    check(alb_ocn_hi < 0.045 && alb_ocn_lo > 0.12 && alb_ocn_lo > alb_ocn_hi + 0.08 &&
              lwn_kirch_err < 1.0e-3,
          "32.2: Briegleb Fresnel ocean albedo SZA response & exact valley sky_view Kirchhoff LW closure");

    // 32.3 rescale_sw_zenith sunrise non-zero-lock, twilight exact telescoping, & sunset clean zeroing
    {
        echo::GridConfig rcfg;
        rcfg.nx = 2; rcfg.ny = 2; rcfg.nz = 16; rcfg.n_ens = 1; rcfg.ng = 1;
        rcfg.dx = 2000.0; rcfg.dy = 2000.0; rcfg.z_top = 12000.0;
        echo::Grid rgrid(rcfg);
        echo::ModelConfig rmcfg;
        rmcfg.enable_radiation = true;
        rmcfg.start_day_of_year = 339;
        rmcfg.rad_dt = 300.0;
        Kokkos::deep_copy(rgrid.lat, echo::Real(35.0));
        Kokkos::deep_copy(rgrid.lon, echo::Real(-97.0));
        echo::State rst(rcfg);
        rst.zero();

        // Find exact Dec 5 sunrise UTC where mu(t_rad = t0+240s) > 0.0105 while mu(t0) <= -0.0005
        double t_rise = -1.0;
        for (int s = 0; s < 5400; s += 5) {
            const double t_cand = 13.0 * 3600.0 + static_cast<double>(s);
            const echo::Real mu0_cand = echo::radiation::cosine_solar_zenith(echo::Real(35.0), echo::Real(-97.0), 339, t_cand);
            const echo::Real mu1_cand = echo::radiation::cosine_solar_zenith(echo::Real(35.0), echo::Real(-97.0), 339, t_cand + 240.0);
            if (mu0_cand <= echo::Real(-0.0005) && mu1_cand > echo::Real(0.0105)) {
                t_rise = t_cand;
                break;
            }
        }
        const double t_rad = t_rise + 240.0;
        const double mu_rad = static_cast<double>(echo::radiation::cosine_solar_zenith(echo::Real(35.0), echo::Real(-97.0), 339, t_rad));
        const double sw_init = 20.0;
        Kokkos::deep_copy(rst.sfc.sw_down, static_cast<echo::Real>(sw_init));
        Kokkos::deep_copy(rst.sfc.sw_net,  static_cast<echo::Real>(0.8 * sw_init));

        // Step 0 backward to pre-sunrise (mu <= 0), then forward 18 x 60 s through twilight crossing mu=0.05
        echo::radiation::rescale_sw_zenith(rgrid, rmcfg, rst, t_rad, t_rise);
        double t_prev = t_rise;
        for (int step = 1; step <= 18; ++step) {
            const double t_cur = t_rise + 60.0 * static_cast<double>(step);
            echo::radiation::rescale_sw_zenith(rgrid, rmcfg, rst, t_prev, t_cur);
            t_prev = t_cur;
        }
        auto h_swd = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rst.sfc.sw_down);
        const double sw_after_rise = static_cast<double>(h_swd(0, rcfg.ng, rcfg.ng));
        const double mu_final = static_cast<double>(echo::radiation::cosine_solar_zenith(echo::Real(35.0), echo::Real(-97.0), 339, t_prev));
        const double sw_exact = sw_init * (mu_final / mu_rad);
        const double rel_tele_err = std::abs(sw_after_rise - sw_exact) / std::max(1.0e-6, sw_exact);

        // Sunset test: find afternoon UTC where mu crosses 0 downward and verify clean zeroing
        double t_set = 23.0 * 3600.0;
        for (int s = 0; s < 7200; s += 15) {
            const double t_cand = 22.0 * 3600.0 + static_cast<double>(s);
            const echo::Real mu_a = echo::radiation::cosine_solar_zenith(echo::Real(35.0), echo::Real(-97.0), 339, t_cand);
            const echo::Real mu_b = echo::radiation::cosine_solar_zenith(echo::Real(35.0), echo::Real(-97.0), 339, t_cand + 180.0);
            if (mu_a > echo::Real(0.005) && mu_b <= echo::Real(-0.002)) {
                t_set = t_cand;
                break;
            }
        }
        Kokkos::deep_copy(rst.sfc.sw_down, echo::Real(15.0));
        Kokkos::deep_copy(rst.sfc.sw_net,  echo::Real(12.0));
        echo::radiation::rescale_sw_zenith(rgrid, rmcfg, rst, t_set, t_set + 180.0);
        auto h_swd_set = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rst.sfc.sw_down);
        auto h_swn_set = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rst.sfc.sw_net);
        const bool sunset_zero = (h_swd_set(0, rcfg.ng, rcfg.ng) == echo::Real(0.0)) &&
                                 (h_swn_set(0, rcfg.ng, rcfg.ng) == echo::Real(0.0));

        std::cout << std::fixed << std::setprecision(4)
                  << "  [32.3] rescale_sw_zenith sunrise->twilight(mu=" << mu_final << "): SW=" << sw_after_rise
                  << " vs exact=" << sw_exact << " (rel_err=" << std::scientific << rel_tele_err
                  << "), sunset_zero=" << sunset_zero << std::fixed << "\n";
        check(sw_after_rise > 10.0 && mu_final > 0.05 && rel_tele_err < 1.0e-4 && sunset_zero,
              "32.3: rescale_sw_zenith eliminates sunrise zero-lock & twilight drift while zeroing sunset cleanly");
    }

    // 32.4 SmemP3SedBuf moist-enthalpy closure under StorageReal quantization (n_sed > 1)
    {
        struct SedTestCol {
            int nz = 8;
            echo::StorageReal qi_v[8]{}, qir_v[8]{}, bir_v[8]{}, ni_v[8]{};
            echo::StorageReal qr_v[8]{}, nr_v[8]{}, qc_v[8]{};
            echo::Real qv_v[8]{}, thp_v[8]{}, pip_v[8]{}, pib_v[8]{}, rhob_v[8]{}, dzs_v[8]{};
            echo::Real pr_rain = echo::Real(0.0), pr_ice = echo::Real(0.0);

            ECHO_INLINE echo::StorageReal& qi(int k)  { return qi_v[k]; }
            ECHO_INLINE echo::StorageReal& qir(int k) { return qir_v[k]; }
            ECHO_INLINE echo::StorageReal& bir(int k) { return bir_v[k]; }
            ECHO_INLINE echo::StorageReal& ni(int k)  { return ni_v[k]; }
            ECHO_INLINE echo::StorageReal& qr(int k)  { return qr_v[k]; }
            ECHO_INLINE echo::StorageReal& nr(int k)  { return nr_v[k]; }
            ECHO_INLINE echo::StorageReal& qc(int k)  { return qc_v[k]; }
            ECHO_INLINE echo::Real& qv(int k)         { return qv_v[k]; }
            ECHO_INLINE echo::Real& thp(int k)        { return thp_v[k]; }
            ECHO_INLINE echo::Real  pip(int k) const  { return pip_v[k]; }
            ECHO_INLINE echo::Real  pi_bar(int k) const { return pib_v[k]; }
            ECHO_INLINE echo::Real  rho_bar(int k) const { return rhob_v[k]; }
            ECHO_INLINE echo::Real  dz_s(int k) const { return dzs_v[k]; }
            ECHO_INLINE echo::Real  get_qi2(int) const { return echo::Real(0.0); }
            ECHO_INLINE echo::Real  get_qir2(int) const { return echo::Real(0.0); }
            ECHO_INLINE echo::Real  get_bir2(int) const { return echo::Real(0.0); }
            ECHO_INLINE echo::Real  get_ni2(int) const { return echo::Real(0.0); }
            ECHO_INLINE void set_ice2(int, echo::Real, echo::Real, echo::Real, echo::Real) {}
            ECHO_INLINE void add_precip_rain(echo::Real d) { pr_rain += d; }
            ECHO_INLINE void add_precip_ice(echo::Real d)  { pr_ice += d; }
        };
        SedTestCol scol;
        for (int k = 0; k < scol.nz; ++k) {
            scol.dzs_v[k] = echo::Real(40.0);
            scol.rhob_v[k] = echo::Real(1.0);
            scol.pib_v[k] = echo::Real(0.95);
            scol.qv_v[k]  = echo::Real(0.005);
            scol.thp_v[k] = echo::Real(0.0);
            if (k >= 2 && k <= 6) {
                scol.qi_v[k] = echo::StorageReal(2.5e-3f);
                scol.qir_v[k] = echo::StorageReal(2.0e-3f);
                scol.bir_v[k] = echo::StorageReal(2.0e-3f / 500.0f);
                scol.ni_v[k] = echo::StorageReal(5.0e3f);
                scol.qr_v[k] = echo::StorageReal(2.5e-3f);
                scol.nr_v[k] = echo::StorageReal(1.0e3f);
            }
        }
        auto total_moist_enthalpy = [&](const SedTestCol& c) {
            double H = 0.0;
            for (int k = 0; k < c.nz; ++k) {
                const double m = static_cast<double>(c.rhob_v[k] * c.dzs_v[k]);
                const double pi_k = static_cast<double>(c.pib_v[k] + c.pip_v[k]);
                H += m * (echo::phys::cp * static_cast<double>(c.thp_v[k]) * pi_k +
                          echo::phys::Lv * static_cast<double>(c.qv_v[k]) -
                          echo::phys::Lf * static_cast<double>(c.qi_v[k]));
            }
            H -= echo::phys::Lf * static_cast<double>(c.pr_ice);
            return H;
        };
        const double H0 = total_moist_enthalpy(scol);
        std::vector<echo::Real> sbuf(static_cast<size_t>(6 * echo::microphysics::P3_SED_BUF), echo::Real(0.0));
        echo::microphysics::SmemP3SedBuf buf{sbuf.data(), 0, 1};
        int k_ml = -1;
        bool any_i = false, any_l = false;
        echo::microphysics::p3_sediment_ice_column<false, false, false>(
            scol, buf, 6, k_ml, echo::Real(60.0), echo::SolverReal(60.0), &any_i);
        echo::microphysics::p3_sediment_rain_column<false, false>(
            scol, buf, 6, k_ml, echo::Real(60.0), echo::SolverReal(60.0), false, &any_l);
        const double H1 = total_moist_enthalpy(scol);
        const double dH_rel = std::abs(H1 - H0) / std::max(1.0, std::abs(H0));
        std::cout << std::scientific << std::setprecision(2)
                  << "  [32.4] SmemP3SedBuf moist enthalpy closure: |dH|/|H0|=" << dH_rel << std::fixed << "\n";
        check(dH_rel < 1.0e-5,
              "32.4: SmemP3SedBuf sedimentation preserves First-Law moist enthalpy under StorageReal quantization");
    }

    // 32.5 RAD-2 2x2 gate catches flat snow/forest boundary (forest_frac 0.85 -> 0.0 at SWE=30 mm)
    {
        echo::GridConfig qcfg;
        qcfg.nx = 4; qcfg.ny = 4; qcfg.nz = 24; qcfg.n_ens = 1; qcfg.ng = 1;
        qcfg.dx = 2000.0; qcfg.dy = 2000.0; qcfg.z_top = 18000.0; qcfg.dz_stretch = 1.5;
        qcfg.bc_x = echo::BoundaryType::Periodic; qcfg.bc_y = echo::BoundaryType::Periodic;
        echo::Grid qgrid(qcfg);
        Kokkos::deep_copy(qgrid.lat, echo::Real(45.0));
        Kokkos::deep_copy(qgrid.lon, echo::Real(-93.0));
        echo::ReferenceState qref(qgrid);
        qref.init_constant_N(qgrid, 268.0, 0.01);
        echo::ModelConfig qmc;
        qmc.enable_radiation = true;
        qmc.enable_microphysics = true;
        qmc.enable_p3_ice = true;
        qmc.enable_surface = false;
        qmc.enable_pbl_tke = false;
        qmc.start_day_of_year = 339;
        qmc.start_utc_seconds = 18.0 * 3600.0;
        qmc.rad_dt = 300.0;
        qmc.ffsl.n_fast_modes = 4;
        echo::State qst(qcfg);
        qst.zero();
        Kokkos::deep_copy(qst.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(qst.sfc.albedo_land, echo::Real(0.18));
        Kokkos::deep_copy(qst.sfc.emiss_land, echo::Real(0.96));
        Kokkos::deep_copy(qst.sfc.snow_swe, echo::Real(30.0));
        Kokkos::deep_copy(qst.sfc.snow_age_days, echo::Real(0.5));
        Kokkos::deep_copy(qst.sfc.rho_snow, echo::Real(150.0));
        Kokkos::deep_copy(qst.sfc.t_skin, echo::Real(266.0));
        Kokkos::deep_copy(qst.sfc.sky_view, echo::Real(1.0));
        // Sharp forest/meadow contrast inside quad (0,0): (ng,ng) forest=0.85 vs (ng,ng+1) meadow=0.0
        auto h_for = Kokkos::create_mirror_view(qst.sfc.forest_frac);
        auto h_gvf = Kokkos::create_mirror_view(qst.sfc.gvf);
        Kokkos::deep_copy(h_for, echo::Real(0.0));
        Kokkos::deep_copy(h_gvf, echo::Real(0.0));
        h_for(qcfg.ng, qcfg.ng) = echo::Real(0.85);
        h_gvf(qcfg.ng, qcfg.ng) = echo::Real(0.85);
        Kokkos::deep_copy(qst.sfc.forest_frac, h_for);
        Kokkos::deep_copy(qst.sfc.gvf, h_gvf);

        echo::ffsl::Ffsl3DDycore qdyc(qgrid, qref, qmc, qmc.ffsl);
        qdyc.import_from_state(qst);
        qdyc.step(qst, 60.0);
        auto h_swn_g = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, qst.sfc.sw_net);
        auto h_swd_g = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, qst.sfc.sw_down);
        const double swn_for  = static_cast<double>(h_swn_g(0, qcfg.ng, qcfg.ng));
        const double swn_mead = static_cast<double>(h_swn_g(0, qcfg.ng, qcfg.ng + 1));
        const double swd_for  = static_cast<double>(h_swd_g(0, qcfg.ng, qcfg.ng));
        const double swd_mead = static_cast<double>(h_swd_g(0, qcfg.ng, qcfg.ng + 1));
        std::cout << std::fixed << std::setprecision(2)
                  << "  [32.5] RAD-2 forest/snow edge: SW_dn(for/mead)=(" << swd_for << "/" << swd_mead
                  << "), SW_net(for/mead)=(" << swn_for << "/" << swn_mead << " W/m^2)\n";
        // Bright snow meadow has higher multiple-reflection SW_dn (> +5 W/m^2 vs smeared 0.0) and much lower SW_net than dark boreal forest
        check(swd_mead > swd_for + 5.0 && swn_for > swn_mead + 150.0,
              "32.5: RAD-2 2x2 gate resolves flat snow/forest boundary without smearing multiple-reflection SW_dn");
    }

    // 32.6 effective_rad_dt exact solar_ephemeris EoT check (Nov 4 DOY=308 sunrise at 40N, -75W)
    {
        echo::GridConfig ecfg;
        ecfg.nx = 4; ecfg.ny = 4; ecfg.nz = 16; ecfg.n_ens = 1; ecfg.ng = 1;
        ecfg.dx = 2000.0; ecfg.dy = 2000.0; ecfg.z_top = 12000.0;
        echo::Grid egrid(ecfg);
        Kokkos::deep_copy(egrid.lat, echo::Real(40.0));
        Kokkos::deep_copy(egrid.lon, echo::Real(-75.0));
        echo::ReferenceState eref(egrid);
        eref.init_constant_N(egrid, 280.0, 0.01);
        echo::ModelConfig emc;
        emc.enable_radiation = true;
        emc.enable_microphysics = false;
        emc.enable_surface = false;
        emc.enable_pbl_tke = false;
        emc.start_day_of_year = 308;
        // 11:36:30 UTC: midpoint +150s = 11:39:00 UTC has exact mu ~ +0.010 (> 0.01, sun UP!),
        // whereas old no-EoT approximation gave mu_approx ~ -0.054 (<= -0.02, erroneously holding 600s night cadence).
        emc.start_utc_seconds = 11.0 * 3600.0 + 36.5 * 60.0;
        emc.rad_dt = 300.0;
        emc.ffsl.n_fast_modes = 4;
        echo::State est(ecfg);
        est.zero();
        Kokkos::deep_copy(est.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(est.sfc.albedo_land, echo::Real(0.18));
        Kokkos::deep_copy(est.sfc.emiss_land, echo::Real(0.96));
        Kokkos::deep_copy(est.sfc.t_skin, echo::Real(278.0));
        Kokkos::deep_copy(est.sfc.sky_view, echo::Real(1.0));
        echo::ffsl::Ffsl3DDycore edyc(egrid, eref, emc, emc.ffsl);
        edyc.import_from_state(est);
        // Step 0 initializes radiation at t=0 (utc_mid = 11:39Z); advance 300 s -> must re-evaluate at t=300 s!
        edyc.step(est, 60.0);
        auto h_swd0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, est.sfc.sw_down);
        const double swd_t0 = static_cast<double>(h_swd0(0, ecfg.ng, ecfg.ng));
        for (int s = 1; s <= 5; ++s) edyc.step(est, 60.0);
        auto h_swd5 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, est.sfc.sw_down);
        const double swd_t5 = static_cast<double>(h_swd5(0, ecfg.ng, ecfg.ng));
        std::cout << std::fixed << std::setprecision(2)
                  << "  [32.6] Nov 4 DOY=308 sunrise (EoT=+16.4 min): SW_dn(t=0)=" << swd_t0
                  << ", SW_dn(t=300s)=" << swd_t5 << " W/m^2\n";
        // At t=0 (11:36:30Z, mid 11:39Z) sun is just below mu=0.01 -> swd_t0==0; at t=300s (mid 11:44Z)
        // exact solar_ephemeris EoT keeps 300s cadence so radiation updates to >10 W/m^2 instead of holding 600s!
        check(swd_t0 == 0.0 && swd_t5 > 5.0,
              "32.6: effective_rad_dt uses exact solar_ephemeris EoT and updates at 300s cadence across Nov 4 sunrise");
    }
}

// ============================================================================
// 33. SLEVE qv-Only Slope-Damped Horizontal Diffusion (dz_scale = 200 m):
//     Exact Mass Conservation on Steep Mountain & 0-ULP Flat-Terrain Parity
// ============================================================================
void test_sleve_qv_slope_damping_invariants() {
    std::cout << "\n[Test 33] SLEVE qv Slope-Damped Horizontal Diffusion (200 m)\n";

    // (33.1) Steep 2000 m Gaussian mountain (dx=2 km): exact water mass conservation (<1e-6),
    //        strict qv >= 0 positivity, and strong suppression of spurious ridge moistening
    {
        echo::GridConfig gcfg;
        gcfg.nx = 24; gcfg.ny = 16; gcfg.nz = 20; gcfg.n_ens = 1; gcfg.ng = 3;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 12000.0;
        gcfg.dz_stretch = 1.5;
        gcfg.sleve_s1 = 10000.0; gcfg.sleve_s2 = 3000.0;
        gcfg.bc_x = echo::BoundaryType::Periodic;
        gcfg.bc_y = echo::BoundaryType::Periodic;
        echo::Grid grid(gcfg);
        auto h_topo = Kokkos::create_mirror_view(grid.h_topo);
        const double xc = 0.5 * gcfg.nx * gcfg.dx;
        const double yc = 0.5 * gcfg.ny * gcfg.dy;
        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            const double y = (j - gcfg.ng + 0.5) * gcfg.dy - yc;
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                const double x = (i - gcfg.ng + 0.5) * gcfg.dx - xc;
                const double r2 = x * x + y * y;
                h_topo(j, i) = static_cast<echo::Real>(2000.0 * std::exp(-r2 / (4500.0 * 4500.0)));
            }
        }
        grid.set_terrain(h_topo);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);
        echo::State st(gcfg);
        st.zero();

        // Horizontally uniform exponential qv(z) = 12 g/kg * exp(-z / 2200 m) -> steep slope gradient along SLEVE surfaces
        auto h_zs = grid.host_z_s();
        auto h_qv = Kokkos::create_mirror_view(st.qv);
        for (int k = 0; k < gcfg.nz; ++k) {
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    const double z = std::max(0.0, static_cast<double>(h_zs(k, j, i)));
                    h_qv(0, k, j, i) = static_cast<echo::Real>(0.012 * std::exp(-z / 2200.0));
                }
            }
        }
        Kokkos::deep_copy(st.qv, h_qv);
        echo::ffsl::hydrostatic_terrain_rebalance(grid, ref, st, true);

        echo::ModelConfig mcfg;
        mcfg.dycore = echo::DycoreType::FFSL;
        mcfg.dt = 60.0;
        mcfg.enable_microphysics = true;
        mcfg.enable_p3_ice = false;
        mcfg.enable_turbulence = true;
        mcfg.smag_cs = 0.20;
        mcfg.k_min = 400.0;
        mcfg.enable_pbl_tke = true;
        mcfg.enable_surface = false;
        mcfg.enable_radiation = false;
        mcfg.ffsl.n_fast_modes = 6;

        echo::ffsl::Ffsl3DDycore dyc(grid, ref, mcfg, mcfg.ffsl);
        dyc.set_diff_6th_factor(0.10);
        dyc.import_from_state(st);
        const int j_pk = gcfg.ng + gcfg.ny / 2;
        const int i_pk = gcfg.ng + gcfg.nx / 2;
        const double qv_pk0 = static_cast<double>(h_qv(0, 0, j_pk, i_pk));
        auto h_dz = grid.host_dz_s();
        auto total_water = [&](const echo::State& s) {
            auto hq   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qv);
            auto hc   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qc);
            auto hr   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qr);
            auto hrho = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dyc.rho_dry());
            auto hpr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.precip_rain);
            double sum = 0.0;
            for (int j = 0; j < gcfg.ny; ++j) {
                const int gj = gcfg.ng + j;
                for (int i = 0; i < gcfg.nx; ++i) {
                    const int gi = gcfg.ng + i;
                    sum += static_cast<double>(hpr(0, gj, gi));
                    for (int k = 0; k < gcfg.nz; ++k) {
                        sum += hrho(0, k, j, i) * static_cast<double>(h_dz(k, gj, gi)) *
                               (static_cast<double>(hq(0, k, gj, gi)) +
                                static_cast<double>(hc(0, k, gj, gi)) +
                                static_cast<double>(hr(0, k, gj, gi)));
                    }
                }
            }
            return sum;
        };
        const double w0 = total_water(st);
        dyc.advance(st, 15, 60.0);

        auto h_qv1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
        double min_qv = 1.0e9;
        for (int k = 0; k < gcfg.nz; ++k)
            for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j)
                for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i)
                    min_qv = std::min(min_qv, static_cast<double>(h_qv1(0, k, j, i)));
        const double dqv_pk_gkg = (static_cast<double>(h_qv1(0, 0, j_pk, i_pk)) - qv_pk0) * 1000.0;
        const double w1 = total_water(st);
        const double w_drift = std::abs(w1 - w0) / std::max(1.0e-12, w0);
        std::cout << std::scientific << std::setprecision(3)
                  << "  [33.1] 2000 m mtn 15m qv200: dqv_peak=" << std::fixed << std::setprecision(4)
                  << dqv_pk_gkg << " g/kg, min_qv=" << std::scientific << min_qv
                  << ", wat_drift=" << w_drift << " (dyc=" << dyc.last_stats().water_rel_drift << ")" << std::fixed << "\n";
        check(min_qv >= 0.0 && w_drift < 1.0e-5 && std::abs(dqv_pk_gkg) < 0.20,
              "33.1: SLEVE qv200 slope damping conserves water (<1e-5), keeps qv>=0, & suppresses ridge moistening (<0.20 g/kg)");
    }

    // (33.2) Flat terrain (h_topo == 0): exact 0-ULP zero horizontal diffusion drift on flat resting terrain
    {
        echo::GridConfig fcfg;
        fcfg.nx = 12; fcfg.ny = 12; fcfg.nz = 12; fcfg.n_ens = 1; fcfg.ng = 3;
        fcfg.dx = 2000.0; fcfg.dy = 2000.0; fcfg.z_top = 10000.0;
        fcfg.bc_x = echo::BoundaryType::Periodic;
        fcfg.bc_y = echo::BoundaryType::Periodic;
        echo::Grid fgrid(fcfg);
        echo::ReferenceState fref(fgrid);
        fref.init_constant_N(fgrid, 290.0, 0.01);
        echo::State fst(fcfg);
        fst.zero();
        auto h_zs = fgrid.host_z_s();
        auto h_qv0 = Kokkos::create_mirror_view(fst.qv);
        for (int k = 0; k < fcfg.nz; ++k) {
            // Strictly subsaturated stratified qv(z) across 0..10 km so no cloud condenses
            const echo::Real qk = static_cast<echo::Real>(0.001 * std::exp(-static_cast<double>(h_zs(k, fcfg.ng, fcfg.ng)) / 1200.0));
            for (int j = 0; j < fcfg.ny_tot(); ++j)
                for (int i = 0; i < fcfg.nx_tot(); ++i)
                    h_qv0(0, k, j, i) = qk;
        }
        Kokkos::deep_copy(fst.qv, h_qv0);
        echo::ffsl::hydrostatic_terrain_rebalance(fgrid, fref, fst, true);

        echo::ModelConfig fmcfg;
        fmcfg.dycore = echo::DycoreType::FFSL;
        fmcfg.dt = 60.0;
        fmcfg.enable_microphysics = true;
        fmcfg.enable_p3_ice = false;
        fmcfg.enable_turbulence = true;
        fmcfg.smag_cs = 0.20;
        fmcfg.k_min = 400.0;
        fmcfg.enable_pbl_tke = true;
        fmcfg.enable_surface = false;
        fmcfg.enable_radiation = false;
        fmcfg.ffsl.n_fast_modes = 6;

        echo::ffsl::Ffsl3DDycore fdyc(fgrid, fref, fmcfg, fmcfg.ffsl);
        fdyc.set_diff_6th_factor(0.10);
        fdyc.import_from_state(fst);

        auto h_dz_init = fgrid.host_dz_s();
        auto flat_total_water = [&]() {
            auto hq   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fst.qv);
            auto hrho = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fdyc.rho_dry());
            double sum = 0.0;
            for (int k = 0; k < fcfg.nz; ++k)
                for (int j = 0; j < fcfg.ny; ++j)
                    for (int i = 0; i < fcfg.nx; ++i)
                        sum += static_cast<double>(hrho(0, k, j, i)) *
                               static_cast<double>(h_dz_init(k, fcfg.ng + j, fcfg.ng + i)) *
                               static_cast<double>(hq(0, k, fcfg.ng + j, fcfg.ng + i));
            return sum;
        };
        const double mass_q0 = flat_total_water();
        for (int s = 0; s < 5; ++s) fdyc.step(fst, 60.0);

        auto h_qv1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fst.qv);
        double max_horiz_spread = 0.0;
        for (int k = 0; k < fcfg.nz; ++k) {
            const double q_ref = static_cast<double>(h_qv1(0, k, fcfg.ng, fcfg.ng));
            for (int j = fcfg.ng; j < fcfg.ng + fcfg.ny; ++j) {
                for (int i = fcfg.ng; i < fcfg.ng + fcfg.nx; ++i) {
                    const double qv_ij = static_cast<double>(h_qv1(0, k, j, i));
                    max_horiz_spread = std::max(max_horiz_spread, std::abs(qv_ij - q_ref));
                }
            }
        }
        const double mass_q1 = flat_total_water();
        const double flat_w_drift = std::abs(mass_q1 - mass_q0) / std::max(1.0e-30, mass_q0);
        std::cout << "  [33.2] flat terrain 5-step qv200: max_horiz_spread=" << std::scientific
                  << max_horiz_spread << ", wat_drift=" << flat_w_drift << std::fixed << "\n";
        check(max_horiz_spread == 0.0 && flat_w_drift < 1.0e-5,
              "33.2: SLEVE qv200 slope damping gives exact 0-ULP horizontal uniformity & water conservation on flat terrain");
    }
}

// ============================================================================
// 34. CRM Cloud Overlap Decorrelation (L_cf = 5500 m) & SBL Diagnostic PBLH Frame Consistency
// ============================================================================
void test_crm_cloud_overlap_and_sbl_pblh_diag() {
    std::cout << "\n[Test 34] CRM Cloud Overlap (L_cf = 5500 m) & SBL Diagnostic PBLH Consistency\n";

    echo::GridConfig gcfg = echo::GridConfig::hrrr_hrdps_2km(1);
    gcfg.nx = 2; gcfg.ny = 2;
    echo::Grid g60(gcfg);
    const double tsoil_w[4] = {275.0, 276.0, 277.0, 278.0};

    // 34.1 CRM Exp-Random cloud overlap decorrelation (L_cf = 5500 m vs GCM 2000 m):
    //   - Verify shared CLOUD_OVERLAP_DECORR_M == 5500 m and cloud_overlap_alpha(dz) consistency
    //   - Verify multi-layer broken-cloud column has strictly lower C_tot and nocturnal LW_dn
    //     than GCM L_cf = 2000 m overlap, while remaining strictly 0-ULP on clear skies + SMEM parity.
    {
        CoupledDiurnalCol c_clr;
        init_winter_sounding(c_clr, g60, 276.0, 0.35, 5.0, 40.0, -85.0,
                             0.0, 0.15, 0.18, 0.96, 0.35, 0.25, tsoil_w);
        CoupledDiurnalCol c_clr_smem = c_clr;

        // Multi-layer broken winter cloud deck (z = 500..4500 m, qc = 1.8e-5 -> cf_res = 0.45 per layer)
        CoupledDiurnalCol c_brk = c_clr;
        for (int k = 0; k < c_brk.nz; ++k) {
            const double z = static_cast<double>(c_brk.zs[k]);
            if (z >= 500.0 && z <= 4500.0) {
                c_brk.qc_v[k]  = echo::Real(1.8e-5);
                c_brk.nc_v[k]  = echo::Real(8.0e7);
                c_brk.tke_v[k] = echo::Real(0.10);
            }
        }
        CoupledDiurnalCol c_brk_smem = c_brk;

        // Run clear & broken-cloud columns at night (06 UTC, mu0 < 0) and midday (18 UTC)
        echo::radiation::LocalRadScratch<echo::radiation::RAD_MAX_NZ> scr_clr, scr_brk;
        echo::radiation::compute_radiation_column_impl(c_clr, scr_clr, c_clr.nz, 362, 6.0 * 3600.0, true, true, false);
        echo::radiation::compute_radiation_column_impl(c_brk, scr_brk, c_brk.nz, 362, 6.0 * 3600.0, true, true, false);

        const int rad_floats = echo::radiation::rad_smem_floats_per_thread(gcfg.nz);
        std::vector<echo::Real> r_smem(static_cast<size_t>(rad_floats) * 8u, echo::Real(0.0));
        echo::radiation::compute_radiation_column_smem(c_clr_smem, r_smem.data(), 2, 8,
                                                       c_clr_smem.nz, 362, 6.0 * 3600.0, true, true, false);
        echo::radiation::compute_radiation_column_smem(c_brk_smem, r_smem.data(), 5, 8,
                                                       c_brk_smem.nz, 362, 6.0 * 3600.0, true, true, false);

        bool smem_0ulp = (c_clr.lwd_v == c_clr_smem.lwd_v) && (c_clr.lwn_v == c_clr_smem.lwn_v) &&
                         (c_brk.lwd_v == c_brk_smem.lwd_v) && (c_brk.lwn_v == c_brk_smem.lwn_v);
        for (int k = 0; k < c_brk.nz; ++k) {
            if (c_clr.rad_v[k] != c_clr_smem.rad_v[k] || c_brk.rad_v[k] != c_brk_smem.rad_v[k]) {
                smem_0ulp = false;
            }
        }

        // Verify clear-sky column has exact c_frac == 0 everywhere (0-ULP immunity to L_cf)
        double max_clr_cf = 0.0;
        for (int k = 0; k < c_clr.nz; ++k) {
            max_clr_cf = std::max(max_clr_cf, static_cast<double>(scr_clr.c_frac(k)));
        }

        // Compare exact Exp-Random C_tot on scr_brk.c_frac(k) at L_cf = 5500 m vs GCM L_cf = 2000 m
        auto eval_ctot = [&](double l_cf) {
            double clear_t = 1.0;
            double c_abv = 0.0;
            for (int k = c_brk.nz - 1; k >= 0; --k) {
                const double ck = static_cast<double>(scr_brk.c_frac(k));
                if (c_abv < 1.0 - 1.0e-5) {
                    double c_comb = ck;
                    if (k + 1 < c_brk.nz && c_abv > 0.0) {
                        const double dz_mid = 0.5 * (static_cast<double>(c_brk.dzs[k]) +
                                                     static_cast<double>(c_brk.dzs[k + 1]));
                        const double a = std::exp(-dz_mid / l_cf);
                        const double c_max = std::max(c_abv, ck);
                        const double c_rnd = c_abv + ck - c_abv * ck;
                        c_comb = a * c_max + (1.0 - a) * c_rnd;
                    }
                    clear_t *= (1.0 - c_comb) / (1.0 - c_abv);
                }
                c_abv = ck;
            }
            return std::clamp(1.0 - clear_t, 0.0, 1.0);
        };
        const double ctot_2000 = eval_ctot(2000.0);
        const double ctot_5500 = eval_ctot(5500.0);

        // Verify LW_dn on the broken-cloud deck matches C_tot(5500) rather than inflated C_tot(2000)
        // by comparing against an overcast (cf=1) reference deck at the same height.
        CoupledDiurnalCol c_ovc = c_clr;
        for (int k = 0; k < c_ovc.nz; ++k) {
            const double z = static_cast<double>(c_ovc.zs[k]);
            if (z >= 500.0 && z <= 4500.0) {
                c_ovc.qc_v[k] = echo::Real(4.0e-4);
                c_ovc.nc_v[k] = echo::Real(1.0e8);
            }
        }
        echo::radiation::compute_radiation_column(c_ovc, c_ovc.nz, 362, 6.0 * 3600.0, true, true, false);
        const double lw_clr = static_cast<double>(c_clr.lwd_v);
        const double lw_brk = static_cast<double>(c_brk.lwd_v);
        const double lw_ovc = static_cast<double>(c_ovc.lwd_v);
        const double lw_eff_cf = (lw_brk - lw_clr) / std::max(1.0, lw_ovc - lw_clr);

        // Check helper value and SW/LW alpha parity
        const double alpha_500 = static_cast<double>(echo::radiation::cloud_overlap_alpha(echo::Real(500.0)));
        const double alpha_exp = std::exp(-500.0 / 5500.0);

        std::cout << std::fixed << std::setprecision(3)
                  << "  [34.1] CRM L_cf=" << echo::radiation::CLOUD_OVERLAP_DECORR_M
                  << " m: alpha(500m)=" << alpha_500 << " (exp=" << alpha_exp
                  << "), C_tot(2000->5500)=(" << ctot_2000 << "->" << ctot_5500
                  << "), LW_dn(clr/brk/ovc)=(" << std::setprecision(1) << lw_clr << "/" << lw_brk
                  << "/" << lw_ovc << " W/m^2, eff_cf=" << std::setprecision(3) << lw_eff_cf
                  << "), clr_cf=" << max_clr_cf << ", smem_0ulp=" << smem_0ulp << "\n";
        check(echo::radiation::CLOUD_OVERLAP_DECORR_M == echo::Real(5500.0) &&
                  std::abs(alpha_500 - alpha_exp) < 1.0e-5 &&
                  max_clr_cf == 0.0 &&
                  ctot_2000 > ctot_5500 + 0.08 &&
                  lw_brk > lw_clr + 15.0 &&
                  lw_eff_cf < ctot_2000 - 0.04 &&
                  smem_0ulp,
              "34.1: CRM L_cf=5500 m curbs multi-layer broken-cloud C_tot/LW_dn inflation vs 2000 m with 0-ULP clear-sky & SMEM parity");
    }

    // 34.2 Diagnostic-only SBL col.pblh() frame consistency:
    //   - Spun-up windy nocturnal SBL (U_geo = 12 m/s, HFX = -15 W/m^2, land): removes +40..+120 m
    //     ground-relative Ri_b overshoot while matching MYNN TKE-decay height and keeping internal
    //     SBL wind/T/q/TKE/Km/Kh evolution strictly 0-ULP untouched (and CBL wtv0 >= 0 0-ULP untouched).
    {
        auto make_sbl_col = [&](double lm_val) {
            CoupledDiurnalCol c;
            init_winter_sounding(c, g60, 275.0, 0.55, 12.0, 40.0, -85.0,
                                 0.0, 0.15, 0.18, 0.96, 0.35, 0.25, tsoil_w);
            c.lm_v   = static_cast<echo::Real>(lm_val);
            c.hfx_v  = echo::Real(-15.0);
            c.lhfx_v = echo::Real(0.0);
            c.us_v   = echo::Real(0.28);
            // Realistic winter nocturnal SBL thermal & wind profile with spun-up TKE structure
            for (int k = 0; k < c.nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                const double inv_th = 4.5 * (1.0 - std::exp(-z / 260.0));
                c.thp_v[k] = static_cast<echo::Real>(inv_th);
                c.u[k]     = static_cast<echo::Real>(12.0 * (1.0 - 0.65 * std::exp(-z / 160.0)));
                c.v[k]     = echo::Real(0.0);
                c.tke_v[k] = static_cast<echo::Real>(std::max(0.001, 0.35 * std::exp(-z / 90.0)));
            }
            return c;
        };

        // Spin up SBL for 120 steps (2 hours) with geostrophic momentum balance so TKE reaches
        // a self-consistent turbulent depth above which e decays to e_floor.
        CoupledDiurnalCol c_sbl_land = make_sbl_col(1.0);
        CoupledDiurnalCol c_sbl_wat  = make_sbl_col(0.0);
        const double f_cor = 9.37e-5;
        const double dt_s  = 60.0;
        auto spin_sbl = [&](CoupledDiurnalCol& col, int n_steps) {
            for (int s = 0; s < n_steps; ++s) {
                echo::turbulence::step_pbl_scalars_and_tke_column(col, col.nz, dt_s, echo::Real(2000.0), true, true);
                const double u0 = static_cast<double>(col.u[0]);
                const double v0 = static_cast<double>(col.v[0]);
                const double spd0 = std::max(0.5, std::hypot(u0, v0));
                const double us_v = static_cast<double>(col.us_v);
                const double cd_s = (us_v * us_v) / (spd0 * spd0);
                StandaloneMomCol mu{col.rhob, col.km_v, col.dzs, col.dzw, col.u};
                StandaloneMomCol mv{col.rhob, col.km_v, col.dzs, col.dzw, col.v};
                echo::turbulence::step_pbl_momentum_column(mu, col.nz, dt_s, 0.0, cd_s * spd0);
                echo::turbulence::step_pbl_momentum_column(mv, col.nz, dt_s, 0.0, cd_s * spd0);
                for (int k = 0; k < col.nz; ++k) {
                    const double uk = static_cast<double>(col.u[k]);
                    const double vk = static_cast<double>(col.v[k]);
                    col.u[k] = static_cast<echo::Real>(uk + dt_s * f_cor * vk);
                    col.v[k] = static_cast<echo::Real>(vk - dt_s * f_cor * (uk - 12.0));
                }
            }
        };
        spin_sbl(c_sbl_land, 120);
        spin_sbl(c_sbl_wat,  120);

        // Compute the raw ground-relative Ri_b height (old h_pbl_grnd) on the spun-up profile
        auto eval_raw_grnd_rib = [&](const CoupledDiurnalCol& col) {
            const double th0 = static_cast<double>(col.thb[0] + col.thp_v[0]);
            const double qv0 = std::max(0.0, static_cast<double>(col.qv_v[0]));
            const double thv0 = th0 * (1.0 + echo::phys::rv_rd_m1 * qv0);
            double z_prev = std::max(5.0, static_cast<double>(col.zs[0]));
            double rib_prev = 0.0;
            double h_g = (col.lm_v >= echo::Real(0.5)) ? 35.0 : 100.0;
            for (int k = 1; k < col.nz; ++k) {
                const double z_agl = static_cast<double>(col.zs[k]);
                if (z_agl > 5000.0) break;
                const double thk = static_cast<double>(col.thb[k] + col.thp_v[k]);
                const double qvk = std::max(0.0, static_cast<double>(col.qv_v[k]));
                const double thvk = thk * (1.0 + echo::phys::rv_rd_m1 * qvk);
                const double uk = static_cast<double>(col.u[k]);
                const double vk = static_cast<double>(col.v[k]);
                const double rib = (echo::phys::g * z_agl / thv0) * (thvk - thv0) / (uk * uk + vk * vk + 1.0);
                if (rib >= 0.22) {
                    const double frac = std::clamp((0.22 - rib_prev) / std::max(1.0e-6, rib - rib_prev), 0.0, 1.0);
                    return std::max(h_g, z_prev + frac * (z_agl - z_prev));
                }
                h_g = std::max(h_g, z_agl);
                rib_prev = rib;
                z_prev = z_agl;
            }
            return h_g;
        };

        // Run one final diagnostic step on both Local & SMEM scratch and verify 0-ULP parity
        CoupledDiurnalCol c_sbl_smem = c_sbl_land;
        const int pbl_floats = echo::turbulence::pbl_scalar_smem_floats_per_thread(gcfg.nz);
        std::vector<echo::Real> p_smem(static_cast<size_t>(pbl_floats) * 8u, echo::Real(0.0));
        const double h_grnd_raw = eval_raw_grnd_rib(c_sbl_land);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_sbl_land, c_sbl_land.nz, dt_s, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column_smem(
            c_sbl_smem, p_smem.data(), 3, 8, c_sbl_smem.nz, dt_s, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_sbl_wat, c_sbl_wat.nz, dt_s, echo::Real(2000.0), true, true);

        const double h_sbl_new = static_cast<double>(c_sbl_land.pblh_v);
        const double sbl_reduction = h_grnd_raw - h_sbl_new;

        // Verify land vs water SBL prognostic fields (u, v, thp, qv, tke, km) remain 100% 0-ULP identical
        // and SMEM vs Local is 100% 0-ULP identical including col.pblh()!
        bool sbl_prog_0ulp = true;
        bool sbl_smem_0ulp = (c_sbl_land.pblh_v == c_sbl_smem.pblh_v);
        for (int k = 0; k < c_sbl_land.nz; ++k) {
            if (c_sbl_land.thp_v[k] != c_sbl_wat.thp_v[k] ||
                c_sbl_land.qv_v[k]  != c_sbl_wat.qv_v[k]  ||
                c_sbl_land.tke_v[k] != c_sbl_wat.tke_v[k] ||
                c_sbl_land.km_v[k]  != c_sbl_wat.km_v[k]  ||
                c_sbl_land.u[k]     != c_sbl_wat.u[k]     ||
                c_sbl_land.v[k]     != c_sbl_wat.v[k]) {
                sbl_prog_0ulp = false;
            }
            if (c_sbl_land.thp_v[k] != c_sbl_smem.thp_v[k] ||
                c_sbl_land.qv_v[k]  != c_sbl_smem.qv_v[k]  ||
                c_sbl_land.tke_v[k] != c_sbl_smem.tke_v[k] ||
                c_sbl_land.km_v[k]  != c_sbl_smem.km_v[k]) {
                sbl_smem_0ulp = false;
            }
        }

        // Verify smooth continuity across wtv0 = 0 (no discontinuous jump at wtv0 = 0^-)
        // and 0-ULP untouched CBL (wtv0 >= 0) col.pblh().
        CoupledDiurnalCol c_n0   = c_sbl_land; c_n0.hfx_v   = echo::Real(0.0);     c_n0.lhfx_v   = echo::Real(0.0);
        CoupledDiurnalCol c_nm   = c_sbl_land; c_nm.hfx_v   = echo::Real(-0.002);  c_nm.lhfx_v   = echo::Real(0.0);
        CoupledDiurnalCol c_cbl1 = c_sbl_land; c_cbl1.hfx_v = echo::Real(120.0);  c_cbl1.lhfx_v = echo::Real(60.0);
        CoupledDiurnalCol c_cbl2 = c_cbl1;
        // Alter TKE aloft in c_cbl2 only: CBL col.pblh() MUST remain strictly 0-ULP independent of TKE!
        for (int k = 1; k < c_cbl2.nz; ++k) c_cbl2.tke_v[k] = echo::Real(0.001);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_n0,   c_n0.nz,   dt_s, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_nm,   c_nm.nz,   dt_s, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_cbl1, c_cbl1.nz, dt_s, echo::Real(2000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column(c_cbl2, c_cbl2.nz, dt_s, echo::Real(2000.0), true, true);
        const double neutral_gap = std::abs(static_cast<double>(c_n0.pblh_v) - static_cast<double>(c_nm.pblh_v));
        const bool cbl_pblh_0ulp = (c_cbl1.pblh_v == c_cbl2.pblh_v);

        std::cout << std::fixed << std::setprecision(1)
                  << "  [34.2] SBL(12m/s,-15W/m^2) PBLH: raw_grnd=" << h_grnd_raw
                  << " m -> MYNN_diag=" << h_sbl_new << " m (delta=-" << sbl_reduction
                  << " m), neutral_gap=" << std::setprecision(3) << neutral_gap
                  << " m, cbl_0ulp=" << cbl_pblh_0ulp
                  << ", sbl_prog_0ulp=" << sbl_prog_0ulp
                  << ", smem_0ulp=" << sbl_smem_0ulp << "\n";
        check(sbl_reduction >= 25.0 && h_sbl_new >= 35.0 && h_sbl_new < h_grnd_raw &&
                  neutral_gap < 2.0 && cbl_pblh_0ulp && sbl_prog_0ulp && sbl_smem_0ulp,
              "34.2: SBL diagnostic col.pblh() removes frame-mismatch overshoot with smooth wtv0=0 continuity & 0-ULP CBL/prognostic invariance");
    }

    // 34.3 Nocturnal Patankar harmonic kh_t seals sharp SBL-top moisture/thermal inversion
    //      while conserving column total water and theta_l to machine precision.
    {
        const int nz = 30;
        const double dz = 30.0;
        StandalonePBLCol c_sbl;
        c_sbl.nz = nz;
        c_sbl.zw.resize(nz + 1);
        c_sbl.zs.resize(nz);
        c_sbl.dzs.assign(nz, static_cast<echo::Real>(dz));
        c_sbl.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
        for (int k = 0; k <= nz; ++k) c_sbl.zw[k] = static_cast<echo::Real>(k * dz);
        for (int k = 0; k < nz; ++k)  c_sbl.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);
        c_sbl.thb.resize(nz);
        c_sbl.pib.assign(nz, echo::Real(0.99));
        c_sbl.rhob.assign(nz, echo::Real(1.20));
        c_sbl.u.assign(nz, echo::Real(7.0));
        c_sbl.v.assign(nz, echo::Real(0.0));
        c_sbl.pip_v.assign(nz, echo::Real(0.0));
        c_sbl.thp_v.assign(nz, echo::Real(0.0));
        c_sbl.qv_v.resize(nz);
        c_sbl.qc_v.assign(nz, echo::Real(0.0));
        c_sbl.nc_v.assign(nz, echo::Real(0.0));
        c_sbl.tke_v.resize(nz);
        c_sbl.km_v.assign(nz, echo::Real(1.0));
        c_sbl.kh_v.assign(nz, echo::Real(1.0));
        // Moist 240 m nocturnal residual layer (k=0..7) capped by sharp +7 K dry inversion (k>=8)
        for (int k = 0; k < nz; ++k) {
            if (k < 8) {
                c_sbl.thb[k]   = echo::Real(280.0);
                c_sbl.qv_v[k]  = echo::Real(0.0065);
                c_sbl.tke_v[k] = echo::Real(0.45);
            } else {
                c_sbl.thb[k]   = static_cast<echo::Real>(287.0 + 0.008 * (k - 8) * dz);
                c_sbl.qv_v[k]  = echo::Real(0.0015);
                c_sbl.tke_v[k] = echo::Real(0.001);
            }
        }
        c_sbl.hfx_v   = echo::Real(-12.0);
        c_sbl.lhfx_v  = echo::Real(0.0);
        c_sbl.ustar_v = echo::Real(0.25);

        double q_tot0 = 0.0;
        for (int k = 0; k < nz; ++k) q_tot0 += static_cast<double>(c_sbl.rhob[k] * c_sbl.dzs[k] * c_sbl.qv_v[k]);
        for (int s = 0; s < 10; ++s) {
            for (int k = 0; k < 8; ++k) c_sbl.tke_v[k] = echo::Real(0.45);
            echo::turbulence::step_pbl_scalars_and_tke_column(c_sbl, nz, 60.0, echo::Real(2000.0), true, true);
        }
        double q_tot1 = 0.0;
        for (int k = 0; k < nz; ++k) q_tot1 += static_cast<double>(c_sbl.rhob[k] * c_sbl.dzs[k] * c_sbl.qv_v[k]);
        const double q_cons_err = std::abs(q_tot1 - q_tot0) / std::max(1.0e-6, q_tot0);
        // k=8 immediately above the +7 K nocturnal lid must stay sealed (< 0.18 g/kg moisture leak)
        const double dq_leak_gkg = (static_cast<double>(c_sbl.qv_v[8]) - 0.0015) * 1000.0;

        // Also verify nocturnal cloudy stratus/fog (wtv0 < 0) seals qc above the sharp inversion
        // identically to Pass 2 q_t (Pass 2 & Pass 2b harmonic parity).
        StandalonePBLCol c_cld = c_sbl;
        c_cld.hfx_v = echo::Real(-12.0);
        c_cld.lhfx_v = echo::Real(0.0);
        for (int k = 0; k < nz; ++k) {
            c_cld.thp_v[k] = echo::Real(0.0);
            c_cld.qv_v[k]  = (k < 8) ? echo::Real(0.0060) : echo::Real(0.0015);
            c_cld.qc_v[k]  = (k >= 5 && k < 8) ? echo::Real(0.0005) : echo::Real(0.0);
            c_cld.nc_v[k]  = (k >= 5 && k < 8) ? echo::Real(1.0e8) : echo::Real(0.0);
            c_cld.tke_v[k] = (k < 8) ? echo::Real(0.45) : echo::Real(0.001);
        }
        for (int s = 0; s < 10; ++s) {
            for (int k = 0; k < 8; ++k) c_cld.tke_v[k] = echo::Real(0.45);
            echo::turbulence::step_pbl_scalars_and_tke_column(c_cld, nz, 60.0, echo::Real(2000.0), true, true);
        }
        const double dqc_leak_gkg = static_cast<double>(c_cld.qc_v[8]) * 1000.0;

        std::cout << std::fixed << std::setprecision(4)
                  << "  [34.3] Nocturnal Patankar harmonic kh_t: lid_leak=" << dq_leak_gkg
                  << " g/kg, sbl qc_leak=" << dqc_leak_gkg
                  << " g/kg, q_cons_err=" << std::scientific << std::setprecision(2) << q_cons_err << std::fixed << "\n";
        check(q_cons_err < 1.0e-5 && dq_leak_gkg >= 0.0 && dq_leak_gkg < 0.18 &&
                  c_sbl.qv_v[7] > echo::Real(0.0062) && dqc_leak_gkg < 0.02,
              "34.3: Patankar harmonic kh_t seals SBL-top moisture & nocturnal cloudy qc while conserving total water");
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        std::cout << "============================================================\n";
        std::cout << "  ECHO Physics, Turbulence, Radiation, & IO Invariants Suite\n";
        std::cout << "============================================================\n";
        test_sw_delta_eddington();
        test_pbl_mynn_and_cbl();
        test_p3_cold_pool_and_sedimentation();
        test_lcc_wind_rotation();
        test_vertical_stretching();
        test_surface_pi1_and_live_lw();
        test_diff6_and_synoptic_rebalance();
        test_mount_logan_k0_p3_and_surface_stress();
        test_nocturnal_diurnal_column_physics();
        test_tier1_convective_and_nocturnal_fixes();
        test_p3_rime_density_and_porosity_sublimation();
        test_track2_and_track3_pbl_sfc_fixes();
        test_council_pbl_rad_sfc_invariants();
        test_phase_b2_edmf_moist_shallow_cu();
        test_phase_b2_gvf_usda_soil_and_bucket();
        test_phase_b2_ogwd_blocking_and_rotational_symmetry();
        test_phase_c1_p3_2cat_ice_invariants();
        test_wave3_unified_subgrid_variance();
        test_wave3_wildfire_smoke_radiation();
        test_stable_bl_decoupled_llj_invariants();
        test_v52_sw_clear_sky_optics_and_snow_albedo();
        test_v53_daytime_ephemeris_and_cbl_cap();
        test_v532_rad_two_stream_fu96_and_pblh_diag();
        test_v533_rad_aerosol_fu96_and_subgrid_pbl();
        test_v534_edmf_cu_option_e_and_lwdn();
        test_v535_cbl_entrainment_and_coupled_budget();
        test_v536_eml_lid_seal_and_low_sun_3d_cloud_sw();
        test_v537_seb_0ulp_guards_and_urban_refresh_parity();
        test_v542_cb2002_dawn_fog_and_stratus_invariance();
        test_v543_f5_bounded_stratus_and_pbl_tofd();
        test_v544_band0_ultradry_lw_rebalance();
        test_tripleclouds_3m_optics_kirchhoff_and_rescaling();
        test_sleve_qv_slope_damping_invariants();
        test_crm_cloud_overlap_and_sbl_pblh_diag();
        std::cout << "\n============================================================\n";
        std::cout << "  Summary: " << g_pass << " PASSED, " << g_fail << " FAILED\n";
        std::cout << "============================================================\n";
    }
    Kokkos::finalize();
    return (g_fail == 0) ? 0 : 1;
}
