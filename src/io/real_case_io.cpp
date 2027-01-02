#include "io/real_case_io.hpp"
#include "io/abi_radiance_op.hpp"
#include "io/dual_res_envar.hpp"
#include "io/ensemble_products.hpp"
#include "io/radar_p3_inverse.hpp"
#include "io/satellite_ops.hpp"
#include "dynamics/boundary.hpp"
#include "dynamics/ffsl/ffsl_da.hpp"
#include "physics/microphysics/p3_column.hpp"
#include "physics/radiation/radiation_column.hpp"
#include "physics/surface/surface_column.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
#include <netcdf.h>
#if defined(__has_include)
#  if __has_include(<netcdf_meta.h>)
#    include <netcdf_meta.h>
#  endif
#  if __has_include(<netcdf_filter.h>)
#    include <netcdf_filter.h>
#    define ECHO_HAS_NETCDF_FILTER_H 1
#  endif
#endif
#endif

namespace echo::io {

namespace {

// Process-wide mutex serializing all NetCDF-C / HDF5 calls (libhdf5 is typically built
// without --enable-threadsafe) while letting ForecastWriter overlap disk I/O with GPU steps.
std::recursive_mutex& netcdf_io_mutex() {
    static std::recursive_mutex mtx;
    return mtx;
}

std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool parse_obs_type(const std::string& tok, int& out_type) {
    std::string t = lower_copy(trim_copy(tok));
    if (t == "t2m" || t == "0")      { out_type = static_cast<int>(da::ObsType::T2m); return true; }
    if (t == "q2m" || t == "1")      { out_type = static_cast<int>(da::ObsType::Q2m); return true; }
    if (t == "u10m" || t == "2")     { out_type = static_cast<int>(da::ObsType::U10m); return true; }
    if (t == "v10m" || t == "3")     { out_type = static_cast<int>(da::ObsType::V10m); return true; }
    if (t == "theta3d" || t == "4")  { out_type = static_cast<int>(da::ObsType::Theta3D); return true; }
    if (t == "qv3d" || t == "5")     { out_type = static_cast<int>(da::ObsType::Qv3D); return true; }
    if (t == "u3d" || t == "6")      { out_type = static_cast<int>(da::ObsType::U3D); return true; }
    if (t == "v3d" || t == "7")      { out_type = static_cast<int>(da::ObsType::V3D); return true; }
    if (t == "radardbz" || t == "dbz" || t == "8") { out_type = static_cast<int>(da::ObsType::RadarDBZ); return true; }
    if (t == "w3d" || t == "9")      { out_type = static_cast<int>(da::ObsType::W3D); return true; }
    if (t == "t3d" || t == "temp3d" || t == "10") { out_type = static_cast<int>(da::ObsType::T3D); return true; }
    if (t == "psfc" || t == "p_sfc" || t == "ps" || t == "11") { out_type = static_cast<int>(da::ObsType::Psfc); return true; }
    if (t == "radaru3d" || t == "12") { out_type = static_cast<int>(da::ObsType::RadarU3D); return true; }
    if (t == "radarv3d" || t == "13") { out_type = static_cast<int>(da::ObsType::RadarV3D); return true; }
    if (t == "ceil" || t == "14")     { out_type = static_cast<int>(da::ObsType::Ceil); return true; }
    if (t == "clrsky" || t == "15")   { out_type = static_cast<int>(da::ObsType::ClrSky); return true; }
    if (t == "ipw" || t == "gps_ipw" || t == "gps-ipw" || t == "pwat" || t == "pw" || t == "16") {
        out_type = static_cast<int>(da::ObsType::IPW); return true;
    }
    if (t == "abi_wv62" || t == "wv62" || t == "abi8" || t == "17") {
        out_type = static_cast<int>(da::ObsType::ABI_WV62); return true;
    }
    if (t == "abi_wv69" || t == "wv69" || t == "abi9" || t == "18") {
        out_type = static_cast<int>(da::ObsType::ABI_WV69); return true;
    }
    if (t == "abi_wv73" || t == "wv73" || t == "abi10" || t == "19") {
        out_type = static_cast<int>(da::ObsType::ABI_WV73); return true;
    }
    if (t == "abi_ir103" || t == "ir103" || t == "abi13" || t == "20") {
        out_type = static_cast<int>(da::ObsType::ABI_IR103); return true;
    }
    if (t == "gpsro" || t == "gps_ro" || t == "gps-ro" || t == "ro" || t == "21") {
        out_type = static_cast<int>(da::ObsType::GPSRO); return true;
    }
    if (t == "mw_tb" || t == "mwtb" || t == "mw" || t == "atms" || t == "gmi" || t == "mhs" || t == "22") {
        out_type = static_cast<int>(da::ObsType::MW_TB); return true;
    }
    return false;
}

// NVCC forbids defining KOKKOS_LAMBDA inside a host lambda, so keep ensemble-max,
// interior float32 packing, and LCC Earth-wind rotation as free helper functions.
void compute_ens_max_2d(const View3D<Real>& f3, Real init_lo, int ne, int ng, int ny, int nx,
                        View2D<Real>& out2) {
    Kokkos::parallel_for(
        "fw.ens_max",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {ng, ng}, {ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int j, int i) {
            Real mx = init_lo;
            for (int e = 0; e < ne; ++e) mx = Kokkos::max(mx, f3(e, j, i));
            out2(j, i) = mx;
        });
}

using FWStageDev2D = Kokkos::View<float**, Kokkos::LayoutRight, MemSpace>;

void pack_interior_2d_f32(const View2D<Real>& src, int ng, int ny, int nx,
                          float fill_val, FWStageDev2D& dst) {
    Kokkos::parallel_for(
        "fw.pack_2d_f32",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny, nx}),
        KOKKOS_LAMBDA(int j, int i) {
            const float v = static_cast<float>(src(j + ng, i + ng));
            dst(j, i) = Kokkos::isfinite(v) ? v : fill_val;
        });
}

void pack_interior_3d_slice_f32(const View3D<Real>& src, int e, int ng, int ny, int nx,
                                float fill_val, FWStageDev2D& dst) {
    Kokkos::parallel_for(
        "fw.pack_3d_f32",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny, nx}),
        KOKKOS_LAMBDA(int j, int i) {
            const float v = static_cast<float>(src(e, j + ng, i + ng));
            dst(j, i) = Kokkos::isfinite(v) ? v : fill_val;
        });
}

void rotate_lcc_winds_to_earth_2d_f32(const View2D<Real>& u_in,
                                      const View2D<Real>& v_in,
                                      const View2D<Real>& lon_deg,
                                      const LambertConformalProjection& proj,
                                      int ng, int ny, int nx,
                                      bool check_fill_sentinel,
                                      float fill_val,
                                      FWStageDev2D& u_out,
                                      FWStageDev2D& v_out) {
    Kokkos::parallel_for(
        "fw.rotate_lcc_winds",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny, nx}),
        KOKKOS_LAMBDA(int j, int i) {
            const Real ug = u_in(j + ng, i + ng);
            const Real vg = v_in(j + ng, i + ng);
            if (check_fill_sentinel &&
                (!Kokkos::isfinite(ug) || !Kokkos::isfinite(vg) ||
                 ug <= Real(-900.0) || vg <= Real(-900.0))) {
                u_out(j, i) = fill_val;
                v_out(j, i) = fill_val;
                return;
            }
            Real ue = Real(0.0), vn = Real(0.0);
            proj.grid_to_earth_wind(ug, vg, static_cast<double>(lon_deg(j + ng, i + ng)), ue, vn);
            const float fu = static_cast<float>(ue);
            const float fv = static_cast<float>(vn);
            u_out(j, i) = Kokkos::isfinite(fu) ? fu : fill_val;
            v_out(j, i) = Kokkos::isfinite(fv) ? fv : fill_val;
        });
}

// Geostationary satellite viewing zenith angle [deg] clamped to [0, 66.4] (sec_theta <= 2.50).
ECHO_INLINE double eval_geo_zenith_deg(double lat_deg, double lon_deg, double sat_lon_deg) {
    constexpr double kDeg2Rad  = 3.14159265358979323846 / 180.0;
    constexpr double kSatRatio = 42164.16 / 6371.0;
    const double phi  = lat_deg * kDeg2Rad;
    const double dlam = (lon_deg - sat_lon_deg) * kDeg2Rad;
    if (!Kokkos::isfinite(phi) || !Kokkos::isfinite(dlam)) return 0.0;
    const double cos_psi = Kokkos::max(-1.0, Kokkos::min(1.0, Kokkos::cos(phi) * Kokkos::cos(dlam)));
    const double sin_psi = Kokkos::sqrt(Kokkos::max(0.0, 1.0 - cos_psi * cos_psi));
    const double zen_rad = Kokkos::atan2(kSatRatio * sin_psi, kSatRatio * cos_psi - 1.0);
    return Kokkos::max(0.0, Kokkos::min(66.4, zen_rad / kDeg2Rad));
}

// Namespace-scope P3-moment-aware GPU GOES ABI Band 13 (10.35 um) forward operator (0 B stack arrays, 0 extra SMEM).
// Decoupled from abi_radiance_op.hpp so EnVar ABI forward/TLM/adjoint & VarBC remain 100% untouched.
struct ForecastAbiIr103Context {
    double cp_rd, p0_d;
    bool has_nc, has_ice1_mom, has_2cat, has_ice2_mom, has_nr;
    ReferenceState::RefView thbar, pibar, rhobar;
    Grid::MetricView dz_s;
    View4D<Real> thp, pip, qv;
    View4D<StorageReal> qc, nc, qi, qir, bir, ni, qi2, qir2, bir2, ni2, qr, nr;

    ECHO_INLINE void eval_layer_ir103(int e, int k, int gj, int gi, double sec_th, double sub_scale,
                                      double& Tk, double& pfk, double& qvk, double& amk,
                                      double& tau_liq, double& tau_ice, double& tau_rain,
                                      double& cf_tot, double& tau_sub_raw) const {
        constexpr double kPi      = 3.14159265358979323846;
        constexpr double kRhoIce  = 917.0;
        constexpr double kRhoLiq  = 1000.0;
        const double pi_k = Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi) + pip(e, k, gj, gi)));
        const double th_k = Kokkos::max(150.0, static_cast<double>(thbar(k, gj, gi) + thp(e, k, gj, gi)));
        Tk  = Kokkos::max(160.0, Kokkos::min(350.0, th_k * pi_k));
        pfk = Kokkos::pow(pi_k, cp_rd);
        qvk = Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
        amk = Kokkos::max(0.0, static_cast<double>(rhobar(k, gj, gi) * dz_s(k, gj, gi)));
        const double path = amk * sec_th;

        const double qck  = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(e, k, gj, gi))));
        const double qi1k = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(e, k, gj, gi))));
        const double qi2k = has_2cat ? Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(e, k, gj, gi)))) : 0.0;
        const double qrk  = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qr(e, k, gj, gi))));

        // 1. Cloud liquid water (P3 2-moment r_eff in [4, 25] um; 10 um single-moment fallback)
        tau_liq = 0.0;
        if (qck > 1.0e-9) {
            double r_eff_c = 10.0e-6;
            if (has_nc) {
                const double nck = static_cast<double>(static_cast<float>(nc(e, k, gj, gi)));
                if (nck > 1.0) {
                    const double r_vol = Kokkos::cbrt((3.0 * qck) / (4.0 * kPi * kRhoLiq * nck));
                    r_eff_c = Kokkos::max(4.0e-6, Kokkos::min(25.0e-6, 1.08 * r_vol));
                }
            }
            const double q_abs_c = 1.18 * (1.0 - Kokkos::exp(-r_eff_c / 3.5e-6));
            const double k_abs_c = (0.75 * q_abs_c) / (kRhoLiq * r_eff_c);
            tau_liq = k_abs_c * qck * path;
        }

        // 2. Ice Category 1 (Fu 1996/1998 solid-ice generalized size D_ge with rime-dependent aggregate cap;
        //    chi_ice = 1.00 under Exp-Random cloud overlap)
        const double kChiIce13 = 1.00;
        double tau_ice1 = 0.0;
        if (qi1k > 1.0e-9) {
            double d_ge1 = Kokkos::max(30.0e-6, Kokkos::min(110.0e-6, (38.0 + 1.10 * (Tk - 213.15)) * 1.0e-6));
            if (has_ice1_mom) {
                const double ni1k = static_cast<double>(static_cast<float>(ni(e, k, gj, gi)));
                if (ni1k > 1.0) {
                    const double qir1k = Kokkos::min(qi1k, Kokkos::max(0.0, static_cast<double>(static_cast<float>(qir(e, k, gj, gi)))));
                    const double fr1   = Kokkos::max(0.0, Kokkos::min(1.0, qir1k / qi1k));
                    const double d_sol = Kokkos::cbrt((6.0 * (qi1k / ni1k)) / (kPi * kRhoIce));
                    const double d_max = (1.0 - fr1) * 160.0e-6 + fr1 * 600.0e-6;
                    d_ge1 = Kokkos::max(30.0e-6, Kokkos::min(d_max, 0.77 * d_sol));
                }
            }
            const double q_abs_i1 = 1.06 * (1.0 - Kokkos::exp(-d_ge1 / 7.0e-6));
            const double k_abs_i1 = (1.5 * q_abs_i1) / (kRhoIce * d_ge1);
            tau_ice1 = kChiIce13 * k_abs_i1 * qi1k * path;
        }

        // 3. Ice Category 2 (rimed convective snow/graupel/hail; 300 um D_ge single-moment fallback -> ~5.9 m^2/kg)
        double tau_ice2 = 0.0;
        if (qi2k > 1.0e-9) {
            double d_ge2 = 300.0e-6;
            if (has_ice2_mom) {
                const double ni2k = static_cast<double>(static_cast<float>(ni2(e, k, gj, gi)));
                if (ni2k > 1.0) {
                    const double d_sol2 = Kokkos::cbrt((6.0 * (qi2k / ni2k)) / (kPi * kRhoIce));
                    d_ge2 = Kokkos::max(180.0e-6, Kokkos::min(900.0e-6, 0.77 * d_sol2));
                }
            }
            const double k_abs_i2 = (1.5 * 1.08) / (kRhoIce * d_ge2);
            tau_ice2 = kChiIce13 * k_abs_i2 * qi2k * path;
        }

        // 4. Rain (P3 2-moment r_eff in [80, 1500] um; 250 um fallback)
        tau_rain = 0.0;
        if (qrk > 1.0e-9) {
            double r_eff_r = 250.0e-6;
            if (has_nr) {
                const double nrk = static_cast<double>(static_cast<float>(nr(e, k, gj, gi)));
                if (nrk > 1.0e-3) {
                    const double r_vol_r = Kokkos::cbrt((3.0 * qrk) / (4.0 * kPi * kRhoLiq * nrk));
                    r_eff_r = Kokkos::max(80.0e-6, Kokkos::min(1500.0e-6, 1.25 * r_vol_r));
                }
            }
            const double k_abs_r = (0.75 * 1.15) / (kRhoLiq * r_eff_r);
            tau_rain = k_abs_r * qrk * path;
        }

        // 5. Smooth resolved cloud fraction (zero step jump at 1e-7; phase-aware 0.15 g/kg liquid stratus vs
        //    0.025 g/kg upper-tropospheric cirrus ice overcast scales) + near-saturation sub-grid cirrus veil (RH_ice > 0.92)
        const double q_cond = qck + qi1k + qi2k;
        const double cf_res = (q_cond > 1.0e-7)
                                  ? Kokkos::min(1.0, qck / 1.5e-4 + (qi1k + qi2k) / 2.5e-5)
                                  : ((qrk > 1.0e-6) ? 0.35 : 0.0);
        const double sub_wt = Kokkos::max(0.0, 1.0 - cf_res);
        tau_sub_raw = 0.0;
        double cf_sub = 0.0;
        if (Tk >= 210.0 && Tk < 253.15 && pfk >= 0.18 && pfk <= 0.68 && sub_wt > 0.01 && qvk > 1.0e-7) {
            const double p_pa = p0_d * pfk;
            const double tc   = Tk - 273.15;
            const double es_i = 611.2 * Kokkos::exp(21.875 * tc / Kokkos::max(30.0, Tk - 7.66));
            const double qs_i = 0.622 * es_i / Kokkos::max(100.0, p_pa - es_i);
            const double rh_i = qvk / Kokkos::max(1.0e-8, qs_i);
            if (rh_i > 0.92 && rh_i < 1.35) {
                const double s_rh   = Kokkos::min(1.0, (rh_i - 0.92) / 0.06);
                const double s_hi   = (rh_i <= 1.15) ? 1.0 : Kokkos::max(0.0, (1.35 - rh_i) / 0.20);
                const double s_rh2  = s_rh * s_rh * s_hi;
                cf_sub              = 0.35 * sub_wt * s_rh2;
                const double qi_sub = Kokkos::min(1.2e-5, 0.045 * qs_i * s_rh2 * sub_wt);
                const double d_sub  = Kokkos::max(30.0e-6, Kokkos::min(55.0e-6, (30.0 + 0.60 * (Tk - 213.15)) * 1.0e-6));
                const double k_sub  = (1.5 * 1.05) / (kRhoIce * d_sub);
                tau_sub_raw         = k_sub * qi_sub * path;
            }
        }
        const double tau_sub = sub_scale * tau_sub_raw;
        tau_ice = tau_ice1 + tau_ice2 + tau_sub;
        cf_tot  = Kokkos::min(1.0, Kokkos::max(cf_res, cf_sub));
        if ((tau_liq + tau_ice + tau_rain) > 1.0e-8 && cf_tot < 1.0e-3) cf_tot = 1.0e-3;
    }

    // Conservative 2-stream Exponential-Random Overlap step (Hogan & Illingworth 2000; L_cf = 2000 m,
    // exact flux conservation for all alpha_cf in [0, 1], reduces to Max-Random at alpha_cf = 1; 0 stack arrays!)
    ECHO_INLINE static void step_max_rand_stream(double c_prev, double c_new, double alpha_cf,
                                                 double tr_g, double tr_in, double em_in, double Bk,
                                                 double& rad_clr, double& rad_cld) {
        const double c_min = Kokkos::min(c_prev, c_new);
        const double c_cc  = Kokkos::max(0.0, Kokkos::min(c_min,
            alpha_cf * c_min + (1.0 - alpha_cf) * c_prev * c_new));
        const double c_0c  = Kokkos::max(0.0, c_new - c_cc);
        const double c_c0  = Kokkos::max(0.0, c_prev - c_cc);
        const double c_00  = Kokkos::max(0.0, (1.0 - c_new) - c_c0);
        double in_clr = rad_clr;
        double in_cld = rad_cld;
        if (c_new > 1.0e-9) {
            in_cld = (c_cc * rad_cld + c_0c * rad_clr) / c_new;
        }
        if (c_new < 1.0 - 1.0e-9) {
            in_clr = (c_c0 * rad_cld + c_00 * rad_clr) / (1.0 - c_new);
        }
        const double next_clr = tr_g * in_clr + (1.0 - tr_g) * Bk;
        const double next_cld = (c_new > 1.0e-6) ? (tr_in * in_cld + em_in * Bk) : next_clr;
        rad_clr = next_clr;
        rad_cld = next_cld;
    }

    ECHO_INLINE double eval_member_bt(int e, int nz, int gj, int gi,
                                      double ts_k, double em_sfc, double zen_deg) const {
        const double kNu13   = 966.18;
        const double kCont13 = 0.76;
        const double kLcfM   = static_cast<double>(radiation::CLOUD_OVERLAP_DECORR_M);
        const double eps_v   = double(phys::eps_v);
        const double k_h2o[2] = {0.0012, 0.012};
        const double k_dry[2] = {1.0e-6, 6.0e-6};
        const double sec_th   = abi::zenith_deg_to_secant(zen_deg);

        // Pass 1 (top-down, scalar registers only): 2-stream Exp-Random downward radiance + sub-grid cirrus norm
        double rad_dn_clr_0 = 0.0, rad_dn_cld_0 = 0.0;
        double rad_dn_clr_1 = 0.0, rad_dn_cld_1 = 0.0;
        double c_prev_dn = 0.0;
        double dz_prev_dn = 0.0;
        double tau_sub_col_raw = 0.0;
        for (int k = nz - 1; k >= 0; --k) {
            double Tk = 0.0, pfk = 0.0, qvk = 0.0, amk = 0.0;
            double t_liq = 0.0, t_ice = 0.0, t_rain = 0.0, cf = 0.0, t_sub_raw = 0.0;
            eval_layer_ir103(e, k, gj, gi, sec_th, 1.0, Tk, pfk, qvk, amk,
                             t_liq, t_ice, t_rain, cf, t_sub_raw);
            tau_sub_col_raw += t_sub_raw;
            const double dz_k = Kokkos::max(0.0, static_cast<double>(dz_s(k, gj, gi)));
            const double alpha_cf = (k < nz - 1) ? Kokkos::exp(-0.5 * (dz_prev_dn + dz_k) / kLcfM) : 1.0;
            const double tau_cld = t_liq + t_ice + t_rain;
            const double c_eff   = (tau_cld > 1.0e-8 && cf > 1.0e-6) ? cf : 0.0;
            const double r_inf   = (tau_cld > 1.0e-8)
                                       ? ((0.0085 * t_ice + 0.003 * (t_liq + t_rain)) / tau_cld)
                                       : 0.0;
            double dB_unused = 0.0;
            const double Bk      = abi::planck_radiance(kNu13, Tk, dB_unused);
            const double p_broad = pfk * Kokkos::sqrt(260.0 / Tk);
            const double u_h2o   = qvk * amk;
            const double e_v     = (qvk / (eps_v + qvk)) * pfk;
            const double xc      = Kokkos::max(-3.0, Kokkos::min(3.0, 1800.0 * (1.0 / Tk - 1.0 / 296.0)));
            const double u_cont  = u_h2o * e_v * Kokkos::exp(xc);
            for (int g = 0; g < 2; ++g) {
                const double tau_g = sec_th * (k_h2o[g] * u_h2o * p_broad + kCont13 * u_cont + k_dry[g] * amk * p_broad);
                const double tr_g  = Kokkos::exp(-Kokkos::min(40.0, tau_g));
                double tr_in = tr_g, em_in = 1.0 - tr_g;
                if (c_eff > 1.0e-6) {
                    const double tau_in = Kokkos::min(40.0, tau_cld / Kokkos::max(1.0e-3, c_eff));
                    tr_in = Kokkos::exp(-Kokkos::min(40.0, tau_g + tau_in));
                    em_in = (1.0 - r_inf * (1.0 - Kokkos::exp(-tau_in))) * (1.0 - tr_in);
                }
                if (g == 0) step_max_rand_stream(c_prev_dn, c_eff, alpha_cf, tr_g, tr_in, em_in, Bk, rad_dn_clr_0, rad_dn_cld_0);
                else        step_max_rand_stream(c_prev_dn, c_eff, alpha_cf, tr_g, tr_in, em_in, Bk, rad_dn_clr_1, rad_dn_cld_1);
            }
            c_prev_dn = c_eff;
            dz_prev_dn = dz_k;
        }
        const double rad_dn_0 = (1.0 - c_prev_dn) * rad_dn_clr_0 + c_prev_dn * rad_dn_cld_0;
        const double rad_dn_1 = (1.0 - c_prev_dn) * rad_dn_clr_1 + c_prev_dn * rad_dn_cld_1;

        // Cap column sub-grid cirrus slant optical depth <= 0.10 so sub-grid cirrus stays a gentle translucent veil
        const double sub_scale = (tau_sub_col_raw > 0.10) ? (0.10 / tau_sub_col_raw) : 1.0;

        // Pass 2 (bottom-up, scalar registers only): 2-stream Exp-Random upward TOA radiance
        double dBs_unused = 0.0;
        const double B_sfc = abi::planck_radiance(kNu13, ts_k, dBs_unused);
        const double sfc_up_0 = em_sfc * B_sfc + (1.0 - em_sfc) * rad_dn_0;
        const double sfc_up_1 = em_sfc * B_sfc + (1.0 - em_sfc) * rad_dn_1;
        double rad_up_clr_0 = sfc_up_0, rad_up_cld_0 = sfc_up_0;
        double rad_up_clr_1 = sfc_up_1, rad_up_cld_1 = sfc_up_1;
        double c_prev_up = 0.0;
        double dz_prev_up = 0.0;
        for (int k = 0; k < nz; ++k) {
            double Tk = 0.0, pfk = 0.0, qvk = 0.0, amk = 0.0;
            double t_liq = 0.0, t_ice = 0.0, t_rain = 0.0, cf = 0.0, t_sub_raw = 0.0;
            eval_layer_ir103(e, k, gj, gi, sec_th, sub_scale, Tk, pfk, qvk, amk,
                             t_liq, t_ice, t_rain, cf, t_sub_raw);
            const double dz_k = Kokkos::max(0.0, static_cast<double>(dz_s(k, gj, gi)));
            const double alpha_cf = (k > 0) ? Kokkos::exp(-0.5 * (dz_prev_up + dz_k) / kLcfM) : 1.0;
            const double tau_cld = t_liq + t_ice + t_rain;
            const double c_eff   = (tau_cld > 1.0e-8 && cf > 1.0e-6) ? cf : 0.0;
            const double r_inf   = (tau_cld > 1.0e-8)
                                       ? ((0.0085 * t_ice + 0.003 * (t_liq + t_rain)) / tau_cld)
                                       : 0.0;
            double dB_unused = 0.0;
            const double Bk      = abi::planck_radiance(kNu13, Tk, dB_unused);
            const double p_broad = pfk * Kokkos::sqrt(260.0 / Tk);
            const double u_h2o   = qvk * amk;
            const double e_v     = (qvk / (eps_v + qvk)) * pfk;
            const double xc      = Kokkos::max(-3.0, Kokkos::min(3.0, 1800.0 * (1.0 / Tk - 1.0 / 296.0)));
            const double u_cont  = u_h2o * e_v * Kokkos::exp(xc);
            for (int g = 0; g < 2; ++g) {
                const double tau_g = sec_th * (k_h2o[g] * u_h2o * p_broad + kCont13 * u_cont + k_dry[g] * amk * p_broad);
                const double tr_g  = Kokkos::exp(-Kokkos::min(40.0, tau_g));
                double tr_in = tr_g, em_in = 1.0 - tr_g;
                if (c_eff > 1.0e-6) {
                    const double tau_in = Kokkos::min(40.0, tau_cld / Kokkos::max(1.0e-3, c_eff));
                    tr_in = Kokkos::exp(-Kokkos::min(40.0, tau_g + tau_in));
                    em_in = (1.0 - r_inf * (1.0 - Kokkos::exp(-tau_in))) * (1.0 - tr_in);
                }
                if (g == 0) step_max_rand_stream(c_prev_up, c_eff, alpha_cf, tr_g, tr_in, em_in, Bk, rad_up_clr_0, rad_up_cld_0);
                else        step_max_rand_stream(c_prev_up, c_eff, alpha_cf, tr_g, tr_in, em_in, Bk, rad_up_clr_1, rad_up_cld_1);
            }
            c_prev_up = c_eff;
            dz_prev_up = dz_k;
        }
        const double rad_up_0 = (1.0 - c_prev_up) * rad_up_clr_0 + c_prev_up * rad_up_cld_0;
        const double rad_up_1 = (1.0 - c_prev_up) * rad_up_clr_1 + c_prev_up * rad_up_cld_1;
        const double rad_toa  = 0.60 * rad_up_0 + 0.40 * rad_up_1;
        double dTB_unused = 0.0;
        return abi::inv_planck_bt(kNu13, rad_toa, dTB_unused);
    }
};

// v5.3.5: On-GPU P3-moment-aware simulated GOES ABI Band 13 (10.35 um) all-sky brightness temperature [K]
// with delta-Eddington IR cloud-top emissivity, translucent sub-grid upper-tropospheric cirrus veil,
// and seamless GOES-East (-75.2W) / GOES-West (-137.2W) viewing-zenith composite (BF16-safe, 0 extra SMEM).
void compute_bt_ir103_mean_2d_impl(const Grid& grid,
                                   const ReferenceState& ref,
                                   const State& state,
                                   View2D<Real>& out_bt) {
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double cp_rd  = double(phys::cp) / double(phys::Rd);
    const double p0_d   = double(phys::p0);
    const bool has_2cat = state.has_p3_2cat();
    const bool has_nc   = (state.nc.size() > 0);
    const bool has_i1m  = (state.ni.size() > 0 && state.qir.size() > 0 && state.bir.size() > 0);
    const bool has_i2m  = (has_2cat && state.ni2.size() > 0 && state.qir2.size() > 0 && state.bir2.size() > 0);
    const bool has_nr   = (state.nr.size() > 0);
    const bool use_goes_geom = grid.cfg.enable_map_factors;

    auto lat_v  = grid.lat;
    auto lon_v  = grid.lon;
    auto tskin  = state.sfc.t_skin;
    auto lm     = state.sfc.land_mask;
    auto snow   = state.sfc.snow_swe;
    auto em_lnd = state.sfc.emiss_land;

    const ForecastAbiIr103Context ctx{
        cp_rd, p0_d, has_nc, has_i1m, has_2cat, has_i2m, has_nr,
        ref.theta_bar, ref.pi_bar, ref.rho_bar, grid.dz_s,
        state.theta_p, state.pi_p, state.qv,
        state.qc, state.nc, state.qi, state.qir, state.bir, state.ni,
        state.qi2, state.qir2, state.bir2, state.ni2, state.qr, state.nr};

    Kokkos::parallel_for(
        "fw.bt_ir103_mean",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {ng, ng}, {ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int gj, int gi) {
            double zen_deg = 0.0;
            if (use_goes_geom) {
                // SAT-G1: Seamless GOES-East (GOES-19, -75.2W) / GOES-West (GOES-18, -137.2W) viewing zenith
                // blended smoothly across the -106.2W midpoint (exact GOES-19 for lon >= -103.2W; zero West limb darkening).
                const double lat_d = static_cast<double>(lat_v(gj, gi));
                const double lon_d = static_cast<double>(lon_v(gj, gi));
                if (Kokkos::isfinite(lat_d) && Kokkos::isfinite(lon_d)) {
                    const double zen_east = eval_geo_zenith_deg(lat_d, lon_d, -75.2);
                    const double zen_west = eval_geo_zenith_deg(lat_d, lon_d, -137.2);
                    const double t_east   = Kokkos::max(0.0, Kokkos::min(1.0, (lon_d - (-109.2)) / 6.0));
                    const double w_east   = t_east * t_east * (3.0 - 2.0 * t_east);
                    zen_deg = w_east * zen_east + (1.0 - w_east) * zen_west;
                }
            }
            const double fl = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(lm(gj, gi))));
            const double em_base = Kokkos::max(0.85, Kokkos::min(0.995, static_cast<double>(em_lnd(gj, gi))));
            double bt_sum = 0.0;
            for (int e = 0; e < ne; ++e) {
                const double sn = Kokkos::max(0.0, static_cast<double>(snow(e, gj, gi)));
                const double fs = Kokkos::min(1.0, sn / 25.0);
                const double em_l = em_base +
                                    Kokkos::max(0.0, (fs - 0.2) / 0.8) * Kokkos::max(0.0, 0.985 - em_base);
                const double em_sfc = fl * em_l + (1.0 - fl) * 0.985;
                const double ts_raw = static_cast<double>(tskin(e, gj, gi));
                const double ts_k   = Kokkos::isfinite(ts_raw) ? Kokkos::max(170.0, Kokkos::min(360.0, ts_raw)) : 275.0;
                const double bt_e   = ctx.eval_member_bt(e, nz, gj, gi, ts_k, em_sfc, zen_deg);
                bt_sum += Kokkos::isfinite(bt_e) ? bt_e : 250.0;
            }
            out_bt(gj, gi) = static_cast<Real>(bt_sum * inv_ne);
        });
}

// v5.3.7: On-demand 0-B permanent-VRAM 5-band x 2-g correlated-k TOA outgoing longwave radiation [W m^-2]
// matching radiation_column.hpp's Planck LUT, P3 2-cat ice/liquid + CB2002 sub-grid cloud optics,
// fine-mode smoke LW absorption, and conservative maximum-random cloud overlap (0 per-thread stack arrays!).
struct ForecastOlrContext {
    double cp_rd = 3.5;
    double p0_d  = 100000.0;
    bool has_nc    = false;
    bool has_i1m   = false;
    bool has_2cat  = false;
    bool has_smoke = false;
    bool has_tke   = false;
    bool has_pblh  = false;
    ReferenceState::RefView th_bar, pi_bar, rho_bar;
    Grid::MetricView dz_s;
    View4D<Real> thp, pip, qv, tke;
    View4D<StorageReal> qc, nc, qi, qir, bir, ni, qi2, q_smoke;
    View3D<Real> pblh;

    ECHO_INLINE void eval_thl_qt_thv_(int e, int idx, int gj, int gi,
                                      Real cp_r, Real lv_r, Real rv_m1,
                                      Real& thl_o, Real& qt_o, Real& thv_o) const {
        const Real pi_i = Kokkos::max(Real(0.05), pi_bar(idx, gj, gi) + pip(e, idx, gj, gi));
        const Real th_i = th_bar(idx, gj, gi) + thp(e, idx, gj, gi);
        const Real qv_i = Kokkos::max(Real(0.0), qv(e, idx, gj, gi));
        const Real qc_i = Kokkos::max(Real(0.0), static_cast<Real>(qc(e, idx, gj, gi)));
        thl_o = (qc_i > Real(1.0e-12)) ? (th_i - (lv_r / (cp_r * pi_i)) * qc_i) : th_i;
        qt_o  = qv_i + qc_i;
        thv_o = th_i * (Real(1.0) + rv_m1 * qv_i - qc_i);
    }

    ECHO_INLINE void eval_layer_lw(int e, int k, int nz, int gj, int gi, Real smoke_cap_scale,
                                   Real& T_k, Real& u_h2o_pb, Real& u_air_pb,
                                   Real& u_cont, Real& u_o3_spf,
                                   Real& cf_out, Real& tr_cld_lw_out) const {
        const Real p0_r  = static_cast<Real>(p0_d);
        const Real g_r   = Real(phys::g);
        const Real cp_r  = Real(phys::cp);
        const Real lv_r  = Real(phys::Lv);
        const Real rv_m1 = Real(phys::rv_rd_m1);

        const Real pi_k  = Kokkos::max(Real(0.05), pi_bar(k, gj, gi) + pip(e, k, gj, gi));
        const Real s_pi  = Kokkos::sqrt(pi_k);
        const Real pf_k  = pi_k * pi_k * pi_k * s_pi;
        const Real s_pf  = Kokkos::sqrt(pf_k);
        const Real p_k   = p0_r * pf_k;
        const Real th_c  = th_bar(k, gj, gi) + thp(e, k, gj, gi);
        T_k              = Kokkos::max(Real(170.0), Kokkos::min(Real(350.0), th_c * pi_k));
        const Real dz_k  = dz_s(k, gj, gi);
        const Real air_m = rho_bar(k, gj, gi) * dz_k;
        const Real qv_k  = Kokkos::max(Real(0.0), qv(e, k, gj, gi));
        const Real qc_k  = Kokkos::max(Real(0.0), static_cast<Real>(qc(e, k, gj, gi)));
        const Real h2o_m = qv_k * air_m;

        const Real p_broad = s_pf * Kokkos::sqrt(s_pf) * Kokkos::sqrt(Real(260.0) / T_k);
        const Real e_h2o   = (qv_k / (static_cast<Real>(phys::eps_v) + qv_k)) * pf_k;
        const Real t_cont  = radiation::rad_fast_exp(Kokkos::max(
            Real(-3.0), Kokkos::min(Real(3.0), Real(1800.0) * (Real(1.0) / T_k - Real(1.0 / 296.0)))));
        u_cont   = h2o_m * e_h2o * t_cont;
        u_o3_spf = radiation::ozone_mmr_profile(pf_k) * air_m * s_pf;
        u_h2o_pb = h2o_m * p_broad;
        u_air_pb = air_m * p_broad;

        Real t_lw_liq = Real(0.0);
        if (qc_k > Real(1.0e-10)) {
            Real r_eff_c = Real(1.0e-5);
            if (has_nc) {
                const Real nc_k = static_cast<Real>(nc(e, k, gj, gi));
                if (nc_k > Real(1.0e3)) {
                    const Real r_v = Kokkos::cbrt(
                        Real(3.0) * qc_k / (Real(4.0) * static_cast<Real>(phys::pi_num) * Real(1000.0) * nc_k));
                    r_eff_c = Kokkos::max(Real(4.0e-6), Kokkos::min(Real(2.5e-5), Real(1.08) * r_v));
                }
            }
            t_lw_liq = Real(1.3) * (qc_k * air_m) / (Real(1000.0) * r_eff_c);
        }

        Real t_lw_ice = Real(0.0);
        const Real qi_k = Kokkos::max(Real(0.0), static_cast<Real>(qi(e, k, gj, gi)));
        if (qi_k > Real(1.0e-10)) {
            Real rho_eff = Real(200.0);
            Real r_eff_i = Real(4.0e-5);
            if (has_i1m) {
                const Real qir_k = Kokkos::min(qi_k, Kokkos::max(Real(0.0), static_cast<Real>(qir(e, k, gj, gi))));
                const Real bir_k = Kokkos::max(Real(0.0), static_cast<Real>(bir(e, k, gj, gi)));
                const Real ni_k  = Kokkos::max(Real(1.0), static_cast<Real>(ni(e, k, gj, gi)));
                const Real fr    = qir_k / qi_k;
                const Real rho_r = (bir_k > Real(1.0e-15) && qir_k > Real(1.0e-10))
                                       ? Kokkos::max(Real(50.0), Kokkos::min(Real(900.0), qir_k / bir_k))
                                       : Real(300.0);
                rho_eff = (Real(1.0) - fr) * Real(100.0) + fr * rho_r;
                const Real d_i = Kokkos::cbrt(
                    Real(6.0) * (qi_k / ni_k) / (static_cast<Real>(phys::pi_num) * rho_eff));
                r_eff_i = Kokkos::max(Real(1.5e-5), Kokkos::min(Real(3.0e-3), Real(0.5) * d_i));
            }
            t_lw_ice = (qi_k * air_m) / (rho_eff * r_eff_i);
        }
        Real qi2_k = Real(0.0);
        if (has_2cat) {
            qi2_k = Kokkos::max(Real(0.0), static_cast<Real>(qi2(e, k, gj, gi)));
            if (qi2_k > Real(1.0e-10)) {
                t_lw_ice += (qi2_k * air_m) / (Real(700.0) * Real(1.5e-4));
            }
        }

        const Real q_cond = qc_k + qi_k + qi2_k;
        Real cf   = (q_cond > Real(1.0e-7)) ? Kokkos::min(Real(1.0), q_cond / Real(4.0e-5)) : Real(0.0);
        Real t_lw = t_lw_liq + t_lw_ice;

        const Real sub_wt = Kokkos::max(Real(0.0), Real(1.0) - q_cond / Real(4.0e-5));
        if (qv_k > Real(1.0e-6) && sub_wt > Real(0.01)) {
            Real z_c = Real(0.0);
            for (int kk = 0; kk < k; ++kk) z_c += dz_s(kk, gj, gi);
            z_c += Real(0.5) * dz_k;

            const int km = (k > 0) ? (k - 1) : 0;
            const int kp = (k + 1 < nz) ? (k + 1) : (nz - 1);
            const Real dz_m = dz_s(km, gj, gi);
            const Real dz_p = dz_s(kp, gj, gi);
            const Real z_m  = (k > 0) ? (z_c - Real(0.5) * (dz_k + dz_m)) : z_c;
            const Real z_p  = (k + 1 < nz) ? (z_c + Real(0.5) * (dz_k + dz_p)) : z_c;

            Real thl_c = Real(0.0), qt_c = Real(0.0), thv_c = Real(0.0);
            Real thl_m = Real(0.0), qt_m = Real(0.0), thv_m = Real(0.0);
            Real thl_p = Real(0.0), qt_p = Real(0.0), thv_p = Real(0.0);
            eval_thl_qt_thv_(e, k,  gj, gi, cp_r, lv_r, rv_m1, thl_c, qt_c, thv_c);
            eval_thl_qt_thv_(e, km, gj, gi, cp_r, lv_r, rv_m1, thl_m, qt_m, thv_m);
            eval_thl_qt_thv_(e, kp, gj, gi, cp_r, lv_r, rv_m1, thl_p, qt_p, thv_p);

            const Real inv_dz  = Real(1.0) / Kokkos::max(Real(1.0), z_p - z_m);
            const Real dthl_dz = (thl_p - thl_m) * inv_dz;
            const Real dqt_dz  = (qt_p - qt_m) * inv_dz;
            const Real n2_loc  = (g_r / Kokkos::max(Real(140.0), thv_c)) * (thv_p - thv_m) * inv_dz;
            const Real e_k     = has_tke ? Kokkos::max(Real(1.0e-4), tke(e, k, gj, gi)) : Real(0.01);
            const Real h_pbl   = has_pblh ? pblh(e, gj, gi) : Real(1000.0);
            // Sync RAD-1 / F5 bounded elevated low-stratus retention & dawn-fog taper with radiation_column.hpp
            const bool has_res_cond = (q_cond > Real(1.0e-6));
            const Real tz_lo = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (z_c - Real(180.0)) / Real(60.0)));
            const Real tz_hi = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(2500.0) - z_c) / Real(400.0)));
            const Real s_lo  = tz_lo * tz_lo * (Real(3.0) - Real(2.0) * tz_lo);
            const Real s_hi  = tz_hi * tz_hi * (Real(3.0) - Real(2.0) * tz_hi);
            const Real z_elev_rad1     = s_lo * s_hi;
            const Real h_pbl_floor_sub = Real(100.0) + z_elev_rad1 * Real(350.0);
            const Real h_pbl_floor     = has_res_cond ? Real(600.0) : h_pbl_floor_sub;
            const Real h_eff   = (z_c <= Real(1.35) * h_pbl && e_k > Real(0.05))
                                     ? Kokkos::max(h_pbl_floor, Kokkos::min(Real(1000.0), h_pbl))
                                     : Real(1000.0);
            const Real qs_l = radiation::qsat_liquid(T_k, p_k);
            const auto sv_l = turbulence::pbl_subgrid_sigma_s(
                T_k, pi_k, qs_l, z_c, e_k, dthl_dz, dqt_dz, n2_loc, h_eff);
            Real qs      = qs_l;
            Real ext_sub = Real(150.0);
            Real sigma_s = sv_l.sigma_s;
            Real a_l_eff = sv_l.a_l;
            if (T_k < Real(269.15)) {
                const Real tc   = T_k - Real(273.15);
                const Real es_i = Real(611.2) * radiation::rad_fast_exp(
                    Real(21.875) * tc / Kokkos::max(Real(30.0), T_k - Real(7.66)));
                const Real qs_i = static_cast<Real>(phys::eps_v) * es_i / Kokkos::max(Real(100.0), p_k - es_i);
                const Real f_wbf = Real(1.0) / (Real(1.0) + e_k / Real(0.12));
                const Real fi_bl = sv_l.f_stab * f_wbf *
                                   Kokkos::max(Real(0.0), Kokkos::min(Real(0.75), (Real(269.15) - T_k) / Real(15.0)));
                const Real fi_cold = (T_k < Real(248.15))
                                         ? Kokkos::min(Real(1.0), (Real(248.15) - T_k) * Real(0.05))
                                         : Real(0.0);
                const Real fi = Kokkos::max(fi_bl, fi_cold);
                if (fi > Real(1.0e-4)) {
                    const Real w_cir   = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(253.15) - T_k) / Real(20.0)));
                    const Real ext_ice = Real(60.0) - Real(35.0) * w_cir;
                    qs      = (Real(1.0) - fi) * qs_l + fi * qs_i;
                    ext_sub = (Real(1.0) - fi) * Real(150.0) + fi * ext_ice;
                    const auto sv_m = turbulence::pbl_subgrid_sigma_s(
                        T_k, pi_k, qs, z_c, e_k, dthl_dz, dqt_dz, n2_loc, h_eff);
                    sigma_s = sv_m.sigma_s;
                    a_l_eff = sv_m.a_l;
                }
            }
            const Real q1 = a_l_eff * (qt_c - qs) / Kokkos::max(Real(1.0e-7), sigma_s);
            Real cf_sub = Real(0.0), ql_norm = Real(0.0);
            const bool allow_ovc_eff = has_res_cond || (z_elev_rad1 > Real(0.5));
            turbulence::cb2002_cloud_pdf(q1, cf_sub, ql_norm, allow_ovc_eff);
            Real z_taper = Real(1.0);
            if (q_cond <= Real(1.0e-7)) {
                const Real tz = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (z_c - Real(80.0)) / Real(100.0)));
                z_taper = tz * tz * (Real(3.0) - Real(2.0) * tz);
            }
            if (cf_sub > Real(0.0) && z_taper > Real(0.0)) {
                const Real cf_eff = cf_sub * z_taper;
                if (cf_eff > cf) cf = cf_eff;
                const Real lwp_sub = z_taper * sub_wt * ql_norm * sigma_s * air_m;
                t_lw += Real(0.75) * Kokkos::min(Real(8.0), ext_sub * lwp_sub);
            }
        }

        cf_out = cf;
        if (cf > Real(1.0e-4)) {
            const Real inv_cf   = Real(1.0) / Kokkos::max(Real(0.05), cf);
            const Real tau_lw_k = Kokkos::min(Real(60.0), t_lw * inv_cf);
            tr_cld_lw_out = radiation::rad_fast_exp(-Kokkos::min(Real(25.0), Real(1.66) * tau_lw_k));
        } else {
            tr_cld_lw_out = Real(1.0);
        }
        (void)smoke_cap_scale;
    }

    ECHO_INLINE double eval_member_olr(int e, int nz, int gj, int gi,
                                       Real ts_k, Real em_sfc) const {
        const Real lw_gw0 = Real(0.60), lw_gw1 = Real(0.40);
        const Real lw_gw_dn_b0_0 = Real(0.42), lw_gw_dn_b0_1 = Real(0.58);
        const Real lw_kh2o[5][2] = {
            {Real(0.235),  Real(6.00)},
            {Real(0.026),  Real(0.85)},
            {Real(0.0012), Real(0.014)},
            {Real(0.38),   Real(7.00)},
            {Real(0.02),   Real(0.30)}
        };
        const Real lw_kco2[5][2] = {
            {Real(1.5e-6), Real(8.0e-6)},
            {Real(8.9e-5), Real(1.2e-3)},
            {Real(1.0e-6), Real(6.0e-6)},
            {Real(1.0e-6), Real(5.0e-6)},
            {Real(2.5e-5), Real(2.5e-4)}
        };
        const Real lw_kcont_up[5] = {Real(0.25), Real(0.12), Real(0.76), Real(0.04), Real(0.0)};
        const Real lw_kcont_dn[5] = {Real(0.25), Real(0.12), Real(0.58), Real(0.04), Real(0.0)};
        const Real lw_d_up        = Real(1.66);
        const Real lw_d_dn        = Real(1.95);
        const Real lw_ko3_b2      = Real(132.0);
        const Real exp_m25        = radiation::rad_fast_exp(Real(-25.0));

        Real smoke_cap_scale = Real(1.0);
        bool col_has_smoke   = false;
        if (has_smoke) {
            Real tau550_col = Real(0.0);
            for (int k = 0; k < nz; ++k) {
                const Real qs_k = Kokkos::max(Real(0.0), static_cast<Real>(q_smoke(e, k, gj, gi)));
                if (qs_k > Real(1.0e-12)) {
                    tau550_col += radiation::SMOKE_EXT_550 * qs_k * (rho_bar(k, gj, gi) * dz_s(k, gj, gi));
                }
            }
            if (tau550_col > Real(1.0e-7)) {
                col_has_smoke = true;
                if (tau550_col > radiation::SMOKE_AOD_CAP) {
                    smoke_cap_scale = radiation::SMOKE_AOD_CAP / tau550_col;
                }
            }
        }

        const Real ts2   = ts_k * ts_k;
        const Real b_sfc = radiation::SIGMA_SB * ts2 * ts2;
        Real w_sfc[5];
        radiation::planck_band_weights(ts_k, w_sfc);

        double olr_tot = 0.0;
        for (int b = 0; b < 5; ++b) {
            const Real b_sfc_b  = w_sfc[b] * b_sfc;
            const bool has_cont = (b < 4);
            const bool has_o3   = (b == 2);
            const Real kh0 = lw_kh2o[b][0], kh1 = lw_kh2o[b][1];
            const Real kc0 = lw_kco2[b][0], kc1 = lw_kco2[b][1];
            const Real kcnt_up = lw_kcont_up[b];
            const Real kcnt_dn = lw_kcont_dn[b];
            // Sync P1-LW Band-0 downward stream diffusivity & weights with radiation_column.hpp
            const Real d_dn_b  = (b == 0) ? lw_d_up : lw_d_dn;
            const Real wg0_dn  = (b == 0) ? lw_gw_dn_b0_0 : lw_gw0;
            const Real wg1_dn  = (b == 0) ? lw_gw_dn_b0_1 : lw_gw1;

            // Pass 1 (top-down, scalar registers only): exact max-random overlap downward LW flux at surface
            Real f0_dn_clr = Real(0.0), f0_dn_cld = Real(0.0);
            Real f1_dn_clr = Real(0.0), f1_dn_cld = Real(0.0);
            Real c_prev = Real(0.0);
            Real c0_sfc = Real(0.0);
            for (int k = nz - 1; k >= 0; --k) {
                Real Tk = Real(0.0), uh_pb = Real(0.0), ua_pb = Real(0.0);
                Real u_cnt = Real(0.0), u_o3 = Real(0.0), ck = Real(0.0), tr_cld_lw = Real(1.0);
                eval_layer_lw(e, k, nz, gj, gi, smoke_cap_scale,
                              Tk, uh_pb, ua_pb, u_cnt, u_o3, ck, tr_cld_lw);
                if (k == 0) c0_sfc = ck;
                Real tau_common = has_cont ? (kcnt_dn * u_cnt) : Real(0.0);
                if (has_o3) tau_common += lw_ko3_b2 * u_o3;
                if (col_has_smoke) {
                    const Real qs_k = Kokkos::max(Real(0.0), static_cast<Real>(q_smoke(e, k, gj, gi)));
                    if (qs_k > Real(1.0e-12)) {
                        tau_common += radiation::smoke_lw_tau(
                            smoke_cap_scale * radiation::SMOKE_EXT_550 * qs_k * (rho_bar(k, gj, gi) * dz_s(k, gj, gi)));
                    }
                }
                const Real tr0_clr = radiation::rad_fast_exp(-Kokkos::min(Real(25.0), d_dn_b * (kh0 * uh_pb + kc0 * ua_pb + tau_common)));
                const Real tr1_clr = radiation::rad_fast_exp(-Kokkos::min(Real(25.0), d_dn_b * (kh1 * uh_pb + kc1 * ua_pb + tau_common)));
                const Real tr0_cld = (ck > Real(1.0e-4)) ? Kokkos::max(exp_m25, tr0_clr * tr_cld_lw) : tr0_clr;
                const Real tr1_cld = (ck > Real(1.0e-4)) ? Kokkos::max(exp_m25, tr1_clr * tr_cld_lw) : tr1_clr;

                const Real p_cc = (c_prev > Real(1.0e-6)) ? (Kokkos::min(c_prev, ck) / c_prev) : Real(0.0);
                const Real p_0c = (c_prev < Real(1.0) - Real(1.0e-6))
                                      ? (Kokkos::max(Real(0.0), ck - c_prev) / (Real(1.0) - c_prev))
                                      : Real(0.0);
                const Real in0_cld = p_cc * f0_dn_cld + p_0c * f0_dn_clr;
                const Real in0_clr = (Real(1.0) - p_cc) * f0_dn_cld + (Real(1.0) - p_0c) * f0_dn_clr;
                const Real in1_cld = p_cc * f1_dn_cld + p_0c * f1_dn_clr;
                const Real in1_clr = (Real(1.0) - p_cc) * f1_dn_cld + (Real(1.0) - p_0c) * f1_dn_clr;

                const Real b_em = radiation::planck_band_emission(Tk, b);
                const Real b0_k = wg0_dn * b_em;
                const Real b1_k = wg1_dn * b_em;
                f0_dn_clr = tr0_clr * in0_clr + (Real(1.0) - tr0_clr) * (Real(1.0) - ck) * b0_k;
                f0_dn_cld = tr0_cld * in0_cld + (Real(1.0) - tr0_cld) * ck * b0_k;
                f1_dn_clr = tr1_clr * in1_clr + (Real(1.0) - tr1_clr) * (Real(1.0) - ck) * b1_k;
                f1_dn_cld = tr1_cld * in1_cld + (Real(1.0) - tr1_cld) * ck * b1_k;
                c_prev = ck;
            }

            // Surface emission + reflection partitioned into layer-0 clear/cloudy subcolumns
            Real f0_up_clr = em_sfc * (Real(1.0) - c0_sfc) * (lw_gw0 * b_sfc_b) + (Real(1.0) - em_sfc) * f0_dn_clr;
            Real f0_up_cld = em_sfc * c0_sfc * (lw_gw0 * b_sfc_b) + (Real(1.0) - em_sfc) * f0_dn_cld;
            Real f1_up_clr = em_sfc * (Real(1.0) - c0_sfc) * (lw_gw1 * b_sfc_b) + (Real(1.0) - em_sfc) * f1_dn_clr;
            Real f1_up_cld = em_sfc * c0_sfc * (lw_gw1 * b_sfc_b) + (Real(1.0) - em_sfc) * f1_dn_cld;

            // Pass 2 (bottom-up, scalar registers only): exact max-random overlap upward LW flux to TOA
            c_prev = c0_sfc;
            for (int k = 0; k < nz; ++k) {
                Real Tk = Real(0.0), uh_pb = Real(0.0), ua_pb = Real(0.0);
                Real u_cnt = Real(0.0), u_o3 = Real(0.0), ck = Real(0.0), tr_cld_lw = Real(1.0);
                eval_layer_lw(e, k, nz, gj, gi, smoke_cap_scale,
                              Tk, uh_pb, ua_pb, u_cnt, u_o3, ck, tr_cld_lw);
                Real in0_cld = f0_up_cld, in0_clr = f0_up_clr;
                Real in1_cld = f1_up_cld, in1_clr = f1_up_clr;
                if (k > 0) {
                    const Real p_cc = (c_prev > Real(1.0e-6)) ? (Kokkos::min(c_prev, ck) / c_prev) : Real(0.0);
                    const Real p_0c = (c_prev < Real(1.0) - Real(1.0e-6))
                                          ? (Kokkos::max(Real(0.0), ck - c_prev) / (Real(1.0) - c_prev))
                                          : Real(0.0);
                    in0_cld = p_cc * f0_up_cld + p_0c * f0_up_clr;
                    in0_clr = (Real(1.0) - p_cc) * f0_up_cld + (Real(1.0) - p_0c) * f0_up_clr;
                    in1_cld = p_cc * f1_up_cld + p_0c * f1_up_clr;
                    in1_clr = (Real(1.0) - p_cc) * f1_up_cld + (Real(1.0) - p_0c) * f1_up_clr;
                }

                Real tau_common = has_cont ? (kcnt_up * u_cnt) : Real(0.0);
                if (has_o3) tau_common += lw_ko3_b2 * u_o3;
                if (col_has_smoke) {
                    const Real qs_k = Kokkos::max(Real(0.0), static_cast<Real>(q_smoke(e, k, gj, gi)));
                    if (qs_k > Real(1.0e-12)) {
                        tau_common += radiation::smoke_lw_tau(
                            smoke_cap_scale * radiation::SMOKE_EXT_550 * qs_k * (rho_bar(k, gj, gi) * dz_s(k, gj, gi)));
                    }
                }
                const Real tr0_clr = radiation::rad_fast_exp(-Kokkos::min(Real(25.0), lw_d_up * (kh0 * uh_pb + kc0 * ua_pb + tau_common)));
                const Real tr1_clr = radiation::rad_fast_exp(-Kokkos::min(Real(25.0), lw_d_up * (kh1 * uh_pb + kc1 * ua_pb + tau_common)));
                const Real tr0_cld = (ck > Real(1.0e-4)) ? Kokkos::max(exp_m25, tr0_clr * tr_cld_lw) : tr0_clr;
                const Real tr1_cld = (ck > Real(1.0e-4)) ? Kokkos::max(exp_m25, tr1_clr * tr_cld_lw) : tr1_clr;

                const Real b_em = radiation::planck_band_emission(Tk, b);
                const Real b0_k = lw_gw0 * b_em;
                const Real b1_k = lw_gw1 * b_em;
                f0_up_clr = tr0_clr * in0_clr + (Real(1.0) - tr0_clr) * (Real(1.0) - ck) * b0_k;
                f0_up_cld = tr0_cld * in0_cld + (Real(1.0) - tr0_cld) * ck * b0_k;
                f1_up_clr = tr1_clr * in1_clr + (Real(1.0) - tr1_clr) * (Real(1.0) - ck) * b1_k;
                f1_up_cld = tr1_cld * in1_cld + (Real(1.0) - tr1_cld) * ck * b1_k;
                c_prev = ck;
            }
            olr_tot += static_cast<double>((f0_up_clr + f0_up_cld) + (f1_up_clr + f1_up_cld));
        }
        return olr_tot;
    }
};

void compute_olr_mean_2d_impl(const Grid& grid,
                              const ReferenceState& ref,
                              const State& state,
                              View2D<Real>& out_olr) {
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double cp_rd  = double(phys::cp) / double(phys::Rd);
    const double p0_d   = double(phys::p0);
    const bool has_nc    = (state.nc.size() > 0);
    const bool has_i1m   = (state.ni.size() > 0 && state.qir.size() > 0 && state.bir.size() > 0);
    const bool has_2cat  = state.has_p3_2cat();
    const bool has_smoke = (state.q_smoke.size() > 0);
    const bool has_tke   = (state.tke.size() > 0);
    const bool has_pblh  = (state.sfc.pblh.size() > 0);
    const bool has_ice_f = (state.sfc.ice_frac.size() > 0);
    const bool has_urban = (state.sfc.urban_frac.size() > 0);

    auto tskin   = state.sfc.t_skin;
    auto lm      = state.sfc.land_mask;
    auto snow    = state.sfc.snow_swe;
    auto em_lnd  = state.sfc.emiss_land;
    auto ice_frc = state.sfc.ice_frac;
    auto urb_frc = state.sfc.urban_frac;

    const ForecastOlrContext ctx{
        cp_rd, p0_d, has_nc, has_i1m, has_2cat, has_smoke, has_tke, has_pblh,
        ref.theta_bar, ref.pi_bar, ref.rho_bar, grid.dz_s,
        state.theta_p, state.pi_p, state.qv, state.tke,
        state.qc, state.nc, state.qi, state.qir, state.bir, state.ni,
        state.qi2, state.q_smoke, state.sfc.pblh};

    Kokkos::parallel_for(
        "fw.olr_mean",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {ng, ng}, {ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int gj, int gi) {
            const Real f_land  = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), lm(gj, gi)));
            const Real f_ice   = has_ice_f
                                     ? ((Real(1.0) - f_land) * Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), ice_frc(gj, gi))))
                                     : Real(0.0);
            const Real f_wat   = Kokkos::max(Real(0.0), Real(1.0) - f_land - f_ice);
            const Real urban_v = has_urban ? urb_frc(gj, gi) : Real(0.0);
            double olr_sum = 0.0;
            for (int e = 0; e < ne; ++e) {
                const Real em_s  = echo::surface::compute_surface_emissivity(
                    f_land, f_ice, f_wat, em_lnd(gj, gi), snow(e, gj, gi), urban_v);
                const Real ts_r  = tskin(e, gj, gi);
                const Real ts_k  = Kokkos::isfinite(ts_r) ? Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), ts_r)) : Real(275.0);
                const double olr_e = ctx.eval_member_olr(e, nz, gj, gi, ts_k, em_s);
                olr_sum += Kokkos::isfinite(olr_e) ? olr_e : 240.0;
            }
            out_olr(gj, gi) = static_cast<Real>(olr_sum * inv_ne);
        });
}

// v5.3.7: Exact hydrostatic surface air pressure [Pa] reduced from k=0 scalar center to z_w(0).
void compute_p_sfc_mean_2d_impl(const Grid& grid,
                                const ReferenceState& ref,
                                const State& state,
                                View2D<Real>& out_psfc) {
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double p0_d   = double(phys::p0);
    const double g_cp   = double(phys::g) / double(phys::cp);
    const double cp_rd  = double(phys::cp) / double(phys::Rd);
    const double rv_m1  = double(phys::rv_rd_m1);

    auto z_s   = grid.z_s;
    auto z_w   = grid.z_w;
    auto thbar = ref.theta_bar;
    auto pibar = ref.pi_bar;
    auto thp   = state.theta_p;
    auto pip   = state.pi_p;
    auto qv    = state.qv;

    Kokkos::parallel_for(
        "fw.p_sfc_mean",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {ng, ng}, {ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int gj, int gi) {
            const double dz0 = Kokkos::max(0.0, static_cast<double>(z_s(0, gj, gi) - z_w(0, gj, gi)));
            double ps_sum = 0.0;
            for (int e = 0; e < ne; ++e) {
                const double pi0  = Kokkos::max(0.05, static_cast<double>(pibar(0, gj, gi) + pip(e, 0, gj, gi)));
                const double qv0  = Kokkos::max(0.0, static_cast<double>(qv(e, 0, gj, gi)));
                const double thv0 = Kokkos::max(
                    150.0, static_cast<double>(thbar(0, gj, gi) + thp(e, 0, gj, gi)) * (1.0 + rv_m1 * qv0));
                const double pi_sfc = pi0 + g_cp * dz0 / thv0;
                const double ps_e   = p0_d * Kokkos::pow(pi_sfc, cp_rd);
                ps_sum += Kokkos::isfinite(ps_e) ? ps_e : p0_d;
            }
            out_psfc(gj, gi) = static_cast<Real>(ps_sum * inv_ne);
        });
}

// v5.3.7: WMO / NCEP HRRR Shuell (1952) / Benjamin-Miller (1990) MSLP [Pa] anchored at 150 m AGL
// virtual temperature (immune to shallow nocturnal 2 m valley inversions) with warm-plateau cap.
void compute_mslp_mean_2d_impl(const Grid& grid,
                               const ReferenceState& ref,
                               const State& state,
                               View2D<Real>& out_mslp) {
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double p0_d   = double(phys::p0);
    const double g_d    = double(phys::g);
    const double rd_d   = double(phys::Rd);
    const double g_cp   = g_d / double(phys::cp);
    const double cp_rd  = double(phys::cp) / rd_d;
    const double rv_m1  = double(phys::rv_rd_m1);

    auto z_s    = grid.z_s;
    auto z_w    = grid.z_w;
    auto h_topo = grid.h_topo;
    auto thbar  = ref.theta_bar;
    auto pibar  = ref.pi_bar;
    auto thp    = state.theta_p;
    auto pip    = state.pi_p;
    auto qv     = state.qv;

    Kokkos::parallel_for(
        "fw.mslp_mean",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {ng, ng}, {ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int gj, int gi) {
            const double z0_w  = static_cast<double>(z_w(0, gj, gi));
            const double dz0   = Kokkos::max(0.0, static_cast<double>(z_s(0, gj, gi)) - z0_w);
            const double h_sfc = static_cast<double>(h_topo(gj, gi));

            int k_lo = 0, k_hi = 0;
            double z_lo = dz0, z_hi = dz0;
            for (int k = 0; k < nz; ++k) {
                const double zk = Kokkos::max(0.0, static_cast<double>(z_s(k, gj, gi)) - z0_w);
                if (zk <= 150.0) {
                    k_lo = k;
                    z_lo = zk;
                }
                k_hi = k;
                z_hi = zk;
                if (zk >= 150.0) break;
            }
            const double w_hi = (k_hi > k_lo && (z_hi - z_lo) > 1.0e-3)
                                    ? Kokkos::max(0.0, Kokkos::min(1.0, (150.0 - z_lo) / (z_hi - z_lo)))
                                    : 0.0;
            const double z_ref_agl = (1.0 - w_hi) * z_lo + w_hi * z_hi;

            double mslp_sum = 0.0;
            for (int e = 0; e < ne; ++e) {
                const double pi0  = Kokkos::max(0.05, static_cast<double>(pibar(0, gj, gi) + pip(e, 0, gj, gi)));
                const double qv0  = Kokkos::max(0.0, static_cast<double>(qv(e, 0, gj, gi)));
                const double thv0 = Kokkos::max(
                    150.0, static_cast<double>(thbar(0, gj, gi) + thp(e, 0, gj, gi)) * (1.0 + rv_m1 * qv0));
                const double pi_sfc = pi0 + g_cp * dz0 / thv0;
                const double p_sfc  = p0_d * Kokkos::pow(pi_sfc, cp_rd);

                double mslp_e = p_sfc;
                if (Kokkos::abs(h_sfc) > 1.0e-3) {
                    auto eval_tv_k = [&](int kk) -> double {
                        const double pik = Kokkos::max(0.05, static_cast<double>(pibar(kk, gj, gi) + pip(e, kk, gj, gi)));
                        const double thk = static_cast<double>(thbar(kk, gj, gi) + thp(e, kk, gj, gi));
                        const double qvk = Kokkos::max(0.0, static_cast<double>(qv(e, kk, gj, gi)));
                        const double tk  = Kokkos::max(160.0, Kokkos::min(340.0, thk * pik));
                        return tk * (1.0 + rv_m1 * qvk);
                    };
                    const double tv_ref = (k_hi > k_lo)
                                              ? ((1.0 - w_hi) * eval_tv_k(k_lo) + w_hi * eval_tv_k(k_hi))
                                              : eval_tv_k(k_lo);
                    const double tv_sfc = tv_ref + 0.0065 * z_ref_agl;
                    double tv_msl       = tv_sfc + 0.0065 * h_sfc;
                    // WMO Shuell (1952) warm-plateau cap (290.5 K) prevents high-terrain summer thermal-low blowup
                    if (tv_sfc <= 290.5 && tv_msl > 290.5) {
                        tv_msl = 290.5;
                    } else if (tv_sfc > 290.5 && tv_msl > 290.5) {
                        const double d_warm = tv_sfc - 290.5;
                        tv_msl = 290.5 - 0.005 * d_warm * d_warm;
                    }
                    const double tv_bar = Kokkos::max(180.0, 0.5 * (tv_sfc + tv_msl));
                    mslp_e = p_sfc * Kokkos::exp((g_d * h_sfc) / (rd_d * tv_bar));
                }
                mslp_sum += Kokkos::isfinite(mslp_e) ? mslp_e : p0_d;
            }
            out_mslp(gj, gi) = static_cast<Real>(mslp_sum * inv_ne);
        });
}

// v5.3.7: Physical snowpack thickness [m] = snow_swe / clamp(rho_snow, 80, 450) over land.
void compute_snow_depth_m_mean_2d_impl(const Grid& grid,
                                       const State& state,
                                       View2D<Real>& out_snod) {
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const bool has_rho  = (state.sfc.rho_snow.size() > 0);

    auto lm       = state.sfc.land_mask;
    auto snow_swe = state.sfc.snow_swe;
    auto rho_snow = state.sfc.rho_snow;

    Kokkos::parallel_for(
        "fw.snow_depth_m_mean",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {ng, ng}, {ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int gj, int gi) {
            const bool is_land = (static_cast<double>(lm(gj, gi)) >= 0.5);
            double snod_sum = 0.0;
            if (is_land) {
                for (int e = 0; e < ne; ++e) {
                    const double swe = static_cast<double>(snow_swe(e, gj, gi));
                    if (Kokkos::isfinite(swe) && swe > 0.0) {
                        const double rr  = has_rho ? static_cast<double>(rho_snow(e, gj, gi)) : 250.0;
                        const double rho = (Kokkos::isfinite(rr) && rr > 1.0)
                                               ? Kokkos::max(80.0, Kokkos::min(450.0, rr))
                                               : 250.0;
                        snod_sum += swe / rho;
                    }
                }
            }
            out_snod(gj, gi) = static_cast<Real>(snod_sum * inv_ne);
        });
}

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)

struct RawCompactLBC {
    int nz = 0, ny = 0, nx = 0, ny_syn = 0, nx_syn = 0, n_rim = 0;
    double sy = 0.0, sx = 0.0;
    std::vector<float> syn, west, east, south, north;

    static bool validate_buf(const std::vector<float>& buf, const char* label, int tidx) {
        for (size_t idx = 0; idx < buf.size(); ++idx) {
            const float v = buf[idx];
            if (!std::isfinite(v) || std::fabs(v) >= 1.0e10f) {
                std::cerr << "[ECHO IO] Corrupted/incomplete LBC variable '" << label
                          << "' at time slice " << tidx << " (value=" << v
                          << "; likely truncated NetCDF fill value — rebuild echo_lbc.nc)\n";
                return false;
            }
        }
        return true;
    }

    bool read(int ncid, int v_syn, int v_west, int v_east, int v_south, int v_north,
              int tidx, int nz_in, int ny_in, int nx_in, int nys, int nxs, int nrim,
              const char* var_name = "lbc") {
        if (v_syn < 0) return false;
        nz = nz_in; ny = ny_in; nx = nx_in; ny_syn = nys; nx_syn = nxs; n_rim = nrim;
        sy = (ny > 1 && ny_syn > 1) ? static_cast<double>(ny_syn - 1) / static_cast<double>(ny - 1) : 0.0;
        sx = (nx > 1 && nx_syn > 1) ? static_cast<double>(nx_syn - 1) / static_cast<double>(nx - 1) : 0.0;

        auto get4 = [&](int vid, size_t d1, size_t d2, std::vector<float>& buf, const char* part) -> bool {
            buf.resize(static_cast<size_t>(nz) * d1 * d2);
            size_t st[4] = {static_cast<size_t>(tidx), 0, 0, 0};
            size_t ct[4] = {1, static_cast<size_t>(nz), d1, d2};
            if (nc_get_vara_float(ncid, vid, st, ct, buf.data()) != NC_NOERR) return false;
            std::string lbl = std::string(var_name) + "_" + part;
            return validate_buf(buf, lbl.c_str(), tidx);
        };
        if (!get4(v_syn, static_cast<size_t>(ny_syn), static_cast<size_t>(nx_syn), syn, "syn")) return false;
        if (n_rim > 0) {
            if (v_west >= 0 && !get4(v_west, static_cast<size_t>(ny), static_cast<size_t>(n_rim), west, "west")) return false;
            if (v_east >= 0 && !get4(v_east, static_cast<size_t>(ny), static_cast<size_t>(n_rim), east, "east")) return false;
            if (v_south >= 0 && !get4(v_south, static_cast<size_t>(n_rim), static_cast<size_t>(nx), south, "south")) return false;
            if (v_north >= 0 && !get4(v_north, static_cast<size_t>(n_rim), static_cast<size_t>(nx), north, "north")) return false;
        }
        return true;
    }

    float sample(int k, int j0, int i0) const {
        const int j = std::max(0, std::min(ny - 1, j0));
        const int i = std::max(0, std::min(nx - 1, i0));
        const int nr = std::min(n_rim, std::min(ny, nx));
        if (nr > 0) {
            if (i < nr && !west.empty()) return west[(static_cast<size_t>(k) * ny + j) * n_rim + i];
            if (i >= nx - nr && !east.empty()) return east[(static_cast<size_t>(k) * ny + j) * n_rim + (i - (nx - nr))];
            if (j < nr && !south.empty()) return south[(static_cast<size_t>(k) * n_rim + j) * nx + i];
            if (j >= ny - nr && !north.empty()) return north[(static_cast<size_t>(k) * n_rim + (j - (ny - nr))) * nx + i];
        }
        const double fy = j * sy;
        const double fx = i * sx;
        const int js0 = std::min(ny_syn - 1, std::max(0, static_cast<int>(fy)));
        const int is0 = std::min(nx_syn - 1, std::max(0, static_cast<int>(fx)));
        const int js1 = std::min(ny_syn - 1, js0 + 1);
        const int is1 = std::min(nx_syn - 1, is0 + 1);
        const float wy = static_cast<float>(fy - js0);
        const float wx = static_cast<float>(fx - is0);
        const size_t ks = static_cast<size_t>(k) * ny_syn * nx_syn;
        const float f00 = syn[ks + static_cast<size_t>(js0) * nx_syn + is0];
        const float f01 = syn[ks + static_cast<size_t>(js0) * nx_syn + is1];
        const float f10 = syn[ks + static_cast<size_t>(js1) * nx_syn + is0];
        const float f11 = syn[ks + static_cast<size_t>(js1) * nx_syn + is1];
        return (f00 + wx * (f01 - f00)) * (1.0f - wy) + (f10 + wx * (f11 - f10)) * wy;
    }
};

bool get_att_double_opt(int ncid, const char* name, double& val) {
    double tmp = 0.0;
    if (nc_get_att_double(ncid, NC_GLOBAL, name, &tmp) == NC_NOERR) {
        val = tmp;
        return true;
    }
    return false;
}

bool get_att_string_opt(int ncid, const char* name, std::string& val) {
    size_t len = 0;
    if (nc_inq_attlen(ncid, NC_GLOBAL, name, &len) != NC_NOERR || len == 0) return false;
    std::string buf(len, '\0');
    if (nc_get_att_text(ncid, NC_GLOBAL, name, buf.data()) == NC_NOERR) {
        while (!buf.empty() && buf.back() == '\0') buf.pop_back();
        val = buf;
        return true;
    }
    return false;
}

bool read_var_float_opt(int ncid, const char* name, std::vector<float>& out) {
    int varid = -1;
    if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
    int ndims = 0;
    if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR) return false;
    std::vector<int> dimids(ndims);
    if (nc_inq_vardimid(ncid, varid, dimids.data()) != NC_NOERR) return false;
    size_t total = 1;
    for (int d = 0; d < ndims; ++d) {
        size_t len = 0;
        if (nc_inq_dimlen(ncid, dimids[d], &len) != NC_NOERR) return false;
        total *= len;
    }
    out.resize(total);
    return (nc_get_var_float(ncid, varid, out.data()) == NC_NOERR);
}

// Read the last time slice if 4D (time, z, y, x), or full 3D (z, y, x)
bool read_var_3d_or_4d_last(int ncid, const char* name, std::vector<float>& out,
                            int& nz_out, int& ny_out, int& nx_out) {
    int varid = -1;
    if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
    int ndims = 0;
    if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR) return false;
    if (ndims != 3 && ndims != 4) return false;
    std::vector<int> dimids(ndims);
    if (nc_inq_vardimid(ncid, varid, dimids.data()) != NC_NOERR) return false;
    std::vector<size_t> dims(ndims);
    for (int d = 0; d < ndims; ++d) {
        if (nc_inq_dimlen(ncid, dimids[d], &dims[d]) != NC_NOERR) return false;
        if (dims[d] == 0) return false;
    }
    if (ndims == 3) {
        nz_out = static_cast<int>(dims[0]);
        ny_out = static_cast<int>(dims[1]);
        nx_out = static_cast<int>(dims[2]);
        out.resize(dims[0] * dims[1] * dims[2]);
        return (nc_get_var_float(ncid, varid, out.data()) == NC_NOERR);
    } else {
        nz_out = static_cast<int>(dims[1]);
        ny_out = static_cast<int>(dims[2]);
        nx_out = static_cast<int>(dims[3]);
        size_t start[4] = {dims[0] - 1, 0, 0, 0};
        size_t count[4] = {1, dims[1], dims[2], dims[3]};
        out.resize(dims[1] * dims[2] * dims[3]);
        return (nc_get_vara_float(ncid, varid, start, count, out.data()) == NC_NOERR);
    }
}

// Read the last time slice if 3D (time, y, x), or full 2D (y, x)
bool read_var_2d_or_3d_last(int ncid, const char* name, std::vector<float>& out,
                            int& ny_out, int& nx_out) {
    int varid = -1;
    if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
    int ndims = 0;
    if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR) return false;
    if (ndims != 2 && ndims != 3) return false;
    std::vector<int> dimids(ndims);
    if (nc_inq_vardimid(ncid, varid, dimids.data()) != NC_NOERR) return false;
    std::vector<size_t> dims(ndims);
    for (int d = 0; d < ndims; ++d) {
        if (nc_inq_dimlen(ncid, dimids[d], &dims[d]) != NC_NOERR) return false;
        if (dims[d] == 0) return false;
    }
    if (ndims == 2) {
        ny_out = static_cast<int>(dims[0]);
        nx_out = static_cast<int>(dims[1]);
        out.resize(dims[0] * dims[1]);
        return (nc_get_var_float(ncid, varid, out.data()) == NC_NOERR);
    } else {
        ny_out = static_cast<int>(dims[1]);
        nx_out = static_cast<int>(dims[2]);
        size_t start[3] = {dims[0] - 1, 0, 0};
        size_t count[3] = {1, dims[1], dims[2]};
        out.resize(dims[1] * dims[2]);
        return (nc_get_vara_float(ncid, varid, start, count, out.data()) == NC_NOERR);
    }
}

bool is_valid_radar_val(float v) {
    return std::isfinite(v) && v > -9000.0f && v < 9000.0f;
}

bool is_valid_wind_val(float v) {
    return std::isfinite(v) && v > -900.0f && v < 900.0f;
}

bool is_valid_meters_val(float v) {
    return std::isfinite(v) && v >= 0.0f && v < 30000.0f;
}

// Blended liquid/ice saturation mixing ratio (consistent across moistening & updraft balance; host + device)
ECHO_INLINE double calc_qsat_eff_dev(double T_k, double p_pa) {
    const double tc = T_k - 273.15;
    const double es_l = 611.2 * Kokkos::exp(17.67 * tc / Kokkos::max(30.0, tc + 243.5));
    double es_eff = es_l;
    if (T_k < 273.15) {
        const double es_i = 611.2 * Kokkos::exp(21.875 * tc / Kokkos::max(30.0, T_k - 7.66));
        const double fi = Kokkos::min(1.0, (273.15 - T_k) / 20.0);
        es_eff = (1.0 - fi) * es_l + fi * es_i;
    }
    return double(phys::eps_v) * es_eff / Kokkos::max(100.0, p_pa - es_eff);
}

double calc_qsat_eff(double T_k, double p_pa) {
    return calc_qsat_eff_dev(T_k, p_pa);
}

// Exact inverse-bilinear horizontal quad mapping from a 1D/2D radar (lat, lon) grid
// onto ECHO interior scalar cells (x_s, y_s) in ECHO's LCC projection.
struct RadarHorizCellMap {
    int jr = -1;
    int ir = -1;
    double tx = 0.0;      // [0, 1] along ir -> ir+1
    double ty = 0.0;      // [0, 1] along jr -> jr+1
    double err_m = 1.0e9;
    bool valid = false;
};

void build_radar_horiz_map(const Grid& grid,
                           int ny_r, int nx_r,
                           const std::vector<float>& lat_vec,
                           const std::vector<float>& lon_vec,
                           std::vector<RadarHorizCellMap>& out_map) {
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    out_map.assign(static_cast<size_t>(ny) * static_cast<size_t>(nx), RadarHorizCellMap{});
    if (ny_r < 2 || nx_r < 2 || ny <= 0 || nx <= 0) return;

    const bool is_1d = (lat_vec.size() == static_cast<size_t>(ny_r) &&
                        lon_vec.size() == static_cast<size_t>(nx_r));
    const bool is_2d = (lat_vec.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r) &&
                        lon_vec.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r));
    if (!is_1d && !is_2d) return;

    // Project all radar nodes into ECHO LCC (x, y) meters
    const size_t n2r = static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r);
    std::vector<double> rx(n2r, 0.0), ry(n2r, 0.0);
    std::vector<uint8_t> rok(n2r, 0);
    for (int jr = 0; jr < ny_r; ++jr) {
        for (int ir = 0; ir < nx_r; ++ir) {
            const size_t rid = static_cast<size_t>(jr) * nx_r + ir;
            const double la = is_2d ? static_cast<double>(lat_vec[rid]) : static_cast<double>(lat_vec[jr]);
            const double lo = is_2d ? static_cast<double>(lon_vec[rid]) : static_cast<double>(lon_vec[ir]);
            if (!std::isfinite(la) || !std::isfinite(lo) || la < -89.9 || la > 89.9) continue;
            double x_m = 0.0, y_m = 0.0;
            grid.proj.latlon_to_xy(la, lo, x_m, y_m);
            if (std::isfinite(x_m) && std::isfinite(y_m)) {
                rx[rid] = x_m;
                ry[rid] = y_m;
                rok[rid] = 1;
            }
        }
    }

    // ECHO interior scalar coordinates (strictly ascending; handles both uniform & C^2 stretched grids)
    auto h_xs = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.x_s);
    auto h_ys = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.y_s);
    std::vector<double> xs_int(nx), ys_int(ny);
    for (int ei = 0; ei < nx; ++ei) xs_int[ei] = static_cast<double>(h_xs(ei + ng));
    for (int ej = 0; ej < ny; ++ej) ys_int[ej] = static_cast<double>(h_ys(ej + ng));

    // Exact quad-by-quad inverse bilinear solve via 2x2 Newton-Raphson
    for (int jr = 0; jr < ny_r - 1; ++jr) {
        for (int ir = 0; ir < nx_r - 1; ++ir) {
            const size_t id00 = static_cast<size_t>(jr) * nx_r + ir;
            const size_t id10 = id00 + 1;
            const size_t id01 = id00 + static_cast<size_t>(nx_r);
            const size_t id11 = id01 + 1;
            if (!rok[id00] || !rok[id10] || !rok[id01] || !rok[id11]) continue;

            const double x00 = rx[id00], y00 = ry[id00];
            const double x10 = rx[id10], y10 = ry[id10];
            const double x01 = rx[id01], y01 = ry[id01];
            const double x11 = rx[id11], y11 = ry[id11];

            const double xmin = std::min({x00, x10, x01, x11}) - 1.0;
            const double xmax = std::max({x00, x10, x01, x11}) + 1.0;
            const double ymin = std::min({y00, y10, y01, y11}) - 1.0;
            const double ymax = std::max({y00, y10, y01, y11}) + 1.0;
            if (xmax < xs_int.front() || xmin > xs_int.back() ||
                ymax < ys_int.front() || ymin > ys_int.back()) {
                continue;
            }

            const double diag = std::hypot(x11 - x00, y11 - y00);
            if (diag < 1.0e-3) continue;
            const double tol_m = std::max(1.0, 0.01 * diag);

            const int ei_lo = static_cast<int>(std::lower_bound(xs_int.begin(), xs_int.end(), xmin) - xs_int.begin());
            const int ei_hi = static_cast<int>(std::upper_bound(xs_int.begin(), xs_int.end(), xmax) - xs_int.begin());
            const int ej_lo = static_cast<int>(std::lower_bound(ys_int.begin(), ys_int.end(), ymin) - ys_int.begin());
            const int ej_hi = static_cast<int>(std::upper_bound(ys_int.begin(), ys_int.end(), ymax) - ys_int.begin());

            for (int ej = ej_lo; ej < ej_hi; ++ej) {
                const double ye = ys_int[ej];
                for (int ei = ei_lo; ei < ei_hi; ++ei) {
                    const double xe = xs_int[ei];
                    double s = 0.5, t = 0.5;
                    bool ok_nr = true;
                    for (int it = 0; it < 6; ++it) {
                        const double om_s = 1.0 - s;
                        const double om_t = 1.0 - t;
                        const double fx = om_s * om_t * x00 + s * om_t * x10 + om_s * t * x01 + s * t * x11 - xe;
                        const double fy = om_s * om_t * y00 + s * om_t * y10 + om_s * t * y01 + s * t * y11 - ye;
                        if (std::abs(fx) + std::abs(fy) < 1.0e-6) break;
                        const double dfx_ds = om_t * (x10 - x00) + t * (x11 - x01);
                        const double dfy_ds = om_t * (y10 - y00) + t * (y11 - y01);
                        const double dfx_dt = om_s * (x01 - x00) + s * (x11 - x10);
                        const double dfy_dt = om_s * (y01 - y00) + s * (y11 - y10);
                        const double det = dfx_ds * dfy_dt - dfx_dt * dfy_ds;
                        if (std::abs(det) < 1.0e-12) { ok_nr = false; break; }
                        const double ds = (fx * dfy_dt - fy * dfx_dt) / det;
                        const double dt = (dfx_ds * fy - dfy_ds * fx) / det;
                        s -= ds;
                        t -= dt;
                        if (std::abs(ds) + std::abs(dt) < 1.0e-9) break;
                    }
                    if (!ok_nr || !std::isfinite(s) || !std::isfinite(t)) continue;
                    if (s < -1.0e-4 || s > 1.0 + 1.0e-4 || t < -1.0e-4 || t > 1.0 + 1.0e-4) continue;

                    const double sc = std::max(0.0, std::min(1.0, s));
                    const double tc = std::max(0.0, std::min(1.0, t));
                    const double px = (1.0 - sc) * (1.0 - tc) * x00 + sc * (1.0 - tc) * x10 +
                                      (1.0 - sc) * tc * x01 + sc * tc * x11;
                    const double py = (1.0 - sc) * (1.0 - tc) * y00 + sc * (1.0 - tc) * y10 +
                                      (1.0 - sc) * tc * y01 + sc * tc * y11;
                    const double err = std::hypot(px - xe, py - ye);
                    if (err > tol_m) continue;

                    const size_t cid = static_cast<size_t>(ej) * nx + ei;
                    if (!out_map[cid].valid || err < out_map[cid].err_m) {
                        out_map[cid] = RadarHorizCellMap{jr, ir, sc, tc, err, true};
                    }
                }
            }
        }
    }
}

// Compute smooth cosine edge taper in [0, 1] for a 2D (ny, nx) support mask:
//   sup == 0 -> exact 0.0
//   sup > 0 within radius R of any sup == 0 interior cell -> 0.5*(1 - cos(pi*(d - 0.5)/(R + 0.5)))
//   sup > 0 strictly deeper than R cells from any sup == 0 -> 1.0
void compute_support_edge_taper_2d(const uint8_t* sup_2d, int ny, int nx, int radius,
                                   double* taper_out) {
    const int R = std::max(0, radius);
    const int R2 = R * R;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const size_t id = static_cast<size_t>(j) * nx + i;
            if (sup_2d[id] == 0) {
                taper_out[id] = 0.0;
                continue;
            }
            if (R <= 0) {
                taper_out[id] = 1.0;
                continue;
            }
            int min_d2 = R2 + 1;
            const int j0 = std::max(0, j - R);
            const int j1 = std::min(ny - 1, j + R);
            const int i0 = std::max(0, i - R);
            const int i1 = std::min(nx - 1, i + R);
            for (int jj = j0; jj <= j1; ++jj) {
                const int dj = jj - j;
                const int dj2 = dj * dj;
                if (dj2 >= min_d2) continue;
                const size_t row = static_cast<size_t>(jj) * nx;
                for (int ii = i0; ii <= i1; ++ii) {
                    if (sup_2d[row + ii] == 0) {
                        const int di = ii - i;
                        const int d2 = dj2 + di * di;
                        if (d2 < min_d2) min_d2 = d2;
                    }
                }
            }
            if (min_d2 > R2) {
                taper_out[id] = 1.0;
            } else {
                const double d = std::sqrt(static_cast<double>(min_d2));
                const double s = std::max(0.0, std::min(1.0, (d - 0.5) / (static_cast<double>(R) + 0.5)));
                taper_out[id] = 0.5 * (1.0 - std::cos(phys::pi_num * s));
            }
        }
    }
}

void put_text_att(int ncid, int varid, const char* name, const std::string& val) {
    nc_put_att_text(ncid, varid, name, val.size(), val.c_str());
}

// Fill padded 2D host view from interior (ny, nx) array with clamped edge halos
void copy_2d_with_halos(const std::vector<float>& src, int ny, int nx, int ng,
                        HostView2D<Real>& dst) {
    const int ny_tot = ny + 2 * ng;
    const int nx_tot = nx + 2 * ng;
    for (int j = 0; j < ny_tot; ++j) {
        int sj = std::max(0, std::min(ny - 1, j - ng));
        for (int i = 0; i < nx_tot; ++i) {
            int si = std::max(0, std::min(nx - 1, i - ng));
            dst(j, i) = static_cast<Real>(src[static_cast<size_t>(sj) * nx + si]);
        }
    }
}

#endif  // ECHO_HAS_NETCDF

}  // namespace

bool load_init_netcdf(const std::string& path,
                      int n_ens_override,
                      CaseMetadata& meta_out,
                      std::unique_ptr<Grid>& grid_out,
                      std::unique_ptr<ReferenceState>& ref_out,
                      std::unique_ptr<State>& state_out) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    CaseMetadata meta;
    std::vector<float> v_htopo, v_land, v_sst, v_ice, v_psfc;
    std::vector<float> v_z0, v_alb, v_emiss, v_beta, v_snow;
    std::vector<float> v_slx, v_sly, v_svf;
    std::vector<float> v_u, v_v, v_w, v_th, v_qv, v_pi, v_qc, v_qr, v_qi;
    std::vector<float> v_tsoil, v_qsoil, v_tskin, v_t2m, v_q2m, v_u10m, v_v10m;
    std::vector<float> v_th_ref, v_qv_ref;
    bool has_htopo = false, has_land = false, has_sst = false, has_ice = false;
    bool has_z0 = false, has_alb = false, has_emiss = false, has_beta = false, has_snow = false;
    bool has_slx = false, has_sly = false, has_svf = false;
    bool has_w = false, has_pi = false, has_psfc = false, has_qc = false, has_qr = false, has_qi = false;
    std::vector<float> v_gvf, v_soiltype, v_forest, v_urban, v_lakedep;
    std::vector<float> v_snow_depth, v_snow_cover, v_tsnow0, v_tsnow1, v_tlakeml, v_hice;
    bool has_tsoil = false, has_qsoil = false, has_tskin = false, has_t2m = false, has_q2m = false;
    bool has_u10m = false, has_v10m = false, has_thref = false, has_qvref = false;
    bool has_gvf = false, has_soiltype = false, has_forest = false, has_urban = false, has_lakedep = false;
    bool has_snow_depth = false, has_snow_cover = false, has_tsnow0 = false, has_tsnow1 = false;
    bool has_tlakeml = false, has_hice = false;
    std::vector<float> v_qsmoke;
    bool has_qsmoke = false;

    int nz = 0, ny = 0, nx = 0, ng = 0, ne = 1;
    size_t n2 = 0, n3 = 0, nsoil2 = 0;

    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) {
            std::cerr << "[ECHO IO] Failed to open init file: " << path << "\n";
            return false;
        }

        int d_z = -1, d_y = -1, d_x = -1;
        size_t nz_s = 0, ny_s = 0, nx_s = 0;
        if (nc_inq_dimid(ncid, "z", &d_z) != NC_NOERR ||
            nc_inq_dimid(ncid, "y", &d_y) != NC_NOERR ||
            nc_inq_dimid(ncid, "x", &d_x) != NC_NOERR ||
            nc_inq_dimlen(ncid, d_z, &nz_s) != NC_NOERR ||
            nc_inq_dimlen(ncid, d_y, &ny_s) != NC_NOERR ||
            nc_inq_dimlen(ncid, d_x, &nx_s) != NC_NOERR) {
            std::cerr << "[ECHO IO] Missing (z, y, x) dimensions in " << path << "\n";
            nc_close(ncid);
            return false;
        }
        if (nz_s == 0 || nz_s > 128 || ny_s == 0 || nx_s == 0) {
            std::cerr << "[ECHO IO] Invalid (z=" << nz_s << ", y=" << ny_s << ", x=" << nx_s
                      << ") dimensions in " << path << " (require 1 <= z <= 128, y >= 1, x >= 1)\n";
            nc_close(ncid);
            return false;
        }

        meta.grid_cfg = GridConfig::great_lakes_2km(n_ens_override > 0 ? n_ens_override : 1);
        meta.grid_cfg.nz = static_cast<int>(nz_s);
        meta.grid_cfg.ny = static_cast<int>(ny_s);
        meta.grid_cfg.nx = static_cast<int>(nx_s);
        meta.grid_cfg.n_ens = (n_ens_override > 0) ? n_ens_override : 1;
        meta.grid_cfg.bc_x = BoundaryType::Davies;
        meta.grid_cfg.bc_y = (meta.grid_cfg.ny > 1) ? BoundaryType::Davies : BoundaryType::Periodic;
        meta.grid_cfg.enable_coriolis = true;
        meta.grid_cfg.enable_map_factors = true;

        get_att_double_opt(ncid, "dx", meta.grid_cfg.dx);
        get_att_double_opt(ncid, "dy", meta.grid_cfg.dy);
        get_att_double_opt(ncid, "z_top", meta.grid_cfg.z_top);
        get_att_double_opt(ncid, "dz_stretch", meta.grid_cfg.dz_stretch);
        get_att_double_opt(ncid, "z_stretch", meta.grid_cfg.dz_stretch);
        get_att_double_opt(ncid, "ref_lat", meta.grid_cfg.ref_lat);
        get_att_double_opt(ncid, "ref_lon", meta.grid_cfg.ref_lon);
        get_att_double_opt(ncid, "truelat1", meta.grid_cfg.truelat1);
        get_att_double_opt(ncid, "truelat2", meta.grid_cfg.truelat2);
        get_att_double_opt(ncid, "day_of_year", meta.day_of_year);
        get_att_double_opt(ncid, "utc_hour", meta.utc_hour);
        get_att_double_opt(ncid, "p_sfc_ref", meta.p_sfc_ref);
        get_att_string_opt(ncid, "valid_time_utc", meta.valid_time_utc);
        get_att_string_opt(ncid, "source_model", meta.source_model);

        nz = meta.grid_cfg.nz;
        ny = meta.grid_cfg.ny;
        nx = meta.grid_cfg.nx;
        ng = meta.grid_cfg.ng;
        ne = meta.grid_cfg.n_ens;
        n2 = static_cast<size_t>(ny) * static_cast<size_t>(nx);
        n3 = static_cast<size_t>(nz) * n2;
        nsoil2 = static_cast<size_t>(SurfaceState::N_SOIL) * n2;

        bool has_u  = read_var_float_opt(ncid, "u", v_u);
        bool has_v  = read_var_float_opt(ncid, "v", v_v);
        bool has_th = read_var_float_opt(ncid, "theta", v_th);
        bool has_qv = read_var_float_opt(ncid, "qv", v_qv);
        if (!has_u || !has_v || !has_th || !has_qv) {
            std::cerr << "[ECHO IO] Required 3D variables (u, v, theta, qv) missing in " << path << "\n";
            nc_close(ncid);
            return false;
        }
        if (v_u.size() != n3 || v_v.size() != n3 || v_th.size() != n3 || v_qv.size() != n3) {
            std::cerr << "[ECHO IO] Required 3D variable size mismatch in " << path
                      << " (expected " << n3 << ")\n";
            nc_close(ncid);
            return false;
        }

        has_htopo = read_var_float_opt(ncid, "h_topo", v_htopo);
        has_land  = read_var_float_opt(ncid, "land_mask", v_land);
        has_sst   = read_var_float_opt(ncid, "sst", v_sst);
        has_ice   = read_var_float_opt(ncid, "ice_frac", v_ice);
        has_z0    = read_var_float_opt(ncid, "z0_land", v_z0);
        has_alb   = read_var_float_opt(ncid, "albedo_land", v_alb);
        has_emiss = read_var_float_opt(ncid, "emiss_land", v_emiss);
        has_beta  = read_var_float_opt(ncid, "soil_avail", v_beta);
        has_slx   = read_var_float_opt(ncid, "slope_x", v_slx);
        has_sly   = read_var_float_opt(ncid, "slope_y", v_sly);
        has_svf   = read_var_float_opt(ncid, "sky_view", v_svf);
        has_gvf      = read_var_float_opt(ncid, "gvf", v_gvf);
        has_soiltype = read_var_float_opt(ncid, "soil_type", v_soiltype);
        has_forest   = read_var_float_opt(ncid, "forest_frac", v_forest);
        has_urban    = read_var_float_opt(ncid, "urban_frac", v_urban);
        has_lakedep  = read_var_float_opt(ncid, "lake_depth", v_lakedep);
        has_snow       = read_var_float_opt(ncid, "snow_swe", v_snow);
        has_snow_depth = read_var_float_opt(ncid, "snow_depth", v_snow_depth);
        has_snow_cover = read_var_float_opt(ncid, "snow_cover", v_snow_cover);
        has_tsnow0     = read_var_float_opt(ncid, "t_snow0", v_tsnow0);
        has_tsnow1     = read_var_float_opt(ncid, "t_snow1", v_tsnow1);
        has_tlakeml    = read_var_float_opt(ncid, "t_lake_ml", v_tlakeml);
        has_hice       = read_var_float_opt(ncid, "h_ice", v_hice);
        has_w     = read_var_float_opt(ncid, "w", v_w);
        has_pi    = read_var_float_opt(ncid, "pi_p", v_pi);
        has_psfc  = read_var_float_opt(ncid, "p_sfc", v_psfc);
        has_qc    = read_var_float_opt(ncid, "qc", v_qc);
        has_qr    = read_var_float_opt(ncid, "qr", v_qr);
        has_qi    = read_var_float_opt(ncid, "qi", v_qi);
        has_qsmoke = read_var_float_opt(ncid, "q_smoke", v_qsmoke);
        has_tsoil = read_var_float_opt(ncid, "t_soil", v_tsoil);
        has_qsoil = read_var_float_opt(ncid, "q_soil", v_qsoil);
        has_tskin = read_var_float_opt(ncid, "t_skin", v_tskin);
        has_t2m   = read_var_float_opt(ncid, "t2m", v_t2m);
        has_q2m   = read_var_float_opt(ncid, "q2m", v_q2m);
        has_u10m  = read_var_float_opt(ncid, "u10m", v_u10m);
        has_v10m  = read_var_float_opt(ncid, "v10m", v_v10m);
        has_thref = read_var_float_opt(ncid, "theta_ref", v_th_ref);
        has_qvref = read_var_float_opt(ncid, "qv_ref", v_qv_ref);
        nc_close(ncid);
    }

    // 1. Build Grid & SLEVE terrain metrics
    auto grid = std::make_unique<Grid>(meta.grid_cfg);
    if (has_htopo && v_htopo.size() == n2) {
        auto h_topo = Kokkos::create_mirror_view(grid->h_topo);
        copy_2d_with_halos(v_htopo, ny, nx, ng, h_topo);
        grid->set_terrain(h_topo);
    }

    // 2. Build 1D ReferenceState from theta_ref/qv_ref or horizontal domain mean of (theta, qv)
    auto h_zetas = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid->zeta_s);
    std::vector<double> z_prof(nz), th_prof(nz), qv_prof(nz);
    for (int k = 0; k < nz; ++k) {
        z_prof[k] = static_cast<double>(h_zetas(k));
        if (has_thref && v_th_ref.size() == static_cast<size_t>(nz)) {
            th_prof[k] = static_cast<double>(v_th_ref[k]);
        } else {
            double s = 0.0;
            size_t base = static_cast<size_t>(k) * n2;
            for (size_t m = 0; m < n2; ++m) s += static_cast<double>(v_th[base + m]);
            th_prof[k] = s / static_cast<double>(n2);
        }
        if (has_qvref && v_qv_ref.size() == static_cast<size_t>(nz)) {
            qv_prof[k] = std::max(0.0, static_cast<double>(v_qv_ref[k]));
        } else {
            double s = 0.0;
            size_t base = static_cast<size_t>(k) * n2;
            for (size_t m = 0; m < n2; ++m) s += std::max(0.0, static_cast<double>(v_qv[base + m]));
            qv_prof[k] = s / static_cast<double>(n2);
        }
    }
    // Enforce slight monotone stability in reference profile (for clean hydrostatic base state)
    for (int k = 1; k < nz; ++k) {
        if (th_prof[k] < th_prof[k - 1] + 0.05) th_prof[k] = th_prof[k - 1] + 0.05;
    }

    auto interp_prof = [&](const std::vector<double>& vals, double z) -> double {
        if (z <= z_prof.front()) return vals.front();
        if (z >= z_prof.back())  return vals.back();
        auto it = std::upper_bound(z_prof.begin(), z_prof.end(), z);
        int hi = static_cast<int>(it - z_prof.begin());
        int lo = std::max(0, hi - 1);
        double w = (z - z_prof[lo]) / std::max(1.0e-6, z_prof[hi] - z_prof[lo]);
        return (1.0 - w) * vals[lo] + w * vals[hi];
    };

    auto ref = std::make_unique<ReferenceState>(*grid);
    ref->init_from_profile(
        *grid,
        [&](double z) { return interp_prof(th_prof, z); },
        [&](double z) { return interp_prof(qv_prof, z); },
        meta.p_sfc_ref);

    // 3. Allocate State and populate atmospheric + surface fields across all ensemble members
    auto state = std::make_unique<State>(meta.grid_cfg);
    auto h_thbar = ref->host_theta_bar();
    auto h_pibar = ref->host_pi_bar();
    auto h_dzs   = grid->host_dz_s();
    auto h_lat   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid->lat);
    auto h_lon   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid->lon);
    auto h_topo_ic = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid->h_topo);

    // Rotate Earth-relative (East/North) 3D driver winds onto LCC grid-relative (x/y) axes
    if (meta.grid_cfg.enable_map_factors && v_u.size() == n3 && v_v.size() == n3) {
        for (int k = 0; k < nz; ++k) {
            for (int j0 = 0; j0 < ny; ++j0) {
                for (int i0 = 0; i0 < nx; ++i0) {
                    size_t id = (static_cast<size_t>(k) * ny + j0) * nx + i0;
                    double lon_deg = static_cast<double>(h_lon(j0 + ng, i0 + ng));
                    float ug = 0.0f, vg = 0.0f;
                    grid->proj.earth_to_grid_wind(v_u[id], v_v[id], lon_deg, ug, vg);
                    v_u[id] = ug;
                    v_v[id] = vg;
                }
            }
        }
    }

    auto h_u   = Kokkos::create_mirror_view(state->u);
    auto h_v   = Kokkos::create_mirror_view(state->v);
    auto h_w   = Kokkos::create_mirror_view(state->w);
    auto h_thp = Kokkos::create_mirror_view(state->theta_p);
    auto h_pip = Kokkos::create_mirror_view(state->pi_p);
    auto h_qv  = Kokkos::create_mirror_view(state->qv);
    auto h_qc  = Kokkos::create_mirror_view(state->qc);
    auto h_qr  = Kokkos::create_mirror_view(state->qr);
    auto h_qi  = Kokkos::create_mirror_view(state->qi);

    const int ny_tot = meta.grid_cfg.ny_tot();
    const int nx_tot = meta.grid_cfg.nx_tot();

    auto idx3 = [ny, nx](int k, int j, int i) -> size_t {
        int jj = std::max(0, std::min(ny - 1, j));
        int ii = std::max(0, std::min(nx - 1, i));
        return (static_cast<size_t>(k) * ny + jj) * nx + ii;
    };

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny_tot; ++j) {
            int j0 = j - ng;
            for (int i = 0; i < nx_tot; ++i) {
                int i0 = i - ng;
                size_t id = idx3(k, j0, i0);
                Real th_val = static_cast<Real>(v_th[id]);
                Real thp_v  = th_val - h_thbar(k, j, i);
                Real qv_v   = std::max(Real(0.0), static_cast<Real>(v_qv[id]));
                Real pi_v   = (has_pi && v_pi.size() == v_th.size()) ? static_cast<Real>(v_pi[id]) : Real(0.0);
                if (!has_pi && k == 0 && has_psfc && v_psfc.size() == n2) {
                    int jj = std::max(0, std::min(ny - 1, j0));
                    int ii = std::max(0, std::min(nx - 1, i0));
                    double ps = static_cast<double>(v_psfc[static_cast<size_t>(jj) * nx + ii]);
                    if (ps > 30000.0 && ps < 120000.0) {
                        double pi_sfc = std::pow(ps / phys::p0, phys::Rd_cp);
                        double thv0 = static_cast<double>(th_val) * (1.0 + phys::rv_rd_m1 * static_cast<double>(qv_v));
                        double pi_c0 = pi_sfc - (phys::g / (phys::cp * std::max(150.0, thv0))) *
                                                (0.5 * static_cast<double>(h_dzs(0, j, i)));
                        pi_v = static_cast<Real>(pi_c0 - static_cast<double>(h_pibar(0, j, i)));
                    }
                }
                Real qc_v   = (has_qc && v_qc.size() == v_th.size()) ? std::max(Real(0.0), static_cast<Real>(v_qc[id])) : Real(0.0);
                Real qr_v   = (has_qr && v_qr.size() == v_th.size()) ? std::max(Real(0.0), static_cast<Real>(v_qr[id])) : Real(0.0);
                Real qi_v   = (has_qi && v_qi.size() == v_th.size()) ? std::max(Real(0.0), static_cast<Real>(v_qi[id])) : Real(0.0);
                for (int e = 0; e < ne; ++e) {
                    h_thp(e, k, j, i) = thp_v;
                    h_pip(e, k, j, i) = pi_v;
                    h_qv(e, k, j, i)  = qv_v;
                    h_qc(e, k, j, i)  = StorageReal(qc_v);
                    h_qr(e, k, j, i)  = StorageReal(qr_v);
                    h_qi(e, k, j, i)  = StorageReal(qi_v);
                }
            }
            // Staggered u-faces (nx_tot + 1)
            for (int i = 0; i <= nx_tot; ++i) {
                int i_l = i - ng - 1;
                int i_r = i - ng;
                Real u_f = Real(0.5) * (static_cast<Real>(v_u[idx3(k, j0, i_l)]) +
                                        static_cast<Real>(v_u[idx3(k, j0, i_r)]));
                for (int e = 0; e < ne; ++e) h_u(e, k, j, i) = u_f;
            }
        }
        // Staggered v-faces (ny_tot + 1)
        for (int j = 0; j <= ny_tot; ++j) {
            int j_s = j - ng - 1;
            int j_n = j - ng;
            for (int i = 0; i < nx_tot; ++i) {
                int i0 = i - ng;
                Real v_f = Real(0.5) * (static_cast<Real>(v_v[idx3(k, j_s, i0)]) +
                                        static_cast<Real>(v_v[idx3(k, j_n, i0)]));
                for (int e = 0; e < ne; ++e) h_v(e, k, j, i) = v_f;
            }
        }
    }

    // Optional staggered w (nz + 1)
    for (int e = 0; e < ne; ++e) {
        for (int k = 0; k <= nz; ++k) {
            for (int j = 0; j < ny_tot; ++j) {
                for (int i = 0; i < nx_tot; ++i) {
                    Real w_val = Real(0.0);
                    if (has_w && k > 0 && k < nz && v_w.size() == v_th.size()) {
                        w_val = Real(0.5) * (static_cast<Real>(v_w[idx3(k - 1, j - ng, i - ng)]) +
                                             static_cast<Real>(v_w[idx3(k, j - ng, i - ng)]));
                    }
                    h_w(e, k, j, i) = w_val;
                }
            }
        }
    }

    Kokkos::deep_copy(state->u, h_u);
    Kokkos::deep_copy(state->v, h_v);
    Kokkos::deep_copy(state->w, h_w);
    Kokkos::deep_copy(state->theta_p, h_thp);
    Kokkos::deep_copy(state->pi_p, h_pip);
    Kokkos::deep_copy(state->qv, h_qv);
    Kokkos::deep_copy(state->qc, h_qc);
    Kokkos::deep_copy(state->qr, h_qr);
    Kokkos::deep_copy(state->qi, h_qi);
    // P12-PHYS1: Load optional wildfire smoke tracer q_smoke from echo_init.nc without zero-wiping
    if (has_qsmoke && v_qsmoke.size() == n3) {
        state->allocate_smoke();
        auto h_qsmk = Kokkos::create_mirror_view(state->q_smoke);
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny_tot; ++j) {
                const int j0 = j - ng;
                for (int i = 0; i < nx_tot; ++i) {
                    const int i0 = i - ng;
                    const float sv = std::max(0.0f, v_qsmoke[idx3(k, j0, i0)]);
                    const StorageReal sr(std::isfinite(sv) ? sv : 0.0f);
                    for (int e = 0; e < ne; ++e) h_qsmk(e, k, j, i) = sr;
                }
            }
        }
        Kokkos::deep_copy(state->q_smoke, h_qsmk);
    }

    // 4. Populate SurfaceState (geography, WCPS/GLERL 1 km SST & ice, 4-layer soil, snow, 2m/10m)
    auto copy_sfc2 = [&](const std::vector<float>& src, bool present, View2D<Real>& view) {
        if (!present || src.size() != n2) return;
        auto h = Kokkos::create_mirror_view(view);
        copy_2d_with_halos(src, ny, nx, ng, h);
        Kokkos::deep_copy(view, h);
    };
    copy_sfc2(v_land,  has_land,  state->sfc.land_mask);
    copy_sfc2(v_sst,   has_sst,   state->sfc.sst);
    copy_sfc2(v_ice,   has_ice,   state->sfc.ice_frac);
    copy_sfc2(v_z0,    has_z0,    state->sfc.z0_land);
    copy_sfc2(v_alb,   has_alb,   state->sfc.albedo_land);
    copy_sfc2(v_emiss, has_emiss, state->sfc.emiss_land);
    copy_sfc2(v_beta,  has_beta,  state->sfc.soil_avail);
    copy_sfc2(v_slx,     has_slx,     state->sfc.slope_x);
    copy_sfc2(v_sly,     has_sly,     state->sfc.slope_y);
    copy_sfc2(v_svf,     has_svf,     state->sfc.sky_view);
    copy_sfc2(v_gvf,     has_gvf,     state->sfc.gvf);
    copy_sfc2(v_forest,  has_forest,  state->sfc.forest_frac);
    copy_sfc2(v_urban,   has_urban,   state->sfc.urban_frac);
    copy_sfc2(v_lakedep, has_lakedep, state->sfc.lake_depth);
    if (has_soiltype && v_soiltype.size() == n2) {
        auto h_st = Kokkos::create_mirror_view(state->sfc.soil_type);
        for (int j = 0; j < ny_tot; ++j) {
            const int jj = std::max(0, std::min(ny - 1, j - ng));
            for (int i = 0; i < nx_tot; ++i) {
                const int ii = std::max(0, std::min(nx - 1, i - ng));
                const int st = static_cast<int>(std::lround(v_soiltype[static_cast<size_t>(jj) * nx + ii]));
                h_st(j, i) = std::max(0, std::min(12, st));
            }
        }
        Kokkos::deep_copy(state->sfc.soil_type, h_st);
    }

    auto h_land  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.land_mask);
    auto h_sst   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.sst);
    auto h_stype = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.soil_type);
    auto h_beta  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.soil_avail);
    auto h_z0_i  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.z0_land);
    auto h_alb_i = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.albedo_land);
    auto h_em_i  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.emiss_land);
    bool coastal_props_patched = false;
    for (int j = 0; j < ny_tot; ++j) {
        for (int i = 0; i < nx_tot; ++i) {
            // v5.3.4 P0-S-COAST: ensure fractional coastal cells (land_mask > 0.01) have valid
            // land-tile properties while keeping pure open-water cells (land_mask == 0.0) 0-ULP untouched.
            if (h_land(j, i) > Real(0.01)) {
                if (h_stype(j, i) == 0) { h_stype(j, i) = 4; coastal_props_patched = true; }
                if (!std::isfinite(static_cast<double>(h_z0_i(j, i))) || h_z0_i(j, i) < Real(0.005)) {
                    h_z0_i(j, i) = Real(0.05);
                    coastal_props_patched = true;
                }
                if (!std::isfinite(static_cast<double>(h_alb_i(j, i))) || h_alb_i(j, i) < Real(0.05)) {
                    h_alb_i(j, i) = Real(0.18);
                    coastal_props_patched = true;
                }
                if (!std::isfinite(static_cast<double>(h_em_i(j, i))) || h_em_i(j, i) < Real(0.80)) {
                    h_em_i(j, i) = Real(0.96);
                    coastal_props_patched = true;
                }
                if (!std::isfinite(static_cast<double>(h_beta(j, i))) || h_beta(j, i) <= Real(0.0)) {
                    h_beta(j, i) = Real(0.45);
                    coastal_props_patched = true;
                }
            }
        }
    }
    if (coastal_props_patched) {
        Kokkos::deep_copy(state->sfc.soil_type,   h_stype);
        Kokkos::deep_copy(state->sfc.z0_land,     h_z0_i);
        Kokkos::deep_copy(state->sfc.albedo_land, h_alb_i);
        Kokkos::deep_copy(state->sfc.emiss_land,  h_em_i);
        Kokkos::deep_copy(state->sfc.soil_avail,  h_beta);
    }
    auto h_tsoil = Kokkos::create_mirror_view(state->sfc.t_soil);
    auto h_qsoil = Kokkos::create_mirror_view(state->sfc.q_soil);
    auto h_snow   = Kokkos::create_mirror_view(state->sfc.snow_swe);
    auto h_rhosn  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.rho_snow);
    auto h_tsnow0 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.t_snow0);
    auto h_tsnow1 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.t_snow1);
    auto h_lktml  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.lake_t_ml);
    auto h_lkhice = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.lake_h_ice);
    auto h_tskin  = Kokkos::create_mirror_view(state->sfc.t_skin);
    auto h_tice  = Kokkos::create_mirror_view(state->sfc.t_ice);
    auto h_t2m   = Kokkos::create_mirror_view(state->sfc.t2m);
    auto h_q2m   = Kokkos::create_mirror_view(state->sfc.q2m);
    auto h_u10m  = Kokkos::create_mirror_view(state->sfc.u10m);
    auto h_v10m  = Kokkos::create_mirror_view(state->sfc.v10m);

    for (int j = 0; j < ny_tot; ++j) {
        int j0 = std::max(0, std::min(ny - 1, j - ng));
        for (int i = 0; i < nx_tot; ++i) {
            int i0 = std::max(0, std::min(nx - 1, i - ng));
            size_t id2 = static_cast<size_t>(j0) * nx + i0;
            Real th_0   = h_thbar(0, j, i) + h_thp(0, 0, j, i);
            Real pi_0   = std::max(Real(0.2), h_pibar(0, j, i) + h_pip(0, 0, j, i));
            Real z1_agl = std::max(Real(5.0), Real(0.5) * h_dzs(0, j, i));
            Real t_air0 = th_0 * pi_0;
            // Hydrostatic lapse-adjusted sensible 2m temperature from z1 (~30 m AGL) -> 2 m AGL
            Real t_air2m = t_air0 + static_cast<Real>(phys::g / phys::cp) * std::max(Real(0.0), z1_agl - Real(2.0));
            const Real f_land = std::max(Real(0.0), std::min(Real(1.0), h_land(j, i)));
            const bool is_land       = (f_land > Real(0.5));
            const bool has_land_tile = (f_land > Real(0.01));
            const bool has_water_tile = (f_land < Real(0.99));
            const bool file_has_t2m = (has_t2m && v_t2m.size() == n2);
            Real t2_val = file_has_t2m ? static_cast<Real>(v_t2m[id2]) : t_air2m;
            // Guard against legacy echo_prep.py files that stored potential temp (theta[0] - 0.5)
            // in t2m over elevated land or raw SST over water without t_skin/t_soil
            if (file_has_t2m && !has_tskin && !has_tsoil) {
                if (is_land && std::abs(static_cast<double>(t2_val) - (static_cast<double>(th_0) - 0.5)) < 0.05 &&
                    std::abs(static_cast<double>(th_0) - static_cast<double>(t_air2m)) > 0.25) {
                    t2_val = t_air2m;
                } else if (!is_land && std::abs(static_cast<double>(t2_val) - static_cast<double>(h_sst(j, i))) < 0.02 &&
                           std::abs(static_cast<double>(h_sst(j, i)) - static_cast<double>(t_air2m)) > 1.0) {
                    t2_val = Real(0.65) * t_air2m + Real(0.35) * h_sst(j, i);
                }
            }
            Real q2_val = (has_q2m && v_q2m.size() == n2) ? static_cast<Real>(v_q2m[id2]) : h_qv(0, 0, j, i);
            bool use_file_uv10 = (has_u10m && has_v10m &&
                                  v_u10m.size() == n2 &&
                                  v_v10m.size() == n2);
            Real u10_v = use_file_uv10
                             ? static_cast<Real>(v_u10m[id2])
                             : Real(0.5) * (h_u(0, 0, j, i) + h_u(0, 0, j, i + 1));
            Real v10_v = use_file_uv10
                             ? static_cast<Real>(v_v10m[id2])
                             : Real(0.5) * (h_v(0, 0, j, i) + h_v(0, 0, j + 1, i));
            if (use_file_uv10 && meta.grid_cfg.enable_map_factors) {
                Real ug10 = Real(0.0), vg10 = Real(0.0);
                grid->proj.earth_to_grid_wind(u10_v, v10_v, static_cast<double>(h_lon(j, i)), ug10, vg10);
                u10_v = ug10;
                v10_v = vg10;
            }
            Real snow_v = (has_snow && v_snow.size() == n2) ? std::max(Real(0.0), static_cast<Real>(v_snow[id2])) : Real(0.0);
            const bool use_sndep = (has_snow_depth && v_snow_depth.size() == n2);
            const bool use_sncov = (has_snow_cover && v_snow_cover.size() == n2);
            const Real sndep_v   = use_sndep ? std::max(Real(0.0), static_cast<Real>(v_snow_depth[id2])) : Real(0.0);
            const Real sncov_v   = use_sncov ? std::max(Real(0.0), std::min(Real(1.0), static_cast<Real>(v_snow_cover[id2]))) : Real(0.0);
            if (has_land_tile) {
                if (use_sndep && snow_v <= Real(0.0) && sndep_v > Real(1.0e-4)) {
                    snow_v = sndep_v * Real(240.0);
                } else if (!has_snow && !use_sndep && use_sncov && sncov_v > Real(0.5)) {
                    snow_v = Real(25.0) * sncov_v;
                }
            }
            const bool set_rhosn = (has_land_tile && use_sndep && snow_v > Real(1.0e-3) && sndep_v > Real(1.0e-4));
            const Real rhosn_v   = set_rhosn
                ? std::max(Real(80.0), std::min(Real(450.0), snow_v / sndep_v))
                : Real(240.0);
            const bool set_tsn0 = (has_land_tile && has_tsnow0 && v_tsnow0.size() == n2 &&
                                   std::isfinite(v_tsnow0[id2]) && v_tsnow0[id2] > 150.0f && v_tsnow0[id2] < 320.0f);
            const bool set_tsn1 = (has_land_tile && has_tsnow1 && v_tsnow1.size() == n2 &&
                                   std::isfinite(v_tsnow1[id2]) && v_tsnow1[id2] > 150.0f && v_tsnow1[id2] < 320.0f);
            Real tsn0_v   = set_tsn0
                ? ((snow_v > Real(0.0)) ? std::min(Real(273.15), static_cast<Real>(v_tsnow0[id2]))
                                        : static_cast<Real>(v_tsnow0[id2]))
                : Real(-1.0);
            Real tsn1_v   = set_tsn1
                ? ((snow_v > Real(0.0)) ? std::min(Real(273.15), static_cast<Real>(v_tsnow1[id2]))
                                        : static_cast<Real>(v_tsnow1[id2]))
                : Real(-1.0);
            const bool set_lkml = (has_water_tile && has_tlakeml && v_tlakeml.size() == n2 &&
                                   std::isfinite(v_tlakeml[id2]) && v_tlakeml[id2] > 250.0f && v_tlakeml[id2] < 330.0f);
            const Real lkml_v   = set_lkml ? static_cast<Real>(v_tlakeml[id2]) : Real(-1.0);
            const bool set_hice = (has_water_tile && has_hice && v_hice.size() == n2 &&
                                   std::isfinite(v_hice[id2]) && v_hice[id2] >= 0.0f);
            const Real hice_v   = set_hice ? std::max(Real(0.0), std::min(Real(5.0), static_cast<Real>(v_hice[id2])))
                                           : Real(0.0);
            // Always initialize missing land skin/soil temperature from true sensible t_air2m (not potential temp!)
            Real tsk_v  = (has_tskin && v_tskin.size() == n2)
                              ? static_cast<Real>(v_tskin[id2])
                              : (has_land_tile
                                     ? (has_water_tile ? (f_land * t_air2m + (Real(1.0) - f_land) * h_sst(j, i)) : t_air2m)
                                     : h_sst(j, i));
            // Cold-start land t_skin consistency: if raw driver t_skin is anomalously colder than t2m
            // (< t2m - 1.5 K), blend halfway toward t2m before snow/soil equilibration & sync_surface_ic_diagnostics.
            if (!has_w && is_land && tsk_v < t2_val - Real(1.5)) {
                tsk_v = Real(0.5) * (tsk_v + t2_val);
            }
            // Symmetric cold-start t_snow0 consistency blend (strictly !has_w -> 0-ULP warm-start parity).
            if (!has_w && set_tsn0 && snow_v > Real(1.0)) {
                const Real t_sn_ref = std::min(Real(273.15), t2_val);
                if (tsn0_v < t_sn_ref - Real(1.5)) {
                    tsn0_v = std::min(Real(273.15), Real(0.5) * (tsn0_v + t_sn_ref));
                }
            }
            Real tice_v = std::min(Real(273.15), t_air2m);

            // Detect single-level soil temperature broadcast (e.g. GDPS shallow TSOIL replicated across all 4 depths)
            // on cold-start ICs only (!has_w); warm-start restarts always preserve exact 4-layer soil profiles.
            // Precompute order-safe ts1_eff BEFORE the s=0..3 loop respecting the 274.65 K zero-curtain buffer.
            bool single_lvl_soil = false;
            bool has_ts1_eff = false;
            Real ts1_eff = Real(273.15);
            if (!has_w && has_land_tile && has_tsoil && v_tsoil.size() == nsoil2) {
                const size_t sid1 = (static_cast<size_t>(1) * ny + j0) * nx + i0;
                const size_t sid2 = (static_cast<size_t>(2) * ny + j0) * nx + i0;
                const size_t sid3 = (static_cast<size_t>(3) * ny + j0) * nx + i0;
                single_lvl_soil = (std::abs(v_tsoil[sid1] - v_tsoil[sid2]) < 1.0e-3f &&
                                   std::abs(v_tsoil[sid2] - v_tsoil[sid3]) < 1.0e-3f);
                ts1_eff = static_cast<Real>(v_tsoil[sid1]);
                if (single_lvl_soil && ts1_eff < Real(274.65)) {
                    ts1_eff = Real(0.65) * ts1_eff + Real(0.35) * Real(274.65);
                }
                has_ts1_eff = true;
            }
            // Over snowpack, cap the snow-covered fraction of skin temperature at <= min(273.15 K, tsk_v)
            // (avoiding one-sided min(tsk_v, t2_val) cold bias and without overwriting land skin with lagged soil).
            Real tsk_init = tsk_v;
            Real f_sn_ic = Real(0.0);
            Real t_snow_top_ic = tsk_v;
            if (!has_w && has_land_tile && snow_v > Real(1.0)) {
                f_sn_ic = std::min(Real(1.0), snow_v / Real(25.0));
                t_snow_top_ic = std::min(Real(273.15), tsk_v);
                const Real f_sn_skin = f_land * f_sn_ic;
                tsk_init = (Real(1.0) - f_sn_skin) * tsk_v + f_sn_skin * t_snow_top_ic;
            }

            // Precompute per-column deep-soil thermal-damping climatology & diurnal/seasonal weight
            // for single_lvl_soil fallback (extends s=1..3 warm buffer above 274.65 K on snow-free land
            // while preserving exact 274.65 K zero-curtain buffer under snowpack and multi-level drivers).
            double deep_t_clim = 274.65;
            double deep_f_wbuf = 0.0;
            if (single_lvl_soil) {
                const double lat_deg  = static_cast<double>(h_lat(j, i));
                const double lon_deg  = static_cast<double>(h_lon(j, i));
                const double abs_lat  = std::abs(lat_deg);
                const double elev_m   = std::max(0.0, static_cast<double>(h_topo_ic(j, i)));
                const double doy_eff  = (lat_deg >= 0.0) ? meta.day_of_year
                                                         : std::fmod(meta.day_of_year + 182.5, 365.0);
                const double seas_cos = std::cos(2.0 * phys::pi_num * (doy_eff - 235.0) / 365.0);
                const double t_ann    = 301.5 - 0.62 * std::max(0.0, abs_lat - 15.0) - 0.0055 * elev_m;
                deep_t_clim = t_ann + (0.16 * std::max(0.0, abs_lat - 15.0)) * seas_cos;
                const double lst_h    = std::fmod(meta.utc_hour + lon_deg / 15.0 + 48.0, 24.0);
                const double f_cool   = std::max(0.0, std::min(1.0, (0.35 - seas_cos) / 0.55));
                const double f_night  = std::max(0.0, std::min(1.0,
                    0.5 * (1.0 - std::cos(2.0 * phys::pi_num * (lst_h - 14.5) / 24.0))));
                deep_f_wbuf = std::max(f_cool, 0.6 * f_night);
            }

            for (int e = 0; e < ne; ++e) {
                h_t2m(e, j, i)  = t2_val;
                h_q2m(e, j, i)  = std::max(Real(0.0), q2_val);
                h_u10m(e, j, i) = u10_v;
                h_v10m(e, j, i) = v10_v;
                h_snow(e, j, i) = snow_v;
                if (set_rhosn) h_rhosn(e, j, i)  = rhosn_v;
                if (set_tsn0)  h_tsnow0(e, j, i) = tsn0_v;
                if (set_tsn1)  h_tsnow1(e, j, i) = tsn1_v;
                if (set_lkml)  h_lktml(e, j, i)  = lkml_v;
                if (set_hice)  h_lkhice(e, j, i) = hice_v;
                h_tskin(e, j, i) = tsk_init;
                h_tice(e, j, i)  = tice_v;
                Real ts0_ref = tsk_init;
                const int st_loc = h_stype(j, i);
                Real wilt_loc = Real(0.10), fc_loc = Real(0.36);
                if (st_loc >= 1 && st_loc <= 12) {
                    const surface::UsdaSoilProps sp = surface::usda_soil_props(st_loc);
                    wilt_loc = sp.theta_wilt;
                    fc_loc   = sp.theta_fc;
                }
                const Real f_moist_aridity = has_beta
                    ? std::max(Real(0.0), std::min(Real(1.0), (h_beta(j, i) - Real(0.12)) / Real(0.28)))
                    : Real(1.0);
                const Real f_moist_eff = (snow_v > Real(0.0)) ? Real(1.0) : f_moist_aridity;
                const Real q_cold_floor = wilt_loc + Real(0.35) * f_moist_eff * (fc_loc - wilt_loc);
                const Real t_soil_fallback = (has_land_tile && has_water_tile) ? t2_val : tsk_init;
                for (int s = 0; s < SurfaceState::N_SOIL; ++s) {
                    size_t sid = (static_cast<size_t>(s) * ny + j0) * nx + i0;
                    Real ts_val = (has_tsoil && v_tsoil.size() == nsoil2)
                                      ? static_cast<Real>(v_tsoil[sid])
                                      : t_soil_fallback;
                    if (has_land_tile && (!std::isfinite(static_cast<double>(ts_val)) || ts_val < Real(180.0))) {
                        ts_val = t_soil_fallback;
                    }
                    if (single_lvl_soil) {
                        if (s == 0) {
                            // Equilibrate lagged coarse topsoil with cold-start skin on snow-free fraction,
                            // while preserving the ~0 C sub-snow geothermal soil buffer under snowpack.
                            const Real t_eq = (f_sn_ic > Real(0.0))
                                                  ? ((Real(1.0) - f_sn_ic) * t_soil_fallback + f_sn_ic * std::min(ts_val, Real(273.15)))
                                                  : t_soil_fallback;
                            ts_val = Real(0.45) * ts_val + Real(0.55) * t_eq;
                        } else {
                            // v5.4.2: Physical zero-curtain & seasonal/diurnal thermal-damping buffer for
                            // single-level driver dumps (extended above 274.65 K on snow-free land so cold
                            // 00Z/03Z shallow topsoil is not replicated flat across 0.25-1.5 m depths).
                            const double ts_d     = static_cast<double>(ts_val);
                            const double t_sf_tgt = std::min(ts_d + 8.0,
                                std::max(274.65, std::max(deep_t_clim, ts_d + 4.8 * deep_f_wbuf)));
                            const double f_sn_d   = static_cast<double>(f_sn_ic);
                            const Real t_deep_ref = static_cast<Real>((1.0 - f_sn_d) * t_sf_tgt + f_sn_d * 274.65);
                            if (ts_val < t_deep_ref) {
                                const Real w_deep = Real(0.35) + Real(0.20) * static_cast<Real>(s - 1);
                                ts_val = (Real(1.0) - w_deep) * ts_val + w_deep * t_deep_ref;
                            }
                        }
                    }
                    // Over snowpack (cold-start only), heal crushed cached t_soil[0] (< min(273.15, ts1_eff) - 1 K)
                    // toward min(273.15, ts1_eff) (preserving genuine permafrost where ts1_eff itself is cold),
                    // and cap warm sub-snow soil (> 273.15 K) down to 273.15 K on the snow-covered fraction.
                    if (!has_w && s == 0 && has_land_tile && f_sn_ic > Real(0.0)) {
                        if (has_ts1_eff) {
                            const Real t_sub_ref = std::min(Real(273.15), ts1_eff);
                            if (ts_val < t_sub_ref - Real(1.0)) {
                                ts_val = (Real(1.0) - f_sn_ic) * ts_val + f_sn_ic * t_sub_ref;
                            }
                        }
                        if (ts_val > Real(273.15)) {
                            ts_val = (Real(1.0) - f_sn_ic) * ts_val + f_sn_ic * Real(273.15);
                        }
                    }
                    if (s == 0) ts0_ref = ts_val;
                    h_tsoil(e, s, j, i) = ts_val;
                    Real qs_val = (has_qsoil && v_qsoil.size() == nsoil2)
                                      ? static_cast<Real>(v_qsoil[sid])
                                      : Real(0.28);
                    if (has_land_tile && (!std::isfinite(static_cast<double>(qs_val)) || qs_val <= Real(0.0))) {
                        qs_val = (f_moist_eff > Real(0.0)) ? q_cold_floor : Real(0.24);
                    }
                    // Cold-start frozen/moist soil guard (v5.3.4 P1-S-QSOIL): when GDPS delivers liquid-only
                    // frozen soil crushed below/near wilting point (< 0.14) over cold or snow-covered land,
                    // floor to field-relevant moisture while leaving warm AND cold arid deserts untouched.
                    if (!has_w && has_land_tile && has_qsoil && v_qsoil.size() == nsoil2 &&
                        f_moist_eff > Real(0.0) && qs_val < Real(0.14) &&
                        (ts_val < Real(276.0) || ts0_ref < Real(276.0) || snow_v > Real(0.0))) {
                        qs_val = std::max(qs_val, q_cold_floor);
                    }
                    h_qsoil(e, s, j, i) = qs_val;
                }
                // Heal double-chilled t_snow1 after ts0_ref is computed (cold-start only -> 0-ULP warm-start parity).
                if (!has_w && set_tsn1 && snow_v > Real(1.0)) {
                    const Real t_sn0_ref = set_tsn0 ? tsn0_v : t_snow_top_ic;
                    const Real tsn1_floor = std::min(
                        Real(273.15), Real(0.5) * (t_sn0_ref + std::min(Real(273.15), ts0_ref)));
                    h_tsnow1(e, j, i) = std::max(tsn1_v, tsn1_floor);
                }
            }
        }
    }
    Kokkos::deep_copy(state->sfc.t_soil, h_tsoil);
    Kokkos::deep_copy(state->sfc.q_soil, h_qsoil);
    Kokkos::deep_copy(state->sfc.snow_swe, h_snow);
    if (has_snow_depth && v_snow_depth.size() == n2) Kokkos::deep_copy(state->sfc.rho_snow, h_rhosn);
    if (has_tsnow0     && v_tsnow0.size() == n2)     Kokkos::deep_copy(state->sfc.t_snow0, h_tsnow0);
    if (has_tsnow1     && v_tsnow1.size() == n2)     Kokkos::deep_copy(state->sfc.t_snow1, h_tsnow1);
    if (has_tlakeml    && v_tlakeml.size() == n2)    Kokkos::deep_copy(state->sfc.lake_t_ml, h_lktml);
    if (has_hice       && v_hice.size() == n2)       Kokkos::deep_copy(state->sfc.lake_h_ice, h_lkhice);
    Kokkos::deep_copy(state->sfc.t_skin, h_tskin);
    Kokkos::deep_copy(state->sfc.t_ice, h_tice);
    Kokkos::deep_copy(state->sfc.t2m, h_t2m);
    Kokkos::deep_copy(state->sfc.q2m, h_q2m);
    Kokkos::deep_copy(state->sfc.u10m, h_u10m);
    Kokkos::deep_copy(state->sfc.v10m, h_v10m);

    // 4b. Anchor cold-start NWP surface-layer winds (z_agl < 160 m) to the MOST log-layer profile
    // implied by driver 10 m winds (u10m/v10m). Prevents coarse free-atmosphere pressure-level
    // winds (970-985 hPa) from causing a +2 m/s land wind bias at t=0 and overwriting u10m/v10m!
    // Guarded by !has_w so warm-start restart files (which always include w) stay bit-exact.
    if (!has_w && has_u10m && has_v10m &&
        v_u10m.size() == n2 &&
        v_v10m.size() == n2) {
        auto h_zs = grid->host_z_s();
        auto h_zw = grid->host_z_w();
        auto h_z0 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.z0_land);
        constexpr double z_blend_top = 160.0;
        auto eval_scale = [&](int k, int j, int i, double& w_bl) -> double {
            double z_agl = std::max(5.0, static_cast<double>(h_zs(k, j, i) - h_zw(0, j, i)));
            if (z_agl >= z_blend_top) { w_bl = 0.0; return 1.0; }
            double z0_base = std::max(5.0e-4, static_cast<double>(h_z0(j, i)));
            double z0_eff = 0.0005;
            if (h_land(j, i) > Real(0.01)) {
                const double fl = std::max(0.0, std::min(1.0, static_cast<double>(h_land(j, i))));
                double f_sn = std::min(1.0, static_cast<double>(h_snow(0, j, i)) / 25.0);
                double z0_sn = std::max(0.005, 0.55 * z0_base);
                double z0_l = (1.0 - f_sn) * z0_base + f_sn * z0_sn;
                z0_eff = (fl >= 0.999) ? z0_l : std::exp(fl * std::log(z0_l) + (1.0 - fl) * std::log(0.0005));
            }
            z0_eff = std::max(1.0e-4, std::min(0.25 * z_agl, z0_eff));
            double z10 = std::max(2.0 * z0_eff, 10.0);
            double sc = std::log(std::max(z10, z_agl) / z0_eff) / std::max(0.5, std::log(z10 / z0_eff));
            sc = std::max(1.0, std::min(2.2, sc));
            double z0_k0 = std::max(5.0, static_cast<double>(h_zs(0, j, i) - h_zw(0, j, i)));
            w_bl = (k == 0) ? 1.0 : std::max(0.0, std::min(1.0, (z_blend_top - z_agl) / std::max(10.0, z_blend_top - z0_k0)));
            return sc;
        };
        for (int k = 0; k < nz; ++k) {
            bool any_in_layer = false;
            for (int j = 0; j < ny_tot; ++j) {
                for (int i = 0; i <= nx_tot; ++i) {
                    int il = std::max(0, i - 1);
                    int ir = std::min(nx_tot - 1, i);
                    double wl = 0.0, wr = 0.0;
                    double sl = eval_scale(k, j, il, wl);
                    double sr = eval_scale(k, j, ir, wr);
                    double wm = 0.5 * (wl + wr);
                    if (wm <= 0.0) continue;
                    any_in_layer = true;
                    Real u_tgt = static_cast<Real>(0.5 * (sl * static_cast<double>(h_u10m(0, j, il)) +
                                                          sr * static_cast<double>(h_u10m(0, j, ir))));
                    Real u_new = static_cast<Real>((1.0 - wm) * static_cast<double>(h_u(0, k, j, i)) +
                                                   wm * static_cast<double>(u_tgt));
                    for (int e = 0; e < ne; ++e) h_u(e, k, j, i) = u_new;
                }
            }
            for (int j = 0; j <= ny_tot; ++j) {
                int js = std::max(0, j - 1);
                int jn = std::min(ny_tot - 1, j);
                for (int i = 0; i < nx_tot; ++i) {
                    double ws = 0.0, wn = 0.0;
                    double ss = eval_scale(k, js, i, ws);
                    double sn = eval_scale(k, jn, i, wn);
                    double wm = 0.5 * (ws + wn);
                    if (wm <= 0.0) continue;
                    any_in_layer = true;
                    Real v_tgt = static_cast<Real>(0.5 * (ss * static_cast<double>(h_v10m(0, js, i)) +
                                                          sn * static_cast<double>(h_v10m(0, jn, i))));
                    Real v_new = static_cast<Real>((1.0 - wm) * static_cast<double>(h_v(0, k, j, i)) +
                                                   wm * static_cast<double>(v_tgt));
                    for (int e = 0; e < ne; ++e) h_v(e, k, j, i) = v_new;
                }
            }
            if (!any_in_layer) break;
        }
        Kokkos::deep_copy(state->u, h_u);
        Kokkos::deep_copy(state->v, h_v);
    }

    // 5. Enforce exact discrete hydrostatic balance if pi_p was not provided
    if (!has_pi) {
        da::hydrostatic_rebalance(*grid, *ref, *state);
    }
    bc::fill_dynamics_halos(*state, meta.grid_cfg);
    bc::fill_moisture_halos(*state, meta.grid_cfg);

    meta_out = meta;
    grid_out = std::move(grid);
    ref_out = std::move(ref);
    state_out = std::move(state);
    return true;
#else
    (void)path; (void)n_ens_override; (void)meta_out; (void)grid_out; (void)ref_out; (void)state_out;
    std::cerr << "[ECHO IO] NetCDF4 support disabled at build time.\n";
    return false;
#endif
}

bool write_init_netcdf(const std::string& path,
                       const CaseMetadata& meta,
                       const Grid& grid,
                       const ReferenceState& ref,
                       const State& state,
                       int member) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
    int ncid = -1;
    if (nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid) != NC_NOERR) return false;

    bool ok = true;
    auto chk = [&](int rc) { if (rc != NC_NOERR) ok = false; };

    int d_z = -1, d_y = -1, d_x = -1;
    chk(nc_def_dim(ncid, "z", nz, &d_z));
    chk(nc_def_dim(ncid, "y", ny, &d_y));
    chk(nc_def_dim(ncid, "x", nx, &d_x));
    int d3[3] = {d_z, d_y, d_x};
    int d2[2] = {d_y, d_x};

    int vu = -1, vv = -1, vw = -1, vth = -1, vqv = -1, vpi = -1, vqsmk = -1;
    int vht = -1, vlm = -1, vsst = -1, vice = -1, vt2 = -1, vq2 = -1, vu10 = -1, vv10 = -1;
    int vgvf = -1, vsoil = -1, vfor = -1, vurb = -1, vlkd = -1;
    chk(nc_def_var(ncid, "u", NC_FLOAT, 3, d3, &vu));
    chk(nc_def_var(ncid, "v", NC_FLOAT, 3, d3, &vv));
    chk(nc_def_var(ncid, "w", NC_FLOAT, 3, d3, &vw));
    chk(nc_def_var(ncid, "theta", NC_FLOAT, 3, d3, &vth));
    if (state.has_smoke()) {
        chk(nc_def_var(ncid, "q_smoke", NC_FLOAT, 3, d3, &vqsmk));
    }
    chk(nc_def_var(ncid, "qv", NC_FLOAT, 3, d3, &vqv));
    chk(nc_def_var(ncid, "pi_p", NC_FLOAT, 3, d3, &vpi));
    chk(nc_def_var(ncid, "h_topo", NC_FLOAT, 2, d2, &vht));
    chk(nc_def_var(ncid, "land_mask", NC_FLOAT, 2, d2, &vlm));
    chk(nc_def_var(ncid, "sst", NC_FLOAT, 2, d2, &vsst));
    chk(nc_def_var(ncid, "ice_frac", NC_FLOAT, 2, d2, &vice));
    chk(nc_def_var(ncid, "gvf", NC_FLOAT, 2, d2, &vgvf));
    chk(nc_def_var(ncid, "soil_type", NC_FLOAT, 2, d2, &vsoil));
    chk(nc_def_var(ncid, "forest_frac", NC_FLOAT, 2, d2, &vfor));
    chk(nc_def_var(ncid, "urban_frac", NC_FLOAT, 2, d2, &vurb));
    chk(nc_def_var(ncid, "lake_depth", NC_FLOAT, 2, d2, &vlkd));
    chk(nc_def_var(ncid, "t2m", NC_FLOAT, 2, d2, &vt2));
    chk(nc_def_var(ncid, "q2m", NC_FLOAT, 2, d2, &vq2));
    chk(nc_def_var(ncid, "u10m", NC_FLOAT, 2, d2, &vu10));
    chk(nc_def_var(ncid, "v10m", NC_FLOAT, 2, d2, &vv10));

    chk(nc_put_att_double(ncid, NC_GLOBAL, "dx", NC_DOUBLE, 1, &grid.cfg.dx));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "dy", NC_DOUBLE, 1, &grid.cfg.dy));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "z_top", NC_DOUBLE, 1, &grid.cfg.z_top));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "dz_stretch", NC_DOUBLE, 1, &grid.cfg.dz_stretch));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "ref_lat", NC_DOUBLE, 1, &grid.cfg.ref_lat));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "ref_lon", NC_DOUBLE, 1, &grid.cfg.ref_lon));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "truelat1", NC_DOUBLE, 1, &grid.cfg.truelat1));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "truelat2", NC_DOUBLE, 1, &grid.cfg.truelat2));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "day_of_year", NC_DOUBLE, 1, &meta.day_of_year));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "utc_hour", NC_DOUBLE, 1, &meta.utc_hour));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "p_sfc_ref", NC_DOUBLE, 1, &meta.p_sfc_ref));
    put_text_att(ncid, NC_GLOBAL, "valid_time_utc", meta.valid_time_utc);
    put_text_att(ncid, NC_GLOBAL, "source_model", meta.source_model);
    chk(nc_enddef(ncid));

    auto h_u   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.u);
    auto h_v   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.v);
    auto h_w   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.w);
    auto h_thp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
    auto h_thb = ref.host_theta_bar();
    auto h_qv  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qv);
    auto h_pip = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.pi_p);
    auto h_ht  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.h_topo);
    auto h_lm  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);
    auto h_sst = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.sst);
    auto h_ice = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.ice_frac);
    auto h_gvf = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.gvf);
    auto h_st  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.soil_type);
    auto h_for = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.forest_frac);
    auto h_urb = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.urban_frac);
    auto h_lkd = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.lake_depth);
    auto h_t2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t2m);
    auto h_q2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.q2m);
    auto h_u10 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.u10m);
    auto h_v10 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.v10m);
    auto h_lon = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);

    std::vector<float> b3(static_cast<size_t>(nz) * ny * nx);
    auto put3 = [&](int vid, auto fn) {
        if (!ok) return;
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    b3[(static_cast<size_t>(k) * ny + j) * nx + i] = static_cast<float>(fn(k, j + ng, i + ng));
        chk(nc_put_var_float(ncid, vid, b3.data()));
    };
    put3(vu,  [&](int k, int j, int i) {
        Real ug = Real(0.5) * (h_u(member, k, j, i) + h_u(member, k, j, i + 1));
        if (!grid.cfg.enable_map_factors) return ug;
        Real vg = Real(0.5) * (h_v(member, k, j, i) + h_v(member, k, j + 1, i));
        Real ue = Real(0.0), vn = Real(0.0);
        grid.proj.grid_to_earth_wind(ug, vg, static_cast<double>(h_lon(j, i)), ue, vn);
        return ue;
    });
    put3(vv,  [&](int k, int j, int i) {
        Real vg = Real(0.5) * (h_v(member, k, j, i) + h_v(member, k, j + 1, i));
        if (!grid.cfg.enable_map_factors) return vg;
        Real ug = Real(0.5) * (h_u(member, k, j, i) + h_u(member, k, j, i + 1));
        Real ue = Real(0.0), vn = Real(0.0);
        grid.proj.grid_to_earth_wind(ug, vg, static_cast<double>(h_lon(j, i)), ue, vn);
        return vn;
    });
    put3(vw,  [&](int k, int j, int i) { return Real(0.5) * (h_w(member, k, j, i) + h_w(member, k + 1, j, i)); });
    put3(vth, [&](int k, int j, int i) { return h_thb(k, j, i) + h_thp(member, k, j, i); });
    put3(vqv, [&](int k, int j, int i) { return h_qv(member, k, j, i); });
    put3(vpi, [&](int k, int j, int i) { return h_pip(member, k, j, i); });
    if (vqsmk >= 0 && state.has_smoke()) {
        auto h_qsmk = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.q_smoke);
        put3(vqsmk, [&](int k, int j, int i) { return static_cast<Real>(h_qsmk(member, k, j, i)); });
    }

    std::vector<float> b2(static_cast<size_t>(ny) * nx);
    auto put2 = [&](int vid, auto fn) {
        if (!ok) return;
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
                b2[static_cast<size_t>(j) * nx + i] = static_cast<float>(fn(j + ng, i + ng));
        chk(nc_put_var_float(ncid, vid, b2.data()));
    };
    put2(vht,  [&](int j, int i) { return h_ht(j, i); });
    put2(vlm,  [&](int j, int i) { return h_lm(j, i); });
    put2(vsst,  [&](int j, int i) { return h_sst(j, i); });
    put2(vice,  [&](int j, int i) { return h_ice(j, i); });
    put2(vgvf,  [&](int j, int i) { return h_gvf(j, i); });
    put2(vsoil, [&](int j, int i) { return static_cast<float>(h_st(j, i)); });
    put2(vfor,  [&](int j, int i) { return h_for(j, i); });
    put2(vurb,  [&](int j, int i) { return h_urb(j, i); });
    put2(vlkd,  [&](int j, int i) { return h_lkd(j, i); });
    put2(vt2,   [&](int j, int i) { return h_t2(member, j, i); });
    put2(vq2,  [&](int j, int i) { return h_q2(member, j, i); });
    put2(vu10, [&](int j, int i) {
        Real ug = h_u10(member, j, i);
        if (!grid.cfg.enable_map_factors) return ug;
        Real ue = Real(0.0), vn = Real(0.0);
        grid.proj.grid_to_earth_wind(ug, h_v10(member, j, i), static_cast<double>(h_lon(j, i)), ue, vn);
        return ue;
    });
    put2(vv10, [&](int j, int i) {
        Real vg = h_v10(member, j, i);
        if (!grid.cfg.enable_map_factors) return vg;
        Real ue = Real(0.0), vn = Real(0.0);
        grid.proj.grid_to_earth_wind(h_u10(member, j, i), vg, static_cast<double>(h_lon(j, i)), ue, vn);
        return vn;
    });

    chk(nc_close(ncid));
    return ok;
#else
    (void)path; (void)meta; (void)grid; (void)ref; (void)state; (void)member;
    return false;
#endif
}

// ============================================================================
// Time-Varying Davies LBC Streamer (echo_lbc.nc)
// ============================================================================
LBCStreamer::~LBCStreamer() { close(); }

void LBCStreamer::cancel_prefetch_() {
    if (prefetch_thread_.joinable()) {
        prefetch_thread_.join();
    }
    prefetch_tidx_ = -1;
    prefetch_payload_ = HostSlicePayload{};
}

void LBCStreamer::close() {
    cancel_prefetch_();
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    if (ncid_ >= 0) {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        nc_close(ncid_);
        ncid_ = -1;
    }
#endif
    times_s_.clear();
    cached_idx_[0] = cached_idx_[1] = -1;
    is_compact_ = false;
    has_z0_eff_ = false;
    n_rim_ = 0;
    ny_syn_ = 0;
    nx_syn_ = 0;
    v_u_ = v_v_ = v_th_ = v_qv_ = v_pi_ = -1;
    cv_u_ = cv_v_ = cv_th_ = cv_qv_ = cv_pi_ = {};
}

bool LBCStreamer::open(const std::string& path, const Grid& grid, int davies_width) {
    close();
    (void)davies_width;
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    {
    std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
    if (nc_open(path.c_str(), NC_NOWRITE, &ncid_) != NC_NOERR) {
        std::cerr << "[ECHO IO] Failed to open LBC file: " << path << "\n";
        return false;
    }

    std::string fmt_attr;
    int d_t = -1, d_z = -1, d_y = -1, d_x = -1, d_ys = -1, d_xs = -1;
    size_t nt = 0, nz = 0, ny = 0, nx = 0;
    const bool has_compact =
        (get_att_string_opt(ncid_, "format", fmt_attr) && fmt_attr == "ECHO_COMPACT_LBC_V1") ||
        (nc_inq_dimid(ncid_, "y_syn", &d_ys) == NC_NOERR && nc_inq_dimid(ncid_, "x_syn", &d_xs) == NC_NOERR);

    if (has_compact) {
        size_t nys = 0, nxs = 0, nrim = 0;
        int d_rim = -1;
        if (nc_inq_dimid(ncid_, "time", &d_t) != NC_NOERR ||
            nc_inq_dimid(ncid_, "z", &d_z) != NC_NOERR ||
            nc_inq_dimid(ncid_, "y_e", &d_y) != NC_NOERR ||
            nc_inq_dimid(ncid_, "x_e", &d_x) != NC_NOERR ||
            nc_inq_dimid(ncid_, "y_syn", &d_ys) != NC_NOERR ||
            nc_inq_dimid(ncid_, "x_syn", &d_xs) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_t, &nt) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_z, &nz) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_y, &ny) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_x, &nx) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_ys, &nys) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_xs, &nxs) != NC_NOERR) {
            std::cerr << "[ECHO IO] Compact LBC missing required dims in " << path << "\n";
            close();
            return false;
        }
        if (nc_inq_dimid(ncid_, "rim", &d_rim) == NC_NOERR) {
            nc_inq_dimlen(ncid_, d_rim, &nrim);
        }
        if (static_cast<int>(nz) != grid.cfg.nz || static_cast<int>(ny) != grid.cfg.ny ||
            static_cast<int>(nx) != grid.cfg.nx || nt == 0 || nys == 0 || nxs == 0) {
            std::cerr << "[ECHO IO] Compact LBC grid mismatch in " << path << "\n";
            close();
            return false;
        }
        is_compact_ = true;
        ny_syn_ = static_cast<int>(nys);
        nx_syn_ = static_cast<int>(nxs);
        n_rim_  = static_cast<int>(nrim);

        auto lookup_compact = [&](const std::string& base, CompactVarIds& out_ids, bool required) -> bool {
            if (nc_inq_varid(ncid_, (base + "_syn").c_str(), &out_ids.syn) != NC_NOERR) {
                out_ids = {};
                return !required;
            }
            if (n_rim_ > 0) {
                if (nc_inq_varid(ncid_, (base + "_west").c_str(), &out_ids.west) != NC_NOERR ||
                    nc_inq_varid(ncid_, (base + "_east").c_str(), &out_ids.east) != NC_NOERR ||
                    nc_inq_varid(ncid_, (base + "_south").c_str(), &out_ids.south) != NC_NOERR ||
                    nc_inq_varid(ncid_, (base + "_north").c_str(), &out_ids.north) != NC_NOERR) {
                    out_ids = {};
                    return !required;
                }
            }
            return true;
        };
        // P2-DA4: Prefer perturbation theta_p = theta - theta_bar(z_s) in compact LBCs
        // to eliminate coarse-grid terrain interpolation bias; fall back to legacy total theta.
        lookup_compact("theta_p", cv_th_, false);
        th_is_pert_ = (cv_th_.syn >= 0);
        if (!lookup_compact("u", cv_u_, true) ||
            !lookup_compact("v", cv_v_, true) ||
            (!th_is_pert_ && !lookup_compact("theta", cv_th_, true)) ||
            !lookup_compact("qv", cv_qv_, true)) {
            std::cerr << "[ECHO IO] Compact LBC missing (u, v, theta/theta_p, qv) compact vars in " << path << "\n";
            close();
            return false;
        }
        lookup_compact("pi_p", cv_pi_, false);
    } else {
        if (nc_inq_dimid(ncid_, "time", &d_t) != NC_NOERR ||
            nc_inq_dimid(ncid_, "z", &d_z) != NC_NOERR ||
            nc_inq_dimid(ncid_, "y", &d_y) != NC_NOERR ||
            nc_inq_dimid(ncid_, "x", &d_x) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_t, &nt) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_z, &nz) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_y, &ny) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_x, &nx) != NC_NOERR) {
            std::cerr << "[ECHO IO] LBC missing (time, z, y, x) dims in " << path << "\n";
            close();
            return false;
        }
        if (static_cast<int>(nz) != grid.cfg.nz || static_cast<int>(ny) != grid.cfg.ny ||
            static_cast<int>(nx) != grid.cfg.nx || nt == 0) {
            std::cerr << "[ECHO IO] LBC grid mismatch in " << path << "\n";
            close();
            return false;
        }
        if (nc_inq_varid(ncid_, "u", &v_u_) != NC_NOERR ||
            nc_inq_varid(ncid_, "v", &v_v_) != NC_NOERR ||
            nc_inq_varid(ncid_, "theta", &v_th_) != NC_NOERR ||
            nc_inq_varid(ncid_, "qv", &v_qv_) != NC_NOERR) {
            std::cerr << "[ECHO IO] LBC missing (u, v, theta, qv) in " << path << "\n";
            close();
            return false;
        }
        if (nc_inq_varid(ncid_, "pi_p", &v_pi_) != NC_NOERR) v_pi_ = -1;
    }

    int v_t = -1;
    if (nc_inq_varid(ncid_, "time_s", &v_t) != NC_NOERR &&
        nc_inq_varid(ncid_, "time", &v_t) != NC_NOERR) {
        close();
        return false;
    }
    times_s_.resize(nt);
    if (nc_get_var_double(ncid_, v_t, times_s_.data()) != NC_NOERR) {
        nc_close(ncid_);
        ncid_ = -1;
        return false;
    }
    } // unlock netcdf_io_mutex()

    cfg_      = grid.cfg;
    proj_     = grid.proj;
    h_lon_    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
    h_zs_     = grid.host_z_s();
    h_zw_     = grid.host_z_w();
    has_z0_eff_ = false;

    const int rim_w = cfg_.ng + std::max({is_compact_ ? n_rim_ : 0, std::max(0, davies_width) + 6, 16});
    const int nys = is_compact_ ? ny_syn_ : std::max(2, (cfg_.ny + 7) / 8);
    const int nxs = is_compact_ ? nx_syn_ : std::max(2, (cfg_.nx + 7) / 8);
    const Real sy = (cfg_.ny > 1 && nys > 1)
                        ? static_cast<Real>(nys - 1) / static_cast<Real>(cfg_.ny - 1)
                        : Real(0.0);
    const Real sx = (cfg_.nx > 1 && nxs > 1)
                        ? static_cast<Real>(nxs - 1) / static_cast<Real>(cfg_.nx - 1)
                        : Real(0.0);
    const Real y0 = static_cast<Real>(cfg_.ng);
    const Real x0 = static_cast<Real>(cfg_.ng);

    for (int s = 0; s < 2; ++s) {
        u_buf_[s].allocate("lbc.u_b", cfg_.nz, cfg_.ny_tot(), cfg_.nx_tot() + 1,
                           rim_w, nys, nxs, y0, sy, x0 + Real(0.5), sx);
        v_buf_[s].allocate("lbc.v_b", cfg_.nz, cfg_.ny_tot() + 1, cfg_.nx_tot(),
                           rim_w, nys, nxs, y0 + Real(0.5), sy, x0, sx);
        thp_buf_[s].allocate("lbc.thp_b", cfg_.nz, cfg_.ny_tot(), cfg_.nx_tot(),
                             rim_w, nys, nxs, y0, sy, x0, sx);
        pip_buf_[s].allocate("lbc.pip_b", cfg_.nz, cfg_.ny_tot(), cfg_.nx_tot(),
                             rim_w, nys, nxs, y0, sy, x0, sx);
        qv_buf_[s].allocate("lbc.qv_b", cfg_.nz, cfg_.ny_tot(), cfg_.nx_tot(),
                            rim_w, nys, nxs, y0, sy, x0, sx);
        cached_idx_[s] = -1;
    }
    auto make_geom = [](const CompactLBCField& f) -> SlabGeom {
        return SlabGeom{f.ny, f.nx, f.n_rim_x, f.n_rim_y, f.ny_syn, f.nx_syn};
    };
    u_geom_      = make_geom(u_buf_[0]);
    v_geom_      = make_geom(v_buf_[0]);
    scalar_geom_ = make_geom(thp_buf_[0]);
    return true;
#else
    (void)path; (void)grid;
    return false;
#endif
}

bool LBCStreamer::load_slice_to_host_(int tidx, const ReferenceState::HostRefView& h_thb,
                                      HostSlicePayload& out) const {
    out = HostSlicePayload{};
    out.tidx = tidx;
    out.ok = false;
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    if (ncid_ < 0 || tidx < 0 || tidx >= static_cast<int>(times_s_.size())) return false;
    const int nz = cfg_.nz;
    const int ny = cfg_.ny;
    const int nx = cfg_.nx;
    const int ng = cfg_.ng;

    RawCompactLBC cu, cv, cth, cqv, cpi;
    std::vector<float> su, sv, sth, sqv, spi;
    bool has_pi = false;

    {
    std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
    if (is_compact_) {
        if (!cu.read(ncid_, cv_u_.syn, cv_u_.west, cv_u_.east, cv_u_.south, cv_u_.north,
                     tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_, "u") ||
            !cv.read(ncid_, cv_v_.syn, cv_v_.west, cv_v_.east, cv_v_.south, cv_v_.north,
                     tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_, "v") ||
            !cth.read(ncid_, cv_th_.syn, cv_th_.west, cv_th_.east, cv_th_.south, cv_th_.north,
                      tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_, th_is_pert_ ? "theta_p" : "theta") ||
            !cqv.read(ncid_, cv_qv_.syn, cv_qv_.west, cv_qv_.east, cv_qv_.south, cv_qv_.north,
                      tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_, "qv")) {
            return false;
        }
        if (cv_pi_.syn >= 0) {
            has_pi = cpi.read(ncid_, cv_pi_.syn, cv_pi_.west, cv_pi_.east, cv_pi_.south, cv_pi_.north,
                              tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_, "pi_p");
            if (!has_pi) return false;
        }
    } else {
        size_t n3 = static_cast<size_t>(nz) * ny * nx;
        size_t start[4] = {static_cast<size_t>(tidx), 0, 0, 0};
        size_t count[4] = {1, static_cast<size_t>(nz), static_cast<size_t>(ny), static_cast<size_t>(nx)};
        su.resize(n3);
        sv.resize(n3);
        sth.resize(n3);
        sqv.resize(n3);
        if (nc_get_vara_float(ncid_, v_u_, start, count, su.data()) != NC_NOERR ||
            nc_get_vara_float(ncid_, v_v_, start, count, sv.data()) != NC_NOERR ||
            nc_get_vara_float(ncid_, v_th_, start, count, sth.data()) != NC_NOERR ||
            nc_get_vara_float(ncid_, v_qv_, start, count, sqv.data()) != NC_NOERR) {
            return false;
        }
        if (!RawCompactLBC::validate_buf(su, "u", tidx) ||
            !RawCompactLBC::validate_buf(sv, "v", tidx) ||
            !RawCompactLBC::validate_buf(sth, "theta", tidx) ||
            !RawCompactLBC::validate_buf(sqv, "qv", tidx)) {
            return false;
        }
        if (v_pi_ >= 0) {
            spi.resize(n3);
            has_pi = (nc_get_vara_float(ncid_, v_pi_, start, count, spi.data()) == NC_NOERR);
            if (has_pi && !RawCompactLBC::validate_buf(spi, "pi_p", tidx)) {
                return false;
            }
        }
    }
    } // unlock netcdf_io_mutex()

    auto idx3 = [ny, nx](int k, int j0, int i0) -> size_t {
        int jj = std::max(0, std::min(ny - 1, j0));
        int ii = std::max(0, std::min(nx - 1, i0));
        return (static_cast<size_t>(k) * ny + jj) * nx + ii;
    };

    auto eval_uv = [&](int k, int j0, int i0, float& ug_out, float& vg_out) {
        const int jj = std::max(0, std::min(ny - 1, j0));
        const int ii = std::max(0, std::min(nx - 1, i0));
        float ue = is_compact_ ? cu.sample(k, jj, ii) : su[idx3(k, jj, ii)];
        float ve = is_compact_ ? cv.sample(k, jj, ii) : sv[idx3(k, jj, ii)];
        if (cfg_.enable_map_factors) {
            double lon_deg = static_cast<double>(h_lon_(jj + ng, ii + ng));
            proj_.earth_to_grid_wind(ue, ve, lon_deg, ug_out, vg_out);
        } else {
            ug_out = ue;
            vg_out = ve;
        }
        // MOST surface-layer log-profile anchoring for z_agl < 160 m (matches load_init_netcdf
        // so Davies LBCs never pull k=0..2 rim winds up toward 925 hPa free-atmosphere speeds)
        constexpr double z_blend_top = 160.0;
        if (has_z0_eff_ && k >= 0 && k < cfg_.nz) {
            const int gj = jj + ng;
            const int gi = ii + ng;
            double z_agl = std::max(5.0, static_cast<double>(h_zs_(k, gj, gi) - h_zw_(0, gj, gi)));
            if (z_agl < z_blend_top) {
                double z0_eff = std::max(1.0e-4, std::min(0.25 * z_agl, static_cast<double>(h_z0_eff_(gj, gi))));
                double taper = std::log(z_agl / z0_eff) / std::max(0.5, std::log(z_blend_top / z0_eff));
                taper = std::max(0.50, std::min(1.0, taper));
                ug_out *= static_cast<float>(taper);
                vg_out *= static_cast<float>(taper);
            }
        }
    };

    auto fill_slab = [&](const SlabGeom& geom, HostCompactSlab& dst, auto&& eval_fn) {
        dst.nz = nz;
        dst.ny = geom.ny;
        dst.nx = geom.nx;
        dst.n_rim_x = geom.n_rim_x;
        dst.n_rim_y = geom.n_rim_y;
        dst.ny_syn = geom.ny_syn;
        dst.nx_syn = geom.nx_syn;
        const int fny = dst.ny, fnx = dst.nx;
        const int nrx = dst.n_rim_x, nry = dst.n_rim_y;
        if (nrx > 0) {
            const size_t nw = static_cast<size_t>(nz) * fny * nrx;
            dst.west.resize(nw);
            dst.east.resize(nw);
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < fny; ++j) {
                    const size_t base = (static_cast<size_t>(k) * fny + j) * nrx;
                    for (int r = 0; r < nrx; ++r) {
                        dst.west[base + r] = eval_fn(k, j, r);
                        dst.east[base + r] = eval_fn(k, j, fnx - nrx + r);
                    }
                }
            }
        }
        if (nry > 0) {
            const size_t ns = static_cast<size_t>(nz) * nry * fnx;
            dst.south.resize(ns);
            dst.north.resize(ns);
            for (int k = 0; k < nz; ++k) {
                for (int r = 0; r < nry; ++r) {
                    const size_t base = (static_cast<size_t>(k) * nry + r) * fnx;
                    for (int i = 0; i < fnx; ++i) {
                        dst.south[base + i] = eval_fn(k, r, i);
                        dst.north[base + i] = eval_fn(k, fny - nry + r, i);
                    }
                }
            }
        }
        dst.syn.resize(static_cast<size_t>(nz) * dst.ny_syn * dst.nx_syn);
        for (int k = 0; k < nz; ++k) {
            for (int js = 0; js < dst.ny_syn; ++js) {
                const int j = (dst.ny_syn > 1)
                                  ? std::min(fny - 1, ng + static_cast<int>((static_cast<int64_t>(js) * (ny - 1) + (dst.ny_syn - 1) / 2) / (dst.ny_syn - 1)))
                                  : ng;
                const size_t base = (static_cast<size_t>(k) * dst.ny_syn + js) * dst.nx_syn;
                for (int is = 0; is < dst.nx_syn; ++is) {
                    const int i = (dst.nx_syn > 1)
                                      ? std::min(fnx - 1, ng + static_cast<int>((static_cast<int64_t>(is) * (nx - 1) + (dst.nx_syn - 1) / 2) / (dst.nx_syn - 1)))
                                      : ng;
                    dst.syn[base + is] = eval_fn(k, j, i);
                }
            }
        }
    };

    fill_slab(u_geom_, out.u, [&](int k, int j, int i) -> Real {
        float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f;
        eval_uv(k, j - ng, i - ng - 1, u0, v0);
        eval_uv(k, j - ng, i - ng, u1, v1);
        return Real(0.5) * (static_cast<Real>(u0) + static_cast<Real>(u1));
    });
    fill_slab(v_geom_, out.v, [&](int k, int j, int i) -> Real {
        float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f;
        eval_uv(k, j - ng - 1, i - ng, u0, v0);
        eval_uv(k, j - ng, i - ng, u1, v1);
        return Real(0.5) * (static_cast<Real>(v0) + static_cast<Real>(v1));
    });
    fill_slab(scalar_geom_, out.thp, [&](int k, int j, int i) -> Real {
        if (is_compact_ && th_is_pert_) {
            return static_cast<Real>(cth.sample(k, j - ng, i - ng));
        }
        float th = is_compact_ ? cth.sample(k, j - ng, i - ng) : sth[idx3(k, j - ng, i - ng)];
        return static_cast<Real>(th) - h_thb(k, j, i);
    });
    fill_slab(scalar_geom_, out.pip, [&](int k, int j, int i) -> Real {
        if (!has_pi) return Real(0.0);
        float p = is_compact_ ? cpi.sample(k, j - ng, i - ng) : spi[idx3(k, j - ng, i - ng)];
        return static_cast<Real>(p);
    });
    fill_slab(scalar_geom_, out.qv, [&](int k, int j, int i) -> Real {
        float q = is_compact_ ? cqv.sample(k, j - ng, i - ng) : sqv[idx3(k, j - ng, i - ng)];
        return std::max(Real(0.0), static_cast<Real>(q));
    });

    out.ok = true;
    return true;
#else
    (void)tidx; (void)h_thb; (void)out;
    return false;
#endif
}

void LBCStreamer::upload_payload_to_slot_(const HostSlicePayload& p, int slot) {
    auto upload_slab = [](const HostCompactSlab& src, CompactLBCField& dst) {
        if (src.n_rim_x > 0) {
            auto hw = Kokkos::create_mirror_view(dst.west);
            auto he = Kokkos::create_mirror_view(dst.east);
            std::memcpy(hw.data(), src.west.data(), src.west.size() * sizeof(Real));
            std::memcpy(he.data(), src.east.data(), src.east.size() * sizeof(Real));
            Kokkos::deep_copy(dst.west, hw);
            Kokkos::deep_copy(dst.east, he);
        }
        if (src.n_rim_y > 0) {
            auto hs = Kokkos::create_mirror_view(dst.south);
            auto hn = Kokkos::create_mirror_view(dst.north);
            std::memcpy(hs.data(), src.south.data(), src.south.size() * sizeof(Real));
            std::memcpy(hn.data(), src.north.data(), src.north.size() * sizeof(Real));
            Kokkos::deep_copy(dst.south, hs);
            Kokkos::deep_copy(dst.north, hn);
        }
        auto hsyn = Kokkos::create_mirror_view(dst.syn);
        std::memcpy(hsyn.data(), src.syn.data(), src.syn.size() * sizeof(Real));
        Kokkos::deep_copy(dst.syn, hsyn);
    };
    upload_slab(p.u, u_buf_[slot]);
    upload_slab(p.v, v_buf_[slot]);
    upload_slab(p.thp, thp_buf_[slot]);
    upload_slab(p.pip, pip_buf_[slot]);
    upload_slab(p.qv, qv_buf_[slot]);
    cached_idx_[slot] = p.tidx;
}

void LBCStreamer::start_prefetch_(int tidx, const ReferenceState::HostRefView& h_thb) {
    if (tidx < 0 || tidx >= static_cast<int>(times_s_.size())) return;
    if (tidx == cached_idx_[0] || tidx == cached_idx_[1] || tidx == prefetch_tidx_) return;
    cancel_prefetch_();
    prefetch_tidx_ = tidx;
    prefetch_thread_ = std::thread([this, tidx, h_thb]() {
        load_slice_to_host_(tidx, h_thb, prefetch_payload_);
    });
}

bool LBCStreamer::read_time_slice(int tidx, int slot, const ReferenceState& ref) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    if (cached_idx_[slot] == tidx) return true;
    if (prefetch_tidx_ == tidx) {
        if (prefetch_thread_.joinable()) prefetch_thread_.join();
        prefetch_tidx_ = -1;
        if (prefetch_payload_.ok && prefetch_payload_.tidx == tidx) {
            upload_payload_to_slot_(prefetch_payload_, slot);
            prefetch_payload_ = HostSlicePayload{};
            return true;
        }
        prefetch_payload_ = HostSlicePayload{};
    } else if (prefetch_tidx_ != -1) {
        // Cache miss / time jump: join and discard stale in-flight prefetch before synchronous read
        cancel_prefetch_();
    }
    HostSlicePayload payload;
    if (!load_slice_to_host_(tidx, ref.host_theta_bar(), payload)) return false;
    upload_payload_to_slot_(payload, slot);
    return true;
#else
    (void)tidx; (void)slot; (void)ref;
    return false;
#endif
}

bool LBCStreamer::update(double sim_time_s, const ReferenceState& ref, State& state) {
    if (!is_open()) return false;
    if (!has_z0_eff_) {
        auto h_lm   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);
        auto h_z0   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.z0_land);
        auto h_snow = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.snow_swe);
        const int nyt = cfg_.ny_tot();
        const int nxt = cfg_.nx_tot();
        h_z0_eff_ = HostView2D<Real>("lbc.z0_eff", nyt, nxt);
        for (int j = 0; j < nyt; ++j) {
            for (int i = 0; i < nxt; ++i) {
                double z0_eff = 0.0005;
                if (h_lm(j, i) > Real(0.5)) {
                    double z0_base = std::max(5.0e-4, static_cast<double>(h_z0(j, i)));
                    double f_sn = std::min(1.0, static_cast<double>(h_snow(0, j, i)) / 25.0);
                    double z0_sn = std::max(0.005, 0.55 * z0_base);
                    z0_eff = (1.0 - f_sn) * z0_base + f_sn * z0_sn;
                }
                h_z0_eff_(j, i) = static_cast<Real>(z0_eff);
            }
        }
        has_z0_eff_ = true;
    }
    const int nt = static_cast<int>(times_s_.size());
    int i0 = 0, i1 = 0;
    double alpha = 0.0;

    if (sim_time_s <= times_s_.front() || nt == 1) {
        i0 = i1 = 0;
        alpha = 0.0;
    } else if (sim_time_s >= times_s_.back()) {
        i0 = i1 = nt - 1;
        alpha = 0.0;
    } else {
        auto it = std::upper_bound(times_s_.begin(), times_s_.end(), sim_time_s);
        i1 = static_cast<int>(it - times_s_.begin());
        i0 = std::max(0, i1 - 1);
        double denom = std::max(1.0e-6, times_s_[i1] - times_s_[i0]);
        alpha = std::max(0.0, std::min(1.0, (sim_time_s - times_s_[i0]) / denom));
    }

    // O(1) device-handle swap when advancing past an LBC boundary (avoids re-reading i0 = old i1!)
    if (i0 != cached_idx_[0] && i0 == cached_idx_[1]) {
        std::swap(cached_idx_[0], cached_idx_[1]);
        std::swap(u_buf_[0], u_buf_[1]);
        std::swap(v_buf_[0], v_buf_[1]);
        std::swap(thp_buf_[0], thp_buf_[1]);
        std::swap(pip_buf_[0], pip_buf_[1]);
        std::swap(qv_buf_[0], qv_buf_[1]);
    } else if (i1 != i0 && i1 != cached_idx_[1] && i1 == cached_idx_[0]) {
        std::swap(cached_idx_[0], cached_idx_[1]);
        std::swap(u_buf_[0], u_buf_[1]);
        std::swap(v_buf_[0], v_buf_[1]);
        std::swap(thp_buf_[0], thp_buf_[1]);
        std::swap(pip_buf_[0], pip_buf_[1]);
        std::swap(qv_buf_[0], qv_buf_[1]);
    }

    if (!read_time_slice(i0, 0, ref)) return false;
    if (!read_time_slice(i1, 1, ref)) return false;

    // Asynchronously prefetch the next future slice (i1 + 1) off the main thread
    if (i1 + 1 < nt) {
        start_prefetch_(i1 + 1, ref.host_theta_bar());
    }

    const Real a1 = static_cast<Real>(alpha);
    const Real a0 = Real(1.0) - a1;

    state.lbc.u_tgt.linear_combine("lbc.u", u_buf_[0], u_buf_[1], a0, a1);
    state.lbc.v_tgt.linear_combine("lbc.v", v_buf_[0], v_buf_[1], a0, a1);
    state.lbc.w_tgt.set_constant(Real(0.0));
    state.lbc.theta_p_tgt.linear_combine("lbc.thp", thp_buf_[0], thp_buf_[1], a0, a1);
    state.lbc.pi_p_tgt.linear_combine("lbc.pip", pip_buf_[0], pip_buf_[1], a0, a1);
    state.lbc.qv_tgt.linear_combine("lbc.qv", qv_buf_[0], qv_buf_[1], a0, a1);

    state.lbc.active = true;
    return true;
}

// ============================================================================
// Surface / Upper-Air Observation CSV Loader (SWOB-ML, Buoys, Sondes)
// ============================================================================
bool load_obs_csv(const std::string& path,
                  const Grid& grid,
                  std::vector<da::Observation>& obs_out,
                  int* n_holdout_skipped) {
    std::ifstream in(path);
    if (!in.is_open()) {
        std::cerr << "[ECHO IO] Failed to open obs CSV: " << path << "\n";
        return false;
    }

    const double lx = grid.cfg.nx * grid.cfg.dx;
    const double ly = grid.cfg.ny * grid.cfg.dy;
    int holdout_cnt = 0;

    struct ParsedObs {
        std::string station;
        double lon = 0.0;
        da::Observation ob;
        bool rotated = false;
    };
    std::vector<ParsedObs> parsed;

    std::string line;
    bool first_line = true;
    while (std::getline(in, line)) {
        std::string s = trim_copy(line);
        if (s.empty() || s[0] == '#') continue;

        std::vector<std::string> cols;
        std::stringstream ss(s);
        std::string item;
        while (std::getline(ss, item, ',')) cols.push_back(trim_copy(item));

        if (first_line) {
            first_line = false;
            if (!cols.empty() && lower_copy(cols[0]).find("station") != std::string::npos) {
                continue;  // Skip CSV header
            }
        }
        if (cols.size() < 8) continue;

        // Check optional holdout column (col 8) for blind station verification
        if (cols.size() >= 9 && (cols[8] == "1" || lower_copy(cols[8]) == "true")) {
            ++holdout_cnt;
            continue;
        }

        int otype = 0;
        if (!parse_obs_type(cols[4], otype)) continue;

        try {
            double lat = std::stod(cols[1]);
            double lon = std::stod(cols[2]);
            double z_m = std::stod(cols[3]);
            double val = std::stod(cols[5]);
            double err = std::stod(cols[6]);
            double lmk = std::stod(cols[7]);

            double xc = 0.0, yc = 0.0;
            grid.proj.latlon_to_xy(lat, lon, xc, yc);
            double x_m = xc + 0.5 * lx;
            double y_m = yc + 0.5 * ly;

            if (x_m < 0.0 || x_m > lx || y_m < 0.0 || y_m > ly) continue;

            da::Observation ob;
            ob.x_m = static_cast<Real>(x_m);
            ob.y_m = static_cast<Real>(y_m);
            ob.z_m = static_cast<Real>(
                (otype == static_cast<int>(da::ObsType::Psfc)) ? std::max(-500.0, z_m)
                                                               : std::max(0.0, z_m));
            ob.value = static_cast<Real>(val);
            const double err_floor = (otype == static_cast<int>(da::ObsType::GPSRO)) ? 1.0e-7 : 1.0e-5;
            ob.error_std = static_cast<Real>(std::max(err_floor, err));
            ob.land_mask = static_cast<Real>(std::max(0.0, std::min(1.0, lmk)));
            ob.type = otype;
            if (cols.size() >= 10 && !cols[9].empty()) {
                try {
                    const double tv = std::stod(cols[9]);
                    if (std::isfinite(tv)) ob.time_s = static_cast<Real>(tv);
                } catch (...) {}
            }
            if (cols.size() >= 11 && !cols[10].empty()) {
                try {
                    const double qv = std::stod(cols[10]);
                    if (std::isfinite(qv)) ob.quality = static_cast<Real>(qv);
                } catch (...) {}
            }
            if (cols.size() >= 12 && !cols[11].empty()) {
                try {
                    const double av = std::stod(cols[11]);
                    if (std::isfinite(av)) ob.aux_param = static_cast<Real>(av);
                } catch (...) {}
            }
            const auto obt_enum = static_cast<da::ObsType>(otype);
            if (obt_enum == da::ObsType::IPW) {
                ob.source_class = static_cast<int>(da::ObsSourceClass::GpsIPW);
            } else if (da::is_abi_obs(obt_enum)) {
                ob.source_class = static_cast<int>(da::ObsSourceClass::GoesABI);
            } else if (da::is_gpsro_obs(obt_enum)) {
                ob.source_class = static_cast<int>(da::ObsSourceClass::GpsRO);
            } else if (da::is_mw_obs(obt_enum)) {
                const std::string sid_lo = lower_copy(cols[0]);
                if (sid_lo.rfind("gmi", 0) == 0 || sid_lo.rfind("gpm", 0) == 0) {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::MwConical);
                } else {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::MwSounder);
                }
            } else {
                const std::string sid_lo = lower_copy(cols[0]);
                if (sid_lo.rfind("amv", 0) == 0 || sid_lo.find("_amv") != std::string::npos) {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::GoesAMV);
                } else if (sid_lo.rfind("meso", 0) == 0 || sid_lo.rfind("okm", 0) == 0 ||
                           sid_lo.rfind("nysm", 0) == 0 || sid_lo.rfind("wtm", 0) == 0 ||
                           sid_lo.rfind("rwis", 0) == 0) {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::Mesonet);
                }
            }
            if (cols.size() >= 13 && !cols[12].empty()) {
                const std::string sc_lo = lower_copy(cols[12]);
                if (sc_lo == "amv" || sc_lo == "goes_amv" || sc_lo == "1") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::GoesAMV);
                } else if (sc_lo == "mesonet" || sc_lo == "meso" || sc_lo == "2") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::Mesonet);
                } else if (sc_lo == "ipw" || sc_lo == "gps_ipw" || sc_lo == "3") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::GpsIPW);
                } else if (sc_lo == "abi" || sc_lo == "goes_abi" || sc_lo == "4") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::GoesABI);
                } else if (sc_lo == "gpsro" || sc_lo == "gps_ro" || sc_lo == "5") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::GpsRO);
                } else if (sc_lo == "mw" || sc_lo == "mw_tb" || sc_lo == "6") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::MwSounder);
                } else if (sc_lo == "mw_conical" || sc_lo == "gmi" || sc_lo == "7") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::MwConical);
                }
            }
            parsed.push_back(ParsedObs{cols[0], lon, ob, false});
        } catch (...) {
            continue;
        }
    }

    // Rotate paired Earth-relative (U10m, V10m), (U3D, V3D), and (RadarU3D, RadarV3D) onto LCC grid axes in O(N)
    int unpaired_wind_skipped = 0;
    const int u10_t = static_cast<int>(da::ObsType::U10m);
    const int v10_t = static_cast<int>(da::ObsType::V10m);
    const int u3d_t = static_cast<int>(da::ObsType::U3D);
    const int v3d_t = static_cast<int>(da::ObsType::V3D);
    const int ru3d_t = static_cast<int>(da::ObsType::RadarU3D);
    const int rv3d_t = static_cast<int>(da::ObsType::RadarV3D);
    if (grid.cfg.enable_map_factors) {
        std::unordered_map<std::string, std::vector<size_t>> v_index;
        v_index.reserve(parsed.size() / 2 + 16);
        for (size_t b = 0; b < parsed.size(); ++b) {
            const int tb = parsed[b].ob.type;
            if (tb == v10_t || tb == v3d_t || tb == rv3d_t) {
                v_index[parsed[b].station].push_back(b);
            }
        }
        for (size_t a = 0; a < parsed.size(); ++a) {
            if (parsed[a].rotated) continue;
            const int ta = parsed[a].ob.type;
            if (ta != u10_t && ta != u3d_t && ta != ru3d_t) continue;
            const int match_t = (ta == u10_t) ? v10_t : (ta == u3d_t ? v3d_t : rv3d_t);
            auto it = v_index.find(parsed[a].station);
            if (it == v_index.end()) continue;
            for (size_t b : it->second) {
                if (b == a || parsed[b].rotated || parsed[b].ob.type != match_t) continue;
                if (std::abs(parsed[b].ob.z_m - parsed[a].ob.z_m) < 1.0e-2f &&
                    std::abs(parsed[b].ob.time_s - parsed[a].ob.time_s) < 1.0e-2f) {
                    Real ug = Real(0.0), vg = Real(0.0);
                    grid.proj.earth_to_grid_wind(parsed[a].ob.value, parsed[b].ob.value, parsed[a].lon, ug, vg);
                    parsed[a].ob.value = ug;
                    parsed[b].ob.value = vg;
                    parsed[a].rotated = true;
                    parsed[b].rotated = true;
                    break;
                }
            }
        }
    }
    for (const auto& p : parsed) {
        if (grid.cfg.enable_map_factors && !p.rotated) {
            int tp = p.ob.type;
            if (tp == u10_t || tp == v10_t || tp == u3d_t || tp == v3d_t || tp == ru3d_t || tp == rv3d_t) {
                ++unpaired_wind_skipped;
                continue;
            }
        }
        obs_out.push_back(p.ob);
    }
    if (unpaired_wind_skipped > 0) {
        std::cerr << "[ECHO IO] Warning: skipped " << unpaired_wind_skipped
                  << " unpaired Earth-relative wind obs in " << path
                  << " (cannot rotate single component onto LCC grid)\n";
    }

    if (n_holdout_skipped != nullptr) *n_holdout_skipped = holdout_cnt;
    return true;
}

// ============================================================================
// GOES AMV QC/Inflation/Thinning & High-Density Mesonet QC/Buddy-Thinning
// ============================================================================
std::vector<da::Observation> preprocess_and_qc_obs(const Grid& grid,
                                                   const ReferenceState& ref,
                                                   const State& state,
                                                   const std::vector<da::Observation>& raw_obs,
                                                   const ObsPreprocessConfig& pcfg,
                                                   ObsPreprocessStats* stats_out) {
    (void)ref;
    ObsPreprocessStats st{};
    if (stats_out != nullptr) *stats_out = st;
    if (raw_obs.empty()) return {};

    bool has_amv = false;
    bool has_meso = false;
    for (const auto& ob : raw_obs) {
        const auto sc = static_cast<da::ObsSourceClass>(ob.source_class);
        if (sc == da::ObsSourceClass::GoesAMV)  has_amv = true;
        if (sc == da::ObsSourceClass::Mesonet) has_meso = true;
    }
    if ((!has_amv || !pcfg.enable_amv_qc) && (!has_meso || !pcfg.enable_mesonet_qc)) {
        return raw_obs;
    }

    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const double dx = grid.cfg.dx;
    const double dy = grid.cfg.dy;
    const double lx = nx * dx;
    const double ly = ny * dy;

    std::vector<da::Observation> out;
    out.reserve(raw_obs.size());

    std::vector<da::Observation> amv_list;
    std::vector<da::Observation> meso_list;
    for (const auto& ob : raw_obs) {
        const auto sc = static_cast<da::ObsSourceClass>(ob.source_class);
        if (sc == da::ObsSourceClass::GoesAMV && pcfg.enable_amv_qc) {
            amv_list.push_back(ob);
        } else if (sc == da::ObsSourceClass::Mesonet && pcfg.enable_mesonet_qc) {
            meso_list.push_back(ob);
        } else {
            out.push_back(ob);
        }
    }

    // 1. GOES AMV QC: strict QI >= 80 + vertical-shear height-assignment error inflation + thinning
    if (!amv_list.empty()) {
        st.n_amv_in = static_cast<int>(amv_list.size());
        auto h_zs = grid.host_z_s();
        auto s_u0 = Kokkos::subview(state.u, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        auto s_v0 = Kokkos::subview(state.v, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        auto h_u0 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_u0);
        auto h_v0 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_v0);

        double sum_sig_in = 0.0;
        std::vector<da::Observation> amv_qc;
        amv_qc.reserve(amv_list.size());
        for (const auto& ob_in : amv_list) {
            sum_sig_in += static_cast<double>(ob_in.error_std);
            if (!std::isfinite(static_cast<double>(ob_in.value)) ||
                !std::isfinite(static_cast<double>(ob_in.quality)) ||
                static_cast<double>(ob_in.quality) < pcfg.amv_min_qi) {
                ++st.n_amv_qi_rej;
                continue;
            }
            const double ox = static_cast<double>(ob_in.x_m);
            const double oy = static_cast<double>(ob_in.y_m);
            if (ox < 0.0 || ox >= lx || oy < 0.0 || oy >= ly) {
                ++st.n_amv_qi_rej;
                continue;
            }
            const int ci = std::max(0, std::min(nx - 1, static_cast<int>(std::floor(ox / dx))));
            const int cj = (ny > 1) ? std::max(0, std::min(ny - 1, static_cast<int>(std::floor(oy / dy)))) : 0;
            const int gi = ng + ci;
            const int gj = ng + cj;
            const double z_msl = static_cast<double>(ob_in.z_m);

            // Compute local background vertical wind shear |du/dz| or |dv/dz| at AMV altitude
            int k0 = 0;
            for (int k = 0; k < nz - 1; ++k) {
                if (z_msl >= static_cast<double>(h_zs(k, gj, gi))) k0 = k;
            }
            const int km = std::max(0, k0 - 1);
            const int kp = std::min(nz - 1, k0 + 1);
            const double dz_sh = std::max(50.0, static_cast<double>(h_zs(kp, gj, gi) - h_zs(km, gj, gi)));
            double shear = 0.0;
            const auto tp = static_cast<da::ObsType>(ob_in.type);
            if (tp == da::ObsType::U3D) {
                const double u_lo = 0.5 * static_cast<double>(h_u0(km, gj, gi) + h_u0(km, gj, gi + 1));
                const double u_hi = 0.5 * static_cast<double>(h_u0(kp, gj, gi) + h_u0(kp, gj, gi + 1));
                shear = std::abs(u_hi - u_lo) / dz_sh;
            } else if (tp == da::ObsType::V3D) {
                const double v_lo = 0.5 * static_cast<double>(h_v0(km, gj, gi) + h_v0(km, gj + 1, gi));
                const double v_hi = 0.5 * static_cast<double>(h_v0(kp, gj, gi) + h_v0(kp, gj + 1, gi));
                shear = std::abs(v_hi - v_lo) / dz_sh;
            }

            // Height-assignment error inflation: sigma_eff = sqrt(sigma_0^2 + (scale * |du/dz| * sigma_z)^2)
            const double qi_val = std::max(pcfg.amv_min_qi, std::min(100.0, static_cast<double>(ob_in.quality)));
            const double qi_factor = 1.0 + 0.025 * std::max(0.0, 95.0 - qi_val);
            const double sig_z_base = (static_cast<double>(ob_in.aux_param) > 10.0)
                                          ? static_cast<double>(ob_in.aux_param)
                                          : std::max(50.0, pcfg.amv_height_err_m);
            const double sig_z = sig_z_base * qi_factor;
            const double sig_h = std::max(0.0, pcfg.amv_shear_inflate_scale) * shear * sig_z;
            const double sig0  = std::max(0.5, static_cast<double>(ob_in.error_std));
            const double sig_eff = std::hypot(sig0, sig_h);

            da::Observation ob_out = ob_in;
            ob_out.error_std = static_cast<Real>(sig_eff);
            amv_qc.push_back(ob_out);
        }
        st.amv_mean_sigma_in = sum_sig_in / static_cast<double>(st.n_amv_in);

        // Optional horizontal/vertical thinning (keeping highest-QI observation per type & bin)
        std::vector<da::Observation> amv_kept;
        if (pcfg.amv_thin_dist_m > 1.0 && !amv_qc.empty()) {
            const double inv_dh = 1.0 / pcfg.amv_thin_dist_m;
            const double inv_dz = 1.0 / std::max(100.0, pcfg.amv_thin_dz_m);
            struct BinKey {
                int type, bx, by, bz;
                bool operator==(const BinKey& o) const {
                    return type == o.type && bx == o.bx && by == o.by && bz == o.bz;
                }
            };
            struct BinHash {
                size_t operator()(const BinKey& k) const {
                    size_t h = static_cast<size_t>(k.type) * 73856093u;
                    h ^= static_cast<size_t>(k.bx) * 19349663u;
                    h ^= static_cast<size_t>(k.by) * 83492791u;
                    h ^= static_cast<size_t>(k.bz) * 2971215073u;
                    return h;
                }
            };
            std::unordered_map<BinKey, size_t, BinHash> best_in_bin;
            best_in_bin.reserve(amv_qc.size());
            for (size_t idx = 0; idx < amv_qc.size(); ++idx) {
                const auto& ob = amv_qc[idx];
                const BinKey key{
                    ob.type,
                    static_cast<int>(std::floor(static_cast<double>(ob.x_m) * inv_dh)),
                    static_cast<int>(std::floor(static_cast<double>(ob.y_m) * inv_dh)),
                    static_cast<int>(std::floor(static_cast<double>(ob.z_m) * inv_dz))};
                auto it = best_in_bin.find(key);
                if (it == best_in_bin.end()) {
                    best_in_bin.emplace(key, idx);
                } else {
                    const auto& prev = amv_qc[it->second];
                    if (ob.quality > prev.quality ||
                        (ob.quality == prev.quality && ob.error_std < prev.error_std)) {
                        it->second = idx;
                    }
                    ++st.n_amv_thinned;
                }
            }
            std::vector<size_t> kept_idx;
            kept_idx.reserve(best_in_bin.size());
            for (const auto& kv : best_in_bin) kept_idx.push_back(kv.second);
            std::sort(kept_idx.begin(), kept_idx.end());
            amv_kept.reserve(kept_idx.size());
            for (size_t idx : kept_idx) amv_kept.push_back(amv_qc[idx]);
        } else {
            amv_kept = std::move(amv_qc);
        }

        double sum_sig_out = 0.0;
        for (const auto& ob : amv_kept) {
            sum_sig_out += static_cast<double>(ob.error_std);
            out.push_back(ob);
        }
        st.n_amv_kept = static_cast<int>(amv_kept.size());
        if (st.n_amv_kept > 0) st.amv_mean_sigma_out = sum_sig_out / static_cast<double>(st.n_amv_kept);
    }

    // 2. High-Density Mesonet QC: exposure score + strict coastal land/water mask + 10-15 km buddy thinning
    if (!meso_list.empty()) {
        st.n_meso_in = static_cast<int>(meso_list.size());
        auto h_lm = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);

        std::vector<da::Observation> meso_valid;
        meso_valid.reserve(meso_list.size());
        for (const auto& ob : meso_list) {
            if (!std::isfinite(static_cast<double>(ob.value)) ||
                !std::isfinite(static_cast<double>(ob.quality)) ||
                static_cast<double>(ob.quality) < pcfg.mesonet_min_exposure) {
                ++st.n_meso_exp_rej;
                continue;
            }
            const double ox = static_cast<double>(ob.x_m);
            const double oy = static_cast<double>(ob.y_m);
            if (ox < 0.0 || ox >= lx || oy < 0.0 || oy >= ly) {
                ++st.n_meso_exp_rej;
                continue;
            }
            const int ci = std::max(0, std::min(nx - 1, static_cast<int>(std::floor(ox / dx))));
            const int cj = (ny > 1) ? std::max(0, std::min(ny - 1, static_cast<int>(std::floor(oy / dy)))) : 0;
            const double grid_lm = (static_cast<double>(h_lm(ng + cj, ng + ci)) > 0.5) ? 1.0 : 0.0;
            const double obs_lm  = (static_cast<double>(ob.land_mask) > 0.5) ? 1.0 : 0.0;
            if (pcfg.mesonet_strict_coast && std::abs(grid_lm - obs_lm) > 0.5) {
                ++st.n_meso_coast_rej;
                continue;
            }
            meso_valid.push_back(ob);
        }

        // Spatial buddy-check + 10-15 km thinning per (type, land_mask) bin
        if (pcfg.mesonet_thin_dist_m > 1.0 && !meso_valid.empty()) {
            const double inv_dh = 1.0 / pcfg.mesonet_thin_dist_m;
            struct MesoKey {
                int type, lm_bin, bx, by;
                bool operator==(const MesoKey& o) const {
                    return type == o.type && lm_bin == o.lm_bin && bx == o.bx && by == o.by;
                }
            };
            struct MesoHash {
                size_t operator()(const MesoKey& k) const {
                    size_t h = static_cast<size_t>(k.type) * 73856093u;
                    h ^= static_cast<size_t>(k.lm_bin) * 19349663u;
                    h ^= static_cast<size_t>(k.bx) * 83492791u;
                    h ^= static_cast<size_t>(k.by) * 2971215073u;
                    return h;
                }
            };
            std::unordered_map<MesoKey, std::vector<size_t>, MesoHash> clusters;
            clusters.reserve(meso_valid.size());
            std::vector<MesoKey> key_order;
            for (size_t idx = 0; idx < meso_valid.size(); ++idx) {
                const auto& ob = meso_valid[idx];
                const MesoKey key{
                    ob.type,
                    (static_cast<double>(ob.land_mask) > 0.5) ? 1 : 0,
                    static_cast<int>(std::floor(static_cast<double>(ob.x_m) * inv_dh)),
                    static_cast<int>(std::floor(static_cast<double>(ob.y_m) * inv_dh))};
                if (clusters.find(key) == clusters.end()) key_order.push_back(key);
                clusters[key].push_back(idx);
            }

            auto median_sorted = [](const std::vector<double>& v) -> double {
                const size_t n = v.size();
                return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
            };

            for (const auto& key : key_order) {
                const auto& members = clusters[key];
                if (members.size() == 1u) {
                    out.push_back(meso_valid[members[0]]);
                    ++st.n_meso_kept;
                    continue;
                }
                // Buddy check inside cluster: reject local exposure outliers via median + 3.5*MAD
                std::vector<double> vals;
                vals.reserve(members.size());
                for (size_t idx : members) vals.push_back(static_cast<double>(meso_valid[idx].value));
                std::sort(vals.begin(), vals.end());
                const double med = median_sorted(vals);
                std::vector<double> devs(vals.size());
                for (size_t q = 0; q < vals.size(); ++q) devs[q] = std::abs(vals[q] - med);
                std::sort(devs.begin(), devs.end());
                const double mad = 1.4826 * median_sorted(devs);

                // Pick highest-quality buddy-consistent representative (thinning cluster to 1 obs)
                size_t best_idx = members[0];
                bool found_clean = false;
                double best_score = -1.0e30;
                for (size_t idx : members) {
                    const auto& ob = meso_valid[idx];
                    const double s_bud = std::max(2.0 * static_cast<double>(ob.error_std), mad);
                    const double diff  = std::abs(static_cast<double>(ob.value) - med);
                    if (members.size() >= 3u && diff > 3.5 * s_bud) {
                        ++st.n_meso_buddy_rej;
                        continue;
                    }
                    const double score = static_cast<double>(ob.quality) - 0.1 * (diff / std::max(1.0e-5, s_bud));
                    if (!found_clean || score > best_score) {
                        found_clean = true;
                        best_score = score;
                        best_idx = idx;
                    }
                }
                if (found_clean) {
                    out.push_back(meso_valid[best_idx]);
                    ++st.n_meso_kept;
                    const int n_clean = static_cast<int>(members.size()) -
                                        (st.n_meso_buddy_rej > 0 ? 0 : 0);
                    (void)n_clean;
                }
            }
            st.n_meso_thinned = std::max(0, static_cast<int>(meso_valid.size()) - st.n_meso_kept - st.n_meso_buddy_rej);
        } else {
            for (const auto& ob : meso_valid) {
                out.push_back(ob);
                ++st.n_meso_kept;
            }
        }
    }

    if (stats_out != nullptr) *stats_out = st;
    return out;
}

// ============================================================================
// GPU-Native Spatial-Tiled Mean-OI (Surface + AMDAR/RAOB) + Top-Down Balance
// ============================================================================
namespace {

struct RawObsOI {
    float x_m, y_m, z_m, value, land_mask;
    int type;
};

struct EvalObsOI {
    int i0, j0, vidx;
    int status;     // 0=skip, -1=QC_rej, 1=valid_sfc, 2=valid_ua
    float h_m, lm, z_msl, innov;
    float dt_stat;  // dT [K] for T2m / T3D RMS log
};

struct SfcItemOI {
    int i0, j0, vidx;
    float h_m, lm, innov;
};

struct UaItemOI {
    int i0, j0, vidx;
    float z_msl, innov;
};

ECHO_INLINE float oi_compute_zpbl_eff(int nz, int ne, int gj, int gi, float inv_ne_f,
                                      const Grid::MetricView& z_s,
                                      const Grid::MetricView& z_w,
                                      const ReferenceState::RefView& th_bar,
                                      const View4D<Real>& thp) {
    const float z_sfc = static_cast<float>(z_w(0, gj, gi));
    const float z0_a  = static_cast<float>(z_s(0, gj, gi)) - z_sfc;
    float thp0_m = 0.0f;
    for (int e = 0; e < ne; ++e) thp0_m += static_cast<float>(thp(e, 0, gj, gi));
    const float th0 = static_cast<float>(th_bar(0, gj, gi)) + thp0_m * inv_ne_f;
    int k_top = Kokkos::min(nz - 1, 1);
    for (int k = 1; k < nz; ++k) {
        k_top = k;
        if (static_cast<float>(z_s(k, gj, gi)) - z_sfc >= 400.0f) break;
    }
    float thpt_m = 0.0f;
    for (int e = 0; e < ne; ++e) thpt_m += static_cast<float>(thp(e, k_top, gj, gi));
    const float dz_inv = Kokkos::max(50.0f, (static_cast<float>(z_s(k_top, gj, gi)) - z_sfc) - z0_a);
    const float dth_dz = ((static_cast<float>(th_bar(k_top, gj, gi)) + thpt_m * inv_ne_f) - th0) / dz_inv;
    const float s_frac = Kokkos::max(0.0f, Kokkos::min(1.0f, (dth_dz - 0.002f) / 0.004f));
    return 800.0f * (1.0f - s_frac) + 250.0f * s_frac;
}

ECHO_INLINE float oi_most_wind_scale(int gj, int gi, float z_agl,
                                     const View2D<Real>& lm,
                                     const View2D<Real>& z0l,
                                     float inv_u10_fac = 0.0f) {
    if (z_agl >= 150.0f) return 1.0f;
    float sc = 1.0f;
    if (inv_u10_fac >= 1.0f) {
        // Exact reciprocal of step_surface's effective u10_fac (spd_k0 / spd10), clamped [1.0, 2.2]
        sc = Kokkos::max(1.0f, Kokkos::min(2.2f, inv_u10_fac));
    } else if (z_agl > 10.5f) {
        const float z0_e = (lm(gj, gi) > Real(0.5))
                               ? Kokkos::max(0.005f, Kokkos::min(1.5f, static_cast<float>(z0l(gj, gi))))
                               : 0.0005f;
        const float z_ref = Kokkos::min(z_agl, 60.0f);
        const float ratio = Kokkos::log(Kokkos::max(2.0f * z0_e, z_ref) / z0_e) /
                            Kokkos::max(0.5f, Kokkos::log(Kokkos::max(2.0f * z0_e, 10.0f) / z0_e));
        sc = Kokkos::max(1.0f, Kokkos::min(2.2f, ratio));
    }
    const float blend = Kokkos::max(0.0f, Kokkos::min(1.0f, (150.0f - z_agl) / 90.0f));
    return 1.0f + blend * (sc - 1.0f);
}

ECHO_INLINE double oi_eval_mean_thv(int ne, double inv_ne_d, int k, int gj, int gi,
                                    const ReferenceState::RefView& th_bar,
                                    const View4D<Real>& thp,
                                    const View4D<Real>& qv) {
    double thp_m = 0.0, qv_m = 0.0;
    for (int e = 0; e < ne; ++e) {
        thp_m += static_cast<double>(thp(e, k, gj, gi));
        qv_m  += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
    }
    thp_m *= inv_ne_d;
    qv_m  *= inv_ne_d;
    const double th_tot = static_cast<double>(th_bar(k, gj, gi)) + thp_m;
    return Kokkos::max(150.0, th_tot * (1.0 + double(phys::rv_rd_m1) * qv_m));
}

ECHO_INLINE float oi_gather_ua_cell(int v, int k, int j, int i, int ng,
                                    int ntx, int nty, int tcx, int tcy,
                                    float dx_f, float dy_f, float r_cut2, float dz_cut,
                                    float inv_lh2, float inv_lz2, float z_sponge_cap,
                                    float weight_ua, float max_inc_v,
                                    const Grid::MetricView& z_s,
                                    const View1D<int>& d_off,
                                    const View1D<UaItemOI>& d_items) {
    const float z_cell = static_cast<float>(z_s(k, j + ng, i + ng));
    if (z_cell > z_sponge_cap) return 0.0f;
    const int tx0 = i / tcx;
    const int ty0 = j / tcy;
    const int tx_lo = Kokkos::max(0, tx0 - 1);
    const int tx_hi = Kokkos::min(ntx - 1, tx0 + 1);
    const int ty_lo = Kokkos::max(0, ty0 - 1);
    const int ty_hi = Kokkos::min(nty - 1, ty0 + 1);
    const int v_base = v * nty * ntx;

    float num = 0.0f, den = 0.0f, wmax = 0.0f;
    for (int ty = ty_lo; ty <= ty_hi; ++ty) {
        const int row_t = v_base + ty * ntx;
        for (int tx = tx_lo; tx <= tx_hi; ++tx) {
            const int b = row_t + tx;
            const int beg = d_off(b);
            const int end = d_off(b + 1);
            for (int m = beg; m < end; ++m) {
                const UaItemOI it = d_items(m);
                const float dz_m = z_cell - it.z_msl;
                if (Kokkos::abs(dz_m) > dz_cut) continue;
                const float dx_m = static_cast<float>(i - it.i0) * dx_f;
                const float dy_m = static_cast<float>(j - it.j0) * dy_f;
                const float r2 = dx_m * dx_m + dy_m * dy_m;
                if (r2 > r_cut2) continue;
                const float arg = r2 * inv_lh2 + (dz_m * dz_m) * inv_lz2;
                if (arg > 12.0f) continue;
                const float w = Kokkos::exp(-arg);
                num += w * it.innov;
                den += w;
                if (w > wmax) wmax = w;
            }
        }
    }
    if (den <= 1.0e-6f) return 0.0f;
    const float inc = weight_ua * wmax * (num / den);
    return Kokkos::max(-max_inc_v, Kokkos::min(max_inc_v, inc));
}

void oi_eval_innovations_gpu(int n_obs, const Grid& grid, const ReferenceState& ref,
                             const State& state, float z_sponge_cap,
                             const View1D<RawObsOI>& d_raw,
                             const View1D<EvalObsOI>& d_eval) {
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const float inv_ne_f = 1.0f / static_cast<float>(std::max(1, ne));
    const double dx = grid.cfg.dx;
    const double dy = grid.cfg.dy;

    auto topo  = grid.h_topo;
    auto lm    = state.sfc.land_mask;
    auto z_s   = grid.z_s;
    auto thbar = ref.theta_bar;
    auto pibar = ref.pi_bar;
    auto t2m   = state.sfc.t2m;
    auto q2m   = state.sfc.q2m;
    auto u10m  = state.sfc.u10m;
    auto v10m  = state.sfc.v10m;
    auto thp   = state.theta_p;
    auto pip   = state.pi_p;
    auto qv    = state.qv;
    auto u     = state.u;
    auto v     = state.v;

    Kokkos::parallel_for(
        "oi.eval_innov",
        Kokkos::RangePolicy<ExecSpace>(0, n_obs),
        KOKKOS_LAMBDA(int m) {
            const RawObsOI o = d_raw(m);
            EvalObsOI ev{0, 0, 0, 0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const int i0 = static_cast<int>(Kokkos::floor(static_cast<double>(o.x_m) / dx));
            const int j0 = static_cast<int>(Kokkos::floor(static_cast<double>(o.y_m) / dy));
            if (i0 < 0 || i0 >= nx || j0 < 0 || j0 >= ny) {
                d_eval(m) = ev;
                return;
            }
            const int gj = j0 + ng;
            const int gi = i0 + ng;
            const float hm = static_cast<float>(topo(gj, gi));
            const auto tp = static_cast<da::ObsType>(o.type);

            if (tp == da::ObsType::T2m || tp == da::ObsType::Q2m ||
                tp == da::ObsType::U10m || tp == da::ObsType::V10m) {
                int i_s = i0, j_s = j0;
                const float o_lm = o.land_mask;
                if (Kokkos::abs(static_cast<float>(lm(gj, gi)) - o_lm) > 0.5f) {
                    int best_d2 = 999;
                    bool found = false;
                    for (int dj = -2; dj <= 2; ++dj) {
                        const int jj = j0 + dj;
                        if (jj < 0 || jj >= ny) continue;
                        for (int di = -2; di <= 2; ++di) {
                            const int ii = i0 + di;
                            if (ii < 0 || ii >= nx) continue;
                            if (Kokkos::abs(static_cast<float>(lm(jj + ng, ii + ng)) - o_lm) <= 0.5f) {
                                const int d2 = di * di + dj * dj;
                                if (d2 < best_d2) {
                                    best_d2 = d2;
                                    i_s = ii;
                                    j_s = jj;
                                    found = true;
                                }
                            }
                        }
                    }
                    if (!found) {
                        ev.status = -1;
                        d_eval(m) = ev;
                        return;
                    }
                }
                const int gj_s = j_s + ng;
                const int gi_s = i_s + ng;
                const float hm_s = static_cast<float>(topo(gj_s, gi_s));
                float bg = 0.0f, max_d = 0.0f;
                int vidx = 0;
                if (tp == da::ObsType::T2m) {
                    for (int e = 0; e < ne; ++e) bg += static_cast<float>(t2m(e, gj_s, gi_s));
                    bg *= inv_ne_f; max_d = 8.0f; vidx = 0;
                } else if (tp == da::ObsType::Q2m) {
                    for (int e = 0; e < ne; ++e) bg += static_cast<float>(q2m(e, gj_s, gi_s));
                    bg *= inv_ne_f; max_d = 0.004f; vidx = 1;
                } else if (tp == da::ObsType::U10m) {
                    for (int e = 0; e < ne; ++e) bg += static_cast<float>(u10m(e, gj_s, gi_s));
                    bg *= inv_ne_f; max_d = 12.0f; vidx = 2;
                } else {
                    for (int e = 0; e < ne; ++e) bg += static_cast<float>(v10m(e, gj_s, gi_s));
                    bg *= inv_ne_f; max_d = 12.0f; vidx = 3;
                }
                const float d = o.value - bg;
                if (!Kokkos::isfinite(d) || Kokkos::abs(d) > max_d) {
                    ev.status = -1;
                    d_eval(m) = ev;
                    return;
                }
                ev.i0 = i_s; ev.j0 = j_s; ev.vidx = vidx; ev.status = 1;
                ev.h_m = hm_s; ev.lm = o_lm; ev.innov = d;
                ev.dt_stat = (vidx == 0) ? d : 0.0f;
                d_eval(m) = ev;
            } else if (tp == da::ObsType::T3D || tp == da::ObsType::Theta3D ||
                       tp == da::ObsType::Qv3D || tp == da::ObsType::U3D || tp == da::ObsType::V3D) {
                const float z_msl = o.z_m;
                if (!Kokkos::isfinite(z_msl) || z_msl < hm - 100.0f || z_msl > z_sponge_cap) {
                    d_eval(m) = ev;
                    return;
                }
                int best_k = 0;
                float best_dz = 1.0e9f;
                for (int k = 0; k < nz; ++k) {
                    const float dz = Kokkos::abs(static_cast<float>(z_s(k, gj, gi)) - z_msl);
                    if (dz < best_dz) { best_dz = dz; best_k = k; }
                }
                if (best_dz > 1500.0f) {
                    d_eval(m) = ev;
                    return;
                }
                float pip_m = 0.0f;
                for (int e = 0; e < ne; ++e) pip_m += static_cast<float>(pip(e, best_k, gj, gi));
                pip_m *= inv_ne_f;
                const float pi_bg = Kokkos::max(0.05f, static_cast<float>(pibar(best_k, gj, gi)) + pip_m);
                float d = 0.0f, max_d = 0.0f, dt_st = 0.0f;
                int vidx = 0;
                if (tp == da::ObsType::T3D) {
                    float thp_m = 0.0f;
                    for (int e = 0; e < ne; ++e) thp_m += static_cast<float>(thp(e, best_k, gj, gi));
                    thp_m *= inv_ne_f;
                    const float T_bg = (static_cast<float>(thbar(best_k, gj, gi)) + thp_m) * pi_bg;
                    const float dT = o.value - T_bg;
                    if (!Kokkos::isfinite(dT) || Kokkos::abs(dT) > 8.0f) {
                        ev.status = -1;
                        d_eval(m) = ev;
                        return;
                    }
                    d = dT / pi_bg; max_d = 100.0f; vidx = 0; dt_st = dT;
                } else if (tp == da::ObsType::Theta3D) {
                    float thp_m = 0.0f;
                    for (int e = 0; e < ne; ++e) thp_m += static_cast<float>(thp(e, best_k, gj, gi));
                    thp_m *= inv_ne_f;
                    const float th_bg = static_cast<float>(thbar(best_k, gj, gi)) + thp_m;
                    d = o.value - th_bg; max_d = 10.0f; vidx = 0;
                } else if (tp == da::ObsType::Qv3D) {
                    float qv_m = 0.0f;
                    for (int e = 0; e < ne; ++e) qv_m += static_cast<float>(qv(e, best_k, gj, gi));
                    qv_m *= inv_ne_f;
                    d = o.value - qv_m; max_d = 0.004f; vidx = 1;
                } else if (tp == da::ObsType::U3D) {
                    float u_bg = 0.0f;
                    for (int e = 0; e < ne; ++e) {
                        u_bg += 0.5f * static_cast<float>(u(e, best_k, gj, gi) + u(e, best_k, gj, gi + 1));
                    }
                    u_bg *= inv_ne_f;
                    d = o.value - u_bg; max_d = 12.0f; vidx = 2;
                } else {
                    float v_bg = 0.0f;
                    for (int e = 0; e < ne; ++e) {
                        v_bg += 0.5f * static_cast<float>(v(e, best_k, gj, gi) + v(e, best_k, gj + 1, gi));
                    }
                    v_bg *= inv_ne_f;
                    d = o.value - v_bg; max_d = 12.0f; vidx = 3;
                }
                if (!Kokkos::isfinite(d) || Kokkos::abs(d) > max_d) {
                    ev.status = -1;
                    d_eval(m) = ev;
                    return;
                }
                ev.i0 = i0; ev.j0 = j0; ev.vidx = vidx; ev.status = 2;
                ev.h_m = hm; ev.z_msl = z_msl; ev.innov = d; ev.dt_stat = dt_st;
                d_eval(m) = ev;
            } else {
                d_eval(m) = ev;
            }
        });
}

void oi_sfc_barnes_gather_gpu(int ny, int nx, int ng,
                              int ntx, int nty, int tcx, int tcy,
                              float dx_f, float dy_f, float r_cut2,
                              float inv_lh2, float inv_dh2, float wgt_pass,
                              bool add_to_existing,
                              const View2D<Real>& topo,
                              const View2D<Real>& lm,
                              const View1D<int>& d_off,
                              const View1D<SfcItemOI>& d_items,
                              const View3D<float>& d_inc) {
    Kokkos::parallel_for(
        add_to_existing ? "oi.sfc_pass2" : "oi.sfc_pass1",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny, nx}),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = j + ng;
            const int gi = i + ng;
            const float lm_c = static_cast<float>(lm(gj, gi));
            const float h_c  = static_cast<float>(topo(gj, gi));
            const int tx0 = i / tcx;
            const int ty0 = j / tcy;
            const int tx_lo = Kokkos::max(0, tx0 - 1);
            const int tx_hi = Kokkos::min(ntx - 1, tx0 + 1);
            const int ty_lo = Kokkos::max(0, ty0 - 1);
            const int ty_hi = Kokkos::min(nty - 1, ty0 + 1);
            const float max_inc[4] = {6.0f, 0.003f, 10.0f, 10.0f};

            for (int v = 0; v < 4; ++v) {
                const int v_base = v * nty * ntx;
                float num = 0.0f, den = 0.0f, wmax = 0.0f;
                for (int ty = ty_lo; ty <= ty_hi; ++ty) {
                    const int row_t = v_base + ty * ntx;
                    for (int tx = tx_lo; tx <= tx_hi; ++tx) {
                        const int b = row_t + tx;
                        const int beg = d_off(b);
                        const int end = d_off(b + 1);
                        for (int m = beg; m < end; ++m) {
                            const SfcItemOI it = d_items(m);
                            const float dx_m = static_cast<float>(i - it.i0) * dx_f;
                            const float dy_m = static_cast<float>(j - it.j0) * dy_f;
                            const float r2 = dx_m * dx_m + dy_m * dy_m;
                            if (r2 > r_cut2) continue;
                            if (Kokkos::abs(lm_c - it.lm) > 0.5f) continue;
                            const float dh = h_c - it.h_m;
                            const float arg = r2 * inv_lh2 + (dh * dh) * inv_dh2;
                            if (arg > 12.0f) continue;
                            const float w = Kokkos::exp(-arg);
                            num += w * it.innov;
                            den += w;
                            if (w > wmax) wmax = w;
                        }
                    }
                }
                const float mx = max_inc[v];
                if (den > 1.0e-6f) {
                    const float inc = wgt_pass * wmax * (num / den);
                    const float tot = add_to_existing ? (d_inc(v, j, i) + inc) : inc;
                    d_inc(v, j, i) = Kokkos::max(-mx, Kokkos::min(mx, tot));
                } else if (!add_to_existing) {
                    d_inc(v, j, i) = 0.0f;
                }
            }
        });
}

void oi_sfc_compute_residual_gpu(int n_sfc, const View3D<float>& d_inc,
                                 const View1D<SfcItemOI>& d_items) {
    Kokkos::parallel_for(
        "oi.sfc_residual",
        Kokkos::RangePolicy<ExecSpace>(0, n_sfc),
        KOKKOS_LAMBDA(int m) {
            SfcItemOI it = d_items(m);
            it.innov -= d_inc(it.vidx, it.j0, it.i0);
            d_items(m) = it;
        });
}

void oi_sfc_apply_scalars_and_hydrostatic_gpu(const Grid& grid, const ReferenceState& ref,
                                              const View3D<float>& d_inc, State& state) {
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const float inv_ne_f = 1.0f / static_cast<float>(std::max(1, ne));
    const double inv_ne_d = 1.0 / static_cast<double>(std::max(1, ne));
    const double g_cp_d = double(phys::g) / double(phys::cp);
    const double p0_d = double(phys::p0);
    const double cp_rd_d = double(phys::cp) / double(phys::Rd);

    auto z_s   = grid.z_s;
    auto z_w   = grid.z_w;
    auto thbar = ref.theta_bar;
    auto pibar = ref.pi_bar;
    auto lm    = state.sfc.land_mask;
    auto snow  = state.sfc.snow_swe;
    auto t2m   = state.sfc.t2m;
    auto q2m   = state.sfc.q2m;
    auto u10m  = state.sfc.u10m;
    auto v10m  = state.sfc.v10m;
    auto tskin = state.sfc.t_skin;
    auto tsoil = state.sfc.t_soil;
    auto thp   = state.theta_p;
    auto pip   = state.pi_p;
    auto qv    = state.qv;

    Kokkos::parallel_for(
        "oi.sfc_apply_scalars",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny, nx}),
        KOKKOS_LAMBDA(int j, int i) {
            const float dT = d_inc(0, j, i);
            const float dQ = d_inc(1, j, i);
            const float dU = d_inc(2, j, i);
            const float dV = d_inc(3, j, i);
            if (Kokkos::abs(dT) < 1e-7f && Kokkos::abs(dQ) < 1e-9f &&
                Kokkos::abs(dU) < 1e-7f && Kokkos::abs(dV) < 1e-7f) {
                return;
            }
            const int gj = j + ng;
            const int gi = i + ng;
            const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), lm(gj, gi)));
            const bool has_land_tile = (f_land > Real(0.01));
            for (int e = 0; e < ne; ++e) {
                if (dT != 0.0f) {
                    t2m(e, gj, gi) += static_cast<Real>(dT);
                    if (has_land_tile) {
                        const Real t_soil_cap = (snow(e, gj, gi) > Real(5.0)) ? Real(phys::T0) : Real(340.0);
                        const Real t_skin_cap = (f_land > Real(0.99)) ? t_soil_cap : Real(340.0);
                        // Scale composite tskin by f_land so surface_column.hpp's 1/f_land inversion
                        // recovers exact +0.8*dT on the land sub-tile without coastal amplification
                        tskin(e, gj, gi) = Kokkos::max(
                            Real(200.0), Kokkos::min(t_skin_cap, tskin(e, gj, gi) + f_land * static_cast<Real>(0.8f * dT)));
                        tsoil(e, 0, gj, gi) = Kokkos::max(
                            Real(200.0), Kokkos::min(t_soil_cap, tsoil(e, 0, gj, gi) + static_cast<Real>(0.8f * dT)));
                    }
                }
                if (dQ != 0.0f) {
                    q2m(e, gj, gi) = Kokkos::max(Real(0.0), q2m(e, gj, gi) + static_cast<Real>(dQ));
                }
                if (dU != 0.0f) u10m(e, gj, gi) += static_cast<Real>(dU);
                if (dV != 0.0f) v10m(e, gj, gi) += static_cast<Real>(dV);
            }

            if (dT == 0.0f && dQ == 0.0f) return;

            const float z_sfc = static_cast<float>(z_w(0, gj, gi));
            const float z_pbl = oi_compute_zpbl_eff(nz, ne, gj, gi, inv_ne_f, z_s, z_w, thbar, thp);
            const float inv_z2 = 1.0f / (z_pbl * z_pbl);
            const float z_cut  = 3.0f * z_pbl;

            int k_hi = -1;
            for (int k = 0; k < nz; ++k) {
                const float z_agl = Kokkos::max(0.0f, static_cast<float>(z_s(k, gj, gi)) - z_sfc);
                if (z_agl > z_cut) break;
                k_hi = k;
            }
            if (k_hi < 0) return;

            // Top-down incremental hydrostatic pi_p rebalance in registers (0 Pa above k_hi+1, 100% spread-preserving)
            const int k_top = Kokkos::min(nz - 1, k_hi + 1);
            double thv_old_above = oi_eval_mean_thv(ne, inv_ne_d, k_top, gj, gi, thbar, thp, qv);
            if (k_top <= k_hi) {
                const float z_agl = Kokkos::max(0.0f, static_cast<float>(z_s(k_top, gj, gi)) - z_sfc);
                const float wz = Kokkos::exp(-(z_agl * z_agl) * inv_z2);
                const float pi_k = Kokkos::max(0.2f, static_cast<float>(pibar(k_top, gj, gi)));
                const Real dth = static_cast<Real>(wz * (dT / pi_k));
                const Real dqv = static_cast<Real>(wz * dQ);
                for (int e = 0; e < ne; ++e) {
                    if (dT != 0.0f) thp(e, k_top, gj, gi) += dth;
                    if (dQ != 0.0f) {
                        const Real q_old = qv(e, k_top, gj, gi);
                        Real q_new = Kokkos::max(Real(0.0), q_old + dqv);
                        if (dqv > Real(0.0)) {
                            const double pi_a = Kokkos::max(0.2, static_cast<double>(pibar(k_top, gj, gi)) +
                                                                 static_cast<double>(pip(e, k_top, gj, gi)));
                            const double T_k  = (static_cast<double>(thbar(k_top, gj, gi)) +
                                                 static_cast<double>(thp(e, k_top, gj, gi))) * pi_a;
                            const double p_pa = p0_d * Kokkos::pow(pi_a, cp_rd_d);
                            const Real q_lim  = Kokkos::max(q_old, static_cast<Real>(0.94 * calc_qsat_eff_dev(T_k, p_pa)));
                            if (q_new > q_lim) q_new = q_lim;
                        }
                        qv(e, k_top, gj, gi) = q_new;
                    }
                }
            }
            double thv_new_above = (k_top <= k_hi)
                                       ? oi_eval_mean_thv(ne, inv_ne_d, k_top, gj, gi, thbar, thp, qv)
                                       : thv_old_above;
            double z_above = static_cast<double>(z_s(k_top, gj, gi));
            double dpi = 0.0;

            for (int k = k_top - 1; k >= 0; --k) {
                const double thv_old_k = oi_eval_mean_thv(ne, inv_ne_d, k, gj, gi, thbar, thp, qv);
                const float z_agl = Kokkos::max(0.0f, static_cast<float>(z_s(k, gj, gi)) - z_sfc);
                const float wz = Kokkos::exp(-(z_agl * z_agl) * inv_z2);
                const float pi_k = Kokkos::max(0.2f, static_cast<float>(pibar(k, gj, gi)));
                const Real dth = static_cast<Real>(wz * (dT / pi_k));
                const Real dqv = static_cast<Real>(wz * dQ);
                for (int e = 0; e < ne; ++e) {
                    if (dT != 0.0f) thp(e, k, gj, gi) += dth;
                    if (dQ != 0.0f) {
                        const Real q_old = qv(e, k, gj, gi);
                        Real q_new = Kokkos::max(Real(0.0), q_old + dqv);
                        if (dqv > Real(0.0)) {
                            const double pi_a = Kokkos::max(0.2, static_cast<double>(pibar(k, gj, gi)) +
                                                                 static_cast<double>(pip(e, k, gj, gi)));
                            const double T_k  = (static_cast<double>(thbar(k, gj, gi)) +
                                                 static_cast<double>(thp(e, k, gj, gi))) * pi_a;
                            const double p_pa = p0_d * Kokkos::pow(pi_a, cp_rd_d);
                            const Real q_lim  = Kokkos::max(q_old, static_cast<Real>(0.94 * calc_qsat_eff_dev(T_k, p_pa)));
                            if (q_new > q_lim) q_new = q_lim;
                        }
                        qv(e, k, gj, gi) = q_new;
                    }
                }
                const double thv_new_k = oi_eval_mean_thv(ne, inv_ne_d, k, gj, gi, thbar, thp, qv);
                const double z_k = static_cast<double>(z_s(k, gj, gi));
                const double dz_m = z_above - z_k;
                const double thv_old_m = 0.5 * (thv_old_k + thv_old_above);
                const double thv_new_m = 0.5 * (thv_new_k + thv_new_above);
                dpi -= g_cp_d * (1.0 / thv_old_m - 1.0 / thv_new_m) * dz_m;
                const Real dpi_r = static_cast<Real>(dpi);
                for (int e = 0; e < ne; ++e) {
                    pip(e, k, gj, gi) += dpi_r;
                }
                thv_old_above = thv_old_k;
                thv_new_above = thv_new_k;
                z_above = z_k;
            }
        });
}

void oi_sfc_apply_uv_gpu(const Grid& grid, const ReferenceState& ref,
                         const View3D<float>& d_inc, State& state) {
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const float inv_ne_f = 1.0f / static_cast<float>(std::max(1, ne));

    auto z_s   = grid.z_s;
    auto z_w   = grid.z_w;
    auto thbar = ref.theta_bar;
    auto thp   = state.theta_p;
    auto lm    = state.sfc.land_mask;
    auto z0l   = state.sfc.z0_land;
    auto u     = state.u;
    auto v     = state.v;

    Kokkos::parallel_for(
        "oi.sfc_apply_u",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny, nx + 1}),
        KOKKOS_LAMBDA(int j, int i) {
            const int il = Kokkos::max(0, i - 1);
            const int ir = Kokkos::min(nx - 1, i);
            const float dU = 0.5f * (d_inc(2, j, il) + d_inc(2, j, ir));
            if (Kokkos::abs(dU) < 1e-7f) return;
            const int gj = j + ng;
            const int gi = i + ng;
            const int gic = Kokkos::min(ng + nx - 1, Kokkos::max(ng, gi));
            const float z_sfc = static_cast<float>(z_w(0, gj, gic));
            const float z_pbl = oi_compute_zpbl_eff(nz, ne, gj, gic, inv_ne_f, z_s, z_w, thbar, thp);
            const float inv_z2 = 1.0f / (z_pbl * z_pbl);
            const float z_cut  = 3.0f * z_pbl;
            for (int k = 0; k < nz; ++k) {
                const float z_agl = Kokkos::max(0.0f, static_cast<float>(z_s(k, gj, gic)) - z_sfc);
                if (z_agl > z_cut) break;
                const float sc = oi_most_wind_scale(gj, gic, z_agl, lm, z0l);
                const Real du_k = static_cast<Real>(Kokkos::exp(-(z_agl * z_agl) * inv_z2) * sc * dU);
                for (int e = 0; e < ne; ++e) u(e, k, gj, gi) += du_k;
            }
        });

    Kokkos::parallel_for(
        "oi.sfc_apply_v",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny + 1, nx}),
        KOKKOS_LAMBDA(int j, int i) {
            const int jb = Kokkos::max(0, j - 1);
            const int jt = Kokkos::min(ny - 1, j);
            const float dV = 0.5f * (d_inc(3, jb, i) + d_inc(3, jt, i));
            if (Kokkos::abs(dV) < 1e-7f) return;
            const int gj = j + ng;
            const int gjc = Kokkos::min(ng + ny - 1, Kokkos::max(ng, gj));
            const int gi = i + ng;
            const float z_sfc = static_cast<float>(z_w(0, gjc, gi));
            const float z_pbl = oi_compute_zpbl_eff(nz, ne, gjc, gi, inv_ne_f, z_s, z_w, thbar, thp);
            const float inv_z2 = 1.0f / (z_pbl * z_pbl);
            const float z_cut  = 3.0f * z_pbl;
            for (int k = 0; k < nz; ++k) {
                const float z_agl = Kokkos::max(0.0f, static_cast<float>(z_s(k, gjc, gi)) - z_sfc);
                if (z_agl > z_cut) break;
                const float sc = oi_most_wind_scale(gjc, gi, z_agl, lm, z0l);
                const Real dv_k = static_cast<Real>(Kokkos::exp(-(z_agl * z_agl) * inv_z2) * sc * dV);
                for (int e = 0; e < ne; ++e) v(e, k, gj, gi) += dv_k;
            }
        });
}

void oi_ua_apply_scalars_and_hydrostatic_gpu(const Grid& grid, const ReferenceState& ref,
                                             int ntx, int nty, int tcx, int tcy,
                                             float r_cut2, float dz_cut,
                                             float inv_lh2, float inv_lz2,
                                             float z_sponge_cap, float weight_ua,
                                             const View1D<int>& d_off,
                                             const View1D<UaItemOI>& d_items,
                                             State& state) {
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const float dx_f = static_cast<float>(grid.cfg.dx);
    const float dy_f = static_cast<float>(grid.cfg.dy);
    const double inv_ne_d = 1.0 / static_cast<double>(std::max(1, ne));
    const double g_cp_d = double(phys::g) / double(phys::cp);
    const double p0_d = double(phys::p0);
    const double cp_rd_d = double(phys::cp) / double(phys::Rd);

    auto z_s   = grid.z_s;
    auto thbar = ref.theta_bar;
    auto pibar = ref.pi_bar;
    auto thp   = state.theta_p;
    auto pip   = state.pi_p;
    auto qv    = state.qv;

    Kokkos::parallel_for(
        "oi.ua_apply_scalars",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny, nx}),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = j + ng;
            const int gi = i + ng;
            double dpi = 0.0;
            bool any_mod = false;
            double thv_old_above = 0.0, thv_new_above = 0.0, z_above = 0.0;

            for (int k = nz - 1; k >= 0; --k) {
                const float dth_f = oi_gather_ua_cell(
                    0, k, j, i, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                    r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, 8.0f,
                    z_s, d_off, d_items);
                const float dqv_f = oi_gather_ua_cell(
                    1, k, j, i, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                    r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, 0.003f,
                    z_s, d_off, d_items);

                const bool k_mod = (dth_f != 0.0f || dqv_f != 0.0f);
                if (!any_mod && !k_mod) {
                    thv_old_above = oi_eval_mean_thv(ne, inv_ne_d, k, gj, gi, thbar, thp, qv);
                    thv_new_above = thv_old_above;
                    z_above = static_cast<double>(z_s(k, gj, gi));
                    continue;
                }

                const double thv_old_k = oi_eval_mean_thv(ne, inv_ne_d, k, gj, gi, thbar, thp, qv);
                if (k_mod) {
                    if (dth_f != 0.0f) {
                        const Real dth = static_cast<Real>(dth_f);
                        for (int e = 0; e < ne; ++e) thp(e, k, gj, gi) += dth;
                    }
                    if (dqv_f != 0.0f) {
                        const Real dqv = static_cast<Real>(dqv_f);
                        for (int e = 0; e < ne; ++e) {
                            const Real q_old = qv(e, k, gj, gi);
                            Real q_new = Kokkos::max(Real(0.0), q_old + dqv);
                            if (dqv > Real(0.0)) {
                                const double pi_a = Kokkos::max(0.2, static_cast<double>(pibar(k, gj, gi)) +
                                                                     static_cast<double>(pip(e, k, gj, gi)));
                                const double T_k  = (static_cast<double>(thbar(k, gj, gi)) +
                                                     static_cast<double>(thp(e, k, gj, gi))) * pi_a;
                                const double p_pa = p0_d * Kokkos::pow(pi_a, cp_rd_d);
                                const Real q_lim  = Kokkos::max(q_old, static_cast<Real>(0.94 * calc_qsat_eff_dev(T_k, p_pa)));
                                if (q_new > q_lim) q_new = q_lim;
                            }
                            qv(e, k, gj, gi) = q_new;
                        }
                    }
                }
                const double thv_new_k = k_mod
                                             ? oi_eval_mean_thv(ne, inv_ne_d, k, gj, gi, thbar, thp, qv)
                                             : thv_old_k;
                const double z_k = static_cast<double>(z_s(k, gj, gi));
                if (k < nz - 1) {
                    const double dz_m = z_above - z_k;
                    const double thv_old_m = 0.5 * (thv_old_k + thv_old_above);
                    const double thv_new_m = 0.5 * (thv_new_k + thv_new_above);
                    dpi -= g_cp_d * (1.0 / thv_old_m - 1.0 / thv_new_m) * dz_m;
                    const Real dpi_r = static_cast<Real>(dpi);
                    for (int e = 0; e < ne; ++e) {
                        pip(e, k, gj, gi) += dpi_r;
                    }
                }
                any_mod = true;
                thv_old_above = thv_old_k;
                thv_new_above = thv_new_k;
                z_above = z_k;
            }
        });
}

void oi_ua_apply_uv_gpu(const Grid& grid, bool has_ua_u, bool has_ua_v,
                        int ntx, int nty, int tcx, int tcy,
                        float r_cut2, float dz_cut,
                        float inv_lh2, float inv_lz2,
                        float z_sponge_cap, float weight_ua,
                        const View1D<int>& d_off,
                        const View1D<UaItemOI>& d_items,
                        State& state) {
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const float dx_f = static_cast<float>(grid.cfg.dx);
    const float dy_f = static_cast<float>(grid.cfg.dy);

    auto z_s = grid.z_s;
    auto u   = state.u;
    auto v   = state.v;

    if (has_ua_u) {
        Kokkos::parallel_for(
            "oi.ua_apply_u",
            make_policy_3d({0, 0, 0}, {nz, ny, nx + 1}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const int il = Kokkos::max(0, i - 1);
                const int ir = Kokkos::min(nx - 1, i);
                const float du_l = oi_gather_ua_cell(
                    2, k, j, il, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                    r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, 10.0f,
                    z_s, d_off, d_items);
                const float du_r = (ir == il) ? du_l : oi_gather_ua_cell(
                    2, k, j, ir, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                    r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, 10.0f,
                    z_s, d_off, d_items);
                const float dU = 0.5f * (du_l + du_r);
                if (dU != 0.0f) {
                    const Real du_r_v = static_cast<Real>(dU);
                    for (int e = 0; e < ne; ++e) u(e, k, j + ng, i + ng) += du_r_v;
                }
            });
    }
    if (has_ua_v) {
        Kokkos::parallel_for(
            "oi.ua_apply_v",
            make_policy_3d({0, 0, 0}, {nz, ny + 1, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const int jb = Kokkos::max(0, j - 1);
                const int jt = Kokkos::min(ny - 1, j);
                const float dv_b = oi_gather_ua_cell(
                    3, k, jb, i, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                    r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, 10.0f,
                    z_s, d_off, d_items);
                const float dv_t = (jt == jb) ? dv_b : oi_gather_ua_cell(
                    3, k, jt, i, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                    r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, 10.0f,
                    z_s, d_off, d_items);
                const float dV = 0.5f * (dv_b + dv_t);
                if (dV != 0.0f) {
                    const Real dv_r_v = static_cast<Real>(dV);
                    for (int e = 0; e < ne; ++e) v(e, k, j + ng, i + ng) += dv_r_v;
                }
            });
    }
}

void oi_ua_compute_residual_gpu(int n_ua, const Grid& grid,
                                int ntx, int nty, int tcx, int tcy,
                                float r_cut2, float dz_cut,
                                float inv_lh2, float inv_lz2,
                                float z_sponge_cap, float weight_ua,
                                const View1D<int>& d_off,
                                const View1D<UaItemOI>& d_items,
                                const View1D<UaItemOI>& d_res_out) {
    const int nz = grid.cfg.nz;
    const int ng = grid.cfg.ng;
    const float dx_f = static_cast<float>(grid.cfg.dx);
    const float dy_f = static_cast<float>(grid.cfg.dy);
    auto z_s = grid.z_s;

    Kokkos::parallel_for(
        "oi.ua_residual",
        Kokkos::RangePolicy<ExecSpace>(0, n_ua),
        KOKKOS_LAMBDA(int m) {
            UaItemOI it = d_items(m);
            const int gj = it.j0 + ng;
            const int gi = it.i0 + ng;
            int best_k = 0;
            float best_dz = 1.0e9f;
            for (int k = 0; k < nz; ++k) {
                const float dz = Kokkos::abs(static_cast<float>(z_s(k, gj, gi)) - it.z_msl);
                if (dz < best_dz) { best_dz = dz; best_k = k; }
            }
            const float max_inc = (it.vidx == 0) ? 8.0f : ((it.vidx == 1) ? 0.003f : 10.0f);
            const float inc1 = oi_gather_ua_cell(
                it.vidx, best_k, it.j0, it.i0, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, max_inc,
                z_s, d_off, d_items);
            it.innov -= inc1;
            d_res_out(m) = it;
        });
}

template <typename ItemT>
void build_oi_tile_csr(const std::vector<ItemT>& items,
                       int ntx, int nty, int tcx, int tcy,
                       View1D<int>& d_off_out,
                       View1D<ItemT>& d_sorted_out) {
    const int n_buckets = 4 * ntx * nty;
    std::vector<int> counts(static_cast<size_t>(n_buckets), 0);
    for (const auto& it : items) {
        const int tx = std::max(0, std::min(ntx - 1, it.i0 / tcx));
        const int ty = std::max(0, std::min(nty - 1, it.j0 / tcy));
        const int b = (it.vidx * nty + ty) * ntx + tx;
        counts[static_cast<size_t>(b)] += 1;
    }
    View1D<int> d_off("oi.tile_off", n_buckets + 1);
    auto h_off = Kokkos::create_mirror_view(d_off);
    h_off(0) = 0;
    for (int b = 0; b < n_buckets; ++b) {
        h_off(b + 1) = h_off(b) + counts[static_cast<size_t>(b)];
    }
    std::vector<int> cursor(static_cast<size_t>(n_buckets), 0);
    for (int b = 0; b < n_buckets; ++b) cursor[static_cast<size_t>(b)] = h_off(b);

    View1D<ItemT> d_sorted("oi.tile_items", items.size());
    auto h_sorted = Kokkos::create_mirror_view(d_sorted);
    for (const auto& it : items) {
        const int tx = std::max(0, std::min(ntx - 1, it.i0 / tcx));
        const int ty = std::max(0, std::min(nty - 1, it.j0 / tcy));
        const int b = (it.vidx * nty + ty) * ntx + tx;
        h_sorted(cursor[static_cast<size_t>(b)]++) = it;
    }
    Kokkos::deep_copy(d_off, h_off);
    Kokkos::deep_copy(d_sorted, h_sorted);
    d_off_out = d_off;
    d_sorted_out = d_sorted;
}

}  // namespace

int apply_surface_obs_oi(const Grid& grid,
                         const ReferenceState& ref,
                         const std::vector<da::Observation>& obs,
                         State& state) {
    if (obs.empty()) return 0;
    const auto t0 = std::chrono::steady_clock::now();

    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const double dx = grid.cfg.dx;
    const double dy = grid.cfg.dy;

    constexpr double kLhSfcPass1  = 80000.0;   // H4 Pass 1: 80 km synoptic Barnes radius
    constexpr double kWgtSfcPass1 = 0.45;
    constexpr double kLhSfcPass2  = 20000.0;   // H4 Pass 2: 20 km mesoscale residual Barnes radius
    constexpr double kWgtSfcPass2 = 0.364;     // Single-station gain 1-(1-0.45)*(1-0.364)=0.6502
    constexpr double kLhUaPass1   = 240000.0;  // 240 km synoptic Pass 1 bridging 300 km RAOB spacing
    constexpr double kWgtUaPass1  = 0.45;
    constexpr double kLhUaPass2   = 100000.0;  // 100 km mesoscale residual Pass 2 (combined gain 0.6502)
    constexpr double kWgtUaPass2  = 0.364;
    constexpr double kDhScale     = 400.0;     // 400 m elevation-barrier penalty scale
    constexpr double kZuaScale    = 1500.0;    // 1500 m vertical correlation for AMDAR/RAOB

    const float z_sponge_cap = std::min(22000.0f, static_cast<float>(0.72 * grid.cfg.z_top));

    // 1. Evaluate obs innovations directly on GPU (zero 20 GB state D2H copies!)
    const int n_obs = static_cast<int>(obs.size());
    View1D<RawObsOI> d_raw("oi.raw_obs", n_obs);
    auto h_raw = Kokkos::create_mirror_view(d_raw);
    for (int m = 0; m < n_obs; ++m) {
        h_raw(m) = RawObsOI{
            static_cast<float>(obs[static_cast<size_t>(m)].x_m),
            static_cast<float>(obs[static_cast<size_t>(m)].y_m),
            static_cast<float>(obs[static_cast<size_t>(m)].z_m),
            static_cast<float>(obs[static_cast<size_t>(m)].value),
            static_cast<float>(obs[static_cast<size_t>(m)].land_mask),
            obs[static_cast<size_t>(m)].type,
        };
    }
    Kokkos::deep_copy(d_raw, h_raw);

    View1D<EvalObsOI> d_eval("oi.eval_obs", n_obs);
    oi_eval_innovations_gpu(n_obs, grid, ref, state, z_sponge_cap, d_raw, d_eval);
    auto h_eval = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_eval);

    std::vector<SfcItemOI> sfc_items;
    std::vector<UaItemOI> ua_items;
    sfc_items.reserve(static_cast<size_t>(n_obs));

    int n_t = 0, n_q = 0, n_uv = 0, n_rej = 0;
    double sum_dt2 = 0.0, sum_duv2 = 0.0;
    int cnt_dt = 0, cnt_duv = 0;
    bool has_ua_scalar = false, has_ua_u = false, has_ua_v = false;

    for (int m = 0; m < n_obs; ++m) {
        const EvalObsOI& ev = h_eval(m);
        if (ev.status == -1) {
            ++n_rej;
        } else if (ev.status == 1) {
            sfc_items.push_back(SfcItemOI{ev.i0, ev.j0, ev.vidx, ev.h_m, ev.lm, ev.innov});
            if (ev.vidx == 0) { ++n_t; sum_dt2 += static_cast<double>(ev.dt_stat) * ev.dt_stat; ++cnt_dt; }
            else if (ev.vidx == 1) { ++n_q; }
            else { ++n_uv; sum_duv2 += static_cast<double>(ev.innov) * ev.innov; ++cnt_duv; }
        } else if (ev.status == 2) {
            ua_items.push_back(UaItemOI{ev.i0, ev.j0, ev.vidx, ev.z_msl, ev.innov});
            if (ev.vidx == 0) {
                ++n_t;
                if (ev.dt_stat != 0.0f) { sum_dt2 += static_cast<double>(ev.dt_stat) * ev.dt_stat; ++cnt_dt; }
                has_ua_scalar = true;
            } else if (ev.vidx == 1) {
                ++n_q;
                has_ua_scalar = true;
            } else if (ev.vidx == 2) {
                ++n_uv; sum_duv2 += static_cast<double>(ev.innov) * ev.innov; ++cnt_duv;
                has_ua_u = true;
            } else {
                ++n_uv; sum_duv2 += static_cast<double>(ev.innov) * ev.innov; ++cnt_duv;
                has_ua_v = true;
            }
        }
    }

    const int n_used = static_cast<int>(sfc_items.size() + ua_items.size());
    if (n_used == 0) return 0;

    const float dx_f = static_cast<float>(dx);
    const float dy_f = static_cast<float>(dy);

    // 2. GPU 2-Pass Spatial-Tiled Surface Barnes/OI (80 km synoptic + 20 km mesoscale residual)
    //    + in-place spread-preserving top-down hydrostatic pi_p rebalance
    if (!sfc_items.empty()) {
        const float inv_dh2 = static_cast<float>(1.0 / (kDhScale * kDhScale));
        View3D<float> d_inc("oi.sfc_inc", 4, ny, nx);

        // Pass 1: 80 km synoptic pass
        {
            const float inv_lh2 = static_cast<float>(1.0 / (kLhSfcPass1 * kLhSfcPass1));
            const float r_cut   = static_cast<float>(2.5 * kLhSfcPass1);
            const int tcx = std::max(1, static_cast<int>(std::ceil(r_cut / dx)));
            const int tcy = std::max(1, static_cast<int>(std::ceil(r_cut / dy)));
            const int ntx = (nx + tcx - 1) / tcx;
            const int nty = (ny + tcy - 1) / tcy;
            View1D<int> d_off;
            View1D<SfcItemOI> d_sorted;
            build_oi_tile_csr(sfc_items, ntx, nty, tcx, tcy, d_off, d_sorted);
            oi_sfc_barnes_gather_gpu(
                ny, nx, ng, ntx, nty, tcx, tcy, dx_f, dy_f, r_cut * r_cut,
                inv_lh2, inv_dh2, static_cast<float>(kWgtSfcPass1), /*add_to_existing=*/false,
                grid.h_topo, state.sfc.land_mask, d_off, d_sorted, d_inc);
        }

        // Pass 2: 20 km mesoscale residual pass
        {
            const float inv_lh2 = static_cast<float>(1.0 / (kLhSfcPass2 * kLhSfcPass2));
            const float r_cut   = static_cast<float>(2.5 * kLhSfcPass2);
            const int tcx = std::max(1, static_cast<int>(std::ceil(r_cut / dx)));
            const int tcy = std::max(1, static_cast<int>(std::ceil(r_cut / dy)));
            const int ntx = (nx + tcx - 1) / tcx;
            const int nty = (ny + tcy - 1) / tcy;
            View1D<int> d_off;
            View1D<SfcItemOI> d_sorted;
            build_oi_tile_csr(sfc_items, ntx, nty, tcx, tcy, d_off, d_sorted);
            oi_sfc_compute_residual_gpu(static_cast<int>(sfc_items.size()), d_inc, d_sorted);
            oi_sfc_barnes_gather_gpu(
                ny, nx, ng, ntx, nty, tcx, tcy, dx_f, dy_f, r_cut * r_cut,
                inv_lh2, inv_dh2, static_cast<float>(kWgtSfcPass2), /*add_to_existing=*/true,
                grid.h_topo, state.sfc.land_mask, d_off, d_sorted, d_inc);
        }

        oi_sfc_apply_scalars_and_hydrostatic_gpu(grid, ref, d_inc, state);
        oi_sfc_apply_uv_gpu(grid, ref, d_inc, state);
    }

    // 3. GPU 2-Pass Spatial-Tiled Upper-Air / AMDAR Barnes/OI (240 km synoptic -> 100 km residual)
    //    + Top-Down Hydrostatic Rebalance
    if (!ua_items.empty()) {
        const float inv_lz2 = static_cast<float>(1.0 / (kZuaScale * kZuaScale));
        const float dz_cut  = 2.5f * static_cast<float>(kZuaScale);

        // Pass 1: 240 km synoptic upper-air pass
        const float inv_lh2_p1 = static_cast<float>(1.0 / (kLhUaPass1 * kLhUaPass1));
        const float r_cut_p1   = static_cast<float>(2.5 * kLhUaPass1);
        const int tcx1 = std::max(1, static_cast<int>(std::ceil(r_cut_p1 / dx)));
        const int tcy1 = std::max(1, static_cast<int>(std::ceil(r_cut_p1 / dy)));
        const int ntx1 = (nx + tcx1 - 1) / tcx1;
        const int nty1 = (ny + tcy1 - 1) / tcy1;
        View1D<int> d_off1;
        View1D<UaItemOI> d_sorted1;
        build_oi_tile_csr(ua_items, ntx1, nty1, tcx1, tcy1, d_off1, d_sorted1);

        // Compute Pass-2 residuals from Pass-1 weights before mutating state
        const int n_ua = static_cast<int>(ua_items.size());
        View1D<UaItemOI> d_res("oi.ua_res", n_ua);
        oi_ua_compute_residual_gpu(
            n_ua, grid, ntx1, nty1, tcx1, tcy1, r_cut_p1 * r_cut_p1, dz_cut,
            inv_lh2_p1, inv_lz2, z_sponge_cap, static_cast<float>(kWgtUaPass1),
            d_off1, d_sorted1, d_res);

        if (has_ua_scalar) {
            oi_ua_apply_scalars_and_hydrostatic_gpu(
                grid, ref, ntx1, nty1, tcx1, tcy1, r_cut_p1 * r_cut_p1, dz_cut,
                inv_lh2_p1, inv_lz2, z_sponge_cap, static_cast<float>(kWgtUaPass1),
                d_off1, d_sorted1, state);
        }
        if (has_ua_u || has_ua_v) {
            oi_ua_apply_uv_gpu(
                grid, has_ua_u, has_ua_v, ntx1, nty1, tcx1, tcy1, r_cut_p1 * r_cut_p1, dz_cut,
                inv_lh2_p1, inv_lz2, z_sponge_cap, static_cast<float>(kWgtUaPass1),
                d_off1, d_sorted1, state);
        }

        // Pass 2: 100 km mesoscale residual pass (combined single-station gain = 0.6502)
        auto h_res = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_res);
        std::vector<UaItemOI> ua_res_items(static_cast<size_t>(n_ua));
        for (int m = 0; m < n_ua; ++m) ua_res_items[static_cast<size_t>(m)] = h_res(m);

        const float inv_lh2_p2 = static_cast<float>(1.0 / (kLhUaPass2 * kLhUaPass2));
        const float r_cut_p2   = static_cast<float>(2.5 * kLhUaPass2);
        const int tcx2 = std::max(1, static_cast<int>(std::ceil(r_cut_p2 / dx)));
        const int tcy2 = std::max(1, static_cast<int>(std::ceil(r_cut_p2 / dy)));
        const int ntx2 = (nx + tcx2 - 1) / tcx2;
        const int nty2 = (ny + tcy2 - 1) / tcy2;
        View1D<int> d_off2;
        View1D<UaItemOI> d_sorted2;
        build_oi_tile_csr(ua_res_items, ntx2, nty2, tcx2, tcy2, d_off2, d_sorted2);

        if (has_ua_scalar) {
            oi_ua_apply_scalars_and_hydrostatic_gpu(
                grid, ref, ntx2, nty2, tcx2, tcy2, r_cut_p2 * r_cut_p2, dz_cut,
                inv_lh2_p2, inv_lz2, z_sponge_cap, static_cast<float>(kWgtUaPass2),
                d_off2, d_sorted2, state);
        }
        if (has_ua_u || has_ua_v) {
            oi_ua_apply_uv_gpu(
                grid, has_ua_u, has_ua_v, ntx2, nty2, tcx2, tcy2, r_cut_p2 * r_cut_p2, dz_cut,
                inv_lh2_p2, inv_lz2, z_sponge_cap, static_cast<float>(kWgtUaPass2),
                d_off2, d_sorted2, state);
        }
    }

    bc::fill_dynamics_halos(state, grid.cfg);
    bc::fill_moisture_halos(state, grid.cfg);
    Kokkos::fence();

    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double rms_dt  = (cnt_dt > 0) ? std::sqrt(sum_dt2 / cnt_dt) : 0.0;
    const double rms_duv = (cnt_duv > 0) ? std::sqrt(sum_duv2 / cnt_duv) : 0.0;
    std::cout << "[SurfaceOI] Assimilated " << n_used << " obs (T=" << n_t << ", Q=" << n_q
              << ", UV=" << n_uv << ", QC_rej=" << n_rej << ") in "
              << std::fixed << std::setprecision(2) << elapsed_s
              << " s | rms_dT=" << std::setprecision(3) << rms_dt
              << " K | rms_dUV=" << rms_duv << " m/s\n";
    return n_used;
}

// ============================================================================
// Deterministic Balanced GPU 3D-Var (Dual/PSAS Control-Variable PCG Solver)
//   Solves (I_M + R^-1/2 H U U^T H^T R^-1/2) lam = R^-1/2 d on View1D<double>(M),
//   yielding exact primal optimum dx_a = U v_a, v_a = U^T H^T R^-1/2 lam, with
//   U = K_bal * B^{1/2} (exact self-adjoint implicit Thomas smoother + linear
//   hydrostatic / damped geostrophic-thermal-wind / variational surface balance).
//   Peak VRAM on 3200x2560x60 (stride_syn=4, pure FP64): ~3.7 GiB, freed before
//   FFSL SLEVE continuity projection.
// ============================================================================
namespace det3dvar {

inline Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>
make_policy_2d(int n0, int n1) {
    return Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
        {0, 0}, {n0, n1});
}

constexpr int MAX_NZ_VAR = 128;

struct VarObsItem {
    int type = 0;
    int i0 = 0, i1 = 0, j0 = 0, j1 = 0, k0 = 0, k1 = 0;
    int i_sfc = 0, j_sfc = 0;
    int abi_idx = -1;
    int abi_ch  = -1;
    int mw_ch   = -1;
    int obs_4d_idx = -1;
    double wx = 0.0, wy = 0.0, wz = 0.0;
    double innov = 0.0;
    double inv_r = 1.0;
    double inv_sig = 1.0;
    double c_tskin = 0.0;
    double vbc_w   = 1.0;
    double c_pi[4]     = {0.0, 0.0, 0.0, 0.0};
    double c_thv[4]    = {0.0, 0.0, 0.0, 0.0};
    double t3d_pi[8]   = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double t3d_th[8]   = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double abi_pred[4] = {0.0, 0.0, 0.0, 0.0};
};

// Exact 1D discrete variance normalization for P implicit passes of (I + L_w)^-1
double compute_1d_norm_weights(const std::vector<double>& w_edge, int n_passes) {
    const int n = static_cast<int>(w_edge.size()) + 1;
    if (n <= 1 || n_passes <= 0) return 1.0;
    std::vector<double> vec(static_cast<size_t>(n), 0.0);
    std::vector<double> cp(static_cast<size_t>(n), 0.0);
    const int mid = n / 2;
    vec[static_cast<size_t>(mid)] = 1.0;
    for (int p = 0; p < 2 * n_passes; ++p) {
        const double a0 = 1.0 + w_edge[0];
        cp[0] = -w_edge[0] / a0;
        vec[0] /= a0;
        for (int i = 1; i < n; ++i) {
            const double wl = w_edge[static_cast<size_t>(i - 1)];
            const double wr = (i < n - 1) ? w_edge[static_cast<size_t>(i)] : 0.0;
            const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp[static_cast<size_t>(i - 1)]);
            cp[static_cast<size_t>(i)] = -wr * inv_d;
            vec[static_cast<size_t>(i)] = (vec[static_cast<size_t>(i)] + wl * vec[static_cast<size_t>(i - 1)]) * inv_d;
        }
        for (int i = n - 2; i >= 0; --i) {
            vec[static_cast<size_t>(i)] -= cp[static_cast<size_t>(i)] * vec[static_cast<size_t>(i + 1)];
        }
    }
    return 1.0 / std::sqrt(std::max(1.0e-12, vec[static_cast<size_t>(mid)]));
}

void precompute_1d_thomas_uniform(int n, double beta, View1D<double>& d_cp, View1D<double>& d_invd) {
    d_cp   = View1D<double>("var3d.cp1d", std::max(1, n));
    d_invd = View1D<double>("var3d.id1d", std::max(1, n));
    auto h_cp   = Kokkos::create_mirror_view(d_cp);
    auto h_invd = Kokkos::create_mirror_view(d_invd);
    if (n <= 1 || beta <= 0.0) {
        h_cp(0) = 0.0; h_invd(0) = 1.0;
    } else {
        const double a0 = 1.0 + beta;
        h_invd(0) = 1.0 / a0;
        h_cp(0)   = -beta * h_invd(0);
        for (int i = 1; i < n; ++i) {
            const double wr = (i < n - 1) ? beta : 0.0;
            h_invd(i) = 1.0 / (1.0 + beta + wr + beta * h_cp(i - 1));
            h_cp(i)   = -wr * h_invd(i);
        }
    }
    Kokkos::deep_copy(d_cp, h_cp);
    Kokkos::deep_copy(d_invd, h_invd);
}

// Precompute read-only 2D Thomas factors for symmetric tridiagonal (I + L_w) along X & Y on GPU
// (0 B per-thread stack arrays, 0 data races across (c, k) threads, exact self-adjoint!)
void precompute_2d_thomas_x(int ny, int nx, const View2D<double>& cx,
                            View2D<double>& cp_x, View2D<double>& id_x) {
    cp_x = View2D<double>("var3d.cpx2d", ny, std::max(1, nx));
    id_x = View2D<double>("var3d.idx2d", ny, std::max(1, nx));
    auto cp = cp_x;
    auto id = id_x;
    Kokkos::parallel_for("var3d.pre_th_x", ny, KOKKOS_LAMBDA(int j) {
        if (nx <= 1) {
            cp(j, 0) = 0.0;
            id(j, 0) = 1.0;
            return;
        }
        const double w0 = cx(j, 0);
        const double inv0 = 1.0 / (1.0 + w0);
        id(j, 0) = inv0;
        cp(j, 0) = -w0 * inv0;
        for (int i = 1; i < nx; ++i) {
            const double wl = cx(j, i - 1);
            const double wr = (i < nx - 1) ? cx(j, i) : 0.0;
            const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp(j, i - 1));
            id(j, i) = inv_d;
            cp(j, i) = -wr * inv_d;
        }
    });
}

void precompute_2d_thomas_y(int ny, int nx, const View2D<double>& cy,
                            View2D<double>& cp_y, View2D<double>& id_y) {
    cp_y = View2D<double>("var3d.cpy2d", std::max(1, ny), nx);
    id_y = View2D<double>("var3d.idy2d", std::max(1, ny), nx);
    auto cp = cp_y;
    auto id = id_y;
    Kokkos::parallel_for("var3d.pre_th_y", nx, KOKKOS_LAMBDA(int i) {
        if (ny <= 1) {
            cp(0, i) = 0.0;
            id(0, i) = 1.0;
            return;
        }
        const double w0 = cy(0, i);
        const double inv0 = 1.0 / (1.0 + w0);
        id(0, i) = inv0;
        cp(0, i) = -w0 * inv0;
        for (int j = 1; j < ny; ++j) {
            const double wl = cy(j - 1, i);
            const double wr = (j < ny - 1) ? cy(j, i) : 0.0;
            const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp(j - 1, i));
            id(j, i) = inv_d;
            cp(j, i) = -wr * inv_d;
        }
    });
}

// v5.3.6: Exact per-cell 1D marginal normalization norm_x(j, i) = 1 / ||S_{x,j} e_i||_2 and
// norm_y(j, i) = 1 / ||S_{y,i} e_j||_2 via strided comb basis probes on ExecSpace.
// Eliminates the 38x-1400x Neumann boundary variance spike on narrow peninsulas / islands /
// coastlines (e.g., 1-pixel Lake Texoma peninsula) and prevents S_y from dragging X-pinched
// coastal variance spikes into 1-pixel-wide vertical rays while preserving exact <1e-15 adjoints.
void compute_2d_marginal_norm_x(int ny, int nx, int n_passes, double beta_nom,
                                const View2D<double>& cx, const View2D<double>& cp_x,
                                const View2D<double>& id_x, View2D<double>& norm_x) {
    norm_x = View2D<double>("var3d.normx2d", std::max(1, ny), std::max(1, nx));
    if (ny <= 0 || nx <= 0) return;
    if (nx <= 1 || beta_nom <= 0.0 || n_passes <= 0) {
        Kokkos::deep_copy(norm_x, 1.0);
        return;
    }
    const int l_cells = static_cast<int>(std::ceil(2.0 * std::sqrt(beta_nom * static_cast<double>(n_passes))));
    const int K       = std::min(nx, std::max(96, 12 * std::max(1, l_cells)));
    const int B_s     = std::min(K, 8);
    const int J_TILE  = std::min(ny, 512);
    const int total_p = 2 * n_passes;
    View3D<double> work("var3d.mwork_x", B_s, J_TILE, nx);

    auto c_x    = cx;
    auto cpx    = cp_x;
    auto idx    = id_x;
    auto nx_out = norm_x;
    for (int j0 = 0; j0 < ny; j0 += J_TILE) {
        const int j_cnt = std::min(J_TILE, ny - j0);
        for (int s0 = 0; s0 < K; s0 += B_s) {
            const int s_cnt = std::min(B_s, K - s0);
            Kokkos::parallel_for(
                "var3d.mnorm_x", make_policy_2d(s_cnt, j_cnt),
                KOKKOS_LAMBDA(int sb, int jb) {
                    const int s = s0 + sb;
                    const int j = j0 + jb;
                    for (int i = 0; i < nx; ++i) {
                        work(sb, jb, i) = ((i % K) == s) ? 1.0 : 0.0;
                    }
                    for (int p = 0; p < total_p; ++p) {
                        work(sb, jb, 0) *= idx(j, 0);
                        for (int i = 1; i < nx; ++i) {
                            work(sb, jb, i) = (work(sb, jb, i) + c_x(j, i - 1) * work(sb, jb, i - 1)) * idx(j, i);
                        }
                        for (int i = nx - 2; i >= 0; --i) {
                            work(sb, jb, i) -= cpx(j, i) * work(sb, jb, i + 1);
                        }
                    }
                    for (int i = s; i < nx; i += K) {
                        const double dval = work(sb, jb, i);
                        nx_out(j, i) = (dval > 1.0e-20) ? (1.0 / Kokkos::sqrt(dval)) : 1.0;
                    }
                });
        }
    }
}

void compute_2d_marginal_norm_y(int ny, int nx, int n_passes, double beta_nom,
                                const View2D<double>& cy, const View2D<double>& cp_y,
                                const View2D<double>& id_y, View2D<double>& norm_y) {
    norm_y = View2D<double>("var3d.normy2d", std::max(1, ny), std::max(1, nx));
    if (ny <= 0 || nx <= 0) return;
    if (ny <= 1 || beta_nom <= 0.0 || n_passes <= 0) {
        Kokkos::deep_copy(norm_y, 1.0);
        return;
    }
    const int l_cells = static_cast<int>(std::ceil(2.0 * std::sqrt(beta_nom * static_cast<double>(n_passes))));
    const int K       = std::min(ny, std::max(96, 12 * std::max(1, l_cells)));
    const int B_s     = std::min(K, 8);
    const int I_TILE  = std::min(nx, 512);
    const int total_p = 2 * n_passes;
    View3D<double> work("var3d.mwork_y", B_s, I_TILE, ny);

    auto c_y    = cy;
    auto cpy    = cp_y;
    auto idy    = id_y;
    auto ny_out = norm_y;
    for (int i0 = 0; i0 < nx; i0 += I_TILE) {
        const int i_cnt = std::min(I_TILE, nx - i0);
        for (int s0 = 0; s0 < K; s0 += B_s) {
            const int s_cnt = std::min(B_s, K - s0);
            Kokkos::parallel_for(
                "var3d.mnorm_y", make_policy_2d(s_cnt, i_cnt),
                KOKKOS_LAMBDA(int sb, int ib) {
                    const int s = s0 + sb;
                    const int i = i0 + ib;
                    for (int j = 0; j < ny; ++j) {
                        work(sb, ib, j) = ((j % K) == s) ? 1.0 : 0.0;
                    }
                    for (int p = 0; p < total_p; ++p) {
                        work(sb, ib, 0) *= idy(0, i);
                        for (int j = 1; j < ny; ++j) {
                            work(sb, ib, j) = (work(sb, ib, j) + c_y(j - 1, i) * work(sb, ib, j - 1)) * idy(j, i);
                        }
                        for (int j = ny - 2; j >= 0; --j) {
                            work(sb, ib, j) -= cpy(j, i) * work(sb, ib, j + 1);
                        }
                    }
                    for (int j = s; j < ny; j += K) {
                        const double dval = work(sb, ib, j);
                        ny_out(j, i) = (dval > 1.0e-20) ? (1.0 / Kokkos::sqrt(dval)) : 1.0;
                    }
                });
        }
    }
}

// Exact per-cell Joint-2D marginal normalization
//   norm_2d(j, i) = 1 / || (S_x^{(1)} S_y^{(1)})^{n_passes} e_{j, i} ||_2
// for the interleaved 2D mask- & terrain-aware surface operator
//   B_sfc^{1/2} = D_2D (S_y^{(1)} S_x^{(1)})^{n_passes} Sigma,
//   B_sfc^{1/2 T} = Sigma (S_x^{(1)} S_y^{(1)})^{n_passes} D_2D.
// Uses batch-innermost work(ny, nx, B_s) layout with B_s <= 32 so BOTH X- and Y-sweeps
// execute 100% stride-1 coalesced warp transactions while sharing Thomas coefficients
// across all 32 comb lanes (eliminating the 8x uncoalesced X-sweep L2 penalty).
void compute_2d_joint_norm_interleaved_sfc(int ny, int nx, int n_passes,
                                           double beta_x, double beta_y,
                                           const View2D<double>& cx, const View2D<double>& cp_x,
                                           const View2D<double>& id_x,
                                           const View2D<double>& cy, const View2D<double>& cp_y,
                                           const View2D<double>& id_y,
                                           View2D<double>& norm_2d) {
    norm_2d = View2D<double>("var3d.norm2d_sfc", std::max(1, ny), std::max(1, nx));
    if (ny <= 0 || nx <= 0) return;
    const bool do_x = (nx > 1 && beta_x > 0.0 && n_passes > 0);
    const bool do_y = (ny > 1 && beta_y > 0.0 && n_passes > 0);
    if (!do_x && !do_y) {
        Kokkos::deep_copy(norm_2d, 1.0);
        return;
    }

    const int lx = do_x ? static_cast<int>(std::ceil(2.0 * std::sqrt(beta_x * static_cast<double>(n_passes)))) : 1;
    const int ly = do_y ? static_cast<int>(std::ceil(2.0 * std::sqrt(beta_y * static_cast<double>(n_passes)))) : 1;
    const int Kx = do_x ? std::min(nx, std::max(64, 3 * std::max(1, lx))) : 1;
    const int Ky = do_y ? std::min(ny, std::max(64, 3 * std::max(1, ly))) : 1;
    const int n_comb = Ky * Kx;
    const int B_s = std::min(n_comb, 32);

    View2D<float> cx_f("var3d.cxf_jn", ny, std::max(1, nx - 1));
    View2D<float> cpx_f("var3d.cpxf_jn", ny, std::max(1, nx));
    View2D<float> idx_f("var3d.idxf_jn", ny, std::max(1, nx));
    // Transposed Y factors (nx, ny) keep sequential j reads contiguous in L1 for each warp
    View2D<float> cy_f_T("var3d.cyfT_jn", nx, std::max(1, ny - 1));
    View2D<float> cpy_f_T("var3d.cpyfT_jn", nx, std::max(1, ny));
    View2D<float> idy_f_T("var3d.idyfT_jn", nx, std::max(1, ny));
    if (do_x) {
        Kokkos::parallel_for(
            "var3d.jn_cast_x", make_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                if (i < nx - 1) cx_f(j, i) = static_cast<float>(cx(j, i));
                cpx_f(j, i) = static_cast<float>(cp_x(j, i));
                idx_f(j, i) = static_cast<float>(id_x(j, i));
            });
    }
    if (do_y) {
        Kokkos::parallel_for(
            "var3d.jn_cast_y", make_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                if (j < ny - 1) cy_f_T(i, j) = static_cast<float>(cy(j, i));
                cpy_f_T(i, j) = static_cast<float>(cp_y(j, i));
                idy_f_T(i, j) = static_cast<float>(id_y(j, i));
            });
    }

    View3D<float> work("var3d.jnorm_work", ny, nx, B_s);
    auto n2_out = norm_2d;

    auto run_x1 = [&](int s_cnt) {
        if (!do_x) return;
        const int64_t n_lines = static_cast<int64_t>(ny) * s_cnt;
        Kokkos::parallel_for(
            "var3d.jn_x1",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_lines),
            KOKKOS_LAMBDA(int64_t tid) {
                const int j  = static_cast<int>(tid / s_cnt);
                const int sb = static_cast<int>(tid - static_cast<int64_t>(j) * s_cnt);
                work(j, 0, sb) *= idx_f(j, 0);
                for (int i = 1; i < nx; ++i) {
                    work(j, i, sb) = (work(j, i, sb) + cx_f(j, i - 1) * work(j, i - 1, sb)) * idx_f(j, i);
                }
                for (int i = nx - 2; i >= 0; --i) {
                    work(j, i, sb) -= cpx_f(j, i) * work(j, i + 1, sb);
                }
            });
    };
    auto run_y1 = [&](int s_cnt) {
        if (!do_y) return;
        const int64_t n_lines = static_cast<int64_t>(nx) * s_cnt;
        Kokkos::parallel_for(
            "var3d.jn_y1",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_lines),
            KOKKOS_LAMBDA(int64_t tid) {
                const int i  = static_cast<int>(tid / s_cnt);
                const int sb = static_cast<int>(tid - static_cast<int64_t>(i) * s_cnt);
                work(0, i, sb) *= idy_f_T(i, 0);
                for (int j = 1; j < ny; ++j) {
                    work(j, i, sb) = (work(j, i, sb) + cy_f_T(i, j - 1) * work(j - 1, i, sb)) * idy_f_T(i, j);
                }
                for (int j = ny - 2; j >= 0; --j) {
                    work(j, i, sb) -= cpy_f_T(i, j) * work(j + 1, i, sb);
                }
            });
    };

    const int ny_tiles = (ny + Ky - 1) / Ky;
    const int nx_tiles = (nx + Kx - 1) / Kx;
    for (int c0 = 0; c0 < n_comb; c0 += B_s) {
        const int s_cnt = std::min(B_s, n_comb - c0);
        const int64_t n_init = static_cast<int64_t>(ny) * nx * s_cnt;
        Kokkos::parallel_for(
            "var3d.jn_init",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_init),
            KOKKOS_LAMBDA(int64_t tid) {
                const int sb = static_cast<int>(tid % s_cnt);
                const int64_t rem = tid / s_cnt;
                const int i  = static_cast<int>(rem % nx);
                const int j  = static_cast<int>(rem / nx);
                const int cid = c0 + sb;
                const int sy  = cid / Kx;
                const int sx  = cid - sy * Kx;
                work(j, i, sb) = (((j % Ky) == sy) && ((i % Kx) == sx)) ? 1.0f : 0.0f;
            });
        // Unnormalized adjoint (S_x^{(1)} S_y^{(1)})^{n_passes}: Y -> X repeated n_passes times
        for (int p = 0; p < n_passes; ++p) {
            run_y1(s_cnt);
            run_x1(s_cnt);
        }
        // Unnormalized forward (S_y^{(1)} S_x^{(1)})^{n_passes}: X -> Y repeated n_passes times
        for (int p = 0; p < n_passes; ++p) {
            run_x1(s_cnt);
            run_y1(s_cnt);
        }
        const int64_t n_gath = static_cast<int64_t>(ny_tiles) * nx_tiles * s_cnt;
        Kokkos::parallel_for(
            "var3d.jn_gather",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_gath),
            KOKKOS_LAMBDA(int64_t tid) {
                const int sb = static_cast<int>(tid % s_cnt);
                const int64_t rem = tid / s_cnt;
                const int tx = static_cast<int>(rem % nx_tiles);
                const int ty = static_cast<int>(rem / nx_tiles);
                const int cid = c0 + sb;
                const int sy  = cid / Kx;
                const int sx  = cid - sy * Kx;
                const int j   = ty * Ky + sy;
                const int i   = tx * Kx + sx;
                if (j < ny && i < nx) {
                    const double dval = static_cast<double>(work(j, i, sb));
                    n2_out(j, i) = (dval > 1.0e-20) ? (1.0 / Kokkos::sqrt(dval)) : 1.0;
                }
            });
    }
}

ECHO_INLINE uint64_t sfc_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Order-independent 64-bit GPU fingerprint of interior land_mask(>=0.5) and h_topo
uint64_t compute_sfc_geom_hash_gpu(int ny, int nx, int ng,
                                   const View2D<Real>& lm,
                                   const View2D<Real>& h_topo) {
    uint64_t hash_sum = 0ULL;
    const int64_t n_tot = static_cast<int64_t>(ny) * nx;
    Kokkos::parallel_reduce(
        "var3d.sfc_geom_hash",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>(0, n_tot),
        KOKKOS_LAMBDA(int64_t tid, uint64_t& acc) {
            const int j = static_cast<int>(tid / nx);
            const int i = static_cast<int>(tid - static_cast<int64_t>(j) * nx);
            const int gj = ng + j;
            const int gi = ng + i;
            const uint64_t is_land = (static_cast<double>(lm(gj, gi)) >= 0.5) ? 1ULL : 0ULL;
            const double hv = static_cast<double>(h_topo(gj, gi));
            const int64_t hq = Kokkos::isfinite(hv) ? static_cast<int64_t>(hv * 1024.0) : static_cast<int64_t>(0x7fffffffLL);
            const uint64_t key = (static_cast<uint64_t>(j) << 32) ^ static_cast<uint64_t>(i);
            const uint64_t val = (static_cast<uint64_t>(hq) << 1) | is_land;
            acc += sfc_splitmix64(key ^ sfc_splitmix64(val + 0x517cc1b727220a95ULL));
        },
        hash_sum);
    return hash_sum;
}

void transpose_2d_gpu(const View2D<double>& src, View2D<double>& dst) {
    const int n0 = src.extent_int(0);
    const int n1 = src.extent_int(1);
    dst = View2D<double>("var3d.t2d", n1, n0);
    Kokkos::parallel_for(
        "var3d.trans2d", make_policy_2d(n0, n1),
        KOKKOS_LAMBDA(int j, int i) { dst(i, j) = src(j, i); });
}

// Bank-conflict-free 16x16 shared-memory tiled 3D transpose: (C, n0, n1) -> (C, n1, n0)
void transpose_sfc_3d_gpu(const View3D<double>& src, const View3D<double>& dst) {
    const int nc = src.extent_int(0);
    const int n0 = src.extent_int(1);
    const int n1 = src.extent_int(2);
    if (nc <= 0 || n0 <= 0 || n1 <= 0) return;

    const int T = 16;
    const int t0 = (n0 + T - 1) / T;
    const int t1 = (n1 + T - 1) / T;
    const int n_teams = nc * t0 * t1;

    using SfcTeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
    using SfcTeamMember = SfcTeamPolicy::member_type;
    using SfcScratch2D  = Kokkos::View<double**, Kokkos::LayoutRight,
                                       ExecSpace::scratch_memory_space,
                                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const size_t smem_bytes = SfcScratch2D::shmem_size(T, T + 1);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    SfcTeamPolicy policy(n_teams, 256);
#else
    SfcTeamPolicy policy(n_teams, Kokkos::AUTO);
#endif
    policy.set_scratch_size(0, Kokkos::PerTeam(smem_bytes));

    Kokkos::parallel_for(
        "var3d.trans_sfc3d", policy,
        KOKKOS_LAMBDA(const SfcTeamMember& team) {
            SfcScratch2D tile(team.team_scratch(0), T, T + 1);
            const int tid = team.league_rank();
            const int c   = tid / (t0 * t1);
            const int rem = tid - c * (t0 * t1);
            const int bj  = (rem / t1) * T;
            const int bi  = (rem % t1) * T;
            const int tsz = team.team_size();
            for (int idx = team.team_rank(); idx < T * T; idx += tsz) {
                const int r = idx / T;
                const int col = idx - r * T;
                const int j = bj + r;
                const int i = bi + col;
                tile(r, col) = (j < n0 && i < n1) ? src(c, j, i) : 0.0;
            }
            team.team_barrier();
            for (int idx = team.team_rank(); idx < T * T; idx += tsz) {
                const int r = idx / T;
                const int col = idx - r * T;
                const int i_dst = bi + r;
                const int j_dst = bj + col;
                if (i_dst < n1 && j_dst < n0) {
                    dst(c, i_dst, j_dst) = tile(col, r);
                }
            }
        });
}

// Packed control (ps + 4x3D [th,qv,u,v] on synoptic grid + 4x2D [t2,q2,u10,v10] on native grid)
struct VarCtrl {
    View2D<double> ps;
    View4D<double> f3;   // (4, nz, ny_s, nx_s): 0=th, 1=qv, 2=u, 3=v
    View3D<double> sfc;  // (4, ny, nx):         0=t2, 1=q2, 2=u10, 3=v10

    VarCtrl() = default;
    VarCtrl(const char* tag, int nz, int ny_s, int nx_s, int ny, int nx)
        : ps(std::string(tag) + ".ps", ny_s, nx_s),
          f3(std::string(tag) + ".f3", 4, nz, ny_s, nx_s),
          sfc(std::string(tag) + ".sfc", 4, ny, nx) {}
};

// Packed physical increment (5x3D [pi,th,qv,u,v] on synoptic grid + 4x2D [t2,q2,u10,v10] on native grid)
struct VarPhys {
    View4D<double> f3;   // (5, nz, ny_s, nx_s): 0=pi, 1=th, 2=qv, 3=u, 4=v
    View3D<double> sfc;  // (4, ny, nx):         0=t2, 1=q2, 2=u10, 3=v10

    VarPhys() = default;
    VarPhys(const char* tag, int nz, int ny_s, int nx_s, int ny, int nx)
        : f3(std::string(tag) + ".f3", 5, nz, ny_s, nx_s),
          sfc(std::string(tag) + ".sfc", 4, ny, nx) {}
};

struct VarAux {
    int nz = 0, nz_full = 0, ny = 0, nx = 0, ng = 0;
    int ny_s = 0, nx_s = 0, stride_syn = 1;
    int n_passes = 2;
    bool pass2_meso_mode = false;
    bool enable_stability_lz = false;
    double dx = 2000.0, dy = 2000.0, dx_s = 2000.0, dy_s = 2000.0;
    double beta_syn_x = 0.0, beta_syn_y = 0.0, beta_sfc_x = 0.0, beta_sfc_y = 0.0;
    double lz2_d = 0.0, lz2_wind_d = 0.0;
    double scale_ps = 1.0, scale_f3[4] = {1.0, 1.0, 1.0, 1.0}, scale_sfc[4] = {1.0, 1.0, 1.0, 1.0};

    View3D<double> a_th, a_qv, h_hyd, c_geo; // (nz, ny_s, nx_s); c_geo skipped in pass2_meso_mode
    View3D<double> rho_dz;                   // (nz, ny_s, nx_s) exact rho_bar * dz_s for H_IPW / H_IPW^T (skipped in pass2_meso_mode)
    View3D<double> w_m0;                     // (nz, ny_s, nx_s) normalized Helmholtz Mode-0 weight (rho_bar*thv_bar^2*dz_s)/sum
    View1D<double> qv_z_scale;               // (nz) Clausius-Clapeyron qsat(z)/qsat(0) moisture error profile
    View1D<double> norm_syn_z;               // (nz) P2-DA1: exact per-level 1/sqrt(diag(L_z)_k) for th/qv
    View1D<double> norm_syn_z_wind;          // (nz) P2-DA1: exact per-level 1/sqrt(diag(L_z)_k) for u/v
    View3D<float>  wz_3d;                    // (nz-1, ny_s, nx_s) optional stability-aware vertical conductances (FP32)
    View3D<float>  norm_z_3d;                // (nz, ny_s, nx_s) optional exact per-node stability-aware diag norm (FP32)
    View1D<int>    is_near_sfc_k;            // (nz) 1 for near-surface levels (z_agl <= 1000 m), 0 aloft
    // W5.4 + v5.3.6: Read-only 2D terrain- & coastline-aware Thomas factors + per-cell 1D marginal norms
    View2D<double> cx_syn, cy_syn;                 // Aloft terrain-damped edge conductances
    View2D<double> cp_syn_x, id_syn_x;             // Aloft precomputed Thomas along X
    View2D<double> cp_syn_y, id_syn_y;             // Aloft precomputed Thomas along Y
    View2D<double> norm_syn_x, norm_syn_y;         // Aloft exact 1D marginal norms along X & Y
    View2D<double> cx_syn_sfc, cy_syn_sfc;         // Near-surface terrain-damped + coast-blocked conductances
    View2D<double> cp_syn_x_sfc, id_syn_x_sfc;     // Near-surface precomputed Thomas along X
    View2D<double> cp_syn_y_sfc, id_syn_y_sfc;     // Near-surface precomputed Thomas along Y
    View2D<double> norm_syn_x_sfc, norm_syn_y_sfc; // Near-surface exact 1D marginal norms along X & Y
    View2D<double> cx_sfc, cy_sfc;                 // Native 2D mask-aware & terrain-damped surface conductances
    View2D<double> cp_sfc_x, id_sfc_x;             // Native 2D surface precomputed Thomas along X
    View2D<double> cp_sfc_y, id_sfc_y;             // Native 2D surface precomputed Thomas along Y
    View2D<double> cx_sfc_T, cp_sfc_x_T, id_sfc_x_T; // Transposed (nx, ny) X-factors for coalesced GPU smooth_sfc
    View2D<double> norm_sfc_2d;                    // Native 2D surface Joint-2D interleaved marginal norm D_2D
    View3D<double> sfc_T;                          // Reusable (4, nx, ny) transpose workspace (freed with VarAux)
    View2D<int>    lm_syn;                         // (ny_s, nx_s) 1=land (lm>=0.5), 0=water (lm<0.5) for masked prolongation
    View2D<double> q2m_scale;                      // (ny, nx) Clausius-Clapeyron 0.22*qsat(T2m)/bg_sigma_q2m diagonal weight
    View3D<double> sfc_obs_cov;                    // (2, ny, nx) local T2m/Q2m station coverage [0, 1] for PBL synoptic taper
    View2D<double> abi_j_pi, abi_j_th, abi_j_qv;   // (n_abi, nz) exact GOES ABI column Jacobians
};

// Ensemble control variable (v_e3d, v_esfc) & auxiliary data for Hybrid 3DEnVar / 4DEnVar:
//   U_e v_e = sum_{m=0}^{ne-1} x'_m o (L^{1/2} v_{e,m})
struct VarEnsCtrl {
    View4D<double> a3;   // (ne, nz, ny_s, nx_s)
    View3D<double> asfc; // (ne, ny, nx)

    VarEnsCtrl() = default;
    VarEnsCtrl(const char* tag, int ne, int nz, int ny_s, int nx_s, int ny, int nx)
        : a3(std::string(tag) + ".a3", ne, nz, ny_s, nx_s),
          asfc(std::string(tag) + ".asfc", ne, ny, nx) {}
};

struct VarEnsAux {
    int ne = 0;
    int nz = 0, ny = 0, nx = 0, ng = 0;
    int ny_s = 0, nx_s = 0;
    int n_passes = 2;
    double beta_ens_x = 0.0, beta_ens_y = 0.0, beta_sfc_x = 0.0, beta_sfc_y = 0.0, lz2_ens = 0.0;
    double scale_3d = 1.0, scale_sfc = 1.0;

    View4D<double> xp_3d;   // (ne * 5, nz, ny_s, nx_s): [m*5 + (0=pi,1=th,2=qv,3=u,4=v)]
    View3D<double> xp_sfc;  // (ne * 4, ny, nx):         [m*4 + (0=t2,1=q2,2=u10,3=v10)]
    View1D<double> cp_x, id_x, cp_y, id_y;
    View2D<double> cx_sfc, cy_sfc;
    View2D<double> cp_sfc_x, id_sfc_x, cp_sfc_y, id_sfc_y;
    View2D<double> norm_sfc_2d;
    View2D<double> yb_4d_pert; // (n_obs, ne) normalized 4D trajectory obs perturbations
    View2D<double> col_loc_w;  // (n_obs, nz) P15-DA1: normalized vertical WF localization weights for column/radiance obs
    bool has_4d = false;
};

ECHO_INLINE int syn_to_fine_idx(int idx_s, int n_fine, int n_syn) {
    if (n_syn <= 1 || n_fine <= 1) return 0;
    const double pos = (static_cast<double>(idx_s) + 0.5) *
                       (static_cast<double>(n_fine) / static_cast<double>(n_syn)) - 0.5;
    return Kokkos::max(0, Kokkos::min(n_fine - 1, static_cast<int>(Kokkos::floor(pos + 0.5))));
}

ECHO_INLINE double sample_syn_2d(const View4D<double>& f, int comp, int k,
                                 double x_m, double y_m, int ny_s, int nx_s,
                                 double dx_s, double dy_s) {
    const double fi = x_m / dx_s - 0.5;
    const double fj = (ny_s > 1) ? (y_m / dy_s - 0.5) : 0.0;
    const int i0 = Kokkos::max(0, Kokkos::min(nx_s - 1, static_cast<int>(Kokkos::floor(fi))));
    const int i1 = Kokkos::min(nx_s - 1, i0 + 1);
    const double wx = Kokkos::max(0.0, Kokkos::min(1.0, fi - static_cast<double>(i0)));
    const int j0 = Kokkos::max(0, Kokkos::min(ny_s - 1, static_cast<int>(Kokkos::floor(fj))));
    const int j1 = Kokkos::min(ny_s - 1, j0 + 1);
    const double wy = (ny_s > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fj - static_cast<double>(j0))) : 0.0;
    return (1.0 - wy) * ((1.0 - wx) * f(comp, k, j0, i0) + wx * f(comp, k, j0, i1)) +
           wy * ((1.0 - wx) * f(comp, k, j1, i0) + wx * f(comp, k, j1, i1));
}

// v5.3.7 A3a: Mask-gated 8 km -> 2 km synoptic bilinear prolongation below 1000 m AGL
// (smoothly blending to unmasked synoptic prolongation across 1000..1500 m AGL, with unmasked
// fallback only when all 4 surrounding synoptic corners have opposite land/water mask).
// Eliminates 8 km land-corner bleed onto 2 km coastal/bay/harbor water cells!
ECHO_INLINE double sample_syn_2d_masked(const View4D<double>& f, int comp, int k,
                                        double x_m, double y_m, int ny_s, int nx_s,
                                        double dx_s, double dy_s,
                                        const View2D<int>& lm_syn, int target_is_land,
                                        double z_agl, bool coast_block) {
    const double val_raw = sample_syn_2d(f, comp, k, x_m, y_m, ny_s, nx_s, dx_s, dy_s);
    if (!coast_block || z_agl >= 1500.0 ||
        lm_syn.extent_int(0) != ny_s || lm_syn.extent_int(1) != nx_s) {
        return val_raw;
    }
    const double fi = x_m / dx_s - 0.5;
    const double fj = (ny_s > 1) ? (y_m / dy_s - 0.5) : 0.0;
    const int i0 = Kokkos::max(0, Kokkos::min(nx_s - 1, static_cast<int>(Kokkos::floor(fi))));
    const int i1 = Kokkos::min(nx_s - 1, i0 + 1);
    const double wx = Kokkos::max(0.0, Kokkos::min(1.0, fi - static_cast<double>(i0)));
    const int j0 = Kokkos::max(0, Kokkos::min(ny_s - 1, static_cast<int>(Kokkos::floor(fj))));
    const int j1 = Kokkos::min(ny_s - 1, j0 + 1);
    const double wy = (ny_s > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fj - static_cast<double>(j0))) : 0.0;

    const double w00 = (1.0 - wy) * (1.0 - wx) * ((lm_syn(j0, i0) == target_is_land) ? 1.0 : 0.0);
    const double w01 = (1.0 - wy) * wx         * ((lm_syn(j0, i1) == target_is_land) ? 1.0 : 0.0);
    const double w10 = wy         * (1.0 - wx) * ((lm_syn(j1, i0) == target_is_land) ? 1.0 : 0.0);
    const double w11 = wy         * wx         * ((lm_syn(j1, i1) == target_is_land) ? 1.0 : 0.0);
    const double w_sum = w00 + w01 + w10 + w11;
    if (w_sum <= 1.0e-12) {
        return val_raw;
    }
    const double val_masked = (w00 * f(comp, k, j0, i0) + w01 * f(comp, k, j0, i1) +
                               w10 * f(comp, k, j1, i0) + w11 * f(comp, k, j1, i1)) / w_sum;
    if (z_agl <= 1000.0) {
        return val_masked;
    }
    const double tb = Kokkos::max(0.0, Kokkos::min(1.0, (z_agl - 1000.0) / 500.0));
    const double wb = tb * tb * (3.0 - 2.0 * tb);
    return (1.0 - wb) * val_masked + wb * val_raw;
}

// Overlap-free PBL residual between mask-isolated surface increment `t` and synoptic k=0 increment `s`:
// removes only same-sign overlap so co-located obs never double-count and distant tails never cancel `s`.
ECHO_INLINE double pbl_overlap_resid(double t, double s) {
    const double ov = (t * s > 0.0) ? ((t > 0.0) ? Kokkos::min(t, s) : Kokkos::max(t, s)) : 0.0;
    return t - ov;
}

// v5.3.5 DA-R2: Precompute spatially varying Clausius-Clapeyron Q2m prior std scaling
// q2m_scale(j, i) = clamp(0.22 * qsat(T2m_bg, Psfc_bg) / bg_sigma_q2m, 0.20, 1.0) in [0.20, 1.0].
void compute_q2m_prior_scale_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                                 double bg_sigma_q2m, View2D<double>& out_scale) {
    const int ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne  = 1.0 / static_cast<double>(ne);
    const double p0_d    = double(phys::p0);
    const double cp_rd_d = double(phys::cp) / double(phys::Rd);
    const double sig_cap = std::max(3.2e-4, bg_sigma_q2m);

    out_scale = View2D<double>("var3d.q2m_scale", ny, nx);
    auto t2m   = state.sfc.t2m;
    auto thbar = ref.theta_bar;
    auto pibar = ref.pi_bar;
    auto thp   = state.theta_p;
    auto pip   = state.pi_p;
    auto q2s   = out_scale;

    Kokkos::parallel_for(
        "var3d.q2m_prior_scale",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny, nx}),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            double t2_m = 0.0, pi0_m = 0.0, th0_m = 0.0;
            for (int e = 0; e < ne; ++e) {
                t2_m  += static_cast<double>(t2m(e, gj, gi));
                pi0_m += static_cast<double>(pip(e, 0, gj, gi));
                th0_m += static_cast<double>(thp(e, 0, gj, gi));
            }
            const double pi0 = Kokkos::max(0.05, static_cast<double>(pibar(0, gj, gi)) + pi0_m * inv_ne);
            double t_ref = t2_m * inv_ne;
            if (!Kokkos::isfinite(t_ref) || t_ref < 170.0 || t_ref > 340.0) {
                t_ref = (static_cast<double>(thbar(0, gj, gi)) + th0_m * inv_ne) * pi0;
            }
            t_ref = Kokkos::max(180.0, Kokkos::min(330.0, t_ref));
            const double p_sfc = p0_d * Kokkos::pow(pi0, cp_rd_d);
            const double qs_bg = calc_qsat_eff_dev(t_ref, p_sfc);
            const double sig_q = Kokkos::max(3.2e-4, Kokkos::min(sig_cap, 0.22 * qs_bg));
            q2s(j, i) = (bg_sigma_q2m > 1.0e-12)
                            ? Kokkos::max(0.20, Kokkos::min(1.0, sig_q / bg_sigma_q2m))
                            : 1.0;
        });
}

inline int resolve_syn_stride(const Grid& grid, const Balanced3DVarConfig& cfg) {
    const int ny = grid.cfg.ny, nx = grid.cfg.nx;
    int stride = (cfg.syn_stride_override > 0)
                     ? cfg.syn_stride_override
                     : ((static_cast<int64_t>(ny) * static_cast<int64_t>(nx) > 1000000LL) ? 4 : 1);
    if (cfg.syn_stride_override > 0 && (ny < 2 * stride || nx < 2 * stride)) {
        stride = 1;
    }
#if defined(KOKKOS_ENABLE_CUDA)
    if (cfg.pass2_meso_mode && stride == 2 &&
        static_cast<int64_t>(ny) * static_cast<int64_t>(nx) > 1000000LL) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            constexpr size_t kMinFreeBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
            if (free_b < kMinFreeBytes) {
                stride = 3;
            }
        }
    }
#endif
    return std::max(1, stride);
}

inline int resolve_nz_active(const Grid& grid, const Balanced3DVarConfig& cfg) {
    const int nz_full = grid.cfg.nz;
    if (cfg.nz_active <= 0 || cfg.nz_active >= nz_full) return nz_full;
    return std::max(1, std::min(nz_full, cfg.nz_active));
}

void build_var_aux(const Grid& grid, const ReferenceState& ref, const State& state,
                   const Balanced3DVarConfig& cfg, VarAux& aux,
                   const View2D<double>* precomputed_q2m_scale = nullptr) {
    const int nz_full = grid.cfg.nz;
    const int nz = resolve_nz_active(grid, cfg);
    const int ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const int stride = resolve_syn_stride(grid, cfg);
    const int ny_s = (ny + stride - 1) / stride;
    const int nx_s = (nx + stride - 1) / stride;

    aux.nz = nz; aux.nz_full = nz_full; aux.ny = ny; aux.nx = nx; aux.ng = ng;
    aux.ny_s = ny_s; aux.nx_s = nx_s; aux.stride_syn = stride;
    aux.n_passes = 2;
    aux.pass2_meso_mode = cfg.pass2_meso_mode;
    aux.enable_stability_lz = cfg.enable_stability_lz;
    aux.dx = grid.cfg.dx; aux.dy = grid.cfg.dy;
    aux.dx_s = (nx * grid.cfg.dx) / static_cast<double>(nx_s);
    aux.dy_s = (ny * grid.cfg.dy) / static_cast<double>(ny_s);

    aux.a_th  = View3D<double>("var3d.a_th", nz, ny_s, nx_s);
    aux.a_qv  = View3D<double>("var3d.a_qv", nz, ny_s, nx_s);
    aux.h_hyd = View3D<double>("var3d.h_hyd", nz, ny_s, nx_s);
    if (!cfg.pass2_meso_mode) {
        aux.c_geo  = View3D<double>("var3d.c_geo", nz, ny_s, nx_s);
        aux.rho_dz = View3D<double>("var3d.rho_dz", nz, ny_s, nx_s);
    } else {
        aux.c_geo  = View3D<double>{};
        aux.rho_dz = View3D<double>{};
    }
    aux.w_m0  = View3D<double>("var3d.w_m0", nz, ny_s, nx_s);
    aux.qv_z_scale = View1D<double>("var3d.qv_z_scale", nz);
    {
        auto h_qz  = Kokkos::create_mirror_view(aux.qv_z_scale);
        auto h_thb = ref.host_theta_bar();
        auto h_pib = ref.host_pi_bar();
        const int jc = ng + ny / 2, ic = ng + nx / 2;
        const double cp_rd_q = double(phys::cp) / double(phys::Rd);
        const double p0_q = double(phys::p0);
        auto ref_qsat = [&](int k) {
            const double pi_k = std::max(0.05, static_cast<double>(h_pib(k, jc, ic)));
            const double T_k  = std::max(180.0, static_cast<double>(h_thb(k, jc, ic)) * pi_k);
            const double p_k  = p0_q * std::pow(pi_k, cp_rd_q);
            const double es   = 610.94 * std::exp(17.625 * (T_k - 273.15) / std::max(30.0, T_k - 30.11));
            return std::max(1.0e-6, 0.622 * es / std::max(100.0, p_k - es));
        };
        const double qs0 = ref_qsat(0);
        double prev_qz = 1.0;
        for (int k = 0; k < nz; ++k) {
            const double frac = ref_qsat(k) / std::max(1.0e-6, qs0);
            // v5.3.4 P0-D1: lower B_stat qv_z_scale floor 0.03 -> 0.003 with monotonic
            // stratospheric guard to prevent upper-trop WV prior variance explosion.
            const double capped = std::min(prev_qz, std::min(1.0, frac));
            h_qz(k) = std::max(0.003, capped);
            prev_qz = capped;
        }
        Kokkos::deep_copy(aux.qv_z_scale, h_qz);
    }
    aux.cx_sfc = View2D<double>("var3d.cx_sfc", ny, std::max(1, nx - 1));
    aux.cy_sfc = View2D<double>("var3d.cy_sfc", std::max(1, ny - 1), nx);
    if (precomputed_q2m_scale != nullptr &&
        precomputed_q2m_scale->extent_int(0) == ny &&
        precomputed_q2m_scale->extent_int(1) == nx) {
        aux.q2m_scale = *precomputed_q2m_scale;
    } else {
        compute_q2m_prior_scale_gpu(grid, ref, state, cfg.bg_sigma_q2m, aux.q2m_scale);
    }
    aux.is_near_sfc_k = View1D<int>("var3d.near_sfc_k", nz);
    {
        auto h_ns = Kokkos::create_mirror_view(aux.is_near_sfc_k);
        auto h_zs = grid.host_z_s();
        auto h_zw = grid.host_z_w();
        const int jc = ng + ny / 2, ic = ng + nx / 2;
        const double z0_c = static_cast<double>(h_zw(0, jc, ic));
        for (int k = 0; k < nz; ++k) {
            const double z_agl_k = static_cast<double>(h_zs(k, jc, ic)) - z0_c;
            h_ns(k) = (k == 0 || z_agl_k <= 1000.0) ? 1 : 0;
        }
        Kokkos::deep_copy(aux.is_near_sfc_k, h_ns);
    }

    const double denom_p = 4.0 * static_cast<double>(aux.n_passes);
    aux.beta_syn_x = (nx_s > 1) ? ((cfg.syn_horiz_loc_m * cfg.syn_horiz_loc_m) / (denom_p * aux.dx_s * aux.dx_s)) : 0.0;
    aux.beta_syn_y = (ny_s > 1) ? ((cfg.syn_horiz_loc_m * cfg.syn_horiz_loc_m) / (denom_p * aux.dy_s * aux.dy_s)) : 0.0;
    aux.lz2_d      = (cfg.syn_vert_loc_m * cfg.syn_vert_loc_m) / denom_p;
    const double lz_wind_m = (cfg.syn_vert_loc_wind_m > 0.0) ? cfg.syn_vert_loc_wind_m : cfg.syn_vert_loc_m;
    aux.lz2_wind_d = (lz_wind_m * lz_wind_m) / denom_p;
    const double bsx = (nx > 1) ? ((cfg.sfc_horiz_loc_m * cfg.sfc_horiz_loc_m) / (denom_p * aux.dx * aux.dx)) : 0.0;
    const double bsy = (ny > 1) ? ((cfg.sfc_horiz_loc_m * cfg.sfc_horiz_loc_m) / (denom_p * aux.dy * aux.dy)) : 0.0;
    aux.beta_sfc_x = bsx;
    aux.beta_sfc_y = bsy;

    // P2-DA1: Exact per-level 1/sqrt(diag(L_z)_k) normalization on stretched 60L vertical grid
    aux.norm_syn_z      = View1D<double>("var3d.norm_syn_z", std::max(1, nz));
    aux.norm_syn_z_wind = View1D<double>("var3d.norm_syn_z_wind", std::max(1, nz));
    {
        auto h_nz_th = Kokkos::create_mirror_view(aux.norm_syn_z);
        auto h_nz_w  = Kokkos::create_mirror_view(aux.norm_syn_z_wind);
        for (int k = 0; k < nz; ++k) { h_nz_th(k) = 1.0; h_nz_w(k) = 1.0; }
        if (nz > 1) {
            auto h_zs = grid.host_z_s();
            const int jc = ng + ny / 2, ic = ng + nx / 2;
            std::vector<double> wz(static_cast<size_t>(nz - 1), 0.0);
            std::vector<double> wz_w(static_cast<size_t>(nz - 1), 0.0);
            for (int k = 0; k < nz - 1; ++k) {
                const double dz_k = std::max(10.0, std::abs(static_cast<double>(h_zs(k + 1, jc, ic) - h_zs(k, jc, ic))));
                wz[static_cast<size_t>(k)]   = aux.lz2_d / (dz_k * dz_k);
                wz_w[static_cast<size_t>(k)] = aux.lz2_wind_d / (dz_k * dz_k);
            }
            auto compute_per_level_z_norm = [&](const std::vector<double>& wv, auto& h_out) {
                std::vector<double> cp(static_cast<size_t>(nz), 0.0), id(static_cast<size_t>(nz), 1.0);
                id[0] = 1.0 / (1.0 + wv[0]);
                cp[0] = -wv[0] * id[0];
                for (int k = 1; k < nz; ++k) {
                    const double wl = wv[static_cast<size_t>(k - 1)];
                    const double wr = (k < nz - 1) ? wv[static_cast<size_t>(k)] : 0.0;
                    id[static_cast<size_t>(k)] = 1.0 / (1.0 + wl + wr + wl * cp[static_cast<size_t>(k - 1)]);
                    cp[static_cast<size_t>(k)] = -wr * id[static_cast<size_t>(k)];
                }
                std::vector<double> v(static_cast<size_t>(nz), 0.0);
                for (int k0 = 0; k0 < nz; ++k0) {
                    std::fill(v.begin(), v.end(), 0.0);
                    v[static_cast<size_t>(k0)] = 1.0;
                    for (int p = 0; p < aux.n_passes; ++p) {
                        v[0] *= id[0];
                        for (int k = 1; k < nz; ++k) {
                            v[static_cast<size_t>(k)] =
                                (v[static_cast<size_t>(k)] + wv[static_cast<size_t>(k - 1)] * v[static_cast<size_t>(k - 1)]) *
                                id[static_cast<size_t>(k)];
                        }
                        for (int k = nz - 2; k >= 0; --k) {
                            v[static_cast<size_t>(k)] -= cp[static_cast<size_t>(k)] * v[static_cast<size_t>(k + 1)];
                        }
                    }
                    double s2 = 0.0;
                    for (int k = 0; k < nz; ++k) s2 += v[static_cast<size_t>(k)] * v[static_cast<size_t>(k)];
                    h_out(k0) = (s2 > 1.0e-30) ? (1.0 / std::sqrt(s2)) : 1.0;
                }
            };
            if (aux.lz2_d > 0.0) compute_per_level_z_norm(wz, h_nz_th);
            if (aux.lz2_wind_d > 0.0) compute_per_level_z_norm(wz_w, h_nz_w);
        }
        Kokkos::deep_copy(aux.norm_syn_z, h_nz_th);
        Kokkos::deep_copy(aux.norm_syn_z_wind, h_nz_w);
    }

    const double sc_3d  = std::sqrt(std::max(0.0, cfg.cascade_3d_var_frac));
    const double sc_sfc = std::sqrt(std::max(0.0, cfg.cascade_sfc_var_frac));
    aux.scale_ps     = cfg.pass2_meso_mode ? 0.0 : cfg.bg_sigma_ps_pi;
    aux.scale_f3[0]  = cfg.bg_sigma_theta_k * sc_3d;
    aux.scale_f3[1]  = cfg.bg_sigma_qv * sc_3d;
    aux.scale_f3[2]  = cfg.bg_sigma_uv_unb * sc_3d;
    aux.scale_f3[3]  = cfg.bg_sigma_uv_unb * sc_3d;
    aux.scale_sfc[0] = cfg.bg_sigma_t2m_k * sc_sfc;
    aux.scale_sfc[1] = cfg.bg_sigma_q2m * sc_sfc;
    aux.scale_sfc[2] = cfg.bg_sigma_uv10 * sc_sfc;
    aux.scale_sfc[3] = cfg.bg_sigma_uv10 * sc_sfc;

    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double rv_m1  = double(phys::rv_rd_m1);
    const double g_cp   = double(phys::g) / double(phys::cp);
    const double cp_d   = double(phys::cp);
    const double geo_w  = cfg.pass2_meso_mode ? 0.0 : cfg.geo_balance_w;
    const double f_min  = std::max(1.0e-6, cfg.f_min_s);
    const double z_top_m = std::max(1000.0, grid.cfg.z_top);
    const double z_geo_lo = 0.55 * z_top_m;
    const double z_geo_hi = 0.85 * z_top_m;
    const double inv_dx = (aux.dx > 0.0) ? (1.0 / aux.dx) : 0.0;
    const double inv_dy = (aux.dy > 0.0) ? (1.0 / aux.dy) : 0.0;

    auto z_s = grid.z_s; auto z_w = grid.z_w; auto dz_s = grid.dz_s; auto h_topo = grid.h_topo;
    auto msf = grid.msf; auto cor = grid.coriolis;
    auto thbar = ref.theta_bar; auto pibar = ref.pi_bar; auto thvbar = ref.thetav_bar; auto rhobar = ref.rho_bar;
    auto thp = state.theta_p; auto qv = state.qv;
    auto a_th = aux.a_th; auto a_qv = aux.a_qv; auto h_hyd = aux.h_hyd; auto c_geo = aux.c_geo;
    auto rho_dz = aux.rho_dz; auto w_m0 = aux.w_m0;
    const bool fill_c_geo = (c_geo.size() > 0);
    const bool fill_rho_dz = (rho_dz.size() > 0);
    const double gamma_rd = double(phys::gamma) * double(phys::Rd);

    Kokkos::parallel_for(
        "var3d.build_aux_syn", make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int js, int is) {
            const int gj = ng + syn_to_fine_idx(js, ny, ny_s);
            const int gi = ng + syn_to_fine_idx(is, nx, nx_s);
            const double f_raw = static_cast<double>(cor(gj, gi));
            const double abs_f = Kokkos::abs(f_raw);
            const double f_eff = ((f_raw < 0.0) ? -1.0 : 1.0) * Kokkos::max(abs_f, f_min);
            const double tau_lat = Kokkos::min(1.0, abs_f / 7.5e-5);
            const double hx = (nx > 1) ? 0.5 * (static_cast<double>(h_topo(gj, gi + 1)) -
                                                static_cast<double>(h_topo(gj, gi - 1))) * inv_dx : 0.0;
            const double hy = (ny > 1) ? 0.5 * (static_cast<double>(h_topo(gj + 1, gi)) -
                                                static_cast<double>(h_topo(gj - 1, gi))) * inv_dy : 0.0;
            const double tau_slope = 1.0 / (1.0 + (hx * hx + hy * hy) / (0.02 * 0.02));
            const double m_val = static_cast<double>(msf(gj, gi));
            const double z0_w  = static_cast<double>(z_w(0, gj, gi));

            double w_m0_sum = 0.0;
            double thv_bg_prev = 150.0;
            for (int k = 0; k < nz; ++k) {
                double thp_m = 0.0, qv_m = 0.0;
                for (int e = 0; e < ne; ++e) {
                    thp_m += static_cast<double>(thp(e, k, gj, gi));
                    qv_m  += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                }
                const double th_b = Kokkos::max(150.0, static_cast<double>(thbar(k, gj, gi)) + thp_m * inv_ne);
                const double thvb = Kokkos::max(150.0, static_cast<double>(thvbar(k, gj, gi)));
                const double a_th_k = 1.0 + rv_m1 * (qv_m * inv_ne);
                const double thv_bg = Kokkos::max(150.0, th_b * a_th_k);
                a_th(k, js, is) = a_th_k;
                a_qv(k, js, is) = rv_m1 * th_b;
                const double rdz = static_cast<double>(rhobar(k, gj, gi)) * static_cast<double>(dz_s(k, gj, gi));
                if (fill_rho_dz) rho_dz(k, js, is) = rdz;
                const double pib_k = Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)));
                const double cs2_k = Kokkos::max(1.0e4, gamma_rd * thvb * pib_k);
                const double wm_k  = Kokkos::max(0.0, rdz * thvb * thvb / cs2_k);
                w_m0(k, js, is) = wm_k;
                w_m0_sum += wm_k;
                if (fill_c_geo) {
                    const double z_agl = Kokkos::max(0.0, static_cast<double>(z_s(k, gj, gi)) - z0_w);
                    const double tau_pbl = Kokkos::min(1.0, z_agl / 1000.0);
                    double tau_top = 1.0;
                    if (z_agl > z_geo_lo) {
                        const double ft = Kokkos::min(1.0, (z_agl - z_geo_lo) / Kokkos::max(1.0, z_geo_hi - z_geo_lo));
                        const double ct = Kokkos::cos(0.5 * 3.14159265358979323846 * ft);
                        tau_top = ct * ct;
                    }
                    c_geo(k, js, is) = geo_w * tau_lat * tau_slope * tau_pbl * tau_top * (cp_d * thvb / f_eff) * m_val;
                }
                if (k == 0) {
                    h_hyd(0, js, is) = 0.0;
                } else {
                    const double dz_k = static_cast<double>(z_s(k, gj, gi) - z_s(k - 1, gj, gi));
                    const double thv_bg_m = Kokkos::max(150.0, 0.5 * (thv_bg_prev + thv_bg));
                    h_hyd(k, js, is) = 0.5 * (g_cp / (thv_bg_m * thv_bg_m)) * dz_k;
                }
                thv_bg_prev = thv_bg;
            }
            const bool valid_wm0 = (w_m0_sum > 1.0e-30);
            const double inv_wm0 = valid_wm0 ? (1.0 / w_m0_sum) : (1.0 / static_cast<double>(Kokkos::max(1, nz)));
            for (int k = 0; k < nz; ++k) {
                w_m0(k, js, is) = valid_wm0 ? (w_m0(k, js, is) * inv_wm0) : inv_wm0;
            }
        });

    // Optional column-specific self-adjoint stability-aware vertical localization L_z(PBLH, Ri_b)
    // Stores compact FP32 edge conductances wz_3d(nz-1, ny_s, nx_s) & exact per-node diagonal
    // normalization norm_z_3d(nz, ny_s, nx_s) so <B^{1/2} x, y> == <x, B^{1/2 T} y> to < 1e-14.
    if (cfg.enable_stability_lz && nz > 1) {
        aux.wz_3d     = View3D<float>("var3d.wz_3d", nz - 1, ny_s, nx_s);
        aux.norm_z_3d = View3D<float>("var3d.norm_z_3d", nz, ny_s, nx_s);
        auto wz3   = aux.wz_3d;
        auto nz3   = aux.norm_z_3d;
        auto u_v   = state.u;
        auto v_v   = state.v;
        auto pblh  = state.sfc.pblh;
        const bool has_pblh = (pblh.size() > 0 &&
                               pblh.extent_int(0) >= ne &&
                               pblh.extent_int(1) >= ny + 2 * ng &&
                               pblh.extent_int(2) >= nx + 2 * ng);
        const double g_acc = double(phys::g);
        const int np_z = aux.n_passes;

        Kokkos::parallel_for(
            "var3d.build_stab_lz_edges", make_policy_2d(ny_s, nx_s),
            KOKKOS_LAMBDA(int js, int is) {
                const int gj = ng + syn_to_fine_idx(js, ny, ny_s);
                const int gi = ng + syn_to_fine_idx(is, nx, nx_s);
                const double z0_w = static_cast<double>(z_w(0, gj, gi));
                double pblh_sum = 0.0;
                if (has_pblh) {
                    for (int e = 0; e < ne; ++e) pblh_sum += static_cast<double>(pblh(e, gj, gi));
                }
                const double pblh_raw = has_pblh ? (pblh_sum * inv_ne) : 500.0;
                const double pblh_col = Kokkos::isfinite(pblh_raw)
                                            ? Kokkos::max(100.0, Kokkos::min(2500.0, pblh_raw))
                                            : 500.0;

                double thv_prev = 280.0, u_prev = 0.0, v_prev = 0.0;
                for (int k = 0; k < nz; ++k) {
                    double thp_m = 0.0, qv_m = 0.0, u_m = 0.0, v_m = 0.0;
                    for (int e = 0; e < ne; ++e) {
                        thp_m += static_cast<double>(thp(e, k, gj, gi));
                        qv_m  += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                        u_m   += 0.5 * static_cast<double>(u_v(e, k, gj, gi) + u_v(e, k, gj, gi + 1));
                        v_m   += 0.5 * static_cast<double>(v_v(e, k, gj, gi) + v_v(e, k, gj + 1, gi));
                    }
                    const double th_k = Kokkos::max(150.0, static_cast<double>(thbar(k, gj, gi)) + thp_m * inv_ne);
                    const double thv_k = Kokkos::max(150.0, th_k * (1.0 + rv_m1 * (qv_m * inv_ne)));
                    const double u_k = u_m * inv_ne;
                    const double v_k = v_m * inv_ne;
                    if (k > 0) {
                        const double zk0 = static_cast<double>(z_s(k - 1, gj, gi));
                        const double zk1 = static_cast<double>(z_s(k, gj, gi));
                        const double dz_k = Kokkos::max(10.0, Kokkos::abs(zk1 - zk0));
                        const double z_mid = Kokkos::max(0.0, 0.5 * (zk0 + zk1) - z0_w);
                        const double thv_mid = Kokkos::max(150.0, 0.5 * (thv_prev + thv_k));
                        const double dthv = thv_k - thv_prev;
                        const double du = u_k - u_prev;
                        const double dv = v_k - v_prev;
                        const double ri_b = (g_acc / thv_mid) * (dthv * dz_k) / (du * du + dv * dv + 1.0);
                        const double dthv_dz = dthv / dz_k;

                        double lz_k = 600.0;
                        if (z_mid <= pblh_col) {
                            if (ri_b <= 0.05) {
                                lz_k = Kokkos::max(250.0, Kokkos::min(900.0, 0.45 * pblh_col));
                            } else {
                                const double ri_c = Kokkos::max(0.0, Kokkos::min(2.5, ri_b));
                                lz_k = Kokkos::max(120.0, 600.0 / (1.0 + 4.0 * ri_c));
                            }
                        }
                        double w_edge = (lz_k * lz_k) / (denom_p * dz_k * dz_k);
                        if (Kokkos::abs(z_mid - pblh_col) < 150.0 || (dthv_dz > 0.008 && ri_b > 0.25)) {
                            const double ri_pos = Kokkos::max(0.0, ri_b);
                            const double r_rat  = ri_pos / 0.5;
                            w_edge *= Kokkos::max(0.02, Kokkos::exp(-(r_rat * r_rat)));
                        }
                        wz3(k - 1, js, is) = static_cast<float>(w_edge);
                    }
                    thv_prev = thv_k;
                    u_prev   = u_k;
                    v_prev   = v_k;
                }
            });

        if (nz <= MAX_NZ_VAR) {
            Kokkos::parallel_for(
                "var3d.build_stab_lz_norm", make_policy_2d(ny_s, nx_s),
                KOKKOS_LAMBDA(int js, int is) {
                    double cp_z[MAX_NZ_VAR];
                    double id_z[MAX_NZ_VAR];
                    double vec[MAX_NZ_VAR];
                    const double w0 = static_cast<double>(wz3(0, js, is));
                    id_z[0] = 1.0 / (1.0 + w0);
                    cp_z[0] = -w0 * id_z[0];
                    for (int k = 1; k < nz; ++k) {
                        const double wl = static_cast<double>(wz3(k - 1, js, is));
                        const double wr = (k < nz - 1) ? static_cast<double>(wz3(k, js, is)) : 0.0;
                        id_z[k] = 1.0 / (1.0 + wl + wr + wl * cp_z[k - 1]);
                        cp_z[k] = -wr * id_z[k];
                    }
                    for (int k0 = 0; k0 < nz; ++k0) {
                        for (int k = 0; k < nz; ++k) vec[k] = 0.0;
                        vec[k0] = 1.0;
                        for (int p = 0; p < np_z; ++p) {
                            vec[0] *= id_z[0];
                            for (int k = 1; k < nz; ++k) {
                                const double wl = static_cast<double>(wz3(k - 1, js, is));
                                vec[k] = (vec[k] + wl * vec[k - 1]) * id_z[k];
                            }
                            for (int k = nz - 2; k >= 0; --k) {
                                vec[k] -= cp_z[k] * vec[k + 1];
                            }
                        }
                        double s2 = 0.0;
                        for (int k = 0; k < nz; ++k) s2 += vec[k] * vec[k];
                        nz3(k0, js, is) = static_cast<float>((s2 > 1.0e-30) ? (1.0 / Kokkos::sqrt(s2)) : 1.0);
                    }
                });
        } else {
            Kokkos::deep_copy(aux.norm_z_3d, 1.0f);
        }
    } else {
        aux.wz_3d     = View3D<float>{};
        aux.norm_z_3d = View3D<float>{};
    }

    // W5.4 + v5.3.3 P1-2: Terrain-damped & coastline-blocked symmetric edge conductances.
    // Restrict var_topo_scale damping strictly to near-surface (<= 1 km AGL: cx_syn_sfc + cx_sfc)
    // so aloft 500/300 hPa synoptic analyses are not damped over mountains.
    const bool do_topo     = (cfg.var_topo_scale_m > 0.0);
    const double inv_dh2   = do_topo ? (1.0 / (cfg.var_topo_scale_m * cfg.var_topo_scale_m)) : 0.0;
    const bool coast_block = cfg.var_coast_block;
    const bool split_sfc   = (do_topo || coast_block);
    auto lm = state.sfc.land_mask;

    // 1. Synoptic 2D edge conductances & precomputed read-only Thomas factors (tiny ny_s x nx_s!)
    aux.lm_syn = View2D<int>("var3d.lm_syn", ny_s, nx_s);
    aux.cx_syn = View2D<double>("var3d.cx_syn", ny_s, std::max(1, nx_s - 1));
    aux.cy_syn = View2D<double>("var3d.cy_syn", std::max(1, ny_s - 1), nx_s);
    if (split_sfc) {
        aux.cx_syn_sfc = View2D<double>("var3d.cx_syn_sfc", ny_s, std::max(1, nx_s - 1));
        aux.cy_syn_sfc = View2D<double>("var3d.cy_syn_sfc", std::max(1, ny_s - 1), nx_s);
    } else {
        aux.cx_syn_sfc = aux.cx_syn;
        aux.cy_syn_sfc = aux.cy_syn;
    }
    const double bx_syn = aux.beta_syn_x;
    const double by_syn = aux.beta_syn_y;
    auto lm_syn = aux.lm_syn;
    auto cx_syn = aux.cx_syn; auto cy_syn = aux.cy_syn;
    auto cx_syn_s = aux.cx_syn_sfc; auto cy_syn_s = aux.cy_syn_sfc;
    Kokkos::parallel_for(
        "var3d.build_syn_edges", make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int js, int is) {
            const int gj0 = ng + syn_to_fine_idx(js, ny, ny_s);
            const int gi0 = ng + syn_to_fine_idx(is, nx, nx_s);
            const double h0 = static_cast<double>(h_topo(gj0, gi0));
            const bool l0   = (static_cast<double>(lm(gj0, gi0)) >= 0.5);
            lm_syn(js, is)  = l0 ? 1 : 0;
            if (is < nx_s - 1) {
                cx_syn(js, is) = bx_syn;
                if (split_sfc) {
                    const int gi1 = ng + syn_to_fine_idx(is + 1, nx, nx_s);
                    const double dh = static_cast<double>(h_topo(gj0, gi1)) - h0;
                    const double w_topo = do_topo ? (bx_syn * Kokkos::exp(-dh * dh * inv_dh2)) : bx_syn;
                    const bool l1 = (static_cast<double>(lm(gj0, gi1)) >= 0.5);
                    cx_syn_s(js, is) = (!coast_block || (l0 == l1)) ? w_topo : 0.0;
                }
            }
            if (js < ny_s - 1) {
                cy_syn(js, is) = by_syn;
                if (split_sfc) {
                    const int gj1 = ng + syn_to_fine_idx(js + 1, ny, ny_s);
                    const double dh = static_cast<double>(h_topo(gj1, gi0)) - h0;
                    const double w_topo = do_topo ? (by_syn * Kokkos::exp(-dh * dh * inv_dh2)) : by_syn;
                    const bool l1 = (static_cast<double>(lm(gj1, gi0)) >= 0.5);
                    cy_syn_s(js, is) = (!coast_block || (l0 == l1)) ? w_topo : 0.0;
                }
            }
        });
    precompute_2d_thomas_x(ny_s, nx_s, aux.cx_syn, aux.cp_syn_x, aux.id_syn_x);
    precompute_2d_thomas_y(ny_s, nx_s, aux.cy_syn, aux.cp_syn_y, aux.id_syn_y);
    const double gx_syn = (nx_s > 1) ? compute_1d_norm_weights(std::vector<double>(static_cast<size_t>(nx_s - 1), aux.beta_syn_x), aux.n_passes) : 1.0;
    const double gy_syn = (ny_s > 1) ? compute_1d_norm_weights(std::vector<double>(static_cast<size_t>(ny_s - 1), aux.beta_syn_y), aux.n_passes) : 1.0;
    aux.norm_syn_x = View2D<double>("var3d.norm_syn_x", std::max(1, ny_s), std::max(1, nx_s));
    aux.norm_syn_y = View2D<double>("var3d.norm_syn_y", std::max(1, ny_s), std::max(1, nx_s));
    Kokkos::deep_copy(aux.norm_syn_x, gx_syn);
    Kokkos::deep_copy(aux.norm_syn_y, gy_syn);
    if (split_sfc) {
        precompute_2d_thomas_x(ny_s, nx_s, aux.cx_syn_sfc, aux.cp_syn_x_sfc, aux.id_syn_x_sfc);
        precompute_2d_thomas_y(ny_s, nx_s, aux.cy_syn_sfc, aux.cp_syn_y_sfc, aux.id_syn_y_sfc);
        // Normalize interior coastline/terrain block variance amplification relative to the unblocked
        // 1D synoptic profile so outer box boundaries never distort geostrophic d(pi)/dx -> v_geo.
        View2D<double> raw_unif_x, raw_unif_y;
        compute_2d_marginal_norm_x(1, nx_s, aux.n_passes, aux.beta_syn_x,
                                   aux.cx_syn, aux.cp_syn_x, aux.id_syn_x, raw_unif_x);
        compute_2d_marginal_norm_y(ny_s, 1, aux.n_passes, aux.beta_syn_y,
                                   aux.cy_syn, aux.cp_syn_y, aux.id_syn_y, raw_unif_y);
        compute_2d_marginal_norm_x(ny_s, nx_s, aux.n_passes, aux.beta_syn_x,
                                   aux.cx_syn_sfc, aux.cp_syn_x_sfc, aux.id_syn_x_sfc, aux.norm_syn_x_sfc);
        compute_2d_marginal_norm_y(ny_s, nx_s, aux.n_passes, aux.beta_syn_y,
                                   aux.cy_syn_sfc, aux.cp_syn_y_sfc, aux.id_syn_y_sfc, aux.norm_syn_y_sfc);
        auto nxs = aux.norm_syn_x_sfc;
        auto nys = aux.norm_syn_y_sfc;
        Kokkos::parallel_for(
            "var3d.rel_syn_sfc_norm", make_policy_2d(ny_s, nx_s),
            KOKKOS_LAMBDA(int js, int is) {
                nxs(js, is) = gx_syn * (nxs(js, is) / Kokkos::max(1.0e-12, raw_unif_x(0, is)));
                nys(js, is) = gy_syn * (nys(js, is) / Kokkos::max(1.0e-12, raw_unif_y(js, 0)));
            });
    } else {
        aux.cp_syn_x_sfc   = aux.cp_syn_x;   aux.id_syn_x_sfc   = aux.id_syn_x;
        aux.cp_syn_y_sfc   = aux.cp_syn_y;   aux.id_syn_y_sfc   = aux.id_syn_y;
        aux.norm_syn_x_sfc = aux.norm_syn_x; aux.norm_syn_y_sfc = aux.norm_syn_y;
    }

    // 2. Native 2D symmetric mask-aware & elevation-barrier surface edge conductances,
    //    Thomas factors, coalesced transposed X-factors, and Joint-2D marginal norm.
    //    Reused zero-copy across legs when cfg.sfc_var_cache matches static geometry & scales.
    bool sfc_cache_hit = false;
    uint64_t geom_hash = 0ULL;
    if (cfg.sfc_var_cache != nullptr) {
        geom_hash = compute_sfc_geom_hash_gpu(ny, nx, ng, lm, h_topo);
        const StaticSfcVarCache& sc = *cfg.sfc_var_cache;
        if (sc.valid &&
            sc.ny == ny && sc.nx == nx && sc.n_passes == aux.n_passes &&
            sc.dx == aux.dx && sc.dy == aux.dy &&
            sc.sfc_horiz_loc_m == cfg.sfc_horiz_loc_m &&
            sc.var_topo_scale_m == cfg.var_topo_scale_m &&
            sc.var_coast_block == cfg.var_coast_block &&
            sc.geom_hash == geom_hash &&
            sc.norm_sfc_2d.extent_int(0) == ny && sc.norm_sfc_2d.extent_int(1) == nx) {
            aux.cx_sfc      = sc.cx_sfc;
            aux.cy_sfc      = sc.cy_sfc;
            aux.cp_sfc_x    = sc.cp_sfc_x;
            aux.id_sfc_x    = sc.id_sfc_x;
            aux.cp_sfc_y    = sc.cp_sfc_y;
            aux.id_sfc_y    = sc.id_sfc_y;
            aux.cx_sfc_T    = sc.cx_sfc_T;
            aux.cp_sfc_x_T  = sc.cp_sfc_x_T;
            aux.id_sfc_x_T  = sc.id_sfc_x_T;
            aux.norm_sfc_2d = sc.norm_sfc_2d;
            ++cfg.sfc_var_cache->hits;
            sfc_cache_hit = true;
        }
    }
    if (!sfc_cache_hit) {
        auto cx_sfc = aux.cx_sfc; auto cy_sfc = aux.cy_sfc;
        Kokkos::parallel_for(
            "var3d.build_aux_sfc", make_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                const int gj = ng + j, gi = ng + i;
                const bool l0 = (static_cast<double>(lm(gj, gi)) >= 0.5);
                if (i < nx - 1) {
                    const bool l1 = (static_cast<double>(lm(gj, gi + 1)) >= 0.5);
                    const bool allow = (!coast_block) || (l0 == l1);
                    const double dh = static_cast<double>(h_topo(gj, gi + 1) - h_topo(gj, gi));
                    const double tf = do_topo ? Kokkos::exp(-dh * dh * inv_dh2) : 1.0;
                    cx_sfc(j, i) = allow ? (bsx * tf) : 0.0;
                }
                if (j < ny - 1) {
                    const bool l1 = (static_cast<double>(lm(gj + 1, gi)) >= 0.5);
                    const bool allow = (!coast_block) || (l0 == l1);
                    const double dh = static_cast<double>(h_topo(gj + 1, gi) - h_topo(gj, gi));
                    const double tf = do_topo ? Kokkos::exp(-dh * dh * inv_dh2) : 1.0;
                    cy_sfc(j, i) = allow ? (bsy * tf) : 0.0;
                }
            });
        precompute_2d_thomas_x(ny, nx, aux.cx_sfc, aux.cp_sfc_x, aux.id_sfc_x);
        precompute_2d_thomas_y(ny, nx, aux.cy_sfc, aux.cp_sfc_y, aux.id_sfc_y);
        if (nx > 1 && aux.beta_sfc_x > 0.0) {
            transpose_2d_gpu(aux.cx_sfc, aux.cx_sfc_T);
            transpose_2d_gpu(aux.cp_sfc_x, aux.cp_sfc_x_T);
            transpose_2d_gpu(aux.id_sfc_x, aux.id_sfc_x_T);
        }
        compute_2d_joint_norm_interleaved_sfc(ny, nx, aux.n_passes, aux.beta_sfc_x, aux.beta_sfc_y,
                                              aux.cx_sfc, aux.cp_sfc_x, aux.id_sfc_x,
                                              aux.cy_sfc, aux.cp_sfc_y, aux.id_sfc_y,
                                              aux.norm_sfc_2d);
        if (cfg.sfc_var_cache != nullptr) {
            StaticSfcVarCache& sc = *cfg.sfc_var_cache;
            sc.valid            = true;
            sc.ny               = ny;
            sc.nx               = nx;
            sc.n_passes         = aux.n_passes;
            sc.dx               = aux.dx;
            sc.dy               = aux.dy;
            sc.sfc_horiz_loc_m  = cfg.sfc_horiz_loc_m;
            sc.var_topo_scale_m = cfg.var_topo_scale_m;
            sc.var_coast_block  = cfg.var_coast_block;
            sc.geom_hash        = geom_hash;
            sc.cx_sfc           = aux.cx_sfc;
            sc.cy_sfc           = aux.cy_sfc;
            sc.cp_sfc_x         = aux.cp_sfc_x;
            sc.id_sfc_x         = aux.id_sfc_x;
            sc.cp_sfc_y         = aux.cp_sfc_y;
            sc.id_sfc_y         = aux.id_sfc_y;
            sc.cx_sfc_T         = aux.cx_sfc_T;
            sc.cp_sfc_x_T       = aux.cp_sfc_x_T;
            sc.id_sfc_x_T       = aux.id_sfc_x_T;
            sc.norm_sfc_2d      = aux.norm_sfc_2d;
            ++sc.misses;
        }
    }
    if (nx > 1 && aux.beta_sfc_x > 0.0) {
        aux.sfc_T = View3D<double>("var3d.sfc_T", 4, nx, ny);
    }
}

// Unified 3D self-adjoint implicit Thomas smoother for all 4 synoptic fields (f3: (4, nz, ny_s, nx_s))
// Axis: 0 = X (D_x S_x forward, S_x D_x adjoint), 1 = Y (D_y S_y forward, S_y D_y adjoint), 2 = Z
template <int Axis>
void smooth_f3_axis_inplace(const View4D<double>& f3, const VarAux& aux, const Grid& grid, bool adj = false) {
    (void)adj;
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s, ny = aux.ny, nx = aux.nx, ng = aux.ng;
    const int np = aux.n_passes;
    if constexpr (Axis == 0) {
        if (nx_s <= 1 || aux.beta_syn_x <= 0.0) return;
        auto cx_a = aux.cx_syn;     auto cp_a = aux.cp_syn_x;     auto id_a = aux.id_syn_x;     auto nx_a = aux.norm_syn_x;
        auto cx_s = aux.cx_syn_sfc; auto cp_s = aux.cp_syn_x_sfc; auto id_s = aux.id_syn_x_sfc; auto nx_s_v = aux.norm_syn_x_sfc;
        auto near_k = aux.is_near_sfc_k;
        Kokkos::parallel_for(
            "var3d.sm3_x", make_policy_3d({0, 0, 0}, {4, nz, ny_s}),
            KOKKOS_LAMBDA(int c, int k, int j) {
                const bool ns = (near_k(k) != 0);
                if (adj) {
                    for (int i = 0; i < nx_s; ++i) {
                        f3(c, k, j, i) *= (ns ? nx_s_v(j, i) : nx_a(j, i));
                    }
                }
                for (int p = 0; p < np; ++p) {
                    f3(c, k, j, 0) *= (ns ? id_s(j, 0) : id_a(j, 0));
                    for (int i = 1; i < nx_s; ++i) {
                        const double wl = ns ? cx_s(j, i - 1) : cx_a(j, i - 1);
                        const double id = ns ? id_s(j, i)     : id_a(j, i);
                        f3(c, k, j, i) = (f3(c, k, j, i) + wl * f3(c, k, j, i - 1)) * id;
                    }
                    for (int i = nx_s - 2; i >= 0; --i) {
                        const double cp = ns ? cp_s(j, i) : cp_a(j, i);
                        f3(c, k, j, i) -= cp * f3(c, k, j, i + 1);
                    }
                }
                if (!adj) {
                    for (int i = 0; i < nx_s; ++i) {
                        f3(c, k, j, i) *= (ns ? nx_s_v(j, i) : nx_a(j, i));
                    }
                }
            });
    } else if constexpr (Axis == 1) {
        if (ny_s <= 1 || aux.beta_syn_y <= 0.0) return;
        auto cy_a = aux.cy_syn;     auto cp_a = aux.cp_syn_y;     auto id_a = aux.id_syn_y;     auto ny_a = aux.norm_syn_y;
        auto cy_s = aux.cy_syn_sfc; auto cp_s = aux.cp_syn_y_sfc; auto id_s = aux.id_syn_y_sfc; auto ny_s_v = aux.norm_syn_y_sfc;
        auto near_k = aux.is_near_sfc_k;
        Kokkos::parallel_for(
            "var3d.sm3_y", make_policy_3d({0, 0, 0}, {4, nz, nx_s}),
            KOKKOS_LAMBDA(int c, int k, int i) {
                const bool ns = (near_k(k) != 0);
                if (adj) {
                    for (int j = 0; j < ny_s; ++j) {
                        f3(c, k, j, i) *= (ns ? ny_s_v(j, i) : ny_a(j, i));
                    }
                }
                for (int p = 0; p < np; ++p) {
                    f3(c, k, 0, i) *= (ns ? id_s(0, i) : id_a(0, i));
                    for (int j = 1; j < ny_s; ++j) {
                        const double wl = ns ? cy_s(j - 1, i) : cy_a(j - 1, i);
                        const double id = ns ? id_s(j, i)     : id_a(j, i);
                        f3(c, k, j, i) = (f3(c, k, j, i) + wl * f3(c, k, j - 1, i)) * id;
                    }
                    for (int j = ny_s - 2; j >= 0; --j) {
                        const double cp = ns ? cp_s(j, i) : cp_a(j, i);
                        f3(c, k, j, i) -= cp * f3(c, k, j + 1, i);
                    }
                }
                if (!adj) {
                    for (int j = 0; j < ny_s; ++j) {
                        f3(c, k, j, i) *= (ns ? ny_s_v(j, i) : ny_a(j, i));
                    }
                }
            });
    } else {
        if (nz <= 1) return;
        if (aux.enable_stability_lz && aux.wz_3d.size() > 0 && aux.norm_z_3d.size() > 0) {
            auto wz3 = aux.wz_3d;
            auto nz3 = aux.norm_z_3d;
            if (adj) {
                Kokkos::parallel_for(
                    "var3d.sm3_z_stab_dadj", make_policy_4d({0, 0, 0, 0}, {4, nz, ny_s, nx_s}),
                    KOKKOS_LAMBDA(int c, int k, int js, int is) {
                        f3(c, k, js, is) *= static_cast<double>(nz3(k, js, is));
                    });
            }
            if (nz <= MAX_NZ_VAR) {
                for (int p = 0; p < np; ++p) {
                    Kokkos::parallel_for(
                        "var3d.sm3_z_stab", make_policy_3d({0, 0, 0}, {4, ny_s, nx_s}),
                        KOKKOS_LAMBDA(int c, int js, int is) {
                            double cp_z[MAX_NZ_VAR];
                            double wr_prev = static_cast<double>(wz3(0, js, is));
                            const double a0 = 1.0 + wr_prev;
                            cp_z[0] = -wr_prev / a0;
                            f3(c, 0, js, is) /= a0;
                            for (int k = 1; k < nz; ++k) {
                                const double wl = wr_prev;
                                const double wr = (k < nz - 1) ? static_cast<double>(wz3(k, js, is)) : 0.0;
                                const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp_z[k - 1]);
                                cp_z[k] = -wr * inv_d;
                                f3(c, k, js, is) = (f3(c, k, js, is) + wl * f3(c, k - 1, js, is)) * inv_d;
                                wr_prev = wr;
                            }
                            for (int k = nz - 2; k >= 0; --k)
                                f3(c, k, js, is) -= cp_z[k] * f3(c, k + 1, js, is);
                        });
                }
            } else {
                View3D<double> cp_z_fb("var3d.cpz_stab_fb", nz, ny_s, nx_s);
                for (int c = 0; c < 4; ++c) {
                    for (int p = 0; p < np; ++p) {
                        Kokkos::parallel_for(
                            "var3d.sm3_z_stab_fb", make_policy_2d(ny_s, nx_s),
                            KOKKOS_LAMBDA(int js, int is) {
                                double wr_prev = static_cast<double>(wz3(0, js, is));
                                const double a0 = 1.0 + wr_prev;
                                cp_z_fb(0, js, is) = -wr_prev / a0;
                                f3(c, 0, js, is) /= a0;
                                for (int k = 1; k < nz; ++k) {
                                    const double wl = wr_prev;
                                    const double wr = (k < nz - 1) ? static_cast<double>(wz3(k, js, is)) : 0.0;
                                    const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp_z_fb(k - 1, js, is));
                                    cp_z_fb(k, js, is) = -wr * inv_d;
                                    f3(c, k, js, is) = (f3(c, k, js, is) + wl * f3(c, k - 1, js, is)) * inv_d;
                                    wr_prev = wr;
                                }
                                for (int k = nz - 2; k >= 0; --k)
                                    f3(c, k, js, is) -= cp_z_fb(k, js, is) * f3(c, k + 1, js, is);
                            });
                    }
                }
            }
            if (!adj) {
                Kokkos::parallel_for(
                    "var3d.sm3_z_stab_dfwd", make_policy_4d({0, 0, 0, 0}, {4, nz, ny_s, nx_s}),
                    KOKKOS_LAMBDA(int c, int k, int js, int is) {
                        f3(c, k, js, is) *= static_cast<double>(nz3(k, js, is));
                    });
            }
            return;
        }
        if (aux.lz2_d <= 0.0 && aux.lz2_wind_d <= 0.0) return;
        const double lz2_th = aux.lz2_d;
        const double lz2_w  = aux.lz2_wind_d;
        auto z_s   = grid.z_s;
        auto nz_th = aux.norm_syn_z;
        auto nz_w  = aux.norm_syn_z_wind;
        if (adj) {
            Kokkos::parallel_for(
                "var3d.sm3_z_dadj", make_policy_4d({0, 0, 0, 0}, {4, nz, ny_s, nx_s}),
                KOKKOS_LAMBDA(int c, int k, int js, int is) {
                    const double lz2 = (c >= 2) ? lz2_w : lz2_th;
                    if (lz2 <= 0.0) return;
                    f3(c, k, js, is) *= (c >= 2) ? nz_w(k) : nz_th(k);
                });
        }
        if (nz <= MAX_NZ_VAR) {
            for (int p = 0; p < np; ++p) {
                Kokkos::parallel_for(
                    "var3d.sm3_z", make_policy_3d({0, 0, 0}, {4, ny_s, nx_s}),
                    KOKKOS_LAMBDA(int c, int js, int is) {
                        const double lz2 = (c >= 2) ? lz2_w : lz2_th;
                        if (lz2 <= 0.0) return;
                        const int gj = ng + syn_to_fine_idx(js, ny, ny_s);
                        const int gi = ng + syn_to_fine_idx(is, nx, nx_s);
                        double cp_z[MAX_NZ_VAR];
                        const double dz0 = Kokkos::max(10.0, Kokkos::abs(static_cast<double>(z_s(1, gj, gi) - z_s(0, gj, gi))));
                        double wr_prev = lz2 / (dz0 * dz0);
                        const double a0 = 1.0 + wr_prev;
                        cp_z[0] = -wr_prev / a0;
                        f3(c, 0, js, is) /= a0;
                        for (int k = 1; k < nz; ++k) {
                            const double wl = wr_prev;
                            double wr = 0.0;
                            if (k < nz - 1) {
                                const double dzk = Kokkos::max(10.0, Kokkos::abs(static_cast<double>(z_s(k + 1, gj, gi) - z_s(k, gj, gi))));
                                wr = lz2 / (dzk * dzk);
                            }
                            const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp_z[k - 1]);
                            cp_z[k] = -wr * inv_d;
                            f3(c, k, js, is) = (f3(c, k, js, is) + wl * f3(c, k - 1, js, is)) * inv_d;
                            wr_prev = wr;
                        }
                        for (int k = nz - 2; k >= 0; --k)
                            f3(c, k, js, is) -= cp_z[k] * f3(c, k + 1, js, is);
                    });
            }
        } else {
            View3D<double> cp_z_fb("var3d.cpz_fb", nz, ny_s, nx_s);
            for (int c = 0; c < 4; ++c) {
                const double lz2 = (c >= 2) ? lz2_w : lz2_th;
                if (lz2 <= 0.0) continue;
                for (int p = 0; p < np; ++p) {
                    Kokkos::parallel_for(
                        "var3d.sm3_z_fb", make_policy_2d(ny_s, nx_s),
                        KOKKOS_LAMBDA(int js, int is) {
                            const int gj = ng + syn_to_fine_idx(js, ny, ny_s);
                            const int gi = ng + syn_to_fine_idx(is, nx, nx_s);
                            const double dz0 = Kokkos::max(10.0, Kokkos::abs(static_cast<double>(z_s(1, gj, gi) - z_s(0, gj, gi))));
                            double wr_prev = lz2 / (dz0 * dz0);
                            const double a0 = 1.0 + wr_prev;
                            cp_z_fb(0, js, is) = -wr_prev / a0;
                            f3(c, 0, js, is) /= a0;
                            for (int k = 1; k < nz; ++k) {
                                const double wl = wr_prev;
                                double wr = 0.0;
                                if (k < nz - 1) {
                                    const double dzk = Kokkos::max(10.0, Kokkos::abs(static_cast<double>(z_s(k + 1, gj, gi) - z_s(k, gj, gi))));
                                    wr = lz2 / (dzk * dzk);
                                }
                                const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp_z_fb(k - 1, js, is));
                                cp_z_fb(k, js, is) = -wr * inv_d;
                                f3(c, k, js, is) = (f3(c, k, js, is) + wl * f3(c, k - 1, js, is)) * inv_d;
                                wr_prev = wr;
                            }
                            for (int k = nz - 2; k >= 0; --k)
                                f3(c, k, js, is) -= cp_z_fb(k, js, is) * f3(c, k + 1, js, is);
                        });
                }
            }
        }
        if (!adj) {
            Kokkos::parallel_for(
                "var3d.sm3_z_dfwd", make_policy_4d({0, 0, 0, 0}, {4, nz, ny_s, nx_s}),
                KOKKOS_LAMBDA(int c, int k, int js, int is) {
                    const double lz2 = (c >= 2) ? lz2_w : lz2_th;
                    if (lz2 <= 0.0) return;
                    f3(c, k, js, is) *= (c >= 2) ? nz_w(k) : nz_th(k);
                });
        }
    }
}

// Unified 2D self-adjoint Thomas smoother (terrain-damped Psfc on synoptic grid)
void smooth_ps_inplace(const View2D<double>& ps, const VarAux& aux, bool reverse_axes) {
    const int ny_s = aux.ny_s, nx_s = aux.nx_s, np = aux.n_passes;
    for (int step = 0; step < 2; ++step) {
        const int ax = reverse_axes ? (1 - step) : step;
        if (ax == 0) {
            if (nx_s <= 1 || aux.beta_syn_x <= 0.0) continue;
            auto cx = aux.cx_syn; auto cp = aux.cp_syn_x; auto id = aux.id_syn_x; auto nx_v = aux.norm_syn_x;
            Kokkos::parallel_for("var3d.smps_x", ny_s, KOKKOS_LAMBDA(int j) {
                if (reverse_axes) {
                    for (int i = 0; i < nx_s; ++i) ps(j, i) *= nx_v(j, i);
                }
                for (int p = 0; p < np; ++p) {
                    ps(j, 0) *= id(j, 0);
                    for (int i = 1; i < nx_s; ++i)
                        ps(j, i) = (ps(j, i) + cx(j, i - 1) * ps(j, i - 1)) * id(j, i);
                    for (int i = nx_s - 2; i >= 0; --i)
                        ps(j, i) -= cp(j, i) * ps(j, i + 1);
                }
                if (!reverse_axes) {
                    for (int i = 0; i < nx_s; ++i) ps(j, i) *= nx_v(j, i);
                }
            });
        } else {
            if (ny_s <= 1 || aux.beta_syn_y <= 0.0) continue;
            auto cy = aux.cy_syn; auto cp = aux.cp_syn_y; auto id = aux.id_syn_y; auto ny_v = aux.norm_syn_y;
            Kokkos::parallel_for("var3d.smps_y", nx_s, KOKKOS_LAMBDA(int i) {
                if (reverse_axes) {
                    for (int j = 0; j < ny_s; ++j) ps(j, i) *= ny_v(j, i);
                }
                for (int p = 0; p < np; ++p) {
                    ps(0, i) *= id(0, i);
                    for (int j = 1; j < ny_s; ++j)
                        ps(j, i) = (ps(j, i) + cy(j - 1, i) * ps(j - 1, i)) * id(j, i);
                    for (int j = ny_s - 2; j >= 0; --j)
                        ps(j, i) -= cp(j, i) * ps(j + 1, i);
                }
                if (!reverse_axes) {
                    for (int j = 0; j < ny_s; ++j) ps(j, i) *= ny_v(j, i);
                }
            });
        }
    }
}

void smooth_sfc_masked_inplace(const View3D<double>& sfc, const VarAux& aux, bool reverse_axes) {
    const int ny = aux.ny, nx = aux.nx, np = aux.n_passes;
    const bool do_x = (nx > 1 && aux.beta_sfc_x > 0.0 && np > 0);
    const bool do_y = (ny > 1 && aux.beta_sfc_y > 0.0 && np > 0);
    if (!do_x && !do_y) return;

    auto cx = aux.cx_sfc; auto cp_x = aux.cp_sfc_x; auto id_x = aux.id_sfc_x;
    auto cy = aux.cy_sfc; auto cp_y = aux.cp_sfc_y; auto id_y = aux.id_sfc_y;
    auto n2d = aux.norm_sfc_2d;
    const bool use_coal_x = (do_x &&
                             aux.sfc_T.extent_int(0) == 4 &&
                             aux.sfc_T.extent_int(1) == nx &&
                             aux.sfc_T.extent_int(2) == ny &&
                             aux.cx_sfc_T.extent_int(0) == nx - 1 &&
                             aux.cp_sfc_x_T.extent_int(0) == nx &&
                             aux.id_sfc_x_T.extent_int(0) == nx);
    auto sfc_T   = aux.sfc_T;
    auto cx_T    = aux.cx_sfc_T;
    auto cp_x_T  = aux.cp_sfc_x_T;
    auto id_x_T  = aux.id_sfc_x_T;

    auto apply_d2d = [&]() {
        Kokkos::parallel_for(
            "var3d.smsfc_d2d", make_policy_3d({0, 0, 0}, {4, ny, nx}),
            KOKKOS_LAMBDA(int c, int j, int i) { sfc(c, j, i) *= n2d(j, i); });
    };
    auto apply_x1 = [&]() {
        if (!do_x) return;
        if (use_coal_x) {
            transpose_sfc_3d_gpu(sfc, sfc_T);
            Kokkos::parallel_for(
                "var3d.smsfc_x1_T",
                Kokkos::RangePolicy<ExecSpace>(0, 4 * ny),
                KOKKOS_LAMBDA(int tid) {
                    const int c = tid / ny;
                    const int j = tid - c * ny;
                    sfc_T(c, 0, j) *= id_x_T(0, j);
                    for (int i = 1; i < nx; ++i)
                        sfc_T(c, i, j) = (sfc_T(c, i, j) + cx_T(i - 1, j) * sfc_T(c, i - 1, j)) * id_x_T(i, j);
                    for (int i = nx - 2; i >= 0; --i)
                        sfc_T(c, i, j) -= cp_x_T(i, j) * sfc_T(c, i + 1, j);
                });
            transpose_sfc_3d_gpu(sfc_T, sfc);
        } else {
            Kokkos::parallel_for("var3d.smsfc_x1", make_policy_2d(4, ny), KOKKOS_LAMBDA(int c, int j) {
                sfc(c, j, 0) *= id_x(j, 0);
                for (int i = 1; i < nx; ++i)
                    sfc(c, j, i) = (sfc(c, j, i) + cx(j, i - 1) * sfc(c, j, i - 1)) * id_x(j, i);
                for (int i = nx - 2; i >= 0; --i)
                    sfc(c, j, i) -= cp_x(j, i) * sfc(c, j, i + 1);
            });
        }
    };
    auto apply_y1 = [&]() {
        if (!do_y) return;
        Kokkos::parallel_for(
            "var3d.smsfc_y1",
            Kokkos::RangePolicy<ExecSpace>(0, 4 * nx),
            KOKKOS_LAMBDA(int tid) {
                const int c = tid / nx;
                const int i = tid - c * nx;
                sfc(c, 0, i) *= id_y(0, i);
                for (int j = 1; j < ny; ++j)
                    sfc(c, j, i) = (sfc(c, j, i) + cy(j - 1, i) * sfc(c, j - 1, i)) * id_y(j, i);
                for (int j = ny - 2; j >= 0; --j)
                    sfc(c, j, i) -= cp_y(j, i) * sfc(c, j + 1, i);
            });
    };

    if (reverse_axes) {
        // Exact adjoint (S_x^{(1)} S_y^{(1)})^{np} D_2D: D_2D -> (Y -> X) x np
        apply_d2d();
        for (int p = 0; p < np; ++p) {
            apply_y1();
            apply_x1();
        }
    } else {
        // Forward D_2D (S_y^{(1)} S_x^{(1)})^{np}: (X -> Y) x np -> D_2D
        for (int p = 0; p < np; ++p) {
            apply_x1();
            apply_y1();
        }
        apply_d2d();
    }
}

void scale_ctrl_inplace(VarCtrl& w, const VarAux& aux) {
    const double s_ps = aux.scale_ps;
    const double sf0 = aux.scale_f3[0], sf1 = aux.scale_f3[1], sf2 = aux.scale_f3[2], sf3 = aux.scale_f3[3];
    const double ss0 = aux.scale_sfc[0], ss1 = aux.scale_sfc[1], ss2 = aux.scale_sfc[2], ss3 = aux.scale_sfc[3];
    auto ps = w.ps; auto f3 = w.f3; auto sfc = w.sfc; auto qz = aux.qv_z_scale;
    auto q2s = aux.q2m_scale;
    const bool has_q2s = (q2s.extent_int(0) == aux.ny && q2s.extent_int(1) == aux.nx);
    Kokkos::parallel_for("var3d.sc_ps", make_policy_2d(aux.ny_s, aux.nx_s),
        KOKKOS_LAMBDA(int j, int i) { ps(j, i) *= s_ps; });
    Kokkos::parallel_for("var3d.sc_f3", make_policy_3d({0, 0, 0}, {aux.nz, aux.ny_s, aux.nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            f3(0, k, j, i) *= sf0; f3(1, k, j, i) *= sf1 * qz(k);
            f3(2, k, j, i) *= sf2; f3(3, k, j, i) *= sf3;
        });
    Kokkos::parallel_for("var3d.sc_sfc", make_policy_2d(aux.ny, aux.nx),
        KOKKOS_LAMBDA(int j, int i) {
            sfc(0, j, i) *= ss0;
            sfc(1, j, i) *= has_q2s ? (ss1 * q2s(j, i)) : ss1;
            sfc(2, j, i) *= ss2;
            sfc(3, j, i) *= ss3;
        });
}

// P4-DA1: In-place B^{1/2} = Sigma * S (Z -> X -> Y -> scale) and exact adjoint B^{1/2 T} = S^T * Sigma (scale -> Y -> X -> Z).
// Guarantees diag(B) == Sigma^2 everywhere (no smoothing across spatially varying qv_z_scale / q2m_scale)
// while preserving 0.000000 land<->water isolation and exact discrete self-adjointness (<1e-15).
void apply_B_half_inplace(const VarAux& aux, const Grid& grid, VarCtrl& w) {
    smooth_ps_inplace(w.ps, aux, false);
    smooth_f3_axis_inplace<2>(w.f3, aux, grid, false);
    smooth_f3_axis_inplace<0>(w.f3, aux, grid, false);
    smooth_f3_axis_inplace<1>(w.f3, aux, grid, false);
    smooth_sfc_masked_inplace(w.sfc, aux, false);
    scale_ctrl_inplace(w, aux);
}

void apply_B_half_adj_inplace(const VarAux& aux, const Grid& grid, VarCtrl& w) {
    scale_ctrl_inplace(w, aux);
    smooth_ps_inplace(w.ps, aux, true);
    smooth_f3_axis_inplace<1>(w.f3, aux, grid, true);
    smooth_f3_axis_inplace<0>(w.f3, aux, grid, true);
    smooth_f3_axis_inplace<2>(w.f3, aux, grid, true);
    smooth_sfc_masked_inplace(w.sfc, aux, true);
}

// Exact-adjoint Helmholtz Mode-0-orthogonal hydrostatic integration K_hyd & K_hyd^T for DualRes packed5.
// Preserves barotropic surface-pressure increment ps0 = f5(0,0,j,i) uniformly across ALL k = 0..nz-1
// while projecting thermal hydrostatic pi_bot(k) onto the Helmholtz Mode-0-orthogonal subspace:
//   f5(0, k) = ps0 + pi_bot(k) - sum_m w_m0(m) * pi_bot(m)
// Exact transpose writes g5(0, 0) = sum_k g_in(0, k) and zeroes g5(0, k>=1).
void apply_K_hyd_f5_inplace(const VarAux& aux, const View4D<double>& f5) {
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s;
    auto a_th = aux.a_th; auto a_qv = aux.a_qv; auto h_hyd = aux.h_hyd; auto w_m0 = aux.w_m0;
    Kokkos::parallel_for(
        "var3d.khyd_f5_fwd", make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            const double ps0 = f5(0, 0, j, i);
            double pi_cur = 0.0;
            double c_m0 = 0.0;
            double thv_prev = a_th(0, j, i) * f5(1, 0, j, i) + a_qv(0, j, i) * f5(2, 0, j, i);
            for (int k = 1; k < nz; ++k) {
                const double thv_cur = a_th(k, j, i) * f5(1, k, j, i) + a_qv(k, j, i) * f5(2, k, j, i);
                pi_cur += h_hyd(k, j, i) * (thv_prev + thv_cur);
                f5(0, k, j, i) = pi_cur;
                c_m0 += w_m0(k, j, i) * pi_cur;
                thv_prev = thv_cur;
            }
            const double shift = ps0 - c_m0;
            f5(0, 0, j, i) = shift;
            for (int k = 1; k < nz; ++k) {
                f5(0, k, j, i) += shift;
            }
        });
}

void apply_K_hyd_f5_adj_inplace(const VarAux& aux, const View4D<double>& g5) {
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s;
    auto a_th = aux.a_th; auto a_qv = aux.a_qv; auto h_hyd = aux.h_hyd; auto w_m0 = aux.w_m0;
    Kokkos::parallel_for(
        "var3d.khyd_f5_adj", make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            double s_tot = 0.0;
            for (int k = 0; k < nz; ++k) {
                s_tot += g5(0, k, j, i);
            }
            double s = 0.0, thv_above = 0.0;
            for (int k = nz - 1; k >= 0; --k) {
                double thv_adj_k = thv_above;
                if (k >= 1) {
                    s += g5(0, k, j, i) - w_m0(k, j, i) * s_tot;
                    const double hs = h_hyd(k, j, i) * s;
                    thv_adj_k += hs;
                    thv_above = hs;
                    g5(0, k, j, i) = 0.0;
                } else {
                    g5(0, 0, j, i) = s_tot;
                    thv_above = 0.0;
                }
                g5(1, k, j, i) += a_th(k, j, i) * thv_adj_k;
                g5(2, k, j, i) += a_qv(k, j, i) * thv_adj_k;
            }
        });
}

// Forward Linear Balance K_bal: smoothed control w -> physical increment dx
// v5.4.2: Exact-adjoint Helmholtz Mode-0-orthogonal thermal hydrostatic balance:
//   dpi(k) = w.ps + (pi_bot(k) - sum_m w_m0(m) * pi_bot(m))
// Eliminates spurious 310 m/s external Lamb waves from aloft thermal/radiance increments
// while keeping exact discrete hydrostatic balance and FP64 adjoint (< 1e-15).
void apply_K_bal(const VarAux& aux, const VarCtrl& w, VarPhys& dx) {
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s;
    const double inv_dx = (aux.dx_s > 0.0) ? (1.0 / aux.dx_s) : 0.0;
    const double inv_dy = (aux.dy_s > 0.0) ? (1.0 / aux.dy_s) : 0.0;

    auto a_th = aux.a_th; auto a_qv = aux.a_qv; auto h_hyd = aux.h_hyd; auto c_geo = aux.c_geo;
    auto w_m0 = aux.w_m0;
    auto w_ps = w.ps; auto w_f3 = w.f3; auto d_f3 = dx.f3;

    // 1. Copy th, qv and compute Mode-0-orthogonal linear hydrostatic pi + barotropic w.ps
    Kokkos::parallel_for(
        "var3d.kbal_hyd", make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            double pi_cur = 0.0;
            double c_m0 = 0.0;
            const double th0 = w_f3(0, 0, j, i), qv0 = w_f3(1, 0, j, i);
            double thv_prev = a_th(0, j, i) * th0 + a_qv(0, j, i) * qv0;
            d_f3(0, 0, j, i) = 0.0; d_f3(1, 0, j, i) = th0; d_f3(2, 0, j, i) = qv0;
            for (int k = 1; k < nz; ++k) {
                const double thk = w_f3(0, k, j, i), qvk = w_f3(1, k, j, i);
                const double thv_cur = a_th(k, j, i) * thk + a_qv(k, j, i) * qvk;
                pi_cur += h_hyd(k, j, i) * (thv_prev + thv_cur);
                d_f3(0, k, j, i) = pi_cur; d_f3(1, k, j, i) = thk; d_f3(2, k, j, i) = qvk;
                c_m0 += w_m0(k, j, i) * pi_cur;
                thv_prev = thv_cur;
            }
            const double shift = w_ps(j, i) - c_m0;
            for (int k = 0; k < nz; ++k) {
                d_f3(0, k, j, i) += shift;
            }
        });

    // 2. Damped geostrophic / thermal-wind balanced horizontal winds (skipped when c_geo absent in pass2_meso_mode)
    const bool has_c_geo = (c_geo.size() > 0 && c_geo.extent_int(0) >= nz);
    Kokkos::parallel_for(
        "var3d.kbal_geo", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            if (!has_c_geo) {
                d_f3(3, k, j, i) = w_f3(2, k, j, i);
                d_f3(4, k, j, i) = w_f3(3, k, j, i);
                return;
            }
            double dpi_dx = 0.0, dpi_dy = 0.0;
            if (nx_s >= 2) {
                dpi_dx = (i == 0) ? ((d_f3(0, k, j, 1) - d_f3(0, k, j, 0)) * inv_dx)
                       : (i == nx_s - 1) ? ((d_f3(0, k, j, nx_s - 1) - d_f3(0, k, j, nx_s - 2)) * inv_dx)
                       : (0.5 * (d_f3(0, k, j, i + 1) - d_f3(0, k, j, i - 1)) * inv_dx);
            }
            if (ny_s >= 2) {
                dpi_dy = (j == 0) ? ((d_f3(0, k, 1, i) - d_f3(0, k, 0, i)) * inv_dy)
                       : (j == ny_s - 1) ? ((d_f3(0, k, ny_s - 1, i) - d_f3(0, k, ny_s - 2, i)) * inv_dy)
                       : (0.5 * (d_f3(0, k, j + 1, i) - d_f3(0, k, j - 1, i)) * inv_dy);
            }
            const double cg = c_geo(k, j, i);
            d_f3(3, k, j, i) = w_f3(2, k, j, i) - cg * dpi_dy;
            d_f3(4, k, j, i) = w_f3(3, k, j, i) + cg * dpi_dx;
        });

    // 3. Mask-isolated surface control block (strictly zero land->water or aloft leak)
    Kokkos::deep_copy(dx.sfc, w.sfc);
}

// Exact Adjoint K_bal^T: physical gradient g (f3(0, 3..4) overwritten in-place as scratch!) -> w_adj
void apply_K_bal_adj(const VarAux& aux, VarPhys& g, VarCtrl& w_adj) {
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s;
    const double inv_dx = (aux.dx_s > 0.0) ? (1.0 / aux.dx_s) : 0.0;
    const double inv_dy = (aux.dy_s > 0.0) ? (1.0 / aux.dy_s) : 0.0;

    Kokkos::deep_copy(w_adj.sfc, g.sfc);
    auto g_f3 = g.f3;

    // 1. Copy unbalanced wind adjoints into w_adj.f3(2..3) & alias px, py in-place in g_f3(3..4) (0 B extra VRAM!)
    auto c_geo = aux.c_geo; auto o_f3 = w_adj.f3;
    const bool has_c_geo = (c_geo.size() > 0 && c_geo.extent_int(0) >= nz);
    Kokkos::parallel_for(
        "var3d.kbal_adj_geo", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const double gu = g_f3(3, k, j, i), gv = g_f3(4, k, j, i);
            o_f3(2, k, j, i) = gu;
            o_f3(3, k, j, i) = gv;
            if (has_c_geo) {
                const double cg = c_geo(k, j, i);
                g_f3(3, k, j, i) = +cg * gv; // px in-place
                g_f3(4, k, j, i) = -cg * gu; // py in-place
            }
        });

    // 3. Exact D_x^T(px) + D_y^T(py) + Mode-0-orthogonal top-down hydrostatic adjoint
    auto a_th = aux.a_th; auto a_qv = aux.a_qv; auto h_hyd = aux.h_hyd; auto w_m0 = aux.w_m0;
    auto o_ps = w_adj.ps;
    Kokkos::parallel_for(
        "var3d.kbal_adj_hyd", make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            double s_tot = 0.0;
            for (int k = 0; k < nz; ++k) {
                double dx_t = 0.0, dy_t = 0.0;
                if (has_c_geo && nx_s >= 2) {
                    if (i >= 1) dx_t += ((i - 1 == 0) ? 1.0 : 0.5) * g_f3(3, k, j, i - 1);
                    if (i == 0) dx_t -= g_f3(3, k, j, 0);
                    else if (i == nx_s - 1) dx_t += g_f3(3, k, j, nx_s - 1);
                    if (i + 1 < nx_s) dx_t += ((i + 1 == nx_s - 1) ? -1.0 : -0.5) * g_f3(3, k, j, i + 1);
                    dx_t *= inv_dx;
                }
                if (has_c_geo && ny_s >= 2) {
                    if (j >= 1) dy_t += ((j - 1 == 0) ? 1.0 : 0.5) * g_f3(4, k, j - 1, i);
                    if (j == 0) dy_t -= g_f3(4, k, 0, i);
                    else if (j == ny_s - 1) dy_t += g_f3(4, k, ny_s - 1, i);
                    if (j + 1 < ny_s) dy_t += ((j + 1 == ny_s - 1) ? -1.0 : -0.5) * g_f3(4, k, j + 1, i);
                    dy_t *= inv_dy;
                }
                const double g_pi_tot = g_f3(0, k, j, i) + dx_t + dy_t;
                g_f3(0, k, j, i) = g_pi_tot;
                s_tot += g_pi_tot;
            }
            o_ps(j, i) = s_tot;

            double s = 0.0, thv_above = 0.0;
            for (int k = nz - 1; k >= 0; --k) {
                double thv_adj_k = thv_above;
                if (k >= 1) {
                    s += g_f3(0, k, j, i) - w_m0(k, j, i) * s_tot;
                    const double hs = h_hyd(k, j, i) * s;
                    thv_adj_k += hs;
                    thv_above = hs;
                } else {
                    thv_above = 0.0;
                }
                o_f3(0, k, j, i) = g_f3(1, k, j, i) + a_th(k, j, i) * thv_adj_k;
                o_f3(1, k, j, i) = g_f3(2, k, j, i) + a_qv(k, j, i) * thv_adj_k;
            }
        });
}

// Forward H(dx) -> y_out and exact atomic-safe Adjoint H^T(y_in) -> g_out
void apply_H(int n_obs, const View1D<VarObsItem>& d_obs, const VarAux& aux,
             const VarPhys& dx, const View1D<double>& y_out) {
    const int nz = aux.nz;
    auto f3 = dx.f3; auto sfc = dx.sfc; auto a_th = aux.a_th; auto a_qv = aux.a_qv;
    auto rho_dz = aux.rho_dz;
    auto abi_j_pi = aux.abi_j_pi; auto abi_j_th = aux.abi_j_th; auto abi_j_qv = aux.abi_j_qv;
    const bool has_abi_jac = (abi_j_th.extent_int(0) > 0 && abi_j_th.extent_int(1) >= nz);
    Kokkos::parallel_for("var3d.apply_H", n_obs, KOKKOS_LAMBDA(int m) {
        const VarObsItem ob = d_obs(m);
        const auto tp = static_cast<da::ObsType>(ob.type);
        const int jj[2] = {ob.j0, ob.j1}, ii[2] = {ob.i0, ob.i1};
        const double wh[4] = {(1.0 - ob.wy) * (1.0 - ob.wx), (1.0 - ob.wy) * ob.wx,
                              ob.wy * (1.0 - ob.wx), ob.wy * ob.wx};
        double val = 0.0;
        if (ob.type <= 3) {
            for (int c = 0; c < 4; ++c) val += wh[c] * sfc(ob.type, jj[c >> 1], ii[c & 1]);
        } else if (tp == da::ObsType::Psfc) {
            for (int c = 0; c < 4; ++c) {
                const int cj = jj[c >> 1], ci = ii[c & 1];
                const double dthv0 = a_th(0, cj, ci) * f3(1, 0, cj, ci) + a_qv(0, cj, ci) * f3(2, 0, cj, ci);
                val += wh[c] * (ob.c_pi[c] * f3(0, 0, cj, ci) + ob.c_thv[c] * dthv0);
            }
        } else if (tp == da::ObsType::IPW) {
            for (int c = 0; c < 4; ++c) {
                const int cj = jj[c >> 1], ci = ii[c & 1];
                double col_sum = 0.0;
                for (int k = 0; k < nz; ++k) {
                    col_sum += rho_dz(k, cj, ci) * f3(2, k, cj, ci);
                }
                val += wh[c] * col_sum;
            }
        } else if (da::is_col_jac_obs(tp)) {
            if (has_abi_jac && ob.abi_idx >= 0) {
                const int a = ob.abi_idx;
                for (int c = 0; c < 4; ++c) {
                    const int cj = jj[c >> 1], ci = ii[c & 1];
                    double col_sum = 0.0;
                    for (int k = 0; k < nz; ++k) {
                        col_sum += abi_j_pi(a, k) * f3(0, k, cj, ci) +
                                   abi_j_th(a, k) * f3(1, k, cj, ci) +
                                   abi_j_qv(a, k) * f3(2, k, cj, ci);
                    }
                    val += wh[c] * col_sum;
                }
                if (ob.c_tskin != 0.0) {
                    val += ob.c_tskin * sfc(0, ob.j_sfc, ob.i_sfc);
                }
            }
        } else {
            const int kk[2] = {ob.k0, ob.k1};
            const double wz[2] = {1.0 - ob.wz, ob.wz};
            const int comp = (tp == da::ObsType::Theta3D) ? 1 : (tp == da::ObsType::Qv3D) ? 2
                           : (tp == da::ObsType::U3D) ? 3 : 4;
            for (int kz = 0; kz < 2; ++kz) {
                const int ck = kk[kz];
                for (int c = 0; c < 4; ++c) {
                    const int cj = jj[c >> 1], ci = ii[c & 1];
                    const double w8 = wz[kz] * wh[c];
                    if (tp == da::ObsType::T3D) {
                        const int c8 = kz * 4 + c;
                        val += w8 * (ob.t3d_pi[c8] * f3(1, ck, cj, ci) + ob.t3d_th[c8] * f3(0, ck, cj, ci));
                    } else {
                        val += w8 * f3(comp, ck, cj, ci);
                    }
                }
            }
        }
        y_out(m) = val;
    });
}

void apply_H_adj(int n_obs, const View1D<VarObsItem>& d_obs, const VarAux& aux,
                 const View1D<double>& y_in, VarPhys& g_out) {
    Kokkos::deep_copy(g_out.f3, 0.0);
    Kokkos::deep_copy(g_out.sfc, 0.0);
    const int nz = aux.nz;
    auto f3 = g_out.f3; auto sfc = g_out.sfc; auto a_th = aux.a_th; auto a_qv = aux.a_qv;
    auto rho_dz = aux.rho_dz;
    auto abi_j_pi = aux.abi_j_pi; auto abi_j_th = aux.abi_j_th; auto abi_j_qv = aux.abi_j_qv;
    const bool has_abi_jac = (abi_j_th.extent_int(0) > 0 && abi_j_th.extent_int(1) >= nz);
    Kokkos::parallel_for("var3d.apply_H_adj", n_obs, KOKKOS_LAMBDA(int m) {
        const double ym = y_in(m);
        if (ym == 0.0) return;
        const VarObsItem ob = d_obs(m);
        const auto tp = static_cast<da::ObsType>(ob.type);
        const int jj[2] = {ob.j0, ob.j1}, ii[2] = {ob.i0, ob.i1};
        const double wh[4] = {(1.0 - ob.wy) * (1.0 - ob.wx), (1.0 - ob.wy) * ob.wx,
                              ob.wy * (1.0 - ob.wx), ob.wy * ob.wx};
        if (ob.type <= 3) {
            for (int c = 0; c < 4; ++c) Kokkos::atomic_add(&sfc(ob.type, jj[c >> 1], ii[c & 1]), wh[c] * ym);
        } else if (tp == da::ObsType::Psfc) {
            for (int c = 0; c < 4; ++c) {
                const int cj = jj[c >> 1], ci = ii[c & 1];
                const double wy_m = wh[c] * ym;
                Kokkos::atomic_add(&f3(0, 0, cj, ci), wy_m * ob.c_pi[c]);
                const double dthv_a = wy_m * ob.c_thv[c];
                Kokkos::atomic_add(&f3(1, 0, cj, ci), dthv_a * a_th(0, cj, ci));
                Kokkos::atomic_add(&f3(2, 0, cj, ci), dthv_a * a_qv(0, cj, ci));
            }
        } else if (tp == da::ObsType::IPW) {
            for (int c = 0; c < 4; ++c) {
                const int cj = jj[c >> 1], ci = ii[c & 1];
                const double wy_m = wh[c] * ym;
                for (int k = 0; k < nz; ++k) {
                    Kokkos::atomic_add(&f3(2, k, cj, ci), wy_m * rho_dz(k, cj, ci));
                }
            }
        } else if (da::is_col_jac_obs(tp)) {
            if (has_abi_jac && ob.abi_idx >= 0) {
                const int a = ob.abi_idx;
                for (int c = 0; c < 4; ++c) {
                    const int cj = jj[c >> 1], ci = ii[c & 1];
                    const double wy_m = wh[c] * ym;
                    for (int k = 0; k < nz; ++k) {
                        Kokkos::atomic_add(&f3(0, k, cj, ci), wy_m * abi_j_pi(a, k));
                        Kokkos::atomic_add(&f3(1, k, cj, ci), wy_m * abi_j_th(a, k));
                        Kokkos::atomic_add(&f3(2, k, cj, ci), wy_m * abi_j_qv(a, k));
                    }
                }
                if (ob.c_tskin != 0.0) {
                    Kokkos::atomic_add(&sfc(0, ob.j_sfc, ob.i_sfc), ob.c_tskin * ym);
                }
            }
        } else {
            const int kk[2] = {ob.k0, ob.k1};
            const double wz[2] = {1.0 - ob.wz, ob.wz};
            const int comp = (tp == da::ObsType::Theta3D) ? 1 : (tp == da::ObsType::Qv3D) ? 2
                           : (tp == da::ObsType::U3D) ? 3 : 4;
            for (int kz = 0; kz < 2; ++kz) {
                const int ck = kk[kz];
                for (int c = 0; c < 4; ++c) {
                    const int cj = jj[c >> 1], ci = ii[c & 1];
                    const double w8 = wz[kz] * wh[c] * ym;
                    if (tp == da::ObsType::T3D) {
                        const int c8 = kz * 4 + c;
                        Kokkos::atomic_add(&f3(1, ck, cj, ci), w8 * ob.t3d_pi[c8]);
                        Kokkos::atomic_add(&f3(0, ck, cj, ci), w8 * ob.t3d_th[c8]);
                    } else {
                        Kokkos::atomic_add(&f3(comp, ck, cj, ci), w8);
                    }
                }
            }
        }
    });
}

// ============================================================================
// Hybrid 3DEnVar / 4DEnVar Ensemble Covariance Operator U_e & Exact Adjoint U_e^T
//   U_e v_e = sum_{m=0}^{ne-1} x'_m o (L^{1/2} v_{e,m})
//   Reuses ECHO's exact self-adjoint graph-Laplacian smoother for L^{1/2}
//   (mask-aware at coastlines for 0.0 coastal leak!).
// ============================================================================
void build_ens_aux(const Grid& grid, const State& ens_src, const VarAux& aux,
                   const Balanced3DVarConfig& cfg, VarEnsAux& eaux) {
    const int ne = ens_src.n_ens;
    const int nz = aux.nz, ny = aux.ny, nx = aux.nx, ng = aux.ng;
    const int ny_s = aux.ny_s, nx_s = aux.nx_s;
    eaux.ne = ne;
    eaux.nz = nz; eaux.ny = ny; eaux.nx = nx; eaux.ng = ng;
    eaux.ny_s = ny_s; eaux.nx_s = nx_s;
    eaux.n_passes = aux.n_passes;
    eaux.has_4d = false;
    if (ne < 2) return;

    const double denom_p = 4.0 * static_cast<double>(eaux.n_passes);
    const double lh_e = std::max(1000.0, cfg.ens_horiz_loc_m);
    const double lz_e = std::max(100.0, cfg.ens_vert_loc_m);
    const double ls_e = std::max(1000.0, cfg.ens_sfc_loc_m);
    eaux.beta_ens_x = (nx_s > 1) ? ((lh_e * lh_e) / (denom_p * aux.dx_s * aux.dx_s)) : 0.0;
    eaux.beta_ens_y = (ny_s > 1) ? ((lh_e * lh_e) / (denom_p * aux.dy_s * aux.dy_s)) : 0.0;
    eaux.lz2_ens    = (lz_e * lz_e) / denom_p;
    const double besx = (nx > 1) ? ((ls_e * ls_e) / (denom_p * aux.dx * aux.dx)) : 0.0;
    const double besy = (ny > 1) ? ((ls_e * ls_e) / (denom_p * aux.dy * aux.dy)) : 0.0;
    eaux.beta_sfc_x = besx;
    eaux.beta_sfc_y = besy;

    precompute_1d_thomas_uniform(nx_s, eaux.beta_ens_x, eaux.cp_x, eaux.id_x);
    precompute_1d_thomas_uniform(ny_s, eaux.beta_ens_y, eaux.cp_y, eaux.id_y);

    const double gx_e  = (nx_s > 1) ? compute_1d_norm_weights(std::vector<double>(static_cast<size_t>(nx_s - 1), eaux.beta_ens_x), eaux.n_passes) : 1.0;
    const double gy_e  = (ny_s > 1) ? compute_1d_norm_weights(std::vector<double>(static_cast<size_t>(ny_s - 1), eaux.beta_ens_y), eaux.n_passes) : 1.0;

    double gz_e = 1.0;
    if (nz > 1) {
        auto h_zs = grid.host_z_s();
        const int jc = ng + ny / 2, ic = ng + nx / 2;
        std::vector<double> wz(static_cast<size_t>(nz - 1), 0.0);
        for (int k = 0; k < nz - 1; ++k) {
            const double dz_k = std::max(10.0, std::abs(static_cast<double>(h_zs(k + 1, jc, ic) - h_zs(k, jc, ic))));
            wz[static_cast<size_t>(k)] = eaux.lz2_ens / (dz_k * dz_k);
        }
        gz_e = compute_1d_norm_weights(wz, eaux.n_passes);
    }
    eaux.scale_3d  = gx_e * gy_e * gz_e;
    eaux.scale_sfc = 1.0;

    // Mask-aware coastal-isolated & terrain-damped surface localization conductances (exact 0.0 across coastlines!)
    eaux.cx_sfc = View2D<double>("var3d.ens_cx", ny, std::max(1, nx - 1));
    eaux.cy_sfc = View2D<double>("var3d.ens_cy", std::max(1, ny - 1), nx);
    const bool do_topo_e     = (cfg.var_topo_scale_m > 0.0);
    const double inv_dh2     = do_topo_e ? (1.0 / (cfg.var_topo_scale_m * cfg.var_topo_scale_m)) : 0.0;
    const bool coast_block_e = cfg.var_coast_block;
    auto lm = ens_src.sfc.land_mask;
    auto h_topo = grid.h_topo;
    auto cx_s = eaux.cx_sfc; auto cy_s = eaux.cy_sfc;
    Kokkos::parallel_for(
        "var3d.ens_sfc_edges", make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            const bool l0 = (static_cast<double>(lm(gj, gi)) >= 0.5);
            if (i < nx - 1) {
                const bool l1 = (static_cast<double>(lm(gj, gi + 1)) >= 0.5);
                const bool allow = (!coast_block_e) || (l0 == l1);
                const double dh = static_cast<double>(h_topo(gj, gi + 1) - h_topo(gj, gi));
                const double tf = do_topo_e ? Kokkos::exp(-dh * dh * inv_dh2) : 1.0;
                cx_s(j, i) = allow ? (besx * tf) : 0.0;
            }
            if (j < ny - 1) {
                const bool l1 = (static_cast<double>(lm(gj + 1, gi)) >= 0.5);
                const bool allow = (!coast_block_e) || (l0 == l1);
                const double dh = static_cast<double>(h_topo(gj + 1, gi) - h_topo(gj, gi));
                const double tf = do_topo_e ? Kokkos::exp(-dh * dh * inv_dh2) : 1.0;
                cy_s(j, i) = allow ? (besy * tf) : 0.0;
            }
        });
    precompute_2d_thomas_x(ny, nx, eaux.cx_sfc, eaux.cp_sfc_x, eaux.id_sfc_x);
    precompute_2d_thomas_y(ny, nx, eaux.cy_sfc, eaux.cp_sfc_y, eaux.id_sfc_y);
    compute_2d_joint_norm_interleaved_sfc(ny, nx, eaux.n_passes, eaux.beta_sfc_x, eaux.beta_sfc_y,
                                          eaux.cx_sfc, eaux.cp_sfc_x, eaux.id_sfc_x,
                                          eaux.cy_sfc, eaux.cp_sfc_y, eaux.id_sfc_y,
                                          eaux.norm_sfc_2d);

    // Extract normalized ensemble perturbations x'_m = infl * (x_m - mean(x)) / sqrt(ne - 1)
    eaux.xp_3d  = View4D<double>("var3d.xp3d", ne * 5, nz, ny_s, nx_s);
    eaux.xp_sfc = View3D<double>("var3d.xpsfc", ne * 4, ny, nx);
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double norm_p = std::max(0.1, cfg.ens_infl_factor) / std::sqrt(static_cast<double>(ne - 1));

    auto xp3 = eaux.xp_3d; auto xps = eaux.xp_sfc;
    auto pip = ens_src.pi_p; auto thp = ens_src.theta_p; auto qv = ens_src.qv;
    auto u = ens_src.u; auto v = ens_src.v;
    Kokkos::parallel_for(
        "var3d.build_xp3d", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int js, int is) {
            const int gj = ng + syn_to_fine_idx(js, ny, ny_s);
            const int gi = ng + syn_to_fine_idx(is, nx, nx_s);
            double m_pi = 0.0, m_th = 0.0, m_qv = 0.0, m_u = 0.0, m_v = 0.0;
            for (int e = 0; e < ne; ++e) {
                m_pi += static_cast<double>(pip(e, k, gj, gi));
                m_th += static_cast<double>(thp(e, k, gj, gi));
                m_qv += static_cast<double>(qv(e, k, gj, gi));
                m_u  += 0.5 * static_cast<double>(u(e, k, gj, gi) + u(e, k, gj, gi + 1));
                m_v  += 0.5 * static_cast<double>(v(e, k, gj, gi) + v(e, k, gj + 1, gi));
            }
            m_pi *= inv_ne; m_th *= inv_ne; m_qv *= inv_ne; m_u *= inv_ne; m_v *= inv_ne;
            for (int e = 0; e < ne; ++e) {
                const int b = e * 5;
                xp3(b + 0, k, js, is) = (static_cast<double>(pip(e, k, gj, gi)) - m_pi) * norm_p;
                xp3(b + 1, k, js, is) = (static_cast<double>(thp(e, k, gj, gi)) - m_th) * norm_p;
                xp3(b + 2, k, js, is) = (static_cast<double>(qv(e, k, gj, gi))  - m_qv) * norm_p;
                xp3(b + 3, k, js, is) = (0.5 * static_cast<double>(u(e, k, gj, gi) + u(e, k, gj, gi + 1)) - m_u) * norm_p;
                xp3(b + 4, k, js, is) = (0.5 * static_cast<double>(v(e, k, gj, gi) + v(e, k, gj + 1, gi)) - m_v) * norm_p;
            }
        });

    auto t2m = ens_src.sfc.t2m; auto q2m = ens_src.sfc.q2m;
    auto u10 = ens_src.sfc.u10m; auto v10 = ens_src.sfc.v10m;
    Kokkos::parallel_for(
        "var3d.build_xpsfc", make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
            for (int e = 0; e < ne; ++e) {
                m0 += static_cast<double>(t2m(e, gj, gi));
                m1 += static_cast<double>(q2m(e, gj, gi));
                m2 += static_cast<double>(u10(e, gj, gi));
                m3 += static_cast<double>(v10(e, gj, gi));
            }
            m0 *= inv_ne; m1 *= inv_ne; m2 *= inv_ne; m3 *= inv_ne;
            for (int e = 0; e < ne; ++e) {
                const int b = e * 4;
                xps(b + 0, j, i) = (static_cast<double>(t2m(e, gj, gi)) - m0) * norm_p;
                xps(b + 1, j, i) = (static_cast<double>(q2m(e, gj, gi)) - m1) * norm_p;
                xps(b + 2, j, i) = (static_cast<double>(u10(e, gj, gi)) - m2) * norm_p;
                xps(b + 3, j, i) = (static_cast<double>(v10(e, gj, gi)) - m3) * norm_p;
            }
        });
}

template <int Axis>
void smooth_ens_a3_axis_inplace(const View4D<double>& a3, const VarEnsAux& eaux, const Grid& grid) {
    const int ne = eaux.ne, nz = eaux.nz, ny_s = eaux.ny_s, nx_s = eaux.nx_s;
    const int ny = eaux.ny, nx = eaux.nx, ng = eaux.ng, np = eaux.n_passes;
    if constexpr (Axis == 0) {
        if (nx_s <= 1 || eaux.beta_ens_x <= 0.0) return;
        const double b = eaux.beta_ens_x;
        auto cp = eaux.cp_x; auto id = eaux.id_x;
        for (int p = 0; p < np; ++p) {
            Kokkos::parallel_for(
                "var3d.ens_sm_x", make_policy_3d({0, 0, 0}, {ne, nz, ny_s}),
                KOKKOS_LAMBDA(int e, int k, int j) {
                    a3(e, k, j, 0) *= id(0);
                    for (int i = 1; i < nx_s; ++i)
                        a3(e, k, j, i) = (a3(e, k, j, i) + b * a3(e, k, j, i - 1)) * id(i);
                    for (int i = nx_s - 2; i >= 0; --i)
                        a3(e, k, j, i) -= cp(i) * a3(e, k, j, i + 1);
                });
        }
    } else if constexpr (Axis == 1) {
        if (ny_s <= 1 || eaux.beta_ens_y <= 0.0) return;
        const double b = eaux.beta_ens_y;
        auto cp = eaux.cp_y; auto id = eaux.id_y;
        for (int p = 0; p < np; ++p) {
            Kokkos::parallel_for(
                "var3d.ens_sm_y", make_policy_3d({0, 0, 0}, {ne, nz, nx_s}),
                KOKKOS_LAMBDA(int e, int k, int i) {
                    a3(e, k, 0, i) *= id(0);
                    for (int j = 1; j < ny_s; ++j)
                        a3(e, k, j, i) = (a3(e, k, j, i) + b * a3(e, k, j - 1, i)) * id(j);
                    for (int j = ny_s - 2; j >= 0; --j)
                        a3(e, k, j, i) -= cp(j) * a3(e, k, j + 1, i);
                });
        }
    } else {
        if (nz <= 1 || eaux.lz2_ens <= 0.0) return;
        const double lz2 = eaux.lz2_ens;
        auto z_s = grid.z_s;
        if (nz <= MAX_NZ_VAR) {
            for (int p = 0; p < np; ++p) {
                Kokkos::parallel_for(
                    "var3d.ens_sm_z", make_policy_3d({0, 0, 0}, {ne, ny_s, nx_s}),
                    KOKKOS_LAMBDA(int e, int js, int is) {
                        const int gj = ng + syn_to_fine_idx(js, ny, ny_s);
                        const int gi = ng + syn_to_fine_idx(is, nx, nx_s);
                        double cp_z[MAX_NZ_VAR];
                        const double dz0 = Kokkos::max(10.0, Kokkos::abs(static_cast<double>(z_s(1, gj, gi) - z_s(0, gj, gi))));
                        double wr_prev = lz2 / (dz0 * dz0);
                        const double a0 = 1.0 + wr_prev;
                        cp_z[0] = -wr_prev / a0;
                        a3(e, 0, js, is) /= a0;
                        for (int k = 1; k < nz; ++k) {
                            const double wl = wr_prev;
                            double wr = 0.0;
                            if (k < nz - 1) {
                                const double dzk = Kokkos::max(10.0, Kokkos::abs(static_cast<double>(z_s(k + 1, gj, gi) - z_s(k, gj, gi))));
                                wr = lz2 / (dzk * dzk);
                            }
                            const double inv_d = 1.0 / (1.0 + wl + wr + wl * cp_z[k - 1]);
                            cp_z[k] = -wr * inv_d;
                            a3(e, k, js, is) = (a3(e, k, js, is) + wl * a3(e, k - 1, js, is)) * inv_d;
                            wr_prev = wr;
                        }
                        for (int k = nz - 2; k >= 0; --k)
                            a3(e, k, js, is) -= cp_z[k] * a3(e, k + 1, js, is);
                    });
            }
        }
    }
}

void smooth_ens_sfc_masked_inplace(const View3D<double>& asfc, const VarEnsAux& eaux, bool reverse_axes) {
    const int ne = eaux.ne, ny = eaux.ny, nx = eaux.nx, np = eaux.n_passes;
    const bool do_x = (nx > 1 && eaux.beta_sfc_x > 0.0 && np > 0);
    const bool do_y = (ny > 1 && eaux.beta_sfc_y > 0.0 && np > 0);
    if (!do_x && !do_y) return;

    auto cx = eaux.cx_sfc; auto cp_x = eaux.cp_sfc_x; auto id_x = eaux.id_sfc_x;
    auto cy = eaux.cy_sfc; auto cp_y = eaux.cp_sfc_y; auto id_y = eaux.id_sfc_y;
    auto n2d = eaux.norm_sfc_2d;

    auto apply_d2d = [&]() {
        Kokkos::parallel_for(
            "var3d.ens_smsfc_d2d", make_policy_3d({0, 0, 0}, {ne, ny, nx}),
            KOKKOS_LAMBDA(int e, int j, int i) { asfc(e, j, i) *= n2d(j, i); });
    };
    auto apply_x1 = [&]() {
        if (!do_x) return;
        Kokkos::parallel_for("var3d.ens_smsfc_x1", make_policy_2d(ne, ny), KOKKOS_LAMBDA(int e, int j) {
            asfc(e, j, 0) *= id_x(j, 0);
            for (int i = 1; i < nx; ++i)
                asfc(e, j, i) = (asfc(e, j, i) + cx(j, i - 1) * asfc(e, j, i - 1)) * id_x(j, i);
            for (int i = nx - 2; i >= 0; --i)
                asfc(e, j, i) -= cp_x(j, i) * asfc(e, j, i + 1);
        });
    };
    auto apply_y1 = [&]() {
        if (!do_y) return;
        Kokkos::parallel_for("var3d.ens_smsfc_y1", make_policy_2d(ne, nx), KOKKOS_LAMBDA(int e, int i) {
            asfc(e, 0, i) *= id_y(0, i);
            for (int j = 1; j < ny; ++j)
                asfc(e, j, i) = (asfc(e, j, i) + cy(j - 1, i) * asfc(e, j - 1, i)) * id_y(j, i);
            for (int j = ny - 2; j >= 0; --j)
                asfc(e, j, i) -= cp_y(j, i) * asfc(e, j + 1, i);
        });
    };

    if (reverse_axes) {
        apply_d2d();
        for (int p = 0; p < np; ++p) {
            apply_y1();
            apply_x1();
        }
    } else {
        for (int p = 0; p < np; ++p) {
            apply_x1();
            apply_y1();
        }
        apply_d2d();
    }
}

void scale_ens_ctrl_inplace(VarEnsCtrl& ve, const VarEnsAux& eaux) {
    const double s3 = eaux.scale_3d, ss = eaux.scale_sfc;
    auto a3 = ve.a3; auto asfc = ve.asfc;
    Kokkos::parallel_for("var3d.ens_sc3",
        make_policy_4d({0, 0, 0, 0}, {eaux.ne, eaux.nz, eaux.ny_s, eaux.nx_s}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) { a3(e, k, j, i) *= s3; });
    Kokkos::parallel_for("var3d.ens_scs",
        make_policy_3d({0, 0, 0}, {eaux.ne, eaux.ny, eaux.nx}),
        KOKKOS_LAMBDA(int e, int j, int i) { asfc(e, j, i) *= ss; });
}

// Forward L^{1/2} (scale -> X -> Y -> Z) and exact Adjoint L^{1/2 T} (Z -> Y -> X -> scale)
void apply_L_half_inplace(const VarEnsAux& eaux, const Grid& grid, VarEnsCtrl& ve) {
    scale_ens_ctrl_inplace(ve, eaux);
    smooth_ens_a3_axis_inplace<0>(ve.a3, eaux, grid);
    smooth_ens_a3_axis_inplace<1>(ve.a3, eaux, grid);
    smooth_ens_a3_axis_inplace<2>(ve.a3, eaux, grid);
    smooth_ens_sfc_masked_inplace(ve.asfc, eaux, false);
}

void apply_L_half_adj_inplace(const VarEnsAux& eaux, const Grid& grid, VarEnsCtrl& ve) {
    smooth_ens_a3_axis_inplace<2>(ve.a3, eaux, grid);
    smooth_ens_a3_axis_inplace<1>(ve.a3, eaux, grid);
    smooth_ens_a3_axis_inplace<0>(ve.a3, eaux, grid);
    smooth_ens_sfc_masked_inplace(ve.asfc, eaux, true);
    scale_ens_ctrl_inplace(ve, eaux);
}

// Forward U_e: smoothed alpha -> physical increment dx (accumulate or overwrite, scaled by factor)
void apply_U_ens_from_alpha(const VarEnsAux& eaux, const VarEnsCtrl& alpha,
                            VarPhys& dx, double scale_fac, bool accumulate) {
    const int ne = eaux.ne, nz = eaux.nz, ny_s = eaux.ny_s, nx_s = eaux.nx_s, ny = eaux.ny, nx = eaux.nx;
    auto xp3 = eaux.xp_3d; auto xps = eaux.xp_sfc;
    auto a3 = alpha.a3; auto asfc = alpha.asfc;
    auto df3 = dx.f3; auto dsfc = dx.sfc;
    Kokkos::parallel_for(
        "var3d.U_ens_3d", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
            for (int e = 0; e < ne; ++e) {
                const double ae = a3(e, k, j, i);
                const int b = e * 5;
                s0 += xp3(b + 0, k, j, i) * ae;
                s1 += xp3(b + 1, k, j, i) * ae;
                s2 += xp3(b + 2, k, j, i) * ae;
                s3 += xp3(b + 3, k, j, i) * ae;
                s4 += xp3(b + 4, k, j, i) * ae;
            }
            if (accumulate) {
                df3(0, k, j, i) += scale_fac * s0;
                df3(1, k, j, i) += scale_fac * s1;
                df3(2, k, j, i) += scale_fac * s2;
                df3(3, k, j, i) += scale_fac * s3;
                df3(4, k, j, i) += scale_fac * s4;
            } else {
                df3(0, k, j, i) = scale_fac * s0;
                df3(1, k, j, i) = scale_fac * s1;
                df3(2, k, j, i) = scale_fac * s2;
                df3(3, k, j, i) = scale_fac * s3;
                df3(4, k, j, i) = scale_fac * s4;
            }
        });
    Kokkos::parallel_for(
        "var3d.U_ens_sfc", make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int e = 0; e < ne; ++e) {
                const double ae = asfc(e, j, i);
                const int b = e * 4;
                s0 += xps(b + 0, j, i) * ae;
                s1 += xps(b + 1, j, i) * ae;
                s2 += xps(b + 2, j, i) * ae;
                s3 += xps(b + 3, j, i) * ae;
            }
            if (accumulate) {
                dsfc(0, j, i) += scale_fac * s0;
                dsfc(1, j, i) += scale_fac * s1;
                dsfc(2, j, i) += scale_fac * s2;
                dsfc(3, j, i) += scale_fac * s3;
            } else {
                dsfc(0, j, i) = scale_fac * s0;
                dsfc(1, j, i) = scale_fac * s1;
                dsfc(2, j, i) = scale_fac * s2;
                dsfc(3, j, i) = scale_fac * s3;
            }
        });
}

// Exact Adjoint U_e^T: physical gradient g (read-only!) -> unsmoothed alpha_adj, then L^{1/2 T}
void apply_U_ens_adj(const VarEnsAux& eaux, const Grid& grid, const VarPhys& g, VarEnsCtrl& ve_out) {
    const int ne = eaux.ne, nz = eaux.nz, ny_s = eaux.ny_s, nx_s = eaux.nx_s, ny = eaux.ny, nx = eaux.nx;
    auto xp3 = eaux.xp_3d; auto xps = eaux.xp_sfc;
    auto gf3 = g.f3; auto gsfc = g.sfc;
    auto a3 = ve_out.a3; auto asfc = ve_out.asfc;
    Kokkos::parallel_for(
        "var3d.U_ens_adj_3d", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const double g0 = gf3(0, k, j, i), g1 = gf3(1, k, j, i), g2 = gf3(2, k, j, i);
            const double g3 = gf3(3, k, j, i), g4 = gf3(4, k, j, i);
            for (int e = 0; e < ne; ++e) {
                const int b = e * 5;
                a3(e, k, j, i) = xp3(b + 0, k, j, i) * g0 + xp3(b + 1, k, j, i) * g1 +
                                 xp3(b + 2, k, j, i) * g2 + xp3(b + 3, k, j, i) * g3 +
                                 xp3(b + 4, k, j, i) * g4;
            }
        });
    Kokkos::parallel_for(
        "var3d.U_ens_adj_sfc", make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const double g0 = gsfc(0, j, i), g1 = gsfc(1, j, i), g2 = gsfc(2, j, i), g3 = gsfc(3, j, i);
            for (int e = 0; e < ne; ++e) {
                const int b = e * 4;
                asfc(e, j, i) = xps(b + 0, j, i) * g0 + xps(b + 1, j, i) * g1 +
                                xps(b + 2, j, i) * g2 + xps(b + 3, j, i) * g3;
            }
        });
    apply_L_half_adj_inplace(eaux, grid, ve_out);
}

// 4DEnVar observation-space forward (H_4D U_e)(alpha) and exact adjoint (H_4D U_e)^T(y_in)
// Maps smoothed localization fields alpha = L^{1/2} v_e against recorded time-slot perturbations yb_4d_pert(m, e).
// P15-DA1: Uses per-obs normalized vertical Jacobian weights col_loc_w(m, k) for column/radiance obs
// instead of uniform 1/nz averaging (preserving vertical localization & obs-space variance).
void apply_H4D_from_alpha(int n_obs, const View1D<VarObsItem>& d_obs, const VarEnsAux& eaux,
                          const VarEnsCtrl& alpha, const View1D<double>& y_out) {
    const int ne = eaux.ne, nz = eaux.nz;
    const double inv_nz = 1.0 / static_cast<double>(std::max(1, nz));
    auto a3 = alpha.a3; auto asfc = alpha.asfc; auto ybp = eaux.yb_4d_pert;
    auto clw = eaux.col_loc_w;
    const bool has_clw = (clw.extent_int(0) >= n_obs && clw.extent_int(1) >= nz);
    Kokkos::parallel_for("var3d.H4D_fwd", n_obs, KOKKOS_LAMBDA(int m) {
        const VarObsItem ob = d_obs(m);
        const auto tp = static_cast<da::ObsType>(ob.type);
        const int jj[2] = {ob.j0, ob.j1}, ii[2] = {ob.i0, ob.i1};
        const double wh[4] = {(1.0 - ob.wy) * (1.0 - ob.wx), (1.0 - ob.wy) * ob.wx,
                              ob.wy * (1.0 - ob.wx), ob.wy * ob.wx};
        double val = 0.0;
        if (ob.type <= 3) {
            for (int e = 0; e < ne; ++e) {
                double ae = 0.0;
                for (int c = 0; c < 4; ++c) ae += wh[c] * asfc(e, jj[c >> 1], ii[c & 1]);
                val += ybp(m, e) * ae;
            }
        } else if (tp == da::ObsType::Psfc) {
            for (int e = 0; e < ne; ++e) {
                double ae = 0.0;
                for (int c = 0; c < 4; ++c) ae += wh[c] * a3(e, 0, jj[c >> 1], ii[c & 1]);
                val += ybp(m, e) * ae;
            }
        } else if (tp == da::ObsType::IPW || da::is_col_jac_obs(tp)) {
            for (int e = 0; e < ne; ++e) {
                double ae = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const int cj = jj[c >> 1], ci = ii[c & 1];
                    double col = 0.0;
                    if (has_clw) {
                        for (int k = 0; k < nz; ++k) col += clw(m, k) * a3(e, k, cj, ci);
                    } else {
                        for (int k = 0; k < nz; ++k) col += inv_nz * a3(e, k, cj, ci);
                    }
                    ae += wh[c] * col;
                }
                val += ybp(m, e) * ae;
            }
        } else {
            const int kk[2] = {ob.k0, ob.k1};
            const double wz[2] = {1.0 - ob.wz, ob.wz};
            for (int e = 0; e < ne; ++e) {
                double ae = 0.0;
                for (int kz = 0; kz < 2; ++kz) {
                    for (int c = 0; c < 4; ++c) {
                        ae += wz[kz] * wh[c] * a3(e, kk[kz], jj[c >> 1], ii[c & 1]);
                    }
                }
                val += ybp(m, e) * ae;
            }
        }
        y_out(m) = val;
    });
}

void apply_H4D_U_ens_adj(int n_obs, const View1D<VarObsItem>& d_obs, const VarEnsAux& eaux,
                         const Grid& grid, const View1D<double>& y_in, VarEnsCtrl& ve_out) {
    Kokkos::deep_copy(ve_out.a3, 0.0);
    Kokkos::deep_copy(ve_out.asfc, 0.0);
    const int ne = eaux.ne, nz = eaux.nz;
    const double inv_nz = 1.0 / static_cast<double>(std::max(1, nz));
    auto a3 = ve_out.a3; auto asfc = ve_out.asfc; auto ybp = eaux.yb_4d_pert;
    auto clw = eaux.col_loc_w;
    const bool has_clw = (clw.extent_int(0) >= n_obs && clw.extent_int(1) >= nz);
    Kokkos::parallel_for("var3d.H4D_adj", n_obs, KOKKOS_LAMBDA(int m) {
        const double ym = y_in(m);
        if (ym == 0.0) return;
        const VarObsItem ob = d_obs(m);
        const auto tp = static_cast<da::ObsType>(ob.type);
        const int jj[2] = {ob.j0, ob.j1}, ii[2] = {ob.i0, ob.i1};
        const double wh[4] = {(1.0 - ob.wy) * (1.0 - ob.wx), (1.0 - ob.wy) * ob.wx,
                              ob.wy * (1.0 - ob.wx), ob.wy * ob.wx};
        if (ob.type <= 3) {
            for (int e = 0; e < ne; ++e) {
                const double w_e = ybp(m, e) * ym;
                for (int c = 0; c < 4; ++c) Kokkos::atomic_add(&asfc(e, jj[c >> 1], ii[c & 1]), wh[c] * w_e);
            }
        } else if (tp == da::ObsType::Psfc) {
            for (int e = 0; e < ne; ++e) {
                const double w_e = ybp(m, e) * ym;
                for (int c = 0; c < 4; ++c) Kokkos::atomic_add(&a3(e, 0, jj[c >> 1], ii[c & 1]), wh[c] * w_e);
            }
        } else if (tp == da::ObsType::IPW || da::is_col_jac_obs(tp)) {
            for (int e = 0; e < ne; ++e) {
                const double w_e = ybp(m, e) * ym;
                for (int c = 0; c < 4; ++c) {
                    const int cj = jj[c >> 1], ci = ii[c & 1];
                    const double wc = wh[c] * w_e;
                    if (has_clw) {
                        for (int k = 0; k < nz; ++k) Kokkos::atomic_add(&a3(e, k, cj, ci), wc * clw(m, k));
                    } else {
                        for (int k = 0; k < nz; ++k) Kokkos::atomic_add(&a3(e, k, cj, ci), wc * inv_nz);
                    }
                }
            }
        } else {
            const int kk[2] = {ob.k0, ob.k1};
            const double wz[2] = {1.0 - ob.wz, ob.wz};
            for (int e = 0; e < ne; ++e) {
                const double w_e = ybp(m, e) * ym;
                for (int kz = 0; kz < 2; ++kz) {
                    for (int c = 0; c < 4; ++c) {
                        Kokkos::atomic_add(&a3(e, kk[kz], jj[c >> 1], ii[c & 1]), wz[kz] * wh[c] * w_e);
                    }
                }
            }
        }
    });
    apply_L_half_adj_inplace(eaux, grid, ve_out);
}

double dot_ens_ctrl(const VarEnsCtrl& a, const VarEnsCtrl& b) {
    double s1 = 0.0, s2 = 0.0;
    auto aa3 = a.a3, ba3 = b.a3;
    Kokkos::parallel_reduce("var3d.ens_da3",
        make_policy_4d({0, 0, 0, 0}, {aa3.extent_int(0), aa3.extent_int(1), aa3.extent_int(2), aa3.extent_int(3)}),
        KOKKOS_LAMBDA(int e, int k, int j, int i, double& l) { l += aa3(e, k, j, i) * ba3(e, k, j, i); }, s1);
    auto aas = a.asfc, bas = b.asfc;
    Kokkos::parallel_reduce("var3d.ens_das",
        make_policy_3d({0, 0, 0}, {aas.extent_int(0), aas.extent_int(1), aas.extent_int(2)}),
        KOKKOS_LAMBDA(int e, int j, int i, double& l) { l += aas(e, j, i) * bas(e, j, i); }, s2);
    return s1 + s2;
}

// Host-side 40-element VarBC vector: [0..15] = 4 ABI channels x 4 predictors,
// [16..39] = 6 MW channels x 4 predictors (NOT passed to Kokkos::parallel_reduce -> 0 B SMEM!)
struct VarBCVec40 {
    double v[40] = {};
};

struct VarBCOp {
    static constexpr int kSize = 40;
    bool active = false;
    double bg_std[kSize] = {};
    View1D<double> d_pt_y; // (40) atomic_add adjoint accumulator on ExecSpace
    View1D<double> d_db;   // (40) forward bias-increment buffer on ExecSpace
};

// Apply P * B_beta * P^T * y_r and accumulate directly into y_acc (strictly SPD, 0 B SMEM!)
void add_varbc_term(int n_obs, const View1D<VarObsItem>& d_obs, const VarBCOp& vbc,
                    const View1D<double>& y_r, const View1D<double>& y_acc,
                    VarBCVec40* v_beta_out = nullptr, VarBCVec40* dbeta_out = nullptr) {
    if (!vbc.active) return;
    auto d_pt_y = vbc.d_pt_y;
    auto d_db   = vbc.d_db;
    Kokkos::parallel_for("var3d.varbc_zero", VarBCOp::kSize, KOKKOS_LAMBDA(int i) { d_pt_y(i) = 0.0; });
    Kokkos::parallel_for("var3d.varbc_adj", n_obs, KOKKOS_LAMBDA(int m) {
        const VarObsItem ob = d_obs(m);
        int base = -1;
        if (ob.abi_ch >= 0 && ob.abi_ch < 4) {
            base = ob.abi_ch * 4;
        } else if (ob.mw_ch >= 0 && ob.mw_ch < 6) {
            base = 16 + ob.mw_ch * 4;
        }
        if (base < 0) return;
        const double ym = y_r(m);
        for (int p = 0; p < 4; ++p) {
            Kokkos::atomic_add(&d_pt_y(base + p), ob.abi_pred[p] * ym);
        }
    });

    auto h_pt_y = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_pt_y);
    auto h_db   = Kokkos::create_mirror_view(d_db);
    VarBCVec40 vb{}, db{};
    for (int i = 0; i < VarBCOp::kSize; ++i) {
        vb.v[i] = vbc.bg_std[i] * h_pt_y(i);
        db.v[i] = vbc.bg_std[i] * vb.v[i];
        h_db(i) = db.v[i];
    }
    Kokkos::deep_copy(d_db, h_db);
    if (v_beta_out != nullptr) *v_beta_out = vb;
    if (dbeta_out != nullptr)  *dbeta_out  = db;

    Kokkos::parallel_for("var3d.varbc_fwd", n_obs, KOKKOS_LAMBDA(int m) {
        const VarObsItem ob = d_obs(m);
        int base = -1;
        if (ob.abi_ch >= 0 && ob.abi_ch < 4) {
            base = ob.abi_ch * 4;
        } else if (ob.mw_ch >= 0 && ob.mw_ch < 6) {
            base = 16 + ob.mw_ch * 4;
        }
        if (base < 0) return;
        double delta_b = 0.0;
        for (int p = 0; p < 4; ++p) delta_b += ob.abi_pred[p] * d_db(base + p);
        y_acc(m) += delta_b;
    });
}

double dot_ctrl_weighted(const VarCtrl& a, const VarCtrl& b, double w_syn, double w_sfc) {
    double s1 = 0.0, s2 = 0.0, s3 = 0.0;
    auto aps = a.ps, bps = b.ps;
    Kokkos::parallel_reduce("var3d.dps", make_policy_2d(aps.extent_int(0), aps.extent_int(1)),
        KOKKOS_LAMBDA(int j, int i, double& l) { l += aps(j, i) * bps(j, i); }, s1);
    auto af3 = a.f3, bf3 = b.f3;
    Kokkos::parallel_reduce("var3d.df3",
        make_policy_4d({0, 0, 0, 0}, {4, af3.extent_int(1), af3.extent_int(2), af3.extent_int(3)}),
        KOKKOS_LAMBDA(int c, int k, int j, int i, double& l) { l += af3(c, k, j, i) * bf3(c, k, j, i); }, s2);
    auto as = a.sfc, bs = b.sfc;
    Kokkos::parallel_reduce("var3d.dsfc", make_policy_3d({0, 0, 0}, {4, as.extent_int(1), as.extent_int(2)}),
        KOKKOS_LAMBDA(int c, int j, int i, double& l) { l += as(c, j, i) * bs(c, j, i); }, s3);
    return w_syn * (s1 + s2) + w_sfc * s3;
}

double dot_ctrl(const VarCtrl& a, const VarCtrl& b) {
    return dot_ctrl_weighted(a, b, 1.0, 1.0);
}

double dot_phys(const VarPhys& a, const VarPhys& b) {
    double s1 = 0.0, s2 = 0.0;
    auto af3 = a.f3, bf3 = b.f3;
    Kokkos::parallel_reduce("var3d.pdf3",
        make_policy_4d({0, 0, 0, 0}, {5, af3.extent_int(1), af3.extent_int(2), af3.extent_int(3)}),
        KOKKOS_LAMBDA(int c, int k, int j, int i, double& l) { l += af3(c, k, j, i) * bf3(c, k, j, i); }, s1);
    auto as = a.sfc, bs = b.sfc;
    Kokkos::parallel_reduce("var3d.pdsfc", make_policy_3d({0, 0, 0}, {4, as.extent_int(1), as.extent_int(2)}),
        KOKKOS_LAMBDA(int c, int j, int i, double& l) { l += as(c, j, i) * bs(c, j, i); }, s2);
    return s1 + s2;
}

// QC-filter observations & compute background H(x_b) + tangent linear coefficients (with explicit bounds check & bilinear z_s)
void eval_3dvar_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                        const Balanced3DVarConfig& cfg, int nz_act, int ny_s, int nx_s, double dx_s, double dy_s,
                        const View1D<da::Observation>& d_in, int n_in,
                        const View1D<VarObsItem>& d_out, const View1D<int>& d_status) {
    const int nz_full = grid.cfg.nz;
    const int nz = (nz_act > 0 && nz_act < nz_full) ? nz_act : nz_full;
    const int ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double lx = nx * dx, ly = ny * dy;
    const double g_cp = double(phys::g) / double(phys::cp);
    const double cp_rd = double(phys::cp) / double(phys::Rd);
    const double p0_d = double(phys::p0), rv_m1 = double(phys::rv_rd_m1);
    const double psfc_max_dz = cfg.psfc_max_dz_m;
    const bool coast_block = cfg.var_coast_block;
    const bool enable_mw_tb = cfg.enable_mw_tb;
    const bool pass2_meso = cfg.pass2_meso_mode;
    const double z_sponge_cap = grid.cfg.z_top - std::max(3000.0, 0.25 * grid.cfg.z_top);
    const double z_ro_max     = z_sponge_cap;

    auto z_s = grid.z_s; auto z_w = grid.z_w; auto dz_s = grid.dz_s;
    auto thbar = ref.theta_bar; auto pibar = ref.pi_bar; auto rhobar = ref.rho_bar;
    auto lm = state.sfc.land_mask;
    auto t2m = state.sfc.t2m; auto q2m = state.sfc.q2m; auto u10m = state.sfc.u10m; auto v10m = state.sfc.v10m;
    auto thp = state.theta_p; auto pip = state.pi_p; auto qv = state.qv; auto u = state.u; auto v = state.v;

    Kokkos::parallel_for("var3d.eval_obs", n_in, KOKKOS_LAMBDA(int m) {
        d_status(m) = 0;
        const da::Observation o = d_in(m);
        if (!Kokkos::isfinite(o.value) || !Kokkos::isfinite(o.x_m) || !Kokkos::isfinite(o.y_m)) return;
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        if (ox < 0.0 || ox >= lx || oy < 0.0 || oy >= ly) return; // Explicit out-of-domain guard (BUG-A1-5)

        const auto tp = static_cast<da::ObsType>(o.type);
        VarObsItem it{};
        it.type = o.type;
        const double sig_floor = (tp == da::ObsType::GPSRO) ? 1.0e-7 : 1.0e-5;
        const double sig_o = Kokkos::max(sig_floor, static_cast<double>(o.error_std));
        it.inv_r = 1.0 / (sig_o * sig_o);
        it.inv_sig = 1.0 / sig_o;

        if (o.type <= 3) {
            const double fif = ox / dx - 0.5;
            const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
            const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
            const int if1 = Kokkos::min(nx - 1, if0 + 1);
            const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
            const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
            const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
            const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;

            const bool o_land = (static_cast<double>(o.land_mask) >= 0.5);
            const bool m00 = (static_cast<double>(lm(ng + jf0, ng + if0)) >= 0.5);
            const bool m10 = (static_cast<double>(lm(ng + jf0, ng + if1)) >= 0.5);
            const bool m01 = (static_cast<double>(lm(ng + jf1, ng + if0)) >= 0.5);
            const bool m11 = (static_cast<double>(lm(ng + jf1, ng + if1)) >= 0.5);
            const bool corner_mismatch = (m00 != o_land || m10 != o_land || m01 != o_land || m11 != o_land);

            if (coast_block && corner_mismatch) {
                const int i_s = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(ox / dx))));
                const int j_s = (ny > 1)
                                    ? Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(oy / dy))))
                                    : 0;
                const int dj_lo = (ny > 1) ? -3 : 0;
                const int dj_hi = (ny > 1) ? 3 : 0;
                int best_d2 = 999999, bi = -1, bj = -1;
                for (int dj = dj_lo; dj <= dj_hi; ++dj) {
                    const int nj = j_s + dj;
                    if (nj < 0 || nj >= ny) continue;
                    for (int di = -3; di <= 3; ++di) {
                        const int ni = i_s + di;
                        if (ni < 0 || ni >= nx) continue;
                        if ((static_cast<double>(lm(ng + nj, ng + ni)) >= 0.5) == o_land) {
                            const int d2 = di * di + dj * dj;
                            if (d2 < best_d2) { best_d2 = d2; bi = ni; bj = nj; }
                        }
                    }
                }
                if (bi < 0) return;
                it.i0 = it.i1 = bi; it.j0 = it.j1 = bj; it.wx = it.wy = 0.0;
            } else {
                it.i0 = if0; it.i1 = if1; it.wx = wxf;
                it.j0 = jf0; it.j1 = jf1; it.wy = wyf;
            }
            const int jj[2] = {ng + it.j0, ng + it.j1}, ii[2] = {ng + it.i0, ng + it.i1};
            const double wh[4] = {(1.0 - it.wy) * (1.0 - it.wx), (1.0 - it.wy) * it.wx,
                                  it.wy * (1.0 - it.wx), it.wy * it.wx};
            double bg = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jj[c >> 1], gi = ii[c & 1];
                double bg_c = 0.0;
                if (tp == da::ObsType::T2m)       { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(t2m(e, gj, gi)); }
                else if (tp == da::ObsType::Q2m)  { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(q2m(e, gj, gi)); }
                else if (tp == da::ObsType::U10m) { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(u10m(e, gj, gi)); }
                else                              { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(v10m(e, gj, gi)); }
                bg += wh[c] * (bg_c * inv_ne);
            }
            const double d = static_cast<double>(o.value) - bg;
            const double max_d = (tp == da::ObsType::T2m) ? 25.0 : (tp == da::ObsType::Q2m) ? 0.015 : 40.0;
            if (!Kokkos::isfinite(d) || Kokkos::abs(d) > max_d) { d_status(m) = -1; return; }
            it.innov = d; d_out(m) = it; d_status(m) = 3;
            return;
        }

        // Synoptic grid interpolation indices for H/H^T + fine grid indices for exact background H(x_b)
        const double fis = ox / dx_s - 0.5;
        const double fjs = (ny_s > 1) ? (oy / dy_s - 0.5) : 0.0;
        it.i0 = Kokkos::max(0, Kokkos::min(nx_s - 1, static_cast<int>(Kokkos::floor(fis))));
        it.i1 = Kokkos::min(nx_s - 1, it.i0 + 1);
        it.wx = Kokkos::max(0.0, Kokkos::min(1.0, fis - static_cast<double>(it.i0)));
        it.j0 = Kokkos::max(0, Kokkos::min(ny_s - 1, static_cast<int>(Kokkos::floor(fjs))));
        it.j1 = Kokkos::min(ny_s - 1, it.j0 + 1);
        it.wy = (ny_s > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjs - static_cast<double>(it.j0))) : 0.0;

        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};

        if (tp == da::ObsType::Psfc) {
            if (pass2_meso) return;
            const double z_stn = static_cast<double>(o.z_m);
            if (!Kokkos::isfinite(z_stn) || z_stn < -500.0 ||
                o.value < Real(50000.0) || o.value > Real(110000.0)) { d_status(m) = -1; return; }
            double h_m = 0.0, p_bg = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                h_m += whf[c] * static_cast<double>(z_w(0, gj, gi));
                double thpm = 0.0, pipm = 0.0, qvm = 0.0;
                for (int e = 0; e < ne; ++e) {
                    thpm += static_cast<double>(thp(e, 0, gj, gi));
                    pipm += static_cast<double>(pip(e, 0, gj, gi));
                    qvm  += Kokkos::max(0.0, static_cast<double>(qv(e, 0, gj, gi)));
                }
                const double th1 = static_cast<double>(thbar(0, gj, gi)) + thpm * inv_ne;
                const double thv1 = Kokkos::max(150.0, th1 * (1.0 + rv_m1 * (qvm * inv_ne)));
                const double pi1 = Kokkos::max(0.05, static_cast<double>(pibar(0, gj, gi)) + pipm * inv_ne);
                const double dz  = static_cast<double>(z_s(0, gj, gi)) - z_stn;
                const double pi_s = Kokkos::max(0.05, pi1 + (g_cp / thv1) * dz);
                const double p_c  = p0_d * Kokkos::pow(pi_s, cp_rd);
                p_bg += whf[c] * p_c;
                const double dpdpi = cp_rd * p_c / pi_s;
                it.c_pi[c]  = dpdpi;
                it.c_thv[c] = -dpdpi * (g_cp * dz / (thv1 * thv1));
            }
            if (Kokkos::abs(z_stn - h_m) > psfc_max_dz) { d_status(m) = -1; return; }
            const double d = static_cast<double>(o.value) - p_bg;
            if (!Kokkos::isfinite(d) || Kokkos::abs(d) > 4000.0) { d_status(m) = -1; return; }
            it.innov = d; d_out(m) = it; d_status(m) = 1;
        } else if (tp == da::ObsType::T3D || tp == da::ObsType::Theta3D ||
                   tp == da::ObsType::Qv3D || tp == da::ObsType::U3D || tp == da::ObsType::V3D) {
            const double z_msl = static_cast<double>(o.z_m);
            double hm = 0.0;
            for (int c = 0; c < 4; ++c) hm += whf[c] * static_cast<double>(z_w(0, jjf[c >> 1], iif[c & 1]));
            if (!Kokkos::isfinite(z_msl) || z_msl < hm - 100.0 || z_msl > z_sponge_cap) return;
            if (nz < nz_full) {
                double zk_top = 0.0;
                for (int c = 0; c < 4; ++c) zk_top += whf[c] * static_cast<double>(z_s(nz - 1, jjf[c >> 1], iif[c & 1]));
                if (z_msl > zk_top) return;
            }

            // Bilinearly interpolated z_s(k) across all 4 corners (BUG-A1-4)
            int k0 = 0; double wz = 0.0;
            double zk0 = 0.0;
            for (int c = 0; c < 4; ++c) zk0 += whf[c] * static_cast<double>(z_s(0, jjf[c >> 1], iif[c & 1]));
            for (int k = 0; k < nz - 1; ++k) {
                double zk1 = 0.0;
                for (int c = 0; c < 4; ++c) zk1 += whf[c] * static_cast<double>(z_s(k + 1, jjf[c >> 1], iif[c & 1]));
                if (z_msl >= zk0 && z_msl <= zk1) { k0 = k; wz = (z_msl - zk0) / Kokkos::max(1.0, zk1 - zk0); break; }
                if (z_msl > zk1) { k0 = k + 1; wz = 0.0; }
                zk0 = zk1;
            }
            const int k1 = Kokkos::min(nz - 1, k0 + 1);
            it.k0 = k0; it.k1 = k1; it.wz = wz;
            const int kk[2] = {k0, k1};
            const double wzk[2] = {1.0 - wz, wz};

            double bg = 0.0;
            for (int kz = 0; kz < 2; ++kz) {
                const int ck = kk[kz];
                for (int c = 0; c < 4; ++c) {
                    const int gj = jjf[c >> 1], gi = iif[c & 1];
                    double val_c = 0.0;
                    if (tp == da::ObsType::Theta3D) {
                        for (int e = 0; e < ne; ++e) val_c += static_cast<double>(thp(e, ck, gj, gi));
                        val_c = static_cast<double>(thbar(ck, gj, gi)) + val_c * inv_ne;
                    } else if (tp == da::ObsType::T3D) {
                        double thm = 0.0, pim = 0.0;
                        for (int e = 0; e < ne; ++e) { thm += static_cast<double>(thp(e, ck, gj, gi)); pim += static_cast<double>(pip(e, ck, gj, gi)); }
                        const double th_c = static_cast<double>(thbar(ck, gj, gi)) + thm * inv_ne;
                        const double pi_c = Kokkos::max(0.05, static_cast<double>(pibar(ck, gj, gi)) + pim * inv_ne);
                        it.t3d_pi[kz * 4 + c] = pi_c; it.t3d_th[kz * 4 + c] = th_c;
                        val_c = th_c * pi_c;
                    } else if (tp == da::ObsType::Qv3D) {
                        for (int e = 0; e < ne; ++e) val_c += Kokkos::max(0.0, static_cast<double>(qv(e, ck, gj, gi)));
                        val_c *= inv_ne;
                    } else if (tp == da::ObsType::U3D) {
                        for (int e = 0; e < ne; ++e) val_c += 0.5 * static_cast<double>(u(e, ck, gj, gi) + u(e, ck, gj, gi + 1));
                        val_c *= inv_ne;
                    } else {
                        for (int e = 0; e < ne; ++e) val_c += 0.5 * static_cast<double>(v(e, ck, gj, gi) + v(e, ck, gj + 1, gi));
                        val_c *= inv_ne;
                    }
                    bg += wzk[kz] * whf[c] * val_c;
                }
            }
            const double d = static_cast<double>(o.value) - bg;
            const double max_d = (tp == da::ObsType::Qv3D) ? 0.015
                               : (tp == da::ObsType::T3D || tp == da::ObsType::Theta3D) ? 25.0 : 60.0;
            if (!Kokkos::isfinite(d) || Kokkos::abs(d) > max_d) { d_status(m) = -1; return; }
            it.innov = d; d_out(m) = it; d_status(m) = 2;
        } else if (tp == da::ObsType::IPW) {
            if (pass2_meso) return;
            if (!Kokkos::isfinite(o.value) || o.value < Real(0.0) || o.value > Real(120.0)) {
                d_status(m) = -1; return;
            }
            double pw_bg = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double col_pw = 0.0;
                for (int k = 0; k < nz; ++k) {
                    double qvm = 0.0;
                    for (int e = 0; e < ne; ++e) qvm += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                    col_pw += static_cast<double>(rhobar(k, gj, gi)) * (qvm * inv_ne) * static_cast<double>(dz_s(k, gj, gi));
                }
                pw_bg += whf[c] * col_pw;
            }
            const double d = static_cast<double>(o.value) - pw_bg;
            if (!Kokkos::isfinite(d) || Kokkos::abs(d) > 40.0) { d_status(m) = -1; return; }
            it.innov = d; d_out(m) = it; d_status(m) = 4;
        } else if (da::is_abi_obs(tp)) {
            if (pass2_meso) return;
            if (!Kokkos::isfinite(o.value) || o.value < Real(150.0) || o.value > Real(350.0)) {
                d_status(m) = -1; return;
            }
            it.i_sfc  = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(ox / dx))));
            it.j_sfc  = (ny > 1) ? Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(oy / dy)))) : 0;
            it.abi_ch = da::abi_channel_index(tp);
            d_out(m) = it;
            d_status(m) = 5;
        } else if (tp == da::ObsType::GPSRO) {
            if (pass2_meso) return;
            const double h_imp = static_cast<double>(o.z_m);
            if (!Kokkos::isfinite(o.value) || o.value <= Real(0.0) || o.value > Real(0.1) ||
                !Kokkos::isfinite(h_imp) || h_imp < 0.0 || h_imp > z_ro_max) {
                d_status(m) = -1; return;
            }
            it.abi_ch = -1;
            it.mw_ch  = -1;
            d_out(m) = it;
            d_status(m) = 6;
        } else if (tp == da::ObsType::MW_TB) {
            if (pass2_meso || !enable_mw_tb) {
                d_status(m) = 0; return;
            }
            const int mw_ch = static_cast<int>(Kokkos::floor(static_cast<double>(o.z_m) + 0.5));
            if (!Kokkos::isfinite(o.value) || o.value < Real(50.0) || o.value > Real(360.0) ||
                mw_ch < 0 || mw_ch >= sat::MicrowaveSounderOp::kNumChannels) {
                d_status(m) = -1; return;
            }
            it.i_sfc  = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(ox / dx))));
            it.j_sfc  = (ny > 1) ? Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(oy / dy)))) : 0;
            it.abi_ch = -1;
            it.mw_ch  = mw_ch;
            d_out(m) = it;
            d_status(m) = 7;
        }
    });
}

// Zero-stack-array GPU helpers for eval_abi_obs_gpu & eval_mw_obs_gpu (100% unit-stride coalesced in `a`!)
// 9-slot column layout: 0=T, 1=qv, 2=qc, 3=qi, 4=pf, 5=am, 6=th, 7=pi, 8=qr
struct VarAbiAllSkyColFetcher {
    int a;
    View3D<double> col;
    ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& qck,
                                double& qik, double& qrk, double& pfk, double& amk) const {
        Tk  = col(a, k, 0);
        qvk = col(a, k, 1);
        qck = col(a, k, 2);
        qik = col(a, k, 3);
        qrk = col(a, k, 8);
        pfk = col(a, k, 4);
        amk = col(a, k, 5);
    }
};

struct VarAbiAllSkyClrFetcher {
    int a;
    View3D<double> col;
    ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& qck,
                                double& qik, double& qrk, double& pfk, double& amk) const {
        Tk  = col(a, k, 0);
        qvk = col(a, k, 1);
        qck = 0.0;
        qik = 0.0;
        qrk = 0.0;
        pfk = col(a, k, 4);
        amk = col(a, k, 5);
    }
};

struct VarAbiRadBuf {
    int a;
    View2D<double> dn;
    View2D<double> up;
    ECHO_INLINE void   set_dn(int k, double v) const { dn(a, k) = v; }
    ECHO_INLINE void   set_up(int k, double v) const { up(a, k) = v; }
    ECHO_INLINE double get_dn(int k) const { return dn(a, k); }
    ECHO_INLINE double get_up(int k) const { return up(a, k); }
};

struct VarAbiAllSkyJacWriter {
    int col_a;
    int jac_a;
    View3D<double> col;
    View2D<double> jpi;
    View2D<double> jth;
    View2D<double> jqv;
    ECHO_INLINE void add(int k, double dT, double dqv, double /*dqc*/, double /*dqi*/, double /*dqr*/) const {
        jpi(jac_a, k) += dT * col(col_a, k, 6);
        jth(jac_a, k) += dT * col(col_a, k, 7);
        jqv(jac_a, k) += dqv;
    }
};

// Keep MW_TB Jacobians decoupled from j_pi so orbital-swath Tb biases never project onto Mode-0 dPsfc waves.
struct VarMwAllSkyJacWriter {
    int col_a;
    int jac_a;
    View3D<double> col;
    View2D<double> jth;
    View2D<double> jqv;
    ECHO_INLINE void add(int k, double dT, double dqv, double /*dqc*/, double /*dqi*/, double /*dqr*/) const {
        jth(jac_a, k) += dT * col(col_a, k, 7);
        jqv(jac_a, k) += dqv;
    }
};

// Zero-stack-array standalone ECHO_INLINE functors for GPU GPS-RO streaming operator (0 nested lambdas!)
struct VarGpsroColFetcher {
    int a;
    View3D<double> col; // (n_ro, nz, 7): 0=T, 1=qv, 2=P_pa, 3=z_m, 4=th (dT/dpi), 5=pi (dT/dth), 6=dP/dpi
    ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& Pk, double& zk) const {
        Tk  = col(a, k, 0);
        qvk = col(a, k, 1);
        Pk  = col(a, k, 2);
        zk  = col(a, k, 3);
    }
};

struct VarGpsroAdjWriter {
    int col_a;
    int jac_a;
    View3D<double> col;
    View2D<double> jpi;
    View2D<double> jth;
    View2D<double> jqv;
    ECHO_INLINE void add(int k, double aT, double aqv, double aP) const {
        jpi(jac_a, k) += aT * col(col_a, k, 4) + aP * col(col_a, k, 6);
        jth(jac_a, k) += aT * col(col_a, k, 5);
        jqv(jac_a, k) += aqv;
    }
};

struct VarBCBetaPod {
    double b[4][4];
};

struct VarBCMwBetaPod {
    double b[6][4];
};

// Dedicated GPU kernel for All-Sky GOES-16/18/19 ABI Radiances: computes exact background BT,
// analytical column Jacobians (dBT/d(pi, th, qv, T_skin)), and per-channel VarBC predictors
// with ZERO per-level stack arrays (~256 B/thread frame, 0 CUDA local-memory spill!).
void eval_abi_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                      const View1D<da::Observation>& d_in,
                      const View1D<int>& d_abi_orig_idx,
                      int n_abi_cand,
                      const VarBCState& vbc_bg,
                      bool do_varbc,
                      bool has_fgat_traj,
                      const View1D<VarObsItem>& d_out,
                      const View1D<int>& d_status,
                      const View2D<double>& d_jpi,
                      const View2D<double>& d_jth,
                      const View2D<double>& d_jqv) {
    if (n_abi_cand <= 0) return;
    VarBCBetaPod vbc_beta{};
    for (int c = 0; c < 4; ++c) {
        for (int p = 0; p < 4; ++p) {
            vbc_beta.b[c][p] = vbc_bg.beta[c][p];
        }
    }
    const bool b13_sym_guard = (!do_varbc) || has_fgat_traj || (std::abs(vbc_bg.beta[3][0]) > 1.0e-6);
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double cp_rd = double(phys::cp) / double(phys::Rd);

    // Compact temporary device scratch freed immediately on return (0 B stack arrays; dim0=a coalesced!)
    View3D<double> d_col("var3d.abicol", n_abi_cand, nz, 9);
    View2D<double> d_dn("var3d.abidn", n_abi_cand, nz);
    View2D<double> d_up("var3d.abiup", n_abi_cand, nz);

    auto dz_s   = grid.dz_s;
    auto thbar  = ref.theta_bar; auto pibar = ref.pi_bar; auto rhobar = ref.rho_bar;
    auto thp    = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;
    auto qc     = state.qc; auto qi = state.qi; auto qr = state.qr;
    const bool has_2cat = state.has_p3_2cat();
    auto qi2    = state.qi2;
    auto tskin  = state.sfc.t_skin; auto lm = state.sfc.land_mask;
    auto snow   = state.sfc.snow_swe; auto em_land = state.sfc.emiss_land;

    Kokkos::parallel_for("var3d.eval_abi", n_abi_cand, KOKKOS_LAMBDA(int a) {
        const int m = d_abi_orig_idx(a);
        const da::Observation o = d_in(m);
        VarObsItem it = d_out(m);
        const int ch = it.abi_ch;
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};

        double pw_col = 0.0;
        double lwp_iwp = 0.0;
        double t_mid_sum = 0.0, t_mid_w = 0.0;

        for (int k = 0; k < nz; ++k) {
            double th_m = 0.0, pi_m = 0.0, qv_m = 0.0, qc_m = 0.0, qi_m = 0.0, qr_m = 0.0, am_m = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double e_th = 0.0, e_pi = 0.0, e_qv = 0.0, e_qc = 0.0, e_qi = 0.0, e_qr = 0.0;
                for (int e = 0; e < ne; ++e) {
                    e_th += static_cast<double>(thp(e, k, gj, gi));
                    e_pi += static_cast<double>(pip(e, k, gj, gi));
                    e_qv += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                    e_qc += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(e, k, gj, gi))));
                    double qik = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(e, k, gj, gi))));
                    if (has_2cat) qik += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(e, k, gj, gi))));
                    e_qi += qik;
                    e_qr += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qr(e, k, gj, gi))));
                }
                const double w = whf[c];
                th_m += w * (static_cast<double>(thbar(k, gj, gi)) + e_th * inv_ne);
                pi_m += w * Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)) + e_pi * inv_ne);
                qv_m += w * (e_qv * inv_ne);
                qc_m += w * (e_qc * inv_ne);
                qi_m += w * (e_qi * inv_ne);
                qr_m += w * (e_qr * inv_ne);
                am_m += w * (static_cast<double>(rhobar(k, gj, gi)) * static_cast<double>(dz_s(k, gj, gi)));
            }
            const double T_k  = th_m * pi_m;
            const double pf_k = Kokkos::pow(pi_m, cp_rd);
            d_col(a, k, 0) = T_k;
            d_col(a, k, 1) = qv_m;
            d_col(a, k, 2) = qc_m;
            d_col(a, k, 3) = qi_m;
            d_col(a, k, 4) = pf_k;
            d_col(a, k, 5) = am_m;
            d_col(a, k, 6) = th_m;
            d_col(a, k, 7) = pi_m;
            d_col(a, k, 8) = qr_m;
            d_jpi(a, k) = 0.0;
            d_jth(a, k) = 0.0;
            d_jqv(a, k) = 0.0;
            pw_col  += qv_m * am_m;
            lwp_iwp += (qc_m + qi_m + qr_m) * am_m;
            if (pf_k >= 0.30 && pf_k <= 0.70) {
                t_mid_sum += T_k * am_m;
                t_mid_w   += am_m;
            }
        }

        const int gj_s = ng + it.j_sfc, gi_s = ng + it.i_sfc;
        double ts_m = 0.0, sn_m = 0.0;
        for (int e = 0; e < ne; ++e) {
            ts_m += static_cast<double>(tskin(e, gj_s, gi_s));
            sn_m += Kokkos::max(0.0, static_cast<double>(snow(e, gj_s, gi_s)));
        }
        ts_m *= inv_ne; sn_m *= inv_ne;
        const double zen_deg = static_cast<double>(o.aux_param);
        const double fl = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(lm(gj_s, gi_s))));
        const double fs = Kokkos::min(1.0, sn_m / 25.0);
        const double em_l = static_cast<double>(em_land(gj_s, gi_s)) +
                            Kokkos::max(0.0, (fs - 0.2) / 0.8) * Kokkos::max(0.0, 0.985 - static_cast<double>(em_land(gj_s, gi_s)));
        const double em_ocean = abi::ocean_ir103_emissivity(zen_deg);
        const double em_sfc = fl * em_l + (1.0 - fl) * em_ocean;

        const VarAbiAllSkyColFetcher fetch{a, d_col};
        const VarAbiRadBuf buf{a, d_dn, d_up};
        const VarAbiAllSkyJacWriter writer{a, a, d_col, d_jpi, d_jth, d_jqv};
        double dT_skin_k = 0.0;
        const double bt_bg = abi::eval_column_bt_and_jacobian_allsky_stream(
            ch, nz, fetch, ts_m, em_sfc, zen_deg, buf, writer, dT_skin_k);
        const double bt_clr = (lwp_iwp < 1.0e-6)
                                  ? bt_bg
                                  : abi::eval_column_bt_allsky_stream(
                                        ch, nz, VarAbiAllSkyClrFetcher{a, d_col}, ts_m, em_sfc, zen_deg);

        const double t_mid = (t_mid_w > 1.0e-6) ? (t_mid_sum / t_mid_w) : 255.0;
        it.abi_pred[0] = 1.0;
        it.abi_pred[1] = (ch == 3) ? 0.0 : ((pw_col - 20.0) / 20.0);
        it.abi_pred[2] = (ch == 3) ? 0.0 : ((t_mid - 255.0) / 15.0);
        it.abi_pred[3] = abi::zenith_deg_to_secant(zen_deg) - 1.0;

        double bias_bg = 0.0;
        if (do_varbc && ch >= 0 && ch < 4) {
            for (int p = 0; p < 4; ++p) {
                bias_bg += vbc_beta.b[ch][p] * it.abi_pred[p];
            }
        }
        const double bt_obs = static_cast<double>(o.value);
        const double d_raw  = bt_obs - bt_bg;
        const double d_bc   = d_raw - bias_bg;
        if (!Kokkos::isfinite(d_bc) || Kokkos::abs(d_bc) > 65.0) {
            d_status(m) = -1;
            return;
        }
        const double sig0  = Kokkos::max(1.0e-5, static_cast<double>(o.error_std));
        const double c_obs = Kokkos::max(0.0, bt_clr - (bt_obs - bias_bg));
        const double c_bg  = Kokkos::max(0.0, bt_clr - bt_bg);
        // Two-sided unobservable cloud-mismatch QC (after subtracting VarBC background bias):
        //   (1) Observed cloud over cloud-free model column (lwp+iwp < 1e-4 kg/m^2, d_bc < -3 K when VarBC active)
        //   (2) Spurious opaque model cloud/anvil over clear GOES sky (c_bg > 7 K, c_obs < 2 K, d_bc > +7 K)
        const double cold_cld_thr = do_varbc ? -3.0 : -8.0;
        if ((lwp_iwp < 1.0e-4 && d_bc < cold_cld_thr) || (c_bg > 7.0 && c_obs < 2.0 && d_bc > 7.0)) {
            d_status(m) = -1;
            return;
        }
        // Zero c_tskin for all WV channels (ch < 3) AND for ABI_IR103 over land
        // (fl > 0.01) or cold departures (d_bc < -2 K) so undetected thin cirrus never directly cools sfc(0) (T2m).
        const bool zero_tskin_sens = (ch < 3) || (fl > 0.01) || (d_bc < -2.0);
        // Land surface-window guard (ch == 3, fl > 0.01, dT_skin_k > 0.20 with c_tskin == 0):
        //   - Unmodeled translucent cirrus over warm land is strictly cold (d_bc < -2 K);
        //   - Apply strict symmetric |d_bc| > 2 K guard whenever VarBC is disabled, FGAT cycling is
        //     active, or IR103 VarBC bias has already spun up; on cold-start Leg 1 with beta=0,
        //     guard extreme warm bare-soil spikes (d_bc > +6 K, C^0 continuous) while keeping
        //     clear-sky cold-start Online VarBC spin-up unbiased across synoptic thermal waves.
        const double b13_pos_thr = b13_sym_guard ? 2.0 : 6.0;
        const bool land_win_guard = (ch == 3 && fl > 0.01 && dT_skin_k > 0.20 &&
                                     (d_bc < -2.0 || d_bc > b13_pos_thr));
        // Geer & Bauer (2011) symmetric cloud-error inflation + land window guard;
        // sig_ef already weights H*dx and P*dbeta consistently (vbc_w = 1.0).
        const double c_sym     = 0.5 * (c_obs + c_bg);
        const double d_lnd_exc = (d_bc < -2.0) ? (-2.0 - d_bc) : Kokkos::max(0.0, d_bc - b13_pos_thr);
        const double c_lnd     = land_win_guard ? (8.5 * d_lnd_exc) : 0.0;
        const double sig_ef = Kokkos::sqrt(sig0 * sig0 + c_sym * c_sym + c_lnd * c_lnd);
        it.inv_sig     = 1.0 / sig_ef;
        it.inv_r       = 1.0 / (sig_ef * sig_ef);
        it.vbc_w       = 1.0;

        it.c_tskin     = zero_tskin_sens ? 0.0 : (dT_skin_k * (0.8 * fl));
        it.abi_idx     = a;
        it.innov       = d_raw;
        d_out(m)       = it;
        d_status(m)    = 5;
    });
}

// W5.1: Dedicated GPU kernel for GNSS Radio Occultation (COSMIC-2 / MetOp / Spire) bending angles:
// streaming Healy-Thepaut Abel forward + exact analytical column Jacobian (dalpha/d(pi, th, qv))
// with ZERO per-level stack arrays and ZERO nested lambdas.
void eval_gpsro_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                        const View1D<da::Observation>& d_in,
                        const View1D<int>& d_ro_orig_idx,
                        int n_ro_cand,
                        const View1D<VarObsItem>& d_out,
                        const View1D<int>& d_status,
                        const View2D<double>& d_jpi,
                        const View2D<double>& d_jth,
                        const View2D<double>& d_jqv) {
    if (n_ro_cand <= 0) return;
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double cp_rd = double(phys::cp) / double(phys::Rd);
    const double p0_d  = double(phys::p0);

    View3D<double> d_col("var3d.rocol", n_ro_cand, nz, 7);

    auto z_s   = grid.z_s;
    auto thbar = ref.theta_bar; auto pibar = ref.pi_bar;
    auto thp   = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;

    Kokkos::parallel_for("var3d.eval_gpsro", n_ro_cand, KOKKOS_LAMBDA(int a) {
        const int m = d_ro_orig_idx(a);
        const da::Observation o = d_in(m);
        VarObsItem it = d_out(m);
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};

        for (int k = 0; k < nz; ++k) {
            double th_m = 0.0, pi_m = 0.0, qv_m = 0.0, z_m = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double e_th = 0.0, e_pi = 0.0, e_qv = 0.0;
                for (int e = 0; e < ne; ++e) {
                    e_th += static_cast<double>(thp(e, k, gj, gi));
                    e_pi += static_cast<double>(pip(e, k, gj, gi));
                    e_qv += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                }
                const double w = whf[c];
                th_m += w * (static_cast<double>(thbar(k, gj, gi)) + e_th * inv_ne);
                pi_m += w * Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)) + e_pi * inv_ne);
                qv_m += w * (e_qv * inv_ne);
                z_m  += w * static_cast<double>(z_s(k, gj, gi));
            }
            const double T_k    = th_m * pi_m;
            const double P_k    = p0_d * Kokkos::pow(pi_m, cp_rd);
            const double dP_dpi = cp_rd * P_k / pi_m;
            d_col(a, k, 0) = T_k;
            d_col(a, k, 1) = qv_m;
            d_col(a, k, 2) = P_k;
            d_col(a, k, 3) = z_m;
            d_col(a, k, 4) = th_m;
            d_col(a, k, 5) = pi_m;
            d_col(a, k, 6) = dP_dpi;
            d_jpi(a, k) = 0.0;
            d_jth(a, k) = 0.0;
            d_jqv(a, k) = 0.0;
        }

        const double h_imp = static_cast<double>(o.z_m);
        const double a_tgt = sat::GPSROOperator::impact_height_to_param(h_imp);
        const VarGpsroColFetcher fetch{a, d_col};
        const VarGpsroAdjWriter writer{a, a, d_col, d_jpi, d_jth, d_jqv};
        const double alpha_bg = sat::GPSROOperator::eval_bending_angle_adj_stream(
            nz, fetch, a_tgt, 1.0, writer);

        const double alpha_obs = static_cast<double>(o.value);
        const double d = alpha_obs - alpha_bg;
        const double max_d = Kokkos::max(0.015, 0.5 * Kokkos::abs(alpha_bg) + 0.005);
        if (!Kokkos::isfinite(alpha_bg) || !Kokkos::isfinite(d) || Kokkos::abs(d) > max_d) {
            d_status(m) = -1;
            return;
        }
        // Per-occultation 3D vertical-correlation & FGAT R-inflation is applied in ro_r_inf
        const double sig_in = Kokkos::max(3.0e-6, static_cast<double>(o.error_std));
        it.inv_sig = 1.0 / sig_in;
        it.inv_r   = 1.0 / (sig_in * sig_in);
        it.c_tskin = 0.0;
        it.abi_idx = a;
        it.abi_ch  = -1;
        it.mw_ch   = -1;
        it.innov   = d;
        d_out(m)    = it;
        d_status(m) = 6;
    });
}

// Dedicated GPU kernel for All-Sky 6-ch Microwave Sounder/Imager radiances (ATMS / MHS / GMI):
// streaming 5-field (incl. qr) forward Tb + analytical column Jacobian + Geer-Bauer symmetric cloud
// obs error + per-channel MW VarBC predictors with consistent Geer-Bauer sig_ef weighting (0 B stack arrays!).
void eval_mw_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                     const View1D<da::Observation>& d_in,
                     const View1D<int>& d_mw_orig_idx,
                     int n_mw_cand,
                     const VarBCState& vbc_bg,
                     bool do_varbc,
                     const View1D<VarObsItem>& d_out,
                     const View1D<int>& d_status,
                     const View2D<double>& d_jpi,
                     const View2D<double>& d_jth,
                     const View2D<double>& d_jqv) {
    if (n_mw_cand <= 0) return;
    VarBCMwBetaPod vbc_mw_beta{};
    for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
            vbc_mw_beta.b[c][p] = vbc_bg.mw_beta[c][p];
        }
    }
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double cp_rd = double(phys::cp) / double(phys::Rd);

    View3D<double> d_col("var3d.mwcol", n_mw_cand, nz, 9);
    View2D<double> d_dn("var3d.mwdn", n_mw_cand, nz);
    View2D<double> d_up("var3d.mwup", n_mw_cand, nz);

    auto dz_s   = grid.dz_s;
    auto thbar  = ref.theta_bar; auto pibar = ref.pi_bar; auto rhobar = ref.rho_bar;
    auto thp    = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;
    auto qc     = state.qc; auto qi = state.qi; auto qr = state.qr;
    const bool has_2cat = state.has_p3_2cat();
    auto qi2    = state.qi2;
    auto tskin    = state.sfc.t_skin; auto lm = state.sfc.land_mask;
    auto u10m     = state.sfc.u10m;   auto v10m = state.sfc.v10m;
    auto ice_v    = state.sfc.ice_frac; auto snow_v = state.sfc.snow_swe;
    auto h_topo_v = grid.h_topo;

    Kokkos::parallel_for("var3d.eval_mw", n_mw_cand, KOKKOS_LAMBDA(int a) {
        const int m = d_mw_orig_idx(a);
        const da::Observation o = d_in(m);
        VarObsItem it = d_out(m);
        const int ch = it.mw_ch;
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};

        double pw_col = 0.0;
        double lwp_iwp = 0.0;
        double t_mid_sum = 0.0, t_mid_w = 0.0;
        for (int k = 0; k < nz; ++k) {
            double th_m = 0.0, pi_m = 0.0, qv_m = 0.0, qc_m = 0.0, qi_m = 0.0, qr_m = 0.0, am_m = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double e_th = 0.0, e_pi = 0.0, e_qv = 0.0, e_qc = 0.0, e_qi = 0.0, e_qr = 0.0;
                for (int e = 0; e < ne; ++e) {
                    e_th += static_cast<double>(thp(e, k, gj, gi));
                    e_pi += static_cast<double>(pip(e, k, gj, gi));
                    e_qv += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                    e_qc += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(e, k, gj, gi))));
                    double qik = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(e, k, gj, gi))));
                    if (has_2cat) qik += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(e, k, gj, gi))));
                    e_qi += qik;
                    e_qr += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qr(e, k, gj, gi))));
                }
                const double w = whf[c];
                th_m += w * (static_cast<double>(thbar(k, gj, gi)) + e_th * inv_ne);
                pi_m += w * Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)) + e_pi * inv_ne);
                qv_m += w * (e_qv * inv_ne);
                qc_m += w * (e_qc * inv_ne);
                qi_m += w * (e_qi * inv_ne);
                qr_m += w * (e_qr * inv_ne);
                am_m += w * (static_cast<double>(rhobar(k, gj, gi)) * static_cast<double>(dz_s(k, gj, gi)));
            }
            const double T_k  = th_m * pi_m;
            const double pf_k = Kokkos::pow(pi_m, cp_rd);
            d_col(a, k, 0) = T_k;
            d_col(a, k, 1) = qv_m;
            d_col(a, k, 2) = qc_m;
            d_col(a, k, 3) = qi_m;
            d_col(a, k, 4) = pf_k;
            d_col(a, k, 5) = am_m;
            d_col(a, k, 6) = th_m;
            d_col(a, k, 7) = pi_m;
            d_col(a, k, 8) = qr_m;
            d_jpi(a, k) = 0.0;
            d_jth(a, k) = 0.0;
            d_jqv(a, k) = 0.0;
            pw_col  += qv_m * am_m;
            lwp_iwp += (qc_m + qi_m + qr_m) * am_m;
            if (pf_k >= 0.30 && pf_k <= 0.70) {
                t_mid_sum += T_k * am_m;
                t_mid_w   += am_m;
            }
        }

        const int gj_s = ng + it.j_sfc, gi_s = ng + it.i_sfc;
        double ts_m = 0.0, u10_m = 0.0, v10_m = 0.0, swe_m = 0.0;
        for (int e = 0; e < ne; ++e) {
            ts_m  += static_cast<double>(tskin(e, gj_s, gi_s));
            u10_m += static_cast<double>(u10m(e, gj_s, gi_s));
            v10_m += static_cast<double>(v10m(e, gj_s, gi_s));
            swe_m += Kokkos::max(0.0, static_cast<double>(snow_v(e, gj_s, gi_s)));
        }
        ts_m  *= inv_ne;
        u10_m *= inv_ne;
        v10_m *= inv_ne;
        swe_m *= inv_ne;
        const double fl      = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(lm(gj_s, gi_s))));
        const double ice_f   = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(ice_v(gj_s, gi_s))));
        const double h_topo  = static_cast<double>(h_topo_v(gj_s, gi_s));
        // Reject surface-sensitive MW window channels (ch 0, 1, 2, 4) over sea-ice (>0.02),
        // snow (>1 mm), or land (>0.01) to prevent surface emissivity errors leaking into T2m/TPW.
        const bool is_mw_win = (ch == 0 || ch == 1 || ch == 2 || ch == 4);
        if (is_mw_win && (ice_f > 0.02 || swe_m > 1.0 || fl > 0.01)) {
            d_status(m) = -1;
            return;
        }
        // Screen mid-tropospheric O2 channel (ch 3, 53.6 GHz) over high terrain, snowpack, or sea ice
        // where reduced column O2 optical depth exposes surface emissivity uncertainty.
        if (ch == 3 && (h_topo > 1500.0 || swe_m > 5.0 || ice_f > 0.02)) {
            d_status(m) = -1;
            return;
        }
        const double wspd10  = Kokkos::sqrt(u10_m * u10_m + v10_m * v10_m);
        const double zen_deg = static_cast<double>(o.aux_param);
        const bool is_conical = (o.source_class == static_cast<int>(da::ObsSourceClass::MwConical));

        const VarAbiAllSkyColFetcher fetch{a, d_col};
        const VarAbiRadBuf buf{a, d_dn, d_up};
        const VarMwAllSkyJacWriter writer{a, a, d_col, d_jth, d_jqv};
        double dT_skin_k = 0.0;
        const double tb_bg = sat::MicrowaveSounderOp::eval_column_tb_and_jacobian_allsky_stream(
            ch, nz, fetch, ts_m, zen_deg, wspd10, fl, buf, writer, dT_skin_k, -1.0, is_conical);
        const double tb_clr = (lwp_iwp < 1.0e-6)
                                  ? tb_bg
                                  : sat::MicrowaveSounderOp::eval_column_tb_allsky_stream(
                                        ch, nz, VarAbiAllSkyClrFetcher{a, d_col}, ts_m, zen_deg, wspd10, fl, -1.0, is_conical);

        const double t_mid = (t_mid_w > 1.0e-6) ? (t_mid_sum / t_mid_w) : 255.0;
        it.abi_pred[0] = 1.0;
        it.abi_pred[1] = (pw_col - 20.0) / 20.0;
        it.abi_pred[2] = (t_mid - 255.0) / 15.0;
        it.abi_pred[3] = abi::zenith_deg_to_secant(zen_deg) - 1.0;

        double bias_bg = 0.0;
        if (do_varbc && ch >= 0 && ch < 6) {
            for (int p = 0; p < 4; ++p) {
                bias_bg += vbc_mw_beta.b[ch][p] * it.abi_pred[p];
            }
        }
        const double tb_obs = static_cast<double>(o.value);
        const double d_raw  = tb_obs - tb_bg;
        const double d_bc   = d_raw - bias_bg;
        if (!Kokkos::isfinite(tb_bg) || !Kokkos::isfinite(d_bc) || Kokkos::abs(d_bc) > 35.0) {
            d_status(m) = -1;
            return;
        }
        const double sig0   = Kokkos::max(1.0e-5, static_cast<double>(o.error_std));
        const double gb_sig = sat::MicrowaveSounderOp::geer_bauer_obs_error(ch, tb_obs - bias_bg, tb_bg, tb_clr);
        const double sig_ef = Kokkos::max(sig0, gb_sig);
        it.inv_sig = 1.0 / sig_ef;
        it.inv_r   = 1.0 / (sig_ef * sig_ef);
        it.vbc_w   = 1.0;
        it.c_tskin = (fl > 0.01) ? 0.0 : (dT_skin_k * (0.8 * fl));
        it.abi_idx = a;
        it.abi_ch  = -1;
        it.mw_ch   = ch;
        it.innov   = d_raw;
        d_out(m)    = it;
        d_status(m) = 7;
    });
}

// NVCC-safe device helper to sample synoptic increment dx_cur.f3 at a fine-grid bilinear corner
ECHO_INLINE double sample_dx_corner_dev(const View4D<double>& df3, int comp, int ck, int stride_syn,
                                        const int jjs[2], const int iis[2],
                                        const int jjf_int[2], const int iif_int[2], int c,
                                        double dx, double dy, int ny_s, int nx_s,
                                        double dx_s, double dy_s) {
    if (stride_syn == 1) return df3(comp, ck, jjs[c >> 1], iis[c & 1]);
    const double xm_c = (static_cast<double>(iif_int[c & 1]) + 0.5) * dx;
    const double ym_c = (static_cast<double>(jjf_int[c >> 1]) + 0.5) * dy;
    return sample_syn_2d(df3, comp, ck, xm_c, ym_c, ny_s, nx_s, dx_s, dy_s);
}

// W5.5: Re-evaluate nonlinear forward operators H(x_b + dx_cur) & re-linearize tangent-linear
// coefficients around the updated trajectory x_k = x_b + dx_cur without mutating `state` (0 B x_b snapshot!).
void re_eval_accepted_obs_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                              const VarAux& aux, const VarPhys& dx_cur,
                              const View1D<da::Observation>& d_in_acc,
                              const View1D<VarObsItem>& d_obs,
                              int n_obs) {
    if (n_obs <= 0) return;
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ny_s = aux.ny_s, nx_s = aux.nx_s, stride_syn = aux.stride_syn;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double dx_s = aux.dx_s, dy_s = aux.dy_s;
    const double g_cp = double(phys::g) / double(phys::cp);
    const double cp_rd = double(phys::cp) / double(phys::Rd);
    const double p0_d = double(phys::p0), rv_m1 = double(phys::rv_rd_m1);

    auto z_s = grid.z_s; auto dz_s = grid.dz_s;
    auto thbar = ref.theta_bar; auto pibar = ref.pi_bar; auto rhobar = ref.rho_bar;
    auto t2m = state.sfc.t2m; auto q2m = state.sfc.q2m; auto u10m = state.sfc.u10m; auto v10m = state.sfc.v10m;
    auto thp = state.theta_p; auto pip = state.pi_p; auto qv = state.qv; auto u = state.u; auto v = state.v;
    auto df3 = dx_cur.f3; auto dsfc = dx_cur.sfc;

    Kokkos::parallel_for("var3d.re_eval_obs", n_obs, KOKKOS_LAMBDA(int m) {
        VarObsItem it = d_obs(m);
        const auto tp = static_cast<da::ObsType>(it.type);
        if (da::is_col_jac_obs(tp)) return;  // Re-evaluated in dedicated ABI / GPSRO / MW GPU kernels
        const da::Observation o = d_in_acc(m);

        if (it.type <= 3) {
            const int jj[2] = {it.j0, it.j1}, ii[2] = {it.i0, it.i1};
            const double wh[4] = {(1.0 - it.wy) * (1.0 - it.wx), (1.0 - it.wy) * it.wx,
                                  it.wy * (1.0 - it.wx), it.wy * it.wx};
            double val = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int js = jj[c >> 1], is = ii[c & 1];
                const int gj = ng + js, gi = ng + is;
                double bg_c = 0.0;
                if (tp == da::ObsType::T2m)       { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(t2m(e, gj, gi)); }
                else if (tp == da::ObsType::Q2m)  { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(q2m(e, gj, gi)); }
                else if (tp == da::ObsType::U10m) { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(u10m(e, gj, gi)); }
                else                              { for (int e = 0; e < ne; ++e) bg_c += static_cast<double>(v10m(e, gj, gi)); }
                double vc = bg_c * inv_ne + dsfc(it.type, js, is);
                if (tp == da::ObsType::Q2m) vc = Kokkos::max(0.0, vc);
                val += wh[c] * vc;
            }
            it.innov = static_cast<double>(o.value) - val;
            d_obs(m) = it;
            return;
        }

        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const int jjf_int[2] = {jf0, jf1}, iif_int[2] = {if0, if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};
        const int jjs[2] = {it.j0, it.j1}, iis[2] = {it.i0, it.i1};

        if (tp == da::ObsType::Psfc) {
            const double z_stn = static_cast<double>(o.z_m);
            double p_cur = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double thpm = 0.0, pipm = 0.0, qvm = 0.0;
                for (int e = 0; e < ne; ++e) {
                    thpm += static_cast<double>(thp(e, 0, gj, gi));
                    pipm += static_cast<double>(pip(e, 0, gj, gi));
                    qvm  += Kokkos::max(0.0, static_cast<double>(qv(e, 0, gj, gi)));
                }
                const double dth0 = sample_dx_corner_dev(df3, 1, 0, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                const double dqv0 = sample_dx_corner_dev(df3, 2, 0, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                const double dpi0 = sample_dx_corner_dev(df3, 0, 0, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                const double th1  = Kokkos::max(150.0, static_cast<double>(thbar(0, gj, gi)) + thpm * inv_ne + dth0);
                const double qv1  = Kokkos::max(0.0, qvm * inv_ne + dqv0);
                const double thv1 = Kokkos::max(150.0, th1 * (1.0 + rv_m1 * qv1));
                const double pi1  = Kokkos::max(0.05, static_cast<double>(pibar(0, gj, gi)) + pipm * inv_ne + dpi0);
                const double dz   = static_cast<double>(z_s(0, gj, gi)) - z_stn;
                const double pi_s = Kokkos::max(0.05, pi1 + (g_cp / thv1) * dz);
                const double p_c  = p0_d * Kokkos::pow(pi_s, cp_rd);
                p_cur += whf[c] * p_c;
                const double dpdpi = cp_rd * p_c / pi_s;
                it.c_pi[c]  = dpdpi;
                it.c_thv[c] = -dpdpi * (g_cp * dz / (thv1 * thv1));
            }
            it.innov = static_cast<double>(o.value) - p_cur;
        } else if (tp == da::ObsType::IPW) {
            double pw_cur = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double col_pw = 0.0;
                for (int k = 0; k < nz; ++k) {
                    double qvm = 0.0;
                    for (int e = 0; e < ne; ++e) {
                        qvm += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                    }
                    const double qv_o = qvm * inv_ne;
                    const double dqv  = sample_dx_corner_dev(df3, 2, k, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                    const double qv_n = Kokkos::max(0.0, qv_o + dqv);
                    col_pw += static_cast<double>(rhobar(k, gj, gi)) * qv_n * static_cast<double>(dz_s(k, gj, gi));
                }
                pw_cur += whf[c] * col_pw;
            }
            it.innov = static_cast<double>(o.value) - pw_cur;
        } else {
            const int kk[2] = {it.k0, it.k1};
            const double wzk[2] = {1.0 - it.wz, it.wz};
            double cur = 0.0;
            for (int kz = 0; kz < 2; ++kz) {
                const int ck = kk[kz];
                for (int c = 0; c < 4; ++c) {
                    const int gj = jjf[c >> 1], gi = iif[c & 1];
                    double val_c = 0.0;
                    if (tp == da::ObsType::Theta3D) {
                        for (int e = 0; e < ne; ++e) val_c += static_cast<double>(thp(e, ck, gj, gi));
                        val_c = static_cast<double>(thbar(ck, gj, gi)) + val_c * inv_ne +
                                sample_dx_corner_dev(df3, 1, ck, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                    } else if (tp == da::ObsType::T3D) {
                        double thm = 0.0, pim = 0.0;
                        for (int e = 0; e < ne; ++e) {
                            thm += static_cast<double>(thp(e, ck, gj, gi));
                            pim += static_cast<double>(pip(e, ck, gj, gi));
                        }
                        const double dth_c = sample_dx_corner_dev(df3, 1, ck, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                        const double dpi_c = sample_dx_corner_dev(df3, 0, ck, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                        const double th_c  = Kokkos::max(150.0, static_cast<double>(thbar(ck, gj, gi)) + thm * inv_ne + dth_c);
                        const double pi_c  = Kokkos::max(0.05, static_cast<double>(pibar(ck, gj, gi)) + pim * inv_ne + dpi_c);
                        it.t3d_pi[kz * 4 + c] = pi_c;
                        it.t3d_th[kz * 4 + c] = th_c;
                        val_c = th_c * pi_c;
                    } else if (tp == da::ObsType::Qv3D) {
                        double qvm = 0.0;
                        for (int e = 0; e < ne; ++e) {
                            qvm += Kokkos::max(0.0, static_cast<double>(qv(e, ck, gj, gi)));
                        }
                        const double qv_o = qvm * inv_ne;
                        const double dqv  = sample_dx_corner_dev(df3, 2, ck, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                        val_c = Kokkos::max(0.0, qv_o + dqv);
                    } else if (tp == da::ObsType::U3D) {
                        for (int e = 0; e < ne; ++e) val_c += 0.5 * static_cast<double>(u(e, ck, gj, gi) + u(e, ck, gj, gi + 1));
                        val_c = val_c * inv_ne +
                                sample_dx_corner_dev(df3, 3, ck, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                    } else {
                        for (int e = 0; e < ne; ++e) val_c += 0.5 * static_cast<double>(v(e, ck, gj, gi) + v(e, ck, gj + 1, gi));
                        val_c = val_c * inv_ne +
                                sample_dx_corner_dev(df3, 4, ck, stride_syn, jjs, iis, jjf_int, iif_int, c, dx, dy, ny_s, nx_s, dx_s, dy_s);
                    }
                    cur += wzk[kz] * whf[c] * val_c;
                }
            }
            it.innov = static_cast<double>(o.value) - cur;
        }
        d_obs(m) = it;
    });
}

// W5.5: Re-evaluate nonlinear All-Sky GOES ABI radiative transfer & re-linearize column Jacobians
// around updated state x_k = x_b + dx_cur (0 B per-level stack arrays!).
void re_eval_accepted_abi_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                              const VarPhys& dx_cur,
                              const View1D<da::Observation>& d_in_acc,
                              const View1D<int>& d_abi_acc_idx,
                              int n_abi,
                              const View1D<VarObsItem>& d_obs,
                              const View2D<double>& d_jpi,
                              const View2D<double>& d_jth,
                              const View2D<double>& d_jqv) {
    if (n_abi <= 0) return;
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double cp_rd = double(phys::cp) / double(phys::Rd);

    View3D<double> d_col("var3d.abicol_re", n_abi, nz, 9);
    View2D<double> d_dn("var3d.abidn_re", n_abi, nz);
    View2D<double> d_up("var3d.abiup_re", n_abi, nz);

    auto dz_s   = grid.dz_s;
    auto thbar  = ref.theta_bar; auto pibar = ref.pi_bar; auto rhobar = ref.rho_bar;
    auto thp    = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;
    auto qc     = state.qc; auto qi = state.qi; auto qr = state.qr;
    const bool has_2cat = state.has_p3_2cat();
    auto qi2    = state.qi2;
    auto tskin  = state.sfc.t_skin; auto lm = state.sfc.land_mask;
    auto snow   = state.sfc.snow_swe; auto em_land = state.sfc.emiss_land;
    auto df3    = dx_cur.f3; auto dsfc = dx_cur.sfc;

    Kokkos::parallel_for("var3d.re_eval_abi", n_abi, KOKKOS_LAMBDA(int a) {
        const int m = d_abi_acc_idx(a);
        const da::Observation o = d_in_acc(m);
        VarObsItem it = d_obs(m);
        const int ch = it.abi_ch;
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};
        const int jjs[2] = {it.j0, it.j1}, iis[2] = {it.i0, it.i1};
        const double whs[4] = {(1.0 - it.wy) * (1.0 - it.wx), (1.0 - it.wy) * it.wx,
                               it.wy * (1.0 - it.wx), it.wy * it.wx};

        double pw_col = 0.0;
        double t_mid_sum = 0.0, t_mid_w = 0.0;

        for (int k = 0; k < nz; ++k) {
            double th_m = 0.0, pi_m = 0.0, qv_m = 0.0, qc_m = 0.0, qi_m = 0.0, qr_m = 0.0, am_m = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double e_th = 0.0, e_pi = 0.0, e_qv = 0.0, e_qc = 0.0, e_qi = 0.0, e_qr = 0.0;
                for (int e = 0; e < ne; ++e) {
                    e_th += static_cast<double>(thp(e, k, gj, gi));
                    e_pi += static_cast<double>(pip(e, k, gj, gi));
                    e_qv += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                    e_qc += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(e, k, gj, gi))));
                    double qik = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(e, k, gj, gi))));
                    if (has_2cat) qik += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(e, k, gj, gi))));
                    e_qi += qik;
                    e_qr += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qr(e, k, gj, gi))));
                }
                const double w = whf[c];
                th_m += w * (static_cast<double>(thbar(k, gj, gi)) + e_th * inv_ne);
                pi_m += w * Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)) + e_pi * inv_ne);
                qv_m += w * (e_qv * inv_ne);
                qc_m += w * (e_qc * inv_ne);
                qi_m += w * (e_qi * inv_ne);
                qr_m += w * (e_qr * inv_ne);
                am_m += w * (static_cast<double>(rhobar(k, gj, gi)) * static_cast<double>(dz_s(k, gj, gi)));
            }
            // Add exact synoptic column increment matching apply_H
            double dpi_k = 0.0, dth_k = 0.0, dqv_k = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int cj = jjs[c >> 1], ci = iis[c & 1];
                dpi_k += whs[c] * df3(0, k, cj, ci);
                dth_k += whs[c] * df3(1, k, cj, ci);
                dqv_k += whs[c] * df3(2, k, cj, ci);
            }
            const double qv_o = qv_m;
            pi_m = Kokkos::max(0.05, pi_m + dpi_k);
            th_m = Kokkos::max(150.0, th_m + dth_k);
            const double T_k  = th_m * pi_m;
            const double pf_k = Kokkos::pow(pi_m, cp_rd);
            qv_m = Kokkos::max(0.0, qv_o + dqv_k);
            d_col(a, k, 0) = T_k;
            d_col(a, k, 1) = qv_m;
            d_col(a, k, 2) = qc_m;
            d_col(a, k, 3) = qi_m;
            d_col(a, k, 4) = pf_k;
            d_col(a, k, 5) = am_m;
            d_col(a, k, 6) = th_m;
            d_col(a, k, 7) = pi_m;
            d_col(a, k, 8) = qr_m;
            const int jac_a = it.abi_idx;
            d_jpi(jac_a, k) = 0.0;
            d_jth(jac_a, k) = 0.0;
            d_jqv(jac_a, k) = 0.0;
            pw_col += qv_m * am_m;
            if (pf_k >= 0.30 && pf_k <= 0.70) {
                t_mid_sum += T_k * am_m;
                t_mid_w   += am_m;
            }
        }

        const int gj_s = ng + it.j_sfc, gi_s = ng + it.i_sfc;
        double ts_m = 0.0, sn_m = 0.0;
        for (int e = 0; e < ne; ++e) {
            ts_m += static_cast<double>(tskin(e, gj_s, gi_s));
            sn_m += Kokkos::max(0.0, static_cast<double>(snow(e, gj_s, gi_s)));
        }
        ts_m *= inv_ne; sn_m *= inv_ne;
        const double zen_deg = static_cast<double>(o.aux_param);
        const double fl = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(lm(gj_s, gi_s))));
        const bool had_tskin_sens = (ch == 3) && (it.c_tskin != 0.0);
        if (had_tskin_sens) {
            ts_m = Kokkos::max(200.0, Kokkos::min(340.0, ts_m + 0.8 * fl * dsfc(0, it.j_sfc, it.i_sfc)));
        }
        const double fs = Kokkos::min(1.0, sn_m / 25.0);
        const double em_l = static_cast<double>(em_land(gj_s, gi_s)) +
                            Kokkos::max(0.0, (fs - 0.2) / 0.8) * Kokkos::max(0.0, 0.985 - static_cast<double>(em_land(gj_s, gi_s)));
        const double em_ocean = abi::ocean_ir103_emissivity(zen_deg);
        const double em_sfc = fl * em_l + (1.0 - fl) * em_ocean;

        const VarAbiAllSkyColFetcher fetch{a, d_col};
        const VarAbiRadBuf buf{a, d_dn, d_up};
        const VarAbiAllSkyJacWriter writer{a, it.abi_idx, d_col, d_jpi, d_jth, d_jqv};
        double dT_skin_k = 0.0;
        const double bt_cur = abi::eval_column_bt_and_jacobian_allsky_stream(
            ch, nz, fetch, ts_m, em_sfc, zen_deg, buf, writer, dT_skin_k);

        const double bt_obs = static_cast<double>(o.value);
        const double t_mid = (t_mid_w > 1.0e-6) ? (t_mid_sum / t_mid_w) : 255.0;
        it.c_tskin     = had_tskin_sens ? (dT_skin_k * (0.8 * fl)) : 0.0;
        it.abi_pred[0] = 1.0;
        it.abi_pred[1] = (ch == 3) ? 0.0 : ((pw_col - 20.0) / 20.0);
        it.abi_pred[2] = (ch == 3) ? 0.0 : ((t_mid - 255.0) / 15.0);
        it.abi_pred[3] = abi::zenith_deg_to_secant(zen_deg) - 1.0;
        it.innov       = bt_obs - bt_cur;
        d_obs(m)       = it;
    });
}

// W5.5 + W5.1: Re-evaluate nonlinear GPS-RO bending angle & re-linearize column Jacobians
// around updated trajectory x_k = x_b + dx_cur (0 B per-level stack arrays!).
void re_eval_accepted_gpsro_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                                const VarPhys& dx_cur,
                                const View1D<da::Observation>& d_in_acc,
                                const View1D<int>& d_ro_acc_idx,
                                int n_ro,
                                const View1D<VarObsItem>& d_obs,
                                const View2D<double>& d_jpi,
                                const View2D<double>& d_jth,
                                const View2D<double>& d_jqv) {
    if (n_ro <= 0) return;
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double cp_rd = double(phys::cp) / double(phys::Rd);
    const double p0_d  = double(phys::p0);

    View3D<double> d_col("var3d.rocol_re", n_ro, nz, 7);

    auto z_s   = grid.z_s;
    auto thbar = ref.theta_bar; auto pibar = ref.pi_bar;
    auto thp   = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;
    auto df3   = dx_cur.f3;

    Kokkos::parallel_for("var3d.re_eval_gpsro", n_ro, KOKKOS_LAMBDA(int a) {
        const int m = d_ro_acc_idx(a);
        const da::Observation o = d_in_acc(m);
        VarObsItem it = d_obs(m);
        const int jac_a = it.abi_idx;
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};
        const int jjs[2] = {it.j0, it.j1}, iis[2] = {it.i0, it.i1};
        const double whs[4] = {(1.0 - it.wy) * (1.0 - it.wx), (1.0 - it.wy) * it.wx,
                               it.wy * (1.0 - it.wx), it.wy * it.wx};

        for (int k = 0; k < nz; ++k) {
            double th_m = 0.0, pi_m = 0.0, qv_m = 0.0, z_m = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double e_th = 0.0, e_pi = 0.0, e_qv = 0.0;
                for (int e = 0; e < ne; ++e) {
                    e_th += static_cast<double>(thp(e, k, gj, gi));
                    e_pi += static_cast<double>(pip(e, k, gj, gi));
                    e_qv += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                }
                const double w = whf[c];
                th_m += w * (static_cast<double>(thbar(k, gj, gi)) + e_th * inv_ne);
                pi_m += w * Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)) + e_pi * inv_ne);
                qv_m += w * (e_qv * inv_ne);
                z_m  += w * static_cast<double>(z_s(k, gj, gi));
            }
            double dpi_k = 0.0, dth_k = 0.0, dqv_k = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int cj = jjs[c >> 1], ci = iis[c & 1];
                dpi_k += whs[c] * df3(0, k, cj, ci);
                dth_k += whs[c] * df3(1, k, cj, ci);
                dqv_k += whs[c] * df3(2, k, cj, ci);
            }
            pi_m = Kokkos::max(0.05, pi_m + dpi_k);
            th_m = Kokkos::max(150.0, th_m + dth_k);
            qv_m = Kokkos::max(0.0, qv_m + dqv_k);
            const double T_k    = th_m * pi_m;
            const double P_k    = p0_d * Kokkos::pow(pi_m, cp_rd);
            const double dP_dpi = cp_rd * P_k / pi_m;
            d_col(a, k, 0) = T_k;
            d_col(a, k, 1) = qv_m;
            d_col(a, k, 2) = P_k;
            d_col(a, k, 3) = z_m;
            d_col(a, k, 4) = th_m;
            d_col(a, k, 5) = pi_m;
            d_col(a, k, 6) = dP_dpi;
            d_jpi(jac_a, k) = 0.0;
            d_jth(jac_a, k) = 0.0;
            d_jqv(jac_a, k) = 0.0;
        }

        const double a_tgt = sat::GPSROOperator::impact_height_to_param(static_cast<double>(o.z_m));
        const VarGpsroColFetcher fetch{a, d_col};
        const VarGpsroAdjWriter writer{a, jac_a, d_col, d_jpi, d_jth, d_jqv};
        const double alpha_cur = sat::GPSROOperator::eval_bending_angle_adj_stream(
            nz, fetch, a_tgt, 1.0, writer);
        it.innov = static_cast<double>(o.value) - alpha_cur;
        d_obs(m) = it;
    });
}

// W5.5 + W5.1: Re-evaluate nonlinear All-Sky Microwave Tb & re-linearize column Jacobians
// around updated trajectory x_k = x_b + dx_cur (0 B per-level stack arrays!).
void re_eval_accepted_mw_gpu(const Grid& grid, const ReferenceState& ref, const State& state,
                             const VarPhys& dx_cur,
                             const View1D<da::Observation>& d_in_acc,
                             const View1D<int>& d_mw_acc_idx,
                             int n_mw,
                             const View1D<VarObsItem>& d_obs,
                             const View2D<double>& d_jpi,
                             const View2D<double>& d_jth,
                             const View2D<double>& d_jqv) {
    if (n_mw <= 0) return;
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const double dx = grid.cfg.dx, dy = grid.cfg.dy;
    const double cp_rd = double(phys::cp) / double(phys::Rd);

    View3D<double> d_col("var3d.mwcol_re", n_mw, nz, 9);
    View2D<double> d_dn("var3d.mwdn_re", n_mw, nz);
    View2D<double> d_up("var3d.mwup_re", n_mw, nz);

    auto dz_s   = grid.dz_s;
    auto thbar  = ref.theta_bar; auto pibar = ref.pi_bar; auto rhobar = ref.rho_bar;
    auto thp    = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;
    auto qc     = state.qc; auto qi = state.qi; auto qr = state.qr;
    const bool has_2cat = state.has_p3_2cat();
    auto qi2    = state.qi2;
    auto tskin  = state.sfc.t_skin; auto lm = state.sfc.land_mask;
    auto u10m   = state.sfc.u10m;   auto v10m = state.sfc.v10m;
    auto ice_v  = state.sfc.ice_frac; auto snow_v = state.sfc.snow_swe;
    auto df3    = dx_cur.f3; auto dsfc = dx_cur.sfc;

    Kokkos::parallel_for("var3d.re_eval_mw", n_mw, KOKKOS_LAMBDA(int a) {
        const int m = d_mw_acc_idx(a);
        const da::Observation o = d_in_acc(m);
        VarObsItem it = d_obs(m);
        const int ch = it.mw_ch;
        const int jac_a = it.abi_idx;
        const double ox = static_cast<double>(o.x_m), oy = static_cast<double>(o.y_m);
        const double fif = ox / dx - 0.5;
        const double fjf = (ny > 1) ? (oy / dy - 0.5) : 0.0;
        const int if0 = Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(fif))));
        const int if1 = Kokkos::min(nx - 1, if0 + 1);
        const double wxf = Kokkos::max(0.0, Kokkos::min(1.0, fif - static_cast<double>(if0)));
        const int jf0 = Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(fjf))));
        const int jf1 = Kokkos::min(ny - 1, jf0 + 1);
        const double wyf = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fjf - static_cast<double>(jf0))) : 0.0;
        const int jjf[2] = {ng + jf0, ng + jf1}, iif[2] = {ng + if0, ng + if1};
        const double whf[4] = {(1.0 - wyf) * (1.0 - wxf), (1.0 - wyf) * wxf, wyf * (1.0 - wxf), wyf * wxf};
        const int jjs[2] = {it.j0, it.j1}, iis[2] = {it.i0, it.i1};
        const double whs[4] = {(1.0 - it.wy) * (1.0 - it.wx), (1.0 - it.wy) * it.wx,
                               it.wy * (1.0 - it.wx), it.wy * it.wx};

        double pw_col = 0.0;
        double t_mid_sum = 0.0, t_mid_w = 0.0;
        for (int k = 0; k < nz; ++k) {
            double th_m = 0.0, pi_m = 0.0, qv_m = 0.0, qc_m = 0.0, qi_m = 0.0, qr_m = 0.0, am_m = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int gj = jjf[c >> 1], gi = iif[c & 1];
                double e_th = 0.0, e_pi = 0.0, e_qv = 0.0, e_qc = 0.0, e_qi = 0.0, e_qr = 0.0;
                for (int e = 0; e < ne; ++e) {
                    e_th += static_cast<double>(thp(e, k, gj, gi));
                    e_pi += static_cast<double>(pip(e, k, gj, gi));
                    e_qv += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                    e_qc += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(e, k, gj, gi))));
                    double qik = Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(e, k, gj, gi))));
                    if (has_2cat) qik += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(e, k, gj, gi))));
                    e_qi += qik;
                    e_qr += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qr(e, k, gj, gi))));
                }
                const double w = whf[c];
                th_m += w * (static_cast<double>(thbar(k, gj, gi)) + e_th * inv_ne);
                pi_m += w * Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi)) + e_pi * inv_ne);
                qv_m += w * (e_qv * inv_ne);
                qc_m += w * (e_qc * inv_ne);
                qi_m += w * (e_qi * inv_ne);
                qr_m += w * (e_qr * inv_ne);
                am_m += w * (static_cast<double>(rhobar(k, gj, gi)) * static_cast<double>(dz_s(k, gj, gi)));
            }
            double dpi_k = 0.0, dth_k = 0.0, dqv_k = 0.0;
            for (int c = 0; c < 4; ++c) {
                const int cj = jjs[c >> 1], ci = iis[c & 1];
                dpi_k += whs[c] * df3(0, k, cj, ci);
                dth_k += whs[c] * df3(1, k, cj, ci);
                dqv_k += whs[c] * df3(2, k, cj, ci);
            }
            pi_m = Kokkos::max(0.05, pi_m + dpi_k);
            th_m = Kokkos::max(150.0, th_m + dth_k);
            qv_m = Kokkos::max(0.0, qv_m + dqv_k);
            const double T_k  = th_m * pi_m;
            const double pf_k = Kokkos::pow(pi_m, cp_rd);
            d_col(a, k, 0) = T_k;
            d_col(a, k, 1) = qv_m;
            d_col(a, k, 2) = qc_m;
            d_col(a, k, 3) = qi_m;
            d_col(a, k, 4) = pf_k;
            d_col(a, k, 5) = am_m;
            d_col(a, k, 6) = th_m;
            d_col(a, k, 7) = pi_m;
            d_col(a, k, 8) = qr_m;
            d_jpi(jac_a, k) = 0.0;
            d_jth(jac_a, k) = 0.0;
            d_jqv(jac_a, k) = 0.0;
            pw_col += qv_m * am_m;
            if (pf_k >= 0.30 && pf_k <= 0.70) {
                t_mid_sum += T_k * am_m;
                t_mid_w   += am_m;
            }
        }

        const int gj_s = ng + it.j_sfc, gi_s = ng + it.i_sfc;
        double ts_m = 0.0, u10_m = 0.0, v10_m = 0.0;
        for (int e = 0; e < ne; ++e) {
            ts_m  += static_cast<double>(tskin(e, gj_s, gi_s));
            u10_m += static_cast<double>(u10m(e, gj_s, gi_s));
            v10_m += static_cast<double>(v10m(e, gj_s, gi_s));
        }
        ts_m  *= inv_ne;
        u10_m *= inv_ne;
        v10_m *= inv_ne;
        const double fl      = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(lm(gj_s, gi_s))));
        const double wspd10  = Kokkos::sqrt(u10_m * u10_m + v10_m * v10_m);
        const double zen_deg = static_cast<double>(o.aux_param);
        const bool is_conical = (o.source_class == static_cast<int>(da::ObsSourceClass::MwConical));
        if (fl <= 0.01) {
            ts_m = Kokkos::max(200.0, Kokkos::min(340.0, ts_m + 0.8 * fl * dsfc(0, it.j_sfc, it.i_sfc)));
        }

        const VarAbiAllSkyColFetcher fetch{a, d_col};
        const VarAbiRadBuf buf{a, d_dn, d_up};
        const VarMwAllSkyJacWriter writer{a, jac_a, d_col, d_jth, d_jqv};
        double dT_skin_k = 0.0;
        const double tb_cur = sat::MicrowaveSounderOp::eval_column_tb_and_jacobian_allsky_stream(
            ch, nz, fetch, ts_m, zen_deg, wspd10, fl, buf, writer, dT_skin_k, -1.0, is_conical);

        const double t_mid = (t_mid_w > 1.0e-6) ? (t_mid_sum / t_mid_w) : 255.0;
        it.c_tskin     = (fl > 0.01) ? 0.0 : (dT_skin_k * (0.8 * fl));
        it.abi_pred[0] = 1.0;
        it.abi_pred[1] = (pw_col - 20.0) / 20.0;
        it.abi_pred[2] = (t_mid - 255.0) / 15.0;
        it.abi_pred[3] = abi::zenith_deg_to_secant(zen_deg) - 1.0;
        it.innov       = static_cast<double>(o.value) - tb_cur;
        d_obs(m)       = it;
    });
}

// Unified staggered velocity increment kernel (Axis 0 = u-faces, Axis 1 = v-faces; periodic-aware & mask-isolated)
template <int Axis>
void apply_staggered_vel_gpu(const Grid& grid, const ReferenceState& ref, const VarAux& aux,
                             const VarPhys& dx, bool has_syn, bool has_sfc, State& state,
                             const View2D<float>& d_inv_u10_fac,
                             int e_limit = -1, bool taper_syn_wind = true, bool coast_block = true) {
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int nz_act = (aux.nz > 0 && aux.nz < nz) ? aux.nz : nz;
    const bool do_top_taper = (aux.pass2_meso_mode && nz_act < nz);
    const int k_taper_start = (nz_act > 5) ? (nz_act - 5) : 0;
    const double inv_taper_span = 1.0 / static_cast<double>(std::max(1, (nz_act - 1) - k_taper_start));
    const int ne = state.n_ens;
    const int ne_apply = (e_limit > 0 && e_limit < ne) ? e_limit : ne;
    const float inv_ne_f = 1.0f / static_cast<float>(std::max(1, ne));
    const int ny_s = aux.ny_s, nx_s = aux.nx_s;
    const double dx_f = aux.dx, dy_f = aux.dy, dx_s = aux.dx_s, dy_s = aux.dy_s;
    const bool per = (Axis == 0) ? (grid.cfg.bc_x == BoundaryType::Periodic)
                                 : (grid.cfg.bc_y == BoundaryType::Periodic);
    const bool open_x = (grid.cfg.bc_x != BoundaryType::Periodic) && (nx >= 40);
    const bool open_y = (grid.cfg.bc_y != BoundaryType::Periodic) && (ny >= 40);
    const int n0 = (Axis == 0) ? ny : (ny + 1);
    const int n1 = (Axis == 0) ? (nx + 1) : nx;
    constexpr int syn_comp = (Axis == 0) ? 3 : 4;
    constexpr int pbl_comp = (Axis == 0) ? 2 : 3;

    auto z_s = grid.z_s; auto z_w = grid.z_w; auto thbar = ref.theta_bar;
    auto lm = state.sfc.land_mask; auto z0l = state.sfc.z0_land; auto thp = state.theta_p;
    auto vel = (Axis == 0) ? state.u : state.v;
    auto d_f3 = dx.f3; auto d_sfc = dx.sfc;
    auto lm_syn = aux.lm_syn;

    Kokkos::parallel_for(
        (Axis == 0) ? "var3d.apply_u" : "var3d.apply_v",
        make_policy_2d(n0, n1),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            int jl, jr, il, ir;
            if (Axis == 0) {
                jl = jr = j;
                il = (i > 0) ? (i - 1) : (per ? (nx - 1) : 0);
                ir = (i < nx) ? i : (per ? 0 : (nx - 1));
            } else {
                il = ir = i;
                jl = (j > 0) ? (j - 1) : (per ? (ny - 1) : 0);
                jr = (j < ny) ? j : (per ? 0 : (ny - 1));
            }
            const int gjl = ng + jl, gjr = ng + jr, gil = ng + il, gir = ng + ir;
            const double xm_l = (static_cast<double>(il) + 0.5) * dx_f;
            const double xm_r = (static_cast<double>(ir) + 0.5) * dx_f;
            const double ym_l = (static_cast<double>(jl) + 0.5) * dy_f;
            const double ym_r = (static_cast<double>(jr) + 0.5) * dy_f;
            const int lnd_l   = (static_cast<double>(lm(gjl, gil)) >= 0.5) ? 1 : 0;
            const int lnd_r   = (static_cast<double>(lm(gjr, gir)) >= 0.5) ? 1 : 0;

            const bool same_mask = (!coast_block) || (lnd_l == lnd_r);
            const double t_f = (has_sfc && same_mask)
                                   ? (0.5 * (d_sfc(pbl_comp, jl, il) + d_sfc(pbl_comp, jr, ir)))
                                   : 0.0;
            const bool do_pbl = (Kokkos::abs(t_f) > 1.0e-12);
            const float z_pbl = do_pbl ? oi_compute_zpbl_eff(nz, ne, gjl, gil, inv_ne_f, z_s, z_w, thbar, thp) : 400.0f;
            const float inv_z2 = 1.0f / (z_pbl * z_pbl);
            const float z_cut  = 3.0f * z_pbl;
            const bool has_inv_u10 = (d_inv_u10_fac.extent_int(0) == ny && d_inv_u10_fac.extent_int(1) == nx);
            const float inv_u10_face = has_inv_u10
                                           ? (0.5f * (d_inv_u10_fac(jl, il) + d_inv_u10_fac(jr, ir)))
                                           : 0.0f;

            double w_lbc = 1.0;
            if (open_x) {
                const int d_x = Kokkos::min(il, (nx - 1) - ir);
                if (d_x < 8) {
                    const double s = Kokkos::sin(0.5 * 3.14159265358979323846 * (static_cast<double>(d_x) / 8.0));
                    w_lbc = Kokkos::min(w_lbc, s * s);
                }
            }
            if (open_y) {
                const int d_y = Kokkos::min(jl, (ny - 1) - jr);
                if (d_y < 8) {
                    const double s = Kokkos::sin(0.5 * 3.14159265358979323846 * (static_cast<double>(d_y) / 8.0));
                    w_lbc = Kokkos::min(w_lbc, s * s);
                }
            }
            if (w_lbc <= 0.0) return;

            for (int k = 0; k < nz; ++k) {
                const float z_agl = Kokkos::max(0.0f, 0.5f * static_cast<float>(
                    (z_s(k, gjl, gil) - z_w(0, gjl, gil)) + (z_s(k, gjr, gir) - z_w(0, gjr, gir))));
                const double z_agl_d = static_cast<double>(z_agl);
                // Smoothly taper synoptic upper-air wind increments to 0 below 100 m AGL (smoothstep 100..600 m)
                // so nocturnal VAD/RAOB LLJ obs constrain 100-400 m while protecting the surface layer (k=0).
                const double t_syn = Kokkos::max(0.0, Kokkos::min(1.0, (z_agl_d - 100.0) / 500.0));
                const double w_syn_pbl = taper_syn_wind ? (t_syn * t_syn * (3.0 - 2.0 * t_syn)) : 1.0;
                double w_face_coast = 1.0;
                if (!same_mask && coast_block) {
                    if (z_agl_d <= 1000.0) {
                        w_face_coast = 0.0;
                    } else if (z_agl_d < 1500.0) {
                        const double tc = (z_agl_d - 1000.0) / 500.0;
                        w_face_coast = tc * tc * (3.0 - 2.0 * tc);
                    }
                }
                double w_top = (k < nz_act) ? 1.0 : 0.0;
                if (do_top_taper && k >= k_taper_start && k < nz_act) {
                    const double ft = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(k - k_taper_start) * inv_taper_span));
                    const double ct = Kokkos::cos(0.5 * 3.14159265358979323846 * ft);
                    w_top = ct * ct;
                }
                const double dv_syn_k = (has_syn && w_top > 0.0 && w_face_coast > 0.0)
                    ? (w_top * w_face_coast * w_syn_pbl * 0.5 *
                       (sample_syn_2d_masked(d_f3, syn_comp, k, xm_l, ym_l, ny_s, nx_s, dx_s, dy_s,
                                             lm_syn, lnd_l, z_agl_d, coast_block) +
                        sample_syn_2d_masked(d_f3, syn_comp, k, xm_r, ym_r, ny_s, nx_s, dx_s, dy_s,
                                             lm_syn, lnd_r, z_agl_d, coast_block)))
                    : 0.0;
                double dv_f = dv_syn_k;
                if (do_pbl && z_agl <= z_cut) {
                    const float sc = oi_most_wind_scale(gjl, gil, z_agl, lm, z0l, (k == 0) ? inv_u10_face : 0.0f);
                    const double dv_pbl_k = static_cast<double>(Kokkos::exp(-(z_agl * z_agl) * inv_z2) * sc) * t_f;
                    dv_f += pbl_overlap_resid(dv_pbl_k, dv_syn_k);
                }
                dv_f = Kokkos::max(-20.0, Kokkos::min(20.0, w_lbc * dv_f));
                if (dv_f != 0.0) {
                    for (int e = 0; e < ne_apply; ++e) vel(e, k, gj, gi) += static_cast<Real>(dv_f);
                }
            }
        });
}

// NVCC-safe device smoothstep helper (avoids nested lambda inside KOKKOS_LAMBDA)
ECHO_INLINE double smoothstep01_dev(double lo, double hi, double x) {
    const double t = Kokkos::max(0.0, Kokkos::min(1.0, (x - lo) / Kokkos::max(1.0e-6, hi - lo)));
    return t * t * (3.0 - 2.0 * t);
}

// Apply converged 3D-Var increments (spread-preserving, stability-aware z_pbl, S-3 coastal f_land, zero tail cancellation)
void apply_3dvar_increments_gpu(const Grid& grid, const ReferenceState& ref, const VarAux& aux,
                                const VarPhys& dx, bool has_syn, bool has_sfc, State& state,
                                bool wind_inc_member0_only = false, bool taper_syn_wind = true,
                                bool coast_block = true, bool taper_syn_pbl = false) {
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int nz_act = (aux.nz > 0 && aux.nz < nz) ? aux.nz : nz;
    const bool do_top_taper = (aux.pass2_meso_mode && nz_act < nz);
    const int k_taper_start = (nz_act > 5) ? (nz_act - 5) : 0;
    const double inv_taper_span = 1.0 / static_cast<double>(std::max(1, (nz_act - 1) - k_taper_start));
    const int ne = state.n_ens;
    const float inv_ne_f = 1.0f / static_cast<float>(std::max(1, ne));
    const int ny_s = aux.ny_s, nx_s = aux.nx_s;
    const double dx_f = aux.dx, dy_f = aux.dy, dx_s = aux.dx_s, dy_s = aux.dy_s;
    const double p0_d = double(phys::p0), cp_rd_d = double(phys::cp) / double(phys::Rd);
    const Real T0_r = Real(phys::T0);
    const bool update_sfc_diag = (has_sfc || has_syn);
    const bool open_x = (grid.cfg.bc_x != BoundaryType::Periodic) && (nx >= 40);
    const bool open_y = (grid.cfg.bc_y != BoundaryType::Periodic) && (ny >= 40);

    auto z_s = grid.z_s; auto z_w = grid.z_w;
    auto thbar = ref.theta_bar; auto pibar = ref.pi_bar;
    auto lm = state.sfc.land_mask; auto snow = state.sfc.snow_swe; auto pblh_sfc = state.sfc.pblh;
    auto t2m = state.sfc.t2m; auto q2m = state.sfc.q2m; auto u10m = state.sfc.u10m; auto v10m = state.sfc.v10m;
    auto tskin = state.sfc.t_skin; auto tsoil = state.sfc.t_soil; auto tveg = state.sfc.t_veg;
    auto tsnow0 = state.sfc.t_snow0; auto tsnow1 = state.sfc.t_snow1;
    auto thp = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;
    auto d_f3 = dx.f3; auto d_sfc = dx.sfc;
    auto lm_syn = aux.lm_syn;
    auto sfc_cov = aux.sfc_obs_cov;
    const bool has_sfc_cov = (taper_syn_pbl && sfc_cov.extent_int(0) == 2 &&
                              sfc_cov.extent_int(1) == ny && sfc_cov.extent_int(2) == nx);

    // Precompute exact reciprocal of step_surface's effective u10_fac = spd10 / spd_k0
    // BEFORE u10m/v10m or u/v are modified so u & v share identical isotropic MOST wind scaling.
    View2D<float> d_inv_u10_fac;
    if (has_sfc) {
        d_inv_u10_fac = View2D<float>("var3d.inv_u10_fac", ny, nx);
        auto u_bg = state.u;
        auto v_bg = state.v;
        Kokkos::parallel_for(
            "var3d.precompute_inv_u10_fac", make_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                const int gj = ng + j, gi = ng + i;
                float u10_m = 0.0f, v10_m = 0.0f, u0_m = 0.0f, v0_m = 0.0f;
                for (int e = 0; e < ne; ++e) {
                    u10_m += static_cast<float>(u10m(e, gj, gi));
                    v10_m += static_cast<float>(v10m(e, gj, gi));
                    u0_m  += 0.5f * static_cast<float>(u_bg(e, 0, gj, gi) + u_bg(e, 0, gj, gi + 1));
                    v0_m  += 0.5f * static_cast<float>(v_bg(e, 0, gj, gi) + v_bg(e, 0, gj + 1, gi));
                }
                u10_m *= inv_ne_f; v10_m *= inv_ne_f;
                u0_m  *= inv_ne_f; v0_m  *= inv_ne_f;
                const float spd10 = Kokkos::sqrt(u10_m * u10_m + v10_m * v10_m);
                const float spd0  = Kokkos::sqrt(u0_m * u0_m + v0_m * v0_m);
                d_inv_u10_fac(j, i) = (spd10 >= 0.5f && spd0 >= 0.5f)
                                          ? Kokkos::max(1.0f, Kokkos::min(2.2f, spd0 / spd10))
                                          : 0.0f;
            });
    }

    Kokkos::parallel_for(
        "var3d.apply_scalars", make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            double w_lbc = 1.0;
            if (open_x) {
                const int d_x = Kokkos::min(i, (nx - 1) - i);
                if (d_x < 8) {
                    const double s = Kokkos::sin(0.5 * 3.14159265358979323846 * (static_cast<double>(d_x) / 8.0));
                    w_lbc = Kokkos::min(w_lbc, s * s);
                }
            }
            if (open_y) {
                const int d_y = Kokkos::min(j, (ny - 1) - j);
                if (d_y < 8) {
                    const double s = Kokkos::sin(0.5 * 3.14159265358979323846 * (static_cast<double>(d_y) / 8.0));
                    w_lbc = Kokkos::min(w_lbc, s * s);
                }
            }
            if (w_lbc <= 0.0) return;

            const int gj = ng + j, gi = ng + i;
            const double xm = (static_cast<double>(i) + 0.5) * dx_f;
            const double ym = (static_cast<double>(j) + 0.5) * dy_f;
            const double z0_w = static_cast<double>(z_w(0, gj, gi));
            const int cell_is_land = (static_cast<double>(lm(gj, gi)) >= 0.5) ? 1 : 0;
            const double cov_t = has_sfc_cov ? sfc_cov(0, j, i) : 0.0;
            const double cov_q = has_sfc_cov ? sfc_cov(1, j, i) : 0.0;
            const double z_agl_0 = Kokkos::max(0.0, static_cast<double>(z_s(0, gj, gi)) - z0_w);
            // Screen-level (z = 2 m <= 40 m -> ws_screen == 0) synoptic weight: exact 1:1 apply_H match
            // at assimilated T2m/Q2m stations & over water (cov==1), full synoptic coupling in data-voids (cov==0).
            const double w_syn_t0 = 1.0 - cov_t;
            const double w_syn_q0 = 1.0 - cov_q;

            double dth0_s = 0.0, dqv0_s = 0.0, s_t = 0.0;
            if (has_syn) {
                dth0_s = Kokkos::max(-12.0, Kokkos::min(12.0, w_lbc * w_syn_t0 *
                    sample_syn_2d_masked(d_f3, 1, 0, xm, ym, ny_s, nx_s, dx_s, dy_s, lm_syn, cell_is_land, z_agl_0, coast_block)));
                dqv0_s = Kokkos::max(-0.006, Kokkos::min(0.006, w_lbc * w_syn_q0 *
                    sample_syn_2d_masked(d_f3, 2, 0, xm, ym, ny_s, nx_s, dx_s, dy_s, lm_syn, cell_is_land, z_agl_0, coast_block)));
                double pim0 = 0.0;
                for (int e = 0; e < ne; ++e) pim0 += static_cast<double>(pip(e, 0, gj, gi));
                const double pi0_m = Kokkos::max(0.05, static_cast<double>(pibar(0, gj, gi)) + pim0 * static_cast<double>(inv_ne_f));
                s_t = pi0_m * dth0_s;
            }
            const double t_t = has_sfc ? Kokkos::max(-8.0, Kokkos::min(8.0, w_lbc * d_sfc(0, j, i))) : 0.0;
            const double t_q = has_sfc ? Kokkos::max(-0.004, Kokkos::min(0.004, w_lbc * d_sfc(1, j, i))) : 0.0;
            const double t_u = has_sfc ? Kokkos::max(-12.0, Kokkos::min(12.0, w_lbc * d_sfc(2, j, i))) : 0.0;
            const double t_v = has_sfc ? Kokkos::max(-12.0, Kokkos::min(12.0, w_lbc * d_sfc(3, j, i))) : 0.0;

            // Overlap-free PBL residual (0 for co-located agreement & distant tails -> zero double-count / cancellation!)
            // When taper_syn_pbl is active (n_sfc > 0), w_syn_0 == 0 below 250 m AGL so dt2 == t_t and dq2 == t_q (exact 1:1 apply_H match!).
            const double dt_pbl = pbl_overlap_resid(t_t, s_t);
            const double dq_pbl = pbl_overlap_resid(t_q, dqv0_s);
            const double dt2    = Kokkos::max(-8.0, Kokkos::min(8.0, s_t + dt_pbl));
            const double dq2    = Kokkos::max(-0.004, Kokkos::min(0.004, dqv0_s + dq_pbl));
            const double du10   = t_u;
            const double dv10   = t_v;

            const bool do_pbl_sc = (Kokkos::abs(dt_pbl) > 1.0e-12 || Kokkos::abs(dq_pbl) > 1.0e-14);
            const double z_pbl = static_cast<double>(
                do_pbl_sc ? oi_compute_zpbl_eff(nz, ne, gj, gi, inv_ne_f, z_s, z_w, thbar, thp) : 400.0f);

            // DA-PBL1 (with #212 Leg-1 f_rl guard): Lid-guarded PBL & residual-layer thermodynamic coupling
            double pblh_sum = 0.0;
            for (int e = 0; e < ne; ++e) pblh_sum += static_cast<double>(pblh_sfc(e, gj, gi));
            const double pblh_m = Kokkos::max(120.0, Kokkos::min(1200.0, pblh_sum * static_cast<double>(inv_ne_f)));

            double z_lid = 1150.0;
            double z_lid_aloft = 1150.0;
            double th_0 = 0.0, th_150 = 0.0, th_250 = 0.0;
            bool got_150 = false, got_250 = false;
            double z_prev = 0.0, th_prev = 0.0;
            for (int k = 0; k < nz; ++k) {
                const double z_k = Kokkos::max(0.0, static_cast<double>(z_s(k, gj, gi)) - z0_w);
                double thp_k = 0.0;
                for (int e = 0; e < ne; ++e) thp_k += static_cast<double>(thp(e, k, gj, gi));
                const double th_k = static_cast<double>(thbar(k, gj, gi)) + thp_k * static_cast<double>(inv_ne_f);
                if (k == 0) {
                    th_0 = th_k;
                    th_150 = th_k;
                    th_250 = th_k;
                } else {
                    if (!got_150 && z_k >= 150.0) {
                        const double f = (z_k > z_prev + 1.0e-3) ? ((150.0 - z_prev) / (z_k - z_prev)) : 1.0;
                        th_150 = th_prev + Kokkos::max(0.0, Kokkos::min(1.0, f)) * (th_k - th_prev);
                        got_150 = true;
                    }
                    if (!got_250 && z_k >= 250.0) {
                        const double f = (z_k > z_prev + 1.0e-3) ? ((250.0 - z_prev) / (z_k - z_prev)) : 1.0;
                        th_250 = th_prev + Kokkos::max(0.0, Kokkos::min(1.0, f)) * (th_k - th_prev);
                        got_250 = true;
                    }
                    if (z_k >= 180.0 && z_k <= 1300.0 && z_lid >= 1150.0) {
                        const double dth_dz = (th_k - th_prev) / Kokkos::max(10.0, z_k - z_prev);
                        if (dth_dz >= 0.0085 && (th_k - th_150) >= 2.2) {
                            z_lid = z_k;
                        }
                    }
                    if (z_k >= 350.0 && z_k <= 1300.0 && z_lid_aloft >= 1150.0) {
                        const double dth_dz = (th_k - th_prev) / Kokkos::max(10.0, z_k - z_prev);
                        if (dth_dz >= 0.0085 && (th_k - th_250) >= 2.2) {
                            z_lid_aloft = z_k;
                        }
                    }
                }
                z_prev = z_k;
                th_prev = th_k;
                if (z_k > 1350.0) break;
            }
            const double dth_sbl = th_250 - th_0;
            const double w_sfc_rad_inv = (cell_is_land != 0) ? smoothstep01_dev(1.0, 2.5, th_150 - th_0) : 0.0;
            const double z_lid_q = z_lid + w_sfc_rad_inv * Kokkos::max(0.0, z_lid_aloft - z_lid);
            const double f_rl = (cell_is_land != 0) ? (1.0 - smoothstep01_dev(3.0, 6.5, dth_sbl)) : 0.0;
            const double h_t_raw   = z_pbl + f_rl * Kokkos::max(0.0, 0.85 * pblh_m - z_pbl);
            const double h_t_eff   = Kokkos::min(0.82 * z_lid, Kokkos::max(240.0, Kokkos::min(820.0, h_t_raw)));
            // Decouple nocturnal land moisture projection depth from shallow radiative thermal inversions
            // (retaining a 420 m residual-layer floor below the elevated synoptic subsidence lid z_lid_q).
            const double h_q_floor = (cell_is_land != 0) ? Kokkos::max(h_t_eff, 420.0) : h_t_eff;
            const double h_q_rl    = Kokkos::max(420.0, Kokkos::min(720.0, 1.35 * pblh_m));
            const double h_q_eff   = Kokkos::min(0.82 * z_lid_q, h_q_floor + f_rl * Kokkos::max(0.0, h_q_rl - h_q_floor));
            const double z_top_t = Kokkos::min(z_lid, Kokkos::max(450.0, Kokkos::min(960.0, 2.2 * h_t_eff)));
            const double z_top_q = Kokkos::min(z_lid_q, Kokkos::max(450.0, Kokkos::min(1080.0, 1.55 * h_q_eff)));
            const double z_lo_t  = Kokkos::max(40.0, Kokkos::min(180.0, 0.35 * z_top_t));
            const double z_lo_q  = Kokkos::max(40.0, Kokkos::min(220.0, 0.40 * z_top_q));

            const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), lm(gj, gi)));
            const bool has_land_tile = (f_land > Real(0.01));

            for (int e = 0; e < ne; ++e) {
                if (update_sfc_diag) {
                    if (dt2 != 0.0) {
                        t2m(e, gj, gi) += static_cast<Real>(dt2);
                        if (has_land_tile) {
                            const bool has_snow = (snow(e, gj, gi) > Real(1.0));
                            // SNOW-1 (NCH-A2): Fractional snow melting cap matching load_init_netcdf:2015
                            const Real f_sn = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), snow(e, gj, gi) / Real(25.0)));
                            const Real t_snow_cap = (f_sn >= Real(0.999)) ? T0_r : (T0_r + (Real(1.0) - f_sn) * Real(66.85));
                            const Real t_soil_cap = has_snow ? t_snow_cap : Real(340.0);
                            const Real t_skin_cap = (f_land > Real(0.99)) ? t_soil_cap : Real(340.0);
                            const Real dts_da = static_cast<Real>((has_snow ? 0.95 : 0.75) * dt2);
                            const Real dts_s0 = static_cast<Real>((has_snow ? 0.75 : 0.60) * dt2);
                            tskin(e, gj, gi) = Kokkos::max(
                                Real(200.0), Kokkos::min(t_skin_cap, tskin(e, gj, gi) + f_land * dts_da));
                            tsoil(e, 0, gj, gi) = Kokkos::max(
                                Real(200.0), Kokkos::min(t_soil_cap, tsoil(e, 0, gj, gi) + dts_s0));
                            if (has_snow) {
                                if (tsnow0(e, gj, gi) > Real(150.0)) {
                                    tsnow0(e, gj, gi) = Kokkos::max(
                                        Real(200.0), Kokkos::min(T0_r, tsnow0(e, gj, gi) + dts_da));
                                }
                                if (tsnow1(e, gj, gi) > Real(150.0)) {
                                    tsnow1(e, gj, gi) = Kokkos::max(
                                        Real(200.0), Kokkos::min(T0_r, tsnow1(e, gj, gi) + Real(0.5) * dts_da));
                                }
                            }
                            if (tveg(e, gj, gi) > Real(150.0)) {
                                tveg(e, gj, gi) = Kokkos::max(
                                    Real(200.0), Kokkos::min(Real(340.0), tveg(e, gj, gi) + dts_da));
                            }
                        }
                    }
                    if (dq2 != 0.0) {
                        const double q2_o = Kokkos::max(0.0, static_cast<double>(q2m(e, gj, gi)));
                        double q2_n = Kokkos::max(0.0, q2_o + dq2);
                        if (dq2 > 0.0) {
                            const double pi0_e = Kokkos::max(0.05, static_cast<double>(pibar(0, gj, gi) + pip(e, 0, gj, gi)));
                            const double t2_e  = Kokkos::max(180.0, Kokkos::min(340.0, static_cast<double>(t2m(e, gj, gi))));
                            const double qcap2 = 0.98 * calc_qsat_eff_dev(t2_e, p0_d * Kokkos::pow(pi0_e, cp_rd_d));
                            if (q2_n > qcap2) q2_n = Kokkos::max(q2_o, qcap2);
                        }
                        q2m(e, gj, gi) = static_cast<Real>(q2_n);
                    }
                    if (du10 != 0.0) u10m(e, gj, gi) += static_cast<Real>(du10);
                    if (dv10 != 0.0) v10m(e, gj, gi) += static_cast<Real>(dv10);
                }

                for (int k = 0; k < nz; ++k) {
                    const double z_agl_d = Kokkos::max(0.0, static_cast<double>(z_s(k, gj, gi)) - z0_w);
                    const double lid_gate_t = (z_agl_d >= z_lid) ? 0.0 : (1.0 - smoothstep01_dev(0.80 * z_lid, z_lid, z_agl_d));
                    const double lid_gate_q = (z_agl_d >= z_lid_q) ? 0.0 : (1.0 - smoothstep01_dev(0.80 * z_lid_q, z_lid_q, z_agl_d));
                    const double rt_p = z_agl_d / h_t_eff;
                    const double rq_p = z_agl_d / h_q_eff;
                    const double pbl_wt = (do_pbl_sc && lid_gate_t > 0.0) ? (lid_gate_t * Kokkos::exp(-(rt_p * rt_p))) : 0.0;
                    const double pbl_wq = (do_pbl_sc && lid_gate_q > 0.0) ? (lid_gate_q * Kokkos::exp(-(rq_p * rq_p))) : 0.0;
                    const double wsk_t = (z_agl_d <= 40.0) ? 0.0 : smoothstep01_dev(z_lo_t, z_top_t, z_agl_d);
                    const double wsk_q = (z_agl_d <= 40.0) ? 0.0 : smoothstep01_dev(z_lo_q, z_top_q, z_agl_d);
                    const double w_syn_tk = 1.0 - cov_t * (1.0 - wsk_t);
                    const double w_syn_qk = 1.0 - cov_q * (1.0 - wsk_q);
                    const double pi_k = Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi) + pip(e, k, gj, gi)));
                    double w_top = (k < nz_act) ? 1.0 : 0.0;
                    if (do_top_taper && k >= k_taper_start && k < nz_act) {
                        const double ft = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(k - k_taper_start) * inv_taper_span));
                        const double ct = Kokkos::cos(0.5 * 3.14159265358979323846 * ft);
                        w_top = ct * ct;
                    }
                    const double dth_s = (has_syn && w_top > 0.0)
                        ? Kokkos::max(-12.0, Kokkos::min(12.0, w_top * w_lbc * w_syn_tk *
                              sample_syn_2d_masked(d_f3, 1, k, xm, ym, ny_s, nx_s, dx_s, dy_s, lm_syn, cell_is_land, z_agl_d, coast_block)))
                        : 0.0;
                    const double dpi_s = (has_syn && w_top > 0.0)
                        ? Kokkos::max(-0.003, Kokkos::min(0.003, w_top * w_lbc *
                              sample_syn_2d_masked(d_f3, 0, k, xm, ym, ny_s, nx_s, dx_s, dy_s, lm_syn, cell_is_land, z_agl_d, coast_block)))
                        : 0.0;
                    const double dqv_s = (has_syn && w_top > 0.0)
                        ? Kokkos::max(-0.006, Kokkos::min(0.006, w_top * w_lbc * w_syn_qk *
                              sample_syn_2d_masked(d_f3, 2, k, xm, ym, ny_s, nx_s, dx_s, dy_s, lm_syn, cell_is_land, z_agl_d, coast_block)))
                        : 0.0;
                    const double dth_k = dth_s + pbl_wt * dt_pbl / pi_k;
                    const double dqv_k = dqv_s + pbl_wq * dq_pbl;

                    if (dth_k != 0.0) thp(e, k, gj, gi) += static_cast<Real>(dth_k);
                    if (dpi_s != 0.0) pip(e, k, gj, gi) += static_cast<Real>(dpi_s);
                    if (dqv_k != 0.0) {
                        const double pi_n = Kokkos::max(0.05, static_cast<double>(pibar(k, gj, gi) + pip(e, k, gj, gi)));
                        const double T_n  = static_cast<double>(thbar(k, gj, gi) + thp(e, k, gj, gi)) * pi_n;
                        const double qcap_rh = (k == 0) ? 0.975 : ((z_agl_d < 400.0) ? 0.97 : 0.94);
                        const double qcap = qcap_rh * calc_qsat_eff_dev(T_n, p0_d * Kokkos::pow(pi_n, cp_rd_d));
                        const double qv_o = Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
                        double qv_n = Kokkos::max(0.0, qv_o + dqv_k);
                        if (dqv_k > 0.0 && qv_n > qcap) qv_n = Kokkos::max(qv_o, qcap);
                        qv(e, k, gj, gi) = static_cast<Real>(qv_n);
                    }
                }
            }
        });

    const int vel_e_lim = wind_inc_member0_only ? 1 : -1;
    apply_staggered_vel_gpu<0>(grid, ref, aux, dx, has_syn, has_sfc, state, d_inv_u10_fac, vel_e_lim, taper_syn_wind, coast_block);
    apply_staggered_vel_gpu<1>(grid, ref, aux, dx, has_syn, has_sfc, state, d_inv_u10_fac, vel_e_lim, taper_syn_wind, coast_block);
}

struct DualRes4DRpcgCtx {
    bool active = false;
    View1D<da::DualRes4DObsMeta> d_meta;
    View2D<double> yb_4d;
    View2D<double> col_loc_w;
};

inline void apply_M_rpcg(int n_obs,
                         const View1D<VarObsItem>& d_obs,
                         const VarAux& aux,
                         const VarEnsAux* eaux,
                         double w_stat,
                         double w_sfc_stat_in,
                         double beta_ens,
                         const da::DualResEnVarOp* dual_res_op,
                         double beta_dual,
                         const View4D<double>& g_dual_f5,
                         const VarBCOp& vbc,
                         const Grid& grid,
                         const View1D<double>& in_v,
                         const View1D<double>& out_v,
                         const View1D<double>& y_r,
                         const View1D<double>& y_acc,
                         const View1D<double>& y_part,
                         VarCtrl& w_tmp,
                         VarEnsCtrl* ve_tmp,
                         VarPhys& dx_tmp,
                         const DualRes4DRpcgCtx* dual4d = nullptr) {
    Kokkos::parallel_for("var3d.rinv_in", n_obs, KOKKOS_LAMBDA(int m) {
        y_r(m) = d_obs(m).inv_sig * in_v(m);
        y_acc(m) = 0.0;
    });

    const bool do_stat     = (w_stat > 1.0e-12);
    const bool do_ens      = (beta_ens > 1.0e-12 && eaux != nullptr && eaux->ne >= 2 && ve_tmp != nullptr);
    const bool do_ens3d    = (do_ens && !eaux->has_4d);
    const bool do_ens4d    = (do_ens && eaux->has_4d);
    const bool do_dual_4d  = (beta_dual > 1.0e-12 && dual_res_op != nullptr &&
                              dual_res_op->is_initialized() && dual_res_op->n_ens() >= 2 &&
                              dual4d != nullptr && dual4d->active);
    const bool do_dual_res = (!do_dual_4d && beta_dual > 1.0e-12 && dual_res_op != nullptr &&
                              dual_res_op->is_initialized() && dual_res_op->n_ens() >= 2 &&
                              g_dual_f5.size() > 0);
    // v5.3.7 A2: DualRes zeroes dx_tmp.sfc, so preserve full/FGAT-scaled static B_sfc variance w_sfc_stat_in
    // symmetrically across RPCG Hessian (I + M) and primal recovery.
    const double w_sfc_stat = do_ens ? w_stat : w_sfc_stat_in;
    const bool do_sfc_stat  = (w_sfc_stat > 1.0e-12);

    // 1. Shared H^T(y_r) and SINGLE combined apply_H for static U_s, 3D Dual-Res B_ens_dual, and 3DEnVar U_e
    if (do_stat || do_sfc_stat || do_ens3d || do_dual_res) {
        apply_H_adj(n_obs, d_obs, aux, y_r, dx_tmp);
        if (do_dual_res) {
            Kokkos::deep_copy(g_dual_f5, dx_tmp.f3);
            // P2-DA2: Exact adjoint of hydrostatic aloft pi integration K_hyd^T before DualRes B_ens
            apply_K_hyd_f5_adj_inplace(aux, g_dual_f5);
        }
        if (do_ens3d) {
            apply_U_ens_adj(*eaux, grid, dx_tmp, *ve_tmp);
        }
        bool dx_has_content = false;
        if (do_stat || do_sfc_stat) {
            apply_K_bal_adj(aux, dx_tmp, w_tmp);
            apply_B_half_adj_inplace(aux, grid, w_tmp);
            apply_B_half_inplace(aux, grid, w_tmp);
            apply_K_bal(aux, w_tmp, dx_tmp);
            auto df3 = dx_tmp.f3; auto dsfc = dx_tmp.sfc;
            if (std::abs(w_stat - 1.0) > 1.0e-12) {
                Kokkos::parallel_for("var3d.m_sc_f3",
                    make_policy_4d({0, 0, 0, 0}, {5, aux.nz, aux.ny_s, aux.nx_s}),
                    KOKKOS_LAMBDA(int c, int k, int j, int i) { df3(c, k, j, i) *= w_stat; });
            }
            if (std::abs(w_sfc_stat - 1.0) > 1.0e-12) {
                Kokkos::parallel_for("var3d.m_sc_sfc",
                    make_policy_3d({0, 0, 0}, {4, aux.ny, aux.nx}),
                    KOKKOS_LAMBDA(int c, int j, int i) { dsfc(c, j, i) *= w_sfc_stat; });
            }
            dx_has_content = true;
        }
        if (do_dual_res) {
            if (dx_has_content) {
                // In-place into g_dual_f5 (safe: hoisted P^T finishes reading g_dual_f5 before P writes it)
                dual_res_op->apply_B_ens_dual_packed5(g_dual_f5, g_dual_f5, beta_dual, /*accumulate=*/false);
                apply_K_hyd_f5_inplace(aux, g_dual_f5);
                auto df3 = dx_tmp.f3;
                Kokkos::parallel_for("var3d.m_add_dual_f3",
                    make_policy_4d({0, 0, 0, 0}, {5, aux.nz, aux.ny_s, aux.nx_s}),
                    KOKKOS_LAMBDA(int c, int k, int j, int i) { df3(c, k, j, i) += g_dual_f5(c, k, j, i); });
            } else {
                Kokkos::deep_copy(dx_tmp.sfc, 0.0);
                dual_res_op->apply_B_ens_dual_packed5(g_dual_f5, dx_tmp.f3, beta_dual, /*accumulate=*/false);
                apply_K_hyd_f5_inplace(aux, dx_tmp.f3);
            }
            dx_has_content = true;
        }
        if (do_ens3d) {
            apply_L_half_inplace(*eaux, grid, *ve_tmp);
            apply_U_ens_from_alpha(*eaux, *ve_tmp, dx_tmp, beta_ens, /*accumulate=*/dx_has_content);
            dx_has_content = true;
        }
        if (dx_has_content) {
            apply_H(n_obs, d_obs, aux, dx_tmp, y_acc);
        }
    }

    // 2. 4DEnVar ensemble trajectory operator beta * (H_4D U_e)(H_4D U_e)^T y_r
    if (do_ens4d) {
        apply_H4D_U_ens_adj(n_obs, d_obs, *eaux, grid, y_r, *ve_tmp);
        apply_L_half_inplace(*eaux, grid, *ve_tmp);
        apply_H4D_from_alpha(n_obs, d_obs, *eaux, *ve_tmp, y_part);
        Kokkos::parallel_for("var3d.acc_ens4d", n_obs, KOKKOS_LAMBDA(int m) {
            y_acc(m) += beta_ens * y_part(m);
        });
    }

    // 2b. True 4D-DualRes-EnVar coarse obs-space operator beta_dual * (H_4D_dual L_c^{1/2})(H_4D_dual L_c^{1/2})^T y_r
    if (do_dual_4d) {
        dual_res_op->apply_B_ens_4d_dual(
            n_obs, dual4d->d_meta, dual4d->yb_4d, dual4d->col_loc_w,
            y_r, y_part, beta_dual, nullptr, nullptr);
        Kokkos::parallel_for("var3d.acc_dual4d", n_obs, KOKKOS_LAMBDA(int m) {
            y_acc(m) += y_part(m);
        });
    }

    // 3. Joint Online VarBC covariance P * B_beta * P^T y_r (exact SPD augmentation)
    if (vbc.active) {
        add_varbc_term(n_obs, d_obs, vbc, y_r, y_acc);
    }

    Kokkos::parallel_for("var3d.rinv_out", n_obs, KOKKOS_LAMBDA(int m) {
        out_v(m) = d_obs(m).inv_sig * y_acc(m);
    });
}

}  // namespace det3dvar

int apply_balanced_3dvar_deterministic(const Grid& grid,
                                       const ReferenceState& ref,
                                       const std::vector<da::Observation>& obs,
                                       State& state,
                                       const ffsl::Ffsl3DHelmholtz* helm,
                                       const Balanced3DVarConfig& cfg,
                                       Balanced3DVarStats* stats_out,
                                       const ffsl::FfslView3D<double>* ext_rhs,
                                       const ffsl::FfslView3D<double>* ext_dphi,
                                       const State* ens_bg,
                                       const da::EnsembleObsTrajectory* traj_4d,
                                       VarBCState* varbc_state) {
    if (stats_out != nullptr) *stats_out = Balanced3DVarStats{};
    const std::vector<da::Observation>* src_obs_ptr = &obs;
    std::vector<da::Observation> preprocessed_obs;
    const State& ens_src = (ens_bg != nullptr) ? *ens_bg : state;
    const int ne_cov = ens_src.n_ens;
    const bool has_fgat_traj = (traj_4d != nullptr && traj_4d->n_obs > 0 && traj_4d->n_ens == ne_cov && ne_cov >= 1);
    const bool use_4d = (has_fgat_traj && ne_cov >= 2);
    if (has_fgat_traj) {
        src_obs_ptr = &traj_4d->obs_host;
    } else if (cfg.enable_amv_meso_qc && !obs.empty()) {
        preprocessed_obs = preprocess_and_qc_obs(grid, ref, state, obs, cfg.obs_qc_cfg, nullptr);
        src_obs_ptr = &preprocessed_obs;
    }
    const std::vector<da::Observation>& work_obs = *src_obs_ptr;
    if (work_obs.empty()) return 0;

    const auto t0 = std::chrono::steady_clock::now();
    const int nz_full = grid.cfg.nz;
    const int nz = det3dvar::resolve_nz_active(grid, cfg);
    const int ny = grid.cfg.ny, nx = grid.cfg.nx;
    const int stride = det3dvar::resolve_syn_stride(grid, cfg);
    const int ny_s = (ny + stride - 1) / stride, nx_s = (nx + stride - 1) / stride;
    const double dx_s = (nx * grid.cfg.dx) / static_cast<double>(nx_s);
    const double dy_s = (ny * grid.cfg.dy) / static_cast<double>(ny_s);

    const bool do_dual_res = (!cfg.pass2_meso_mode &&
                              cfg.dual_res_op != nullptr &&
                              cfg.dual_res_beta > 1.0e-12 &&
                              cfg.dual_res_op->is_initialized() &&
                              cfg.dual_res_op->n_ens() >= 2 &&
                              cfg.dual_res_op->nz() == nz &&
                              cfg.dual_res_op->ny_f() == ny_s &&
                              cfg.dual_res_op->nx_f() == nx_s);
    const bool do_dual_res_4d = (do_dual_res && has_fgat_traj && cfg.enable_dual_res_4d &&
                                 cfg.dual_res_op->has_4d_endpoints());
    double beta_ens_eff  = (!cfg.pass2_meso_mode && ne_cov >= 2) ? std::max(0.0, std::min(1.0, cfg.hybrid_beta)) : 0.0;
    double beta_dual_eff = do_dual_res ? std::max(0.0, std::min(1.0, cfg.dual_res_beta)) : 0.0;
    if (beta_ens_eff + beta_dual_eff > 1.0) {
        const double inv_sum = 1.0 / (beta_ens_eff + beta_dual_eff);
        beta_ens_eff  *= inv_sum;
        beta_dual_eff *= inv_sum;
    }
    const double w_stat_eff = std::max(0.0, 1.0 - beta_ens_eff - beta_dual_eff);
    const double beta_eff   = beta_ens_eff + beta_dual_eff;
    const bool do_varbc   = (!cfg.pass2_meso_mode) && cfg.enable_varbc && (varbc_state == nullptr || varbc_state->enabled);
    VarBCState local_varbc{};
    VarBCState& vbc_ref = (varbc_state != nullptr) ? *varbc_state : local_varbc;

    std::vector<det3dvar::VarObsItem> obs_used;
    std::vector<da::Observation> obs_raw_used;
    std::vector<double> inv_sig_base_used;
    std::vector<int> used_abi_cand_idx;
    std::vector<int> used_abi_acc_idx;
    std::vector<int> used_ro_cand_idx;
    std::vector<int> used_ro_acc_idx;
    std::vector<int> used_mw_cand_idx;
    std::vector<int> used_mw_acc_idx;
    // Maps unified column-Jacobian slot -> (src_kind: 0=ABI, 1=GPSRO, 2=MW_TB; src_cand_idx)
    std::vector<std::pair<int, int>> used_coljac_src;
    std::vector<int> used_orig_idx;
    View2D<double> abi_jpi_cand, abi_jth_cand, abi_jqv_cand;
    View2D<double> ro_jpi_cand, ro_jth_cand, ro_jqv_cand;
    View2D<double> mw_jpi_cand, mw_jth_cand, mw_jqv_cand;
    int n_psfc = 0, n_ua = 0, n_sfc = 0, n_ipw = 0, n_abi = 0, n_gpsro = 0, n_mw = 0, n_rej = 0;

    // Host mirrors of 4D / FGAT observation trajectory when active (supports BOTH n_ens == 1 FGAT & n_ens >= 2 4DEnVar)
    std::vector<int> h_rec_4d;
    std::vector<double> h_yb_mean_4d, h_yb_std_4d;
    if (has_fgat_traj) {
        auto m_rec = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, traj_4d->recorded);
        auto m_yb  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, traj_4d->yb_vals);
        const int n4 = traj_4d->n_obs;
        h_rec_4d.resize(static_cast<size_t>(n4), 0);
        h_yb_mean_4d.assign(static_cast<size_t>(n4), 0.0);
        h_yb_std_4d.assign(static_cast<size_t>(n4), 0.0);
        const double inv_ne = 1.0 / static_cast<double>(ne_cov);
        for (int m = 0; m < n4; ++m) {
            h_rec_4d[static_cast<size_t>(m)] = m_rec(m);
            if (m_rec(m) == 0) continue;
            double mu = 0.0;
            for (int e = 0; e < ne_cov; ++e) mu += static_cast<double>(m_yb(m, e));
            mu *= inv_ne;
            double vv = 0.0;
            if (ne_cov >= 2) {
                for (int e = 0; e < ne_cov; ++e) {
                    const double dv = static_cast<double>(m_yb(m, e)) - mu;
                    vv += dv * dv;
                }
            }
            h_yb_mean_4d[static_cast<size_t>(m)] = mu;
            h_yb_std_4d[static_cast<size_t>(m)]  = (ne_cov >= 2) ? std::sqrt(vv / static_cast<double>(ne_cov - 1)) : 0.0;
        }
    }

    // v5.3.5 DA-R2 Lifecycle Guard: precompute spatially varying Clausius-Clapeyron Q2m prior scale
    // BEFORE populating cand_sig_b (line ~7100) and pass directly into build_var_aux below.
    View2D<double> d_q2m_scale_pre;
    det3dvar::compute_q2m_prior_scale_gpu(grid, ref, state, cfg.bg_sigma_q2m, d_q2m_scale_pre);
    auto h_q2m_scale_pre = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_q2m_scale_pre);

    std::vector<double> orig_end_innov;
    {
        const int n_in = static_cast<int>(work_obs.size());
        View1D<da::Observation> d_in("var3d.in", n_in);
        auto h_in = Kokkos::create_mirror_view(d_in);
        for (int m = 0; m < n_in; ++m) h_in(m) = work_obs[static_cast<size_t>(m)];
        Kokkos::deep_copy(d_in, h_in);

        View1D<det3dvar::VarObsItem> d_out("var3d.ev", n_in);
        View1D<int> d_st("var3d.st", n_in);
        det3dvar::eval_3dvar_obs_gpu(grid, ref, state, cfg, nz, ny_s, nx_s, dx_s, dy_s, d_in, n_in, d_out, d_st);
        auto h_st = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_st);

        // Evaluate all-sky GOES ABI, GPS-RO, and all-sky MW radiances in dedicated zero-stack GPU kernels
        std::vector<int> abi_orig_list, ro_orig_list, mw_orig_list;
        for (int m = 0; m < n_in; ++m) {
            if (h_st(m) == 5) abi_orig_list.push_back(m);
            else if (h_st(m) == 6) ro_orig_list.push_back(m);
            else if (h_st(m) == 7) mw_orig_list.push_back(m);
        }
        const int n_abi_cand = static_cast<int>(abi_orig_list.size());
        if (n_abi_cand > 0) {
            View1D<int> d_abi_idx("var3d.abi_idx", n_abi_cand);
            auto h_aidx = Kokkos::create_mirror_view(d_abi_idx);
            for (int a = 0; a < n_abi_cand; ++a) h_aidx(a) = abi_orig_list[static_cast<size_t>(a)];
            Kokkos::deep_copy(d_abi_idx, h_aidx);
            abi_jpi_cand = View2D<double>("var3d.abijpi_c", n_abi_cand, nz);
            abi_jth_cand = View2D<double>("var3d.abijth_c", n_abi_cand, nz);
            abi_jqv_cand = View2D<double>("var3d.abijqv_c", n_abi_cand, nz);
            det3dvar::eval_abi_obs_gpu(grid, ref, state, d_in, d_abi_idx, n_abi_cand,
                                       vbc_ref, do_varbc, has_fgat_traj, d_out, d_st,
                                       abi_jpi_cand, abi_jth_cand, abi_jqv_cand);
        }
        const int n_ro_cand = static_cast<int>(ro_orig_list.size());
        if (n_ro_cand > 0) {
            View1D<int> d_ro_idx("var3d.ro_idx", n_ro_cand);
            auto h_ridx = Kokkos::create_mirror_view(d_ro_idx);
            for (int a = 0; a < n_ro_cand; ++a) h_ridx(a) = ro_orig_list[static_cast<size_t>(a)];
            Kokkos::deep_copy(d_ro_idx, h_ridx);
            ro_jpi_cand = View2D<double>("var3d.rojpi_c", n_ro_cand, nz);
            ro_jth_cand = View2D<double>("var3d.rojth_c", n_ro_cand, nz);
            ro_jqv_cand = View2D<double>("var3d.rojqv_c", n_ro_cand, nz);
            det3dvar::eval_gpsro_obs_gpu(grid, ref, state, d_in, d_ro_idx, n_ro_cand,
                                         d_out, d_st, ro_jpi_cand, ro_jth_cand, ro_jqv_cand);
        }
        const int n_mw_cand = static_cast<int>(mw_orig_list.size());
        if (n_mw_cand > 0) {
            View1D<int> d_mw_idx("var3d.mw_idx", n_mw_cand);
            auto h_midx = Kokkos::create_mirror_view(d_mw_idx);
            for (int a = 0; a < n_mw_cand; ++a) h_midx(a) = mw_orig_list[static_cast<size_t>(a)];
            Kokkos::deep_copy(d_mw_idx, h_midx);
            mw_jpi_cand = View2D<double>("var3d.mwjpi_c", n_mw_cand, nz);
            mw_jth_cand = View2D<double>("var3d.mwjth_c", n_mw_cand, nz);
            mw_jqv_cand = View2D<double>("var3d.mwjqv_c", n_mw_cand, nz);
            det3dvar::eval_mw_obs_gpu(grid, ref, state, d_in, d_mw_idx, n_mw_cand,
                                      vbc_ref, do_varbc, d_out, d_st,
                                      mw_jpi_cand, mw_jth_cand, mw_jqv_cand);
        }
        if (n_abi_cand > 0 || n_ro_cand > 0 || n_mw_cand > 0) {
            h_st = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_st);
        }

        auto h_out = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_out);

        std::vector<da::Observation> cand_obs;
        std::vector<double> cand_bg, cand_sig_b;
        std::vector<int> cand_idx;
        cand_obs.reserve(static_cast<size_t>(n_in));
        cand_bg.reserve(static_cast<size_t>(n_in));
        cand_sig_b.reserve(static_cast<size_t>(n_in));
        cand_idx.reserve(static_cast<size_t>(n_in));
        orig_end_innov.assign(static_cast<size_t>(n_in), 0.0);

        for (int m = 0; m < n_in; ++m) {
            const auto& ob = work_obs[static_cast<size_t>(m)];
            const auto tp = static_cast<da::ObsType>(ob.type);
            const bool use_fgat_obs = has_fgat_traj && !da::is_mw_obs(tp) && !da::is_gpsro_obs(tp);
            if (use_fgat_obs && (m >= static_cast<int>(h_rec_4d.size()) || h_rec_4d[static_cast<size_t>(m)] == 0)) {
                continue;
            }
            if (h_st(m) == -1) {
                ++n_rej;
            } else if (h_st(m) > 0) {
                orig_end_innov[static_cast<size_t>(m)] = h_out(m).innov;
                double bias_bg = 0.0;
                if (h_st(m) == 5 && do_varbc) {
                    const int ch = h_out(m).abi_ch;
                    if (ch >= 0 && ch < VarBCState::kNumChannels) {
                        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
                            bias_bg += vbc_ref.beta[ch][p] * h_out(m).abi_pred[p];
                        }
                    }
                    h_out(m).innov -= bias_bg;
                } else if (h_st(m) == 7 && do_varbc) {
                    const int ch = h_out(m).mw_ch;
                    if (ch >= 0 && ch < VarBCState::kNumMwChannels) {
                        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
                            bias_bg += vbc_ref.mw_beta[ch][p] * h_out(m).abi_pred[p];
                        }
                    }
                    h_out(m).innov -= bias_bg;
                }
                if (use_fgat_obs) {
                    const double bg4 = h_yb_mean_4d[static_cast<size_t>(m)] + bias_bg;
                    h_out(m).innov = static_cast<double>(ob.value) - bg4;
                    const double max_d_fgat = (tp == da::ObsType::Psfc) ? 4000.0
                                            : (tp == da::ObsType::Q2m || tp == da::ObsType::Qv3D) ? 0.015
                                            : (tp == da::ObsType::T2m || tp == da::ObsType::T3D || tp == da::ObsType::Theta3D) ? 25.0
                                            : (tp == da::ObsType::IPW) ? 40.0
                                            : da::is_abi_obs(tp) ? 65.0
                                            : (tp == da::ObsType::GPSRO) ? 0.015
                                            : (tp == da::ObsType::MW_TB) ? 100.0 : 60.0;
                    if (!std::isfinite(h_out(m).innov) || std::abs(h_out(m).innov) > max_d_fgat) {
                        ++n_rej;
                        continue;
                    }
                }

                const double sc_sfc_qc = std::sqrt(std::max(0.0, cfg.cascade_sfc_var_frac));
                const double sc_3d_qc  = std::sqrt(std::max(0.0, cfg.cascade_3d_var_frac));
                double sb = cfg.bg_sigma_theta_k * sc_3d_qc;
                if (tp == da::ObsType::T2m) {
                    sb = cfg.bg_sigma_t2m_k * sc_sfc_qc;
                } else if (tp == da::ObsType::Q2m) {
                    const int jq = std::max(0, std::min(ny - 1, h_out(m).j0));
                    const int iq = std::max(0, std::min(nx - 1, h_out(m).i0));
                    sb = cfg.bg_sigma_q2m * h_q2m_scale_pre(jq, iq) * sc_sfc_qc;
                } else if (tp == da::ObsType::U10m || tp == da::ObsType::V10m) {
                    sb = cfg.bg_sigma_uv10 * sc_sfc_qc;
                } else if (tp == da::ObsType::Psfc) {
                    const double dpdpi_avg = 0.25 * (h_out(m).c_pi[0] + h_out(m).c_pi[1] +
                                                     h_out(m).c_pi[2] + h_out(m).c_pi[3]);
                    sb = cfg.bg_sigma_ps_pi * std::max(1.0e4, std::abs(dpdpi_avg));
                } else if (tp == da::ObsType::Qv3D) {
                    sb = cfg.bg_sigma_qv * sc_3d_qc;
                } else if (tp == da::ObsType::U3D || tp == da::ObsType::V3D) {
                    sb = std::hypot(cfg.bg_sigma_uv_unb * sc_3d_qc, 8.0 * sc_3d_qc);
                } else if (tp == da::ObsType::IPW) {
                    sb = 4.0;
                } else if (da::is_abi_obs(tp)) {
                    sb = 3.5;
                } else if (tp == da::ObsType::GPSRO) {
                    const double ro_bg = std::abs(static_cast<double>(ob.value) - h_out(m).innov);
                    sb = std::max(5.0e-5, 0.05 * std::max(1.0e-4, ro_bg));
                } else if (tp == da::ObsType::MW_TB) {
                    sb = 4.0;
                }
                if (use_4d && use_fgat_obs && h_yb_std_4d[static_cast<size_t>(m)] > 1.0e-6) {
                    sb = std::hypot(std::sqrt(1.0 - beta_eff) * sb, std::sqrt(beta_eff) * h_yb_std_4d[static_cast<size_t>(m)]);
                }
                cand_obs.push_back(ob);
                cand_bg.push_back(static_cast<double>(ob.value) - h_out(m).innov);
                cand_sig_b.push_back(sb);
                cand_idx.push_back(m);
            }
        }

        if (!cand_obs.empty()) {
            // v5.3.5 DA-R1: FGAT-index-preserving co-located same-cell Surface & Psfc superobbing.
            // Merges duplicate reports (e.g. MADIS metar + hfmetar in cached obs_hr_*.csv) sharing the
            // same (type, j_cell, i_cell) [and |dz| <= 25 m for Psfc] via precision-weighted averaging
            // with correlated-sensor error floor sigma_eff = min_i(sigma_i) (exact 0-ULP no-op when N=1!).
            {
                const double inv_dx_f = 1.0 / std::max(1.0, grid.cfg.dx);
                const double inv_dy_f = 1.0 / std::max(1.0, grid.cfg.dy);
                std::unordered_map<uint64_t, std::vector<size_t>> cell_groups;
                cell_groups.reserve(cand_obs.size());
                std::vector<uint8_t> cand_keep(cand_obs.size(), uint8_t(1));
                for (size_t c = 0; c < cand_obs.size(); ++c) {
                    const int m = cand_idx[c];
                    const int st = h_st(m);
                    if (st != 1 && st != 3) continue;
                    int jc = h_out(m).j0, ic = h_out(m).i0;
                    int z_bin = 0;
                    if (st == 1) {
                        ic = std::max(0, std::min(nx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].x_m) * inv_dx_f))));
                        jc = std::max(0, std::min(ny - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].y_m) * inv_dy_f))));
                        z_bin = static_cast<int>(std::floor(static_cast<double>(cand_obs[c].z_m) / 25.0 + 0.5)) + 500;
                    }
                    const int lm_bit = (static_cast<double>(cand_obs[c].land_mask) >= 0.5) ? 1 : 0;
                    const uint64_t key = (static_cast<uint64_t>(cand_obs[c].type & 0x3F) << 56) |
                                         (static_cast<uint64_t>(lm_bit & 0x1) << 55) |
                                         (static_cast<uint64_t>(z_bin & 0x7FFF) << 40) |
                                         (static_cast<uint64_t>(static_cast<uint32_t>(jc) & 0xFFFFF) << 20) |
                                         static_cast<uint64_t>(static_cast<uint32_t>(ic) & 0xFFFFF);
                    cell_groups[key].push_back(c);
                }
                bool any_merged = false;
                for (const auto& kv : cell_groups) {
                    const auto& grp = kv.second;
                    if (grp.size() <= 1u) continue;
                    // For Psfc, enforce strict |z_m - z_rep| <= 25 m guard
                    size_t c_rep = grp[0];
                    double best_inv_sig = h_out(cand_idx[c_rep]).inv_sig;
                    for (size_t idx = 1; idx < grp.size(); ++idx) {
                        const size_t ci = grp[idx];
                        const double isig = h_out(cand_idx[ci]).inv_sig;
                        if (isig > best_inv_sig) {
                            best_inv_sig = isig;
                            c_rep = ci;
                        }
                    }
                    const int m_rep = cand_idx[c_rep];
                    const bool is_psfc = (h_st(m_rep) == 1);
                    const double z_rep = static_cast<double>(cand_obs[c_rep].z_m);
                    double w_sum = 0.0, innov_sum = 0.0, bg_sum = 0.0, x_sum = 0.0, y_sum = 0.0;
                    double max_isig = 0.0;
                    int n_merged = 0;
                    for (size_t ci : grp) {
                        if (is_psfc && std::abs(static_cast<double>(cand_obs[ci].z_m) - z_rep) > 25.0) continue;
                        const int mi = cand_idx[ci];
                        const double wi = std::max(1.0e-18, h_out(mi).inv_r);
                        w_sum     += wi;
                        innov_sum += wi * h_out(mi).innov;
                        bg_sum    += wi * cand_bg[ci];
                        x_sum     += wi * static_cast<double>(cand_obs[ci].x_m);
                        y_sum     += wi * static_cast<double>(cand_obs[ci].y_m);
                        max_isig   = std::max(max_isig, h_out(mi).inv_sig);
                        if (ci != c_rep) {
                            cand_keep[ci] = uint8_t(0);
                            any_merged = true;
                        }
                        ++n_merged;
                    }
                    if (n_merged >= 2 && w_sum > 0.0 && max_isig > 0.0) {
                        const double innov_bar = innov_sum / w_sum;
                        const double bg_bar    = bg_sum / w_sum;
                        h_out(m_rep).innov   = innov_bar;
                        h_out(m_rep).inv_sig = max_isig;
                        h_out(m_rep).inv_r   = max_isig * max_isig;
                        cand_bg[c_rep]           = bg_bar;
                        cand_obs[c_rep].value    = static_cast<Real>(bg_bar + innov_bar);
                        cand_obs[c_rep].error_std = static_cast<Real>(1.0 / max_isig);
                        cand_obs[c_rep].x_m      = static_cast<Real>(x_sum / w_sum);
                        cand_obs[c_rep].y_m      = static_cast<Real>(y_sum / w_sum);
                    }
                }
                if (any_merged) {
                    size_t dst = 0;
                    for (size_t c = 0; c < cand_obs.size(); ++c) {
                        if (cand_keep[c] == 0) continue;
                        if (dst != c) {
                            cand_obs[dst]   = cand_obs[c];
                            cand_bg[dst]    = cand_bg[c];
                            cand_sig_b[dst] = cand_sig_b[c];
                            cand_idx[dst]   = cand_idx[c];
                        }
                        ++dst;
                    }
                    cand_obs.resize(dst);
                    cand_bg.resize(dst);
                    cand_sig_b.resize(dst);
                    cand_idx.resize(dst);
                }
            }

            // W5.5: Spatial buddy check + configurable hard gross-error guard (8-10 sigma under Huber VarQC).
            // Huber IRLS weights are computed freshly per outer loop from unweighted inv_sig_base (zero double-weighting!).
            std::vector<uint8_t> qc_ok(cand_obs.size(), uint8_t(1));
            std::vector<double> huber_w_bg(cand_obs.size(), 1.0);
            const double c_huber_cfg = std::max(0.5, cfg.varqc_huber_c);
            const double c_gross_iso = cfg.varqc_huber
                ? std::max(c_huber_cfg, cfg.varqc_gross_sigma)
                : std::max(0.5, cfg.varqc_gross_sigma);
            const double c_gross_res = cfg.varqc_huber ? std::max(c_gross_iso, 10.0) : c_gross_iso;
            const double c_huber_bg  = cfg.varqc_huber ? c_huber_cfg : c_gross_iso;
            da::apply_buddy_and_huber_qc(cand_obs, cand_bg, cand_sig_b, grid,
                                         state.sfc.land_mask, qc_ok, huber_w_bg,
                                         c_huber_bg, c_gross_res, c_gross_iso);

            // v5.3.7 A4: Unified Two-Tier (60 -> 110 km) Dryline-Safe Screen Buddy QC, Isolated Gross-Error Cap
            // (3.6*sig_tot screen / 4.5*sig_tot non-screen), 90 km Cross-Mask Coastal Wind Check, and Physical
            // Dewpoint/Marine-SST Sanity Guards across all 4 screen types (T2m, Q2m, U10m, V10m).
            // Strictly gated per obs type on type_c.size() >= 4u && cfg.varqc_huber so 2-obs synthetic Test 17D
            // (varqc_gross_sigma = 9.0) and explicit varqc_huber=false unit tests remain 0-ULP preserved!
            if (cfg.varqc_huber && cand_obs.size() >= 4u) {
                std::unordered_map<int, std::vector<size_t>> by_type;
                by_type.reserve(16);
                for (size_t c = 0; c < cand_obs.size(); ++c) {
                    if (qc_ok[c] != 0 && huber_w_bg[c] > 0.0) {
                        by_type[cand_obs[c].type].push_back(c);
                    }
                }
                bool any_ge4 = false;
                for (const auto& kv : by_type) {
                    if (kv.second.size() >= 4u) { any_ge4 = true; break; }
                }
                if (any_ge4) {
                    const int ng_q = grid.cfg.ng;
                    const int ne_q = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
                    const double inv_ne_q = 1.0 / static_cast<double>(ne_q);
                    auto h_topo_q  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.h_topo);
                    auto h_lm_q    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);
                    auto h_t2m_q   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t2m);
                    auto h_tskin_q = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t_skin);

                    std::vector<double> c_topo(cand_obs.size(), 0.0);
                    std::vector<double> c_glm(cand_obs.size(), 1.0);
                    std::vector<double> c_t2bg(cand_obs.size(), 285.0);
                    std::vector<double> c_tsbg(cand_obs.size(), 285.0);
                    for (const auto& kv : by_type) {
                        if (kv.second.size() < 4u) continue;
                        for (size_t c : kv.second) {
                            const int ix_f = std::max(0, std::min(nx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].x_m) / grid.cfg.dx))));
                            const int iy_f = (ny > 1) ? std::max(0, std::min(ny - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].y_m) / grid.cfg.dy)))) : 0;
                            const int gj_f = ng_q + iy_f, gi_f = ng_q + ix_f;
                            c_topo[c] = static_cast<double>(h_topo_q(gj_f, gi_f));
                            c_glm[c]  = static_cast<double>(h_lm_q(gj_f, gi_f));
                            double t2_s = 0.0, ts_s = 0.0;
                            for (int e = 0; e < ne_q; ++e) {
                                t2_s += static_cast<double>(h_t2m_q(e, gj_f, gi_f));
                                ts_s += static_cast<double>(h_tskin_q(e, gj_f, gi_f));
                            }
                            c_t2bg[c] = t2_s * inv_ne_q;
                            c_tsbg[c] = ts_s * inv_ne_q;
                        }
                    }

                    auto median_vec = [](std::vector<double>& v) -> double {
                        std::sort(v.begin(), v.end());
                        const size_t k = v.size();
                        return (k & 1u) ? v[k / 2] : 0.5 * (v[k / 2 - 1] + v[k / 2]);
                    };

                    const double r_bin  = 55000.0;
                    const double inv_rb = 1.0 / r_bin;
                    const int nbx = std::max(1, static_cast<int>(std::ceil(nx * grid.cfg.dx * inv_rb)) + 1);
                    const int nby = std::max(1, static_cast<int>(std::ceil(ny * grid.cfg.dy * inv_rb)) + 1);
                    const double r2_60  = 60000.0 * 60000.0;
                    const double r2_90  = 90000.0 * 90000.0;
                    const double r2_110 = 110000.0 * 110000.0;
                    const double r2_120 = 120000.0 * 120000.0;

                    std::vector<std::vector<size_t>> bins(static_cast<size_t>(nbx * nby));
                    std::vector<double> bud_60, bud_110, bud_cm90, dev_v;
                    std::vector<size_t> rej_list;

                    for (const auto& kv : by_type) {
                        const int tp_int = kv.first;
                        const auto& type_c = kv.second;
                        if (type_c.size() < 4u) continue;

                        const auto tp = static_cast<da::ObsType>(tp_int);
                        const bool is_screen = (tp == da::ObsType::T2m || tp == da::ObsType::Q2m ||
                                                tp == da::ObsType::U10m || tp == da::ObsType::V10m);
                        const bool is_wind10 = (tp == da::ObsType::U10m || tp == da::ObsType::V10m);
                        for (auto& b : bins) b.clear();
                        for (size_t c : type_c) {
                            const int bx = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].x_m) * inv_rb))));
                            const int by = (ny > 1) ? std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].y_m) * inv_rb)))) : 0;
                            bins[static_cast<size_t>(by * nbx + bx)].push_back(c);
                        }

                        rej_list.clear();
                        for (size_t ca : type_c) {
                            const double obs_val = static_cast<double>(cand_obs[ca].value);
                            const double d_ca    = obs_val - cand_bg[ca];
                            const double sig_o   = std::max(1.0e-6, static_cast<double>(cand_obs[ca].error_std));
                            const double sig_b   = std::max(0.0, cand_sig_b[ca]);
                            const double sig_tot = std::sqrt(sig_o * sig_o + sig_b * sig_b);
                            const double z_ca    = std::abs(d_ca) / std::max(1.0e-9, sig_tot);
                            const double lm_a    = static_cast<double>(cand_obs[ca].land_mask);

                            if (is_screen) {
                                // Physical gross sanity guards:
                                // (a) Stuck -45 C dewpoint AWOS hygrometer (e.g. KAQR Q2m < 0.15 g/kg in T2m_bg > 270 K air)
                                if (tp == da::ObsType::Q2m && obs_val < 1.5e-4 &&
                                    c_t2bg[ca] > 270.0 && d_ca < -2.0e-3) {
                                    rej_list.push_back(ca);
                                    continue;
                                }
                                // (b) Uncalibrated warm/cold ship deck sensor over open unfrozen marine water
                                if (tp == da::ObsType::T2m && lm_a < 0.5 && c_glm[ca] < 0.5 &&
                                    c_tsbg[ca] > 275.0 && std::abs(obs_val - c_tsbg[ca]) > 9.0 &&
                                    std::abs(d_ca) > 5.0) {
                                    rej_list.push_back(ca);
                                    continue;
                                }

                                const int bx0 = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].x_m) * inv_rb))));
                                const int by0 = (ny > 1) ? std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].y_m) * inv_rb)))) : 0;
                                bud_60.clear();
                                bud_110.clear();
                                bud_cm90.clear();
                                for (int by = std::max(0, by0 - 2); by <= std::min(nby - 1, by0 + 2); ++by) {
                                    for (int bx = std::max(0, bx0 - 2); bx <= std::min(nbx - 1, bx0 + 2); ++bx) {
                                        for (size_t cb : bins[static_cast<size_t>(by * nbx + bx)]) {
                                            if (cb == ca) continue;
                                            const double dxo = static_cast<double>(cand_obs[cb].x_m) - static_cast<double>(cand_obs[ca].x_m);
                                            const double dyo = (ny > 1) ? (static_cast<double>(cand_obs[cb].y_m) - static_cast<double>(cand_obs[ca].y_m)) : 0.0;
                                            const double r2  = dxo * dxo + dyo * dyo;
                                            if (r2 > r2_110) continue;
                                            const double dz_obs  = std::abs(static_cast<double>(cand_obs[cb].z_m) - static_cast<double>(cand_obs[ca].z_m));
                                            const double dz_topo = std::abs(c_topo[cb] - c_topo[ca]);
                                            const double d_cb    = static_cast<double>(cand_obs[cb].value) - cand_bg[cb];
                                            const bool same_m    = (std::abs(static_cast<double>(cand_obs[cb].land_mask) - lm_a) <= 0.5);
                                            if (same_m) {
                                                if (r2 <= r2_60 && dz_obs <= 500.0 && dz_topo <= 500.0) {
                                                    bud_60.push_back(d_cb);
                                                }
                                                if (dz_obs <= 350.0 && dz_topo <= 350.0) {
                                                    bud_110.push_back(d_cb);
                                                }
                                            }
                                            if ((is_wind10 || tp == da::ObsType::Q2m) &&
                                                r2 <= r2_90 && dz_obs <= 300.0 && dz_topo <= 300.0) {
                                                bud_cm90.push_back(d_cb);
                                            }
                                        }
                                    }
                                }

                                const double sig_oa = (tp == da::ObsType::Q2m) ? std::max(0.75e-3, sig_o)
                                                    : (tp == da::ObsType::T2m) ? std::max(0.90, sig_o)
                                                                               : std::max(1.35, sig_o);
                                bool bad = false;
                                if (bud_60.size() >= 3u) {
                                    // Tier-1 (60 km, z-unconditional): tight local same-mask buddy check
                                    const double d_med = median_vec(bud_60);
                                    dev_v.resize(bud_60.size());
                                    for (size_t q = 0; q < bud_60.size(); ++q) dev_v[q] = std::abs(bud_60[q] - d_med);
                                    const double mad   = 1.4826 * median_vec(dev_v);
                                    const double s_bud = std::max(sig_oa, mad);
                                    if (std::abs(d_ca - d_med) > 3.0 * s_bud) bad = true;
                                } else if (bud_110.size() >= 3u) {
                                    // Tier-2 (110 km rural AWOS fallback, ONLY when <3 buddies in 60 km):
                                    // gated by dryline/frontal airmass consensus MAD cap + physical floor!
                                    const double d_med = median_vec(bud_110);
                                    dev_v.resize(bud_110.size());
                                    for (size_t q = 0; q < bud_110.size(); ++q) dev_v[q] = std::abs(bud_110[q] - d_med);
                                    const double mad     = 1.4826 * median_vec(dev_v);
                                    const double mad_max = (tp == da::ObsType::Q2m) ? 1.2e-3
                                                         : (tp == da::ObsType::T2m) ? 1.8
                                                                                    : 2.2;
                                    const double flr     = (tp == da::ObsType::Q2m) ? 2.5e-3
                                                         : (tp == da::ObsType::T2m) ? 3.5
                                                                                    : 4.8;
                                    if (mad <= mad_max) {
                                        const double s_bud = std::max(sig_oa, mad);
                                        if (std::abs(d_ca - d_med) > std::max(3.5 * s_bud, flr)) bad = true;
                                    } else if (z_ca > 4.5 ||
                                               std::abs(d_ca - d_med) > std::max(4.5 * std::max(sig_oa, mad), 1.8 * flr)) {
                                        // A4-Q2M: Reject gross local broken sensors even when regional MAD is elevated
                                        bad = true;
                                    }
                                } else {
                                    // Sparse / isolated screen station (<3 same-mask buddies in 110 km)
                                    const double z_cap = (bud_110.size() < 2u) ? 3.6 : 4.0;
                                    if (z_ca > z_cap) bad = true;
                                    if (!bad && bud_110.size() == 2u) {
                                        const double mad2 = std::abs(bud_110[0] - bud_110[1]);
                                        const double mad_max = (tp == da::ObsType::Q2m) ? 1.2e-3
                                                             : (tp == da::ObsType::T2m) ? 1.8
                                                                                        : 2.2;
                                        const double flr = (tp == da::ObsType::Q2m) ? 2.5e-3
                                                         : (tp == da::ObsType::T2m) ? 3.5
                                                                                    : 4.8;
                                        if (mad2 <= mad_max &&
                                            std::abs(d_ca - 0.5 * (bud_110[0] + bud_110[1])) >
                                                std::max(4.0 * sig_oa, 1.25 * flr)) {
                                            bad = true;
                                        }
                                    }
                                    if (!bad && tp == da::ObsType::Q2m && bud_cm90.size() >= 2u) {
                                        // A4-Q2M: Cross-mask gross-error check for isolated coastal/island hygrometers
                                        const double d_med_cm = median_vec(bud_cm90);
                                        dev_v.resize(bud_cm90.size());
                                        for (size_t q = 0; q < bud_cm90.size(); ++q) {
                                            dev_v[q] = std::abs(bud_cm90[q] - d_med_cm);
                                        }
                                        const double mad_cm = 1.4826 * median_vec(dev_v);
                                        const double s_cm   = std::max(1.0e-3, mad_cm);
                                        if (std::abs(d_ca - d_med_cm) > std::max(5.5e-3, 4.5 * s_cm)) {
                                            bad = true;
                                        }
                                    }
                                }
                                // WIND-DA4: Unconditional 90 km cross-mask wind buddy QC (catches broken coastal
                                // buoys even when >=3 marine neighbors exist with high MAD).
                                if (!bad && is_wind10 && bud_cm90.size() >= 2u) {
                                    const double d_med_cm = median_vec(bud_cm90);
                                    dev_v.resize(bud_cm90.size());
                                    for (size_t q = 0; q < bud_cm90.size(); ++q) {
                                        dev_v[q] = std::abs(bud_cm90[q] - d_med_cm);
                                    }
                                    const double mad_cm = 1.4826 * median_vec(dev_v);
                                    const double s_cm   = std::max(1.85, mad_cm);
                                    if (std::abs(d_ca - d_med_cm) > std::max(6.5, 3.8 * s_cm)) {
                                        bad = true;
                                    }
                                }
                                if (bad) rej_list.push_back(ca);
                            } else if (z_ca > 4.5) {
                                // Non-screen isolated gross-error cap (4.5 * sig_tot when <2 buddies in 120 km)
                                const int bx0 = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].x_m) * inv_rb))));
                                const int by0 = (ny > 1) ? std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].y_m) * inv_rb)))) : 0;
                                int n_bud_ns = 0;
                                for (int by = std::max(0, by0 - 3); by <= std::min(nby - 1, by0 + 3) && n_bud_ns < 2; ++by) {
                                    for (int bx = std::max(0, bx0 - 3); bx <= std::min(nbx - 1, bx0 + 3) && n_bud_ns < 2; ++bx) {
                                        for (size_t cb : bins[static_cast<size_t>(by * nbx + bx)]) {
                                            if (cb == ca) continue;
                                            if (std::abs(static_cast<double>(cand_obs[cb].z_m) -
                                                         static_cast<double>(cand_obs[ca].z_m)) > 1000.0) continue;
                                            const double dxo = static_cast<double>(cand_obs[cb].x_m) - static_cast<double>(cand_obs[ca].x_m);
                                            const double dyo = (ny > 1) ? (static_cast<double>(cand_obs[cb].y_m) - static_cast<double>(cand_obs[ca].y_m)) : 0.0;
                                            if (dxo * dxo + dyo * dyo <= r2_120) {
                                                ++n_bud_ns;
                                                if (n_bud_ns >= 2) break;
                                            }
                                        }
                                    }
                                }
                                if (n_bud_ns < 2) rej_list.push_back(ca);
                            }
                        }

                        for (size_t ca : rej_list) {
                            qc_ok[ca]      = 0u;
                            huber_w_bg[ca] = 0.0;
                        }
                    }
                }
            }

            // Spatial-correlation + FGAT-cycling R-inflation for dense same-channel GOES ABI & MW_TB radiances (P13-DA1)
            std::vector<size_t> passing_abi_c;
            for (size_t c = 0; c < cand_obs.size(); ++c) {
                const int st_c = h_st(cand_idx[c]);
                if (qc_ok[c] != 0 && huber_w_bg[c] > 0.0 && (st_c == 5 || st_c == 7)) {
                    passing_abi_c.push_back(c);
                }
            }
            std::vector<double> abi_r_inf(cand_obs.size(), 1.0);
            if (passing_abi_c.size() > 1u && cfg.abi_corr_radius_m > 1.0 && cfg.abi_r_inflate_max > 1.0) {
                // Exact O(N) 2D spatial-bin neighbor counting (0-ULP identical to pairwise scan)
                const double cell_m   = cfg.abi_corr_radius_m;
                const double inv_cell = 1.0 / cell_m;
                const double r2_corr  = cell_m * cell_m;
                const int nbx_r = std::max(1, static_cast<int>(std::ceil(nx * grid.cfg.dx * inv_cell)) + 1);
                const int nby_r = (ny > 1)
                                      ? std::max(1, static_cast<int>(std::ceil(ny * grid.cfg.dy * inv_cell)) + 1)
                                      : 1;
                std::vector<std::vector<size_t>> rad_bins(static_cast<size_t>(nbx_r) * static_cast<size_t>(nby_r));
                for (size_t c : passing_abi_c) {
                    const int bx = std::max(0, std::min(nbx_r - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].x_m) * inv_cell))));
                    const int by = (nby_r > 1)
                                       ? std::max(0, std::min(nby_r - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].y_m) * inv_cell))))
                                       : 0;
                    rad_bins[static_cast<size_t>(by) * static_cast<size_t>(nbx_r) + static_cast<size_t>(bx)].push_back(c);
                }
                for (size_t ca : passing_abi_c) {
                    const int ch_a = (h_st(cand_idx[ca]) == 7)
                                         ? static_cast<int>(std::llround(static_cast<double>(cand_obs[ca].z_m)))
                                         : -1;
                    const int bx0 = std::max(0, std::min(nbx_r - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].x_m) * inv_cell))));
                    const int by0 = (nby_r > 1)
                                        ? std::max(0, std::min(nby_r - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].y_m) * inv_cell))))
                                        : 0;
                    int n_nbr = 0;
                    const int by_lo = std::max(0, by0 - 1), by_hi = std::min(nby_r - 1, by0 + 1);
                    const int bx_lo = std::max(0, bx0 - 1), bx_hi = std::min(nbx_r - 1, bx0 + 1);
                    for (int by = by_lo; by <= by_hi; ++by) {
                        for (int bx = bx_lo; bx <= bx_hi; ++bx) {
                            const auto& bucket = rad_bins[static_cast<size_t>(by) * static_cast<size_t>(nbx_r) + static_cast<size_t>(bx)];
                            for (size_t cb : bucket) {
                                if (ca == cb || cand_obs[ca].type != cand_obs[cb].type) continue;
                                if (ch_a >= 0 && static_cast<int>(std::llround(static_cast<double>(cand_obs[cb].z_m))) != ch_a) continue;
                                const double dxo = static_cast<double>(cand_obs[ca].x_m - cand_obs[cb].x_m);
                                const double dyo = static_cast<double>(cand_obs[ca].y_m - cand_obs[cb].y_m);
                                if (dxo * dxo + dyo * dyo <= r2_corr) ++n_nbr;
                            }
                        }
                    }
                    abi_r_inf[ca] = std::min(cfg.abi_r_inflate_max, 1.0 + 0.25 * static_cast<double>(n_nbr));
                }
            }
            if (has_fgat_traj && cfg.abi_fgat_r_inflate > 1.0) {
                for (size_t ca : passing_abi_c) {
                    abi_r_inf[ca] *= cfg.abi_fgat_r_inflate;
                }
            }

            // v5.4.1 Factor A: Per-occultation 3D column vertical-correlation & FGAT R-inflation for GPS-RO (h_st == 6)
            // Replaces inadequate fixed 2.0x single-level factor so multi-level profiles never inject dPsfc waves.
            std::vector<double> ro_r_inf(cand_obs.size(), 1.0);
            {
                std::vector<size_t> passing_ro_c;
                for (size_t c = 0; c < cand_obs.size(); ++c) {
                    if (qc_ok[c] != 0 && huber_w_bg[c] > 0.0 && h_st(cand_idx[c]) == 6) {
                        passing_ro_c.push_back(c);
                    }
                }
                if (passing_ro_c.size() > 1u) {
                    const double r2_ro = 150000.0 * 150000.0;
                    const double dz_ro = 4000.0;
                    for (size_t ca : passing_ro_c) {
                        const double za = static_cast<double>(cand_obs[ca].z_m);
                        int n_vert_nbr = 0;
                        for (size_t cb : passing_ro_c) {
                            if (ca == cb) continue;
                            if (std::abs(za - static_cast<double>(cand_obs[cb].z_m)) > dz_ro) continue;
                            const double dxo = static_cast<double>(cand_obs[ca].x_m - cand_obs[cb].x_m);
                            const double dyo = static_cast<double>(cand_obs[ca].y_m - cand_obs[cb].y_m);
                            if (dxo * dxo + dyo * dyo <= r2_ro) ++n_vert_nbr;
                        }
                        ro_r_inf[ca] = std::min(16.0, 1.0 + 0.50 * static_cast<double>(n_vert_nbr));
                    }
                }
                if (has_fgat_traj) {
                    for (size_t ca : passing_ro_c) {
                        ro_r_inf[ca] *= 1.5;
                    }
                }
            }

            // v5.3.6 G-DA1 + v5.3.8 DA-UA-QV: O(N) tiled 3D upper-air spatial-cluster & FGAT cycling R-inflation
            // Skips same-balloon vertical self-levels for thermodynamic soundings (Qv3D/Theta3D/T3D) and applies
            // decoupled ua_qv_r_inflate_max / ua_qv_fgat_r_inflate strictly to Qv3D.
            std::vector<double> ua_r_inf(cand_obs.size(), 1.0);
            {
                std::vector<size_t> passing_ua_c;
                passing_ua_c.reserve(cand_obs.size());
                for (size_t c = 0; c < cand_obs.size(); ++c) {
                    if (qc_ok[c] != 0 && huber_w_bg[c] > 0.0 && h_st(cand_idx[c]) == 2) {
                        passing_ua_c.push_back(c);
                    }
                }
                if (passing_ua_c.size() > 1u && cfg.ua_corr_radius_m > 1.0 &&
                    cfg.ua_corr_dz_m > 1.0 && (cfg.ua_r_inflate_max > 1.0 || cfg.ua_qv_r_inflate_max > 1.0)) {
                    const double r_corr  = cfg.ua_corr_radius_m;
                    const double r2_corr = r_corr * r_corr;
                    const double dz_corr = cfg.ua_corr_dz_m;
                    const int nbx = std::max(1, static_cast<int>(std::ceil((nx * grid.cfg.dx) / r_corr)));
                    const int nby = std::max(1, static_cast<int>(std::ceil((ny * grid.cfg.dy) / r_corr)));
                    std::vector<std::vector<size_t>> bins(static_cast<size_t>(nbx * nby));
                    for (size_t c : passing_ua_c) {
                        const int bx = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].x_m) / r_corr))));
                        const int by = std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].y_m) / r_corr))));
                        bins[static_cast<size_t>(by * nbx + bx)].push_back(c);
                    }
                    for (size_t ca : passing_ua_c) {
                        const auto tp_a = static_cast<da::ObsType>(cand_obs[ca].type);
                        const bool is_thermo_ua = (tp_a == da::ObsType::Qv3D ||
                                                   tp_a == da::ObsType::Theta3D ||
                                                   tp_a == da::ObsType::T3D);
                        const double cap_ua = (tp_a == da::ObsType::Qv3D) ? cfg.ua_qv_r_inflate_max : cfg.ua_r_inflate_max;
                        if (cap_ua <= 1.0) continue;
                        const int bx0 = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].x_m) / r_corr))));
                        const int by0 = std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].y_m) / r_corr))));
                        const double za = static_cast<double>(cand_obs[ca].z_m);
                        int n_nbr = 0;
                        int n_vert_nbr = 0;
                        for (int dby = -1; dby <= 1; ++dby) {
                            const int by = by0 + dby;
                            if (by < 0 || by >= nby) continue;
                            for (int dbx = -1; dbx <= 1; ++dbx) {
                                const int bx = bx0 + dbx;
                                if (bx < 0 || bx >= nbx) continue;
                                for (size_t cb : bins[static_cast<size_t>(by * nbx + bx)]) {
                                    if (ca == cb || cand_obs[ca].type != cand_obs[cb].type) continue;
                                    const double dza = std::abs(za - static_cast<double>(cand_obs[cb].z_m));
                                    const double dxo = static_cast<double>(cand_obs[ca].x_m - cand_obs[cb].x_m);
                                    const double dyo = static_cast<double>(cand_obs[ca].y_m - cand_obs[cb].y_m);
                                    const double r2_xy = dxo * dxo + dyo * dyo;
                                    // v5.4.2: Mild vertical-correlation R-inflation on same-balloon thermodynamic soundings
                                    // (Qv3D, T3D, Theta3D; r < 2 km & 180 m <= |dz| <= 1500 m), excluding them from
                                    // horizontal cluster counting so single-RAOB profiles neither overfit nor double-count.
                                    if (is_thermo_ua && r2_xy < 4.0e6 && dza >= 180.0) {
                                        if (dza <= 1500.0) ++n_vert_nbr;
                                        continue;
                                    }
                                    if (dza > dz_corr) continue;
                                    if (r2_xy <= r2_corr) ++n_nbr;
                                }
                            }
                        }
                        ua_r_inf[ca] = std::min(cap_ua, 1.0 + 0.65 * static_cast<double>(n_nbr) +
                                                            0.35 * static_cast<double>(n_vert_nbr));
                    }
                }
                if (has_fgat_traj) {
                    for (size_t ca : passing_ua_c) {
                        const auto tp_a = static_cast<da::ObsType>(cand_obs[ca].type);
                        const double fg_ua = (tp_a == da::ObsType::Qv3D) ? cfg.ua_qv_fgat_r_inflate : cfg.ua_fgat_r_inflate;
                        if (fg_ua > 1.0) ua_r_inf[ca] *= fg_ua;
                    }
                }
            }

            // v5.3.6 G-DA1: Decoupled post-superob O(N) tiled spatial-correlation & FGAT cycling R-inflation
            // (gentle cap on kinematic/mass U10m/V10m/Psfc vs stronger cap on dense thermodynamic T2m/Q2m)
            std::vector<double> sfc_r_inf(cand_obs.size(), 1.0);
            {
                std::vector<size_t> passing_sfc_c;
                passing_sfc_c.reserve(cand_obs.size());
                for (size_t c = 0; c < cand_obs.size(); ++c) {
                    const int st = h_st(cand_idx[c]);
                    if (qc_ok[c] != 0 && huber_w_bg[c] > 0.0 && (st == 1 || st == 3)) {
                        passing_sfc_c.push_back(c);
                    }
                }
                if (passing_sfc_c.size() > 1u && cfg.sfc_corr_radius_m > 1.0 &&
                    (cfg.sfc_r_inflate_max > 1.0 || cfg.sfc_wind_r_inflate_max > 1.0)) {
                    const double r_corr  = cfg.sfc_corr_radius_m;
                    const double r2_corr = r_corr * r_corr;
                    const int nbx = std::max(1, static_cast<int>(std::ceil((nx * grid.cfg.dx) / r_corr)));
                    const int nby = std::max(1, static_cast<int>(std::ceil((ny * grid.cfg.dy) / r_corr)));
                    std::vector<std::vector<size_t>> bins(static_cast<size_t>(nbx * nby));
                    for (size_t c : passing_sfc_c) {
                        const int bx = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].x_m) / r_corr))));
                        const int by = std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[c].y_m) / r_corr))));
                        bins[static_cast<size_t>(by * nbx + bx)].push_back(c);
                    }
                    for (size_t ca : passing_sfc_c) {
                        const auto tp_a = static_cast<da::ObsType>(cand_obs[ca].type);
                        const bool is_kin_mass = (h_st(cand_idx[ca]) == 1 ||
                                                  tp_a == da::ObsType::U10m ||
                                                  tp_a == da::ObsType::V10m);
                        const double sfc_cap   = is_kin_mass ? cfg.sfc_wind_r_inflate_max : cfg.sfc_r_inflate_max;
                        const double sfc_slope = is_kin_mass ? 0.20 : 0.30;
                        if (sfc_cap <= 1.0) continue;
                        const int bx0 = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].x_m) / r_corr))));
                        const int by0 = std::max(0, std::min(nby - 1, static_cast<int>(std::floor(static_cast<double>(cand_obs[ca].y_m) / r_corr))));
                        const bool land_a = (static_cast<double>(cand_obs[ca].land_mask) >= 0.5);
                        int n_nbr = 0;
                        for (int dby = -1; dby <= 1; ++dby) {
                            const int by = by0 + dby;
                            if (by < 0 || by >= nby) continue;
                            for (int dbx = -1; dbx <= 1; ++dbx) {
                                const int bx = bx0 + dbx;
                                if (bx < 0 || bx >= nbx) continue;
                                for (size_t cb : bins[static_cast<size_t>(by * nbx + bx)]) {
                                    if (ca == cb || cand_obs[ca].type != cand_obs[cb].type) continue;
                                    if (cfg.var_coast_block && ((static_cast<double>(cand_obs[cb].land_mask) >= 0.5) != land_a)) continue;
                                    const double dxo = static_cast<double>(cand_obs[ca].x_m - cand_obs[cb].x_m);
                                    const double dyo = static_cast<double>(cand_obs[ca].y_m - cand_obs[cb].y_m);
                                    if (dxo * dxo + dyo * dyo <= r2_corr) ++n_nbr;
                                }
                            }
                        }
                        sfc_r_inf[ca] = std::min(sfc_cap, 1.0 + sfc_slope * static_cast<double>(n_nbr));
                    }
                }
                if (has_fgat_traj) {
                    for (size_t ca : passing_sfc_c) {
                        const auto tp_a = static_cast<da::ObsType>(cand_obs[ca].type);
                        const bool is_kin_mass = (h_st(cand_idx[ca]) == 1 ||
                                                  tp_a == da::ObsType::U10m ||
                                                  tp_a == da::ObsType::V10m);
                        const double fg_inf = is_kin_mass ? cfg.sfc_wind_fgat_r_inflate : cfg.sfc_fgat_r_inflate;
                        if (fg_inf > 1.0) sfc_r_inf[ca] *= fg_inf;
                    }
                }
            }

            obs_used.reserve(cand_obs.size());
            obs_raw_used.reserve(cand_obs.size());
            inv_sig_base_used.reserve(cand_obs.size());
            used_orig_idx.reserve(cand_obs.size());
            for (size_t c = 0; c < cand_obs.size(); ++c) {
                const int m = cand_idx[c];
                if (qc_ok[c] == 0 || huber_w_bg[c] <= 0.0) {
                    ++n_rej;
                    continue;
                }
                det3dvar::VarObsItem item = h_out(m);
                // Store unweighted base inv_sig (with ABI, 3D UA, and surface spatial/cycling R-inflation;
                // Huber IRLS weight is applied cleanly per outer loop without double-weighting!)
                const double r_inf_tot    = std::max(1.0, abi_r_inf[c] * ro_r_inf[c] * sfc_r_inf[c] * ua_r_inf[c]);
                const double inv_sig_base = item.inv_sig / std::sqrt(r_inf_tot);
                item.inv_sig = inv_sig_base;
                item.inv_r   = inv_sig_base * inv_sig_base;
                item.obs_4d_idx = m;
                const int acc_idx = static_cast<int>(obs_used.size());
                if (h_st(m) == 5) {
                    const int cand_a = item.abi_idx;
                    item.abi_idx = static_cast<int>(used_coljac_src.size());
                    used_coljac_src.push_back({0, cand_a});
                    used_abi_cand_idx.push_back(cand_a);
                    used_abi_acc_idx.push_back(acc_idx);
                    ++n_abi;
                } else if (h_st(m) == 6) {
                    const int cand_a = item.abi_idx;
                    item.abi_idx = static_cast<int>(used_coljac_src.size());
                    used_coljac_src.push_back({1, cand_a});
                    used_ro_cand_idx.push_back(cand_a);
                    used_ro_acc_idx.push_back(acc_idx);
                    ++n_gpsro;
                } else if (h_st(m) == 7) {
                    const int cand_a = item.abi_idx;
                    item.abi_idx = static_cast<int>(used_coljac_src.size());
                    used_coljac_src.push_back({2, cand_a});
                    used_mw_cand_idx.push_back(cand_a);
                    used_mw_acc_idx.push_back(acc_idx);
                    ++n_mw;
                } else if (h_st(m) == 1) {
                    ++n_psfc;
                } else if (h_st(m) == 2) {
                    ++n_ua;
                } else if (h_st(m) == 3) {
                    ++n_sfc;
                } else if (h_st(m) == 4) {
                    ++n_ipw;
                }
                obs_used.push_back(item);
                obs_raw_used.push_back(cand_obs[c]);
                inv_sig_base_used.push_back(inv_sig_base);
                used_orig_idx.push_back(m);
            }
        }
    }
    if (obs_used.empty()) {
        if (stats_out != nullptr) stats_out->n_obs_rejected = n_rej;
        return 0;
    }

    const int n_obs = static_cast<int>(obs_used.size());
    const int n_coljac = static_cast<int>(used_coljac_src.size());
    const int n_outer = std::max(1, cfg.var_outer_loops);
    const bool do_huber = cfg.varqc_huber;
    const double c_huber = std::max(0.5, cfg.varqc_huber_c);
    const bool has_syn = (n_psfc > 0 || n_ua > 0 || n_ipw > 0 || n_abi > 0 || n_gpsro > 0 || n_mw > 0);
    const bool has_sfc = (n_sfc > 0 || n_abi > 0 || n_mw > 0);
    const bool do_helm_inc = (helm != nullptr && cfg.project_helmholtz && has_syn);
    int iters = 0;
    int outer_loops_run = 0;
    int n_huber_dw = 0;
    double cost_init = 0.0, cost_after_outer1 = 0.0, cost_final = 0.0, rel_res = 0.0;
    bool monotone = true;

    // Single-member background velocity snapshot in Host RAM (0 B VRAM when do_helm_inc == false,
    // and only a single 2D k-slab in VRAM during post-projection restore) so Helmholtz continuity
    // projection acts STRICTLY on the DA wind increment (du, dv, dw) without recoiling across the
    // background PBL Ekman/synoptic flow.
    // Dedicated HostView3D<Real> allocations guarantee non-aliasing separate buffers on both CUDA and OpenMP.
    HostView3D<Real> h_u_bg0, h_v_bg0, h_w_bg0;
    det3dvar::VarPhys dx_final;
    det3dvar::VarAux aux_meta{};

    // Scoped Multi-Outer-Loop Dual/PSAS 3D-Var / Hybrid 3D/4D-EnVar solve:
    // 100% of temporary views (aux, w_tmp, eaux, ve_tmp, g_dual_f5, RPCG) freed BEFORE u_bg0 snapshot!
    {
        det3dvar::VarAux aux;
        det3dvar::build_var_aux(grid, ref, state, cfg, aux, &d_q2m_scale_pre);
        d_q2m_scale_pre = View2D<double>{};
        aux_meta.nz   = aux.nz;   aux_meta.nz_full = aux.nz_full;
        aux_meta.pass2_meso_mode = aux.pass2_meso_mode;
        aux_meta.ny_s = aux.ny_s; aux_meta.nx_s = aux.nx_s;
        aux_meta.dx   = aux.dx;   aux_meta.dy   = aux.dy;
        aux_meta.dx_s = aux.dx_s; aux_meta.dy_s = aux.dy_s;
        aux_meta.lm_syn = aux.lm_syn;

        // Compact passing ABI + GPSRO + MW_TB column Jacobians into unified aux.abi_j_* table
        if (n_coljac > 0) {
            aux.abi_j_pi = View2D<double>("var3d.coljpi", n_coljac, nz);
            aux.abi_j_th = View2D<double>("var3d.coljth", n_coljac, nz);
            aux.abi_j_qv = View2D<double>("var3d.coljqv", n_coljac, nz);
            auto h_jpi   = Kokkos::create_mirror_view(aux.abi_j_pi);
            auto h_jth   = Kokkos::create_mirror_view(aux.abi_j_th);
            auto h_jqv   = Kokkos::create_mirror_view(aux.abi_j_qv);
            HostView2D<double> h_ajpi, h_ajth, h_ajqv;
            HostView2D<double> h_rjpi, h_rjth, h_rjqv;
            HostView2D<double> h_mjpi, h_mjth, h_mjqv;
            if (n_abi > 0) {
                h_ajpi = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, abi_jpi_cand);
                h_ajth = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, abi_jth_cand);
                h_ajqv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, abi_jqv_cand);
            }
            if (n_gpsro > 0) {
                h_rjpi = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ro_jpi_cand);
                h_rjth = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ro_jth_cand);
                h_rjqv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ro_jqv_cand);
            }
            if (n_mw > 0) {
                h_mjpi = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mw_jpi_cand);
                h_mjth = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mw_jth_cand);
                h_mjqv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mw_jqv_cand);
            }
            for (int jidx = 0; jidx < n_coljac; ++jidx) {
                const int kind  = used_coljac_src[static_cast<size_t>(jidx)].first;
                const int src_a = used_coljac_src[static_cast<size_t>(jidx)].second;
                for (int k = 0; k < nz; ++k) {
                    if (kind == 0) {
                        h_jpi(jidx, k) = h_ajpi(src_a, k);
                        h_jth(jidx, k) = h_ajth(src_a, k);
                        h_jqv(jidx, k) = h_ajqv(src_a, k);
                    } else if (kind == 1) {
                        h_jpi(jidx, k) = h_rjpi(src_a, k);
                        h_jth(jidx, k) = h_rjth(src_a, k);
                        h_jqv(jidx, k) = h_rjqv(src_a, k);
                    } else {
                        h_jpi(jidx, k) = h_mjpi(src_a, k);
                        h_jth(jidx, k) = h_mjth(src_a, k);
                        h_jqv(jidx, k) = h_mjqv(src_a, k);
                    }
                }
            }
            Kokkos::deep_copy(aux.abi_j_pi, h_jpi);
            Kokkos::deep_copy(aux.abi_j_th, h_jth);
            Kokkos::deep_copy(aux.abi_j_qv, h_jqv);
        }
        // Release candidate Jacobian buffers immediately
        abi_jpi_cand = View2D<double>{}; abi_jth_cand = View2D<double>{}; abi_jqv_cand = View2D<double>{};
        ro_jpi_cand  = View2D<double>{}; ro_jth_cand  = View2D<double>{}; ro_jqv_cand  = View2D<double>{};
        mw_jpi_cand  = View2D<double>{}; mw_jth_cand  = View2D<double>{}; mw_jqv_cand  = View2D<double>{};

        // Build ensemble auxiliary covariance operator U_e when beta_ens_eff > 0 and ne_cov >= 2
        det3dvar::VarEnsAux eaux;
        std::unique_ptr<det3dvar::VarEnsCtrl> ve_tmp;
        if (beta_ens_eff > 1.0e-12 && ne_cov >= 2) {
            det3dvar::build_ens_aux(grid, ens_src, aux, cfg, eaux);
            ve_tmp = std::make_unique<det3dvar::VarEnsCtrl>("var3d.ve", ne_cov, nz, ny_s, nx_s, ny, nx);
            if (use_4d) {
                eaux.has_4d = true;
                eaux.yb_4d_pert = View2D<double>("var3d.yb4d", n_obs, ne_cov);
                eaux.col_loc_w  = View2D<double>("var3d.col_loc_w", n_obs, nz);
                auto h_yb_src = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, traj_4d->yb_vals);
                auto h_yb_dst = Kokkos::create_mirror_view(eaux.yb_4d_pert);
                auto h_clw    = Kokkos::create_mirror_view(eaux.col_loc_w);
                const double norm_p = std::max(0.1, cfg.ens_infl_factor) / std::sqrt(static_cast<double>(ne_cov - 1));

                // P15-DA1: Precompute vertical-WF column localization weights w_col(m,k) / sqrt(w^T L_z w)
                // and populate yb_4d_pert for GPSRO & MW_TB directly from ensemble members.
                HostView2D<double> h_jpi_4d, h_jth_4d, h_jqv_4d;
                if (n_coljac > 0) {
                    h_jpi_4d = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, aux.abi_j_pi);
                    h_jth_4d = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, aux.abi_j_th);
                    h_jqv_4d = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, aux.abi_j_qv);
                }
                auto h_rdz_4d = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, aux.rho_dz);
                auto h_zs_4d  = grid.host_z_s();
                const int ng_4d = grid.cfg.ng;
                const int jc_4d = ng_4d + ny / 2, ic_4d = ng_4d + nx / 2;
                std::vector<double> wz_e(static_cast<size_t>(std::max(0, nz - 1)), 0.0);
                std::vector<double> cp_e(static_cast<size_t>(nz), 0.0), id_e(static_cast<size_t>(nz), 1.0);
                if (nz > 1 && eaux.lz2_ens > 0.0) {
                    for (int k = 0; k < nz - 1; ++k) {
                        const double dz_k = std::max(10.0, std::abs(static_cast<double>(h_zs_4d(k + 1, jc_4d, ic_4d) - h_zs_4d(k, jc_4d, ic_4d))));
                        wz_e[static_cast<size_t>(k)] = eaux.lz2_ens / (dz_k * dz_k);
                    }
                    id_e[0] = 1.0 / (1.0 + wz_e[0]);
                    cp_e[0] = -wz_e[0] * id_e[0];
                    for (int k = 1; k < nz; ++k) {
                        const double wl = wz_e[static_cast<size_t>(k - 1)];
                        const double wr = (k < nz - 1) ? wz_e[static_cast<size_t>(k)] : 0.0;
                        id_e[static_cast<size_t>(k)] = 1.0 / (1.0 + wl + wr + wl * cp_e[static_cast<size_t>(k - 1)]);
                        cp_e[static_cast<size_t>(k)] = -wr * id_e[static_cast<size_t>(k)];
                    }
                }
                auto apply_Lz_half = [&](std::vector<double>& v) {
                    if (nz <= 1 || eaux.lz2_ens <= 0.0) return;
                    for (int p = 0; p < eaux.n_passes; ++p) {
                        v[0] *= id_e[0];
                        for (int k = 1; k < nz; ++k) {
                            v[static_cast<size_t>(k)] = (v[static_cast<size_t>(k)] + wz_e[static_cast<size_t>(k - 1)] * v[static_cast<size_t>(k - 1)]) * id_e[static_cast<size_t>(k)];
                        }
                        for (int k = nz - 2; k >= 0; --k) {
                            v[static_cast<size_t>(k)] -= cp_e[static_cast<size_t>(k)] * v[static_cast<size_t>(k + 1)];
                        }
                    }
                };
                const double gz_e_scalar = (nz > 1 && eaux.lz2_ens > 0.0) ? det3dvar::compute_1d_norm_weights(wz_e, eaux.n_passes) : 1.0;

                // Optional host copies for GPSRO/MW_TB 4D ensemble perturbation evaluation
                bool need_ens_sat = (n_gpsro > 0 || n_mw > 0);
                HostView4D<Real> h_thp_e, h_pip_e, h_qv_e;
                HostView4D<StorageReal> h_qc_e, h_qi_e, h_qi2_e, h_qr_e;
                HostView3D<Real> h_ts_e, h_u10_e, h_v10_e;
                HostView2D<Real> h_lm_e;
                if (need_ens_sat) {
                    h_thp_e = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.theta_p);
                    h_pip_e = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.pi_p);
                    h_qv_e  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.qv);
                    h_qc_e  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.qc);
                    h_qi_e  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.qi);
                    if (ens_src.has_p3_2cat()) h_qi2_e = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.qi2);
                    h_qr_e  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.qr);
                    h_ts_e  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.sfc.t_skin);
                    h_u10_e = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.sfc.u10m);
                    h_v10_e = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.sfc.v10m);
                    h_lm_e  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens_src.sfc.land_mask);
                }
                auto h_thb_e = ref.host_theta_bar();
                auto h_pib_e = ref.host_pi_bar();
                auto h_rb_e  = ref.host_rho_bar();
                auto h_dz_e  = grid.host_dz_s();
                const double cp_rd_e = double(phys::cp) / double(phys::Rd);

                std::vector<double> w_col(static_cast<size_t>(nz), 0.0);
                std::vector<double> w_tmp_z(static_cast<size_t>(nz), 0.0);
                for (int m = 0; m < n_obs; ++m) {
                    const int orig_m = used_orig_idx[static_cast<size_t>(m)];
                    const auto& ob_it = obs_used[static_cast<size_t>(m)];
                    const auto tp_m = static_cast<da::ObsType>(ob_it.type);

                    // 1. Vertical WF localization weight vector for column/radiance obs
                    if (tp_m == da::ObsType::IPW || da::is_col_jac_obs(tp_m)) {
                        double wsum = 0.0;
                        if (da::is_col_jac_obs(tp_m) && ob_it.abi_idx >= 0 && ob_it.abi_idx < n_coljac) {
                            const int a = ob_it.abi_idx;
                            for (int k = 0; k < nz; ++k) {
                                const double wk = std::abs(h_jpi_4d(a, k)) * cfg.bg_sigma_ps_pi +
                                                  std::abs(h_jth_4d(a, k)) * cfg.bg_sigma_theta_k +
                                                  std::abs(h_jqv_4d(a, k)) * cfg.bg_sigma_qv;
                                w_col[static_cast<size_t>(k)] = wk;
                                wsum += wk;
                            }
                        } else {
                            for (int k = 0; k < nz; ++k) {
                                const double wk = std::max(0.0, h_rdz_4d(k, ob_it.j0, ob_it.i0));
                                w_col[static_cast<size_t>(k)] = wk;
                                wsum += wk;
                            }
                        }
                        if (wsum <= 1.0e-30) {
                            for (int k = 0; k < nz; ++k) w_col[static_cast<size_t>(k)] = 1.0 / static_cast<double>(std::max(1, nz));
                        } else {
                            for (int k = 0; k < nz; ++k) w_col[static_cast<size_t>(k)] /= wsum;
                        }
                        w_tmp_z = w_col;
                        apply_Lz_half(w_tmp_z);
                        double w_lz_w = 0.0;
                        for (int k = 0; k < nz; ++k) {
                            const double v = w_tmp_z[static_cast<size_t>(k)] * gz_e_scalar;
                            w_lz_w += v * v;
                        }
                        const double inv_nrm = (w_lz_w > 1.0e-30) ? (1.0 / std::sqrt(w_lz_w)) : 1.0;
                        for (int k = 0; k < nz; ++k) h_clw(m, k) = w_col[static_cast<size_t>(k)] * inv_nrm;
                    } else {
                        for (int k = 0; k < nz; ++k) h_clw(m, k) = 0.0;
                    }

                    // 2. Populate yb_4d_pert(m, e) — evaluate GPSRO/MW_TB directly across ensemble members
                    if (da::is_gpsro_obs(tp_m) || da::is_mw_obs(tp_m)) {
                        const int gj_s = ng_4d + ob_it.j_sfc, gi_s = ng_4d + ob_it.i_sfc;
                        std::vector<double> ym_vals(static_cast<size_t>(ne_cov), 0.0);
                        std::vector<double> T_c(static_cast<size_t>(nz)), qv_c(static_cast<size_t>(nz));
                        std::vector<double> P_c(static_cast<size_t>(nz)), z_c(static_cast<size_t>(nz));
                        std::vector<double> qc_c(static_cast<size_t>(nz)), qi_c(static_cast<size_t>(nz));
                        std::vector<double> qr_c(static_cast<size_t>(nz));
                        std::vector<double> pf_c(static_cast<size_t>(nz)), am_c(static_cast<size_t>(nz));
                        double mu_sat = 0.0;
                        for (int e = 0; e < ne_cov; ++e) {
                            for (int k = 0; k < nz; ++k) {
                                const double pi_k = std::max(0.05, static_cast<double>(h_pib_e(k, gj_s, gi_s) + h_pip_e(e, k, gj_s, gi_s)));
                                T_c[static_cast<size_t>(k)]  = static_cast<double>(h_thb_e(k, gj_s, gi_s) + h_thp_e(e, k, gj_s, gi_s)) * pi_k;
                                qv_c[static_cast<size_t>(k)] = std::max(0.0, static_cast<double>(h_qv_e(e, k, gj_s, gi_s)));
                                pf_c[static_cast<size_t>(k)] = std::pow(pi_k, cp_rd_e);
                                P_c[static_cast<size_t>(k)]  = phys::p0 * pf_c[static_cast<size_t>(k)];
                                z_c[static_cast<size_t>(k)]  = static_cast<double>(h_zs_4d(k, gj_s, gi_s));
                                qc_c[static_cast<size_t>(k)] = std::max(0.0, static_cast<double>(static_cast<float>(h_qc_e(e, k, gj_s, gi_s))));
                                double qik = std::max(0.0, static_cast<double>(static_cast<float>(h_qi_e(e, k, gj_s, gi_s))));
                                if (ens_src.has_p3_2cat()) qik += std::max(0.0, static_cast<double>(static_cast<float>(h_qi2_e(e, k, gj_s, gi_s))));
                                qi_c[static_cast<size_t>(k)] = qik;
                                qr_c[static_cast<size_t>(k)] = std::max(0.0, static_cast<double>(static_cast<float>(h_qr_e(e, k, gj_s, gi_s))));
                                am_c[static_cast<size_t>(k)] = static_cast<double>(h_rb_e(k, gj_s, gi_s)) * static_cast<double>(h_dz_e(k, gj_s, gi_s));
                            }
                            if (da::is_gpsro_obs(tp_m)) {
                                const double a_tgt = phys::R_earth + static_cast<double>(obs_raw_used[static_cast<size_t>(m)].z_m);
                                ym_vals[static_cast<size_t>(e)] = sat::GPSROOperator::eval_bending_angle(
                                    nz, T_c.data(), qv_c.data(), P_c.data(), z_c.data(), a_tgt);
                            } else {
                                const double fl = std::max(0.0, std::min(1.0, static_cast<double>(h_lm_e(gj_s, gi_s))));
                                const double wspd = std::hypot(static_cast<double>(h_u10_e(e, gj_s, gi_s)),
                                                               static_cast<double>(h_v10_e(e, gj_s, gi_s)));
                                const bool is_conical = (obs_raw_used[static_cast<size_t>(m)].source_class ==
                                                         static_cast<int>(da::ObsSourceClass::MwConical));
                                ym_vals[static_cast<size_t>(e)] = sat::MicrowaveSounderOp::eval_column_tb_allsky(
                                    ob_it.mw_ch, nz, T_c.data(), qv_c.data(), qc_c.data(), qi_c.data(), qr_c.data(),
                                    pf_c.data(), am_c.data(), static_cast<double>(h_ts_e(e, gj_s, gi_s)),
                                    static_cast<double>(obs_raw_used[static_cast<size_t>(m)].aux_param), wspd, fl, -1.0, is_conical);
                            }
                            mu_sat += ym_vals[static_cast<size_t>(e)];
                        }
                        mu_sat /= static_cast<double>(ne_cov);
                        for (int e = 0; e < ne_cov; ++e) {
                            h_yb_dst(m, e) = (ym_vals[static_cast<size_t>(e)] - mu_sat) * norm_p;
                        }
                    } else {
                        const double mu = h_yb_mean_4d[static_cast<size_t>(orig_m)];
                        for (int e = 0; e < ne_cov; ++e) {
                            h_yb_dst(m, e) = (static_cast<double>(h_yb_src(orig_m, e)) - mu) * norm_p;
                        }
                    }
                }
                Kokkos::deep_copy(eaux.yb_4d_pert, h_yb_dst);
                Kokkos::deep_copy(eaux.col_loc_w, h_clw);
            }
        }

        // Optional Dual-Res gradient staging buffer (strictly 0 B VRAM when do_dual_res == false!)
        View4D<double> g_dual_f5;
        if (do_dual_res) {
            g_dual_f5 = View4D<double>("var3d.g_dual_f5", 5, nz, ny_s, nx_s);
        }

        const VarBCState vbc_bg = vbc_ref;
        VarBCState vbc_cur = vbc_bg;
        det3dvar::VarBCOp vbc_op{};
        View1D<double> d_vbc_bg, d_vbc_cur;
        if (do_varbc && (n_abi > 0 || n_mw > 0)) {
            vbc_op.active = true;
            vbc_op.d_pt_y = View1D<double>("var3d.vbc_pty", det3dvar::VarBCOp::kSize);
            vbc_op.d_db   = View1D<double>("var3d.vbc_db", det3dvar::VarBCOp::kSize);
            d_vbc_bg      = View1D<double>("var3d.vbc_bg", det3dvar::VarBCOp::kSize);
            d_vbc_cur     = View1D<double>("var3d.vbc_cur", det3dvar::VarBCOp::kSize);
            auto h_vb = Kokkos::create_mirror_view(d_vbc_bg);
            const double cyc_vbc_scale = (has_fgat_traj && cfg.varbc_cycle_std_scale > 0.0)
                                             ? cfg.varbc_cycle_std_scale
                                             : 1.0;
            for (int c = 0; c < VarBCState::kNumChannels; ++c) {
                for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
                    vbc_op.bg_std[c * 4 + p] = std::max(0.0, vbc_bg.bg_std[c][p]) * cyc_vbc_scale;
                    h_vb(c * 4 + p) = vbc_bg.beta[c][p];
                }
            }
            for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
                for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
                    vbc_op.bg_std[16 + c * 4 + p] = std::max(0.0, vbc_bg.mw_bg_std[c][p]) * cyc_vbc_scale;
                    h_vb(16 + c * 4 + p) = vbc_bg.mw_beta[c][p];
                }
            }
            Kokkos::deep_copy(d_vbc_bg, h_vb);
            Kokkos::deep_copy(d_vbc_cur, h_vb);
        }

        View1D<det3dvar::VarObsItem> d_obs("var3d.obs", n_obs);
        View1D<da::Observation> d_obs_raw("var3d.obs_raw", n_obs);
        View1D<double> d_inv_sig_base("var3d.isig_base", n_obs);
        View1D<double> d_orig_fgat("var3d.orig_fgat", has_fgat_traj ? n_obs : 1);
        View1D<double> d_orig_end_innov("var3d.orig_end_innov", has_fgat_traj ? n_obs : 1);
        View1D<int> d_abi_acc_idx("var3d.abi_acc", std::max(1, n_abi));
        View1D<int> d_ro_acc_idx("var3d.ro_acc", std::max(1, n_gpsro));
        View1D<int> d_mw_acc_idx("var3d.mw_acc", std::max(1, n_mw));
        {
            auto h_obs = Kokkos::create_mirror_view(d_obs);
            auto h_raw = Kokkos::create_mirror_view(d_obs_raw);
            auto h_isb = Kokkos::create_mirror_view(d_inv_sig_base);
            auto h_fg  = Kokkos::create_mirror_view(d_orig_fgat);
            auto h_ei  = Kokkos::create_mirror_view(d_orig_end_innov);
            for (int m = 0; m < n_obs; ++m) {
                h_obs(m) = obs_used[static_cast<size_t>(m)];
                h_raw(m) = obs_raw_used[static_cast<size_t>(m)];
                h_isb(m) = inv_sig_base_used[static_cast<size_t>(m)];
                if (has_fgat_traj) {
                    h_fg(m) = obs_used[static_cast<size_t>(m)].innov;
                    h_ei(m) = orig_end_innov[static_cast<size_t>(used_orig_idx[static_cast<size_t>(m)])];
                }
            }
            Kokkos::deep_copy(d_obs, h_obs);
            Kokkos::deep_copy(d_obs_raw, h_raw);
            Kokkos::deep_copy(d_inv_sig_base, h_isb);
            if (has_fgat_traj) {
                Kokkos::deep_copy(d_orig_fgat, h_fg);
                Kokkos::deep_copy(d_orig_end_innov, h_ei);
            }
            if (n_abi > 0) {
                auto h_ai = Kokkos::create_mirror_view(d_abi_acc_idx);
                for (int a = 0; a < n_abi; ++a) h_ai(a) = used_abi_acc_idx[static_cast<size_t>(a)];
                Kokkos::deep_copy(d_abi_acc_idx, h_ai);
            }
            if (n_gpsro > 0) {
                auto h_ri = Kokkos::create_mirror_view(d_ro_acc_idx);
                for (int a = 0; a < n_gpsro; ++a) h_ri(a) = used_ro_acc_idx[static_cast<size_t>(a)];
                Kokkos::deep_copy(d_ro_acc_idx, h_ri);
            }
            if (n_mw > 0) {
                auto h_mi = Kokkos::create_mirror_view(d_mw_acc_idx);
                for (int a = 0; a < n_mw; ++a) h_mi(a) = used_mw_acc_idx[static_cast<size_t>(a)];
                Kokkos::deep_copy(d_mw_acc_idx, h_mi);
            }
        }

        // Gratton & Tshimanga (2009) RPCG in 1D obs space wrapped in W5.5 incremental outer loops:
        //   J(v) = 0.5 * ||v||^2 + sum_i rho_c((H(x_b + U v) - y_i) / sigma_{o,i})
        //   Anchored strictly to x_b via shifted RHS d_hat^(k) = d^(k) + H_k dx^(k) + P_k (beta^(k) - beta_b)!
        View1D<double> lam("var3d.lam", n_obs), b_vec("var3d.b", n_obs);
        View1D<double> r("var3d.r", n_obs), rh("var3d.rh", n_obs);
        View1D<double> p("var3d.p", n_obs), ph("var3d.ph", n_obs), z_vec("var3d.z", n_obs);
        View1D<double> y_r("var3d.yr", n_obs), y_acc("var3d.yacc", n_obs), y_part("var3d.ypart", n_obs);
        View1D<double> d_cur("var3d.dcur", n_obs), d_hat("var3d.dhat", n_obs);
        View1D<double> w_cur("var3d.wcur", n_obs), w_prev("var3d.wprev", n_obs);
        Kokkos::deep_copy(lam, 0.0);
        Kokkos::deep_copy(w_prev, 1.0);

        const double fgat_b3d_scale = (has_fgat_traj && cfg.fgat_syn_b_scale > 0.0)
                                          ? cfg.fgat_syn_b_scale
                                          : 1.0;
        const double w_stat         = w_stat_eff * fgat_b3d_scale;
        const double beta_ens_rpcg  = beta_ens_eff * fgat_b3d_scale;
        const double beta_dual_rpcg = beta_dual_eff * fgat_b3d_scale;
        const bool do_stat          = (w_stat > 1.0e-12);
        const det3dvar::VarEnsAux* eaux_ptr = (beta_ens_rpcg > 1.0e-12 && ne_cov >= 2) ? &eaux : nullptr;
        const bool do_ens           = (beta_ens_rpcg > 1.0e-12 && eaux_ptr != nullptr && ve_tmp != nullptr);
        const bool do_ens3d         = (do_ens && !eaux.has_4d);
        const bool do_ens4d         = (do_ens && eaux.has_4d);
        const double fgat_bsfc_scale = (has_fgat_traj && cfg.fgat_sfc_b_scale > 0.0)
                                           ? cfg.fgat_sfc_b_scale
                                           : 1.0;
        const double w_sfc_stat     = do_ens ? w_stat : fgat_bsfc_scale;
        const bool do_sfc_stat      = (w_sfc_stat > 1.0e-12);
        const da::DualResEnVarOp* dual_ptr = (do_dual_res && beta_dual_rpcg > 1.0e-12) ? cfg.dual_res_op : nullptr;
        const double eff_cg_tol     = (has_fgat_traj && cfg.fgat_cg_rel_tol > cfg.cg_rel_tol)
                                          ? cfg.fgat_cg_rel_tol
                                          : cfg.cg_rel_tol;

        det3dvar::VarCtrl w_tmp("var3d.w", nz, ny_s, nx_s, ny, nx);
        det3dvar::VarPhys dx_tmp("var3d.dx", nz, ny_s, nx_s, ny, nx);
        Kokkos::deep_copy(dx_tmp.f3, 0.0);
        Kokkos::deep_copy(dx_tmp.sfc, 0.0);

        // True 4D-DualRes-EnVar coarse obs-space context (0 B VRAM when inactive!)
        det3dvar::DualRes4DRpcgCtx dual4d_ctx{};
        View1D<double> d_dual4d_tau;
        auto populate_dual4d_yb = [&]() {
            if (!dual4d_ctx.active || dual_ptr == nullptr) return;
            const int n_ens_d = dual_ptr->n_ens();
            Kokkos::deep_copy(dx_tmp.sfc, 0.0);
            auto yb4 = dual4d_ctx.yb_4d;
            auto dtau = d_dual4d_tau;
            for (int dm = 0; dm < n_ens_d; ++dm) {
                dual_ptr->prolongate_member_endpoint(dm, /*end_slot=*/false, dx_tmp.f3);
                det3dvar::apply_K_hyd_f5_inplace(aux, dx_tmp.f3);
                det3dvar::apply_H(n_obs, d_obs, aux, dx_tmp, y_part);
                dual_ptr->prolongate_member_endpoint(dm, /*end_slot=*/true, dx_tmp.f3);
                det3dvar::apply_K_hyd_f5_inplace(aux, dx_tmp.f3);
                det3dvar::apply_H(n_obs, d_obs, aux, dx_tmp, y_acc);
                Kokkos::parallel_for("var3d.fill_yb_dual4d", n_obs, KOKKOS_LAMBDA(int i) {
                    if (d_obs(i).type <= 3) {
                        yb4(i, dm) = 0.0;
                    } else {
                        const double tau = dtau(i);
                        yb4(i, dm) = (1.0 - tau) * y_part(i) + tau * y_acc(i);
                    }
                });
            }
            Kokkos::deep_copy(dx_tmp.f3, 0.0);
            Kokkos::deep_copy(dx_tmp.sfc, 0.0);
        };
        if (do_dual_res_4d && dual_ptr != nullptr) {
            const int n_ens_d = dual_ptr->n_ens();
            const int ny_c = dual_ptr->ny_c();
            const int nx_c = dual_ptr->nx_c();
            const double dx_c = (nx * grid.cfg.dx) / static_cast<double>(std::max(1, nx_c));
            const double dy_c = (ny * grid.cfg.dy) / static_cast<double>(std::max(1, ny_c));

            dual4d_ctx.d_meta = View1D<da::DualRes4DObsMeta>("var3d.d4d_meta", n_obs);
            dual4d_ctx.yb_4d  = View2D<double>("var3d.d4d_yb", n_obs, n_ens_d);
            d_dual4d_tau      = View1D<double>("var3d.d4d_tau", n_obs);

            double min_ot = 1.0e30, max_ot = -1.0e30;
            bool any_neg_ot = false;
            for (int m = 0; m < n_obs; ++m) {
                const double ot = static_cast<double>(obs_raw_used[static_cast<size_t>(m)].time_s);
                if (std::isfinite(ot)) {
                    min_ot = std::min(min_ot, ot);
                    max_ot = std::max(max_ot, ot);
                    if (ot < -1.0e-3) any_neg_ot = true;
                }
            }
            const double leg_dur = (cfg.leg_duration_s > 1.0e-6)
                                       ? cfg.leg_duration_s
                                       : ((max_ot > min_ot + 1.0e-6) ? (max_ot - min_ot) : 0.0);

            auto h_meta = Kokkos::create_mirror_view(dual4d_ctx.d_meta);
            auto h_tau  = Kokkos::create_mirror_view(d_dual4d_tau);
            for (int m = 0; m < n_obs; ++m) {
                const auto& ob_it = obs_used[static_cast<size_t>(m)];
                const auto& ob_rw = obs_raw_used[static_cast<size_t>(m)];
                const double ox = static_cast<double>(ob_rw.x_m);
                const double oy = static_cast<double>(ob_rw.y_m);
                const double fic = ox / dx_c - 0.5;
                const double fjc = (ny_c > 1) ? (oy / dy_c - 0.5) : 0.0;
                const int ic0 = std::max(0, std::min(nx_c - 1, static_cast<int>(std::floor(fic))));
                const int ic1 = std::min(nx_c - 1, ic0 + 1);
                const double wxc = std::max(0.0, std::min(1.0, fic - static_cast<double>(ic0)));
                const int jc0 = std::max(0, std::min(ny_c - 1, static_cast<int>(std::floor(fjc))));
                const int jc1 = std::min(ny_c - 1, jc0 + 1);
                const double wyc = (ny_c > 1) ? std::max(0.0, std::min(1.0, fjc - static_cast<double>(jc0))) : 0.0;

                da::DualRes4DObsMeta dm{};
                dm.type = ob_it.type;
                dm.jc0 = jc0; dm.jc1 = jc1; dm.ic0 = ic0; dm.ic1 = ic1;
                dm.k0 = ob_it.k0; dm.k1 = ob_it.k1;
                dm.wxc = wxc; dm.wyc = wyc; dm.wz = ob_it.wz;
                h_meta(m) = dm;

                double tau = 1.0;
                const double ot = static_cast<double>(ob_rw.time_s);
                if (leg_dur > 1.0e-6 && std::isfinite(ot)) {
                    const double t_rel = any_neg_ot ? (ot + leg_dur) : ot;
                    tau = std::max(0.0, std::min(1.0, t_rel / leg_dur));
                }
                h_tau(m) = tau;
            }
            Kokkos::deep_copy(dual4d_ctx.d_meta, h_meta);
            Kokkos::deep_copy(d_dual4d_tau, h_tau);

            if (n_ipw > 0 || n_coljac > 0) {
                View2D<double> w_raw("var3d.d4d_wraw", n_obs, nz);
                Kokkos::deep_copy(w_raw, 0.0);
                auto jpi = aux.abi_j_pi; auto jth = aux.abi_j_th; auto jqv = aux.abi_j_qv;
                auto rdz = aux.rho_dz;
                const bool has_cj = (n_coljac > 0 && jth.extent_int(0) >= n_coljac);
                const bool has_rdz = (rdz.size() > 0);
                const double s_ps = cfg.bg_sigma_ps_pi;
                const double s_th = cfg.bg_sigma_theta_k;
                const double s_qv = cfg.bg_sigma_qv;
                Kokkos::parallel_for("var3d.d4d_wraw_fill", n_obs, KOKKOS_LAMBDA(int m) {
                    const det3dvar::VarObsItem ob = d_obs(m);
                    const auto tp = static_cast<da::ObsType>(ob.type);
                    if (da::is_col_jac_obs(tp) && has_cj && ob.abi_idx >= 0) {
                        const int a = ob.abi_idx;
                        for (int k = 0; k < nz; ++k) {
                            w_raw(m, k) = Kokkos::abs(jpi(a, k)) * s_ps +
                                          Kokkos::abs(jth(a, k)) * s_th +
                                          Kokkos::abs(jqv(a, k)) * s_qv;
                        }
                    } else if (tp == da::ObsType::IPW && has_rdz) {
                        for (int k = 0; k < nz; ++k) {
                            w_raw(m, k) = Kokkos::max(0.0, rdz(k, ob.j0, ob.i0));
                        }
                    }
                });
                dual_ptr->compute_col_loc_weights(w_raw, dual4d_ctx.col_loc_w);
            }
            dual4d_ctx.active = true;
            populate_dual4d_yb();
        }
        const det3dvar::DualRes4DRpcgCtx* dual4d_ptr = dual4d_ctx.active ? &dual4d_ctx : nullptr;

        // Initial prior cost J(0) (exact Huber norm when varqc_huber=true, quadratic when false)
        Kokkos::parallel_reduce("var3d.init_cost", n_obs, KOKKOS_LAMBDA(int m, double& lc) {
            const double dm = d_obs(m).innov;
            d_cur(m) = dm;
            d_hat(m) = dm;
            const double rm = Kokkos::abs(dm * d_inv_sig_base(m));
            if (do_huber) {
                lc += (rm <= c_huber) ? (0.5 * rm * rm) : (c_huber * rm - 0.5 * c_huber * c_huber);
            } else {
                lc += 0.5 * rm * rm;
            }
        }, cost_init);
        cost_after_outer1 = cost_init;
        cost_final = cost_init;

        double v_norm2 = 0.0;
        double g0_norm_ref = 0.0;
        double prev_outer_cost = cost_init;
        const bool vbc_active = vbc_op.active;

        // Exact M(I+M)-reorthogonalized / Spectral Limited-Memory Preconditioned (LMP) RPCG basis:
        //   Maintains orthonormal basis V_bas, Vh_bas = M V_bas, Z_bas = M Vh_bas satisfying
        //   V_bas^T M (I + M) V_bas = I_L, preventing Krylov orthogonality loss / ghost eigenvalues
        //   and enabling 0-MatVec spectral subspace deflation across unchanged-M outer loops while
        //   preserving strict SPD primal cost monotonicity Q(lam_{k+1}) <= Q(lam_k).
        const int max_it_cfg = std::max(1, cfg.max_cg_iters);
        const bool use_lmp   = cfg.enable_rpcg_precond && (n_obs >= 2);
        const int lmp_cap    = use_lmp ? std::min(max_it_cfg, 128) : 0;
        View2D<double> v_bas, vh_bas, z_bas;
        View1D<double> lmp_coeff;
        if (use_lmp) {
            v_bas     = View2D<double>("var3d.lmp_v", lmp_cap, n_obs);
            vh_bas    = View2D<double>("var3d.lmp_vh", lmp_cap, n_obs);
            if (n_outer > 1) {
                z_bas = View2D<double>("var3d.lmp_z", lmp_cap, n_obs);
            }
            lmp_coeff = View1D<double>("var3d.lmp_c", lmp_cap);
        }
        int n_bas = 0;

        using LmpTeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using LmpTeamMember = LmpTeamPolicy::member_type;

        auto lmp_orth_p_ph = [&](int cur_bas) {
            if (!use_lmp || cur_bas <= 0) return;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
            LmpTeamPolicy dot_pol(cur_bas, 256);
#else
            LmpTeamPolicy dot_pol(cur_bas, Kokkos::AUTO);
#endif
            // Two-pass Classical Gram-Schmidt (CGS2) in exact M(I+M)-inner product:
            //   gamma_j = ph^T (v_j + vh_j), p -= sum_j gamma_j v_j, ph -= sum_j gamma_j vh_j
            for (int cgs_pass = 0; cgs_pass < 2; ++cgs_pass) {
                Kokkos::parallel_for(
                    "var3d.lmp_dots", dot_pol,
                    KOKKOS_LAMBDA(const LmpTeamMember& team) {
                        const int j = team.league_rank();
                        const int tsz = team.team_size();
                        double s = 0.0;
                        for (int m = team.team_rank(); m < n_obs; m += tsz) {
                            s += ph(m) * (v_bas(j, m) + vh_bas(j, m));
                        }
                        team.team_reduce(Kokkos::Sum<double>(s));
                        if (team.team_rank() == 0) lmp_coeff(j) = s;
                    });
                Kokkos::parallel_for(
                    "var3d.lmp_axpy", n_obs,
                    KOKKOS_LAMBDA(int m) {
                        double dp = 0.0, dph = 0.0;
                        for (int j = 0; j < cur_bas; ++j) {
                            const double gj = lmp_coeff(j);
                            dp  += gj * v_bas(j, m);
                            dph += gj * vh_bas(j, m);
                        }
                        p(m)  -= dp;
                        ph(m) -= dph;
                    });
            }
        };

        for (int outer = 0; outer < n_outer; ++outer) {
            if (outer > 0) {
                if (!has_fgat_traj) {
                    det3dvar::re_eval_accepted_obs_gpu(grid, ref, state, aux, dx_tmp, d_obs_raw, d_obs, n_obs);
                }
                // P2-DA3: Re-linearize non-FGAT obs (GPSRO/MW) directly and refresh FGAT ABI Jacobians/incremental diff
                if (n_abi > 0) {
                    det3dvar::re_eval_accepted_abi_gpu(grid, ref, state, dx_tmp, d_obs_raw, d_abi_acc_idx, n_abi,
                                                       d_obs, aux.abi_j_pi, aux.abi_j_th, aux.abi_j_qv);
                }
                if (n_gpsro > 0) {
                    det3dvar::re_eval_accepted_gpsro_gpu(grid, ref, state, dx_tmp, d_obs_raw, d_ro_acc_idx, n_gpsro,
                                                         d_obs, aux.abi_j_pi, aux.abi_j_th, aux.abi_j_qv);
                }
                if (n_mw > 0) {
                    det3dvar::re_eval_accepted_mw_gpu(grid, ref, state, dx_tmp, d_obs_raw, d_mw_acc_idx, n_mw,
                                                      d_obs, aux.abi_j_pi, aux.abi_j_th, aux.abi_j_qv);
                }
                if (dual4d_ctx.active && (n_abi > 0 || n_gpsro > 0 || n_mw > 0)) {
                    populate_dual4d_yb();
                }
                if (vbc_active) {
                    auto h_vc = Kokkos::create_mirror_view(d_vbc_cur);
                    for (int c = 0; c < VarBCState::kNumChannels; ++c)
                        for (int q = 0; q < VarBCState::kNumPredictors; ++q)
                            h_vc(c * 4 + q) = vbc_cur.beta[c][q];
                    for (int c = 0; c < VarBCState::kNumMwChannels; ++c)
                        for (int q = 0; q < VarBCState::kNumPredictors; ++q)
                            h_vc(16 + c * 4 + q) = vbc_cur.mw_beta[c][q];
                    Kokkos::deep_copy(d_vbc_cur, h_vc);
                }

                // Compute H_k(dx_tot) on GPU BEFORE RPCG reuses dx_tmp as scratch (0 B extra VarPhys!).
                if (!has_fgat_traj || n_abi > 0 || n_gpsro > 0 || n_mw > 0) {
                    if (do_stat || do_sfc_stat || do_ens3d || do_dual_res) {
                        det3dvar::apply_H(n_obs, d_obs, aux, dx_tmp, y_part);
                    } else {
                        Kokkos::deep_copy(y_part, 0.0);
                    }
                }

                // Exact shifted incremental innovation d_hat^(k) = d^(k) + H_k dx^(k) + P_k (beta^(k) - beta_b)
                double obs_loss_cur = 0.0;
                Kokkos::parallel_reduce("var3d.shift_rhs", n_obs, KOKKOS_LAMBDA(int m, double& lc) {
                    const det3dvar::VarObsItem ob = d_obs(m);
                    const auto tp_m = static_cast<da::ObsType>(ob.type);
                    double b_cur = 0.0, b_bg = 0.0;
                    if (vbc_active) {
                        int base = -1;
                        if (ob.abi_ch >= 0 && ob.abi_ch < 4) {
                            base = ob.abi_ch * 4;
                        } else if (ob.mw_ch >= 0 && ob.mw_ch < 6) {
                            base = 16 + ob.mw_ch * 4;
                        }
                        if (base >= 0) {
                            double db_raw = 0.0;
                            for (int q = 0; q < 4; ++q) {
                                const double bg_q = d_vbc_bg(base + q);
                                b_bg   += bg_q * ob.abi_pred[q];
                                db_raw += (d_vbc_cur(base + q) - bg_q) * ob.abi_pred[q];
                            }
                            b_cur = b_bg + db_raw;
                        }
                    }
                    double dc = 0.0, dh = 0.0;
                    if (has_fgat_traj) {
                        if (da::is_gpsro_obs(tp_m)) {
                            // Non-FGAT GPS-RO: direct nonlinear re-linearization at x_end + dx
                            dc = ob.innov;
                            dh = dc + y_part(m);
                        } else if (da::is_mw_obs(tp_m)) {
                            // Non-FGAT MW_TB: direct nonlinear re-linearization + MW VarBC
                            dc = ob.innov - b_cur;
                            dh = dc + y_part(m) + (b_cur - b_bg);
                        } else if (da::is_abi_obs(tp_m)) {
                            // FGAT ABI: preserve FGAT time-anchor d_orig_fgat via exact incremental difference
                            const double dH_abi_nl = d_orig_end_innov(m) - ob.innov;
                            dc = d_orig_fgat(m) - dH_abi_nl - (b_cur - b_bg);
                            dh = dc + y_part(m) + (b_cur - b_bg);
                        } else {
                            dc = d_orig_fgat(m) - y_acc(m);
                            dh = d_orig_fgat(m);
                        }
                    } else {
                        dc = ob.innov - b_cur;
                        dh = dc + y_part(m) + (b_cur - b_bg);
                    }
                    d_cur(m) = dc;
                    d_hat(m) = dh;
                    const double rm = Kokkos::abs(dc * d_inv_sig_base(m));
                    if (do_huber) {
                        lc += (rm <= c_huber) ? (0.5 * rm * rm) : (c_huber * rm - 0.5 * c_huber * c_huber);
                    } else {
                        lc += 0.5 * rm * rm;
                    }
                }, obs_loss_cur);
                const double nl_cost_prev = 0.5 * v_norm2 + obs_loss_cur;
                if (outer == 1) cost_after_outer1 = nl_cost_prev;
                if (nl_cost_prev > prev_outer_cost + 1.0e-7 * std::max(1.0, prev_outer_cost)) {
                    monotone = false;
                }
                prev_outer_cost = nl_cost_prev;
            }

            // Compute ECMWF-style smooth Huber IRLS weights w_i = min(1.0, c / max(|d_i / sigma_i|, 1e-12))
            // directly from original unweighted d_inv_sig_base (never compounded across outer loops!).
            n_huber_dw = 0;
            double max_w_diff = 0.0;
            Kokkos::parallel_reduce("var3d.huber_irls", n_obs, KOKKOS_LAMBDA(int m, int& ldw, double& lmaxd) {
                const double isb = d_inv_sig_base(m);
                const double rm  = Kokkos::abs(d_cur(m) * isb);
                const double wm  = do_huber ? Kokkos::min(1.0, c_huber / Kokkos::max(rm, 1.0e-12)) : 1.0;
                w_cur(m) = wm;
                if (wm < 1.0 - 1.0e-12) ldw += 1;
                const double wd = Kokkos::abs(wm - w_prev(m));
                if (wd > lmaxd) lmaxd = wd;
                det3dvar::VarObsItem ob = d_obs(m);
                ob.inv_sig = isb * Kokkos::sqrt(wm);
                ob.inv_r   = isb * isb * wm;
                ob.innov   = d_hat(m);
                d_obs(m)   = ob;
            }, Kokkos::Sum<int>(n_huber_dw), Kokkos::Max<double>(max_w_diff));

            // Keep previous outer loop's exact M(I+M)-orthonormal spectral basis ONLY if M is unchanged
            const bool m_unchanged = (outer >= 1 && use_lmp && n_bas > 0 &&
                                      z_bas.size() > 0 &&
                                      max_w_diff <= 1.0e-14 &&
                                      n_abi == 0 && n_gpsro == 0 && n_mw == 0);
            if (!m_unchanged) {
                n_bas = 0;
            }

            double bb = 0.0;
            Kokkos::parallel_reduce("var3d.rpcg_rhs", n_obs, KOKKOS_LAMBDA(int m, double& lbb) {
                const det3dvar::VarObsItem ob = d_obs(m);
                const double b_m = ob.inv_sig * ob.innov;
                b_vec(m) = b_m;
                lbb += b_m * b_m;
            }, bb);
            const double q_zero = 0.5 * bb;
            const double b_norm = std::sqrt(std::max(0.0, bb));
            double cur_primal = q_zero;

            if (outer == 0) {
                Kokkos::deep_copy(lam, 0.0);
                Kokkos::deep_copy(r, b_vec);
            } else {
                // Warm-start dual vector lam from previous outer loop (rescaled by sqrt(w_prev / w_cur) so
                // y_r = R_k^{-1/2} lam matches previous y_r!) with strict Q(lam_0) <= Q(0) safety guard.
                Kokkos::parallel_for("var3d.warm_lam", n_obs, KOKKOS_LAMBDA(int m) {
                    const double ratio = w_prev(m) / Kokkos::max(w_cur(m), 1.0e-12);
                    lam(m) *= Kokkos::sqrt(ratio);
                });
                det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                       dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                       lam, z_vec, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);
                double q_warm = 0.0;
                Kokkos::parallel_reduce("var3d.q_warm", n_obs, KOKKOS_LAMBDA(int m, double& lq) {
                    const double zm = z_vec(m);
                    const double diff = zm - b_vec(m);
                    lq += 0.5 * (lam(m) * zm + diff * diff);
                }, q_warm);
                if (!std::isfinite(q_warm) || q_warm > q_zero) {
                    Kokkos::deep_copy(lam, 0.0);
                    Kokkos::deep_copy(r, b_vec);
                    cur_primal = q_zero;
                } else {
                    Kokkos::parallel_for("var3d.warm_r", n_obs, KOKKOS_LAMBDA(int m) {
                        r(m) = b_vec(m) - lam(m) - z_vec(m);
                    });
                    cur_primal = q_warm;
                }
            }

            if (b_norm > 1.0e-30) {
                det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                       dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                       r, rh, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);

                // Zero-MatVec exact spectral subspace deflation across unchanged-M outer loops
                if (m_unchanged && n_bas > 0) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
                    LmpTeamPolicy defl_pol(n_bas, 256);
#else
                    LmpTeamPolicy defl_pol(n_bas, Kokkos::AUTO);
#endif
                    const int cur_bas = n_bas;
                    Kokkos::parallel_for(
                        "var3d.lmp_defl_dots", defl_pol,
                        KOKKOS_LAMBDA(const LmpTeamMember& team) {
                            const int j = team.league_rank();
                            const int tsz = team.team_size();
                            double s = 0.0;
                            for (int m = team.team_rank(); m < n_obs; m += tsz) {
                                s += v_bas(j, m) * rh(m);
                            }
                            team.team_reduce(Kokkos::Sum<double>(s));
                            if (team.team_rank() == 0) lmp_coeff(j) = s;
                        });
                    double c2_sum = 0.0;
                    Kokkos::parallel_reduce(
                        "var3d.lmp_defl_c2", cur_bas,
                        KOKKOS_LAMBDA(int j, double& acc) {
                            const double cj = lmp_coeff(j);
                            acc += cj * cj;
                        },
                        c2_sum);
                    if (std::isfinite(c2_sum) && c2_sum > 1.0e-30) {
                        Kokkos::parallel_for(
                            "var3d.lmp_defl_apply", n_obs,
                            KOKKOS_LAMBDA(int m) {
                                double dlam = 0.0, dr = 0.0, drh = 0.0;
                                for (int j = 0; j < cur_bas; ++j) {
                                    const double cj = lmp_coeff(j);
                                    const double vj = v_bas(j, m);
                                    const double vhj = vh_bas(j, m);
                                    dlam += cj * vj;
                                    dr   += cj * (vj + vhj);
                                    drh  += cj * (vhj + z_bas(j, m));
                                }
                                lam(m) += dlam;
                                r(m)   -= dr;
                                rh(m)  -= drh;
                            });
                        cur_primal -= 0.5 * c2_sum;
                    }
                }

                Kokkos::deep_copy(p, r);
                Kokkos::deep_copy(ph, rh);
                if (m_unchanged && n_bas > 0) {
                    lmp_orth_p_ph(n_bas);
                }

                double rho = 0.0;
                Kokkos::parallel_reduce("var3d.rpcg_rho0", n_obs, KOKKOS_LAMBDA(int m, double& lr) {
                    lr += r(m) * rh(m);
                }, rho);
                const double g0_norm = std::sqrt(std::max(0.0, rho));
                if (outer == 0) g0_norm_ref = g0_norm;
                const double g_scale = std::max(g0_norm_ref, g0_norm);
                rel_res = (g_scale > 1.0e-30) ? (g0_norm / g_scale) : 0.0;
                const double outer_g_target = (outer >= 1)
                    ? std::max(cfg.cg_rel_tol * g_scale, 0.50 * g0_norm)
                    : (eff_cg_tol * g_scale);
                const bool need_rpcg = (g_scale > 1.0e-30) &&
                                       ((rel_res > eff_cg_tol) || (outer >= 1 && g0_norm > cfg.cg_rel_tol * g_scale));
                if (need_rpcg) {
                    const int max_it = max_it_cfg;
                    bool just_refreshed = false;
                    for (int it = 0; it < max_it; ++it) {
                        double delta = 0.0;
                        double rho_p = 0.0;
                        Kokkos::parallel_reduce(
                            "var3d.rpcg_delta", n_obs,
                            KOKKOS_LAMBDA(int m, double& ld, double& lrp) {
                                ld  += ph(m) * (p(m) + ph(m));
                                lrp += p(m) * rh(m);
                            },
                            delta, rho_p);

                        // Rock-solid SPD safety fallback if reorth direction drifts numerically
                        if ((!std::isfinite(delta) || delta <= 1.0e-30 ||
                             !std::isfinite(rho_p) || rho_p <= 0.0) && !just_refreshed) {
                            det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                                   dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                                   lam, z_vec, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);
                            Kokkos::parallel_for("var3d.rpcg_fb_r", n_obs, KOKKOS_LAMBDA(int m) {
                                r(m) = b_vec(m) - lam(m) - z_vec(m);
                            });
                            det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                                   dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                                   r, rh, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);
                            Kokkos::deep_copy(p, r);
                            Kokkos::deep_copy(ph, rh);
                            n_bas = 0;
                            delta = 0.0;
                            rho_p = 0.0;
                            Kokkos::parallel_reduce(
                                "var3d.rpcg_fb_delta", n_obs,
                                KOKKOS_LAMBDA(int m, double& ld, double& lrp) {
                                    ld  += ph(m) * (p(m) + ph(m));
                                    lrp += p(m) * rh(m);
                                },
                                delta, rho_p);
                            rho = rho_p;
                            just_refreshed = true;
                        }
                        if (!std::isfinite(delta) || delta <= 1.0e-30) break;
                        if (!std::isfinite(rho_p) || rho_p <= 0.0) break;

                        const double alpha = rho_p / delta;
                        if (!std::isfinite(alpha) || alpha <= 0.0) break;
                        just_refreshed = false;

                        det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                               dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                               ph, z_vec, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);

                        if (use_lmp && n_bas < lmp_cap) {
                            const int slot = n_bas;
                            const double inv_sd = 1.0 / std::sqrt(delta);
                            const bool save_z = (z_bas.size() > 0);
                            Kokkos::parallel_for("var3d.lmp_store", n_obs, KOKKOS_LAMBDA(int m) {
                                v_bas(slot, m)  = p(m) * inv_sd;
                                vh_bas(slot, m) = ph(m) * inv_sd;
                                if (save_z) z_bas(slot, m) = z_vec(m) * inv_sd;
                            });
                            ++n_bas;
                        }

                        const double next_primal = cur_primal - 0.5 * alpha * rho_p;
                        if (next_primal > cur_primal + 1.0e-10 * std::max(1.0, q_zero)) monotone = false;
                        cur_primal = next_primal;

                        double rho_new = 0.0;
                        Kokkos::parallel_reduce("var3d.rpcg_upd", n_obs, KOKKOS_LAMBDA(int m, double& lr) {
                            lam(m) += alpha * p(m);
                            const double rm  = r(m)  - alpha * (p(m)  + ph(m));
                            const double rhm = rh(m) - alpha * (ph(m) + z_vec(m));
                            r(m)  = rm;
                            rh(m) = rhm;
                            lr += rm * rhm;
                        }, rho_new);
                        ++iters;

                        const bool need_periodic_refresh = (!use_lmp || n_bas >= lmp_cap) &&
                                                           (((it + 1) % 20 == 0) && it + 1 < max_it);
                        if (!std::isfinite(rho_new) || rho_new <= 0.0 || need_periodic_refresh) {
                            det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                                   dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                                   lam, z_vec, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);
                            Kokkos::parallel_for("var3d.rpcg_re_r", n_obs, KOKKOS_LAMBDA(int m) {
                                r(m) = b_vec(m) - lam(m) - z_vec(m);
                            });
                            det3dvar::apply_M_rpcg(n_obs, d_obs, aux, eaux_ptr, w_stat, w_sfc_stat, beta_ens_rpcg,
                                                   dual_ptr, beta_dual_rpcg, g_dual_f5, vbc_op, grid,
                                                   r, rh, y_r, y_acc, y_part, w_tmp, ve_tmp.get(), dx_tmp, dual4d_ptr);
                            rho_new = 0.0;
                            Kokkos::parallel_reduce("var3d.rpcg_re_rho", n_obs, KOKKOS_LAMBDA(int m, double& lr) {
                                lr += r(m) * rh(m);
                            }, rho_new);
                            just_refreshed = true;
                        }
                        if (!std::isfinite(rho_new) || rho_new <= 0.0) {
                            rel_res = 0.0;
                            break;
                        }
                        const double g_cur = std::sqrt(rho_new);
                        rel_res = g_cur / g_scale;
                        if (rel_res <= eff_cg_tol && g_cur <= outer_g_target) { rho = rho_new; break; }

                        if (use_lmp && n_bas > 0 && n_bas < lmp_cap) {
                            Kokkos::deep_copy(p, r);
                            Kokkos::deep_copy(ph, rh);
                            lmp_orth_p_ph(n_bas);
                        } else {
                            const double beta_cg = rho_new / std::max(1.0e-30, rho);
                            Kokkos::parallel_for("var3d.rpcg_p", n_obs, KOKKOS_LAMBDA(int m) {
                                p(m)  = r(m)  + beta_cg * p(m);
                                ph(m) = rh(m) + beta_cg * ph(m);
                            });
                        }
                        rho = rho_new;
                    }
                }
            }

            // Exact total primal recovery anchored to x_b & beta_bg:
            //   v_s = sqrt(w_stat) U_s^T H_k^T y_r, v_e = sqrt(beta_ens) (H_e U_e)^T y_r,
            //   v_d = sqrt(beta_dual) U_d^T H_k^T y_r, v_beta = B_beta^{1/2} P_k^T y_r
            Kokkos::parallel_for("var3d.rinv_lam", n_obs, KOKKOS_LAMBDA(int m) {
                y_r(m) = d_obs(m).inv_sig * lam(m);
                y_acc(m) = 0.0;
            });

            v_norm2 = 0.0;
            Kokkos::deep_copy(dx_tmp.f3, 0.0);
            Kokkos::deep_copy(dx_tmp.sfc, 0.0);

            const bool do_dual3d_rec = (dual_ptr != nullptr && !dual4d_ctx.active);
            const bool do_dual4d_rec = (dual_ptr != nullptr && dual4d_ctx.active);

            if (do_stat || do_sfc_stat || do_ens3d || do_dual3d_rec) {
                det3dvar::apply_H_adj(n_obs, d_obs, aux, y_r, dx_tmp);
                if (do_dual3d_rec) {
                    Kokkos::deep_copy(g_dual_f5, dx_tmp.f3);
                    det3dvar::apply_K_hyd_f5_adj_inplace(aux, g_dual_f5);
                }
                if (do_ens3d) {
                    det3dvar::apply_U_ens_adj(eaux, grid, dx_tmp, *ve_tmp);
                    v_norm2 += beta_ens_rpcg * det3dvar::dot_ens_ctrl(*ve_tmp, *ve_tmp);
                }
                if (do_stat || do_sfc_stat) {
                    det3dvar::apply_K_bal_adj(aux, dx_tmp, w_tmp);
                    det3dvar::apply_B_half_adj_inplace(aux, grid, w_tmp);
                    v_norm2 += det3dvar::dot_ctrl_weighted(w_tmp, w_tmp, w_stat, w_sfc_stat);
                    det3dvar::apply_B_half_inplace(aux, grid, w_tmp);
                }
            }

            // P2-DA2: Run 3D DualRes FIRST with accumulate=false -> K_hyd -> stash in g_dual_f5 (0 B extra VRAM!)
            // so static B's already-hydrostatic pi is NEVER double-integrated.
            bool dx_has_content = false;
            if (do_dual3d_rec) {
                double vn2_dual = 0.0;
                dual_ptr->apply_B_ens_dual_packed5(g_dual_f5, dx_tmp.f3, beta_dual_rpcg,
                                                   /*accumulate=*/false, &vn2_dual);
                det3dvar::apply_K_hyd_f5_inplace(aux, dx_tmp.f3);
                v_norm2 += beta_dual_rpcg * vn2_dual;
                if (do_stat || do_sfc_stat) {
                    Kokkos::deep_copy(g_dual_f5, dx_tmp.f3);
                } else {
                    Kokkos::deep_copy(dx_tmp.sfc, 0.0);
                    dx_has_content = true;
                }
            }
            if (do_stat || do_sfc_stat) {
                det3dvar::apply_K_bal(aux, w_tmp, dx_tmp);
                if (std::abs(w_stat - 1.0) > 1.0e-12) {
                    auto df3 = dx_tmp.f3;
                    Kokkos::parallel_for("var3d.sc_dx3",
                        make_policy_4d({0, 0, 0, 0}, {5, nz, ny_s, nx_s}),
                        KOKKOS_LAMBDA(int c, int k, int j, int i) { df3(c, k, j, i) *= w_stat; });
                }
                if (std::abs(w_sfc_stat - 1.0) > 1.0e-12) {
                    auto dsfc = dx_tmp.sfc;
                    Kokkos::parallel_for("var3d.sc_dxs",
                        make_policy_3d({0, 0, 0}, {4, ny, nx}),
                        KOKKOS_LAMBDA(int c, int j, int i) { dsfc(c, j, i) *= w_sfc_stat; });
                }
                if (do_dual3d_rec) {
                    auto df3 = dx_tmp.f3;
                    Kokkos::parallel_for("var3d.add_dual_f3",
                        make_policy_4d({0, 0, 0, 0}, {5, nz, ny_s, nx_s}),
                        KOKKOS_LAMBDA(int c, int k, int j, int i) { df3(c, k, j, i) += g_dual_f5(c, k, j, i); });
                }
                dx_has_content = true;
            }
            if (do_ens3d) {
                det3dvar::apply_L_half_inplace(eaux, grid, *ve_tmp);
                det3dvar::apply_U_ens_from_alpha(eaux, *ve_tmp, dx_tmp, beta_ens_rpcg, /*accumulate=*/dx_has_content);
                dx_has_content = true;
            }
            if (dx_has_content) {
                det3dvar::apply_H(n_obs, d_obs, aux, dx_tmp, y_acc);
            }
            if (do_dual4d_rec) {
                // Single hoisted prolongation at primal recovery ONLY -> exact 4D obs-space prediction + t_a state increment
                double vn2_dual4d = 0.0;
                dual_ptr->apply_B_ens_4d_dual(
                    n_obs, dual4d_ctx.d_meta, dual4d_ctx.yb_4d, dual4d_ctx.col_loc_w,
                    y_r, y_part, beta_dual_rpcg, &vn2_dual4d, &g_dual_f5);
                v_norm2 += beta_dual_rpcg * vn2_dual4d;
                Kokkos::parallel_for("var3d.rec_dual4d_y", n_obs, KOKKOS_LAMBDA(int m) {
                    y_acc(m) += y_part(m);
                });
                det3dvar::apply_K_hyd_f5_inplace(aux, g_dual_f5);
                if (dx_has_content) {
                    auto df3 = dx_tmp.f3;
                    Kokkos::parallel_for("var3d.add_dual4d_f3",
                        make_policy_4d({0, 0, 0, 0}, {5, nz, ny_s, nx_s}),
                        KOKKOS_LAMBDA(int c, int k, int j, int i) { df3(c, k, j, i) += g_dual_f5(c, k, j, i); });
                } else {
                    Kokkos::deep_copy(dx_tmp.f3, g_dual_f5);
                    Kokkos::deep_copy(dx_tmp.sfc, 0.0);
                    dx_has_content = true;
                }
            }
            if (do_ens4d) {
                det3dvar::apply_H4D_U_ens_adj(n_obs, d_obs, eaux, grid, y_r, *ve_tmp);
                v_norm2 += beta_ens_rpcg * det3dvar::dot_ens_ctrl(*ve_tmp, *ve_tmp);
                det3dvar::apply_L_half_inplace(eaux, grid, *ve_tmp);
                det3dvar::apply_H4D_from_alpha(n_obs, d_obs, eaux, *ve_tmp, y_part);
                Kokkos::parallel_for("var3d.rec_ens4d_y", n_obs, KOKKOS_LAMBDA(int m) {
                    y_acc(m) += beta_ens_rpcg * y_part(m);
                });
                det3dvar::apply_U_ens_from_alpha(eaux, *ve_tmp, dx_tmp, beta_ens_rpcg, /*accumulate=*/dx_has_content);
            }

            vbc_cur = vbc_bg;
            if (vbc_active) {
                det3dvar::VarBCVec40 vb{}, db{};
                det3dvar::add_varbc_term(n_obs, d_obs, vbc_op, y_r, y_acc, &vb, &db);
                for (int i = 0; i < det3dvar::VarBCOp::kSize; ++i) v_norm2 += vb.v[i] * vb.v[i];
                for (int c = 0; c < VarBCState::kNumChannels; ++c) {
                    for (int q = 0; q < VarBCState::kNumPredictors; ++q) {
                        vbc_cur.beta[c][q] = vbc_bg.beta[c][q] + db.v[c * 4 + q];
                    }
                }
                for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
                    for (int q = 0; q < VarBCState::kNumPredictors; ++q) {
                        vbc_cur.mw_beta[c][q] = vbc_bg.mw_beta[c][q] + db.v[16 + c * 4 + q];
                    }
                }
            }

            double cost_obs_lin = 0.0;
            Kokkos::parallel_reduce("var3d.cost_f", n_obs, KOKKOS_LAMBDA(int m, double& lc) {
                const double res = y_acc(m) - d_obs(m).innov;
                const double rm  = Kokkos::abs(res * d_inv_sig_base(m));
                if (do_huber) {
                    lc += (rm <= c_huber) ? (0.5 * rm * rm) : (c_huber * rm - 0.5 * c_huber * c_huber);
                } else {
                    lc += 0.5 * rm * rm;
                }
            }, cost_obs_lin);
            const double cost_lin = 0.5 * v_norm2 + cost_obs_lin;
            if (outer == 0) cost_after_outer1 = cost_lin;
            cost_final = cost_lin;
            Kokkos::deep_copy(w_prev, w_cur);
            outer_loops_run = outer + 1;
        }

        // Evaluate exact final nonlinear variational cost & Huber down-weight count when n_outer > 1
        if (n_outer > 1 && !has_fgat_traj) {
            det3dvar::re_eval_accepted_obs_gpu(grid, ref, state, aux, dx_tmp, d_obs_raw, d_obs, n_obs);
            if (n_abi > 0) {
                det3dvar::re_eval_accepted_abi_gpu(grid, ref, state, dx_tmp, d_obs_raw, d_abi_acc_idx, n_abi,
                                                   d_obs, aux.abi_j_pi, aux.abi_j_th, aux.abi_j_qv);
            }
            if (n_gpsro > 0) {
                det3dvar::re_eval_accepted_gpsro_gpu(grid, ref, state, dx_tmp, d_obs_raw, d_ro_acc_idx, n_gpsro,
                                                     d_obs, aux.abi_j_pi, aux.abi_j_th, aux.abi_j_qv);
            }
            if (n_mw > 0) {
                det3dvar::re_eval_accepted_mw_gpu(grid, ref, state, dx_tmp, d_obs_raw, d_mw_acc_idx, n_mw,
                                                  d_obs, aux.abi_j_pi, aux.abi_j_th, aux.abi_j_qv);
            }
            if (vbc_active) {
                auto h_vc = Kokkos::create_mirror_view(d_vbc_cur);
                for (int c = 0; c < VarBCState::kNumChannels; ++c)
                    for (int q = 0; q < VarBCState::kNumPredictors; ++q)
                        h_vc(c * 4 + q) = vbc_cur.beta[c][q];
                for (int c = 0; c < VarBCState::kNumMwChannels; ++c)
                    for (int q = 0; q < VarBCState::kNumPredictors; ++q)
                        h_vc(16 + c * 4 + q) = vbc_cur.mw_beta[c][q];
                Kokkos::deep_copy(d_vbc_cur, h_vc);
            }
            double obs_loss_f = 0.0;
            n_huber_dw = 0;
            Kokkos::parallel_reduce("var3d.final_nl_cost", n_obs, KOKKOS_LAMBDA(int m, double& lc, int& ldw) {
                const det3dvar::VarObsItem ob = d_obs(m);
                double b_cur = 0.0;
                if (vbc_active) {
                    int base = -1;
                    if (ob.abi_ch >= 0 && ob.abi_ch < 4) {
                        base = ob.abi_ch * 4;
                    } else if (ob.mw_ch >= 0 && ob.mw_ch < 6) {
                        base = 16 + ob.mw_ch * 4;
                    }
                    if (base >= 0) {
                        double b_bg = 0.0, db_raw = 0.0;
                        for (int q = 0; q < 4; ++q) {
                            const double bg_q = d_vbc_bg(base + q);
                            b_bg   += bg_q * ob.abi_pred[q];
                            db_raw += (d_vbc_cur(base + q) - bg_q) * ob.abi_pred[q];
                        }
                        b_cur = b_bg + db_raw;
                    }
                }
                const double dc = ob.innov - b_cur;
                const double rm = Kokkos::abs(dc * d_inv_sig_base(m));
                if (do_huber) {
                    lc += (rm <= c_huber) ? (0.5 * rm * rm) : (c_huber * rm - 0.5 * c_huber * c_huber);
                    if (rm > c_huber) ldw += 1;
                } else {
                    lc += 0.5 * rm * rm;
                }
            }, obs_loss_f, n_huber_dw);
            cost_final = 0.5 * v_norm2 + obs_loss_f;
            if (cost_final > prev_outer_cost + 1.0e-7 * std::max(1.0, prev_outer_cost)) {
                monotone = false;
            }
        }
        if (cost_final > cost_init + 1.0e-9 * std::max(1.0, cost_init)) monotone = false;
        vbc_ref = vbc_cur;
        dx_final = std::move(dx_tmp);
    }  // aux, w_tmp, eaux, ve_tmp, g_dual_f5, and all RPCG buffers freed BEFORE u_bg0/v_bg0/w_bg0!

    {
        if (do_helm_inc) {
            const int ny_t = grid.cfg.ny_tot();
            const int nx_t = grid.cfg.nx_tot();
            h_u_bg0 = HostView3D<Real>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "var3d.h_u_bg0"), nz_full, ny_t, nx_t + 1);
            h_v_bg0 = HostView3D<Real>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "var3d.h_v_bg0"), nz_full, ny_t + 1, nx_t);
            h_w_bg0 = HostView3D<Real>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "var3d.h_w_bg0"), nz_full + 1, ny_t, nx_t);
            auto su0 = Kokkos::subview(state.u, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto sv0 = Kokkos::subview(state.v, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto sw0 = Kokkos::subview(state.w, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            Kokkos::deep_copy(h_u_bg0, su0);
            Kokkos::deep_copy(h_v_bg0, sv0);
            Kokkos::deep_copy(h_w_bg0, sw0);
            Kokkos::deep_copy(su0, Real(0.0));
            Kokkos::deep_copy(sv0, Real(0.0));
            Kokkos::deep_copy(sw0, Real(0.0));
        }

        const bool taper_syn_wind = (has_sfc || beta_eff < 1.0e-6);
        const bool do_taper_syn_pbl = (has_syn && cfg.taper_syn_pbl);
        if (do_taper_syn_pbl) {
            // Build local coast-isolated T2m/Q2m coverage mask [0, 1] on GPU via exact 2-pass
            // separable Euclidean Distance Transform (0 host copies of land_mask/sfc_obs_cov, <1 ms):
            //   - Over water (LAND < 0.5): sfc_obs_cov = 1.0 (SST anchors the marine surface layer!)
            //   - Over land (LAND >= 0.5): exp(-d_min^2 / (2 L_h^2)) to nearest eligible station within r_cut.
            struct SfcCovPt { int j0, i0, comp; };
            std::vector<SfcCovPt> cov_pts;
            if (n_sfc > 0) {
                cov_pts.reserve(static_cast<size_t>(n_sfc));
                for (size_t m = 0; m < obs_used.size(); ++m) {
                    const int tp_i = obs_used[m].type;
                    if (tp_i == 0 || tp_i == 1) {
                        const int il = (static_cast<double>(obs_raw_used[m].land_mask) >= 0.5) ? 1 : 0;
                        // Water cells already have cov == 1.0; when var_coast_block is enabled,
                        // only land stations (il == 1) can influence land cells.
                        if (!cfg.var_coast_block || il == 1) {
                            cov_pts.push_back(SfcCovPt{obs_used[m].j0, obs_used[m].i0, tp_i});
                        }
                    }
                }
            }
            const int ng_g = grid.cfg.ng;
            auto d_lm = state.sfc.land_mask;
            int has_any_water = 0;
            if (cov_pts.empty()) {
                Kokkos::parallel_reduce(
                    "var3d.sfc_cov_has_water",
                    det3dvar::make_policy_2d(ny, nx),
                    KOKKOS_LAMBDA(int j, int i, int& lmax) {
                        if (static_cast<double>(d_lm(ng_g + j, ng_g + i)) < 0.5) lmax = 1;
                    },
                    Kokkos::Max<int>(has_any_water));
            }
            if (!cov_pts.empty() || has_any_water != 0) {
                aux_meta.sfc_obs_cov = View3D<double>("var3d.sfc_cov", 2, ny, nx);
                auto d_cov = aux_meta.sfc_obs_cov;
                if (cov_pts.empty()) {
                    Kokkos::parallel_for(
                        "var3d.sfc_cov_water_only",
                        det3dvar::make_policy_2d(ny, nx),
                        KOKKOS_LAMBDA(int j, int i) {
                            const double w0 = (static_cast<double>(d_lm(ng_g + j, ng_g + i)) < 0.5) ? 1.0 : 0.0;
                            d_cov(0, j, i) = w0;
                            d_cov(1, j, i) = w0;
                        });
                } else {
                    const double lh_s     = std::max(4000.0, cfg.sfc_horiz_loc_m);
                    const double r_cut    = 2.5 * lh_s;
                    const double r_cut2   = r_cut * r_cut;
                    const double inv_2lh2 = 1.0 / (2.0 * lh_s * lh_s);
                    const double dx_m_g   = grid.cfg.dx;
                    const double dy_m_g   = grid.cfg.dy;
                    const int rx = std::max(1, static_cast<int>(std::ceil(r_cut / std::max(1.0, dx_m_g))));
                    const int ry = std::max(1, static_cast<int>(std::ceil(r_cut / std::max(1.0, dy_m_g))));
                    const int n_pts = static_cast<int>(cov_pts.size());

                    View1D<int> d_pj("var3d.sfc_cov_pj", n_pts);
                    View1D<int> d_pi("var3d.sfc_cov_pi", n_pts);
                    View1D<int> d_pc("var3d.sfc_cov_pc", n_pts);
                    auto h_pj = Kokkos::create_mirror_view(d_pj);
                    auto h_pi = Kokkos::create_mirror_view(d_pi);
                    auto h_pc = Kokkos::create_mirror_view(d_pc);
                    for (int idx = 0; idx < n_pts; ++idx) {
                        h_pj(idx) = cov_pts[static_cast<size_t>(idx)].j0;
                        h_pi(idx) = cov_pts[static_cast<size_t>(idx)].i0;
                        h_pc(idx) = cov_pts[static_cast<size_t>(idx)].comp;
                    }
                    Kokkos::deep_copy(d_pj, h_pj);
                    Kokkos::deep_copy(d_pi, h_pi);
                    Kokkos::deep_copy(d_pc, h_pc);

                    View3D<uint8_t> d_seed("var3d.sfc_cov_seed", 2, ny, nx);
                    Kokkos::deep_copy(d_seed, static_cast<uint8_t>(0));
                    Kokkos::parallel_for(
                        "var3d.sfc_cov_mark", n_pts,
                        KOKKOS_LAMBDA(int idx) {
                            const int j0 = d_pj(idx);
                            const int i0 = d_pi(idx);
                            const int c0 = d_pc(idx);
                            if (c0 >= 0 && c0 < 2 && j0 >= 0 && j0 < ny && i0 >= 0 && i0 < nx) {
                                d_seed(c0, j0, i0) = static_cast<uint8_t>(1);
                            }
                        });

                    // Pass 1 (Y-pass, coalesced along i): exact min dy^2 in each column (c, i)
                    View3D<double> d_dy2("var3d.sfc_cov_dy2", 2, ny, nx);
                    const double inf_d2 = r_cut2 + 1.0;
                    Kokkos::parallel_for(
                        "var3d.sfc_cov_edt_y",
                        Kokkos::RangePolicy<ExecSpace>(0, 2 * nx),
                        KOKKOS_LAMBDA(int tid) {
                            const int c = tid / nx;
                            const int i = tid - c * nx;
                            int last_j = -1;
                            for (int j = 0; j < ny; ++j) {
                                if (d_seed(c, j, i) != 0) last_j = j;
                                if (last_j >= 0 && (j - last_j) <= ry) {
                                    const double dm = static_cast<double>(j - last_j) * dy_m_g;
                                    d_dy2(c, j, i) = dm * dm;
                                } else {
                                    d_dy2(c, j, i) = inf_d2;
                                }
                            }
                            int next_j = -1;
                            for (int j = ny - 1; j >= 0; --j) {
                                if (d_seed(c, j, i) != 0) next_j = j;
                                if (next_j >= 0 && (next_j - j) <= ry) {
                                    const double dm = static_cast<double>(next_j - j) * dy_m_g;
                                    const double d2 = dm * dm;
                                    if (d2 < d_dy2(c, j, i)) d_dy2(c, j, i) = d2;
                                }
                            }
                        });

                    // Pass 2 (X-pass, coalesced along i): exact min_r2 over ip in [i-rx, i+rx] + single exp()
                    Kokkos::parallel_for(
                        "var3d.sfc_cov_edt_x",
                        make_policy_3d({0, 0, 0}, {2, ny, nx}),
                        KOKKOS_LAMBDA(int c, int j, int i) {
                            if (static_cast<double>(d_lm(ng_g + j, ng_g + i)) < 0.5) {
                                d_cov(c, j, i) = 1.0;
                                return;
                            }
                            double min_r2 = inf_d2;
                            const int i_lo = Kokkos::max(0, i - rx);
                            const int i_hi = Kokkos::min(nx - 1, i + rx);
                            for (int ip = i_lo; ip <= i_hi; ++ip) {
                                const double dy2 = d_dy2(c, j, ip);
                                if (dy2 <= r_cut2) {
                                    const double dx_v = static_cast<double>(i - ip) * dx_m_g;
                                    const double r2   = dx_v * dx_v + dy2;
                                    if (r2 < min_r2) min_r2 = r2;
                                }
                            }
                            d_cov(c, j, i) = (min_r2 <= r_cut2) ? Kokkos::exp(-min_r2 * inv_2lh2) : 0.0;
                        });
                }
            }
        }
        det3dvar::apply_3dvar_increments_gpu(grid, ref, aux_meta, dx_final, has_syn, has_sfc, state,
                                             do_helm_inc, taper_syn_wind, cfg.var_coast_block, do_taper_syn_pbl);
        aux_meta.sfc_obs_cov = View3D<double>{};
        aux_meta.lm_syn      = View2D<int>{};
        dx_final = det3dvar::VarPhys{};  // Free dx_final BEFORE Helmholtz projection!
    }

    // Enforce exact discrete vertical hydrostatic balance while preserving Helmholtz Mode-0 column mass
    // (100% survival of Psfc Mode-0 increments without converting PBL thermal/taper mismatches into aloft domes).
    if (helm != nullptr) {
        ffsl::hydrostatic_terrain_rebalance(
            grid, ref, state, true, /*anchor_surface=*/(n_psfc > 0), /*preserve_mode0=*/true);
        if (do_helm_inc) {
            const double dt_proj = (helm->dt > 0.0) ? helm->dt : 60.0;
            Grid grid_m1 = grid;
            grid_m1.cfg.n_ens = 1;
            // Project ONLY the DA wind increment (du, dv, 0) stored in member 0!
            ffsl::sturm_liouville_continuity_project(grid_m1, ref, *helm, state, dt_proj, ext_rhs, ext_dphi);

            const int ne_s = state.n_ens;
            const int ny_t = grid.cfg.ny_tot();
            const int nx_t = grid.cfg.nx_tot();
            auto s_u = state.u;
            auto s_v = state.v;
            auto s_w = state.w;
            {
                View2D<Real> d_slab(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "var3d.u_bg_slab"), ny_t, nx_t + 1);
                for (int k = 0; k < nz_full; ++k) {
                    auto h_k = Kokkos::subview(h_u_bg0, k, Kokkos::ALL, Kokkos::ALL);
                    Kokkos::deep_copy(d_slab, h_k);
                    Kokkos::parallel_for(
                        "var3d.add_proj_u", det3dvar::make_policy_2d(ny_t, nx_t + 1),
                        KOKKOS_LAMBDA(int j, int i) {
                            const Real du = s_u(0, k, j, i);
                            s_u(0, k, j, i) = d_slab(j, i) + du;
                            for (int e = 1; e < ne_s; ++e) s_u(e, k, j, i) += du;
                        });
                }
                Kokkos::fence();
            }
            h_u_bg0 = HostView3D<Real>{};
            {
                View2D<Real> d_slab(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "var3d.v_bg_slab"), ny_t + 1, nx_t);
                for (int k = 0; k < nz_full; ++k) {
                    auto h_k = Kokkos::subview(h_v_bg0, k, Kokkos::ALL, Kokkos::ALL);
                    Kokkos::deep_copy(d_slab, h_k);
                    Kokkos::parallel_for(
                        "var3d.add_proj_v", det3dvar::make_policy_2d(ny_t + 1, nx_t),
                        KOKKOS_LAMBDA(int j, int i) {
                            const Real dv = s_v(0, k, j, i);
                            s_v(0, k, j, i) = d_slab(j, i) + dv;
                            for (int e = 1; e < ne_s; ++e) s_v(e, k, j, i) += dv;
                        });
                }
                Kokkos::fence();
            }
            h_v_bg0 = HostView3D<Real>{};
            {
                View2D<Real> d_slab(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "var3d.w_bg_slab"), ny_t, nx_t);
                for (int k = 0; k < nz_full; ++k) {
                    auto h_k = Kokkos::subview(h_w_bg0, k, Kokkos::ALL, Kokkos::ALL);
                    Kokkos::deep_copy(d_slab, h_k);
                    Kokkos::parallel_for(
                        "var3d.add_proj_w", det3dvar::make_policy_2d(ny_t, nx_t),
                        KOKKOS_LAMBDA(int j, int i) {
                            const Real dw = s_w(0, k, j, i);
                            s_w(0, k, j, i) = d_slab(j, i) + dw;
                            for (int e = 1; e < ne_s; ++e) s_w(e, k, j, i) += dw;
                        });
                }
                Kokkos::parallel_for(
                    "var3d.zero_proj_w_top", det3dvar::make_policy_2d(ny_t, nx_t),
                    KOKKOS_LAMBDA(int j, int i) {
                        for (int e = 0; e < ne_s; ++e) s_w(e, nz_full, j, i) = Real(0.0);
                    });
                Kokkos::fence();
            }
            h_w_bg0 = HostView3D<Real>{};
        }
    } else {
        da::hydrostatic_rebalance(grid, ref, state, /*anchor_surface=*/(n_psfc > 0));
    }

    bc::fill_dynamics_halos(state, grid.cfg);
    bc::fill_moisture_halos(state, grid.cfg);
    Kokkos::fence();

    if (stats_out != nullptr) {
        stats_out->n_obs_used           = n_obs;
        stats_out->n_obs_rejected       = n_rej;
        stats_out->n_psfc_used          = n_psfc;
        stats_out->n_ua_used            = n_ua;
        stats_out->n_sfc_used           = n_sfc;
        stats_out->n_ipw_used           = n_ipw;
        stats_out->n_abi_used           = n_abi;
        stats_out->n_gpsro_used         = n_gpsro;
        stats_out->n_mw_used            = n_mw;
        stats_out->cg_iters             = iters;
        stats_out->cost_initial         = cost_init;
        stats_out->cost_final           = cost_final;
        stats_out->cg_rel_res           = rel_res;
        stats_out->cost_monotone        = monotone;
        stats_out->hybrid_beta_eff      = beta_eff;
        stats_out->used_4d_traj         = has_fgat_traj;
        stats_out->outer_loops_run      = outer_loops_run;
        stats_out->n_huber_downweighted = n_huber_dw;
        stats_out->cost_after_outer1    = cost_after_outer1;
        stats_out->used_dual_res_4d     = do_dual_res_4d;
        for (int c = 0; c < VarBCState::kNumChannels; ++c) {
            stats_out->varbc_bias_const[c] = vbc_ref.beta[c][0];
        }
    }

    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const char* tag_prefix = cfg.pass2_meso_mode
        ? "[MesoPass2-GPU] "
        : (beta_eff > 0.0
               ? (use_4d ? "[4DEnVar-GPU] "
                         : (do_dual_res_4d ? "[4D-DualRes-EnVar-GPU] "
                                           : (do_dual_res ? "[DualRes-EnVar-GPU] " : "[3DEnVar-GPU] ")))
               : "[3DVar-GPU] ");
    std::cout << tag_prefix
              << "Assimilated " << n_obs << " obs (Psfc=" << n_psfc
              << ", UA=" << n_ua << ", Sfc=" << n_sfc << ", IPW=" << n_ipw
              << ", ABI=" << n_abi << ", GPSRO=" << n_gpsro << ", MW=" << n_mw
              << ", QC_rej=" << n_rej
              << ", Huber_dw=" << n_huber_dw
              << ") in " << std::fixed << std::setprecision(2) << elapsed_s
              << " s | beta=" << beta_eff << " | outer=" << outer_loops_run
              << " | RPCG iters=" << iters
              << " (rel_res=" << std::scientific << std::setprecision(2) << rel_res
              << ") | J: " << std::fixed << std::setprecision(2)
              << cost_init << " -> " << cost_final << "\n";
    return n_obs;
}

namespace {

inline bool is_pass2_mesoscale_obs_item(const da::Observation& ob,
                                        const Grid& grid,
                                        const Grid::HostMetricView& h_zw,
                                        double max_z_agl_m) {
    const auto tp = static_cast<da::ObsType>(ob.type);
    if (tp == da::ObsType::T2m || tp == da::ObsType::Q2m ||
        tp == da::ObsType::U10m || tp == da::ObsType::V10m) {
        return true;
    }
    if (tp == da::ObsType::U3D || tp == da::ObsType::V3D ||
        tp == da::ObsType::T3D || tp == da::ObsType::Theta3D ||
        tp == da::ObsType::Qv3D) {
        if (ob.source_class == static_cast<int>(da::ObsSourceClass::GoesAMV)) {
            return false;
        }
        const int nx = grid.cfg.nx, ny = grid.cfg.ny, ng = grid.cfg.ng;
        const int ix = std::max(0, std::min(nx - 1, static_cast<int>(std::floor(static_cast<double>(ob.x_m) / std::max(1.0, grid.cfg.dx)))));
        const int iy = (ny > 1)
                           ? std::max(0, std::min(ny - 1, static_cast<int>(std::floor(static_cast<double>(ob.y_m) / std::max(1.0, grid.cfg.dy)))))
                           : 0;
        const double z_sfc = static_cast<double>(h_zw(0, ng + iy, ng + ix));
        const double z_agl = static_cast<double>(ob.z_m) - z_sfc;
        return std::isfinite(z_agl) && (z_agl <= max_z_agl_m);
    }
    return false;
}

}  // namespace

Balanced3DVarConfig make_pass1_cascade_config(const Balanced3DVarConfig& base_cfg,
                                              const MultiscaleCascadeConfig& mcfg) {
    Balanced3DVarConfig p1 = base_cfg;
    p1.pass2_meso_mode      = false;
    p1.enable_stability_lz  = false;
    p1.cascade_sfc_var_frac = std::max(0.05, std::min(1.0, mcfg.sfc_var_frac_p1));
    p1.cascade_3d_var_frac  = std::max(0.05, std::min(1.0, mcfg.trop3d_var_frac_p1));
    return p1;
}

Balanced3DVarConfig make_pass2_cascade_config(const Balanced3DVarConfig& base_cfg,
                                              const MultiscaleCascadeConfig& mcfg) {
    Balanced3DVarConfig p2 = base_cfg;
    p2.pass2_meso_mode      = true;
    p2.syn_stride_override  = std::max(1, mcfg.pass2_stride);
    p2.nz_active            = std::max(1, mcfg.pass2_nz_active);
    p2.enable_stability_lz  = true;
    p2.bg_sigma_ps_pi       = 0.0;
    p2.geo_balance_w        = 0.0;
    p2.dual_res_op          = nullptr;
    p2.dual_res_beta        = 0.0;
    p2.enable_dual_res_4d   = false;
    p2.hybrid_beta          = 0.0;
    p2.enable_varbc         = false;
    p2.enable_mw_tb         = false;
    p2.sfc_corr_radius_m    = mcfg.pass2_sfc_corr_rad_m;
    p2.ua_corr_radius_m     = mcfg.pass2_ua_corr_rad_m;
    p2.sfc_horiz_loc_m      = mcfg.pass2_sfc_horiz_loc_m;
    p2.var_topo_scale_m     = mcfg.pass2_elev_barrier_m;
    p2.sfc_elev_bar_m       = mcfg.pass2_elev_barrier_m;
    p2.syn_horiz_loc_m      = mcfg.pass2_syn_horiz_loc_m;
    p2.var_coast_block      = true;
    p2.var_outer_loops      = std::max(1, mcfg.pass2_outer_loops);
    p2.cg_rel_tol           = mcfg.pass2_cg_rel_tol;
    p2.fgat_cg_rel_tol      = std::max(p2.fgat_cg_rel_tol, mcfg.pass2_cg_rel_tol);
    p2.max_cg_iters         = std::max(1, mcfg.pass2_max_cg_iters);
    p2.cascade_sfc_var_frac = std::max(0.05, std::min(1.0, mcfg.sfc_var_frac_p2));
    p2.cascade_3d_var_frac  = std::max(0.05, std::min(1.0, mcfg.trop3d_var_frac_p2));
    p2.sfc_var_cache        = nullptr; // Caller binds Pass-2 StaticSfcVarCache
    return p2;
}

std::vector<da::Observation> prepare_pass1_variance_split_obs(
    const Grid& grid,
    const ReferenceState& ref,
    const State& state,
    const std::vector<da::Observation>& obs,
    const Balanced3DVarConfig& base_cfg,
    const MultiscaleCascadeConfig& mcfg,
    bool is_fgat) {

    std::vector<da::Observation> out = obs;
    if (out.empty()) return out;

    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    auto h_zw  = grid.host_z_w();
    auto h_zs  = grid.host_z_s();
    auto h_thb = ref.host_theta_bar();
    auto h_pib = ref.host_pi_bar();

    // Compute exact spatially varying Q2m prior scale & vertical qv_z_scale matching build_var_aux
    View2D<double> d_q2s;
    det3dvar::compute_q2m_prior_scale_gpu(grid, ref, state, base_cfg.bg_sigma_q2m, d_q2s);
    auto h_q2s = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_q2s);

    std::vector<double> qv_z_sc(static_cast<size_t>(nz), 1.0);
    {
        const int jc = ng + ny / 2, ic = ng + nx / 2;
        const double cp_rd_q = double(phys::cp) / double(phys::Rd);
        const double p0_q = double(phys::p0);
        auto ref_qsat = [&](int k) {
            const double pi_k = std::max(0.05, static_cast<double>(h_pib(k, jc, ic)));
            const double T_k  = std::max(180.0, static_cast<double>(h_thb(k, jc, ic)) * pi_k);
            const double p_k  = p0_q * std::pow(pi_k, cp_rd_q);
            const double es   = 610.94 * std::exp(17.625 * (T_k - 273.15) / std::max(30.0, T_k - 30.11));
            return std::max(1.0e-6, 0.622 * es / std::max(100.0, p_k - es));
        };
        const double qs0 = ref_qsat(0);
        double prev_qz = 1.0;
        for (int k = 0; k < nz; ++k) {
            const double capped = std::min(prev_qz, std::min(1.0, ref_qsat(k) / std::max(1.0e-6, qs0)));
            qv_z_sc[static_cast<size_t>(k)] = std::max(0.003, capped);
            prev_qz = capped;
        }
    }

    const double fgat_sfc_b = (is_fgat && base_cfg.fgat_sfc_b_scale > 0.0) ? base_cfg.fgat_sfc_b_scale : 1.0;
    const double fgat_3d_b  = (is_fgat && base_cfg.fgat_syn_b_scale > 0.0) ? base_cfg.fgat_syn_b_scale : 1.0;
    const double f2_sfc     = std::max(0.0, mcfg.sfc_var_frac_p2) * fgat_sfc_b;
    const double f2_3d      = std::max(0.0, mcfg.trop3d_var_frac_p2) * fgat_3d_b;

    for (auto& ob : out) {
        if (!is_pass2_mesoscale_obs_item(ob, grid, h_zw, mcfg.pass2_max_z_agl_m)) continue;
        const auto tp = static_cast<da::ObsType>(ob.type);
        const int ix = std::max(0, std::min(nx - 1, static_cast<int>(std::floor(static_cast<double>(ob.x_m) / std::max(1.0, grid.cfg.dx)))));
        const int iy = (ny > 1)
                           ? std::max(0, std::min(ny - 1, static_cast<int>(std::floor(static_cast<double>(ob.y_m) / std::max(1.0, grid.cfg.dy)))))
                           : 0;
        double var_b2 = 0.0;
        if (tp == da::ObsType::T2m) {
            var_b2 = f2_sfc * base_cfg.bg_sigma_t2m_k * base_cfg.bg_sigma_t2m_k;
        } else if (tp == da::ObsType::Q2m) {
            const double sq = base_cfg.bg_sigma_q2m * h_q2s(iy, ix);
            var_b2 = f2_sfc * sq * sq;
        } else if (tp == da::ObsType::U10m || tp == da::ObsType::V10m) {
            var_b2 = f2_sfc * base_cfg.bg_sigma_uv10 * base_cfg.bg_sigma_uv10;
        } else {
            const int gj = ng + iy, gi = ng + ix;
            const double z_msl = static_cast<double>(ob.z_m);
            int k_near = 0;
            for (int k = 0; k < nz - 1; ++k) {
                if (z_msl >= static_cast<double>(h_zs(k, gj, gi))) k_near = k;
            }
            if (tp == da::ObsType::Theta3D) {
                var_b2 = f2_3d * base_cfg.bg_sigma_theta_k * base_cfg.bg_sigma_theta_k;
            } else if (tp == da::ObsType::T3D) {
                const double pi_k = std::max(0.05, static_cast<double>(h_pib(k_near, gj, gi)));
                const double st = base_cfg.bg_sigma_theta_k * pi_k;
                var_b2 = f2_3d * st * st;
            } else if (tp == da::ObsType::Qv3D) {
                const double sq = base_cfg.bg_sigma_qv * qv_z_sc[static_cast<size_t>(k_near)];
                var_b2 = f2_3d * sq * sq;
            } else if (tp == da::ObsType::U3D || tp == da::ObsType::V3D) {
                var_b2 = f2_3d * base_cfg.bg_sigma_uv_unb * base_cfg.bg_sigma_uv_unb;
            }
        }
        if (var_b2 > 0.0) {
            const double sig_o = std::max(1.0e-6, static_cast<double>(ob.error_std));
            ob.error_std = static_cast<Real>(std::sqrt(sig_o * sig_o + var_b2));
        }
    }
    return out;
}

std::vector<da::Observation> filter_pass2_mesoscale_obs(
    const Grid& grid,
    const std::vector<da::Observation>& obs,
    const MultiscaleCascadeConfig& mcfg) {

    std::vector<da::Observation> out;
    if (obs.empty()) return out;
    out.reserve(obs.size());
    auto h_zw = grid.host_z_w();
    for (const auto& ob : obs) {
        if (is_pass2_mesoscale_obs_item(ob, grid, h_zw, mcfg.pass2_max_z_agl_m)) {
            out.push_back(ob);
        }
    }
    return out;
}

da::EnsembleObsTrajectory evaluate_obs_trajectory_snapshot(
    const Grid& grid,
    const ReferenceState& ref,
    const State& state,
    const std::vector<da::Observation>& obs) {

    da::EnsembleObsTrajectory snap(obs, std::max(1, state.n_ens));
    if (snap.n_obs > 0) {
        (void)da::record_obs_slot(grid, ref, state, 0.0, 1.0e12, snap);
    }
    return snap;
}

bool build_pass2_shifted_fgat_trajectory(
    const Grid& grid,
    const da::EnsembleObsTrajectory& traj_p1,
    const da::EnsembleObsTrajectory& eval_before_p1,
    const da::EnsembleObsTrajectory& eval_after_p1,
    da::EnsembleObsTrajectory& traj_p2_out,
    const MultiscaleCascadeConfig& mcfg) {

    traj_p2_out = da::EnsembleObsTrajectory{};
    if (traj_p1.n_obs <= 0 || traj_p1.n_ens <= 0) return false;
    if (eval_before_p1.n_obs != traj_p1.n_obs || eval_after_p1.n_obs != traj_p1.n_obs ||
        eval_before_p1.n_ens != traj_p1.n_ens || eval_after_p1.n_ens != traj_p1.n_ens) {
        return false;
    }

    auto h_zw = grid.host_z_w();
    std::vector<int> keep_idx;
    std::vector<da::Observation> p2_obs;
    keep_idx.reserve(static_cast<size_t>(traj_p1.n_obs));
    p2_obs.reserve(static_cast<size_t>(traj_p1.n_obs));
    for (int m = 0; m < traj_p1.n_obs; ++m) {
        const auto& ob = traj_p1.obs_host[static_cast<size_t>(m)];
        if (is_pass2_mesoscale_obs_item(ob, grid, h_zw, mcfg.pass2_max_z_agl_m)) {
            keep_idx.push_back(m);
            p2_obs.push_back(ob);
        }
    }
    if (p2_obs.empty()) return false;

    const int n_p2 = static_cast<int>(p2_obs.size());
    const int ne   = traj_p1.n_ens;
    traj_p2_out = da::EnsembleObsTrajectory(p2_obs, ne);

    View1D<int> d_keep("var3d.p2_keep", n_p2);
    auto h_keep = Kokkos::create_mirror_view(d_keep);
    for (int i = 0; i < n_p2; ++i) h_keep(i) = keep_idx[static_cast<size_t>(i)];
    Kokkos::deep_copy(d_keep, h_keep);

    auto rec_src = traj_p1.recorded;
    auto yb_src  = traj_p1.yb_vals;
    auto yb_b    = eval_before_p1.yb_vals;
    auto rec_b   = eval_before_p1.recorded;
    auto yb_a    = eval_after_p1.yb_vals;
    auto rec_a   = eval_after_p1.recorded;
    auto rec_dst = traj_p2_out.recorded;
    auto yb_dst  = traj_p2_out.yb_vals;

    Kokkos::parallel_for("var3d.shift_fgat_p2", n_p2, KOKKOS_LAMBDA(int i) {
        const int src = d_keep(i);
        const int r_ok = rec_src(src);
        rec_dst(i) = r_ok;
        const bool shift_ok = (r_ok != 0 && rec_b(src) != 0 && rec_a(src) != 0);
        for (int e = 0; e < ne; ++e) {
            const Real base_v = yb_src(src, e);
            if (shift_ok) {
                const Real dh = yb_a(src, e) - yb_b(src, e);
                yb_dst(i, e) = Kokkos::isfinite(dh) ? (base_v + dh) : base_v;
            } else {
                yb_dst(i, e) = base_v;
            }
        }
    });
    return true;
}

RapidRefreshScale compute_rapid_refresh_scale(const BoostLegConfig& leg) {
    RapidRefreshScale sc{};
    const bool is_rr = leg.rapid_refresh || (leg.duration_min > 0.0 && leg.duration_min <= 35.0);
    sc.is_rapid_refresh = is_rr;
    if (is_rr) {
        const double frac = (leg.duration_min > 0.0)
                                ? std::max(0.1, std::min(1.0, leg.duration_min / 60.0))
                                : 0.5;
        sc.lh_iau_dth_scale   = frac;
        sc.fgat_b_var_scale   = std::sqrt(frac);
        sc.mrms_interm_weight = 0.40;
    }
    return sc;
}

double verify_balanced_3dvar_adjoint(const Grid& grid,
                                     const ReferenceState& ref,
                                     const State& state,
                                     const Balanced3DVarConfig& cfg) {
    det3dvar::VarAux aux;
    det3dvar::build_var_aux(grid, ref, state, cfg, aux);
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s, ny = aux.ny, nx = aux.nx;

    det3dvar::VarCtrl x("adj.x", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarCtrl y("adj.y", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarCtrl bx("adj.bx", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarCtrl bty("adj.bty", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarPhys ux("adj.ux", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarPhys py("adj.py", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarPhys py_work("adj.pyw", nz, ny_s, nx_s, ny, nx);

    auto xf3 = x.f3, yf3 = y.f3, pyf3 = py.f3;
    Kokkos::parallel_for("var3d.adj_f3", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const double p1 = 0.37 * (k + 1) + 0.71 * (j + 1) + 1.13 * (i + 1);
            const double p2 = 0.53 * (k + 1) - 0.89 * (j + 1) + 0.41 * (i + 1);
            for (int c = 0; c < 4; ++c) {
                xf3(c, k, j, i) = Kokkos::sin(p1 * (1.0 + 0.3 * c) + 0.2 * c);
                yf3(c, k, j, i) = Kokkos::cos(p2 * (1.0 + 0.4 * c) - 0.3 * c);
            }
            for (int c = 0; c < 5; ++c)
                pyf3(c, k, j, i) = Kokkos::sin(p2 * (0.9 + 0.3 * c) + 0.25 * c);
        });
    auto xps = x.ps, yps = y.ps;
    Kokkos::parallel_for("var3d.adj_ps", det3dvar::make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            xps(j, i) = Kokkos::sin(0.61 * (j + 1) + 0.97 * (i + 1));
            yps(j, i) = Kokkos::cos(0.83 * (j + 1) - 0.47 * (i + 1));
        });
    auto xs = x.sfc, ys = y.sfc, pys = py.sfc;
    Kokkos::parallel_for("var3d.adj_sfc", det3dvar::make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const double q1 = 0.61 * (j + 1) + 0.97 * (i + 1);
            const double q2 = 0.83 * (j + 1) - 0.47 * (i + 1);
            for (int c = 0; c < 4; ++c) {
                xs(c, j, i)  = Kokkos::cos(q1 * (1.1 + 0.3 * c) + 0.1 * c);
                ys(c, j, i)  = Kokkos::sin(q2 * (1.2 + 0.25 * c) - 0.2 * c);
                pys(c, j, i) = Kokkos::sin(q2 * (1.3 + 0.2 * c) + 0.3 * c);
            }
        });

    // 1. Test <B^{1/2} x, y> == <x, B^{1/2 T} y>
    Kokkos::deep_copy(bx.ps, x.ps);   Kokkos::deep_copy(bx.f3, x.f3);   Kokkos::deep_copy(bx.sfc, x.sfc);
    Kokkos::deep_copy(bty.ps, y.ps);  Kokkos::deep_copy(bty.f3, y.f3);  Kokkos::deep_copy(bty.sfc, y.sfc);
    det3dvar::apply_B_half_inplace(aux, grid, bx);
    det3dvar::apply_B_half_adj_inplace(aux, grid, bty);
    const double lhs_b = det3dvar::dot_ctrl(bx, y);
    const double rhs_b = det3dvar::dot_ctrl(x, bty);
    const double err_b = std::abs(lhs_b - rhs_b) /
                         std::max(1.0e-12, std::sqrt(det3dvar::dot_ctrl(bx, bx) * det3dvar::dot_ctrl(y, y)));

    // 2. Test <K_bal B^{1/2} x, py> == <x, B^{1/2 T} K_bal^T py> (incl. variational sfc coupling!)
    det3dvar::apply_K_bal(aux, bx, ux);
    Kokkos::deep_copy(py_work.f3, py.f3); Kokkos::deep_copy(py_work.sfc, py.sfc);
    det3dvar::apply_K_bal_adj(aux, py_work, bty);
    det3dvar::apply_B_half_adj_inplace(aux, grid, bty);
    const double lhs_u = det3dvar::dot_phys(ux, py);
    const double rhs_u = det3dvar::dot_ctrl(x, bty);
    const double err_u = std::abs(lhs_u - rhs_u) /
                         std::max(1.0e-12, std::sqrt(det3dvar::dot_phys(ux, ux) * det3dvar::dot_phys(py, py)));

    // 3. Test <K_hyd_f5 f5_x, f5_y> == <f5_x, K_hyd_f5^T f5_y> (v5.4.2 Mode-0-orthogonal DualRes hydrostatic op)
    View4D<double> f5_x("var3d.adj_f5x", 5, nz, ny_s, nx_s);
    View4D<double> f5_kx("var3d.adj_f5kx", 5, nz, ny_s, nx_s);
    View4D<double> f5_kty("var3d.adj_f5kty", 5, nz, ny_s, nx_s);
    Kokkos::deep_copy(f5_x, ux.f3);
    Kokkos::deep_copy(f5_kx, f5_x);
    Kokkos::deep_copy(f5_kty, py.f3);
    det3dvar::apply_K_hyd_f5_inplace(aux, f5_kx);
    det3dvar::apply_K_hyd_f5_adj_inplace(aux, f5_kty);
    double lhs_k = 0.0, rhs_k = 0.0, nk1 = 0.0, nk2 = 0.0;
    auto py_f3_k = py.f3;
    Kokkos::parallel_reduce(
        "var3d.adj_khyd_dot", make_policy_4d({0, 0, 0, 0}, {5, nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int c, int k, int j, int i, double& l_acc, double& r_acc, double& n1_acc, double& n2_acc) {
            const double kx = f5_kx(c, k, j, i);
            const double pyv = py_f3_k(c, k, j, i);
            l_acc  += kx * pyv;
            r_acc  += f5_x(c, k, j, i) * f5_kty(c, k, j, i);
            n1_acc += kx * kx;
            n2_acc += pyv * pyv;
        }, lhs_k, rhs_k, nk1, nk2);
    const double err_khyd = std::abs(lhs_k - rhs_k) / std::max(1.0e-12, std::sqrt(nk1 * nk2));

    return std::max(std::max(err_b, err_u), err_khyd);
}

HybridAdjointCheckResult verify_hybrid_envar_and_obs_adjoints(const Grid& grid,
                                                              const ReferenceState& ref,
                                                              const State& state,
                                                              const Balanced3DVarConfig& cfg) {
    HybridAdjointCheckResult res{};
    det3dvar::VarAux aux;
    det3dvar::build_var_aux(grid, ref, state, cfg, aux);
    const int nz = aux.nz, ny_s = aux.ny_s, nx_s = aux.nx_s, ny = aux.ny, nx = aux.nx, ng = aux.ng;
    const int ne = state.n_ens;

    det3dvar::VarCtrl xs_c("hadj.xs", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarCtrl ys_c("hadj.ys", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarCtrl bxs("hadj.bxs", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarCtrl btys("hadj.btys", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarPhys dx_s("hadj.dxs", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarPhys py("hadj.py", nz, ny_s, nx_s, ny, nx);
    det3dvar::VarPhys py_w("hadj.pyw", nz, ny_s, nx_s, ny, nx);

    auto xf3 = xs_c.f3, yf3 = ys_c.f3, pyf3 = py.f3;
    Kokkos::parallel_for("hadj.init3", make_policy_3d({0, 0, 0}, {nz, ny_s, nx_s}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const double p1 = 0.37 * (k + 1) + 0.71 * (j + 1) + 1.13 * (i + 1);
            const double p2 = 0.53 * (k + 1) - 0.89 * (j + 1) + 0.41 * (i + 1);
            for (int c = 0; c < 4; ++c) {
                xf3(c, k, j, i) = Kokkos::sin(p1 * (1.0 + 0.3 * c) + 0.2 * c);
                yf3(c, k, j, i) = Kokkos::cos(p2 * (1.0 + 0.4 * c) - 0.3 * c);
            }
            for (int c = 0; c < 5; ++c)
                pyf3(c, k, j, i) = Kokkos::sin(p2 * (0.9 + 0.3 * c) + 0.25 * c);
        });
    auto xps = xs_c.ps, yps = ys_c.ps;
    Kokkos::parallel_for("hadj.initps", det3dvar::make_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            xps(j, i) = Kokkos::sin(0.61 * (j + 1) + 0.97 * (i + 1));
            yps(j, i) = Kokkos::cos(0.83 * (j + 1) - 0.47 * (i + 1));
        });
    auto xs2 = xs_c.sfc, ys2 = ys_c.sfc, pys2 = py.sfc;
    Kokkos::parallel_for("hadj.initsfc", det3dvar::make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const double q1 = 0.61 * (j + 1) + 0.97 * (i + 1);
            const double q2 = 0.83 * (j + 1) - 0.47 * (i + 1);
            for (int c = 0; c < 4; ++c) {
                xs2(c, j, i)  = Kokkos::cos(q1 * (1.1 + 0.3 * c) + 0.1 * c);
                ys2(c, j, i)  = Kokkos::sin(q2 * (1.2 + 0.25 * c) - 0.2 * c);
                pys2(c, j, i) = Kokkos::sin(q2 * (1.3 + 0.2 * c) + 0.3 * c);
            }
        });

    // 1. Static B^{1/2} and U_s = K_bal B^{1/2}
    Kokkos::deep_copy(bxs.ps, xs_c.ps);   Kokkos::deep_copy(bxs.f3, xs_c.f3);   Kokkos::deep_copy(bxs.sfc, xs_c.sfc);
    Kokkos::deep_copy(btys.ps, ys_c.ps);  Kokkos::deep_copy(btys.f3, ys_c.f3);  Kokkos::deep_copy(btys.sfc, ys_c.sfc);
    det3dvar::apply_B_half_inplace(aux, grid, bxs);
    det3dvar::apply_B_half_adj_inplace(aux, grid, btys);
    res.err_B_half = std::abs(det3dvar::dot_ctrl(bxs, ys_c) - det3dvar::dot_ctrl(xs_c, btys)) /
                     std::max(1.0e-12, std::sqrt(det3dvar::dot_ctrl(bxs, bxs) * det3dvar::dot_ctrl(ys_c, ys_c)));

    det3dvar::apply_K_bal(aux, bxs, dx_s);
    Kokkos::deep_copy(py_w.f3, py.f3); Kokkos::deep_copy(py_w.sfc, py.sfc);
    det3dvar::apply_K_bal_adj(aux, py_w, btys);
    det3dvar::apply_B_half_adj_inplace(aux, grid, btys);
    const double lhs_us = det3dvar::dot_phys(dx_s, py);
    const double rhs_us = det3dvar::dot_ctrl(xs_c, btys);
    res.err_U_static = std::abs(lhs_us - rhs_us) /
                       std::max(1.0e-12, std::sqrt(det3dvar::dot_phys(dx_s, dx_s) * det3dvar::dot_phys(py, py)));

    // 2. Ensemble U_e, Hybrid U_hyb, and exact 0.0 coastal mask isolation in U_e
    if (ne >= 2) {
        det3dvar::VarEnsAux eaux;
        det3dvar::build_ens_aux(grid, state, aux, cfg, eaux);
        det3dvar::VarEnsCtrl ve("hadj.ve", ne, nz, ny_s, nx_s, ny, nx);
        det3dvar::VarEnsCtrl ve_w("hadj.vew", ne, nz, ny_s, nx_s, ny, nx);
        det3dvar::VarEnsCtrl ve_adj("hadj.vea", ne, nz, ny_s, nx_s, ny, nx);
        det3dvar::VarPhys dx_e("hadj.dxe", nz, ny_s, nx_s, ny, nx);

        auto va3 = ve.a3; auto vas = ve.asfc;
        Kokkos::parallel_for("hadj.initve3", make_policy_4d({0, 0, 0, 0}, {ne, nz, ny_s, nx_s}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                va3(e, k, j, i) = Kokkos::sin(0.29 * (e + 1) + 0.43 * (k + 1) + 0.67 * (j + 1) - 0.51 * (i + 1));
            });
        Kokkos::parallel_for("hadj.initves", make_policy_3d({0, 0, 0}, {ne, ny, nx}),
            KOKKOS_LAMBDA(int e, int j, int i) {
                vas(e, j, i) = Kokkos::cos(0.31 * (e + 1) - 0.59 * (j + 1) + 0.73 * (i + 1));
            });

        Kokkos::deep_copy(ve_w.a3, ve.a3);
        Kokkos::deep_copy(ve_w.asfc, ve.asfc);
        det3dvar::apply_L_half_inplace(eaux, grid, ve_w);
        det3dvar::apply_U_ens_from_alpha(eaux, ve_w, dx_e, 1.0, false);
        det3dvar::apply_U_ens_adj(eaux, grid, py, ve_adj);

        const double lhs_ue = det3dvar::dot_phys(dx_e, py);
        const double rhs_ue = det3dvar::dot_ens_ctrl(ve, ve_adj);
        res.err_U_ens = std::abs(lhs_ue - rhs_ue) /
                        std::max(1.0e-12, std::sqrt(det3dvar::dot_phys(dx_e, dx_e) * det3dvar::dot_phys(py, py)));

        // Hybrid U_hyb = [sqrt(1-beta) U_s, sqrt(beta) U_e]
        const double beta = (cfg.hybrid_beta > 0.0 && cfg.hybrid_beta < 1.0) ? cfg.hybrid_beta : 0.65;
        const double ws = std::sqrt(1.0 - beta);
        const double we = std::sqrt(beta);
        const double lhs_hyb = ws * lhs_us + we * lhs_ue;
        const double rhs_hyb = ws * rhs_us + we * rhs_ue;
        const double norm_h  = std::sqrt(std::max(1.0e-24,
            (1.0 - beta) * det3dvar::dot_phys(dx_s, dx_s) + beta * det3dvar::dot_phys(dx_e, dx_e)) *
            det3dvar::dot_phys(py, py));
        res.err_U_hyb = std::abs(lhs_hyb - rhs_hyb) / std::max(1.0e-12, norm_h);

        // Coastal mask isolation check in U_e: impulse strictly on land -> water cells must be exact 0.0!
        Kokkos::deep_copy(py_w.f3, 0.0);
        Kokkos::deep_copy(py_w.sfc, 0.0);
        auto lm = state.sfc.land_mask;
        auto pw_s = py_w.sfc;
        Kokkos::parallel_for("hadj.land_imp", det3dvar::make_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                if (static_cast<double>(lm(ng + j, ng + i)) > 0.5) {
                    pw_s(0, j, i) = 1.0;
                    pw_s(1, j, i) = 0.5;
                }
            });
        det3dvar::apply_U_ens_adj(eaux, grid, py_w, ve_w);
        det3dvar::apply_L_half_inplace(eaux, grid, ve_w);
        det3dvar::apply_U_ens_from_alpha(eaux, ve_w, dx_e, 1.0, false);
        double max_water_leak = 0.0;
        auto dxe_s = dx_e.sfc;
        Kokkos::parallel_reduce("hadj.coast_chk", det3dvar::make_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i, double& lmax) {
                if (static_cast<double>(lm(ng + j, ng + i)) <= 0.5) {
                    for (int c = 0; c < 4; ++c) {
                        const double v = Kokkos::abs(dxe_s(c, j, i));
                        if (v > lmax) lmax = v;
                    }
                }
            }, Kokkos::Max<double>(max_water_leak));
        res.coast_leak_U_e = max_water_leak;
    }

    // 3. Exact discrete adjoint check for H_IPW
    {
        const int n_ipw_t = 4;
        View1D<det3dvar::VarObsItem> d_ipw("hadj.ipw_o", n_ipw_t);
        View1D<double> y_ipw("hadj.ipw_y", n_ipw_t), y_ipw_f("hadj.ipw_yf", n_ipw_t);
        auto h_io = Kokkos::create_mirror_view(d_ipw);
        auto h_iy = Kokkos::create_mirror_view(y_ipw);
        for (int m = 0; m < n_ipw_t; ++m) {
            det3dvar::VarObsItem it{};
            it.type = static_cast<int>(da::ObsType::IPW);
            it.i0 = std::min(nx_s - 1, std::max(0, (nx_s * (m + 1)) / (n_ipw_t + 1)));
            it.i1 = std::min(nx_s - 1, it.i0 + 1);
            it.j0 = std::min(ny_s - 1, std::max(0, (ny_s * (m + 1)) / (n_ipw_t + 1)));
            it.j1 = std::min(ny_s - 1, it.j0 + 1);
            it.wx = 0.35; it.wy = 0.62;
            h_io(m) = it;
            h_iy(m) = std::sin(1.7 * (m + 1));
        }
        Kokkos::deep_copy(d_ipw, h_io);
        Kokkos::deep_copy(y_ipw, h_iy);
        det3dvar::apply_H(n_ipw_t, d_ipw, aux, py, y_ipw_f);
        det3dvar::apply_H_adj(n_ipw_t, d_ipw, aux, y_ipw, py_w);
        double lhs = 0.0;
        Kokkos::parallel_reduce("hadj.ipw_dot", n_ipw_t,
            KOKKOS_LAMBDA(int m, double& s) { s += y_ipw_f(m) * y_ipw(m); }, lhs);
        const double rhs = det3dvar::dot_phys(py, py_w);
        double ny2 = 0.0;
        Kokkos::parallel_reduce("hadj.ipw_ny", n_ipw_t,
            KOKKOS_LAMBDA(int m, double& s) { s += y_ipw(m) * y_ipw(m); }, ny2);
        res.err_H_ipw = std::abs(lhs - rhs) /
                        std::max(1.0e-12, std::sqrt(det3dvar::dot_phys(py, py) * ny2));
    }

    // 4. Exact discrete adjoint & finite-difference TLM check for all 4 GOES ABI channels (WV 6.2/6.9/7.3 + IR 10.3)
    {
        const int n_eff = std::min(nz, abi::kMaxLevels);
        std::vector<double> T_c(static_cast<size_t>(n_eff)), qv_c(static_cast<size_t>(n_eff));
        std::vector<double> qc_c(static_cast<size_t>(n_eff)), qi_c(static_cast<size_t>(n_eff));
        std::vector<double> pf_c(static_cast<size_t>(n_eff)), am_c(static_cast<size_t>(n_eff));
        std::vector<double> dT(static_cast<size_t>(n_eff)), dqv(static_cast<size_t>(n_eff));
        std::vector<double> dqc(static_cast<size_t>(n_eff)), dqi(static_cast<size_t>(n_eff));
        auto h_tb = ref.host_theta_bar(); auto h_pb = ref.host_pi_bar();
        auto h_rb = ref.host_rho_bar();   auto h_dz = grid.host_dz_s();
        const int gj = ng + ny / 2, gi = ng + nx / 2;
        const double cp_rd = double(phys::cp) / double(phys::Rd);
        for (int k = 0; k < n_eff; ++k) {
            const double pk = std::max(0.1, static_cast<double>(h_pb(k, gj, gi)));
            T_c[static_cast<size_t>(k)]  = static_cast<double>(h_tb(k, gj, gi)) * pk;
            pf_c[static_cast<size_t>(k)] = std::pow(pk, cp_rd);
            am_c[static_cast<size_t>(k)] = static_cast<double>(h_rb(k, gj, gi)) * static_cast<double>(h_dz(k, gj, gi));
            qv_c[static_cast<size_t>(k)] = 0.010 * std::pow(pf_c[static_cast<size_t>(k)], 2.2) + 1.0e-5;
            qc_c[static_cast<size_t>(k)] = (k >= 1 && k <= n_eff / 3) ? 1.5e-4 : 1.0e-6;
            qi_c[static_cast<size_t>(k)] = (k >= n_eff / 2 && k < (3 * n_eff) / 4) ? 8.0e-5 : 1.0e-6;
            dT[static_cast<size_t>(k)]   = 0.8 * std::sin(0.5 * (k + 1));
            dqv[static_cast<size_t>(k)]  = 2.0e-4 * std::cos(0.7 * (k + 1));
            dqc[static_cast<size_t>(k)]  = 1.0e-5 * std::sin(0.9 * (k + 1));
            dqi[static_cast<size_t>(k)]  = 8.0e-6 * std::cos(1.1 * (k + 1));
        }
        const double Ts = 290.0, dTs = 0.75, em = 0.96, zen = 32.0;

        double max_fd_err = 0.0;
        double max_adj_err = 0.0;
        for (int ch = 0; ch < abi::kNumChannels; ++ch) {
            abi::ColumnJacobian jac;
            abi::eval_column_bt_and_jacobian(ch, n_eff, T_c.data(), qv_c.data(), qc_c.data(), qi_c.data(),
                                             pf_c.data(), am_c.data(), Ts, em, zen, jac);
            const double tlm = abi::eval_column_tlm(n_eff, jac, dT.data(), dqv.data(), dqc.data(), dqi.data(), dTs);

            // Central finite-difference check across all 5 perturbed fields (T, qv, qc, qi, T_skin)
            const double eps = 1.0e-6;
            std::vector<double> Tp(n_eff), Tm(n_eff), qvp(n_eff), qvm(n_eff), qcp(n_eff), qcm(n_eff), qip(n_eff), qim(n_eff);
            for (int k = 0; k < n_eff; ++k) {
                Tp[k]  = T_c[k]  + eps * dT[k];  Tm[k]  = T_c[k]  - eps * dT[k];
                qvp[k] = qv_c[k] + eps * dqv[k]; qvm[k] = qv_c[k] - eps * dqv[k];
                qcp[k] = qc_c[k] + eps * dqc[k]; qcm[k] = qc_c[k] - eps * dqc[k];
                qip[k] = qi_c[k] + eps * dqi[k]; qim[k] = qi_c[k] - eps * dqi[k];
            }
            const double btp = abi::eval_column_bt(ch, n_eff, Tp.data(), qvp.data(), qcp.data(), qip.data(),
                                                   pf_c.data(), am_c.data(), Ts + eps * dTs, em, zen);
            const double btm = abi::eval_column_bt(ch, n_eff, Tm.data(), qvm.data(), qcm.data(), qim.data(),
                                                   pf_c.data(), am_c.data(), Ts - eps * dTs, em, zen);
            const double fd  = (btp - btm) / (2.0 * eps);
            const double fd_err = std::abs(fd - tlm) / std::max(1.0e-12, std::abs(tlm));
            max_fd_err = std::max(max_fd_err, fd_err);

            // Exact discrete column adjoint inner-product check
            const double y_a = 1.37 - 0.23 * ch;
            std::vector<double> aT(n_eff, 0.0), aqv(n_eff, 0.0), aqc(n_eff, 0.0), aqi(n_eff, 0.0);
            double aTs = 0.0;
            abi::eval_column_adj(n_eff, jac, y_a, aT.data(), aqv.data(), aqc.data(), aqi.data(), aTs);
            const double lhs_c = tlm * y_a;
            double rhs_c = aTs * dTs;
            for (int k = 0; k < n_eff; ++k) {
                rhs_c += aT[k] * dT[k] + aqv[k] * dqv[k] + aqc[k] * dqc[k] + aqi[k] * dqi[k];
            }
            const double adj_err = std::abs(lhs_c - rhs_c) / std::max(1.0e-12, std::abs(lhs_c));
            max_adj_err = std::max(max_adj_err, adj_err);
        }

        // Also test full 3D GPU grid H_BT / H_BT^T operator in det3dvar
        aux.abi_j_pi = View2D<double>("hadj.abijpi", 4, nz);
        aux.abi_j_th = View2D<double>("hadj.abijth", 4, nz);
        aux.abi_j_qv = View2D<double>("hadj.abijqv", 4, nz);
        auto h_jpi = Kokkos::create_mirror_view(aux.abi_j_pi);
        auto h_jth = Kokkos::create_mirror_view(aux.abi_j_th);
        auto h_jqv = Kokkos::create_mirror_view(aux.abi_j_qv);
        View1D<det3dvar::VarObsItem> d_abo("hadj.abo", 4);
        View1D<double> y_ab("hadj.aby", 4), y_abf("hadj.abyf", 4);
        auto h_ao = Kokkos::create_mirror_view(d_abo);
        auto h_ay = Kokkos::create_mirror_view(y_ab);
        for (int ch = 0; ch < 4; ++ch) {
            abi::ColumnJacobian jac;
            abi::eval_column_bt_and_jacobian(ch, n_eff, T_c.data(), qv_c.data(), qc_c.data(), qi_c.data(),
                                             pf_c.data(), am_c.data(), Ts, em, zen, jac);
            for (int k = 0; k < nz; ++k) {
                const double pk = (k < n_eff) ? std::max(0.1, static_cast<double>(h_pb(k, gj, gi))) : 0.1;
                const double thk = (k < n_eff) ? static_cast<double>(h_tb(k, gj, gi)) : 300.0;
                h_jpi(ch, k) = (k < n_eff) ? (jac.dT[k] * thk) : 0.0;
                h_jth(ch, k) = (k < n_eff) ? (jac.dT[k] * pk)  : 0.0;
                h_jqv(ch, k) = (k < n_eff) ? jac.dqv[k]        : 0.0;
            }
            det3dvar::VarObsItem it{};
            it.type = static_cast<int>(da::ObsType::ABI_WV62) + ch;
            it.abi_idx = ch;
            it.abi_ch  = ch;
            it.i0 = std::min(nx_s - 1, nx_s / 2);
            it.i1 = std::min(nx_s - 1, it.i0 + 1);
            it.j0 = std::min(ny_s - 1, ny_s / 2);
            it.j1 = std::min(ny_s - 1, it.j0 + 1);
            it.i_sfc = std::min(nx - 1, nx / 2);
            it.j_sfc = std::min(ny - 1, ny / 2);
            it.wx = 0.41; it.wy = 0.58;
            it.c_tskin = jac.dT_skin * 0.8;
            h_ao(ch) = it;
            h_ay(ch) = std::cos(1.1 * (ch + 1));
        }
        Kokkos::deep_copy(aux.abi_j_pi, h_jpi);
        Kokkos::deep_copy(aux.abi_j_th, h_jth);
        Kokkos::deep_copy(aux.abi_j_qv, h_jqv);
        Kokkos::deep_copy(d_abo, h_ao);
        Kokkos::deep_copy(y_ab, h_ay);
        det3dvar::apply_H(4, d_abo, aux, py, y_abf);
        det3dvar::apply_H_adj(4, d_abo, aux, y_ab, py_w);
        double lhs_g = 0.0, ny2_g = 0.0;
        Kokkos::parallel_reduce("hadj.abi_dot", 4,
            KOKKOS_LAMBDA(int m, double& s) { s += y_abf(m) * y_ab(m); }, lhs_g);
        Kokkos::parallel_reduce("hadj.abi_ny", 4,
            KOKKOS_LAMBDA(int m, double& s) { s += y_ab(m) * y_ab(m); }, ny2_g);
        const double rhs_g = det3dvar::dot_phys(py, py_w);
        const double grid_adj_err = std::abs(lhs_g - rhs_g) /
                                    std::max(1.0e-12, std::sqrt(det3dvar::dot_phys(py, py) * ny2_g));

        res.err_H_bt        = std::max(max_adj_err, grid_adj_err);
        res.err_H_bt_fd_tlm = max_fd_err;
    }

    return res;
}

bool save_varbc_state(const std::string& path, const VarBCState& varbc) {
    if (path.empty()) return false;
    const std::string tmp_path = path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
    if (!ofs.is_open()) return false;

    ofs << std::setprecision(17);
    ofs << "{\n";
    ofs << "  \"format\": \"echo_varbc_v1\",\n";
    ofs << "  \"enabled\": " << (varbc.enabled ? "true" : "false") << ",\n";
    ofs << "  \"num_channels\": " << VarBCState::kNumChannels << ",\n";
    ofs << "  \"num_predictors\": " << VarBCState::kNumPredictors << ",\n";
    ofs << "  \"beta\": [\n";
    for (int c = 0; c < VarBCState::kNumChannels; ++c) {
        ofs << "    [";
        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
            const double v = std::isfinite(varbc.beta[c][p]) ? varbc.beta[c][p] : 0.0;
            ofs << v << ((p + 1 < VarBCState::kNumPredictors) ? ", " : "");
        }
        ofs << "]" << ((c + 1 < VarBCState::kNumChannels) ? ",\n" : "\n");
    }
    ofs << "  ],\n";
    ofs << "  \"bg_std\": [\n";
    for (int c = 0; c < VarBCState::kNumChannels; ++c) {
        ofs << "    [";
        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
            const double v = (std::isfinite(varbc.bg_std[c][p]) && varbc.bg_std[c][p] >= 0.0)
                                 ? varbc.bg_std[c][p] : 0.5;
            ofs << v << ((p + 1 < VarBCState::kNumPredictors) ? ", " : "");
        }
        ofs << "]" << ((c + 1 < VarBCState::kNumChannels) ? ",\n" : "\n");
    }
    ofs << "  ],\n";
    ofs << "  \"num_mw_channels\": " << VarBCState::kNumMwChannels << ",\n";
    ofs << "  \"mw_beta\": [\n";
    for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
        ofs << "    [";
        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
            const double v = std::isfinite(varbc.mw_beta[c][p]) ? varbc.mw_beta[c][p] : 0.0;
            ofs << v << ((p + 1 < VarBCState::kNumPredictors) ? ", " : "");
        }
        ofs << "]" << ((c + 1 < VarBCState::kNumMwChannels) ? ",\n" : "\n");
    }
    ofs << "  ],\n";
    ofs << "  \"mw_bg_std\": [\n";
    for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
        ofs << "    [";
        for (int p = 0; p < VarBCState::kNumPredictors; ++p) {
            const double v = (std::isfinite(varbc.mw_bg_std[c][p]) && varbc.mw_bg_std[c][p] >= 0.0)
                                 ? varbc.mw_bg_std[c][p] : 0.75;
            ofs << v << ((p + 1 < VarBCState::kNumPredictors) ? ", " : "");
        }
        ofs << "]" << ((c + 1 < VarBCState::kNumMwChannels) ? ",\n" : "\n");
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.flush();
    const bool ok_write = ofs.good();
    ofs.close();
    if (!ok_write || !ofs) {
        std::remove(tmp_path.c_str());
        return false;
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

bool load_varbc_state(const std::string& path, VarBCState& varbc) {
    if (path.empty()) return false;
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;

    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();
    if (text.empty()) return false;

    auto skip_ws = [&](size_t& pos) {
        while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
    };
    auto find_key_value = [&](const char* key, size_t& pos_out) -> bool {
        const std::string needle = std::string("\"") + key + "\"";
        const size_t kpos = text.find(needle);
        if (kpos == std::string::npos) return false;
        size_t p = kpos + needle.size();
        skip_ws(p);
        if (p >= text.size() || text[p] != ':') return false;
        ++p;
        skip_ws(p);
        pos_out = p;
        return true;
    };
    auto parse_matrix = [&](const char* key, int n_rows, double* out_flat,
                            bool require_nonneg) -> bool {
        size_t p = 0;
        if (!find_key_value(key, p)) return false;
        if (p >= text.size() || text[p] != '[') return false;
        ++p;
        for (int c = 0; c < n_rows; ++c) {
            skip_ws(p);
            if (p >= text.size() || text[p] != '[') return false;
            ++p;
            for (int k = 0; k < VarBCState::kNumPredictors; ++k) {
                skip_ws(p);
                if (p >= text.size()) return false;
                char* endp = nullptr;
                const double val = std::strtod(text.c_str() + p, &endp);
                if (endp == text.c_str() + p || !std::isfinite(val)) return false;
                if (require_nonneg && val < 0.0) return false;
                out_flat[c * VarBCState::kNumPredictors + k] = val;
                p = static_cast<size_t>(endp - text.c_str());
                skip_ws(p);
                if (k + 1 < VarBCState::kNumPredictors) {
                    if (p >= text.size() || text[p] != ',') return false;
                    ++p;
                }
            }
            skip_ws(p);
            if (p >= text.size() || text[p] != ']') return false;
            ++p;
            skip_ws(p);
            if (c + 1 < n_rows) {
                if (p >= text.size() || text[p] != ',') return false;
                ++p;
            }
        }
        skip_ws(p);
        return (p < text.size() && text[p] == ']');
    };

    VarBCState tmp{};
    tmp.enabled = varbc.enabled;
    size_t pos_en = 0;
    if (find_key_value("enabled", pos_en)) {
        if (text.compare(pos_en, 4, "true") == 0) {
            tmp.enabled = true;
        } else if (text.compare(pos_en, 5, "false") == 0) {
            tmp.enabled = false;
        } else {
            return false;
        }
    }
    if (!parse_matrix("beta", VarBCState::kNumChannels, &tmp.beta[0][0], false)) return false;
    if (!parse_matrix("bg_std", VarBCState::kNumChannels, &tmp.bg_std[0][0], true)) return false;
    // Optional MW VarBC fields (100% backward-compatible with v1 ABI-only JSON sidecars)
    size_t pos_mw = 0;
    if (find_key_value("mw_beta", pos_mw)) {
        if (!parse_matrix("mw_beta", VarBCState::kNumMwChannels, &tmp.mw_beta[0][0], false)) return false;
    }
    if (find_key_value("mw_bg_std", pos_mw)) {
        if (!parse_matrix("mw_bg_std", VarBCState::kNumMwChannels, &tmp.mw_bg_std[0][0], true)) return false;
    }

    varbc = tmp;
    return true;
}

double compute_domain_cloud_fraction(const Grid& grid,
                                     const ReferenceState& ref,
                                     const State& state,
                                     double lwp_iwp_thresh_kgm2) {
    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int n_cols = ny * nx;
    if (nz <= 0 || n_cols <= 0) return 0.0;
    const int ne = std::max(1, std::min(grid.cfg.n_ens, state.n_ens));
    const double inv_ne = 1.0 / static_cast<double>(ne);
    const bool has_2cat = state.has_p3_2cat();

    auto dz_s   = grid.dz_s;
    auto rhobar = ref.rho_bar;
    auto qc     = state.qc;
    auto qi     = state.qi;
    auto qi2    = state.qi2;
    auto qr     = state.qr;
    const double thresh = std::max(0.0, lwp_iwp_thresh_kgm2);

    int n_cloudy = 0;
    Kokkos::parallel_reduce(
        "io.domain_cloud_frac",
        det3dvar::make_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i, int& l_cld) {
            const int gj = ng + j, gi = ng + i;
            double path = 0.0;
            for (int k = 0; k < nz; ++k) {
                double q_e = 0.0;
                for (int e = 0; e < ne; ++e) {
                    q_e += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qc(e, k, gj, gi))));
                    q_e += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi(e, k, gj, gi))));
                    if (has_2cat) {
                        q_e += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qi2(e, k, gj, gi))));
                    }
                    q_e += Kokkos::max(0.0, static_cast<double>(static_cast<float>(qr(e, k, gj, gi))));
                }
                const double am = static_cast<double>(rhobar(k, gj, gi)) * static_cast<double>(dz_s(k, gj, gi));
                path += (q_e * inv_ne) * am;
                if (path >= thresh) {
                    l_cld += 1;
                    return;
                }
            }
        },
        n_cloudy);
    return static_cast<double>(n_cloudy) / static_cast<double>(n_cols);
}

ColdVarBCSpinupDecision configure_cold_varbc_spinup(bool warm_started,
                                                    bool varbc_loaded,
                                                    size_t lidx,
                                                    double leg_duration_min,
                                                    double domain_cloud_frac,
                                                    bool abi_varbc_started,
                                                    bool mw_varbc_started,
                                                    VarBCState& varbc_state,
                                                    Balanced3DVarConfig& vcfg) {
    ColdVarBCSpinupDecision dec{};
    dec.active = (!warm_started && !varbc_loaded && lidx <= 3);
    if (!dec.active) {
        dec.cycle_std_scale = vcfg.varbc_cycle_std_scale;
        return dec;
    }
    dec.defer_abi = (lidx == 0 && leg_duration_min <= 0.0 && domain_cloud_frac < 0.01);
    const bool abi_first = (!abi_varbc_started && !dec.defer_abi);
    const bool mw_first  = (!mw_varbc_started);
    dec.cycle_std_scale = (abi_first || mw_first) ? 1.0 : 0.50;
    vcfg.varbc_cycle_std_scale = dec.cycle_std_scale;
    const double abi_mult = dec.defer_abi ? 0.0 : (abi_first ? 1.0 : (0.50 / dec.cycle_std_scale));
    const double mw_mult  = mw_first ? 1.0 : (0.50 / dec.cycle_std_scale);
    for (int c = 0; c < VarBCState::kNumChannels; ++c) {
        varbc_state.bg_std[c][0] = 3.5 * abi_mult;
        varbc_state.bg_std[c][1] = 1.0 * abi_mult;
        varbc_state.bg_std[c][2] = 1.0 * abi_mult;
        varbc_state.bg_std[c][3] = 1.0 * abi_mult;
    }
    for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
        varbc_state.mw_bg_std[c][0] = 3.5 * mw_mult;
        varbc_state.mw_bg_std[c][1] = 1.0 * mw_mult;
        varbc_state.mw_bg_std[c][2] = 1.0 * mw_mult;
        varbc_state.mw_bg_std[c][3] = 1.0 * mw_mult;
    }
    return dec;
}

void restore_default_varbc_bg_std(VarBCState& varbc_state) {
    for (int c = 0; c < VarBCState::kNumChannels; ++c) {
        varbc_state.bg_std[c][0] = 1.0;
        varbc_state.bg_std[c][1] = 0.5;
        varbc_state.bg_std[c][2] = 0.5;
        varbc_state.bg_std[c][3] = 0.5;
    }
    for (int c = 0; c < VarBCState::kNumMwChannels; ++c) {
        varbc_state.mw_bg_std[c][0] = 1.5;
        varbc_state.mw_bg_std[c][1] = 0.5;
        varbc_state.mw_bg_std[c][2] = 0.5;
        varbc_state.mw_bg_std[c][3] = 0.75;
    }
}

void couple_soil_to_da_increment(const Grid& grid,
                                 const ReferenceState& ref,
                                 const View4D<Real>& dth0_4d,
                                 State& state,
                                 double weight) {
    if (weight <= 0.0) return;
    const int ne = grid.cfg.n_ens;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const Real w_r = static_cast<Real>(weight);

    auto pip   = state.pi_p;
    auto pib   = ref.pi_bar;
    auto land  = state.sfc.land_mask;
    auto swe   = state.sfc.snow_swe;
    auto tsoil  = state.sfc.t_soil;
    auto tskin  = state.sfc.t_skin;
    auto tveg   = state.sfc.t_veg;
    auto tsnow0 = state.sfc.t_snow0;
    auto tsnow1 = state.sfc.t_snow1;

    Kokkos::parallel_for(
        "io.couple_soil_da",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), land(j, i)));
            if (f_land <= Real(0.01)) return;
            const Real pi0 = Kokkos::max(Real(0.2), pib(0, j, i) + pip(e, 0, j, i));
            const Real dT0_tot = Kokkos::max(Real(-8.0), Kokkos::min(Real(8.0), dth0_4d(e, 0, j, i) * pi0));
            const Real dT0 = w_r * dT0_tot;
            if (dT0 == Real(0.0)) return;
            const bool has_snow = (swe(e, j, i) > Real(1.0));
            const Real soil_cap = has_snow ? Real(273.15) : Real(340.0);
            const Real skin_cap = (f_land > Real(0.99)) ? soil_cap : Real(340.0);
            const Real t0_old = tsoil(e, 0, j, i);
            const Real dts_da = Real(0.75) * dT0;
            const Real t0_new = Kokkos::max(Real(200.0), Kokkos::min(soil_cap, t0_old + dts_da));
            const Real t1_new = Kokkos::max(Real(200.0), Kokkos::min(Real(340.0), tsoil(e, 1, j, i) + Real(0.35) * dT0));
            tsoil(e, 0, j, i) = t0_new;
            tsoil(e, 1, j, i) = t1_new;
            tskin(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(skin_cap, tskin(e, j, i) + f_land * dts_da));
            if (has_snow) {
                if (tsnow0(e, j, i) > Real(150.0)) {
                    tsnow0(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(Real(273.15), tsnow0(e, j, i) + dts_da));
                }
                if (tsnow1(e, j, i) > Real(150.0)) {
                    tsnow1(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(Real(273.15), tsnow1(e, j, i) + Real(0.5) * dts_da));
                }
            }
            if (tveg(e, j, i) > Real(150.0)) {
                tveg(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(Real(340.0), tveg(e, j, i) + dts_da));
            }
        });
}

void couple_soil_from_bg_thp0(const Grid& grid,
                              const ReferenceState& ref,
                              const View3D<Real>& bg_thp0,
                              State& state,
                              double weight) {
    if (weight <= 0.0) return;
    const int ne = grid.cfg.n_ens;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const Real w_r = static_cast<Real>(weight);

    auto thp    = state.theta_p;
    auto pip    = state.pi_p;
    auto pib    = ref.pi_bar;
    auto land   = state.sfc.land_mask;
    auto swe    = state.sfc.snow_swe;
    auto tsoil  = state.sfc.t_soil;
    auto tskin  = state.sfc.t_skin;
    auto tveg   = state.sfc.t_veg;
    auto tsnow0 = state.sfc.t_snow0;
    auto tsnow1 = state.sfc.t_snow1;

    Kokkos::parallel_for(
        "io.couple_soil_da_bg0",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), land(j, i)));
            if (f_land <= Real(0.01)) return;
            const Real pi0 = Kokkos::max(Real(0.2), pib(0, j, i) + pip(e, 0, j, i));
            const Real dT0_tot = Kokkos::max(Real(-8.0), Kokkos::min(Real(8.0), (thp(e, 0, j, i) - bg_thp0(e, j, i)) * pi0));
            const Real dT0 = w_r * dT0_tot;
            if (dT0 == Real(0.0)) return;
            const bool has_snow = (swe(e, j, i) > Real(1.0));
            const Real soil_cap = has_snow ? Real(273.15) : Real(340.0);
            const Real skin_cap = (f_land > Real(0.99)) ? soil_cap : Real(340.0);
            const Real t0_old = tsoil(e, 0, j, i);
            const Real dts_da = Real(0.75) * dT0;
            const Real t0_new = Kokkos::max(Real(200.0), Kokkos::min(soil_cap, t0_old + dts_da));
            const Real t1_new = Kokkos::max(Real(200.0), Kokkos::min(Real(340.0), tsoil(e, 1, j, i) + Real(0.35) * dT0));
            tsoil(e, 0, j, i) = t0_new;
            tsoil(e, 1, j, i) = t1_new;
            tskin(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(skin_cap, tskin(e, j, i) + f_land * dts_da));
            if (has_snow) {
                if (tsnow0(e, j, i) > Real(150.0)) {
                    tsnow0(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(Real(273.15), tsnow0(e, j, i) + dts_da));
                }
                if (tsnow1(e, j, i) > Real(150.0)) {
                    tsnow1(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(Real(273.15), tsnow1(e, j, i) + Real(0.5) * dts_da));
                }
            }
            if (tveg(e, j, i) > Real(150.0)) {
                tveg(e, j, i) = Kokkos::max(Real(200.0), Kokkos::min(Real(340.0), tveg(e, j, i) + dts_da));
            }
        });
}

bool load_goes_ir_and_echo_mask(const std::string& path,
                                const Grid& grid,
                                View2D<float>& goes_ir_bt_out,
                                View2D<uint8_t>& radar_echo_mask_out,
                                const std::string& fused_radar_path) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    std::vector<float> lat_vec, lon_vec, goes_rad, dbz_rad;
    int ny_g = 0, nx_g = 0, nz_r = 0, ny_r = 0, nx_r = 0;
    bool has_lat = false, has_lon = false, has_goes = false, has_dbz = false;
    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (!path.empty() && nc_open(path.c_str(), NC_NOWRITE, &ncid) == NC_NOERR) {
            has_lat = read_var_float_opt(ncid, "lat", lat_vec) ||
                      read_var_float_opt(ncid, "latitude", lat_vec);
            has_lon = read_var_float_opt(ncid, "lon", lon_vec) ||
                      read_var_float_opt(ncid, "longitude", lon_vec);
            has_goes = read_var_2d_or_3d_last(ncid, "goes_ir_bt", goes_rad, ny_g, nx_g) ||
                       read_var_2d_or_3d_last(ncid, "ir_bt", goes_rad, ny_g, nx_g);
            has_dbz = read_var_3d_or_4d_last(ncid, "reflectivity", dbz_rad, nz_r, ny_r, nx_r) ||
                      read_var_3d_or_4d_last(ncid, "DBZH", dbz_rad, nz_r, ny_r, nx_r) ||
                      read_var_3d_or_4d_last(ncid, "dbz", dbz_rad, nz_r, ny_r, nx_r);
            nc_close(ncid);
        }
    }

    const int ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const double lx = nx * grid.cfg.dx, ly = ny * grid.cfg.dy;
    const bool primary_ok = has_lat && has_lon && (has_goes || has_dbz);

    // Helper: nearest index in monotone ascending or descending 1D coordinate vector
    auto find_nearest_1d = [](const std::vector<float>& vec, float v, float pad) -> int {
        const int n = static_cast<int>(vec.size());
        if (n < 2) return -1;
        const bool asc = (vec.front() < vec.back());
        const float vmin = asc ? vec.front() : vec.back();
        const float vmax = asc ? vec.back() : vec.front();
        if (v < vmin - pad || v > vmax + pad) return -1;
        int idx = 0;
        if (asc) {
            auto it = std::lower_bound(vec.begin(), vec.end(), v);
            idx = static_cast<int>(it - vec.begin());
            if (idx >= n) idx = n - 1;
            else if (idx > 0 && std::abs(vec[idx - 1] - v) < std::abs(vec[idx] - v)) --idx;
        } else {
            auto it = std::lower_bound(vec.begin(), vec.end(), v, std::greater<float>{});
            idx = static_cast<int>(it - vec.begin());
            if (idx >= n) idx = n - 1;
            else if (idx > 0 && std::abs(vec[idx - 1] - v) < std::abs(vec[idx] - v)) --idx;
        }
        return idx;
    };

    HostView2D<Real> h_lat_grid, h_lon_grid;
    auto ensure_grid_latlon = [&]() {
        if (h_lat_grid.size() == 0) {
            h_lat_grid = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lat);
            h_lon_grid = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
        }
    };

    bool any_echo_loaded = false;
    std::vector<uint8_t> mk_buf(static_cast<size_t>(ny) * static_cast<size_t>(nx), uint8_t(0));

    if (primary_ok) {
        const int ny_src = has_goes ? ny_g : ny_r;
        const int nx_src = has_goes ? nx_g : nx_r;
        const bool is_1d_ll = (lat_vec.size() == static_cast<size_t>(ny_src) &&
                               lon_vec.size() == static_cast<size_t>(nx_src));
        const bool is_2d_ll = (lat_vec.size() == static_cast<size_t>(ny_src) * static_cast<size_t>(nx_src) &&
                               lon_vec.size() == static_cast<size_t>(ny_src) * static_cast<size_t>(nx_src));
        if (is_1d_ll || is_2d_ll) {
            if (has_goes) {
                goes_ir_bt_out = View2D<float>("cloud.goes_bt", ny, nx);
                auto h_bt = Kokkos::create_mirror_view(goes_ir_bt_out);
                Kokkos::deep_copy(h_bt, -9999.0f);
                for (int j = 0; j < ny_g; ++j) {
                    for (int i = 0; i < nx_g; ++i) {
                        const size_t id2 = static_cast<size_t>(j) * nx_g + i;
                        const float bt = goes_rad[id2];
                        if (!std::isfinite(bt) || bt < 150.0f || bt > 340.0f) continue;
                        const double lat = is_2d_ll ? lat_vec[id2] : lat_vec[j];
                        const double lon = is_2d_ll ? lon_vec[id2] : lon_vec[i];
                        double xc = 0.0, yc = 0.0;
                        grid.proj.latlon_to_xy(lat, lon, xc, yc);
                        const int ei = static_cast<int>(std::floor((xc + 0.5 * lx) / grid.cfg.dx));
                        const int ej = static_cast<int>(std::floor((yc + 0.5 * ly) / grid.cfg.dy));
                        if (ei >= 0 && ei < nx && ej >= 0 && ej < ny) h_bt(ej, ei) = bt;
                    }
                }
                // 1D lat/lon inverse gap-fill so LCC projection never leaves checkerboard holes in GOES-IR BT
                if (is_1d_ll && ny_g >= 2 && nx_g >= 2) {
                    ensure_grid_latlon();
                    const float dlat_pad = std::abs(lat_vec[1] - lat_vec[0]) * 1.5f;
                    const float dlon_pad = std::abs(lon_vec[1] - lon_vec[0]) * 1.5f;
                    for (int ej = 0; ej < ny; ++ej) {
                        for (int ei = 0; ei < nx; ++ei) {
                            if (h_bt(ej, ei) > -9000.0f) continue;
                            const int jr = find_nearest_1d(lat_vec, static_cast<float>(h_lat_grid(ej + ng, ei + ng)), dlat_pad);
                            const int ir = find_nearest_1d(lon_vec, static_cast<float>(h_lon_grid(ej + ng, ei + ng)), dlon_pad);
                            if (jr < 0 || ir < 0) continue;
                            const float bt = goes_rad[static_cast<size_t>(jr) * nx_g + ir];
                            if (std::isfinite(bt) && bt >= 150.0f && bt <= 340.0f) h_bt(ej, ei) = bt;
                        }
                    }
                }
                Kokkos::deep_copy(goes_ir_bt_out, h_bt);
            }

            if (has_dbz && nz_r > 0 && ny_r == ny_src && nx_r == nx_src) {
                any_echo_loaded = true;
                std::vector<uint8_t> src_echo(static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r), uint8_t(0));
                for (int j = 0; j < ny_r; ++j) {
                    for (int i = 0; i < nx_r; ++i) {
                        float col_max = -9999.0f;
                        for (int k = 0; k < nz_r; ++k) {
                            const float z = dbz_rad[(static_cast<size_t>(k) * ny_r + j) * nx_r + i];
                            if (std::isfinite(z) && z > col_max && z < 900.0f) col_max = z;
                        }
                        if (col_max < 10.0f) continue;
                        const size_t id2 = static_cast<size_t>(j) * nx_r + i;
                        src_echo[id2] = uint8_t(1);
                        const double lat = is_2d_ll ? lat_vec[id2] : lat_vec[j];
                        const double lon = is_2d_ll ? lon_vec[id2] : lon_vec[i];
                        double xc = 0.0, yc = 0.0;
                        grid.proj.latlon_to_xy(lat, lon, xc, yc);
                        const int ei = static_cast<int>(std::floor((xc + 0.5 * lx) / grid.cfg.dx));
                        const int ej = static_cast<int>(std::floor((yc + 0.5 * ly) / grid.cfg.dy));
                        if (ei >= 0 && ei < nx && ej >= 0 && ej < ny) {
                            mk_buf[static_cast<size_t>(ej) * nx + ei] = uint8_t(1);
                        }
                    }
                }
                // 1D lat/lon inverse gap-fill so CloudDA never punches holes through MRMS storms
                if (is_1d_ll && ny_r >= 2 && nx_r >= 2) {
                    ensure_grid_latlon();
                    const float dlat_pad = std::abs(lat_vec[1] - lat_vec[0]) * 1.5f;
                    const float dlon_pad = std::abs(lon_vec[1] - lon_vec[0]) * 1.5f;
                    for (int ej = 0; ej < ny; ++ej) {
                        for (int ei = 0; ei < nx; ++ei) {
                            const size_t cid = static_cast<size_t>(ej) * nx + ei;
                            if (mk_buf[cid] != 0) continue;
                            const int jr = find_nearest_1d(lat_vec, static_cast<float>(h_lat_grid(ej + ng, ei + ng)), dlat_pad);
                            const int ir = find_nearest_1d(lon_vec, static_cast<float>(h_lon_grid(ej + ng, ei + ng)), dlon_pad);
                            if (jr >= 0 && ir >= 0 && src_echo[static_cast<size_t>(jr) * nx_r + ir] != 0) {
                                mk_buf[cid] = uint8_t(1);
                            }
                        }
                    }
                }
            }
        }
    }

    // Optional union with fused_radar_path (Pass B CMRA / multi-radar analysis) echo mask
    if (!fused_radar_path.empty()) {
        std::vector<float> flat_v, flon_v, fdbz_v;
        int fnz = 0, fny = 0, fnx = 0;
        bool f_ok = false;
        {
            std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
            int ncid = -1;
            if (nc_open(fused_radar_path.c_str(), NC_NOWRITE, &ncid) == NC_NOERR) {
                const bool fl = read_var_float_opt(ncid, "lat", flat_v) ||
                                read_var_float_opt(ncid, "latitude", flat_v);
                const bool fn = read_var_float_opt(ncid, "lon", flon_v) ||
                                read_var_float_opt(ncid, "longitude", flon_v);
                const bool fd = read_var_3d_or_4d_last(ncid, "reflectivity", fdbz_v, fnz, fny, fnx) ||
                                read_var_3d_or_4d_last(ncid, "DBZH", fdbz_v, fnz, fny, fnx) ||
                                read_var_3d_or_4d_last(ncid, "dbz", fdbz_v, fnz, fny, fnx);
                nc_close(ncid);
                f_ok = fl && fn && fd && fnz > 0 && fny > 0 && fnx > 0;
            }
        }
        if (f_ok) {
            const bool f_1d = (flat_v.size() == static_cast<size_t>(fny) &&
                               flon_v.size() == static_cast<size_t>(fnx));
            const bool f_2d = (flat_v.size() == static_cast<size_t>(fny) * static_cast<size_t>(fnx) &&
                               flon_v.size() == static_cast<size_t>(fny) * static_cast<size_t>(fnx));
            if (f_1d || f_2d) {
                any_echo_loaded = true;
                std::vector<uint8_t> f_src(static_cast<size_t>(fny) * static_cast<size_t>(fnx), uint8_t(0));
                for (int j = 0; j < fny; ++j) {
                    for (int i = 0; i < fnx; ++i) {
                        float col_max = -9999.0f;
                        for (int k = 0; k < fnz; ++k) {
                            const float z = fdbz_v[(static_cast<size_t>(k) * fny + j) * fnx + i];
                            if (std::isfinite(z) && z > col_max && z < 900.0f) col_max = z;
                        }
                        if (col_max < 10.0f) continue;
                        const size_t id2 = static_cast<size_t>(j) * fnx + i;
                        f_src[id2] = uint8_t(1);
                        const double lat = f_2d ? flat_v[id2] : flat_v[j];
                        const double lon = f_2d ? flon_v[id2] : flon_v[i];
                        double xc = 0.0, yc = 0.0;
                        grid.proj.latlon_to_xy(lat, lon, xc, yc);
                        const int ei = static_cast<int>(std::floor((xc + 0.5 * lx) / grid.cfg.dx));
                        const int ej = static_cast<int>(std::floor((yc + 0.5 * ly) / grid.cfg.dy));
                        if (ei >= 0 && ei < nx && ej >= 0 && ej < ny) {
                            mk_buf[static_cast<size_t>(ej) * nx + ei] = uint8_t(1);
                        }
                    }
                }
                if (f_1d && fny >= 2 && fnx >= 2) {
                    ensure_grid_latlon();
                    const float dlat_pad = std::abs(flat_v[1] - flat_v[0]) * 1.5f;
                    const float dlon_pad = std::abs(flon_v[1] - flon_v[0]) * 1.5f;
                    for (int ej = 0; ej < ny; ++ej) {
                        for (int ei = 0; ei < nx; ++ei) {
                            const size_t cid = static_cast<size_t>(ej) * nx + ei;
                            if (mk_buf[cid] != 0) continue;
                            const int jr = find_nearest_1d(flat_v, static_cast<float>(h_lat_grid(ej + ng, ei + ng)), dlat_pad);
                            const int ir = find_nearest_1d(flon_v, static_cast<float>(h_lon_grid(ej + ng, ei + ng)), dlon_pad);
                            if (jr >= 0 && ir >= 0 && f_src[static_cast<size_t>(jr) * fnx + ir] != 0) {
                                mk_buf[cid] = uint8_t(1);
                            }
                        }
                    }
                }
            }
        }
    }

    if (any_echo_loaded) {
        radar_echo_mask_out = View2D<uint8_t>("cloud.echo_mask", ny, nx);
        auto h_mk = Kokkos::create_mirror_view(radar_echo_mask_out);
        Kokkos::deep_copy(h_mk, uint8_t(0));
        // 2-cell dilation around every assimilated storm cell so CloudDA never erodes storm edges
        for (int ej = 0; ej < ny; ++ej) {
            for (int ei = 0; ei < nx; ++ei) {
                if (mk_buf[static_cast<size_t>(ej) * nx + ei] == 0) continue;
                const int j0 = std::max(0, ej - 2), j1 = std::min(ny - 1, ej + 2);
                const int i0 = std::max(0, ei - 2), i1 = std::min(nx - 1, ei + 2);
                for (int jj = j0; jj <= j1; ++jj) {
                    for (int ii = i0; ii <= i1; ++ii) {
                        h_mk(jj, ii) = uint8_t(1);
                    }
                }
            }
        }
        Kokkos::deep_copy(radar_echo_mask_out, h_mk);
    }

    return (has_goes || any_echo_loaded);
#else
    (void)path; (void)grid; (void)goes_ir_bt_out; (void)radar_echo_mask_out; (void)fused_radar_path;
    return false;
#endif
}

// ============================================================================
// Backend-Agnostic Fused Multi-Radar CF-1.10 NetCDF-4 Assimilation & Spin-Up
// ============================================================================
bool load_fused_radar_obs(const std::string& path,
                          const Grid& grid,
                          const FusedRadarConfig& rcfg,
                          std::vector<da::Observation>& obs_out) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    std::vector<float> z_vec, lat_vec, lon_vec;
    std::vector<float> u_rad, v_rad, w_rad, sup_rad, dbz_rad;
    int nz_u = 0, ny_u = 0, nx_u = 0;
    int nz_v = 0, ny_v = 0, nx_v = 0;
    int nz_w = 0, ny_w = 0, nx_w = 0;
    int nz_s = 0, ny_s = 0, nx_s = 0;
    int nz_r = 0, ny_r = 0, nx_r = 0;
    bool has_z = false, has_lat = false, has_lon = false;
    bool has_u = false, has_v = false, has_w = false, has_sup = false, has_dbz = false;

    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) {
            std::cerr << "[ECHO IO] Failed to open fused radar file: " << path << "\n";
            return false;
        }

        has_z = read_var_float_opt(ncid, "z", z_vec) ||
                read_var_float_opt(ncid, "altitude", z_vec) ||
                read_var_float_opt(ncid, "height", z_vec);
        has_lat = read_var_float_opt(ncid, "lat", lat_vec) ||
                  read_var_float_opt(ncid, "latitude", lat_vec);
        has_lon = read_var_float_opt(ncid, "lon", lon_vec) ||
                  read_var_float_opt(ncid, "longitude", lon_vec);

        has_u   = read_var_3d_or_4d_last(ncid, "u", u_rad, nz_u, ny_u, nx_u);
        has_v   = read_var_3d_or_4d_last(ncid, "v", v_rad, nz_v, ny_v, nx_v);
        has_w   = read_var_3d_or_4d_last(ncid, "w", w_rad, nz_w, ny_w, nx_w);
        has_sup = read_var_3d_or_4d_last(ncid, "support_class", sup_rad, nz_s, ny_s, nx_s);
        has_dbz = read_var_3d_or_4d_last(ncid, "reflectivity", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "DBZH", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "dbz", dbz_rad, nz_r, ny_r, nx_r);
        nc_close(ncid);
    }

    if (!has_z || !has_lat || !has_lon) {
        std::cerr << "[ECHO IO] Fused radar file missing z/lat/lon coordinates: " << path << "\n";
        return false;
    }

    const int hs = std::max(1, rcfg.horiz_stride);
    const int vs = std::max(1, rcfg.vert_stride);
    const double lx = grid.cfg.nx * grid.cfg.dx;
    const double ly = grid.cfg.ny * grid.cfg.dy;

    auto get_latlon = [&](int ny, int nx, int j, int i, double& lat, double& lon) -> bool {
        const size_t n2_g = static_cast<size_t>(ny) * static_cast<size_t>(nx);
        if (lat_vec.size() == n2_g && lon_vec.size() == n2_g) {
            size_t idx = static_cast<size_t>(j) * static_cast<size_t>(nx) + static_cast<size_t>(i);
            lat = lat_vec[idx];
            lon = lon_vec[idx];
            return true;
        }
        if (lat_vec.size() == static_cast<size_t>(ny) && lon_vec.size() == static_cast<size_t>(nx)) {
            lat = lat_vec[j];
            lon = lon_vec[i];
            return true;
        }
        return false;
    };

    auto pixel_xy = [&](int ny, int nx, int j, int i, double& xm, double& ym, double& lon) -> bool {
        double lat = 0.0;
        if (!get_latlon(ny, nx, j, i, lat, lon)) return false;
        double xc = 0.0, yc = 0.0;
        grid.proj.latlon_to_xy(lat, lon, xc, yc);
        xm = xc + 0.5 * lx;
        ym = yc + 0.5 * ly;
        return (xm >= 0.0 && xm <= lx && ym >= 0.0 && ym <= ly);
    };

    // 1a. Box-averaged 3D fused-radar horizontal wind superobs (RadarU3D, RadarV3D)
    const bool uv_ok = rcfg.assimilate_uv && has_u && has_v &&
                       nz_u > 0 && ny_u > 0 && nx_u > 0 &&
                       nz_u == nz_v && ny_u == ny_v && nx_u == nx_v;
    if (uv_ok) {
        const bool has_sup_uv = (has_sup && nz_s == nz_u && ny_s == ny_u && nx_s == nx_u);
        for (int k = 0; k < nz_u; k += vs) {
            if (static_cast<size_t>(k) >= z_vec.size()) break;
            const double zm = static_cast<double>(z_vec[k]);
            if (zm < 250.0 || zm > grid.cfg.z_top - 1000.0) continue;

            for (int j0 = 0; j0 < ny_u; j0 += hs) {
                const int j1 = std::min(j0 + hs, ny_u);
                for (int i0 = 0; i0 < nx_u; i0 += hs) {
                    const int i1 = std::min(i0 + hs, nx_u);
                    const int min_val = std::max(1, ((j1 - j0) * (i1 - i0) + 3) / 4);
                    int n_val = 0, n_sup2 = 0;
                    double sum_xm = 0.0, sum_ym = 0.0;
                    double u0 = 0.0, v0 = 0.0, sum_du = 0.0, sum_du2 = 0.0, sum_dv = 0.0, sum_dv2 = 0.0;
                    for (int j = j0; j < j1; ++j) {
                        for (int i = i0; i < i1; ++i) {
                            const size_t id = (static_cast<size_t>(k) * ny_u + j) * nx_u + i;
                            const int sup = has_sup_uv ? static_cast<int>(std::lround(sup_rad[id])) : 2;
                            if (sup <= 0 || !is_valid_radar_val(u_rad[id]) || !is_valid_radar_val(v_rad[id])) continue;
                            double xm = 0.0, ym = 0.0, lon = 0.0;
                            if (!pixel_xy(ny_u, nx_u, j, i, xm, ym, lon)) continue;
                            double ug = static_cast<double>(u_rad[id]);
                            double vg = static_cast<double>(v_rad[id]);
                            if (grid.cfg.enable_map_factors) {
                                Real ur = Real(0.0), vr = Real(0.0);
                                grid.proj.earth_to_grid_wind(static_cast<Real>(ug), static_cast<Real>(vg), lon, ur, vr);
                                ug = static_cast<double>(ur);
                                vg = static_cast<double>(vr);
                            }
                            if (n_val == 0) { u0 = ug; v0 = vg; }
                            const double du = ug - u0, dv = vg - v0;
                            sum_du += du; sum_du2 += du * du;
                            sum_dv += dv; sum_dv2 += dv * dv;
                            sum_xm += xm; sum_ym += ym;
                            if (sup >= 2) ++n_sup2;
                            ++n_val;
                        }
                    }
                    if (n_val < min_val) continue;
                    const double inv_n = 1.0 / static_cast<double>(n_val);
                    const double u_bar = u0 + sum_du * inv_n;
                    const double v_bar = v0 + sum_dv * inv_n;
                    const double var_u = (n_val > 1) ? std::max(0.0, (sum_du2 - sum_du * sum_du * inv_n) / (n_val - 1)) : 0.0;
                    const double var_v = (n_val > 1) ? std::max(0.0, (sum_dv2 - sum_dv * sum_dv * inv_n) / (n_val - 1)) : 0.0;
                    const double sig_base = (2 * n_sup2 >= n_val) ? rcfg.sigma_uv_2plus : rcfg.sigma_uv_1dir;
                    const double sig_u = std::sqrt(sig_base * sig_base + var_u);
                    const double sig_v = std::sqrt(sig_base * sig_base + var_v);
                    const Real xm_bar = static_cast<Real>(sum_xm * inv_n);
                    const Real ym_bar = static_cast<Real>(sum_ym * inv_n);
                    obs_out.push_back(da::Observation{xm_bar, ym_bar, static_cast<Real>(zm),
                                                      static_cast<Real>(u_bar), static_cast<Real>(sig_u), Real(1.0),
                                                      static_cast<int>(da::ObsType::RadarU3D)});
                    obs_out.push_back(da::Observation{xm_bar, ym_bar, static_cast<Real>(zm),
                                                      static_cast<Real>(v_bar), static_cast<Real>(sig_v), Real(1.0),
                                                      static_cast<int>(da::ObsType::RadarV3D)});
                }
            }
        }
    }

    // 1b. Box-averaged 3D fused-radar vertical velocity superobs (W3D)
    if (rcfg.assimilate_w && has_w && nz_w > 0 && ny_w > 0 && nx_w > 0) {
        const bool has_sup_w = (has_sup && nz_s == nz_w && ny_s == ny_w && nx_s == nx_w);
        for (int k = 0; k < nz_w; k += vs) {
            if (static_cast<size_t>(k) >= z_vec.size()) break;
            const double zm = static_cast<double>(z_vec[k]);
            if (zm < 250.0 || zm > grid.cfg.z_top - 1000.0) continue;

            for (int j0 = 0; j0 < ny_w; j0 += hs) {
                const int j1 = std::min(j0 + hs, ny_w);
                for (int i0 = 0; i0 < nx_w; i0 += hs) {
                    const int i1 = std::min(i0 + hs, nx_w);
                    const int min_val = std::max(1, ((j1 - j0) * (i1 - i0) + 3) / 4);
                    int n_val = 0, n_sup2 = 0;
                    double sum_xm = 0.0, sum_ym = 0.0, w0 = 0.0, sum_dw = 0.0, sum_dw2 = 0.0;
                    for (int j = j0; j < j1; ++j) {
                        for (int i = i0; i < i1; ++i) {
                            const size_t id = (static_cast<size_t>(k) * ny_w + j) * nx_w + i;
                            const int sup = has_sup_w ? static_cast<int>(std::lround(sup_rad[id])) : 2;
                            if (sup <= 0 || !is_valid_radar_val(w_rad[id])) continue;
                            double xm = 0.0, ym = 0.0, lon = 0.0;
                            if (!pixel_xy(ny_w, nx_w, j, i, xm, ym, lon)) continue;
                            const double wg = static_cast<double>(w_rad[id]);
                            if (n_val == 0) w0 = wg;
                            const double dw = wg - w0;
                            sum_dw += dw; sum_dw2 += dw * dw;
                            sum_xm += xm; sum_ym += ym;
                            if (sup >= 2) ++n_sup2;
                            ++n_val;
                        }
                    }
                    if (n_val < min_val) continue;
                    const double inv_n = 1.0 / static_cast<double>(n_val);
                    const double w_bar = w0 + sum_dw * inv_n;
                    const double var_w = (n_val > 1) ? std::max(0.0, (sum_dw2 - sum_dw * sum_dw * inv_n) / (n_val - 1)) : 0.0;
                    const double sig_base = (2 * n_sup2 >= n_val) ? rcfg.sigma_w_2plus : rcfg.sigma_w_1dir;
                    const double sig_w = std::sqrt(sig_base * sig_base + var_w);
                    obs_out.push_back(da::Observation{static_cast<Real>(sum_xm * inv_n), static_cast<Real>(sum_ym * inv_n),
                                                      static_cast<Real>(zm), static_cast<Real>(w_bar),
                                                      static_cast<Real>(sig_w), Real(1.0),
                                                      static_cast<int>(da::ObsType::W3D)});
                }
            }
        }
    }

    // 2. Linear-Ze box-averaged reflectivity superobs (RadarDBZ) + sparse 0 dBZ no-precip superobs
    if (rcfg.assimilate_dbz && has_dbz && nz_r > 0 && ny_r > 0 && nx_r > 0) {
        const bool has_sup_r = (has_sup && nz_s == nz_r && ny_s == ny_r && nx_s == nx_r);
        const int clear_stride = std::max(hs, rcfg.clear_air_dbz_stride);
        const int r_clr = std::max(1, (clear_stride + hs - 1) / hs);
        for (int k = 0; k < nz_r; k += vs) {
            if (static_cast<size_t>(k) >= z_vec.size()) break;
            const double zm = static_cast<double>(z_vec[k]);
            if (zm < 250.0 || zm > grid.cfg.z_top - 1000.0) continue;

            for (int j0 = 0; j0 < ny_r; j0 += hs) {
                const int j1 = std::min(j0 + hs, ny_r);
                for (int i0 = 0; i0 < nx_r; i0 += hs) {
                    const int i1 = std::min(i0 + hs, nx_r);
                    const int min_val = std::max(1, ((j1 - j0) * (i1 - i0) + 3) / 4);
                    int n_echo = 0, n_sup_cov = 0;
                    float max_box_dbz = -999.0f;
                    double sum_ze = 0.0, zd0 = 0.0, sum_dz = 0.0, sum_dz2 = 0.0;
                    double sum_xm_e = 0.0, sum_ym_e = 0.0, sum_xm_c = 0.0, sum_ym_c = 0.0;
                    for (int j = j0; j < j1; ++j) {
                        for (int i = i0; i < i1; ++i) {
                            double xm = 0.0, ym = 0.0, lon = 0.0;
                            if (!pixel_xy(ny_r, nx_r, j, i, xm, ym, lon)) continue;
                            const size_t id = (static_cast<size_t>(k) * ny_r + j) * nx_r + i;
                            const float zdbz = dbz_rad[id];
                            const bool valid_z = is_valid_radar_val(zdbz);
                            if (valid_z) max_box_dbz = std::max(max_box_dbz, zdbz);
                            if (has_sup_r && static_cast<int>(std::lround(sup_rad[id])) >= 1) {
                                sum_xm_c += xm; sum_ym_c += ym;
                                ++n_sup_cov;
                            }
                            if (valid_z && zdbz >= static_cast<float>(rcfg.min_dbz)) {
                                const double zd = static_cast<double>(zdbz);
                                if (n_echo == 0) zd0 = zd;
                                const double dz = zd - zd0;
                                sum_ze += std::pow(10.0, 0.1 * zd);
                                sum_dz += dz; sum_dz2 += dz * dz;
                                sum_xm_e += xm; sum_ym_e += ym;
                                ++n_echo;
                            }
                        }
                    }
                    if (n_echo >= min_val) {
                        const double inv_n = 1.0 / static_cast<double>(n_echo);
                        const double dbz_bar = 10.0 * std::log10(std::max(1.0e-6, sum_ze * inv_n));
                        const double var_z = (n_echo > 1) ? std::max(0.0, (sum_dz2 - sum_dz * sum_dz * inv_n) / (n_echo - 1)) : 0.0;
                        const double sig_z = std::sqrt(rcfg.sigma_dbz * rcfg.sigma_dbz + var_z);
                        obs_out.push_back(da::Observation{static_cast<Real>(sum_xm_e * inv_n), static_cast<Real>(sum_ym_e * inv_n),
                                                          static_cast<Real>(zm), static_cast<Real>(dbz_bar),
                                                          static_cast<Real>(sig_z), Real(1.0),
                                                          static_cast<int>(da::ObsType::RadarDBZ)});
                    } else if (rcfg.assimilate_clear_air_dbz && has_sup_r && n_echo == 0 &&
                               ((j0 / hs) % r_clr == 0) && ((i0 / hs) % r_clr == 0) &&
                               n_sup_cov >= min_val && max_box_dbz < 5.0f) {
                        const double inv_c = 1.0 / static_cast<double>(n_sup_cov);
                        obs_out.push_back(da::Observation{static_cast<Real>(sum_xm_c * inv_c), static_cast<Real>(sum_ym_c * inv_c),
                                                          static_cast<Real>(zm), Real(0.0),
                                                          static_cast<Real>(rcfg.sigma_clear_air_dbz), Real(1.0),
                                                          static_cast<int>(da::ObsType::RadarDBZ)});
                    }
                }
            }
        }
    }

    return true;
#else
    (void)path; (void)grid; (void)rcfg; (void)obs_out;
    return false;
#endif
}

bool apply_fused_radar_nudging(const std::string& path,
                               const Grid& grid,
                               const ReferenceState& ref,
                               const FusedRadarConfig& rcfg,
                               State& state) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    std::vector<float> z_vec, lat_vec, lon_vec;
    std::vector<float> dbz_rad, zdr_rad, kdp_rad, rhohv_rad, goes_bt;
    int nz_r = 0, ny_r = 0, nx_r = 0;
    int nz_d = 0, ny_d = 0, nx_d = 0;
    bool has_z = false, has_lat = false, has_lon = false;
    bool has_dbz = false, has_zdr = false, has_kdp = false, has_rhohv = false, has_goes = false;
    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) return false;

        has_z   = read_var_float_opt(ncid, "z", z_vec) ||
                  read_var_float_opt(ncid, "altitude", z_vec) ||
                  read_var_float_opt(ncid, "height", z_vec);
        has_lat = read_var_float_opt(ncid, "lat", lat_vec) || read_var_float_opt(ncid, "latitude", lat_vec);
        has_lon = read_var_float_opt(ncid, "lon", lon_vec) || read_var_float_opt(ncid, "longitude", lon_vec);

        has_dbz = read_var_3d_or_4d_last(ncid, "reflectivity", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "DBZH", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "dbz", dbz_rad, nz_r, ny_r, nx_r);
        has_zdr   = read_var_3d_or_4d_last(ncid, "zdr", zdr_rad, nz_d, ny_d, nx_d) && (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
        has_kdp   = read_var_3d_or_4d_last(ncid, "kdp", kdp_rad, nz_d, ny_d, nx_d) && (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
        has_rhohv = read_var_3d_or_4d_last(ncid, "rhohv", rhohv_rad, nz_d, ny_d, nx_d) && (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
        int ny_g = 0, nx_g = 0;
        has_goes  = read_var_2d_or_3d_last(ncid, "goes_ir_bt", goes_bt, ny_g, nx_g) ||
                    read_var_2d_or_3d_last(ncid, "goes_bt", goes_bt, ny_g, nx_g) ||
                    read_var_2d_or_3d_last(ncid, "ir_bt", goes_bt, ny_g, nx_g);
        has_goes  = has_goes && (ny_g == ny_r && nx_g == nx_r);
        nc_close(ncid);
    }

    if (!has_z || !has_lat || !has_lon || !has_dbz || nz_r <= 0 || ny_r <= 0 || nx_r <= 0) return false;
    has_goes = has_goes && (goes_bt.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r));

    // Bin radar reflectivity, optional dual-pol, and MRMS+GOES clear-air mask onto ECHO's interior (nz, ny, nx) grid
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const double lx = nx * grid.cfg.dx;
    const double ly = ny * grid.cfg.dy;
    const Real w_nudge = static_cast<Real>(std::max(0.0, std::min(1.0, rcfg.nudge_weight)));

    auto h_zs    = grid.host_z_s();
    auto h_zw    = grid.host_z_w();
    auto h_thbar = ref.host_theta_bar();
    auto h_pibar = ref.host_pi_bar();
    auto h_rho   = ref.host_rho_bar();

    auto h_thp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
    auto h_qv  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qv);
    auto h_qc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qc);
    auto h_nc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.nc);
    auto h_qr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qr);
    auto h_nr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.nr);
    auto h_qi  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi);
    auto h_qir = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qir);
    auto h_bir = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.bir);
    auto h_ni  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.ni);
    const bool has_2cat      = state.has_p3_2cat();
    const bool has_3mom      = state.has_p3_3mom();
    const bool has_3mom_cat2 = state.has_p3_3mom_cat2();
    HostView4D<StorageReal> h_qi2, h_qir2, h_bir2, h_ni2, h_zi1, h_zi2;
    if (has_2cat) {
        h_qi2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi2);
        h_qir2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qir2);
        h_bir2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.bir2);
        h_ni2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.ni2);
    }
    if (has_3mom) {
        h_zi1 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.zi1);
    }
    if (has_3mom_cat2) {
        h_zi2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.zi2);
    }

    // Map each radar cell onto nearest ECHO cell (keeping max reflectivity per cell).
    // e_dbz_raw tracks EVERY valid MRMS measurement (-150 < dbz < 900, including clear-air -99 dBZ)
    // for gentle two-sided hydrometeor damping inside confirmed MRMS coverage.
    const size_t n2_echo = static_cast<size_t>(ny) * static_cast<size_t>(nx);
    const size_t n_echo  = static_cast<size_t>(nz) * n2_echo;
    std::vector<float> e_dbz(n_echo, -9999.0f);
    std::vector<float> e_dbz_raw(n_echo, -9999.0f);
    std::vector<float> e_zdr(has_zdr ? n_echo : 0, 0.0f);
    std::vector<float> e_kdp(has_kdp ? n_echo : 0, 0.0f);
    std::vector<float> e_rho(has_rhohv ? n_echo : 0, 0.98f);

    // 2D column coverage & clear-air confirmation masks:
    //   dbz > -50         => precipitation echo present
    //   -150 < dbz <= -50 => valid MRMS clear-air coverage (convention: -99.0f)
    //   dbz <= -900       => outside MRMS coverage (-999.0f / -9999.0f)
    std::vector<uint8_t> col_mrms_cov(n2_echo, 0);
    std::vector<uint8_t> col_mrms_echo(n2_echo, 0);
    std::vector<float>   col_goes_bt(n2_echo, -9999.0f);
    // RAD-DA1: Track minimum valid MRMS radar beam height AGL per column so beam-overshot
    // low-level snowbands below the radar horizon are never wiped.
    std::vector<double>  col_mrms_zmin_agl(n2_echo, 1.0e9);

    const int nzr_eff = std::min(nz_r, static_cast<int>(z_vec.size()));
    double z_mrms_max = 0.0;
    for (int kr = 0; kr < nzr_eff; ++kr) {
        z_mrms_max = std::max(z_mrms_max, static_cast<double>(z_vec[kr]));
    }
    const bool is_1d_latlon = (lat_vec.size() == static_cast<size_t>(ny_r) &&
                               lon_vec.size() == static_cast<size_t>(nx_r));
    const bool is_2d_latlon = (lat_vec.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r) &&
                               lon_vec.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r));

    for (int j = 0; j < ny_r; ++j) {
        for (int i = 0; i < nx_r; ++i) {
            double lat = 0.0, lon = 0.0;
            if (is_2d_latlon) {
                size_t id2r = static_cast<size_t>(j) * nx_r + i;
                lat = lat_vec[id2r];
                lon = lon_vec[id2r];
            } else if (is_1d_latlon) {
                lat = lat_vec[j];
                lon = lon_vec[i];
            } else {
                continue;
            }
            double xc = 0.0, yc = 0.0;
            grid.proj.latlon_to_xy(lat, lon, xc, yc);
            int ei = static_cast<int>(std::floor((xc + 0.5 * lx) / grid.cfg.dx));
            int ej = static_cast<int>(std::floor((yc + 0.5 * ly) / grid.cfg.dy));
            if (ei < 0 || ei >= nx || ej < 0 || ej >= ny) continue;

            const size_t cid = static_cast<size_t>(ej) * nx + ei;
            if (has_goes) {
                float bt = goes_bt[static_cast<size_t>(j) * nx_r + i];
                if (std::isfinite(bt) && bt > 160.0f && bt < 340.0f) {
                    if (col_goes_bt[cid] < 0.0f || bt < col_goes_bt[cid]) {
                        col_goes_bt[cid] = bt;
                    }
                }
            }

            Real z_sfc = h_zw(0, ej + ng, ei + ng);
            for (int kr = 0; kr < nzr_eff; ++kr) {
                size_t rid = (static_cast<size_t>(kr) * ny_r + j) * nx_r + i;
                float zdbz = dbz_rad[rid];
                if (!std::isfinite(zdbz) || zdbz <= -900.0f || zdbz >= 900.0f) continue;
                col_mrms_cov[cid] = 1;
                const double z_bin_agl = std::max(0.0, static_cast<double>(z_vec[kr]) - static_cast<double>(z_sfc));
                if (z_bin_agl < col_mrms_zmin_agl[cid]) col_mrms_zmin_agl[cid] = z_bin_agl;
                if (zdbz > -50.0f) {
                    col_mrms_echo[cid] = 1;
                }
                // MRMS 3D reflectivity levels z_vec[kr] are altitude MSL; skip underground radar bins
                if (z_vec[kr] < static_cast<double>(z_sfc) + 50.0) continue;

                // Find nearest ECHO vertical level in true MSL height h_zs
                int best_k = 0;
                double best_dz = 1.0e9;
                for (int ke = 0; ke < nz; ++ke) {
                    double dz = std::abs(static_cast<double>(h_zs(ke, ej + ng, ei + ng)) - z_vec[kr]);
                    if (dz < best_dz) { best_dz = dz; best_k = ke; }
                }
                if (best_dz > 1200.0) continue;

                size_t eid = (static_cast<size_t>(best_k) * ny + ej) * nx + ei;
                if (zdbz > -150.0f && zdbz > e_dbz_raw[eid]) {
                    e_dbz_raw[eid] = zdbz;
                }
                if (zdbz < static_cast<float>(rcfg.min_dbz)) continue;
                if (zdbz > e_dbz[eid]) {
                    e_dbz[eid] = zdbz;
                    if (has_zdr && is_valid_radar_val(zdr_rad[rid]))     e_zdr[eid] = zdr_rad[rid];
                    if (has_kdp && is_valid_radar_val(kdp_rad[rid]))     e_kdp[eid] = kdp_rad[rid];
                    if (has_rhohv && is_valid_radar_val(rhohv_rad[rid])) e_rho[eid] = rhohv_rad[rid];
                }
            }
        }
    }

    // For 1D ascending rectilinear radar grids (e.g. MRMS 2 km), fill any unhit ECHO columns via nearest
    // radar pixel so clear-air masking has zero checkerboard gaps between 2 km lat/lon and LCC cells.
    if (is_1d_latlon && ny_r >= 2 && nx_r >= 2 &&
        lat_vec.front() < lat_vec.back() && lon_vec.front() < lon_vec.back()) {
        auto h_lat = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lat);
        auto h_lon = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
        const float dlat_max = std::abs(lat_vec[1] - lat_vec[0]) * 1.5f;
        const float dlon_max = std::abs(lon_vec[1] - lon_vec[0]) * 1.5f;
        for (int ej = 0; ej < ny; ++ej) {
            for (int ei = 0; ei < nx; ++ei) {
                const size_t cid = static_cast<size_t>(ej) * nx + ei;
                if (col_mrms_cov[cid] != 0) continue;
                float la = static_cast<float>(h_lat(ej + ng, ei + ng));
                float lo = static_cast<float>(h_lon(ej + ng, ei + ng));
                if (la < lat_vec.front() - dlat_max || la > lat_vec.back() + dlat_max ||
                    lo < lon_vec.front() - dlon_max || lo > lon_vec.back() + dlon_max) {
                    continue;
                }
                auto it_y = std::lower_bound(lat_vec.begin(), lat_vec.end(), la);
                int jr = static_cast<int>(it_y - lat_vec.begin());
                if (jr >= ny_r) jr = ny_r - 1;
                else if (jr > 0 && std::abs(lat_vec[jr - 1] - la) < std::abs(lat_vec[jr] - la)) --jr;

                auto it_x = std::lower_bound(lon_vec.begin(), lon_vec.end(), lo);
                int ir = static_cast<int>(it_x - lon_vec.begin());
                if (ir >= nx_r) ir = nx_r - 1;
                else if (ir > 0 && std::abs(lon_vec[ir - 1] - lo) < std::abs(lon_vec[ir] - lo)) --ir;

                if (has_goes) {
                    float bt = goes_bt[static_cast<size_t>(jr) * nx_r + ir];
                    if (std::isfinite(bt) && bt > 160.0f && bt < 340.0f) {
                        if (col_goes_bt[cid] < 0.0f || bt < col_goes_bt[cid]) {
                            col_goes_bt[cid] = bt;
                        }
                    }
                }
                const Real z_sfc = h_zw(0, ej + ng, ei + ng);
                for (int kr = 0; kr < nzr_eff; ++kr) {
                    const size_t rid = (static_cast<size_t>(kr) * ny_r + jr) * nx_r + ir;
                    float zdbz = dbz_rad[rid];
                    if (!std::isfinite(zdbz) || zdbz <= -900.0f || zdbz >= 900.0f) continue;
                    col_mrms_cov[cid] = 1;
                    const double z_bin_agl = std::max(0.0, static_cast<double>(z_vec[kr]) - static_cast<double>(z_sfc));
                    if (z_bin_agl < col_mrms_zmin_agl[cid]) col_mrms_zmin_agl[cid] = z_bin_agl;
                    if (zdbz > -50.0f) {
                        col_mrms_echo[cid] = 1;
                    }
                    if (z_vec[kr] < static_cast<double>(z_sfc) + 50.0) continue;
                    int best_k = 0;
                    double best_dz = 1.0e9;
                    for (int ke = 0; ke < nz; ++ke) {
                        double dz = std::abs(static_cast<double>(h_zs(ke, ej + ng, ei + ng)) - z_vec[kr]);
                        if (dz < best_dz) { best_dz = dz; best_k = ke; }
                    }
                    if (best_dz <= 1200.0 && zdbz > -150.0f) {
                        const size_t eid = (static_cast<size_t>(best_k) * ny + ej) * nx + ei;
                        if (zdbz > e_dbz_raw[eid]) e_dbz_raw[eid] = zdbz;
                        if (zdbz >= static_cast<float>(rcfg.min_dbz) && zdbz > e_dbz[eid]) {
                            e_dbz[eid] = zdbz;
                            if (has_zdr && is_valid_radar_val(zdr_rad[rid]))     e_zdr[eid] = zdr_rad[rid];
                            if (has_kdp && is_valid_radar_val(kdp_rad[rid]))     e_kdp[eid] = kdp_rad[rid];
                            if (has_rhohv && is_valid_radar_val(rhohv_rad[rid])) e_rho[eid] = rhohv_rad[rid];
                        }
                    }
                }
            }
        }
    }

    // Vertically interpolate sparse MRMS levels (e.g. 10 heights) onto ALL interior ECHO k levels
    // between bracketing valid MRMS levels (linear in dBZ vs height z_s; preserves clear-air -99 outside echo).
    {
        const float min_dbz_f = static_cast<float>(rcfg.min_dbz);
        std::vector<int> hit_k;
        hit_k.reserve(static_cast<size_t>(nz));
        for (int ej = 0; ej < ny; ++ej) {
            const int gj = ej + ng;
            for (int ei = 0; ei < nx; ++ei) {
                const size_t cid = static_cast<size_t>(ej) * nx + ei;
                if (col_mrms_cov[cid] == 0) continue;
                const int gi = ei + ng;
                hit_k.clear();
                for (int ke = 0; ke < nz; ++ke) {
                    const size_t eid = (static_cast<size_t>(ke) * ny + ej) * nx + ei;
                    if (e_dbz_raw[eid] > -150.0f && e_dbz_raw[eid] < 900.0f) {
                        hit_k.push_back(ke);
                    }
                }
                if (hit_k.size() < 2u) continue;
                for (size_t idx = 0; idx + 1u < hit_k.size(); ++idx) {
                    const int ka = hit_k[idx];
                    const int kb = hit_k[idx + 1u];
                    if (kb <= ka + 1) continue;
                    const double za = static_cast<double>(h_zs(ka, gj, gi));
                    const double zb = static_cast<double>(h_zs(kb, gj, gi));
                    const double dz_ab = zb - za;
                    if (dz_ab <= 1.0 || dz_ab > 3500.0) continue;
                    const size_t eida = (static_cast<size_t>(ka) * ny + ej) * nx + ei;
                    const size_t eidb = (static_cast<size_t>(kb) * ny + ej) * nx + ei;
                    const float va = e_dbz_raw[eida];
                    const float vb = e_dbz_raw[eidb];
                    const bool echo_a = (va > -50.0f);
                    const bool echo_b = (vb > -50.0f);
                    for (int km = ka + 1; km < kb; ++km) {
                        const size_t eidm = (static_cast<size_t>(km) * ny + ej) * nx + ei;
                        if (echo_a && echo_b) {
                            const double zm = static_cast<double>(h_zs(km, gj, gi));
                            const float frac = static_cast<float>(std::max(0.0, std::min(1.0, (zm - za) / dz_ab)));
                            const float vm = (1.0f - frac) * va + frac * vb;
                            e_dbz_raw[eidm] = vm;
                            if (vm >= min_dbz_f) {
                                e_dbz[eidm] = vm;
                                if (has_zdr && va >= min_dbz_f && vb >= min_dbz_f) {
                                    e_zdr[eidm] = (1.0f - frac) * e_zdr[eida] + frac * e_zdr[eidb];
                                }
                                if (has_kdp && va >= min_dbz_f && vb >= min_dbz_f) {
                                    e_kdp[eidm] = (1.0f - frac) * e_kdp[eida] + frac * e_kdp[eidb];
                                }
                                if (has_rhohv && va >= min_dbz_f && vb >= min_dbz_f) {
                                    e_rho[eidm] = (1.0f - frac) * e_rho[eida] + frac * e_rho[eidb];
                                }
                            }
                        } else {
                            // Preserve confirmed clear-air (-99 dBZ) outside echo without creating false hydrometeors
                            e_dbz_raw[eidm] = -99.0f;
                        }
                    }
                }
            }
        }
    }

    // Helper: blended liquid/ice saturation mixing ratio (consistent with wet moistening below)
    auto calc_qsat_eff = [](double T_k, double p_pa) -> double {
        double tc = T_k - 273.15;
        double es_l = 611.2 * std::exp(17.67 * tc / std::max(30.0, tc + 243.5));
        double es_eff = es_l;
        if (T_k < 273.15) {
            double es_i = 611.2 * std::exp(21.875 * tc / std::max(30.0, T_k - 7.66));
            double fi = std::min(1.0, (273.15 - T_k) / 20.0);
            es_eff = (1.0 - fi) * es_l + fi * es_i;
        }
        return phys::eps_v * es_eff / std::max(100.0, p_pa - es_eff);
    };

    // Dual-pol aware exact P3 forward-inverse Z-q mapping (1-cat / 2-cat / 3M parity) +
    // gentle two-sided damping (w_down = 0.5) when dbz_mod > dbz_obs + 10 dBZ inside MRMS coverage
    auto h_tskin = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t_skin);
    const double w_nudge_d = static_cast<double>(w_nudge);
    const double w_down_d  = 0.5;
    const double inv_ne_f  = 1.0 / static_cast<double>(std::max(1, ne));
    size_t n_wet_cells = 0;
    size_t n_damped_cells = 0;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            int gj = j + ng;
            for (int i = 0; i < nx; ++i) {
                int gi = i + ng;
                size_t eid = (static_cast<size_t>(k) * ny + j) * nx + i;
                const float zdbz_raw = e_dbz_raw[eid];
                const float zdbz = e_dbz[eid];
                const bool is_wet = (zdbz >= static_cast<float>(rcfg.min_dbz));
                const bool is_mrms_cell = (zdbz_raw > -150.0f && zdbz_raw < 900.0f);
                if (!is_wet && !is_mrms_cell) continue;

                const double rho_a = std::max(0.1, static_cast<double>(h_rho(k, gj, gi)));
                const double pi_a  = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                const double p_pa  = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                const double z_agl = static_cast<double>(h_zs(k, gj, gi) - h_zw(0, gj, gi));

                if (is_wet) {
                    ++n_wet_cells;
                    const double ze = std::pow(10.0, 0.1 * static_cast<double>(zdbz));
                    double thp_m = 0.0, qv_m = 0.0;
                    for (int e = 0; e < ne; ++e) {
                        thp_m += static_cast<double>(h_thp(e, k, gj, gi));
                        qv_m  += static_cast<double>(h_qv(e, k, gj, gi));
                    }
                    thp_m *= inv_ne_f;
                    qv_m  *= inv_ne_f;

                    for (int e = 0; e < ne; ++e) {
                        double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                        double qr_v  = static_cast<double>(static_cast<float>(h_qr(e, k, gj, gi)));
                        double nr_v  = static_cast<double>(static_cast<float>(h_nr(e, k, gj, gi)));
                        double qi_v  = static_cast<double>(static_cast<float>(h_qi(e, k, gj, gi)));
                        double qir_v = static_cast<double>(static_cast<float>(h_qir(e, k, gj, gi)));
                        double bir_v = static_cast<double>(static_cast<float>(h_bir(e, k, gj, gi)));
                        double ni_v  = static_cast<double>(static_cast<float>(h_ni(e, k, gj, gi)));
                        double qc_v  = static_cast<double>(static_cast<float>(h_qc(e, k, gj, gi)));
                        double nc_v  = static_cast<double>(static_cast<float>(h_nc(e, k, gj, gi)));
                        double qi2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_qi2(e, k, gj, gi))) : 0.0;
                        double qir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_qir2(e, k, gj, gi))) : 0.0;
                        double bir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_bir2(e, k, gj, gi))) : 0.0;
                        double ni2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_ni2(e, k, gj, gi))) : 0.0;
                        double zi1_v  = has_3mom ? static_cast<double>(static_cast<float>(h_zi1(e, k, gj, gi))) : 0.0;
                        double zi2_v  = has_3mom_cat2 ? static_cast<double>(static_cast<float>(h_zi2(e, k, gj, gi))) : 0.0;

                        double dbz_mod = -30.0;
                        if (has_3mom) {
                            const double ql_v = qc_v + qr_v;
                            double ze_tot = ensemble::compute_p3_rain_ze_mm6_m3(
                                                static_cast<Real>(rho_a), static_cast<Real>(qr_v), static_cast<Real>(nr_v)) +
                                            microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                static_cast<Real>(rho_a), static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                static_cast<Real>(bir_v), static_cast<Real>(ni_v), static_cast<Real>(zi1_v),
                                                static_cast<Real>(T_k), static_cast<Real>(ql_v));
                            if (has_2cat) {
                                ze_tot += has_3mom_cat2
                                    ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                          static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                          static_cast<Real>(bir2_v), static_cast<Real>(ni2_v), static_cast<Real>(zi2_v),
                                          static_cast<Real>(T_k), static_cast<Real>(ql_v))
                                    : ensemble::compute_p3_ice_ze_mm6_m3(
                                          static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                          static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                          static_cast<Real>(T_k), static_cast<Real>(ql_v));
                            }
                            dbz_mod = (ze_tot <= 1.0e-3) ? -30.0 : (10.0 * std::log10(ze_tot));
                        } else {
                            dbz_mod = static_cast<double>(
                                has_2cat
                                    ? ensemble::compute_p3_reflectivity_dbz(
                                          static_cast<Real>(rho_a),
                                          static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                          static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                          static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                          static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                          static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                          static_cast<Real>(T_k))
                                    : ensemble::compute_p3_reflectivity_dbz(
                                          static_cast<Real>(rho_a),
                                          static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                          static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                          static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                          static_cast<Real>(T_k)));
                        }

                        // Smooth rain-vs-ice partition across melting layer [271.15, 275.15 K]
                        // with Ze-conserving power split (f^(4/7)) and softened bright-band attenuation (0.35 max)
                        const double q_bg_tot = qr_v + qi_v + qi2_v;
                        const double w_nudge_eff =
                            (q_bg_tot < 1.0e-6 && w_nudge_d >= 0.64) ? std::max(w_nudge_d, 0.88) : w_nudge_d;

                        double f_rain = std::max(0.0, std::min(1.0, (T_k - 271.15) / 4.0));
                        const bool confirmed_heavy_rain =
                            (has_zdr && has_kdp && e_kdp[eid] > 0.5f && e_zdr[eid] > 0.8f && T_k > 268.0);
                        if (confirmed_heavy_rain) {
                            f_rain = std::max(f_rain, 0.85);
                        }
                        double bb_prox = 1.0 - std::min(1.0, std::abs(T_k - 273.15) / 2.0);
                        double ze_eff = confirmed_heavy_rain ? ze : (ze * (1.0 - 0.35 * bb_prox));

                        double qr_mp = 0.0, nr_mp = 0.0;
                        radar_p3::invert_ze_to_p3_rain(ze_eff, rho_a, qr_mp, nr_mp);
                        if (has_kdp && e_kdp[eid] > 0.3f && f_rain > 0.5) {
                            double qr_kdp = std::min(radar_p3::kQMaxHydrometeor,
                                                     1.4e-3 * std::pow(static_cast<double>(e_kdp[eid]), 0.85) / rho_a);
                            qr_mp = 0.5 * (qr_mp + qr_kdp);
                        }
                        const double f_rain_ze = (f_rain > 0.0) ? std::pow(f_rain, 4.0 / 7.0) : 0.0;
                        const double f_ice_ze  = (f_rain < 1.0) ? std::pow(1.0 - f_rain, 4.0 / 7.0) : 0.0;
                        double qr_tgt = f_rain_ze * qr_mp;

                        double f_rime = std::max(0.0, std::min(0.95, (static_cast<double>(zdbz) - 25.0) / 30.0));
                        double rho_rime = 300.0 + 500.0 * f_rime;
                        if (has_rhohv && e_rho[eid] < 0.94f && zdbz >= 45.0f) {
                            f_rime = std::max(f_rime, 0.85);
                            rho_rime = 800.0;
                        } else if (has_zdr && e_zdr[eid] > 0.5f && zdbz < 35.0f && T_k < 268.0) {
                            f_rime = std::min(f_rime, 0.15);
                            rho_rime = 120.0;
                        }
                        double qi_full = 0.0, ni_full = 0.0;
                        radar_p3::invert_ze_to_p3_ice(ze_eff, rho_a, f_rime, qi_full, ni_full,
                                                      rho_rime, T_k, qc_v + qr_v);
                        // Factor out the 3M cold-anvil reflectivity taper (T < -10 C) during inversion checks
                        // and cap cold-snow mass inflation to <= 1.25x while leaving warm/rimed cores intact.
                        if (qi_full > radar_p3::kQTiny && f_rain < 1.0) {
                            const double qi_init = qi_full;
                            const double dT_anvil = std::max(-40.0, std::min(0.0, T_k - 263.15));
                            const double t_fac_3m = (1.0 - f_rime) * std::exp(0.15 * dT_anvil) + f_rime;
                            const double qi_cold_cap = (T_k < 263.15 && f_rime < 0.5)
                                                           ? std::min(radar_p3::kQMaxHydrometeor, 1.25 * qi_init)
                                                           : radar_p3::kQMaxHydrometeor;
                            for (int ic = 0; ic < 2; ++ic) {
                                const double ni_chk  = radar_p3::diagnose_p3_ni(qi_full, rho_a, f_rime);
                                const double qir_chk = f_rime * qi_full;
                                const double bir_chk = qir_chk / std::max(50.0, rho_rime);
                                const double ze_chk_raw = has_3mom
                                    ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                          static_cast<Real>(rho_a), static_cast<Real>(qi_full),
                                          static_cast<Real>(qir_chk), static_cast<Real>(bir_chk),
                                          static_cast<Real>(ni_chk),
                                          static_cast<Real>(radar_p3::diagnose_p3_zi(qi_full, qir_chk, bir_chk, ni_chk, f_rime)),
                                          static_cast<Real>(T_k), static_cast<Real>(qc_v + qr_v))
                                    : ensemble::compute_p3_ice_ze_mm6_m3(
                                          static_cast<Real>(rho_a), static_cast<Real>(qi_full),
                                          static_cast<Real>(qir_chk), static_cast<Real>(bir_chk),
                                          static_cast<Real>(ni_chk), static_cast<Real>(T_k),
                                          static_cast<Real>(qc_v + qr_v));
                                const double ze_chk = has_3mom ? (ze_chk_raw / std::max(1.0e-3, t_fac_3m)) : ze_chk_raw;
                                if (ze_chk > 1.0e-3 && ze_chk < 0.96 * ze_eff) {
                                    const double scale_q_max = (w_nudge_d >= 0.64) ? 2.2 : 1.65;
                                    const double scale_q = std::min(scale_q_max, std::pow(ze_eff / ze_chk, 0.65));
                                    qi_full = std::min(qi_cold_cap, qi_full * scale_q);
                                } else {
                                    break;
                                }
                            }
                        }
                        double qi_tgt = f_ice_ze * qi_full;

                        radar_p3::nudge_p3_rain(qr_v, nr_v, qr_tgt, w_nudge_eff, rho_a);
                        if (has_2cat) {
                            radar_p3::nudge_p3_ice_2cat(qi_v, qir_v, bir_v, ni_v, zi1_v,
                                                        qi2_v, qir2_v, bir2_v, ni2_v, zi2_v,
                                                        qi_tgt, f_rime, rho_rime, w_nudge_eff, rho_a, has_3mom);
                        } else {
                            const double qi_pre = qi_v;
                            radar_p3::nudge_p3_ice(qi_v, qir_v, bir_v, ni_v, qi_tgt, f_rime, rho_rime, w_nudge_eff, rho_a);
                            if (has_3mom && qi_v > qi_pre) {
                                zi1_v = radar_p3::diagnose_p3_zi(qi_v, qir_v, bir_v, ni_v, f_rime);
                            }
                        }

                        // Gentle two-sided damping (w_down = 0.5) when model exceeds obs by > 10 dBZ
                        if (dbz_mod > static_cast<double>(zdbz) + 10.0) {
                            radar_p3::damp_p3_rain(qr_v, nr_v, qr_tgt, w_down_d, rho_a);
                            if (has_2cat) {
                                const double q_tot = qi_v + qi2_v;
                                if (q_tot > qi_tgt && q_tot > radar_p3::kQTiny) {
                                    const double frac1 = qi_v / q_tot;
                                    const double frac2 = qi2_v / q_tot;
                                    radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, qi_tgt * frac1, w_down_d, rho_a, has_3mom);
                                    radar_p3::damp_p3_ice(qi2_v, qir2_v, bir2_v, ni2_v, zi2_v, qi_tgt * frac2, w_down_d, rho_a, has_3mom_cat2);
                                }
                            } else {
                                radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, qi_tgt, w_down_d, rho_a, has_3mom);
                            }
                            if (e == 0) ++n_damped_cells;
                        }

                        // v5.4.3: Gate updraft qc seeding on under-developed background precip so mature
                        // warm-leg cores are not repeatedly re-seeded on top of existing cloud/hydrometeors.
                        if (q_bg_tot < 0.5 * (qr_tgt + qi_tgt)) {
                            radar_p3::seed_updraft_qc(qc_v, nc_v, qr_tgt, qi_tgt, static_cast<double>(zdbz),
                                                      T_k, z_agl, 0.0, w_nudge_eff);
                        }

                        h_qr(e, k, gj, gi)  = StorageReal(static_cast<Real>(qr_v));
                        h_nr(e, k, gj, gi)  = StorageReal(static_cast<Real>(nr_v));
                        h_qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi_v));
                        h_qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qir_v));
                        h_bir(e, k, gj, gi) = StorageReal(static_cast<Real>(bir_v));
                        h_ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni_v));
                        h_qc(e, k, gj, gi)  = StorageReal(static_cast<Real>(qc_v));
                        h_nc(e, k, gj, gi)  = StorageReal(static_cast<Real>(nc_v));
                        if (has_2cat) {
                            h_qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi2_v));
                            h_qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qir2_v));
                            h_bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(bir2_v));
                            h_ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni2_v));
                        }
                        if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(static_cast<Real>(zi1_v));
                        if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(static_cast<Real>(zi2_v));
                    }

                    // RAD-DA2: Aloft-only spread-preserving core moisture nudging (z_agl >= 600 m, dBZ >= 25 -> 0.96*qsat_eff)
                    // + stratiform shield qv floor (z_agl >= 1500 m, 15 <= dBZ < 28 -> 0.84..0.90*qsat_eff)
                    // scaled by rcfg.stratiform_qv_weight (default < 0 -> legacy w_nudge >= 0.75 ? 1 : 0).
                    const double T_m    = (static_cast<double>(h_thbar(k, gj, gi)) + thp_m) * pi_a;
                    const double qsat_m = calc_qsat_eff(T_m, p_pa);
                    const double w_core_qv = (rcfg.core_qv_weight >= 0.0)
                                                 ? std::min(1.0, rcfg.core_qv_weight)
                                                 : w_nudge_d;
                    double dqv = radar_p3::compute_core_qv_increment(
                        qv_m, qsat_m, z_agl, static_cast<double>(zdbz), w_core_qv);
                    const double w_strat_qv = (rcfg.stratiform_qv_weight >= 0.0)
                                                  ? std::min(1.0, rcfg.stratiform_qv_weight)
                                                  : ((w_nudge_d >= 0.75) ? 1.0 : 0.0);
                    if (w_strat_qv > 0.0 && z_agl >= 1500.0 && zdbz >= 15.0f && zdbz < 28.0f) {
                        const double s_sh = std::max(0.0, std::min(1.0, (static_cast<double>(zdbz) - 15.0) / 13.0));
                        const double qv_strat_flr = (0.84 + 0.06 * s_sh) * qsat_m;
                        if (qv_m + dqv < qv_strat_flr) {
                            dqv = std::max(dqv, w_strat_qv * (qv_strat_flr - qv_m));
                        }
                    }
                    if (dqv > 0.0) {
                        const Real dqv_r = static_cast<Real>(dqv);
                        for (int e = 0; e < ne; ++e) h_qv(e, k, gj, gi) += dqv_r;
                    }
                } else {
                    // Valid MRMS pixel below min_dbz (weak echo or clear-air): gently damp spurious model storms (> dbz_obs + 10 dBZ)
                    const double dbz_obs_eff = std::max(0.0, static_cast<double>(zdbz_raw));
                    const size_t cid_d = static_cast<size_t>(j) * nx + i;
                    // v5.4.1: Restored warm-clear IR gate (>= ts_col - 9.0 K; no upper bound so nocturnal
                    // inversion clear sky where GOES BT > T_skin is dried cleanly).
                    const float ts_col_d = static_cast<float>(h_tskin(0, gj, gi));
                    const bool ts_valid_d = std::isfinite(ts_col_d) && ts_col_d > 180.0f && ts_col_d < 340.0f;
                    const bool goes_warm_clr =
                        has_goes && (col_goes_bt[cid_d] > 160.0f) && (col_goes_bt[cid_d] < 340.0f) &&
                        (ts_valid_d ? (col_goes_bt[cid_d] >= ts_col_d - 9.0f)
                                    : (col_goes_bt[cid_d] >= 260.0f));
                    for (int e = 0; e < ne; ++e) {
                        double qr_v  = static_cast<double>(static_cast<float>(h_qr(e, k, gj, gi)));
                        double nr_v  = static_cast<double>(static_cast<float>(h_nr(e, k, gj, gi)));
                        double qi_v  = static_cast<double>(static_cast<float>(h_qi(e, k, gj, gi)));
                        double qir_v = static_cast<double>(static_cast<float>(h_qir(e, k, gj, gi)));
                        double bir_v = static_cast<double>(static_cast<float>(h_bir(e, k, gj, gi)));
                        double ni_v  = static_cast<double>(static_cast<float>(h_ni(e, k, gj, gi)));
                        double qi2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_qi2(e, k, gj, gi))) : 0.0;
                        double qir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_qir2(e, k, gj, gi))) : 0.0;
                        double bir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_bir2(e, k, gj, gi))) : 0.0;
                        double ni2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_ni2(e, k, gj, gi))) : 0.0;
                        if (qr_v <= radar_p3::kQTiny && qi_v <= radar_p3::kQTiny && qi2_v <= radar_p3::kQTiny) continue;
                        const double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                        double zi1_v = has_3mom ? static_cast<double>(static_cast<float>(h_zi1(e, k, gj, gi))) : 0.0;
                        double zi2_v = has_3mom_cat2 ? static_cast<double>(static_cast<float>(h_zi2(e, k, gj, gi))) : 0.0;
                        double dbz_mod = -30.0;
                        if (has_3mom) {
                            const double ql_v = static_cast<double>(static_cast<float>(h_qc(e, k, gj, gi))) + qr_v;
                            double ze_tot = ensemble::compute_p3_rain_ze_mm6_m3(
                                                static_cast<Real>(rho_a), static_cast<Real>(qr_v), static_cast<Real>(nr_v)) +
                                            microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                static_cast<Real>(rho_a), static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                static_cast<Real>(bir_v), static_cast<Real>(ni_v), static_cast<Real>(zi1_v),
                                                static_cast<Real>(T_k), static_cast<Real>(ql_v));
                            if (has_2cat) {
                                ze_tot += has_3mom_cat2
                                    ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                          static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                          static_cast<Real>(bir2_v), static_cast<Real>(ni2_v), static_cast<Real>(zi2_v),
                                          static_cast<Real>(T_k), static_cast<Real>(ql_v))
                                    : ensemble::compute_p3_ice_ze_mm6_m3(
                                          static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                          static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                          static_cast<Real>(T_k), static_cast<Real>(ql_v));
                            }
                            dbz_mod = (ze_tot <= 1.0e-3) ? -30.0 : (10.0 * std::log10(ze_tot));
                        } else {
                            dbz_mod = static_cast<double>(
                                has_2cat
                                    ? ensemble::compute_p3_reflectivity_dbz(
                                          static_cast<Real>(rho_a),
                                          static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                          static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                          static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                          static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                          static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                          static_cast<Real>(T_k))
                                    : ensemble::compute_p3_reflectivity_dbz(
                                          static_cast<Real>(rho_a),
                                          static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                          static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                          static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                          static_cast<Real>(T_k)));
                        }
                        // v5.4.3 Split-3: In !is_wet halo/clear-air cells, smoothly ramp downward damping
                        // over +3..+8 dBZ excess -> w_down = 0.55..0.85 (while keeping is_wet at +10 dBZ / 0.50).
                        // For cold-anvil unrimed cirrus (T < 253 K, !goes_warm_clr), cap qi to 12 dBZ equiv
                        // so cirrus SW/LW optics are preserved while >= 15 dBZ false alarms are eliminated.
                        const double exc_dbz = dbz_mod - dbz_obs_eff;
                        if (exc_dbz <= 3.0) continue;
                        const double f_halo = std::max(0.0, std::min(1.0, (exc_dbz - 3.0) / 5.0));
                        const double w_down_halo = 0.55 + 0.30 * f_halo;
                        radar_p3::damp_p3_rain(qr_v, nr_v, 0.0, w_down_halo, rho_a);
                        const bool damp_qi1_full = (goes_warm_clr || T_k >= 268.15);
                        const bool damp_qi2_full = has_2cat && (goes_warm_clr || T_k >= 263.15 || qir2_v > 0.15 * qi2_v);
                        if (damp_qi1_full) {
                            radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, 0.0, w_down_halo, rho_a, has_3mom);
                        } else if (qi_v > radar_p3::kQTiny) {
                            // Cold GOES cloud confirmed: strip excess rime (graupel reflectivity) and cap
                            // unrimed cloud ice to 12 dBZ without punching circular NEXRAD holes in IR13.
                            // Preserve existing cirrus ni (never crash high-ni cirrus to snow kN0Snow=4e6).
                            if (qir_v > 0.05 * qi_v) {
                                const double keep_r = 1.0 - w_down_halo;
                                qir_v = std::max(0.0, qir_v * keep_r);
                                bir_v = std::max(0.0, bir_v * keep_r);
                                const double fr_new = std::max(0.0, std::min(1.0, qir_v / qi_v));
                                ni_v = std::max(ni_v, radar_p3::diagnose_p3_ni(qi_v, rho_a, fr_new));
                                if (has_3mom) zi1_v = radar_p3::diagnose_p3_zi(qi_v, qir_v, bir_v, ni_v, fr_new);
                            }
                            if (dbz_mod > 14.0) {
                                double qi_cap = 0.0, ni_cap = 0.0;
                                radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap, ni_cap, 300.0, T_k, 0.0);
                                if (qi_v > qi_cap) {
                                    radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, qi_cap, 0.80, rho_a, has_3mom);
                                }
                            }
                        }
                        if (has_2cat) {
                            if (damp_qi2_full) {
                                radar_p3::damp_p3_ice(qi2_v, qir2_v, bir2_v, ni2_v, zi2_v, 0.0, w_down_halo, rho_a, has_3mom_cat2);
                            } else if (dbz_mod > 14.0 && qi2_v > radar_p3::kQTiny) {
                                double qi_cap2 = 0.0, ni_cap2 = 0.0;
                                radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap2, ni_cap2, 300.0, T_k, 0.0);
                                if (qi2_v > qi_cap2) {
                                    radar_p3::damp_p3_ice(qi2_v, qir2_v, bir2_v, ni2_v, zi2_v, qi_cap2, 0.80, rho_a, has_3mom_cat2);
                                }
                            }
                        }
                        h_qr(e, k, gj, gi)  = StorageReal(static_cast<Real>(qr_v));
                        h_nr(e, k, gj, gi)  = StorageReal(static_cast<Real>(nr_v));
                        h_qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi_v));
                        h_qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qir_v));
                        h_bir(e, k, gj, gi) = StorageReal(static_cast<Real>(bir_v));
                        h_ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni_v));
                        if (has_2cat) {
                            h_qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi2_v));
                            h_qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qir2_v));
                            h_bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(bir2_v));
                            h_ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni2_v));
                        }
                        if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(static_cast<Real>(zi1_v));
                        if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(static_cast<Real>(zi2_v));
                        if (e == 0) ++n_damped_cells;
                    }
                }
            }
        }
    }

    // MRMS + GOES clear-air drying: strictly gated to confirmed MRMS clear-air (-150 < dbz <= -50,
    // NEVER -9999 no-coverage).
    //   - Warm GOES IR (bt >= T_skin - 10 K): zero all hydrometeors & cap qv aloft (z_agl >= clear_air_z_min_m).
    //   - Cold GOES cirrus (bt < T_skin - 10 K): remove sub-anvil precipitation (qr + rimed qi/qi2)
    //     while preserving unrimed high cirrus qi above T < 253 K, cloud water qc, and qv!
    const double z_clear_top = (z_mrms_max > 500.0) ? (z_mrms_max + 2000.0) : 12000.0;
    const double z_clear_min = std::max(0.0, rcfg.clear_air_z_min_m);
    const double rh_clear_cap = std::max(0.5, std::min(1.0, rcfg.clear_air_qv_cap_rh));
    size_t n_mrms_cov_cols = 0;
    size_t n_clear_cols    = 0;
    size_t n_subanvil_cols = 0;
    for (int j = 0; j < ny; ++j) {
        int gj = j + ng;
        for (int i = 0; i < nx; ++i) {
            int gi = i + ng;
            const size_t cid = static_cast<size_t>(j) * nx + i;
            if (col_mrms_cov[cid] == 0) continue;
            ++n_mrms_cov_cols;
            if (col_mrms_echo[cid] != 0) continue;
            const float ts_col = static_cast<float>(h_tskin(0, gj, gi));
            const bool ts_valid = std::isfinite(ts_col) && ts_col > 180.0f && ts_col < 340.0f;
            const bool goes_valid_c = has_goes && (col_goes_bt[cid] > 160.0f) && (col_goes_bt[cid] < 340.0f);
            if (!goes_valid_c) continue;
            // v5.4.1: Restored warm-clear IR gate (>= ts_col - 9.0 K; no upper bound so nocturnal
            // inversion clear sky is dried cleanly).
            const bool warm_clear = ts_valid
                ? (col_goes_bt[cid] >= ts_col - 9.0f)
                : (col_goes_bt[cid] >= 260.0f);
            const double z_beam_floor = (col_mrms_zmin_agl[cid] < 1.0e8)
                                            ? std::max(0.0, col_mrms_zmin_agl[cid] - 250.0)
                                            : 0.0;
            const Real z_sfc = h_zw(0, gj, gi);

            if (warm_clear) {
                ++n_clear_cols;
                for (int k = 0; k < nz; ++k) {
                    const double z_agl = static_cast<double>(h_zs(k, gj, gi) - z_sfc);
                    if (z_agl > z_clear_top) break;
                    double pi_a = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                    double p_pa = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                    for (int e = 0; e < ne; ++e) {
                        h_qc(e, k, gj, gi)  = StorageReal(0.0f);
                        h_nc(e, k, gj, gi)  = StorageReal(0.0f);
                        h_qr(e, k, gj, gi)  = StorageReal(0.0f);
                        h_nr(e, k, gj, gi)  = StorageReal(0.0f);
                        h_qi(e, k, gj, gi)  = StorageReal(0.0f);
                        h_qir(e, k, gj, gi) = StorageReal(0.0f);
                        h_bir(e, k, gj, gi) = StorageReal(0.0f);
                        h_ni(e, k, gj, gi)  = StorageReal(0.0f);
                        if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(0.0f);
                        if (has_2cat) {
                            h_qi2(e, k, gj, gi)  = StorageReal(0.0f);
                            h_qir2(e, k, gj, gi) = StorageReal(0.0f);
                            h_bir2(e, k, gj, gi) = StorageReal(0.0f);
                            h_ni2(e, k, gj, gi)  = StorageReal(0.0f);
                            if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(0.0f);
                        }
                        if (z_agl >= z_clear_min) {
                            double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                            Real q_cap = static_cast<Real>(rh_clear_cap * calc_qsat_eff(T_k, p_pa));
                            if (h_qv(e, k, gj, gi) > q_cap) {
                                h_qv(e, k, gj, gi) = q_cap;
                            }
                        }
                    }
                }
            } else {
                // Cold GOES cirrus (bt < T_skin - 10 K) over MRMS-confirmed clear air (-150 < dbz <= -50):
                // strip sub-anvil precip (qr + rimed qi/qi2) while preserving high unrimed cirrus (T < 253 K) & qc/qv!
                ++n_subanvil_cols;
                for (int k = 0; k < nz; ++k) {
                    const double z_agl = static_cast<double>(h_zs(k, gj, gi) - z_sfc);
                    if (z_agl > z_clear_top) break;
                    const double pi_a = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                    const bool below_high_beam = (z_beam_floor > 1500.0 && z_agl < z_beam_floor);
                    // Respect far-range / terrain radar horizon for BOTH warm rain and snow:
                    // an overshooting NEXRAD beam at 5-7 km MSL cannot observe low-level maritime
                    // frontal rain (0-3 km) any more than it can observe low-level snow.
                    if (below_high_beam) continue;
                    for (int e = 0; e < ne; ++e) {
                        const double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                        const double qr_pre = static_cast<double>(static_cast<float>(h_qr(e, k, gj, gi)));
                        h_qr(e, k, gj, gi) = StorageReal(0.0f);
                        h_nr(e, k, gj, gi) = StorageReal(0.0f);
                        // Where low-level radar confirms clear air above the PBL (z_agl >= 800 m) and
                        // the model had warm false rain (T >= 268.15 K, qr > 1e-5), gently attenuate warm qc
                        // and cap qv at 0.92 * qsat to prevent immediate false-rain re-nucleation.
                        if (T_k >= 268.15 && qr_pre > 1.0e-5 && z_agl >= std::max(800.0, z_clear_min)) {
                            const double qc_pre = static_cast<double>(static_cast<float>(h_qc(e, k, gj, gi)));
                            if (qc_pre > 0.0) {
                                h_qc(e, k, gj, gi) = StorageReal(static_cast<Real>(0.35 * qc_pre));
                                const double nc_pre = static_cast<double>(static_cast<float>(h_nc(e, k, gj, gi)));
                                if (nc_pre > 0.0) {
                                    h_nc(e, k, gj, gi) = StorageReal(static_cast<Real>(0.35 * nc_pre));
                                }
                            }
                            const double p_pa = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                            const Real q_cap = static_cast<Real>(0.92 * calc_qsat_eff(T_k, p_pa));
                            if (h_qv(e, k, gj, gi) > q_cap) {
                                h_qv(e, k, gj, gi) = q_cap;
                            }
                        }
                        const double qi1_v  = static_cast<double>(static_cast<float>(h_qi(e, k, gj, gi)));
                        const double qir1_v = static_cast<double>(static_cast<float>(h_qir(e, k, gj, gi)));
                        if (qi1_v > radar_p3::kQTiny && T_k >= 268.15) {
                            // Melting-zone sub-anvil ice (T >= -5 C): strip precipitating ice; qc remains intact.
                            h_qi(e, k, gj, gi)  = StorageReal(0.0f);
                            h_qir(e, k, gj, gi) = StorageReal(0.0f);
                            h_bir(e, k, gj, gi) = StorageReal(0.0f);
                            h_ni(e, k, gj, gi)  = StorageReal(0.0f);
                            if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(0.0f);
                        } else if (qi1_v > radar_p3::kQTiny) {
                            // Confirmed cold GOES frontal/anvil cloud over MRMS clear air (T < -5 C):
                            // derime precipitating graupel (qir > 5% qi -> 0) and cap unrimed cloud ice
                            // to 12 dBZ equiv while preserving existing cirrus ni (optical depth & fallspeed).
                            const double p_pa = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                            const double rho_a = std::max(0.05, p_pa / (phys::Rd * std::max(180.0, T_k)));
                            double qi_cap = 0.0, ni_cap = 0.0;
                            radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap, ni_cap, 300.0, T_k, 0.0);
                            const bool needs_derime = (qir1_v > 0.05 * qi1_v);
                            const bool needs_cap    = (qi1_v > qi_cap);
                            if (needs_derime || needs_cap) {
                                double q1  = qi1_v;
                                double qr1 = 0.0;
                                double b1  = 0.0;
                                const double ni1_old = static_cast<double>(static_cast<float>(h_ni(e, k, gj, gi)));
                                double n1  = std::max(ni1_old, radar_p3::diagnose_p3_ni(q1, rho_a, 0.0));
                                double z1  = has_3mom ? radar_p3::diagnose_p3_zi(q1, qr1, b1, n1, 0.0) : 0.0;
                                if (needs_cap) {
                                    radar_p3::damp_p3_ice(q1, qr1, b1, n1, z1, qi_cap, 1.0, rho_a, has_3mom);
                                }
                                h_qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(q1));
                                h_qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qr1));
                                h_bir(e, k, gj, gi) = StorageReal(static_cast<Real>(b1));
                                h_ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(n1));
                                if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(static_cast<Real>(z1));
                            }
                        }
                        if (has_2cat) {
                            const double qi2_v  = static_cast<double>(static_cast<float>(h_qi2(e, k, gj, gi)));
                            const double qir2_v = static_cast<double>(static_cast<float>(h_qir2(e, k, gj, gi)));
                            if (qi2_v > radar_p3::kQTiny && (T_k >= 263.15 || qir2_v > 0.15 * qi2_v)) {
                                h_qi2(e, k, gj, gi)  = StorageReal(0.0f);
                                h_qir2(e, k, gj, gi) = StorageReal(0.0f);
                                h_bir2(e, k, gj, gi) = StorageReal(0.0f);
                                h_ni2(e, k, gj, gi)  = StorageReal(0.0f);
                                if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(0.0f);
                            } else if (qi2_v > radar_p3::kQTiny) {
                                const double p_pa = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                                const double rho_a = std::max(0.05, p_pa / (phys::Rd * std::max(180.0, T_k)));
                                double qi_cap2 = 0.0, ni_cap2 = 0.0;
                                radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap2, ni_cap2, 300.0, T_k, 0.0);
                                if (qi2_v > qi_cap2) {
                                    double q2 = qi2_v, qr2 = qir2_v;
                                    double b2 = static_cast<double>(static_cast<float>(h_bir2(e, k, gj, gi)));
                                    double n2 = static_cast<double>(static_cast<float>(h_ni2(e, k, gj, gi)));
                                    double z2 = has_3mom_cat2 ? static_cast<double>(static_cast<float>(h_zi2(e, k, gj, gi))) : 0.0;
                                    radar_p3::damp_p3_ice(q2, qr2, b2, n2, z2, qi_cap2, 1.0, rho_a, has_3mom_cat2);
                                    h_qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(q2));
                                    h_qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qr2));
                                    h_bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(b2));
                                    h_ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(n2));
                                    if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(static_cast<Real>(z2));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (n_clear_cols > 0 || n_wet_cells > 0 || n_damped_cells > 0 || n_subanvil_cols > 0) {
        std::cout << "[ECHO RadarSpin] Wet echo cells=" << n_wet_cells
                  << ", damped cells=" << n_damped_cells
                  << ", MRMS-covered cols=" << n_mrms_cov_cols
                  << ", clear-air dried cols=" << n_clear_cols
                  << ", sub-anvil precip cleared cols=" << n_subanvil_cols
                  << " (qv cap " << static_cast<int>(std::lround(rh_clear_cap * 100.0))
                  << "% for z_agl >= " << static_cast<int>(std::lround(z_clear_min)) << " m)\n";
    }

    Kokkos::deep_copy(state.qv, h_qv);
    Kokkos::deep_copy(state.qc, h_qc);
    Kokkos::deep_copy(state.nc, h_nc);
    Kokkos::deep_copy(state.qr, h_qr);
    Kokkos::deep_copy(state.nr, h_nr);
    Kokkos::deep_copy(state.qi, h_qi);
    Kokkos::deep_copy(state.qir, h_qir);
    Kokkos::deep_copy(state.bir, h_bir);
    Kokkos::deep_copy(state.ni, h_ni);
    if (has_2cat) {
        Kokkos::deep_copy(state.qi2, h_qi2);
        Kokkos::deep_copy(state.qir2, h_qir2);
        Kokkos::deep_copy(state.bir2, h_bir2);
        Kokkos::deep_copy(state.ni2, h_ni2);
    }
    if (has_3mom) {
        Kokkos::deep_copy(state.zi1, h_zi1);
    }
    if (has_3mom_cat2) {
        Kokkos::deep_copy(state.zi2, h_zi2);
    }
    bc::fill_moisture_halos(state, grid.cfg);
    return true;
#else
    (void)path; (void)grid; (void)ref; (void)rcfg; (void)state;
    return false;
#endif
}

// ============================================================================
// Full 3D Gridded DA (4D Multi-Radar Wind + Dual-Pol P3 + Updraft Balance + Helmholtz)
// ============================================================================
bool apply_gridded_radar_da(const std::string& path,
                            const Grid& grid,
                            const ReferenceState& ref,
                            const GriddedDAConfig& gcfg,
                            State& state,
                            const ffsl::Ffsl3DHelmholtz* helm,
                            GriddedDAStats* stats_out,
                            const ffsl::FfslView3D<double>* ext_rhs,
                            const ffsl::FfslView3D<double>* ext_dphi) {
    GriddedDAStats st{};
    if (stats_out) *stats_out = st;
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    std::vector<float> z_vec, lat_vec, lon_vec;
    std::vector<float> u_rad, v_rad, w_rad, sup_rad;
    std::vector<float> dbz_rad, zdr_rad, kdp_rad, rhohv_rad;
    std::vector<float> zdr_col_rad, goes_rad;

    int nz_u = 0, ny_u = 0, nx_u = 0;
    int nz_v = 0, ny_v = 0, nx_v = 0;
    int nz_w = 0, ny_w = 0, nx_w = 0;
    int nz_s = 0, ny_s = 0, nx_s = 0;
    int nz_r = 0, ny_r = 0, nx_r = 0;
    int nz_d = 0, ny_d = 0, nx_d = 0;
    int ny_zc = 0, nx_zc = 0;
    int ny_gb = 0, nx_gb = 0;

    bool has_z = false, has_lat = false, has_lon = false;
    bool has_u = false, has_v = false, has_w = false, has_sup = false;
    bool has_dbz = false, has_zdr = false, has_kdp = false, has_rhohv = false;
    bool has_zdr_col = false, has_goes = false;

    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) {
            std::cerr << "[ECHO GriddedDA] Failed to open file: " << path << "\n";
            return false;
        }

        has_z   = read_var_float_opt(ncid, "z", z_vec) ||
                  read_var_float_opt(ncid, "altitude", z_vec) ||
                  read_var_float_opt(ncid, "height", z_vec);
        has_lat = read_var_float_opt(ncid, "lat", lat_vec) ||
                  read_var_float_opt(ncid, "latitude", lat_vec);
        has_lon = read_var_float_opt(ncid, "lon", lon_vec) ||
                  read_var_float_opt(ncid, "longitude", lon_vec);

        has_u = read_var_3d_or_4d_last(ncid, "u", u_rad, nz_u, ny_u, nx_u) ||
                read_var_3d_or_4d_last(ncid, "U", u_rad, nz_u, ny_u, nx_u) ||
                read_var_3d_or_4d_last(ncid, "eastward_wind", u_rad, nz_u, ny_u, nx_u);
        has_v = read_var_3d_or_4d_last(ncid, "v", v_rad, nz_v, ny_v, nx_v) ||
                read_var_3d_or_4d_last(ncid, "V", v_rad, nz_v, ny_v, nx_v) ||
                read_var_3d_or_4d_last(ncid, "northward_wind", v_rad, nz_v, ny_v, nx_v);
        has_w = read_var_3d_or_4d_last(ncid, "w", w_rad, nz_w, ny_w, nx_w) ||
                read_var_3d_or_4d_last(ncid, "W", w_rad, nz_w, ny_w, nx_w) ||
                read_var_3d_or_4d_last(ncid, "upward_air_velocity", w_rad, nz_w, ny_w, nx_w);
        has_sup = read_var_3d_or_4d_last(ncid, "support_class", sup_rad, nz_s, ny_s, nx_s) ||
                  read_var_3d_or_4d_last(ncid, "radar_support", sup_rad, nz_s, ny_s, nx_s);

        has_dbz = read_var_3d_or_4d_last(ncid, "reflectivity", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "DBZH", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "dbz", dbz_rad, nz_r, ny_r, nx_r);
        if (has_dbz) {
            has_zdr   = read_var_3d_or_4d_last(ncid, "zdr", zdr_rad, nz_d, ny_d, nx_d) &&
                        (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
            has_kdp   = read_var_3d_or_4d_last(ncid, "kdp", kdp_rad, nz_d, ny_d, nx_d) &&
                        (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
            has_rhohv = read_var_3d_or_4d_last(ncid, "rhohv", rhohv_rad, nz_d, ny_d, nx_d) &&
                        (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
        }

        has_zdr_col = read_var_2d_or_3d_last(ncid, "zdr_col_depth", zdr_col_rad, ny_zc, nx_zc) ||
                      read_var_2d_or_3d_last(ncid, "ZDR_COL_DEPTH", zdr_col_rad, ny_zc, nx_zc);
        has_goes    = read_var_2d_or_3d_last(ncid, "goes_ir_bt", goes_rad, ny_gb, nx_gb) ||
                      read_var_2d_or_3d_last(ncid, "goes_bt", goes_rad, ny_gb, nx_gb) ||
                      read_var_2d_or_3d_last(ncid, "ir_bt", goes_rad, ny_gb, nx_gb);
        nc_close(ncid);
    }

    if (!has_z || !has_lat || !has_lon || z_vec.empty()) {
        std::cerr << "[ECHO GriddedDA] Missing z/lat/lon coordinates in: " << path << "\n";
        return false;
    }

    const bool uv_avail = has_u && has_v && nz_u > 0 && ny_u > 0 && nx_u > 0 &&
                          nz_u == nz_v && ny_u == ny_v && nx_u == nx_v;
    const bool w_avail  = has_w && nz_w > 0 && ny_w > 0 && nx_w > 0;
    const bool r_avail  = has_dbz && nz_r > 0 && ny_r > 0 && nx_r > 0;
    if (!uv_avail && !w_avail && !r_avail) {
        std::cerr << "[ECHO GriddedDA] No u/v/w or reflectivity fields found in: " << path << "\n";
        return false;
    }

    // Determine primary horizontal/vertical radar grid dimensions
    int nz_g = 0, ny_g = 0, nx_g = 0;
    if (uv_avail) {
        nz_g = nz_u; ny_g = ny_u; nx_g = nx_u;
    } else if (w_avail) {
        nz_g = nz_w; ny_g = ny_w; nx_g = nx_w;
    } else {
        nz_g = nz_r; ny_g = ny_r; nx_g = nx_r;
    }
    const int nz_eff = std::min(nz_g, static_cast<int>(z_vec.size()));
    if (nz_eff <= 0 || ny_g < 2 || nx_g < 2) return false;

    const bool uv_on_grid  = uv_avail && (nz_u >= nz_eff && ny_u == ny_g && nx_u == nx_g);
    const bool w_on_grid   = w_avail  && (nz_w >= nz_eff && ny_w == ny_g && nx_w == nx_g);
    const bool sup_on_grid = has_sup  && (nz_s >= nz_eff && ny_s == ny_g && nx_s == nx_g);
    const bool dbz_on_grid = r_avail  && (nz_r >= nz_eff && ny_r == ny_g && nx_r == nx_g);
    const bool zdr_col_ok  = has_zdr_col && (ny_zc == ny_g && nx_zc == nx_g);
    const bool goes_ok     = has_goes    && (ny_gb == ny_g && nx_gb == nx_g);

    // Sort radar z indices ascending (handles both ascending and descending z coordinates cleanly)
    std::vector<int> z_ord(nz_eff);
    std::iota(z_ord.begin(), z_ord.end(), 0);
    std::sort(z_ord.begin(), z_ord.end(), [&](int a, int b) { return z_vec[a] < z_vec[b]; });

    // Build exact inverse-bilinear horizontal quad map from radar (lat, lon) onto ECHO (ny, nx)
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const size_t n2_echo = static_cast<size_t>(ny) * static_cast<size_t>(nx);
    const size_t n3_echo = static_cast<size_t>(nz) * n2_echo;

    std::vector<RadarHorizCellMap> cell_map;
    build_radar_horiz_map(grid, ny_g, nx_g, lat_vec, lon_vec, cell_map);

    auto h_zs    = grid.host_z_s();
    auto h_zw    = grid.host_z_w();
    auto h_lon   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
    auto h_thbar = ref.host_theta_bar();
    auto h_pibar = ref.host_pi_bar();
    auto h_rho   = ref.host_rho_bar();

    // Helper: radar support class at (kr, j, i) -> {0, 1, 2}
    auto get_rad_sup = [&](int kr, int jr, int ir) -> int {
        const size_t rid = (static_cast<size_t>(kr) * ny_g + jr) * nx_g + ir;
        if (sup_on_grid) {
            const float sv = sup_rad[rid];
            if (!std::isfinite(sv) || sv <= 0.0f) return 0;
            return std::min(2, static_cast<int>(std::lround(sv)));
        }
        // Backend without support_class: default to 2 wherever wind is valid
        if (uv_on_grid && is_valid_wind_val(u_rad[rid]) && is_valid_wind_val(v_rad[rid])) return 2;
        if (w_on_grid && is_valid_wind_val(w_rad[rid])) return 2;
        return 0;
    };

    // Helper: masked bilinear horizontal sample of (u, v) at radar level kr
    // Strict zero-bleed rule: if nearest radar corner has support_class == 0, returns invalid!
    auto sample_uv_horiz = [&](int kr, const RadarHorizCellMap& cm,
                               double& u_out, double& v_out, int& sup_out) -> bool {
        if (!uv_on_grid || !cm.valid) return false;
        const int cj[4] = {cm.jr, cm.jr, cm.jr + 1, cm.jr + 1};
        const int ci[4] = {cm.ir, cm.ir + 1, cm.ir, cm.ir + 1};
        const double bw[4] = {
            (1.0 - cm.tx) * (1.0 - cm.ty),
            cm.tx * (1.0 - cm.ty),
            (1.0 - cm.tx) * cm.ty,
            cm.tx * cm.ty
        };
        const int near_q = ((cm.ty >= 0.5) ? 2 : 0) + ((cm.tx >= 0.5) ? 1 : 0);
        const int sup_near = get_rad_sup(kr, cj[near_q], ci[near_q]);
        if (sup_near <= 0) return false;

        double wsum = 0.0, usum = 0.0, vsum = 0.0;
        for (int q = 0; q < 4; ++q) {
            if (bw[q] <= 0.0) continue;
            if (get_rad_sup(kr, cj[q], ci[q]) <= 0) continue;
            const size_t rid = (static_cast<size_t>(kr) * ny_g + cj[q]) * nx_g + ci[q];
            if (!is_valid_wind_val(u_rad[rid]) || !is_valid_wind_val(v_rad[rid])) continue;
            wsum += bw[q];
            usum += bw[q] * static_cast<double>(u_rad[rid]);
            vsum += bw[q] * static_cast<double>(v_rad[rid]);
        }
        if (wsum <= 1.0e-12) return false;
        u_out = usum / wsum;
        v_out = vsum / wsum;
        sup_out = sup_near;
        return true;
    };

    // Helper: masked bilinear horizontal sample of w at radar level kr
    auto sample_w_horiz = [&](int kr, const RadarHorizCellMap& cm,
                              double& w_out, int& sup_out) -> bool {
        if (!w_on_grid || !cm.valid) return false;
        const int cj[4] = {cm.jr, cm.jr, cm.jr + 1, cm.jr + 1};
        const int ci[4] = {cm.ir, cm.ir + 1, cm.ir, cm.ir + 1};
        const double bw[4] = {
            (1.0 - cm.tx) * (1.0 - cm.ty),
            cm.tx * (1.0 - cm.ty),
            (1.0 - cm.tx) * cm.ty,
            cm.tx * cm.ty
        };
        const int near_q = ((cm.ty >= 0.5) ? 2 : 0) + ((cm.tx >= 0.5) ? 1 : 0);
        const int sup_near = get_rad_sup(kr, cj[near_q], ci[near_q]);
        if (sup_near <= 0) return false;

        double wsum = 0.0, vsum = 0.0;
        for (int q = 0; q < 4; ++q) {
            if (bw[q] <= 0.0) continue;
            if (get_rad_sup(kr, cj[q], ci[q]) <= 0) continue;
            const size_t rid = (static_cast<size_t>(kr) * ny_g + cj[q]) * nx_g + ci[q];
            if (!is_valid_wind_val(w_rad[rid])) continue;
            wsum += bw[q];
            vsum += bw[q] * static_cast<double>(w_rad[rid]);
        }
        if (wsum <= 1.0e-12) return false;
        w_out = vsum / wsum;
        sup_out = sup_near;
        return true;
    };

    // Exact flat-MSL -> ECHO SLEVE vertical bracket lookup
    const double z_rad_min = static_cast<double>(z_vec[z_ord.front()]);
    const double z_rad_max = static_cast<double>(z_vec[z_ord.back()]);
    auto find_z_bracket = [&](double z_e, int& idx_lo, int& idx_hi, double& az) -> bool {
        if (nz_eff == 1) {
            if (std::abs(z_e - z_rad_min) > 500.0) return false;
            idx_lo = idx_hi = z_ord[0];
            az = 0.0;
            return true;
        }
        if (z_e < z_rad_min - 1.0e-3 || z_e > z_rad_max + 1.0e-3) return false;
        const double zc = std::max(z_rad_min, std::min(z_rad_max, z_e));
        int lo = 0, hi = nz_eff - 1;
        while (hi - lo > 1) {
            int mid = (lo + hi) / 2;
            if (static_cast<double>(z_vec[z_ord[mid]]) <= zc) lo = mid;
            else hi = mid;
        }
        idx_lo = z_ord[lo];
        idx_hi = z_ord[hi];
        const double z0 = static_cast<double>(z_vec[idx_lo]);
        const double z1 = static_cast<double>(z_vec[idx_hi]);
        az = (z1 > z0 + 1.0e-6) ? std::max(0.0, std::min(1.0, (zc - z0) / (z1 - z0))) : 0.0;
        return true;
    };

    // ------------------------------------------------------------------------
    // Stage 1: Interpolate 3D (u, v) on ECHO scalar levels z_s, w on half-levels z_w
    //          (plus w_ana_s on scalar levels for updraft-core balance), with strict
    //          subterranean (z_msl < h_topo) and support_class == 0 masking.
    // ------------------------------------------------------------------------
    std::vector<double> u_ana_s(n3_echo, 0.0), v_ana_s(n3_echo, 0.0), w_ana_s(n3_echo, 0.0);
    std::vector<uint8_t> sup_uv_s(n3_echo, 0);
    std::vector<uint8_t> sup_ws_s(n3_echo, 0);

    const size_t n3_w = static_cast<size_t>(nz + 1) * n2_echo;
    std::vector<double> w_ana_w(n3_w, 0.0);
    std::vector<uint8_t> sup_w_w(n3_w, 0);

    if (uv_on_grid || w_on_grid) {
        for (int j = 0; j < ny; ++j) {
            const int gj = j + ng;
            for (int i = 0; i < nx; ++i) {
                const int gi = i + ng;
                const size_t cid = static_cast<size_t>(j) * nx + i;
                const RadarHorizCellMap& cm = cell_map[cid];
                if (!cm.valid) continue;

                const double h_topo = static_cast<double>(h_zw(0, gj, gi));
                const double lon_deg = static_cast<double>(h_lon(gj, gi));

                // Scalar levels k = 0 .. nz - 1 -> (u, v) and scalar w_ana_s
                for (int k = 0; k < nz; ++k) {
                    const double z_e = static_cast<double>(h_zs(k, gj, gi));
                    if (z_e <= h_topo + 1.0e-3) continue;
                    int klo = 0, khi = 0;
                    double az = 0.0;
                    if (!find_z_bracket(z_e, klo, khi, az)) continue;
                    const bool lo_above = static_cast<double>(z_vec[klo]) >= h_topo - 1.0e-3;
                    const bool hi_above = static_cast<double>(z_vec[khi]) >= h_topo - 1.0e-3;
                    const bool near_hi = (az >= 0.5);
                    const size_t eid = (static_cast<size_t>(k) * ny + j) * nx + i;

                    if (uv_on_grid) {
                        double ulo = 0.0, vlo = 0.0, uhi = 0.0, vhi = 0.0;
                        int slo = 0, shi = 0;
                        const bool ok_lo = lo_above && sample_uv_horiz(klo, cm, ulo, vlo, slo);
                        const bool ok_hi = hi_above && sample_uv_horiz(khi, cm, uhi, vhi, shi);
                        bool ok = false;
                        double ue = 0.0, vn = 0.0;
                        int eff_s = 0;
                        if (near_hi && ok_hi) {
                            ok = true;
                            eff_s = shi;
                            ue = ok_lo ? ((1.0 - az) * ulo + az * uhi) : uhi;
                            vn = ok_lo ? ((1.0 - az) * vlo + az * vhi) : vhi;
                        } else if (!near_hi && ok_lo) {
                            ok = true;
                            eff_s = slo;
                            ue = ok_hi ? ((1.0 - az) * ulo + az * uhi) : ulo;
                            vn = ok_hi ? ((1.0 - az) * vlo + az * vhi) : vlo;
                        }
                        if (ok && eff_s > 0) {
                            double ug = ue, vg = vn;
                            if (grid.cfg.enable_map_factors) {
                                grid.proj.earth_to_grid_wind(ue, vn, lon_deg, ug, vg);
                            }
                            u_ana_s[eid] = ug;
                            v_ana_s[eid] = vg;
                            sup_uv_s[eid] = static_cast<uint8_t>(eff_s);
                        }
                    }

                    if (w_on_grid) {
                        double wlo = 0.0, whi = 0.0;
                        int slo = 0, shi = 0;
                        const bool ok_lo = lo_above && sample_w_horiz(klo, cm, wlo, slo);
                        const bool ok_hi = hi_above && sample_w_horiz(khi, cm, whi, shi);
                        if (near_hi && ok_hi && shi > 0) {
                            w_ana_s[eid] = ok_lo ? ((1.0 - az) * wlo + az * whi) : whi;
                            sup_ws_s[eid] = static_cast<uint8_t>(shi);
                        } else if (!near_hi && ok_lo && slo > 0) {
                            w_ana_s[eid] = ok_hi ? ((1.0 - az) * wlo + az * whi) : wlo;
                            sup_ws_s[eid] = static_cast<uint8_t>(slo);
                        }
                    }
                }

                // Vertical velocity half-levels k = 1 .. nz - 1 (k = 0 ground BC and k = nz rigid lid untouched)
                if (w_on_grid) {
                    for (int k = 1; k < nz; ++k) {
                        const double z_e = static_cast<double>(h_zw(k, gj, gi));
                        if (z_e <= h_topo + 1.0e-3) continue;
                        int klo = 0, khi = 0;
                        double az = 0.0;
                        if (!find_z_bracket(z_e, klo, khi, az)) continue;
                        const bool lo_above = static_cast<double>(z_vec[klo]) >= h_topo - 1.0e-3;
                        const bool hi_above = static_cast<double>(z_vec[khi]) >= h_topo - 1.0e-3;
                        const bool near_hi = (az >= 0.5);

                        double wlo = 0.0, whi = 0.0;
                        int slo = 0, shi = 0;
                        const bool ok_lo = lo_above && sample_w_horiz(klo, cm, wlo, slo);
                        const bool ok_hi = hi_above && sample_w_horiz(khi, cm, whi, shi);
                        const size_t wid = (static_cast<size_t>(k) * ny + j) * nx + i;
                        if (near_hi && ok_hi && shi > 0) {
                            w_ana_w[wid] = ok_lo ? ((1.0 - az) * wlo + az * whi) : whi;
                            sup_w_w[wid] = static_cast<uint8_t>(shi);
                        } else if (!near_hi && ok_lo && slo > 0) {
                            w_ana_w[wid] = ok_hi ? ((1.0 - az) * wlo + az * whi) : wlo;
                            sup_w_w[wid] = static_cast<uint8_t>(slo);
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 2: Compute smooth cosine edge taper (2-3 cells inside support > 0)
    //          and combine with support-class weights.
    // ------------------------------------------------------------------------
    std::vector<double> taper_uv_s(n3_echo, 0.0);
    std::vector<double> weight_uv_s(n3_echo, 0.0);
    std::vector<double> taper_ws_s(n3_echo, 0.0);
    std::vector<double> weight_w_w(n3_w, 0.0);

    const double w_uv_2 = std::max(0.0, std::min(1.0, gcfg.w_uv_2plus));
    const double w_uv_1 = std::max(0.0, std::min(1.0, gcfg.w_uv_1dir));
    const double w_w_2  = std::max(0.0, std::min(1.0, gcfg.w_w_2plus));
    const double w_w_1  = std::max(0.0, std::min(1.0, gcfg.w_w_1dir));

    if (uv_on_grid) {
        for (int k = 0; k < nz; ++k) {
            const size_t off = static_cast<size_t>(k) * n2_echo;
            compute_support_edge_taper_2d(sup_uv_s.data() + off, ny, nx, gcfg.edge_taper_cells,
                                          taper_uv_s.data() + off);
            for (int j = 0; j < ny; ++j) {
                const int gj = j + ng;
                for (int i = 0; i < nx; ++i) {
                    const int gi = i + ng;
                    const size_t id = static_cast<size_t>(j) * nx + i;
                    const uint8_t s = sup_uv_s[off + id];
                    if (s == 0) continue;
                    // Strict PBL z_agl wind floor ramp: 0 below 400 m AGL, linear 400..800 m, 1.0 above 800 m
                    // so Stage-1 radar winds never overwrite k=0 surface winds!
                    const double z_agl = static_cast<double>(h_zs(k, gj, gi) - h_zw(0, gj, gi));
                    const double w_z_floor = std::max(0.0, std::min(1.0, (z_agl - 400.0) / 400.0));
                    if (s >= 2) {
                        weight_uv_s[off + id] = taper_uv_s[off + id] * w_uv_2 * w_z_floor;
                        ++st.n_sup2_cells;
                        if (weight_uv_s[off + id] > 0.0) ++st.n_uv_cells;
                    } else if (s == 1) {
                        weight_uv_s[off + id] = taper_uv_s[off + id] * w_uv_1 * w_z_floor;
                        ++st.n_sup1_cells;
                        if (weight_uv_s[off + id] > 0.0) ++st.n_uv_cells;
                    }
                }
            }
        }
    }

    if (w_on_grid) {
        for (int k = 0; k < nz; ++k) {
            const size_t off = static_cast<size_t>(k) * n2_echo;
            compute_support_edge_taper_2d(sup_ws_s.data() + off, ny, nx, gcfg.edge_taper_cells,
                                          taper_ws_s.data() + off);
        }
        std::vector<double> tmp_taper(n2_echo, 0.0);
        for (int k = 1; k < nz; ++k) {
            const size_t off = static_cast<size_t>(k) * n2_echo;
            compute_support_edge_taper_2d(sup_w_w.data() + off, ny, nx, gcfg.edge_taper_cells,
                                          tmp_taper.data());
            for (int j = 0; j < ny; ++j) {
                const int gj = j + ng;
                for (int i = 0; i < nx; ++i) {
                    const int gi = i + ng;
                    const size_t id = static_cast<size_t>(j) * nx + i;
                    const uint8_t s = sup_w_w[off + id];
                    if (s == 0) continue;
                    const double z_agl_w = static_cast<double>(h_zw(k, gj, gi) - h_zw(0, gj, gi));
                    const double w_z_floor = std::max(0.0, std::min(1.0, (z_agl_w - 400.0) / 400.0));
                    if (s >= 2) {
                        weight_w_w[off + id] = tmp_taper[id] * w_w_2 * w_z_floor;
                        if (weight_w_w[off + id] > 0.0) ++st.n_w_levels;
                    } else if (s == 1) {
                        weight_w_w[off + id] = tmp_taper[id] * w_w_1 * w_z_floor;
                        if (weight_w_w[off + id] > 0.0) ++st.n_w_levels;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3: Map optional reflectivity, dual-pol, ZDR column depth, GOES IR
    //          onto ECHO interior grid for dual-pol P3 nudging & updraft balance.
    // ------------------------------------------------------------------------
    std::vector<float> e_dbz(dbz_on_grid ? n3_echo : 0, -9999.0f);
    std::vector<float> e_dbz_raw(dbz_on_grid ? n3_echo : 0, -9999.0f);
    std::vector<float> e_zdr((dbz_on_grid && has_zdr) ? n3_echo : 0, 0.0f);
    std::vector<float> e_kdp((dbz_on_grid && has_kdp) ? n3_echo : 0, 0.0f);
    std::vector<float> e_rho((dbz_on_grid && has_rhohv) ? n3_echo : 0, 0.98f);
    std::vector<uint8_t> col_cov(dbz_on_grid ? n2_echo : 0, 0);
    std::vector<uint8_t> col_echo(dbz_on_grid ? n2_echo : 0, 0);
    std::vector<float> col_zdr_col(n2_echo, -9999.0f);
    std::vector<float> col_goes_bt(n2_echo, -9999.0f);

    // 2D fields (zdr_col_depth, goes_ir_bt) via exact HorizCellMap
    if (zdr_col_ok || goes_ok) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const size_t cid = static_cast<size_t>(j) * nx + i;
                const RadarHorizCellMap& cm = cell_map[cid];
                if (!cm.valid) continue;
                const int cj[4] = {cm.jr, cm.jr, cm.jr + 1, cm.jr + 1};
                const int ci[4] = {cm.ir, cm.ir + 1, cm.ir, cm.ir + 1};
                const double bw[4] = {
                    (1.0 - cm.tx) * (1.0 - cm.ty),
                    cm.tx * (1.0 - cm.ty),
                    (1.0 - cm.tx) * cm.ty,
                    cm.tx * cm.ty
                };
                if (zdr_col_ok) {
                    double wsum = 0.0, vsum = 0.0;
                    for (int q = 0; q < 4; ++q) {
                        const float v = zdr_col_rad[static_cast<size_t>(cj[q]) * nx_g + ci[q]];
                        if (is_valid_meters_val(v)) {
                            wsum += bw[q];
                            vsum += bw[q] * static_cast<double>(v);
                        }
                    }
                    if (wsum > 1.0e-12) col_zdr_col[cid] = static_cast<float>(vsum / wsum);
                }
                if (goes_ok) {
                    double wsum = 0.0, vsum = 0.0;
                    for (int q = 0; q < 4; ++q) {
                        const float bt = goes_rad[static_cast<size_t>(cj[q]) * nx_g + ci[q]];
                        if (std::isfinite(bt) && bt > 160.0f && bt < 340.0f) {
                            wsum += bw[q];
                            vsum += bw[q] * static_cast<double>(bt);
                        }
                    }
                    if (wsum > 1.0e-12) col_goes_bt[cid] = static_cast<float>(vsum / wsum);
                }
            }
        }
    }

    // 3D reflectivity & dual-pol onto ECHO scalar grid (nearest-valid corner via HorizCellMap
    // so coarse radar -> fine ECHO has zero gaps, preserving sharp storm edges & -9999 nulls)
    if (dbz_on_grid) {
        for (int j = 0; j < ny; ++j) {
            const int gj = j + ng;
            for (int i = 0; i < nx; ++i) {
                const int gi = i + ng;
                const size_t cid = static_cast<size_t>(j) * nx + i;
                const RadarHorizCellMap& cm = cell_map[cid];
                if (!cm.valid) continue;

                const int jn = cm.jr + ((cm.ty >= 0.5) ? 1 : 0);
                const int in = cm.ir + ((cm.tx >= 0.5) ? 1 : 0);
                const double h_topo = static_cast<double>(h_zw(0, gj, gi));

                for (int kr_i = 0; kr_i < nz_eff; ++kr_i) {
                    const int kr = z_ord[kr_i];
                    const float zdbz = dbz_rad[(static_cast<size_t>(kr) * ny_g + jn) * nx_g + in];
                    if (!std::isfinite(zdbz) || zdbz <= -900.0f || zdbz >= 900.0f) continue;
                    col_cov[cid] = 1;
                    if (zdbz > -50.0f) col_echo[cid] = 1;
                }

                for (int k = 0; k < nz; ++k) {
                    const double z_e = static_cast<double>(h_zs(k, gj, gi));
                    if (z_e <= h_topo + 50.0) continue;
                    int klo = 0, khi = 0;
                    double az = 0.0;
                    if (!find_z_bracket(z_e, klo, khi, az)) continue;
                    const int kn = (az >= 0.5) ? khi : klo;
                    if (static_cast<double>(z_vec[kn]) < h_topo - 1.0e-3) continue;
                    if (std::abs(static_cast<double>(z_vec[kn]) - z_e) > 1200.0) continue;

                    const size_t rid = (static_cast<size_t>(kn) * ny_g + jn) * nx_g + in;
                    const float zdbz = dbz_rad[rid];
                    if (!std::isfinite(zdbz) || zdbz <= -900.0f || zdbz >= 900.0f) continue;
                    const size_t eid = (static_cast<size_t>(k) * ny + j) * nx + i;
                    if (zdbz > -150.0f) e_dbz_raw[eid] = zdbz;
                    if (zdbz < static_cast<float>(gcfg.min_dbz)) continue;

                    e_dbz[eid] = zdbz;
                    if (has_zdr && is_valid_radar_val(zdr_rad[rid]))     e_zdr[eid] = zdr_rad[rid];
                    if (has_kdp && is_valid_radar_val(kdp_rad[rid]))     e_kdp[eid] = kdp_rad[rid];
                    if (has_rhohv && is_valid_radar_val(rhohv_rad[rid])) e_rho[eid] = rhohv_rad[rid];
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 4: Apply C-grid staggered (u, v, w) mean increments (exact spread preservation
    //          for n_ens >= 2, bit-exact sup==0 invariance before Helmholtz projection)
    // ------------------------------------------------------------------------
    const bool any_wind = (st.n_uv_cells > 0 || st.n_w_levels > 0);
    if (any_wind) {
        auto h_u = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.u);
        auto h_v = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.v);
        auto h_w = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.w);

        const double max_duv = std::max(0.0, gcfg.max_duv_ms);
        const double max_dw  = std::max(0.0, gcfg.max_dw_ms);
        const bool per_x = (grid.cfg.bc_x == BoundaryType::Periodic);
        const bool per_y = (grid.cfg.bc_y == BoundaryType::Periodic);
        const double inv_ne = 1.0 / static_cast<double>(std::max(1, ne));

        // Project ONLY the DA wind increment (du, dv, dw) when Helmholtz is active
        // (for both n_ens == 1 and n_ens >= 2: 100% spread preservation + zero background PBL recoil!).
        const bool do_helm = (helm != nullptr && gcfg.enable_helmholtz_project);
        const int ny_tot = grid.cfg.ny_tot();
        const int nx_tot = grid.cfg.nx_tot();
        HostView3D<Real> h_du_raw, h_dv_raw, h_dw_raw;
        if (do_helm) {
            h_du_raw = HostView3D<Real>("gda.du_raw", nz, ny_tot, nx_tot + 1);
            h_dv_raw = HostView3D<Real>("gda.dv_raw", nz, ny_tot + 1, nx_tot);
            h_dw_raw = HostView3D<Real>("gda.dw_raw", nz + 1, ny_tot, nx_tot);
            Kokkos::deep_copy(h_du_raw, Real(0.0));
            Kokkos::deep_copy(h_dv_raw, Real(0.0));
            Kokkos::deep_copy(h_dw_raw, Real(0.0));
        }

        // U-faces: interior faces require BOTH adjacent cells supported -> bit-exact sup==0 invariance.
        // Confidence-weighted face average keeps sup>=2 multi-radar faces strictly obs-dominated,
        // while CMRA V3.1 guarded two-way prior blend operates STRICTLY on support_class == 1 gaps!
        const bool do_sup1_blend = gcfg.enable_sup1_prior_blend;
        const double sup1_alpha  = std::max(0.0, std::min(1.0, gcfg.sup1_prior_blend_alpha));
        const double sup1_guard  = std::max(1.0, gcfg.sup1_max_prior_diff_ms);
        if (st.n_uv_cells > 0) {
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const int gj = j + ng;
                    for (int i = 0; i <= nx; ++i) {
                        const int gi = i + ng;
                        double wf = 0.0, ua = 0.0;
                        uint8_t sup_face = 0;
                        if (i > 0 && i < nx) {
                            const size_t idL = (static_cast<size_t>(k) * ny + j) * nx + (i - 1);
                            const size_t idR = idL + 1;
                            const double wL = weight_uv_s[idL], wR = weight_uv_s[idR];
                            if (wL > 0.0 && wR > 0.0) {
                                wf = 0.5 * (wL + wR);
                                ua = (wL * u_ana_s[idL] + wR * u_ana_s[idR]) / (wL + wR);
                                sup_face = std::max(sup_uv_s[idL], sup_uv_s[idR]);
                            }
                        } else if (per_x) {
                            const size_t idL = (static_cast<size_t>(k) * ny + j) * nx + (nx - 1);
                            const size_t idR = (static_cast<size_t>(k) * ny + j) * nx + 0;
                            const double wL = weight_uv_s[idL], wR = weight_uv_s[idR];
                            if (wL > 0.0 && wR > 0.0) {
                                wf = 0.5 * (wL + wR);
                                ua = (wL * u_ana_s[idL] + wR * u_ana_s[idR]) / (wL + wR);
                                sup_face = std::max(sup_uv_s[idL], sup_uv_s[idR]);
                            }
                        } else {
                            const int ci_b = (i == 0) ? 0 : (nx - 1);
                            const size_t idB = (static_cast<size_t>(k) * ny + j) * nx + ci_b;
                            if (weight_uv_s[idB] > 0.0) {
                                wf = weight_uv_s[idB];
                                ua = u_ana_s[idB];
                                sup_face = sup_uv_s[idB];
                            }
                        }
                        if (wf <= 0.0) continue;

                        double u_bg = 0.0;
                        for (int e = 0; e < ne; ++e) u_bg += static_cast<double>(h_u(e, k, gj, gi));
                        u_bg *= inv_ne;
                        double ua_eff = ua;
                        if (sup_face == 1 && do_sup1_blend) {
                            bool was_guarded = false;
                            ua_eff = ffsl::cmra_sup1_guarded_prior_blend(
                                ua, u_bg, sup_face, sup1_alpha, sup1_guard, &was_guarded);
                            ++st.n_sup1_prior_blended;
                            if (was_guarded) ++st.n_sup1_guarded;
                        }
                        const double innov = std::max(-max_duv, std::min(max_duv, ua_eff - u_bg));
                        const double du = wf * innov;
                        st.max_duv_applied = std::max(st.max_duv_applied, std::abs(du));
                        if (sup_face >= 2) st.max_duv_sup2 = std::max(st.max_duv_sup2, std::abs(du));
                        else if (sup_face == 1) st.max_duv_sup1 = std::max(st.max_duv_sup1, std::abs(du));

                        if (do_helm) {
                            h_du_raw(k, gj, gi) = static_cast<Real>(du);
                        } else {
                            for (int e = 0; e < ne; ++e) {
                                h_u(e, k, gj, gi) += static_cast<Real>(du);
                            }
                        }
                    }
                }
            }

            // V-faces: symmetric confidence-weighted C-grid staggering + guarded sup==1 prior blend
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j <= ny; ++j) {
                    const int gj = j + ng;
                    for (int i = 0; i < nx; ++i) {
                        const int gi = i + ng;
                        double wf = 0.0, va = 0.0;
                        uint8_t sup_face = 0;
                        if (j > 0 && j < ny) {
                            const size_t idS = (static_cast<size_t>(k) * ny + (j - 1)) * nx + i;
                            const size_t idN = idS + static_cast<size_t>(nx);
                            const double wS = weight_uv_s[idS], wN = weight_uv_s[idN];
                            if (wS > 0.0 && wN > 0.0) {
                                wf = 0.5 * (wS + wN);
                                va = (wS * v_ana_s[idS] + wN * v_ana_s[idN]) / (wS + wN);
                                sup_face = std::max(sup_uv_s[idS], sup_uv_s[idN]);
                            }
                        } else if (per_y) {
                            const size_t idS = (static_cast<size_t>(k) * ny + (ny - 1)) * nx + i;
                            const size_t idN = (static_cast<size_t>(k) * ny + 0) * nx + i;
                            const double wS = weight_uv_s[idS], wN = weight_uv_s[idN];
                            if (wS > 0.0 && wN > 0.0) {
                                wf = 0.5 * (wS + wN);
                                va = (wS * v_ana_s[idS] + wN * v_ana_s[idN]) / (wS + wN);
                                sup_face = std::max(sup_uv_s[idS], sup_uv_s[idN]);
                            }
                        } else {
                            const int cj_b = (j == 0) ? 0 : (ny - 1);
                            const size_t idB = (static_cast<size_t>(k) * ny + cj_b) * nx + i;
                            if (weight_uv_s[idB] > 0.0) {
                                wf = weight_uv_s[idB];
                                va = v_ana_s[idB];
                                sup_face = sup_uv_s[idB];
                            }
                        }
                        if (wf <= 0.0) continue;

                        double v_bg = 0.0;
                        for (int e = 0; e < ne; ++e) v_bg += static_cast<double>(h_v(e, k, gj, gi));
                        v_bg *= inv_ne;
                        double va_eff = va;
                        if (sup_face == 1 && do_sup1_blend) {
                            bool was_guarded = false;
                            va_eff = ffsl::cmra_sup1_guarded_prior_blend(
                                va, v_bg, sup_face, sup1_alpha, sup1_guard, &was_guarded);
                            ++st.n_sup1_prior_blended;
                            if (was_guarded) ++st.n_sup1_guarded;
                        }
                        const double innov = std::max(-max_duv, std::min(max_duv, va_eff - v_bg));
                        const double dv = wf * innov;
                        st.max_duv_applied = std::max(st.max_duv_applied, std::abs(dv));
                        if (sup_face >= 2) st.max_duv_sup2 = std::max(st.max_duv_sup2, std::abs(dv));
                        else if (sup_face == 1) st.max_duv_sup1 = std::max(st.max_duv_sup1, std::abs(dv));

                        if (do_helm) {
                            h_dv_raw(k, gj, gi) = static_cast<Real>(dv);
                        } else {
                            for (int e = 0; e < ne; ++e) {
                                h_v(e, k, gj, gi) += static_cast<Real>(dv);
                            }
                        }
                    }
                }
            }
        }

        // W half-levels: strictly interior k = 1 .. nz - 1 (k=0 ground BC & k=nz rigid lid preserved)
        if (st.n_w_levels > 0) {
            for (int k = 1; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const int gj = j + ng;
                    for (int i = 0; i < nx; ++i) {
                        const int gi = i + ng;
                        const size_t wid = (static_cast<size_t>(k) * ny + j) * nx + i;
                        const double ww = weight_w_w[wid];
                        if (ww <= 0.0) continue;

                        double w_bg = 0.0;
                        for (int e = 0; e < ne; ++e) w_bg += static_cast<double>(h_w(e, k, gj, gi));
                        w_bg *= inv_ne;
                        const double innov = std::max(-max_dw, std::min(max_dw, w_ana_w[wid] - w_bg));
                        const double dw = ww * innov;
                        st.max_dw_applied = std::max(st.max_dw_applied, std::abs(dw));

                        if (do_helm) {
                            h_dw_raw(k, gj, gi) = static_cast<Real>(dw);
                        } else {
                            for (int e = 0; e < ne; ++e) {
                                h_w(e, k, gj, gi) += static_cast<Real>(dw);
                            }
                        }
                    }
                }
            }
        }

        // SLEVE Sturm-Liouville Helmholtz continuity projection STRICTLY on DA wind increment (du, dv, dw)
        if (do_helm) {
            auto s_u0 = Kokkos::subview(state.u, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_v0 = Kokkos::subview(state.v, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_w0 = Kokkos::subview(state.w, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);

            // Save member 0 background into independent host buffers (h_u/h_v/h_w alias state on HostSpace!)
            HostView3D<Real> h_u0_bg("gda.u0_bg", nz, ny_tot, nx_tot + 1);
            HostView3D<Real> h_v0_bg("gda.v0_bg", nz, ny_tot + 1, nx_tot);
            HostView3D<Real> h_w0_bg("gda.w0_bg", nz + 1, ny_tot, nx_tot);
            Kokkos::deep_copy(h_u0_bg, s_u0);
            Kokkos::deep_copy(h_v0_bg, s_v0);
            Kokkos::deep_copy(h_w0_bg, s_w0);

            Kokkos::deep_copy(s_u0, h_du_raw);
            Kokkos::deep_copy(s_v0, h_dv_raw);
            Kokkos::deep_copy(s_w0, h_dw_raw);

            Grid grid_m1 = grid;
            grid_m1.cfg.n_ens = 1;
            auto pst = ffsl::sturm_liouville_continuity_project(
                grid_m1, ref, *helm, state, gcfg.projection_dt_s, ext_rhs, ext_dphi);
            st.div_norm_before  = pst.div_norm_before;
            st.div_norm_after   = pst.div_norm_after;
            st.max_helm_rel_res = pst.max_helm_rel_res;
            st.max_slip_err     = pst.max_slip_err;

            HostView3D<Real> h_du_proj("gda.du_proj", nz, ny_tot, nx_tot + 1);
            HostView3D<Real> h_dv_proj("gda.dv_proj", nz, ny_tot + 1, nx_tot);
            HostView3D<Real> h_dw_proj("gda.dw_proj", nz + 1, ny_tot, nx_tot);
            Kokkos::deep_copy(h_du_proj, s_u0);
            Kokkos::deep_copy(h_dv_proj, s_v0);
            Kokkos::deep_copy(h_dw_proj, s_w0);

            // Restore member 0 original background before adding projected increment identically to all members
            for (int k = 0; k < nz; ++k)
                for (int gj = 0; gj < ny_tot; ++gj)
                    for (int gi = 0; gi <= nx_tot; ++gi)
                        h_u(0, k, gj, gi) = h_u0_bg(k, gj, gi);
            for (int k = 0; k < nz; ++k)
                for (int gj = 0; gj <= ny_tot; ++gj)
                    for (int gi = 0; gi < nx_tot; ++gi)
                        h_v(0, k, gj, gi) = h_v0_bg(k, gj, gi);
            for (int k = 0; k <= nz; ++k)
                for (int gj = 0; gj < ny_tot; ++gj)
                    for (int gi = 0; gi < nx_tot; ++gi)
                        h_w(0, k, gj, gi) = h_w0_bg(k, gj, gi);

            for (int k = 0; k < nz; ++k) {
                for (int gj = ng; gj < ng + ny; ++gj) {
                    for (int gi = ng; gi <= ng + nx; ++gi) {
                        const Real du_p = h_du_proj(k, gj, gi);
                        for (int e = 0; e < ne; ++e) h_u(e, k, gj, gi) += du_p;
                    }
                }
            }
            for (int k = 0; k < nz; ++k) {
                for (int gj = ng; gj <= ng + ny; ++gj) {
                    for (int gi = ng; gi < ng + nx; ++gi) {
                        const Real dv_p = h_dv_proj(k, gj, gi);
                        for (int e = 0; e < ne; ++e) h_v(e, k, gj, gi) += dv_p;
                    }
                }
            }
            for (int k = 0; k <= nz; ++k) {
                for (int gj = ng; gj < ng + ny; ++gj) {
                    for (int gi = ng; gi < ng + nx; ++gi) {
                        if (k == nz) {
                            for (int e = 0; e < ne; ++e) h_w(e, nz, gj, gi) = Real(0.0);
                        } else {
                            const Real dw_p = h_dw_proj(k, gj, gi);
                            for (int e = 0; e < ne; ++e) h_w(e, k, gj, gi) += dw_p;
                        }
                    }
                }
            }
            Kokkos::deep_copy(state.u, h_u);
            Kokkos::deep_copy(state.v, h_v);
            Kokkos::deep_copy(state.w, h_w);
            bc::fill_dynamics_halos(state, grid.cfg);
        } else {
            Kokkos::deep_copy(state.u, h_u);
            Kokkos::deep_copy(state.v, h_v);
            Kokkos::deep_copy(state.w, h_w);
            bc::fill_dynamics_halos(state, grid.cfg);
        }
    }

    // ------------------------------------------------------------------------
    // Stage 5: Dual-pol P3 hydrometeor nudging + Updraft-core thermodynamic balance
    //          (strictly aloft z_agl >= 800 m, sup >= 1,
    //           (zdr_col_depth >= 500 m && dBZ >= 25) || (w_ana >= 1.5 m/s && dBZ >= 20))
    //          + local incremental hydrostatic pi_p balance on modified columns only.
    // ------------------------------------------------------------------------
    const bool need_thermo = dbz_on_grid;
    bool any_moisture_changed = false;
    if (need_thermo) {
        auto h_thp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
        auto h_pip = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.pi_p);
        auto h_qv  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qv);
        auto h_qc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qc);
        auto h_nc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.nc);
        auto h_qr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qr);
        auto h_nr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.nr);
        auto h_qi  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi);
        auto h_qir = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qir);
        auto h_bir = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.bir);
        auto h_ni  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.ni);
        const bool has_2cat      = state.has_p3_2cat();
        const bool has_3mom      = state.has_p3_3mom();
        const bool has_3mom_cat2 = state.has_p3_3mom_cat2();
        HostView4D<StorageReal> h_qi2, h_qir2, h_bir2, h_ni2, h_zi1, h_zi2;
        if (has_2cat) {
            h_qi2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi2);
            h_qir2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qir2);
            h_bir2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.bir2);
            h_ni2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.ni2);
        }
        if (has_3mom) h_zi1 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.zi1);
        if (has_3mom_cat2) h_zi2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.zi2);

        const double w_p3 = std::max(0.0, std::min(1.0, gcfg.p3_nudge_weight));
        const double w_down_d = 0.5;
        const double inv_ne = 1.0 / static_cast<double>(std::max(1, ne));
        bool any_thermo_changed = false;
        auto h_tskin = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t_skin);
        std::vector<double> col_zmin_agl(static_cast<size_t>(ny) * nx, 1.0e9);

        // 5a. Dual-pol aware exact P3 forward-inverse Z-q mapping (1-cat / 2-cat / 3M parity) +
        //     gentle two-sided damping (w_down = 0.5) when dbz_mod > dbz_obs + 10 dBZ + aloft core qv & qc seeding
        if (dbz_on_grid && w_p3 > 0.0) {
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const int gj = j + ng;
                    for (int i = 0; i < nx; ++i) {
                        const int gi = i + ng;
                        const size_t cid = static_cast<size_t>(j) * nx + i;
                        const size_t eid = (static_cast<size_t>(k) * ny + j) * nx + i;
                        const float zdbz = e_dbz[eid];
                        const float zdbz_raw = e_dbz_raw[eid];
                        const bool is_wet = (zdbz >= static_cast<float>(gcfg.min_dbz));
                        const bool is_mrms_cell = (zdbz_raw > -150.0f && zdbz_raw < 900.0f);
                        if (!is_wet && !is_mrms_cell) continue;

                        const double rho_a = std::max(0.1, static_cast<double>(h_rho(k, gj, gi)));
                        const double pi_a  = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                        const double p_pa  = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                        const double z_agl = static_cast<double>(h_zs(k, gj, gi) - h_zw(0, gj, gi));
                        if (is_mrms_cell && z_agl < col_zmin_agl[cid]) {
                            col_zmin_agl[cid] = z_agl;
                        }

                        if (is_wet) {
                            ++st.n_wet_cells;
                            any_moisture_changed = true;
                            const double ze = std::pow(10.0, 0.1 * static_cast<double>(zdbz));
                            const double wa_cell = (w_on_grid && sup_ws_s[eid] >= 1) ? w_ana_s[eid] : 0.0;

                            double thp_m = 0.0, qv_m = 0.0;
                            for (int e = 0; e < ne; ++e) {
                                thp_m += static_cast<double>(h_thp(e, k, gj, gi));
                                qv_m  += static_cast<double>(h_qv(e, k, gj, gi));
                            }
                            thp_m *= inv_ne;
                            qv_m  *= inv_ne;

                            for (int e = 0; e < ne; ++e) {
                                const double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                                double qr_v  = static_cast<double>(static_cast<float>(h_qr(e, k, gj, gi)));
                                double nr_v  = static_cast<double>(static_cast<float>(h_nr(e, k, gj, gi)));
                                double qi_v  = static_cast<double>(static_cast<float>(h_qi(e, k, gj, gi)));
                                double qir_v = static_cast<double>(static_cast<float>(h_qir(e, k, gj, gi)));
                                double bir_v = static_cast<double>(static_cast<float>(h_bir(e, k, gj, gi)));
                                double ni_v  = static_cast<double>(static_cast<float>(h_ni(e, k, gj, gi)));
                                double qc_v  = static_cast<double>(static_cast<float>(h_qc(e, k, gj, gi)));
                                double nc_v  = static_cast<double>(static_cast<float>(h_nc(e, k, gj, gi)));
                                double qi2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_qi2(e, k, gj, gi))) : 0.0;
                                double qir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_qir2(e, k, gj, gi))) : 0.0;
                                double bir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_bir2(e, k, gj, gi))) : 0.0;
                                double ni2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_ni2(e, k, gj, gi))) : 0.0;
                                double zi1_v  = has_3mom ? static_cast<double>(static_cast<float>(h_zi1(e, k, gj, gi))) : 0.0;
                                double zi2_v  = has_3mom_cat2 ? static_cast<double>(static_cast<float>(h_zi2(e, k, gj, gi))) : 0.0;

                                double dbz_mod = -30.0;
                                if (has_3mom) {
                                    const double ql_v = qc_v + qr_v;
                                    double ze_tot = ensemble::compute_p3_rain_ze_mm6_m3(
                                                        static_cast<Real>(rho_a), static_cast<Real>(qr_v), static_cast<Real>(nr_v)) +
                                                    microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                        static_cast<Real>(rho_a), static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                        static_cast<Real>(bir_v), static_cast<Real>(ni_v), static_cast<Real>(zi1_v),
                                                        static_cast<Real>(T_k), static_cast<Real>(ql_v));
                                    if (has_2cat) {
                                        ze_tot += has_3mom_cat2
                                            ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                  static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                                  static_cast<Real>(bir2_v), static_cast<Real>(ni2_v), static_cast<Real>(zi2_v),
                                                  static_cast<Real>(T_k), static_cast<Real>(ql_v))
                                            : ensemble::compute_p3_ice_ze_mm6_m3(
                                                  static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                                  static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                                  static_cast<Real>(T_k), static_cast<Real>(ql_v));
                                    }
                                    dbz_mod = (ze_tot <= 1.0e-3) ? -30.0 : (10.0 * std::log10(ze_tot));
                                } else {
                                    dbz_mod = static_cast<double>(
                                        has_2cat
                                            ? ensemble::compute_p3_reflectivity_dbz(
                                                  static_cast<Real>(rho_a),
                                                  static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                                  static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                  static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                                  static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                                  static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                                  static_cast<Real>(T_k))
                                            : ensemble::compute_p3_reflectivity_dbz(
                                                  static_cast<Real>(rho_a),
                                                  static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                                  static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                  static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                                  static_cast<Real>(T_k)));
                                }

                                double f_rain = std::max(0.0, std::min(1.0, (T_k - 271.15) / 4.0));
                                const bool confirmed_heavy_rain =
                                    (has_zdr && has_kdp && e_kdp[eid] > 0.5f && e_zdr[eid] > 0.8f && T_k > 268.0);
                                if (confirmed_heavy_rain) f_rain = std::max(f_rain, 0.85);
                                const double bb_prox = 1.0 - std::min(1.0, std::abs(T_k - 273.15) / 2.0);
                                const double ze_eff = confirmed_heavy_rain ? ze : (ze * (1.0 - 0.35 * bb_prox));

                                double qr_mp = 0.0, nr_mp = 0.0;
                                radar_p3::invert_ze_to_p3_rain(ze_eff, rho_a, qr_mp, nr_mp);
                                if (has_kdp && e_kdp[eid] > 0.3f && f_rain > 0.5) {
                                    double qr_kdp = std::min(radar_p3::kQMaxHydrometeor,
                                                             1.4e-3 * std::pow(static_cast<double>(e_kdp[eid]), 0.85) / rho_a);
                                    qr_mp = 0.5 * (qr_mp + qr_kdp);
                                }
                                const double f_rain_ze = (f_rain > 0.0) ? std::pow(f_rain, 4.0 / 7.0) : 0.0;
                                const double f_ice_ze  = (f_rain < 1.0) ? std::pow(1.0 - f_rain, 4.0 / 7.0) : 0.0;
                                const double qr_tgt = f_rain_ze * qr_mp;

                                double f_rime = std::max(0.0, std::min(0.95, (static_cast<double>(zdbz) - 25.0) / 30.0));
                                double rho_rime = 300.0 + 500.0 * f_rime;
                                if (has_rhohv && e_rho[eid] < 0.94f && zdbz >= 45.0f) {
                                    f_rime = std::max(f_rime, 0.85);
                                    rho_rime = 800.0;
                                } else if (has_zdr && e_zdr[eid] > 0.5f && zdbz < 35.0f && T_k < 268.0) {
                                    f_rime = std::min(f_rime, 0.15);
                                    rho_rime = 120.0;
                                }
                                double qi_full = 0.0, ni_full = 0.0;
                                radar_p3::invert_ze_to_p3_ice(ze_eff, rho_a, f_rime, qi_full, ni_full,
                                                              rho_rime, T_k, qc_v + qr_v);
                                if (qi_full > radar_p3::kQTiny && f_rain < 1.0) {
                                    const double qi_init = qi_full;
                                    const double dT_anvil = std::max(-40.0, std::min(0.0, T_k - 263.15));
                                    const double t_fac_3m = (1.0 - f_rime) * std::exp(0.15 * dT_anvil) + f_rime;
                                    const double qi_cold_cap = (T_k < 263.15 && f_rime < 0.5)
                                                                   ? std::min(radar_p3::kQMaxHydrometeor, 1.25 * qi_init)
                                                                   : radar_p3::kQMaxHydrometeor;
                                    for (int ic = 0; ic < 2; ++ic) {
                                        const double ni_chk  = radar_p3::diagnose_p3_ni(qi_full, rho_a, f_rime);
                                        const double qir_chk = f_rime * qi_full;
                                        const double bir_chk = qir_chk / std::max(50.0, rho_rime);
                                        const double ze_chk_raw = has_3mom
                                            ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                  static_cast<Real>(rho_a), static_cast<Real>(qi_full),
                                                  static_cast<Real>(qir_chk), static_cast<Real>(bir_chk),
                                                  static_cast<Real>(ni_chk),
                                                  static_cast<Real>(radar_p3::diagnose_p3_zi(qi_full, qir_chk, bir_chk, ni_chk, f_rime)),
                                                  static_cast<Real>(T_k), static_cast<Real>(qc_v + qr_v))
                                            : ensemble::compute_p3_ice_ze_mm6_m3(
                                                  static_cast<Real>(rho_a), static_cast<Real>(qi_full),
                                                  static_cast<Real>(qir_chk), static_cast<Real>(bir_chk),
                                                  static_cast<Real>(ni_chk), static_cast<Real>(T_k),
                                                  static_cast<Real>(qc_v + qr_v));
                                        const double ze_chk = has_3mom ? (ze_chk_raw / std::max(1.0e-3, t_fac_3m)) : ze_chk_raw;
                                        if (ze_chk > 1.0e-3 && ze_chk < 0.96 * ze_eff) {
                                            const double scale_q = std::min(2.2, std::pow(ze_eff / ze_chk, 0.65));
                                            qi_full = std::min(qi_cold_cap, qi_full * scale_q);
                                        } else {
                                            break;
                                        }
                                    }
                                }
                                const double qi_tgt = f_ice_ze * qi_full;

                                radar_p3::nudge_p3_rain(qr_v, nr_v, qr_tgt, w_p3, rho_a);
                                if (has_2cat) {
                                    radar_p3::nudge_p3_ice_2cat(qi_v, qir_v, bir_v, ni_v, zi1_v,
                                                                qi2_v, qir2_v, bir2_v, ni2_v, zi2_v,
                                                                qi_tgt, f_rime, rho_rime, w_p3, rho_a, has_3mom);
                                } else {
                                    const double qi_pre = qi_v;
                                    radar_p3::nudge_p3_ice(qi_v, qir_v, bir_v, ni_v, qi_tgt, f_rime, rho_rime, w_p3, rho_a);
                                    if (has_3mom && qi_v > qi_pre) {
                                        zi1_v = radar_p3::diagnose_p3_zi(qi_v, qir_v, bir_v, ni_v, f_rime);
                                    }
                                }

                                if (dbz_mod > static_cast<double>(zdbz) + 10.0) {
                                    radar_p3::damp_p3_rain(qr_v, nr_v, qr_tgt, w_down_d, rho_a);
                                    if (has_2cat) {
                                        const double q_tot = qi_v + qi2_v;
                                        if (q_tot > qi_tgt && q_tot > radar_p3::kQTiny) {
                                            const double frac1 = qi_v / q_tot;
                                            const double frac2 = qi2_v / q_tot;
                                            radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, qi_tgt * frac1, w_down_d, rho_a, has_3mom);
                                            radar_p3::damp_p3_ice(qi2_v, qir2_v, bir2_v, ni2_v, zi2_v, qi_tgt * frac2, w_down_d, rho_a, has_3mom_cat2);
                                        }
                                    } else {
                                        radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, qi_tgt, w_down_d, rho_a, has_3mom);
                                    }
                                }

                                radar_p3::seed_updraft_qc(qc_v, nc_v, qr_tgt, qi_tgt, static_cast<double>(zdbz),
                                                          T_k, z_agl, wa_cell, w_p3);

                                h_qr(e, k, gj, gi)  = StorageReal(static_cast<Real>(qr_v));
                                h_nr(e, k, gj, gi)  = StorageReal(static_cast<Real>(nr_v));
                                h_qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi_v));
                                h_qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qir_v));
                                h_bir(e, k, gj, gi) = StorageReal(static_cast<Real>(bir_v));
                                h_ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni_v));
                                h_qc(e, k, gj, gi)  = StorageReal(static_cast<Real>(qc_v));
                                h_nc(e, k, gj, gi)  = StorageReal(static_cast<Real>(nc_v));
                                if (has_2cat) {
                                    h_qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi2_v));
                                    h_qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qir2_v));
                                    h_bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(bir2_v));
                                    h_ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni2_v));
                                }
                                if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(static_cast<Real>(zi1_v));
                                if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(static_cast<Real>(zi2_v));
                            }

                            // Aloft-only spread-preserving mean-increment moistening (z_agl >= 600 m, dBZ >= 25 -> 0.96*qsat)
                            const double T_m = (static_cast<double>(h_thbar(k, gj, gi)) + thp_m) * pi_a;
                            const double dqv = radar_p3::compute_core_qv_increment(
                                qv_m, calc_qsat_eff(T_m, p_pa), z_agl, static_cast<double>(zdbz), w_p3);
                            if (dqv > 0.0) {
                                const Real dqv_r = static_cast<Real>(dqv);
                                for (int e = 0; e < ne; ++e) h_qv(e, k, gj, gi) += dqv_r;
                            }
                        } else {
                            // Valid MRMS coverage below min_dbz: gentle two-sided damping when dbz_mod > dbz_obs + 10 dBZ
                            const double dbz_obs_eff = std::max(0.0, static_cast<double>(zdbz_raw));
                            for (int e = 0; e < ne; ++e) {
                                double qr_v  = static_cast<double>(static_cast<float>(h_qr(e, k, gj, gi)));
                                double nr_v  = static_cast<double>(static_cast<float>(h_nr(e, k, gj, gi)));
                                double qi_v  = static_cast<double>(static_cast<float>(h_qi(e, k, gj, gi)));
                                double qir_v = static_cast<double>(static_cast<float>(h_qir(e, k, gj, gi)));
                                double bir_v = static_cast<double>(static_cast<float>(h_bir(e, k, gj, gi)));
                                double ni_v  = static_cast<double>(static_cast<float>(h_ni(e, k, gj, gi)));
                                double qi2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_qi2(e, k, gj, gi))) : 0.0;
                                double qir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_qir2(e, k, gj, gi))) : 0.0;
                                double bir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_bir2(e, k, gj, gi))) : 0.0;
                                double ni2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_ni2(e, k, gj, gi))) : 0.0;
                                if (qr_v <= radar_p3::kQTiny && qi_v <= radar_p3::kQTiny && qi2_v <= radar_p3::kQTiny) continue;
                                const double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                                double zi1_v = has_3mom ? static_cast<double>(static_cast<float>(h_zi1(e, k, gj, gi))) : 0.0;
                                double zi2_v = has_3mom_cat2 ? static_cast<double>(static_cast<float>(h_zi2(e, k, gj, gi))) : 0.0;
                                double dbz_mod = -30.0;
                                if (has_3mom) {
                                    const double ql_v = static_cast<double>(static_cast<float>(h_qc(e, k, gj, gi))) + qr_v;
                                    double ze_tot = ensemble::compute_p3_rain_ze_mm6_m3(
                                                        static_cast<Real>(rho_a), static_cast<Real>(qr_v), static_cast<Real>(nr_v)) +
                                                    microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                        static_cast<Real>(rho_a), static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                        static_cast<Real>(bir_v), static_cast<Real>(ni_v), static_cast<Real>(zi1_v),
                                                        static_cast<Real>(T_k), static_cast<Real>(ql_v));
                                    if (has_2cat) {
                                        ze_tot += has_3mom_cat2
                                            ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                  static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                                  static_cast<Real>(bir2_v), static_cast<Real>(ni2_v), static_cast<Real>(zi2_v),
                                                  static_cast<Real>(T_k), static_cast<Real>(ql_v))
                                            : ensemble::compute_p3_ice_ze_mm6_m3(
                                                  static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                                  static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                                  static_cast<Real>(T_k), static_cast<Real>(ql_v));
                                    }
                                    dbz_mod = (ze_tot <= 1.0e-3) ? -30.0 : (10.0 * std::log10(ze_tot));
                                } else {
                                    dbz_mod = static_cast<double>(
                                        has_2cat
                                            ? ensemble::compute_p3_reflectivity_dbz(
                                                  static_cast<Real>(rho_a),
                                                  static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                                  static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                  static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                                  static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                                  static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                                  static_cast<Real>(T_k))
                                            : ensemble::compute_p3_reflectivity_dbz(
                                                  static_cast<Real>(rho_a),
                                                  static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                                  static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                  static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                                  static_cast<Real>(T_k)));
                                }
                                if (dbz_mod <= dbz_obs_eff + 10.0) continue;
                                const float ts_cell = static_cast<float>(h_tskin(0, gj, gi));
                                const float bt_thr_cell = (std::isfinite(ts_cell) && ts_cell > 180.0f && ts_cell < 340.0f)
                                                              ? (ts_cell - 9.0f) : 260.0f;
                                const bool goes_warm_clr = goes_ok &&
                                    (col_goes_bt[cid] > 160.0f && col_goes_bt[cid] < 340.0f) &&
                                    (col_goes_bt[cid] >= bt_thr_cell);
                                radar_p3::damp_p3_rain(qr_v, nr_v, 0.0, w_down_d, rho_a);
                                if (goes_warm_clr || T_k >= 268.15) {
                                    radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, 0.0, w_down_d, rho_a, has_3mom);
                                } else if (qi_v > radar_p3::kQTiny) {
                                    if (qir_v > 0.05 * qi_v) {
                                        const double keep_r = 1.0 - w_down_d;
                                        qir_v = std::max(0.0, qir_v * keep_r);
                                        bir_v = std::max(0.0, bir_v * keep_r);
                                        const double fr_new = std::max(0.0, std::min(1.0, qir_v / qi_v));
                                        ni_v = std::max(ni_v, radar_p3::diagnose_p3_ni(qi_v, rho_a, fr_new));
                                        if (has_3mom) zi1_v = radar_p3::diagnose_p3_zi(qi_v, qir_v, bir_v, ni_v, fr_new);
                                    }
                                    double qi_cap = 0.0, ni_cap = 0.0;
                                    radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap, ni_cap, 300.0, T_k, 0.0);
                                    if (qi_v > qi_cap) {
                                        radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, qi_cap, w_down_d, rho_a, has_3mom);
                                    }
                                }
                                if (has_2cat && (goes_warm_clr || T_k >= 263.15 || qir2_v > 0.15 * qi2_v)) {
                                    radar_p3::damp_p3_ice(qi2_v, qir2_v, bir2_v, ni2_v, zi2_v, 0.0, w_down_d, rho_a, has_3mom_cat2);
                                }
                                any_moisture_changed = true;
                                h_qr(e, k, gj, gi)  = StorageReal(static_cast<Real>(qr_v));
                                h_nr(e, k, gj, gi)  = StorageReal(static_cast<Real>(nr_v));
                                h_qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi_v));
                                h_qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qir_v));
                                h_bir(e, k, gj, gi) = StorageReal(static_cast<Real>(bir_v));
                                h_ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni_v));
                                if (has_2cat) {
                                    h_qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi2_v));
                                    h_qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qir2_v));
                                    h_bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(bir2_v));
                                    h_ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni2_v));
                                }
                                if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(static_cast<Real>(zi1_v));
                                if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(static_cast<Real>(zi2_v));
                            }
                        }
                    }
                }
            }

            // Clear-air drying & sub-anvil precipitation removal when MRMS confirms clear air (-150 < dbz <= -50)
            if (goes_ok) {
                const double z_clear_top = (z_rad_max > 500.0) ? (z_rad_max + 2000.0) : 12000.0;
                const double z_clear_min = std::max(0.0, gcfg.clear_air_z_min_m);
                const double rh_clear_cap = std::max(0.5, std::min(1.0, gcfg.clear_air_qv_cap_rh));
                for (int j = 0; j < ny; ++j) {
                    const int gj = j + ng;
                    for (int i = 0; i < nx; ++i) {
                        const int gi = i + ng;
                        const size_t cid = static_cast<size_t>(j) * nx + i;
                        if (col_cov[cid] == 0 || col_echo[cid] != 0) continue;
                        const float ts_col = static_cast<float>(h_tskin(0, gj, gi));
                        const float bt_thresh = (std::isfinite(ts_col) && ts_col > 180.0f && ts_col < 340.0f)
                                                    ? (ts_col - 10.0f) : 260.0f;
                        if (col_goes_bt[cid] <= 160.0f || col_goes_bt[cid] >= 340.0f) continue;
                        const bool warm_clear = (col_goes_bt[cid] >= bt_thresh);
                        const double z_beam_floor = (col_zmin_agl[cid] < 1.0e8)
                                                        ? std::max(0.0, col_zmin_agl[cid] - 250.0)
                                                        : 0.0;
                        any_moisture_changed = true;
                        const double h_topo = static_cast<double>(h_zw(0, gj, gi));
                        for (int k = 0; k < nz; ++k) {
                            const double z_agl = static_cast<double>(h_zs(k, gj, gi)) - h_topo;
                            if (z_agl > z_clear_top) break;
                            if (!warm_clear && z_beam_floor > 1500.0 && z_agl < z_beam_floor) continue;
                            const double pi_a = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                            const double p_pa = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                            for (int e = 0; e < ne; ++e) {
                                const double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                                if (warm_clear) {
                                    h_qc(e, k, gj, gi) = StorageReal(0.0f); h_nc(e, k, gj, gi) = StorageReal(0.0f);
                                    h_qr(e, k, gj, gi) = StorageReal(0.0f); h_nr(e, k, gj, gi) = StorageReal(0.0f);
                                    h_qi(e, k, gj, gi) = StorageReal(0.0f); h_qir(e, k, gj, gi) = StorageReal(0.0f);
                                    h_bir(e, k, gj, gi) = StorageReal(0.0f); h_ni(e, k, gj, gi) = StorageReal(0.0f);
                                    if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(0.0f);
                                    if (has_2cat) {
                                        h_qi2(e, k, gj, gi)  = StorageReal(0.0f);
                                        h_qir2(e, k, gj, gi) = StorageReal(0.0f);
                                        h_bir2(e, k, gj, gi) = StorageReal(0.0f);
                                        h_ni2(e, k, gj, gi)  = StorageReal(0.0f);
                                        if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(0.0f);
                                    }
                                    if (z_agl >= z_clear_min) {
                                        const Real q_cap = static_cast<Real>(rh_clear_cap * calc_qsat_eff(T_k, p_pa));
                                        if (h_qv(e, k, gj, gi) > q_cap) h_qv(e, k, gj, gi) = q_cap;
                                    }
                                } else {
                                    // Cold GOES cirrus over MRMS clear air: remove sub-anvil precip, preserve cold cloud ice & cirrus ni
                                    const double qr_pre = static_cast<double>(static_cast<float>(h_qr(e, k, gj, gi)));
                                    h_qr(e, k, gj, gi) = StorageReal(0.0f);
                                    h_nr(e, k, gj, gi) = StorageReal(0.0f);
                                    // Where low-level radar confirms clear air above the PBL (z_agl >= 800 m) and
                                    // the model had warm false rain (T >= 268.15 K, qr > 1e-5), gently attenuate warm qc
                                    // and cap qv at 0.92 * qsat to prevent immediate false-rain re-nucleation.
                                    if (T_k >= 268.15 && qr_pre > 1.0e-5 && z_agl >= std::max(800.0, z_clear_min)) {
                                        const double qc_pre = static_cast<double>(static_cast<float>(h_qc(e, k, gj, gi)));
                                        if (qc_pre > 0.0) {
                                            h_qc(e, k, gj, gi) = StorageReal(static_cast<Real>(0.35 * qc_pre));
                                            const double nc_pre = static_cast<double>(static_cast<float>(h_nc(e, k, gj, gi)));
                                            if (nc_pre > 0.0) {
                                                h_nc(e, k, gj, gi) = StorageReal(static_cast<Real>(0.35 * nc_pre));
                                            }
                                        }
                                        const Real q_cap = static_cast<Real>(0.92 * calc_qsat_eff(T_k, p_pa));
                                        if (h_qv(e, k, gj, gi) > q_cap) {
                                            h_qv(e, k, gj, gi) = q_cap;
                                        }
                                    }
                                    const double qi1_v  = static_cast<double>(static_cast<float>(h_qi(e, k, gj, gi)));
                                    const double qir1_v = static_cast<double>(static_cast<float>(h_qir(e, k, gj, gi)));
                                    if (qi1_v > radar_p3::kQTiny && T_k >= 268.15) {
                                        h_qi(e, k, gj, gi)  = StorageReal(0.0f);
                                        h_qir(e, k, gj, gi) = StorageReal(0.0f);
                                        h_bir(e, k, gj, gi) = StorageReal(0.0f);
                                        h_ni(e, k, gj, gi)  = StorageReal(0.0f);
                                        if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(0.0f);
                                    } else if (qi1_v > radar_p3::kQTiny) {
                                        const double rho_a = std::max(0.05, p_pa / (phys::Rd * std::max(180.0, T_k)));
                                        double qi_cap = 0.0, ni_cap = 0.0;
                                        radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap, ni_cap, 300.0, T_k, 0.0);
                                        const bool needs_derime = (qir1_v > 0.05 * qi1_v);
                                        const bool needs_cap    = (qi1_v > qi_cap);
                                        if (needs_derime || needs_cap) {
                                            double q1  = qi1_v;
                                            double qr1 = 0.0;
                                            double b1  = 0.0;
                                            const double ni1_old = static_cast<double>(static_cast<float>(h_ni(e, k, gj, gi)));
                                            double n1  = std::max(ni1_old, radar_p3::diagnose_p3_ni(q1, rho_a, 0.0));
                                            double z1  = has_3mom ? radar_p3::diagnose_p3_zi(q1, qr1, b1, n1, 0.0) : 0.0;
                                            if (needs_cap) {
                                                radar_p3::damp_p3_ice(q1, qr1, b1, n1, z1, qi_cap, 1.0, rho_a, has_3mom);
                                            }
                                            h_qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(q1));
                                            h_qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qr1));
                                            h_bir(e, k, gj, gi) = StorageReal(static_cast<Real>(b1));
                                            h_ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(n1));
                                            if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(static_cast<Real>(z1));
                                        }
                                    }
                                    if (has_2cat) {
                                        const double qi2_v  = static_cast<double>(static_cast<float>(h_qi2(e, k, gj, gi)));
                                        const double qir2_v = static_cast<double>(static_cast<float>(h_qir2(e, k, gj, gi)));
                                        if (qi2_v > radar_p3::kQTiny && (T_k >= 263.15 || qir2_v > 0.15 * qi2_v)) {
                                            h_qi2(e, k, gj, gi)  = StorageReal(0.0f);
                                            h_qir2(e, k, gj, gi) = StorageReal(0.0f);
                                            h_bir2(e, k, gj, gi) = StorageReal(0.0f);
                                            h_ni2(e, k, gj, gi)  = StorageReal(0.0f);
                                            if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(0.0f);
                                        } else if (qi2_v > radar_p3::kQTiny) {
                                            const double rho_a = std::max(0.05, p_pa / (phys::Rd * std::max(180.0, T_k)));
                                            double qi_cap2 = 0.0, ni_cap2 = 0.0;
                                            radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap2, ni_cap2, 300.0, T_k, 0.0);
                                            if (qi2_v > qi_cap2) {
                                                double q2 = qi2_v, qr2 = qir2_v;
                                                double b2 = static_cast<double>(static_cast<float>(h_bir2(e, k, gj, gi)));
                                                double n2 = static_cast<double>(static_cast<float>(h_ni2(e, k, gj, gi)));
                                                double z2 = has_3mom_cat2 ? static_cast<double>(static_cast<float>(h_zi2(e, k, gj, gi))) : 0.0;
                                                radar_p3::damp_p3_ice(q2, qr2, b2, n2, z2, qi_cap2, 1.0, rho_a, has_3mom_cat2);
                                                h_qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(q2));
                                                h_qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qr2));
                                                h_bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(b2));
                                                h_ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(n2));
                                                if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(static_cast<Real>(z2));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 5b. Updraft-core thermodynamic balance: strictly aloft (z_agl >= 800 m, sup >= 1, zero downdrafts)
        //     triggered by (zdr_col_depth >= 500 m && dBZ >= 25) OR (w_ana >= 1.5 m/s && dBZ >= 20),
        //     so it works natively even when direct w nudging is off (w_w_2plus == 0, w_w_1dir == 0).
        const bool can_updraft = gcfg.enable_updraft_balance && dbz_on_grid &&
                                 ((zdr_col_ok && (uv_on_grid || w_on_grid)) || w_on_grid);
        if (can_updraft) {
            std::vector<double> col_dth(nz, 0.0);
            std::vector<double> col_dqv(nz, 0.0);
            std::vector<double> col_dpi(nz, 0.0);

            for (int j = 0; j < ny; ++j) {
                const int gj = j + ng;
                for (int i = 0; i < nx; ++i) {
                    const int gi = i + ng;
                    const size_t cid = static_cast<size_t>(j) * nx + i;
                    const double h_topo = static_cast<double>(h_zw(0, gj, gi));
                    const float zdr_col_m = col_zdr_col[cid];
                    const bool has_zdr_col_up = (zdr_col_ok && zdr_col_m >= static_cast<float>(gcfg.updraft_zdr_col_min_m));

                    bool col_mod = false;
                    std::fill(col_dth.begin(), col_dth.end(), 0.0);
                    std::fill(col_dqv.begin(), col_dqv.end(), 0.0);

                    for (int k = 0; k < nz; ++k) {
                        const double z_agl = static_cast<double>(h_zs(k, gj, gi)) - h_topo;
                        if (z_agl < gcfg.updraft_z_agl_min_m) continue;

                        const size_t eid = (static_cast<size_t>(k) * ny + j) * nx + i;
                        const uint8_t sup_k = std::max(sup_uv_s[eid], sup_ws_s[eid]);
                        if (sup_k < 1) continue;
                        const double tap_k = (sup_uv_s[eid] > 0) ? taper_uv_s[eid] : taper_ws_s[eid];
                        if (tap_k <= 0.0) continue;

                        const bool has_w_s = (w_on_grid && sup_ws_s[eid] >= 1);
                        const double wa = has_w_s ? w_ana_s[eid] : 0.0;
                        // Strictly zero downdraft touch
                        if (has_w_s && wa < 0.0) continue;

                        const float zdbz = e_dbz[eid];
                        const bool trig_zdr = has_zdr_col_up && (zdbz >= static_cast<float>(gcfg.updraft_zdr_dbz_min));
                        const bool trig_w   = has_w_s && (wa >= gcfg.updraft_w_min_ms) &&
                                              (zdbz >= static_cast<float>(gcfg.updraft_dbz_min));
                        if (!trig_zdr && !trig_w) continue;

                        const double sw_term  = trig_w ? std::max(0.0, wa / 8.0) : 0.0;
                        const double zdr_term = trig_zdr ? std::max(0.0, static_cast<double>(zdr_col_m) / 2000.0) : 0.0;
                        const double s_up     = std::max(0.0, std::min(1.0, std::max(sw_term, zdr_term)));
                        const double f_sup    = tap_k * ((sup_k >= 2) ? 1.0 : 0.5);
                        const double dtheta   = std::max(0.0, std::min(gcfg.updraft_max_dtheta_k,
                                                gcfg.updraft_max_dtheta_k * s_up * f_sup));

                        const double pi_a = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                        const double p_pa = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);

                        double thp_m = 0.0, qv_m = 0.0;
                        for (int e = 0; e < ne; ++e) {
                            thp_m += static_cast<double>(h_thp(e, k, gj, gi));
                            qv_m  += static_cast<double>(h_qv(e, k, gj, gi));
                        }
                        thp_m *= inv_ne;
                        qv_m  *= inv_ne;

                        const double T_new_m = (static_cast<double>(h_thbar(k, gj, gi)) + thp_m + dtheta) * pi_a;
                        const double q_tgt = std::max(0.0, std::min(1.0, gcfg.updraft_rh_target)) *
                                             calc_qsat_eff(T_new_m, p_pa);
                        const double dqv = std::max(0.0, q_tgt - qv_m) * f_sup;

                        if (dtheta > 0.0 || dqv > 0.0) {
                            for (int e = 0; e < ne; ++e) {
                                h_thp(e, k, gj, gi) += static_cast<Real>(dtheta);
                                h_qv(e, k, gj, gi)  += static_cast<Real>(dqv);
                            }
                            col_dth[k] = dtheta;
                            col_dqv[k] = dqv;
                            col_mod = true;
                            ++st.n_updraft_cells;
                            if (trig_zdr) ++st.n_zdr_col_updraft_cells;
                            st.max_dtheta_applied = std::max(st.max_dtheta_applied, dtheta);
                        }
                    }

                    // Incremental local hydrostatic Exner pressure rebalance on ONLY modified updraft columns
                    if (col_mod) {
                        any_thermo_changed = true;
                        any_moisture_changed = true;
                        if (gcfg.enable_hydrostatic_rebal && nz >= 2) {
                            const double g_cp = double(phys::g) / double(phys::cp);
                            auto eval_col_thv_old_new = [&](int kk, double& thv_old_out, double& thv_new_out) {
                                double thp_n = 0.0, qv_n = 0.0;
                                for (int e = 0; e < ne; ++e) {
                                    thp_n += static_cast<double>(h_thp(e, kk, gj, gi));
                                    qv_n  += std::max(0.0, static_cast<double>(h_qv(e, kk, gj, gi)));
                                }
                                thp_n *= inv_ne;
                                qv_n  *= inv_ne;
                                const double thb_k = static_cast<double>(h_thbar(kk, gj, gi));
                                const double thp_o = thp_n - col_dth[kk];
                                const double qv_o  = std::max(0.0, qv_n - col_dqv[kk]);
                                thv_new_out = std::max(100.0, (thb_k + thp_n) * (1.0 + phys::rv_rd_m1 * qv_n));
                                thv_old_out = std::max(100.0, (thb_k + thp_o) * (1.0 + phys::rv_rd_m1 * qv_o));
                            };
                            col_dpi[nz - 1] = 0.0;
                            double thv_old_hi = 0.0, thv_new_hi = 0.0;
                            eval_col_thv_old_new(nz - 1, thv_old_hi, thv_new_hi);
                            for (int k = nz - 2; k >= 0; --k) {
                                double thv_old_lo = 0.0, thv_new_lo = 0.0;
                                eval_col_thv_old_new(k, thv_old_lo, thv_new_lo);
                                const double dzm = static_cast<double>(h_zs(k + 1, gj, gi) - h_zs(k, gj, gi));
                                const double thv_old_m = std::max(100.0, 0.5 * (thv_old_lo + thv_old_hi));
                                const double thv_new_m = std::max(100.0, 0.5 * (thv_new_lo + thv_new_hi));
                                const double ddpi_dz = g_cp * (1.0 / thv_old_m - 1.0 / thv_new_m);
                                col_dpi[k] = col_dpi[k + 1] - ddpi_dz * dzm;
                                thv_old_hi = thv_old_lo;
                                thv_new_hi = thv_new_lo;
                            }
                            for (int k = 0; k < nz; ++k) {
                                const Real dp = static_cast<Real>(col_dpi[k]);
                                for (int e = 0; e < ne; ++e) h_pip(e, k, gj, gi) += dp;
                            }
                        }
                    }
                }
            }
        }

        if (any_thermo_changed) {
            Kokkos::deep_copy(state.theta_p, h_thp);
            Kokkos::deep_copy(state.pi_p, h_pip);
            bc::fill_scalar_halos(state.theta_p, grid.cfg);
            bc::fill_scalar_halos(state.pi_p, grid.cfg);
        }
        if (any_moisture_changed) {
            Kokkos::deep_copy(state.qv, h_qv);
            Kokkos::deep_copy(state.qc, h_qc);
            Kokkos::deep_copy(state.nc, h_nc);
            Kokkos::deep_copy(state.qr, h_qr);
            Kokkos::deep_copy(state.nr, h_nr);
            Kokkos::deep_copy(state.qi, h_qi);
            Kokkos::deep_copy(state.qir, h_qir);
            Kokkos::deep_copy(state.bir, h_bir);
            Kokkos::deep_copy(state.ni, h_ni);
            if (has_2cat) {
                Kokkos::deep_copy(state.qi2, h_qi2);
                Kokkos::deep_copy(state.qir2, h_qir2);
                Kokkos::deep_copy(state.bir2, h_bir2);
                Kokkos::deep_copy(state.ni2, h_ni2);
            }
            if (has_3mom) Kokkos::deep_copy(state.zi1, h_zi1);
            if (has_3mom_cat2) Kokkos::deep_copy(state.zi2, h_zi2);
            bc::fill_moisture_halos(state, grid.cfg);
        }
    }

    if (stats_out) *stats_out = st;
    return (st.n_uv_cells > 0 || st.n_w_levels > 0 || st.n_wet_cells > 0 ||
            st.n_updraft_cells > 0 || any_moisture_changed);
#else
    (void)path; (void)grid; (void)ref; (void)gcfg; (void)state; (void)helm;
    (void)stats_out; (void)ext_rhs; (void)ext_dphi;
    return false;
#endif
}

namespace {

// Free CUDA-safe GPU kernel for Innovation-Gated Dual-Phase Radar Latent Heating,
// Houze Stratiform/Convective Profile, ICON-D2 Clear-Air Suppression, & Moving-Storm LH-IAU:
//   Clear-Air (-900 < dbz < 5 dBZ, dbz_mod >= 25 dBZ, z >= 1500 m): gentle aloft qv drying to 0.85*qsat.
//   Phase 1 (Aloft >=1200 m AGL, >=25 dBZ): innovation-gated warming (<=1.2 K, non-increasing RH <=0.96);
//            sinusoidal convective profile (>=40 dBZ) & strictly above-0 C stratiform profile (<38 dBZ).
//   Phase 2 (Sub-cloud <2500 m AGL, T>274.15 K, >=35 dBZ, RH<0.88, w<=2 m/s): exact First-Law
//            constant-enthalpy wet-bulb cooling (cp*dT + Lv*dqv = 0, |dth|<=2.5 K, RH<=0.92).
// Leaves Ffsl3DDycore::rho_dry_ and momentum/pressure fields untouched.
void lh_iau_apply_kernel_gpu(const Grid& grid,
                             const ReferenceState& ref,
                             const View3D<float>& d_dbz,
                             const View3D<float>& d_dbz_end,
                             const View4D<float>& d_cum_dth,
                             const LatentHeatingIAUConfig& cfg,
                             double f_t_d,
                             double frac_t_d,
                             double dt_eff_d,
                             State& state) {
    const int ne = state.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const bool has_end = (d_dbz_end.extent_int(0) == nz &&
                          d_dbz_end.extent_int(1) == ny &&
                          d_dbz_end.extent_int(2) == nx);

    const float  min_dbz_f    = static_cast<float>(cfg.min_dbz);
    const double min_dbz_d    = cfg.min_dbz;
    const double dbz_span_d   = std::max(1.0e-6, cfg.full_dbz - cfg.min_dbz);
    const double q_max_d      = std::max(0.0, cfg.max_rate_k_s);
    const double z_min_d      = cfg.z_agl_min_m;
    const double z_ramp_d     = std::max(z_min_d + 1.0, cfg.z_agl_ramp_m);
    const double z_top0_d     = cfg.z_agl_top0_m;
    const double z_top1_d     = std::max(z_top0_d + 1.0, cfg.z_agl_top1_m);
    const double z_conv_top_d = std::max(z_min_d + 1000.0, std::min(z_top1_d, 11500.0));
    const double min_temp_d   = cfg.min_temp_k;
    const double w_up_start_d = cfg.w_up_start;
    const double w_up_zero_d  = std::max(w_up_start_d + 1.0e-6, cfg.w_up_zero);
    const double w_dn_zero_d  = cfg.w_dn_zero;
    const double w_dn_start_d = std::max(w_dn_zero_d + 1.0e-6, cfg.w_dn_start);
    const double max_cum_d    = std::max(0.0, cfg.max_cum_dth_k);
    const double cum_taper_d  = std::max(1.0e-6, cfg.cum_taper_k);
    const double max_rh_cap_d = std::max(0.0, std::min(1.0, cfg.max_rh_cap));

    // Phase 2 sub-cloud evaporative cold-pool nudging parameters
    const bool   do_cool       = cfg.enable_cold_pool_cooling;
    const double c_min_dbz_d   = cfg.cool_min_dbz;
    const double c_dbz_span_d  = std::max(1.0e-6, cfg.cool_full_dbz - cfg.cool_min_dbz);
    const double c_q_max_d     = std::max(0.0, cfg.cool_max_rate_k_s);
    const double c_min_temp_d  = cfg.cool_min_temp_k;
    const double c_z_max_d     = cfg.cool_z_agl_max_m;
    const double c_z_taper_d   = std::min(c_z_max_d - 1.0, cfg.cool_z_agl_taper_m);
    const double c_rh_start_d  = cfg.cool_rh_start;
    const double c_rh_span_d   = std::max(1.0e-6, cfg.cool_rh_start - cfg.cool_rh_full);
    const double c_rh_cap_d    = std::max(0.0, std::min(1.0, cfg.cool_rh_cap));
    const double c_w_start_d   = cfg.cool_w_up_start;
    const double c_w_zero_d    = std::max(c_w_start_d + 1.0e-6, cfg.cool_w_up_zero);
    const double c_max_cum_d   = std::max(0.0, cfg.cool_max_cum_dth_k);
    const double c_cum_taper_d = std::max(1.0e-6, cfg.cool_cum_taper_k);

    // ICON-D2 clear-air suppression parameters
    const bool   do_clr        = cfg.enable_clear_air_suppress;
    const float  clr_obs_max_f = static_cast<float>(cfg.clear_air_obs_max_dbz);
    const double clr_mod_min_d = cfg.clear_air_mod_min_dbz;
    const double clr_z_min_d   = cfg.clear_air_z_min_m;
    const double clr_tgt_rh_d  = std::max(0.0, std::min(1.0, cfg.clear_air_target_rh));
    const double clr_relax_d   = 1.0 - std::exp(-dt_eff_d / std::max(1.0, cfg.clear_air_tau_s));

    // v5.3.6 guarded stratiform (15..25 dBZ) shield maintenance parameters
    const bool   do_strat          = cfg.enable_stratiform_maint && (cfg.strat_min_dbz < cfg.min_dbz);
    const float  strat_min_dbz_f   = static_cast<float>(cfg.strat_min_dbz);
    const double strat_min_dbz_d   = cfg.strat_min_dbz;
    const double strat_dbz_span_d  = std::max(1.0e-6, cfg.min_dbz - cfg.strat_min_dbz);
    const double strat_rate_sc_d   = std::max(0.0, std::min(0.5, cfg.strat_rate_scale));
    const double strat_max_cum_d   = std::max(0.0, cfg.strat_max_cum_dth_k);
    const double strat_w_up_zero_d = std::max(0.1, cfg.strat_w_up_zero);
    const double strat_z_min_d        = std::max(z_min_d, cfg.strat_z_min_m);
    const double strat_qv_relax_d     = 1.0 - std::exp(-dt_eff_d / std::max(1.0, cfg.strat_qv_tau_s));
    const bool   strat_qv_cold_only_b = cfg.strat_qv_cold_only;

    const double cp_d          = double(phys::cp);
    const double lv_d          = double(phys::Lv);
    const double cp_lv_d       = cp_d / lv_d;
    const double lv_cp_d       = lv_d / cp_d;
    const double p0_d          = double(phys::p0);
    const double t0_d          = double(phys::T0);
    const double pi_num_d      = double(phys::pi_num);
    const double cp_rd_d       = double(phys::cp) / double(phys::Rd);

    auto zs   = grid.z_s;
    auto zw   = grid.z_w;
    auto thb  = ref.theta_bar;
    auto pib  = ref.pi_bar;
    auto rhob = ref.rho_bar;
    auto w    = state.w;
    auto thp  = state.theta_p;
    auto pip  = state.pi_p;
    auto qv   = state.qv;
    auto qc   = state.qc;
    auto qr   = state.qr;
    auto nr   = state.nr;
    auto qi   = state.qi;
    auto qir  = state.qir;
    auto bir  = state.bir;
    auto ni   = state.ni;
    const bool has_2cat      = state.has_p3_2cat();
    const bool has_3mom      = state.has_p3_3mom();
    const bool has_3mom_cat2 = state.has_p3_3mom_cat2();
    auto qi2  = state.qi2;
    auto qir2 = state.qir2;
    auto bir2 = state.bir2;
    auto ni2  = state.ni2;
    auto zi1  = state.zi1;
    auto zi2  = state.zi2;

    Kokkos::parallel_for(
        "io.lh_iau_apply",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            const float dbz0 = d_dbz(k, j, i);
            float dbz = dbz0;
            if (has_end) {
                const float dbz1 = d_dbz_end(k, j, i);
                const bool v0 = Kokkos::isfinite(dbz0) && (dbz0 > -900.0f);
                const bool v1 = Kokkos::isfinite(dbz1) && (dbz1 > -900.0f);
                if (v0 && v1) {
                    // v5.4.0 P2-DA5 fix: Blend moving_end reflectivity in dBZ space (treating sub-threshold
                    // clear air cleanly) so translating storms never double-heat both origin A and destination B.
                    if (dbz0 <= -50.0f && dbz1 <= -50.0f) {
                        dbz = -99.0f;
                    } else {
                        const double d0 = Kokkos::max(0.0, Kokkos::min(85.0, static_cast<double>(dbz0)));
                        const double d1 = Kokkos::max(0.0, Kokkos::min(85.0, static_cast<double>(dbz1)));
                        dbz = static_cast<float>((1.0 - frac_t_d) * d0 + frac_t_d * d1);
                    }
                } else if (v0) {
                    dbz = dbz0;
                } else if (v1) {
                    dbz = dbz1;
                } else {
                    return;
                }
            } else {
                if (!Kokkos::isfinite(dbz) || dbz <= -900.0f) return;
            }

            const int jg = j + ng;
            const int ig = i + ng;

            const double z_sfc = static_cast<double>(zw(0, jg, ig));
            const double z_agl = static_cast<double>(zs(k, jg, ig)) - z_sfc;
            const double pi_tot = Kokkos::max(
                0.05, static_cast<double>(pib(k, jg, ig)) + static_cast<double>(pip(e, k, jg, ig)));
            const Real   thp_old_r = thp(e, k, jg, ig);
            const double th_old    = static_cast<double>(thb(k, jg, ig)) + static_cast<double>(thp_old_r);
            const double T_old     = th_old * pi_tot;

            // ICON-D2 Clear-Air Suppression: where radar confirms clear air (<5 dBZ) aloft (>=1500 m)
            // and the model holds a false storm (>=25 dBZ), gently dry qv toward 0.85*qsat (0 PBL/rho_dry touch)
            if (dbz < clr_obs_max_f) {
                if (do_clr && z_agl >= clr_z_min_d) {
                    const Real rho_k = rhob(k, jg, ig);
                    const Real qr_k  = static_cast<Real>(qr(e, k, jg, ig));
                    const Real nr_k  = static_cast<Real>(nr(e, k, jg, ig));
                    const Real qi_k  = static_cast<Real>(qi(e, k, jg, ig));
                    const Real qir_k = static_cast<Real>(qir(e, k, jg, ig));
                    const Real bir_k = static_cast<Real>(bir(e, k, jg, ig));
                    const Real ni_k  = static_cast<Real>(ni(e, k, jg, ig));
                    const Real T_r   = static_cast<Real>(T_old);
                    double dbz_mod = -30.0;
                    if (has_3mom) {
                        const Real ql_k = static_cast<Real>(qc(e, k, jg, ig)) + qr_k;
                        double ze_tot = static_cast<double>(ensemble::compute_p3_rain_ze_mm6_m3(rho_k, qr_k, nr_k)) +
                                        static_cast<double>(microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                            rho_k, qi_k, qir_k, bir_k, ni_k,
                                            static_cast<Real>(zi1(e, k, jg, ig)), T_r, ql_k));
                        if (has_2cat) {
                            const Real qi2_k  = static_cast<Real>(qi2(e, k, jg, ig));
                            const Real qir2_k = static_cast<Real>(qir2(e, k, jg, ig));
                            const Real bir2_k = static_cast<Real>(bir2(e, k, jg, ig));
                            const Real ni2_k  = static_cast<Real>(ni2(e, k, jg, ig));
                            ze_tot += has_3mom_cat2
                                ? static_cast<double>(microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                      rho_k, qi2_k, qir2_k, bir2_k, ni2_k,
                                      static_cast<Real>(zi2(e, k, jg, ig)), T_r, ql_k))
                                : static_cast<double>(ensemble::compute_p3_ice_ze_mm6_m3(
                                      rho_k, qi2_k, qir2_k, bir2_k, ni2_k, T_r, ql_k));
                        }
                        dbz_mod = (ze_tot <= 1.0e-3) ? -30.0 : (10.0 * Kokkos::log10(ze_tot));
                    } else {
                        dbz_mod = static_cast<double>(
                            has_2cat
                                ? ensemble::compute_p3_reflectivity_dbz(
                                      rho_k, qr_k, nr_k, qi_k, qir_k, bir_k, ni_k,
                                      static_cast<Real>(qi2(e, k, jg, ig)), static_cast<Real>(qir2(e, k, jg, ig)),
                                      static_cast<Real>(bir2(e, k, jg, ig)), static_cast<Real>(ni2(e, k, jg, ig)),
                                      T_r)
                                : ensemble::compute_p3_reflectivity_dbz(
                                      rho_k, qr_k, nr_k, qi_k, qir_k, bir_k, ni_k, T_r));
                    }
                    // Guard cold upper-level stratiform/cirrus shields (T < -15 C) inside far-range
                    // NEXRAD disks from continuous 85% RH drying: require >= 25 dBZ for cold convective
                    // cores while keeping clr_mod_min_d (15 dBZ) for warm/mixed-phase false storms.
                    const double clr_thresh_eff = (T_old < 258.15) ? Kokkos::max(clr_mod_min_d, 25.0) : clr_mod_min_d;
                    if (dbz_mod >= clr_thresh_eff) {
                        const double p_pa = p0_d * Kokkos::pow(pi_tot, cp_rd_d);
                        const double qv_tgt = clr_tgt_rh_d * calc_qsat_eff_dev(T_old, p_pa);
                        const double qv_old = Kokkos::max(0.0, static_cast<double>(qv(e, k, jg, ig)));
                        if (qv_old > qv_tgt && qv_tgt > 0.0) {
                            const double qv_new = qv_old - f_t_d * clr_relax_d * (qv_old - qv_tgt);
                            qv(e, k, jg, ig) = static_cast<Real>(Kokkos::max(qv_tgt, qv_new));
                        }
                    }
                }
                return;
            }

            const double w_c = 0.5 * (static_cast<double>(w(e, k, jg, ig)) +
                                      static_cast<double>(w(e, k + 1, jg, ig)));
            const double cum = static_cast<double>(d_cum_dth(e, k, j, i));

            // Phase 2: Guarded Sub-Cloud Evaporative Cold-Pool Nudging (exact First-Law wet-bulb path;
            // strictly gated on !has_model_rain (qr < 0.1 g/kg) so P3 rain evaporation is NEVER double-counted,
            // plus single-sign lock cum <= 1e-6 preventing oscillation)
            const bool has_model_rain = (static_cast<double>(static_cast<float>(qr(e, k, jg, ig))) >= 1.0e-4);
            if (do_cool && !has_model_rain && cum <= 1.0e-6 && static_cast<double>(dbz) >= c_min_dbz_d &&
                z_agl < c_z_max_d && T_old > c_min_temp_d && w_c < c_w_zero_d) {
                const double p_pa = p0_d * Kokkos::pow(pi_tot, cp_rd_d);
                const double qsat_old = calc_qsat_eff_dev(T_old, p_pa);
                const Real   qv_old_r = qv(e, k, jg, ig);
                const double qv_old   = Kokkos::max(0.0, static_cast<double>(qv_old_r));
                const double rh_old   = (qsat_old > 1.0e-9) ? (qv_old / qsat_old) : 1.0;

                if (rh_old < c_rh_start_d) {
                    const double cum_cool = Kokkos::max(0.0, -cum);
                    const double rem_cool = c_max_cum_d - cum_cool;
                    if (rem_cool <= 0.0) return;

                    const double f_dbz_c = Kokkos::max(
                        0.0, Kokkos::min(1.0, (static_cast<double>(dbz) - c_min_dbz_d) / c_dbz_span_d));
                    const double f_z_c = (z_agl <= c_z_taper_d)
                                             ? 1.0
                                             : Kokkos::max(0.0, Kokkos::min(1.0, (c_z_max_d - z_agl) /
                                                                                 (c_z_max_d - c_z_taper_d)));
                    const double f_rh_c = Kokkos::max(
                        0.0, Kokkos::min(1.0, (c_rh_start_d - rh_old) / c_rh_span_d));
                    const double f_w_c = Kokkos::max(
                        0.0, Kokkos::min(1.0, (c_w_zero_d - w_c) / (c_w_zero_d - c_w_start_d)));
                    const double f_th_c = Kokkos::max(0.0, Kokkos::min(1.0, rem_cool / c_cum_taper_d));

                    const double dT_raw = c_q_max_d * f_t_d * f_dbz_c * f_z_c * f_rh_c * f_w_c * f_th_c * dt_eff_d;
                    double dT_step = Kokkos::min(dT_raw, Kokkos::min(rem_cool * pi_tot, T_old - c_min_temp_d));
                    if (dT_step <= 0.0) return;

                    // Monotone bisection ceiling so wet-bulb cooling NEVER exceeds RH <= c_rh_cap (0.92)
                    const double rh_cap_safe = c_rh_cap_d * (1.0 - 1.0e-5);
                    const double qv_hi = qv_old + cp_lv_d * dT_step;
                    const double qs_hi = calc_qsat_eff_dev(T_old - dT_step, p_pa);
                    if (qs_hi <= 1.0e-9 || qv_hi > rh_cap_safe * qs_hi) {
                        double lo = 0.0, hi = dT_step;
                        for (int bi = 0; bi < 10; ++bi) {
                            const double mid = 0.5 * (lo + hi);
                            const double qv_m = qv_old + cp_lv_d * mid;
                            const double qs_m = calc_qsat_eff_dev(T_old - mid, p_pa);
                            if (qs_m <= 1.0e-9 || qv_m > rh_cap_safe * qs_m) hi = mid;
                            else lo = mid;
                        }
                        dT_step = lo;
                    }
                    if (dT_step <= 1.0e-9) return;

                    // Quantize qv first, then compute exact First-Law theta_p change: cp*dT + Lv*dqv == 0
                    const Real qv_new_r = static_cast<Real>(qv_old + cp_lv_d * dT_step);
                    const double dqv_actual = static_cast<double>(qv_new_r) - static_cast<double>(qv_old_r);
                    if (dqv_actual <= 0.0) return;
                    const double dth_actual = (lv_cp_d * dqv_actual) / pi_tot;
                    if (dth_actual > rem_cool + 1.0e-6) return;

                    const Real thp_new_r  = static_cast<Real>(static_cast<double>(thp_old_r) - dth_actual);
                    thp(e, k, jg, ig)     = thp_new_r;
                    qv(e, k, jg, ig)      = qv_new_r;
                    d_cum_dth(e, k, j, i) = static_cast<float>(cum - dth_actual);
                    return;
                }
            }

            // Phase 1: Updraft-Deficit-Gated Aloft Latent Heating + Relaxed Houze Profile
            // Decoupled from post-nudge dbz_mod (Pass A/B already seeds dbz_mod ~ dbz_obs without an updraft!):
            // gated directly on observed dbz_obs and dynamic updraft deficit (f_w_up shuts off as w_c -> w_up_zero).
            if (cum < -1.0e-6) return;
            if (dbz < min_dbz_f) {
                // v5.3.6: Guarded Stratiform (15..25 dBZ) Shield Maintenance (strictly z_agl >= 1500 m,
                // w_c < 1.0 m/s, pure Houze above-0 C stratiform heating <= 0.25 K so warm high-CAPE air
                // receives exact 0.0 K warming, plus gentle sub-saturated qv maintenance toward RH=0.86..0.93).
                if (!do_strat || dbz < strat_min_dbz_f) return;
                if (z_agl < strat_z_min_d || z_agl >= z_top1_d) return;
                if (w_c >= strat_w_up_zero_d || w_c <= w_dn_zero_d) return;
                if (T_old <= min_temp_d) return;

                const double t_st = Kokkos::max(
                    0.0, Kokkos::min(1.0, (static_cast<double>(dbz) - strat_min_dbz_d) / strat_dbz_span_d));
                const double s_st = t_st * t_st * (3.0 - 2.0 * t_st);
                if (s_st <= 0.0) return;

                double f_z_st = 1.0;
                if (z_agl < z_ramp_d) {
                    f_z_st = (z_agl - strat_z_min_d) / Kokkos::max(1.0, z_ramp_d - strat_z_min_d);
                } else if (z_agl > z_top0_d) {
                    f_z_st = (z_top1_d - z_agl) / (z_top1_d - z_top0_d);
                }
                f_z_st = Kokkos::max(0.0, Kokkos::min(1.0, f_z_st));
                if (f_z_st <= 0.0) return;

                const double w_half_st = 0.5 * strat_w_up_zero_d;
                const double f_w_up_st = (w_c <= w_half_st)
                                             ? 1.0
                                             : Kokkos::max(0.0, Kokkos::min(1.0, (strat_w_up_zero_d - w_c) /
                                                                                 Kokkos::max(1.0e-6, w_half_st)));
                const double f_w_dn_st = Kokkos::max(
                    0.0, Kokkos::min(1.0, (w_c - w_dn_zero_d) / (w_dn_start_d - w_dn_zero_d)));
                const double f_w_st = f_w_up_st * f_w_dn_st;
                if (f_w_st <= 0.0) return;

                // Pure stratiform Houze heating (w_conv == 0 -> strictly above 0 C melting level, 0.0 K in warm air!)
                Real thp_cur_r = thp_old_r;
                if (T_old < t0_d && strat_rate_sc_d > 0.0 && cum < strat_max_cum_d) {
                    const double f_melt_st = Kokkos::min(1.0, (t0_d - T_old) * 0.5);
                    const double rem_st    = strat_max_cum_d - cum;
                    const double f_th_st   = Kokkos::max(0.0, Kokkos::min(1.0, rem_st / 0.10));
                    const double dT_st     = (strat_rate_sc_d * q_max_d) * f_t_d * (f_z_st * f_melt_st) *
                                             s_st * f_w_st * f_th_st * dt_eff_d;
                    const double dth_st    = Kokkos::min(dT_st / pi_tot, rem_st);
                    if (dth_st > 0.0) {
                        thp_cur_r             = static_cast<Real>(static_cast<double>(thp_old_r) + dth_st);
                        thp(e, k, jg, ig)     = thp_cur_r;
                        d_cum_dth(e, k, j, i) = static_cast<float>(cum + dth_st);
                    }
                }

                // Gentle phase-aware sub-saturated qv maintenance toward RH_target = 0.86 + 0.07*smoothstep(15,25)
                if (!strat_qv_cold_only_b || T_old < t0_d) {
                    const double T_post_st =
                        (static_cast<double>(thb(k, jg, ig)) + static_cast<double>(thp_cur_r)) * pi_tot;
                    const double p_pa_st   = p0_d * Kokkos::pow(pi_tot, cp_rd_d);
                    const double qsat_st   = calc_qsat_eff_dev(T_post_st, p_pa_st);
                    const double qv_cur    = Kokkos::max(0.0, static_cast<double>(qv(e, k, jg, ig)));
                    const double qv_tgt_st = (0.86 + 0.07 * s_st) * qsat_st;
                    if (qsat_st > 1.0e-9 && qv_cur < qv_tgt_st) {
                        const double w_q_st  = f_t_d * f_z_st * f_w_st * strat_qv_relax_d;
                        const double qv_next = Kokkos::min(qv_tgt_st, qv_cur + w_q_st * (qv_tgt_st - qv_cur));
                        if (qv_next > qv_cur) {
                            qv(e, k, jg, ig) = static_cast<Real>(qv_next);
                        }
                    }
                }
                return;
            }
            if (z_agl < z_min_d || z_agl >= z_top1_d) return;

            // High-CAPE guard: smoothstep(25, 38 dBZ) with weaker base rate below 35 dBZ so weak
            // initiating 25..34 dBZ cells in high-CAPE air don't detonate into spurious blowups.
            const double f_dbz_lin = Kokkos::max(
                0.0, Kokkos::min(1.0, (static_cast<double>(dbz) - min_dbz_d) / dbz_span_d));
            const double t_wk  = Kokkos::max(0.0, Kokkos::min(1.0, (static_cast<double>(dbz) - 25.0) / 13.0));
            const double s_wk  = t_wk * t_wk * (3.0 - 2.0 * t_wk);
            const double f_dbz = f_dbz_lin * (0.25 + 0.75 * s_wk);
            if (f_dbz <= 0.0) return;

            // Relaxed Houze convective/stratiform blend (25..38 dBZ) so initiating northern cells
            // below the 0 C level still build balanced warm-base + deep updrafts.
            const double w_conv = Kokkos::max(0.0, Kokkos::min(1.0, (static_cast<double>(dbz) - 25.0) / 13.0));
            const double f_melt = (T_old >= t0_d)
                                      ? w_conv
                                      : (w_conv + (1.0 - w_conv) * Kokkos::min(1.0, (t0_d - T_old) * 0.5));
            if (f_melt <= 0.0) return;

            const double xi_conv = (z_agl < z_conv_top_d)
                                       ? Kokkos::max(0.0, Kokkos::min(1.0, (z_agl - z_min_d) / (z_conv_top_d - z_min_d)))
                                       : 0.0;
            const double f_z_conv = (z_agl < z_conv_top_d) ? Kokkos::sin(pi_num_d * xi_conv) : 0.0;
            double f_z_strat = 1.0;
            if (z_agl < z_ramp_d) {
                f_z_strat = (z_agl - z_min_d) / (z_ramp_d - z_min_d);
            } else if (z_agl > z_top0_d) {
                f_z_strat = (z_top1_d - z_agl) / (z_top1_d - z_top0_d);
            }
            f_z_strat = Kokkos::max(0.0, Kokkos::min(1.0, f_z_strat));
            const double f_z = (w_conv * f_z_conv + (1.0 - w_conv) * f_z_strat) * f_melt;
            if (f_z <= 0.0) return;

            if (w_c >= w_up_zero_d || w_c <= w_dn_zero_d) return;
            const double f_w_up = Kokkos::max(
                0.0, Kokkos::min(1.0, (w_up_zero_d - w_c) / (w_up_zero_d - w_up_start_d)));
            const double f_w_dn = Kokkos::max(
                0.0, Kokkos::min(1.0, (w_c - w_dn_zero_d) / (w_dn_start_d - w_dn_zero_d)));
            const double f_w = f_w_up * f_w_dn;
            if (f_w <= 0.0) return;

            // Baroclinic-safe cumulative leg warming ceiling (never gates on raw state.theta_p!)
            const double rem = max_cum_d - cum;
            if (rem <= 0.0) return;
            const double f_th = Kokkos::max(0.0, Kokkos::min(1.0, rem / cum_taper_d));
            if (f_th <= 0.0) return;

            if (T_old <= min_temp_d) return;

            const double dT_raw  = q_max_d * f_t_d * f_z * f_dbz * f_w * f_th * dt_eff_d;
            const double dth_raw = dT_raw / pi_tot;
            const double dth     = Kokkos::min(dth_raw, rem);
            if (dth <= 0.0) return;

            const Real thp_new_r  = static_cast<Real>(static_cast<double>(thp_old_r) + dth);
            thp(e, k, jg, ig)     = thp_new_r;
            d_cum_dth(e, k, j, i) = static_cast<float>(cum + dth);

            // Companion RH-preserving qv update evaluated at stored FP32 thp_new_r (zero 60-step FP32 RH creep)
            const double T_new_stored =
                (static_cast<double>(thb(k, jg, ig)) + static_cast<double>(thp_new_r)) * pi_tot;
            const double p_pa = p0_d * Kokkos::pow(pi_tot, cp_rd_d);
            const double qsat_old = calc_qsat_eff_dev(T_old, p_pa);
            const double qsat_new = calc_qsat_eff_dev(T_new_stored, p_pa);
            const double qv_old   = Kokkos::max(0.0, static_cast<double>(qv(e, k, jg, ig)));
            if (qsat_old > 1.0e-9 && qsat_new > qsat_old && qv_old > 0.0) {
                const double qv_cap = max_rh_cap_d * qsat_new * (1.0 - 1.0e-6);
                if (qv_old < qv_cap) {
                    const double qv_iso_rh = qv_old * (qsat_new / qsat_old);
                    const double qv_new    = Kokkos::min(qv_cap, qv_iso_rh);
                    if (qv_new > qv_old) {
                        qv(e, k, jg, ig) = static_cast<Real>(qv_new);
                    }
                }
            }
        });
}

// Shared NetCDF -> ECHO interior 3D radar reflectivity binner (preserves confirmed clear air > -900 dBZ).
// Preserves prior d_out allocation when NetCDF read fails, and reuses matching (nz, ny, nx) GPU storage
// in-place (0 B extra VRAM, 0 fragmentation) across sub-hourly waypoint swaps.
bool bin_radar_dbz_to_echo_grid(const std::string& path,
                                const Grid& grid,
                                const LatentHeatingIAUConfig& cfg,
                                View3D<float>& d_out,
                                int& n_echo_out,
                                int& n_clear_out,
                                bool force_upload = false) {
    n_echo_out  = 0;
    n_clear_out = 0;
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    std::vector<float> z_vec, lat_vec, lon_vec, dbz_rad;
    int nz_r = 0, ny_r = 0, nx_r = 0;
    bool has_z = false, has_lat = false, has_lon = false, has_dbz = false;
    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) return false;
        has_z   = read_var_float_opt(ncid, "z", z_vec) ||
                  read_var_float_opt(ncid, "altitude", z_vec) ||
                  read_var_float_opt(ncid, "height", z_vec);
        has_lat = read_var_float_opt(ncid, "lat", lat_vec) ||
                  read_var_float_opt(ncid, "latitude", lat_vec);
        has_lon = read_var_float_opt(ncid, "lon", lon_vec) ||
                  read_var_float_opt(ncid, "longitude", lon_vec);
        has_dbz = read_var_3d_or_4d_last(ncid, "reflectivity", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "DBZH", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "dbz", dbz_rad, nz_r, ny_r, nx_r);
        nc_close(ncid);
    }
    if (!has_z || !has_lat || !has_lon || !has_dbz || nz_r <= 0 || ny_r <= 0 || nx_r <= 0) {
        return false;
    }

    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const double lx = nx * grid.cfg.dx, ly = ny * grid.cfg.dy;
    const size_t n_echo = static_cast<size_t>(nz) * static_cast<size_t>(ny) * static_cast<size_t>(nx);
    auto h_zs = grid.host_z_s();
    auto h_zw = grid.host_z_w();
    std::vector<float> e_dbz(n_echo, -9999.0f);

    const int nzr_eff = std::min(nz_r, static_cast<int>(z_vec.size()));
    const bool is_1d_ll = (lat_vec.size() == static_cast<size_t>(ny_r) && lon_vec.size() == static_cast<size_t>(nx_r));
    const bool is_2d_ll = (lat_vec.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r) &&
                           lon_vec.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r));

    std::vector<uint8_t> col_hit(static_cast<size_t>(ny) * static_cast<size_t>(nx), 0);
    for (int j = 0; j < ny_r; ++j) {
        for (int i = 0; i < nx_r; ++i) {
            double lat = 0.0, lon = 0.0;
            if (is_2d_ll) {
                const size_t id2r = static_cast<size_t>(j) * nx_r + i;
                lat = lat_vec[id2r]; lon = lon_vec[id2r];
            } else if (is_1d_ll) {
                lat = lat_vec[j]; lon = lon_vec[i];
            } else {
                continue;
            }
            double xc = 0.0, yc = 0.0;
            grid.proj.latlon_to_xy(lat, lon, xc, yc);
            const int ei = static_cast<int>(std::floor((xc + 0.5 * lx) / grid.cfg.dx));
            const int ej = static_cast<int>(std::floor((yc + 0.5 * ly) / grid.cfg.dy));
            if (ei < 0 || ei >= nx || ej < 0 || ej >= ny) continue;

            const double z_sfc = static_cast<double>(h_zw(0, ej + ng, ei + ng));
            for (int kr = 0; kr < nzr_eff; ++kr) {
                const float zdbz = dbz_rad[(static_cast<size_t>(kr) * ny_r + j) * nx_r + i];
                if (!std::isfinite(zdbz) || zdbz <= -900.0f || zdbz >= 900.0f) continue;
                col_hit[static_cast<size_t>(ej) * nx + ei] = 1;
                if (static_cast<double>(z_vec[kr]) < z_sfc + 10.0) continue;

                int best_k = 0;
                double best_dz = 1.0e9;
                for (int ke = 0; ke < nz; ++ke) {
                    const double dz = std::abs(static_cast<double>(h_zs(ke, ej + ng, ei + ng)) -
                                               static_cast<double>(z_vec[kr]));
                    if (dz < best_dz) { best_dz = dz; best_k = ke; }
                }
                if (best_dz > 1200.0) continue;
                const size_t eid = (static_cast<size_t>(best_k) * ny + ej) * nx + ei;
                if (zdbz > e_dbz[eid]) e_dbz[eid] = zdbz;
            }
        }
    }

    // Horizontal gap-fill for 1D ascending rectilinear MRMS grids (eliminates Swiss-cheese holes in LH-IAU)
    if (is_1d_ll && ny_r >= 2 && nx_r >= 2 &&
        lat_vec.front() < lat_vec.back() && lon_vec.front() < lon_vec.back()) {
        auto h_lat = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lat);
        auto h_lon = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
        const float dlat_max = std::abs(lat_vec[1] - lat_vec[0]) * 1.5f;
        const float dlon_max = std::abs(lon_vec[1] - lon_vec[0]) * 1.5f;
        for (int ej = 0; ej < ny; ++ej) {
            for (int ei = 0; ei < nx; ++ei) {
                const size_t cid = static_cast<size_t>(ej) * nx + ei;
                if (col_hit[cid] != 0) continue;
                const float la = static_cast<float>(h_lat(ej + ng, ei + ng));
                const float lo = static_cast<float>(h_lon(ej + ng, ei + ng));
                if (la < lat_vec.front() - dlat_max || la > lat_vec.back() + dlat_max ||
                    lo < lon_vec.front() - dlon_max || lo > lon_vec.back() + dlon_max) {
                    continue;
                }
                auto it_y = std::lower_bound(lat_vec.begin(), lat_vec.end(), la);
                int jr = static_cast<int>(it_y - lat_vec.begin());
                if (jr >= ny_r) jr = ny_r - 1;
                else if (jr > 0 && std::abs(lat_vec[jr - 1] - la) < std::abs(lat_vec[jr] - la)) --jr;

                auto it_x = std::lower_bound(lon_vec.begin(), lon_vec.end(), lo);
                int ir = static_cast<int>(it_x - lon_vec.begin());
                if (ir >= nx_r) ir = nx_r - 1;
                else if (ir > 0 && std::abs(lon_vec[ir - 1] - lo) < std::abs(lon_vec[ir] - lo)) --ir;

                const double z_sfc = static_cast<double>(h_zw(0, ej + ng, ei + ng));
                for (int kr = 0; kr < nzr_eff; ++kr) {
                    const float zdbz = dbz_rad[(static_cast<size_t>(kr) * ny_r + jr) * nx_r + ir];
                    if (!std::isfinite(zdbz) || zdbz <= -900.0f || zdbz >= 900.0f) continue;
                    col_hit[cid] = 1;
                    if (static_cast<double>(z_vec[kr]) < z_sfc + 10.0) continue;
                    int best_k = 0;
                    double best_dz = 1.0e9;
                    for (int ke = 0; ke < nz; ++ke) {
                        const double dz = std::abs(static_cast<double>(h_zs(ke, ej + ng, ei + ng)) -
                                                   static_cast<double>(z_vec[kr]));
                        if (dz < best_dz) { best_dz = dz; best_k = ke; }
                    }
                    if (best_dz > 1200.0) continue;
                    const size_t eid = (static_cast<size_t>(best_k) * ny + ej) * nx + ei;
                    if (zdbz > e_dbz[eid]) e_dbz[eid] = zdbz;
                }
            }
        }
    }

    // Vertically interpolate sparse MRMS levels onto ALL interior ECHO k levels (linear in dBZ;
    // preserves clear-air -99 outside echo so LH-IAU heats full storm columns, not thin pancake layers)
    {
        std::vector<int> hit_k;
        hit_k.reserve(static_cast<size_t>(nz));
        for (int ej = 0; ej < ny; ++ej) {
            const int gj = ej + ng;
            for (int ei = 0; ei < nx; ++ei) {
                if (col_hit[static_cast<size_t>(ej) * nx + ei] == 0) continue;
                const int gi = ei + ng;
                hit_k.clear();
                for (int ke = 0; ke < nz; ++ke) {
                    const size_t eid = (static_cast<size_t>(ke) * ny + ej) * nx + ei;
                    if (e_dbz[eid] > -900.0f && e_dbz[eid] < 900.0f) {
                        hit_k.push_back(ke);
                    }
                }
                if (hit_k.size() < 2u) continue;
                for (size_t idx = 0; idx + 1u < hit_k.size(); ++idx) {
                    const int ka = hit_k[idx];
                    const int kb = hit_k[idx + 1u];
                    if (kb <= ka + 1) continue;
                    const double za = static_cast<double>(h_zs(ka, gj, gi));
                    const double zb = static_cast<double>(h_zs(kb, gj, gi));
                    const double dz_ab = zb - za;
                    if (dz_ab <= 1.0 || dz_ab > 3500.0) continue;
                    const float va = e_dbz[(static_cast<size_t>(ka) * ny + ej) * nx + ei];
                    const float vb = e_dbz[(static_cast<size_t>(kb) * ny + ej) * nx + ei];
                    const bool echo_a = (va > -50.0f);
                    const bool echo_b = (vb > -50.0f);
                    for (int km = ka + 1; km < kb; ++km) {
                        const size_t eidm = (static_cast<size_t>(km) * ny + ej) * nx + ei;
                        if (echo_a && echo_b) {
                            const double zm = static_cast<double>(h_zs(km, gj, gi));
                            const float frac = static_cast<float>(std::max(0.0, std::min(1.0, (zm - za) / dz_ab)));
                            e_dbz[eidm] = (1.0f - frac) * va + frac * vb;
                        } else {
                            e_dbz[eidm] = -99.0f;
                        }
                    }
                }
            }
        }
    }

    const float min_echo_f = static_cast<float>(
        cfg.enable_stratiform_maint ? std::min(cfg.min_dbz, cfg.strat_min_dbz) : cfg.min_dbz);
    const float max_clr_f  = static_cast<float>(cfg.clear_air_obs_max_dbz);
    for (size_t idx = 0; idx < n_echo; ++idx) {
        if (e_dbz[idx] >= min_echo_f) ++n_echo_out;
        else if (e_dbz[idx] > -900.0f && e_dbz[idx] < max_clr_f) ++n_clear_out;
    }
    if (!force_upload && n_echo_out <= 0 && (!cfg.enable_clear_air_suppress || n_clear_out <= 0)) {
        d_out = View3D<float>();
        return true;
    }

    if (d_out.extent_int(0) != nz || d_out.extent_int(1) != ny || d_out.extent_int(2) != nx) {
        d_out = View3D<float>("lh_iau.dbz", nz, ny, nx);
    }
    auto h_dbz = Kokkos::create_mirror_view(d_out);
    if (h_dbz.span_is_contiguous()) {
        std::memcpy(h_dbz.data(), e_dbz.data(), n_echo * sizeof(float));
    } else {
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    h_dbz(k, j, i) = e_dbz[(static_cast<size_t>(k) * ny + j) * nx + i];
    }
    Kokkos::deep_copy(d_out, h_dbz);
    return true;
#else
    (void)path; (void)grid; (void)cfg; (void)d_out; (void)force_upload;
    return false;
#endif
}

}  // namespace

bool RadarLatentHeatingIAU::init(const std::string& path,
                                 const Grid& grid,
                                 const LatentHeatingIAUConfig& cfg) {
    active_ = false;
    n_echo_cells_ = 0;
    d_dbz_ = View3D<float>();
    d_dbz_end_ = View3D<float>();
    d_cum_dth_ = View4D<float>();
    waypoints_.clear();
    wp_prev_idx_ = 0;
    wp_next_idx_ = 0;
    n_swaps_ = 0;
    cfg_ = cfg;
    // Hard safety cap: never heat stationary radar coordinates for > 60 min
    cfg_.duration_s = std::max(0.0, std::min(3600.0, cfg.duration_s));
    if (cfg_.duration_s <= 0.0) return false;

    int n_clear = 0;
    if (!bin_radar_dbz_to_echo_grid(path, grid, cfg_, d_dbz_, n_echo_cells_, n_clear)) {
        return false;
    }
    if (d_dbz_.size() == 0) {
        return true;
    }
    d_cum_dth_ = View4D<float>("lh_iau.cum_dth", std::max(1, grid.cfg.n_ens),
                               grid.cfg.nz, grid.cfg.ny, grid.cfg.nx);
    Kokkos::deep_copy(d_cum_dth_, 0.0f);
    active_ = true;
    return true;
}

bool RadarLatentHeatingIAU::set_end_reflectivity(const std::string& path, const Grid& grid) {
    if (!active_) return false;
    int n_echo_e = 0, n_clear_e = 0;
    return bin_radar_dbz_to_echo_grid(path, grid, cfg_, d_dbz_end_, n_echo_e, n_clear_e);
}

bool RadarLatentHeatingIAU::init_waypoints(const std::vector<std::pair<double, std::string>>& waypoints_s,
                                           const Grid& grid,
                                           const LatentHeatingIAUConfig& cfg) {
    active_ = false;
    n_echo_cells_ = 0;
    d_dbz_ = View3D<float>();
    d_dbz_end_ = View3D<float>();
    d_cum_dth_ = View4D<float>();
    waypoints_.clear();
    wp_prev_idx_ = 0;
    wp_next_idx_ = 0;
    n_swaps_ = 0;
    cfg_ = cfg;
    cfg_.duration_s = std::max(0.0, std::min(3600.0, cfg.duration_s));
    if (cfg_.duration_s <= 0.0) return false;

    std::vector<std::pair<double, std::string>> cleaned;
    cleaned.reserve(waypoints_s.size());
    for (const auto& wp : waypoints_s) {
        if (!wp.second.empty() && std::isfinite(wp.first) && wp.first >= 0.0) {
            cleaned.push_back(wp);
        }
    }
    if (cleaned.empty()) return false;

    std::stable_sort(cleaned.begin(), cleaned.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::pair<double, std::string>> dedup;
    dedup.reserve(cleaned.size());
    for (const auto& wp : cleaned) {
        if (dedup.empty() || (wp.first - dedup.back().first) > 1.0e-6) {
            dedup.push_back(wp);
        }
    }
    if (dedup.size() == 1u) {
        return init(dedup[0].second, grid, cfg);
    }

    waypoints_ = std::move(dedup);
    bool found0 = false;
    for (size_t i = 0; i < waypoints_.size(); ++i) {
        int n_e = 0, n_c = 0;
        if (bin_radar_dbz_to_echo_grid(waypoints_[i].second, grid, cfg_, d_dbz_, n_e, n_c, /*force_upload=*/true)) {
            wp_prev_idx_ = i;
            n_echo_cells_ = n_e;
            found0 = true;
            break;
        }
    }
    if (!found0) {
        waypoints_.clear();
        return false;
    }

    wp_next_idx_ = wp_prev_idx_;
    for (size_t j = wp_prev_idx_ + 1u; j < waypoints_.size(); ++j) {
        int n_e = 0, n_c = 0;
        if (bin_radar_dbz_to_echo_grid(waypoints_[j].second, grid, cfg_, d_dbz_end_, n_e, n_c, /*force_upload=*/true)) {
            wp_next_idx_ = j;
            n_echo_cells_ = std::max(n_echo_cells_, n_e);
            break;
        }
    }

    d_cum_dth_ = View4D<float>("lh_iau.cum_dth", std::max(1, grid.cfg.n_ens),
                               grid.cfg.nz, grid.cfg.ny, grid.cfg.nx);
    Kokkos::deep_copy(d_cum_dth_, 0.0f);
    active_ = true;
    return true;
}

bool RadarLatentHeatingIAU::apply_step(double sim_time_s,
                                       double dt,
                                       const Grid& grid,
                                       const ReferenceState& ref,
                                       State& state) {
    if (!active_ || dt <= 0.0 || cfg_.duration_s <= 0.0 || sim_time_s >= cfg_.duration_s) {
        return false;
    }
    const double t0 = std::max(0.0, sim_time_s);
    const double dt_eff = std::min(dt, cfg_.duration_s - t0);
    if (dt_eff <= 0.0) return false;

    // Temporal Tukey taper (15% cosine ramp-in / 15% cosine ramp-out) over heating window duration_s
    const double t_mid = t0 + 0.5 * dt_eff;
    const double tau   = std::max(0.0, std::min(1.0, t_mid / cfg_.duration_s));
    const double tf    = std::max(0.0, std::min(0.49, cfg_.tukey_frac));
    constexpr double kPi = 3.14159265358979323846;
    double f_t = 1.0;
    if (cfg_.decay_from_t0) {
        // Strictly causal linear ramp-down 1 -> 0 over [0, duration_s] (HRRR DFI-TTEN)
        f_t = 1.0 - tau;
    } else if (tf > 0.0 && tau < tf) {
        f_t = 0.5 * (1.0 - std::cos(kPi * tau / tf));
    } else if (tf > 0.0 && tau > 1.0 - tf) {
        f_t = 0.5 * (1.0 - std::cos(kPi * (1.0 - tau) / tf));
    }
    if (f_t <= 1.0e-12) return false;

    double frac_t = 0.0;
    if (waypoints_.empty()) {
        // Legacy 1-file / 2-file mode (0-ULP identical)
        const double end_span_s = (cfg_.end_time_s > 0.0) ? cfg_.end_time_s : cfg_.duration_s;
        frac_t = std::max(0.0, std::min(1.0, t_mid / end_span_s));
    } else {
        // Streaming 2-slice in-place waypoint handoff (0 B extra GPU VRAM, 0 kernel changes)
        if (wp_next_idx_ > wp_prev_idx_ &&
            t_mid > waypoints_[wp_next_idx_].first &&
            wp_next_idx_ + 1u < waypoints_.size()) {
            size_t k_target = wp_next_idx_;
            while (k_target + 1u < waypoints_.size() && waypoints_[k_target + 1u].first <= t_mid) {
                ++k_target;
            }
            if (k_target + 1u >= waypoints_.size() && waypoints_.size() >= 2u) {
                k_target = waypoints_.size() - 2u;
            }

            Kokkos::fence("lh_iau.wp_swap");
            if (k_target == wp_next_idx_) {
                // O(1) sequential 1-step handoff: swap existing GPU buffers and overwrite d_dbz_end_ in-place
                std::swap(d_dbz_, d_dbz_end_);
                wp_prev_idx_ = wp_next_idx_;
                bool loaded_next = false;
                for (size_t j = wp_prev_idx_ + 1u; j < waypoints_.size(); ++j) {
                    int n_e = 0, n_c = 0;
                    if (bin_radar_dbz_to_echo_grid(waypoints_[j].second, grid, cfg_, d_dbz_end_, n_e, n_c, /*force_upload=*/true)) {
                        wp_next_idx_ = j;
                        n_echo_cells_ = std::max(n_echo_cells_, n_e);
                        loaded_next = true;
                        break;
                    }
                }
                ++n_swaps_;
                if (!loaded_next) {
                    d_dbz_end_ = View3D<float>();
                    wp_next_idx_ = wp_prev_idx_;
                }
            } else {
                // Jump-ahead bracket reload in-place
                size_t loaded_prev = wp_next_idx_;
                bool found_prev = false;
                for (size_t k = k_target; k > wp_next_idx_; --k) {
                    int n_e = 0, n_c = 0;
                    if (bin_radar_dbz_to_echo_grid(waypoints_[k].second, grid, cfg_, d_dbz_, n_e, n_c, /*force_upload=*/true)) {
                        loaded_prev = k;
                        n_echo_cells_ = std::max(n_echo_cells_, n_e);
                        found_prev = true;
                        break;
                    }
                }
                if (!found_prev) {
                    std::swap(d_dbz_, d_dbz_end_);
                    loaded_prev = wp_next_idx_;
                }
                wp_prev_idx_ = loaded_prev;
                bool loaded_next = false;
                for (size_t j = wp_prev_idx_ + 1u; j < waypoints_.size(); ++j) {
                    int n_e = 0, n_c = 0;
                    if (bin_radar_dbz_to_echo_grid(waypoints_[j].second, grid, cfg_, d_dbz_end_, n_e, n_c, /*force_upload=*/true)) {
                        wp_next_idx_ = j;
                        n_echo_cells_ = std::max(n_echo_cells_, n_e);
                        loaded_next = true;
                        break;
                    }
                }
                ++n_swaps_;
                if (!loaded_next) {
                    d_dbz_end_ = View3D<float>();
                    wp_next_idx_ = wp_prev_idx_;
                }
            }
        }
        if (wp_next_idx_ > wp_prev_idx_) {
            const double ta = waypoints_[wp_prev_idx_].first;
            const double tb = waypoints_[wp_next_idx_].first;
            frac_t = (tb > ta + 1.0e-9) ? std::max(0.0, std::min(1.0, (t_mid - ta) / (tb - ta))) : 1.0;
        } else {
            frac_t = 0.0;
        }
    }

    const int ne = state.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    if (d_cum_dth_.extent_int(0) != ne || d_cum_dth_.extent_int(1) != nz ||
        d_cum_dth_.extent_int(2) != ny || d_cum_dth_.extent_int(3) != nx) {
        d_cum_dth_ = View4D<float>("lh_iau.cum_dth", ne, nz, ny, nx);
        Kokkos::deep_copy(d_cum_dth_, 0.0f);
    }

    lh_iau_apply_kernel_gpu(grid, ref, d_dbz_, d_dbz_end_, d_cum_dth_, cfg_, f_t, frac_t, dt_eff, state);
    bc::fill_scalar_halos(state.theta_p, grid.cfg);
    bc::fill_scalar_halos(state.qv, grid.cfg);
    return true;
}

// ============================================================================
// CF-1.10 Ensemble Forecast NetCDF-4 Writer
// ============================================================================
ForecastWriter::~ForecastWriter() { close(); }

void ForecastWriter::start_worker_() {
    stop_worker_();
    {
        std::lock_guard<std::mutex> lk(queue_mtx_);
        writer_stop_ = false;
        writer_busy_ = false;
        job_queue_.clear();
    }
    writer_thread_ = std::thread(&ForecastWriter::worker_loop_, this);
}

void ForecastWriter::stop_worker_() {
    if (writer_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(queue_mtx_);
            writer_stop_ = true;
        }
        cv_not_empty_.notify_all();
        writer_thread_.join();
    }
}

void ForecastWriter::worker_loop_() {
    while (true) {
        PendingWriteJob job;
        {
            std::unique_lock<std::mutex> lk(queue_mtx_);
            cv_not_empty_.wait(lk, [&]() { return writer_stop_ || !job_queue_.empty(); });
            if (writer_stop_ && job_queue_.empty()) break;
            job = std::move(job_queue_.front());
            job_queue_.pop_front();
            writer_busy_ = true;
        }
        cv_not_full_.notify_one();

        execute_write_job_(std::move(job));

        {
            std::lock_guard<std::mutex> lk(queue_mtx_);
            writer_busy_ = false;
            if (job_queue_.empty()) {
                cv_idle_.notify_all();
            }
        }
    }
}

void ForecastWriter::flush() {
    if (!writer_thread_.joinable()) return;
    std::unique_lock<std::mutex> lk(queue_mtx_);
    cv_idle_.wait(lk, [&]() { return job_queue_.empty() && !writer_busy_; });
}

void ForecastWriter::close() {
    stop_worker_();
#if defined(KOKKOS_ENABLE_CUDA)
    for (int s = 0; s < STAGE_RING_N; ++s) {
        if (d2h_evts_[s] != nullptr) {
            cudaEventSynchronize(d2h_evts_[s]);
            cudaEventDestroy(d2h_evts_[s]);
            d2h_evts_[s] = nullptr;
        }
        if (pack_evts_[s] != nullptr) {
            cudaEventDestroy(pack_evts_[s]);
            pack_evts_[s] = nullptr;
        }
    }
    if (io_stream_ != nullptr) {
        cudaStreamDestroy(io_stream_);
        io_stream_ = nullptr;
    }
#endif
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    if (ncid_ >= 0) {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        nc_close(ncid_);
        ncid_ = -1;
    }
#endif
}

bool ForecastWriter::create(const std::string& path,
                            const CaseMetadata& meta,
                            const Grid& grid,
                            const State& state,
                            const ForecastWriterOptions& opts) {
    close();
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    cfg_ = grid.cfg;
    members_mode_ = opts.members_mode;
    active_compress_ = opts.compress;
    out_profile_ = opts.out_profile;
    sync_interval_ = std::max(0, opts.sync_interval);
    max_queue_depth_ = std::max<size_t>(1, opts.max_queue_depth);
    time_step_ = 0;
    async_write_ok_ = true;

    // Reset ALL variable IDs cleanly on re-create (essential when toggling OutputProfile::Core vs Full)
    v_time_ = -1;
    v_t2m_mean_ = v_t2m_spr_ = -1;
    v_q2m_mean_ = v_q2m_spr_ = -1;
    v_u10m_mean_ = v_u10m_spr_ = -1;
    v_v10m_mean_ = v_v10m_spr_ = v_wspd10m_mean_ = -1;
    v_u500_mean_ = v_v500_mean_ = -1;
    v_pblh_mean_ = v_hfx_mean_ = v_lhfx_mean_ = v_sw_down_mean_ = v_t_skin_mean_ = -1;
    v_lw_down_mean_ = v_olr_mean_ = v_p_sfc_mean_ = v_mslp_mean_ = v_snow_depth_m_mean_ = -1;
    v_dbz_mean_ = v_dbz_max_ = v_dbz_1km_mean_ = v_prob_dbz40_ = -1;
    v_bt_ir103_mean_ = -1;
    v_dbz_pmm_ = v_dbz_med_ = v_precip_pmm_ = -1;
    v_nmep_dbz40_ = v_nmep_dbz35_ = v_nmep_uh75_ = v_nmep_p10_ = -1;
    v_uh_mean_ = v_uh03_mean_ = v_prob_uh75_ = -1;
    v_swath_uh25_max_ = v_swath_uh03_max_ = v_swath_wup_max_ = v_swath_wdn_max_ = -1;
    v_cape_mean_ = v_mlcape_mean_ = v_sbcin_mean_ = v_lcl_mean_ = v_pwat_mean_ = -1;
    v_srh01_mean_ = v_srh03_mean_ = v_shear06_mean_ = v_stp_mean_ = v_prob_stp1_ = -1;
    v_gust_mean_ = v_swath_gust_max_ = v_prob_gust25_ = -1;
    v_hail_max_ = v_swath_hail_max_ = v_hail_ke_max_ = v_prob_hail25_ = -1;
    v_ltng_mean_ = v_swath_ltng_max_ = -1;
    v_slr_mean_ = v_ptype_mode_ = v_prob_fzra_ = -1;
    v_fzra_accum_mean_ = v_snow_cm_mean_ = -1;
    v_precip_mean_ = v_precip_spr_ = v_prob_p10_ = -1;
    v_snow_mean_ = -1;
    v_mem_t2m_ = v_mem_wspd10m_ = v_mem_dbz_ = v_mem_precip_ = -1;

    const int ne = cfg_.n_ens;
    const int ny = cfg_.ny;
    const int nx = cfg_.nx;
    const int ng = cfg_.ng;

    std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
    if (nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid_) != NC_NOERR) {
        std::cerr << "[ECHO IO] Failed to create forecast file: " << path << "\n";
        return false;
    }

    // Probe runtime Zstd filter (HDF5 filter ID 32015) availability up front so every variable
    // uses a consistent codec with graceful fallback to shuffle+deflate=1 when Zstd plugin is absent.
    if (active_compress_ == ForecastCompression::Zstd) {
        bool zstd_ok = false;
#if defined(ECHO_HAS_NETCDF_FILTER_H) && (ECHO_HAS_NETCDF_FILTER_H == 1)
        if (nc_inq_filter_avail(ncid_, 32015u) == NC_NOERR) {
            zstd_ok = true;
        }
#elif defined(NC_HAS_ZSTD) && (NC_HAS_ZSTD == 1)
        zstd_ok = true;
#endif
        if (!zstd_ok) {
            std::cerr << "[ECHO IO] Warning: Zstd filter (32015) unavailable at runtime; "
                      << "falling back to shuffle+deflate=1.\n";
            active_compress_ = ForecastCompression::Deflate;
        }
    }

    int d_t = -1, d_e = -1, d_y = -1, d_x = -1;
    nc_def_dim(ncid_, "time", NC_UNLIMITED, &d_t);
    nc_def_dim(ncid_, "ens", ne, &d_e);
    nc_def_dim(ncid_, "y", ny, &d_y);
    nc_def_dim(ncid_, "x", nx, &d_x);

    int d2[2]   = {d_y, d_x};
    int d3t[3]  = {d_t, d_y, d_x};
    int d4te[4] = {d_t, d_e, d_y, d_x};

    int v_lat = -1, v_lon = -1, v_ht = -1, v_lm = -1, v_sst = -1;
    nc_def_var(ncid_, "time_s", NC_DOUBLE, 1, &d_t, &v_time_);
    put_text_att(ncid_, v_time_, "units", "seconds since init");

    nc_def_var(ncid_, "lat", NC_FLOAT, 2, d2, &v_lat);
    put_text_att(ncid_, v_lat, "units", "degrees_north");
    nc_def_var(ncid_, "lon", NC_FLOAT, 2, d2, &v_lon);
    put_text_att(ncid_, v_lon, "units", "degrees_east");
    nc_def_var(ncid_, "h_topo", NC_FLOAT, 2, d2, &v_ht);
    put_text_att(ncid_, v_ht, "units", "m");
    nc_def_var(ncid_, "land_mask", NC_FLOAT, 2, d2, &v_lm);
    nc_def_var(ncid_, "sst", NC_FLOAT, 2, d2, &v_sst);
    put_text_att(ncid_, v_sst, "units", "K");

    static constexpr float FORECAST_FILL_VAL = -999.0f;
    // 1024x1024 float32 chunks (~4 MB) align cleanly with Lustre stripes and cut chunk count 3.5x on 3200x2560
    const size_t cy = static_cast<size_t>(std::max(1, std::min(ny, 1024)));
    const size_t cx = static_cast<size_t>(std::max(1, std::min(nx, 1024)));
    const size_t chunk3[3] = {1, cy, cx};
    const size_t chunk4[4] = {1, 1, cy, cx};
    static constexpr size_t VAR_CHUNK_CACHE_BYTES = 8u * 1024u * 1024u;

    auto apply_var_compression = [&](int vid) {
        if (active_compress_ == ForecastCompression::None) {
            return;
        }
        if (active_compress_ == ForecastCompression::Zstd) {
            nc_def_var_deflate(ncid_, vid, /*shuffle=*/1, /*deflate=*/0, /*deflate_level=*/0);
            int zrc = -1;
#if defined(NC_HAS_ZSTD) && (NC_HAS_ZSTD == 1) && defined(ECHO_HAS_NETCDF_FILTER_H) && (ECHO_HAS_NETCDF_FILTER_H == 1)
            zrc = nc_def_var_zstandard(ncid_, vid, /*level=*/1);
#elif defined(ECHO_HAS_NETCDF_FILTER_H) && (ECHO_HAS_NETCDF_FILTER_H == 1)
            const unsigned int zstd_lvl = 1u;
            zrc = nc_def_var_filter(ncid_, vid, 32015u, 1, &zstd_lvl);
#endif
            if (zrc == NC_NOERR) return;
            std::cerr << "[ECHO IO] Warning: Zstd filter failed (rc=" << zrc
                      << "); falling back to shuffle+deflate=1.\n";
            active_compress_ = ForecastCompression::Deflate;
        }
        nc_def_var_deflate(ncid_, vid, /*shuffle=*/1, /*deflate=*/1, /*deflate_level=*/1);
    };

    auto def3 = [&](const char* name, const char* units, int& vid) {
        nc_def_var(ncid_, name, NC_FLOAT, 3, d3t, &vid);
        nc_def_var_chunking(ncid_, vid, NC_CHUNKED, chunk3);
        nc_set_var_chunk_cache(ncid_, vid, VAR_CHUNK_CACHE_BYTES, 521u, 0.75f);
        apply_var_compression(vid);
        nc_def_var_fill(ncid_, vid, NC_FILL, &FORECAST_FILL_VAL);
        put_text_att(ncid_, vid, "units", units);
    };

    const bool subhourly_prof = (out_profile_ == OutputProfile::Subhourly);
    const bool full_prof = (out_profile_ == OutputProfile::Full);

    if (subhourly_prof) {
        // High-frequency 15-min lean 2D stream (NOAA HRRR wrfsubhf-style):
        // composite reflectivity, 2m temperature, 2m humidity + surface pressure (exact Bolton Td2m),
        // precipitable water, and instantaneous 10m surface wind gusts.
        def3("t2m_mean", "K", v_t2m_mean_);
        def3("q2m_mean", "kg kg-1", v_q2m_mean_);
        def3("p_sfc_mean", "Pa", v_p_sfc_mean_);
        put_text_att(ncid_, v_p_sfc_mean_, "standard_name", "surface_air_pressure");
        def3("dbz_comp_mean", "dBZ", v_dbz_mean_);
        def3("pwat_mm_mean", "mm", v_pwat_mean_);
        def3("gust_10m_mean", "m s-1", v_gust_mean_);
    } else {
    // Core ~15 operational forecast fields (written in BOTH OutputProfile::Core and OutputProfile::Full)
    def3("t2m_mean", "K", v_t2m_mean_);
    def3("t2m_spread", "K", v_t2m_spr_);
    def3("q2m_mean", "kg kg-1", v_q2m_mean_);
    def3("u10m_mean", "m s-1", v_u10m_mean_);
    def3("v10m_mean", "m s-1", v_v10m_mean_);
    def3("wind10m_mean", "m s-1", v_wspd10m_mean_);
    def3("u500_mean", "m s-1", v_u500_mean_);
    def3("v500_mean", "m s-1", v_v500_mean_);
    def3("pblh_mean", "m", v_pblh_mean_);
    def3("dbz_comp_mean", "dBZ", v_dbz_mean_);
    def3("dbz_comp_max", "dBZ", v_dbz_max_);
    def3("bt_ir103_mean", "K", v_bt_ir103_mean_);
    put_text_att(ncid_, v_bt_ir103_mean_, "long_name",
                 "Simulated GOES ABI Band 13 (10.3 um) Brightness Temperature");
    def3("uh_2_5_mean", "m2 s-2", v_uh_mean_);
    def3("cape_mean", "J kg-1", v_cape_mean_);
    def3("precip_total_mean", "mm", v_precip_mean_);
    def3("snow_swe_mean", "mm", v_snow_mean_);

    if (ne >= 2) {
        auto def_nmep = [&](const char* name, int& vid) {
            def3(name, "1", vid);
            const double r_km = 40.0;
            const double s_km = 40.0;
            nc_put_att_double(ncid_, vid, "nmep_radius_km", NC_DOUBLE, 1, &r_km);
            nc_put_att_double(ncid_, vid, "nmep_sigma_km", NC_DOUBLE, 1, &s_km);
        };
        def3("dbz_comp_pmm", "dBZ", v_dbz_pmm_);
        def3("precip_pmm", "mm", v_precip_pmm_);
        def_nmep("nmep_dbz_40_40km", v_nmep_dbz40_);
        def_nmep("nmep_uh_75_40km", v_nmep_uh75_);
        if (full_prof) {
            def3("dbz_comp_med", "dBZ", v_dbz_med_);
            def_nmep("nmep_dbz_35_40km", v_nmep_dbz35_);
            def_nmep("nmep_precip_10mm_40km", v_nmep_p10_);
        }
    }

    if (full_prof) {
        def3("q2m_spread", "kg kg-1", v_q2m_spr_);
        def3("u10m_spread", "m s-1", v_u10m_spr_);
        def3("v10m_spread", "m s-1", v_v10m_spr_);
        def3("hfx_mean", "W m-2", v_hfx_mean_);
        def3("lhfx_mean", "W m-2", v_lhfx_mean_);
        def3("sw_down_mean", "W m-2", v_sw_down_mean_);
        def3("lw_down_mean", "W m-2", v_lw_down_mean_);
        put_text_att(ncid_, v_lw_down_mean_, "standard_name", "surface_downwelling_longwave_flux_in_air");
        def3("olr_mean", "W m-2", v_olr_mean_);
        put_text_att(ncid_, v_olr_mean_, "standard_name", "toa_outgoing_longwave_flux");
        def3("p_sfc_mean", "Pa", v_p_sfc_mean_);
        put_text_att(ncid_, v_p_sfc_mean_, "standard_name", "surface_air_pressure");
        def3("mslp_mean", "Pa", v_mslp_mean_);
        put_text_att(ncid_, v_mslp_mean_, "standard_name", "air_pressure_at_mean_sea_level");
        def3("snow_depth_m_mean", "m", v_snow_depth_m_mean_);
        put_text_att(ncid_, v_snow_depth_m_mean_, "standard_name", "surface_snow_thickness");
        def3("t_skin_mean", "K", v_t_skin_mean_);
        def3("dbz_1km_mean", "dBZ", v_dbz_1km_mean_);
        def3("prob_dbz_40", "1", v_prob_dbz40_);
        def3("uh_0_3_mean", "m2 s-2", v_uh03_mean_);
        def3("prob_uh_75", "1", v_prob_uh75_);
        def3("swath_uh_2_5_max", "m2 s-2", v_swath_uh25_max_);
        def3("swath_uh_0_3_max", "m2 s-2", v_swath_uh03_max_);
        def3("swath_w_up_max", "m s-1", v_swath_wup_max_);
        def3("swath_w_dn_max", "m s-1", v_swath_wdn_max_);
        def3("mlcape_mean", "J kg-1", v_mlcape_mean_);
        def3("sbcin_mean", "J kg-1", v_sbcin_mean_);
        def3("lcl_m_mean", "m", v_lcl_mean_);
        def3("pwat_mm_mean", "mm", v_pwat_mean_);
        def3("srh_0_1_mean", "m2 s-2", v_srh01_mean_);
        def3("srh_0_3_mean", "m2 s-2", v_srh03_mean_);
        def3("shear_0_6_mean", "m s-1", v_shear06_mean_);
        def3("stp_mean", "1", v_stp_mean_);
        def3("prob_stp_1", "1", v_prob_stp1_);
        def3("gust_10m_mean", "m s-1", v_gust_mean_);
        def3("swath_gust_10m_max", "m s-1", v_swath_gust_max_);
        def3("prob_gust_25ms", "1", v_prob_gust25_);
        def3("hail_diam_mm_max", "mm", v_hail_max_);
        def3("swath_hail_mm_max", "mm", v_swath_hail_max_);
        def3("hail_ke_max", "J m-2", v_hail_ke_max_);
        def3("prob_hail_25mm", "1", v_prob_hail25_);
        def3("lightning_rate_mean", "flashes km-2 5min-1", v_ltng_mean_);
        def3("swath_lightning_max", "flashes km-2 5min-1", v_swath_ltng_max_);
        def3("slr_mean", "1", v_slr_mean_);
        def3("ptype_mode", "code", v_ptype_mode_);
        def3("prob_fzra", "1", v_prob_fzra_);
        def3("fzra_accum_mm_mean", "mm", v_fzra_accum_mean_);
        def3("snow_accum_cm_mean", "cm", v_snow_cm_mean_);
        def3("precip_total_spread", "mm", v_precip_spr_);
        def3("prob_precip_10mm", "1", v_prob_p10_);
    }

    if (members_mode_ != MembersExportMode::None) {
        auto def4 = [&](const char* name, const char* units, int& vid) {
            nc_def_var(ncid_, name, NC_FLOAT, 4, d4te, &vid);
            nc_def_var_chunking(ncid_, vid, NC_CHUNKED, chunk4);
            nc_set_var_chunk_cache(ncid_, vid, VAR_CHUNK_CACHE_BYTES, 521u, 0.75f);
            apply_var_compression(vid);
            nc_def_var_fill(ncid_, vid, NC_FILL, &FORECAST_FILL_VAL);
            put_text_att(ncid_, vid, "units", units);
        };
        if (members_mode_ == MembersExportMode::All) {
            def4("member_t2m", "K", v_mem_t2m_);
            def4("member_wind10m", "m s-1", v_mem_wspd10m_);
        }
        def4("member_dbz_comp", "dBZ", v_mem_dbz_);
        def4("member_precip_total", "mm", v_mem_precip_);
    }
    }

    put_text_att(ncid_, NC_GLOBAL, "Conventions", "CF-1.10");
    put_text_att(ncid_, NC_GLOBAL, "title", "ECHO Ensemble Non-Hydrostatic Forecast");
    put_text_att(ncid_, NC_GLOBAL, "valid_time_init_utc", meta.valid_time_utc);
    put_text_att(ncid_, NC_GLOBAL, "source_model", meta.source_model);
    put_text_att(ncid_, NC_GLOBAL, "compression", to_string(active_compress_));
    put_text_att(ncid_, NC_GLOBAL, "out_profile", to_string(out_profile_));
    nc_put_att_double(ncid_, NC_GLOBAL, "dx", NC_DOUBLE, 1, &cfg_.dx);
    nc_put_att_double(ncid_, NC_GLOBAL, "dy", NC_DOUBLE, 1, &cfg_.dy);
    nc_put_att_double(ncid_, NC_GLOBAL, "ref_lat", NC_DOUBLE, 1, &cfg_.ref_lat);
    nc_put_att_double(ncid_, NC_GLOBAL, "ref_lon", NC_DOUBLE, 1, &cfg_.ref_lon);
    nc_put_att_double(ncid_, NC_GLOBAL, "truelat1", NC_DOUBLE, 1, &cfg_.truelat1);
    nc_put_att_double(ncid_, NC_GLOBAL, "truelat2", NC_DOUBLE, 1, &cfg_.truelat2);
    nc_enddef(ncid_);

    // Write static 2D geography once
    auto h_lat = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lat);
    auto h_lon = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
    auto h_ht  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.h_topo);
    auto h_lm  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);
    auto h_sst = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.sst);

    std::vector<float> b2(static_cast<size_t>(ny) * nx);
    auto write_static2 = [&](int vid, auto& hv) {
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
                b2[static_cast<size_t>(j) * nx + i] = static_cast<float>(hv(j + ng, i + ng));
        nc_put_var_float(ncid_, vid, b2.data());
    };
    write_static2(v_lat, h_lat);
    write_static2(v_lon, h_lon);
    write_static2(v_ht, h_ht);
    write_static2(v_lm, h_lm);
    write_static2(v_sst, h_sst);

    stream_dir_.clear();
    stream_htopo_.clear();
    stream_stride_ = (ny >= 256 && nx >= 256) ? 4 : 1;
    if (!subhourly_prof) {
        if (const char* sdir = std::getenv("ECHO_STREAM_DIR"); sdir != nullptr && sdir[0] != '\0') {
            stream_dir_ = sdir;
            std::error_code ec;
            std::filesystem::create_directories(stream_dir_, ec);
            const int ny_s = ny / stream_stride_;
            const int nx_s = nx / stream_stride_;
            stream_htopo_.resize(static_cast<size_t>(ny_s) * nx_s);
            for (int js = 0; js < ny_s; ++js) {
                for (int is = 0; is < nx_s; ++is) {
                    float v = static_cast<float>(h_ht(js * stream_stride_ + ng, is * stream_stride_ + ng));
                    stream_htopo_[static_cast<size_t>(js) * nx_s + is] = std::isfinite(v) ? v : -999.0f;
                }
            }
        }
    }

    tmp_mean_       = View2D<Real>("fw.mean", cfg_.ny_tot(), cfg_.nx_tot());
    tmp_spread_     = View2D<Real>("fw.spread", cfg_.ny_tot(), cfg_.nx_tot());
    tmp_prob_       = View2D<Real>("fw.prob", cfg_.ny_tot(), cfg_.nx_tot());
    if (!subhourly_prof) {
        if (cfg_.enable_map_factors) {
            tmp_u_hold_ = View2D<Real>("fw.u_hold", cfg_.ny_tot(), cfg_.nx_tot());
        }
        tmp_wspd_       = View3D<Real>("fw.wspd", ne, cfg_.ny_tot(), cfg_.nx_tot());
        tmp_precip_tot_ = View3D<Real>("fw.ptot", ne, cfg_.ny_tot(), cfg_.nx_tot());
    }
    for (int s = 0; s < STAGE_RING_N; ++s) {
        stage_d2d_ring_[s] = StageDev2D("fw.stage_d2d." + std::to_string(s), ny, nx);
        if constexpr (!std::is_same_v<MemSpace, StageHostMemSpace>) {
            stage_h2d_ring_[s] = StageHost2D("fw.stage_h2d." + std::to_string(s), ny, nx);
        }
    }
#if defined(KOKKOS_ENABLE_CUDA)
    if (io_stream_ == nullptr) {
        if (cudaStreamCreateWithFlags(&io_stream_, cudaStreamNonBlocking) != cudaSuccess) {
            io_stream_ = nullptr;
        }
    }
    for (int s = 0; s < STAGE_RING_N; ++s) {
        if (pack_evts_[s] == nullptr) {
            if (cudaEventCreateWithFlags(&pack_evts_[s], cudaEventDisableTiming) != cudaSuccess) {
                pack_evts_[s] = nullptr;
            }
        }
        if (d2h_evts_[s] == nullptr) {
            if (cudaEventCreateWithFlags(&d2h_evts_[s], cudaEventDisableTiming) != cudaSuccess) {
                d2h_evts_[s] = nullptr;
            }
        }
    }
#endif

    start_worker_();
    return true;
#else
    (void)path; (void)meta; (void)grid; (void)state; (void)opts;
    return false;
#endif
}

bool ForecastWriter::append_step(double sim_time_s,
                                 const Grid& grid,
                                 const ReferenceState& ref,
                                 const State& state,
                                 ensemble::EnsembleDiagnostics& diag,
                                 bool skip_diag_compute) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    if (ncid_ < 0) return false;
    const int ne = cfg_.n_ens;
    const int ny = cfg_.ny;
    const int nx = cfg_.nx;
    const int ng = cfg_.ng;
    const size_t n2 = static_cast<size_t>(ny) * static_cast<size_t>(nx);

    if (!skip_diag_compute) {
        ensemble::compute_convective_diagnostics(grid, ref, state, diag);
    }

    const bool need_derived_2d = (v_wspd10m_mean_ >= 0 || v_precip_mean_ >= 0 ||
                                  v_precip_spr_ >= 0 || v_prob_p10_ >= 0 ||
                                  v_precip_pmm_ >= 0 || v_nmep_p10_ >= 0 ||
                                  v_mem_wspd10m_ >= 0 || v_mem_precip_ >= 0);
    if (need_derived_2d) {
        auto u10 = state.sfc.u10m;
        auto v10 = state.sfc.v10m;
        auto pr  = state.precip_rain;
        auto pi  = state.precip_ice;
        auto wspd = tmp_wspd_;
        auto ptot = tmp_precip_tot_;

        Kokkos::parallel_for(
            "fw.derived_2d",
            make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
            KOKKOS_LAMBDA(int e, int j, int i) {
                Real u_v = u10(e, j, i);
                Real v_v = v10(e, j, i);
                wspd(e, j, i) = Kokkos::sqrt(u_v * u_v + v_v * v_v);
                ptot(e, j, i) = pr(e, j, i) + pi(e, j, i);
            });
    }

    PendingWriteJob job;
    job.t_idx = static_cast<size_t>(time_step_);
    job.sim_time_s = sim_time_s;
    job.ne = ne;
    job.ny = ny;
    job.nx = nx;
    job.dx_m = static_cast<float>(cfg_.dx);
    job.dy_m = static_cast<float>(cfg_.dy);
    job.fields2d.reserve(72);

    static constexpr float FORECAST_FILL_VAL = -999.0f;
    int ring_cursor = 0;

#if defined(KOKKOS_ENABLE_CUDA)
    struct PendingRingSlot {
        float* dst = nullptr;
        bool active = false;
    };
    PendingRingSlot ring_pending[STAGE_RING_N];
    bool use_async_ring = (io_stream_ != nullptr);
    for (int s = 0; s < STAGE_RING_N; ++s) {
        if (pack_evts_[s] == nullptr || d2h_evts_[s] == nullptr) {
            use_async_ring = false;
        }
    }
    cudaStream_t kokkos_stream = nullptr;
    if constexpr (std::is_same_v<ExecSpace, Kokkos::Cuda>) {
        kokkos_stream = ExecSpace{}.cuda_stream();
    } else {
        use_async_ring = false;
    }
#endif

    auto drain_slot = [&](int s) {
#if defined(KOKKOS_ENABLE_CUDA)
        if (ring_pending[s].active) {
            cudaEventSynchronize(d2h_evts_[s]);
            std::memcpy(ring_pending[s].dst, stage_h2d_ring_[s].data(), n2 * sizeof(float));
            ring_pending[s].dst = nullptr;
            ring_pending[s].active = false;
        }
#else
        (void)s;
#endif
    };

    auto drain_all_slots = [&]() {
        for (int s = 0; s < STAGE_RING_N; ++s) {
            drain_slot(s);
        }
    };

    auto acquire_slot = [&]() -> int {
        const int s = ring_cursor;
        ring_cursor = (ring_cursor + 1) % STAGE_RING_N;
        drain_slot(s);
        return s;
    };

    auto submit_slot = [&](int s, float* dst) {
#if defined(KOKKOS_ENABLE_CUDA)
        if (use_async_ring) {
            cudaEventRecord(pack_evts_[s], kokkos_stream);
            cudaStreamWaitEvent(io_stream_, pack_evts_[s], 0);
            cudaMemcpyAsync(stage_h2d_ring_[s].data(), stage_d2d_ring_[s].data(),
                            n2 * sizeof(float), cudaMemcpyDeviceToHost, io_stream_);
            cudaEventRecord(d2h_evts_[s], io_stream_);
            ring_pending[s].dst = dst;
            ring_pending[s].active = true;
            return;
        }
#endif
        if constexpr (std::is_same_v<MemSpace, StageHostMemSpace>) {
            Kokkos::fence();
            std::memcpy(dst, stage_d2d_ring_[s].data(), n2 * sizeof(float));
        } else {
            Kokkos::deep_copy(stage_h2d_ring_[s], stage_d2d_ring_[s]);
            std::memcpy(dst, stage_h2d_ring_[s].data(), n2 * sizeof(float));
        }
    };

    auto stage2d = [&](int vid, const View2D<Real>& v2) {
        if (vid < 0) return;
        const int s = acquire_slot();
        pack_interior_2d_f32(v2, ng, ny, nx, FORECAST_FILL_VAL, stage_d2d_ring_[s]);
        std::vector<float> b2(n2);
        float* dst = b2.data();
        job.fields2d.emplace_back(vid, std::move(b2));
        submit_slot(s, dst);
    };

    auto stats_and_write = [&](const View3D<Real>& f3, Real thresh, int vm, int vs, int vp) {
        if (vm < 0 && vs < 0 && vp < 0) return;
        ensemble::compute_ensemble_stats(cfg_, f3, thresh, tmp_mean_, tmp_spread_, tmp_prob_);
        stage2d(vm, tmp_mean_);
        stage2d(vs, tmp_spread_);
        stage2d(vp, tmp_prob_);
    };

    stats_and_write(state.sfc.t2m,      Real(273.15), v_t2m_mean_, v_t2m_spr_, -1);
    stats_and_write(state.sfc.q2m,      Real(0.01),   v_q2m_mean_, v_q2m_spr_, -1);
    if (v_u10m_mean_ >= 0 || v_u10m_spr_ >= 0 || v_v10m_mean_ >= 0 || v_v10m_spr_ >= 0) {
    if (cfg_.enable_map_factors) {
        // P13-VER1: Rotate each ensemble member (u10m, v10m) from LCC grid-relative to CF-1.10
        // Earth-relative (East/North) BEFORE computing both ensemble mean AND ensemble spread.
        auto u10_v = state.sfc.u10m;
        auto v10_v = state.sfc.v10m;
        auto lon_v = grid.lon;
        const auto proj = grid.proj;
        auto d_um = tmp_mean_;
        auto d_us = tmp_spread_;
        auto d_vm = tmp_u_hold_;
        auto d_vs = tmp_prob_;
        const Real inv_ne = Real(1.0) / static_cast<Real>(std::max(1, ne));
        const Real inv_nm1 = (ne > 1) ? (Real(1.0) / static_cast<Real>(ne - 1)) : Real(0.0);
        Kokkos::parallel_for(
            "fw.u10v10_earth_stats",
            Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
                {ng, ng}, {ng + ny, ng + nx}),
            KOKKOS_LAMBDA(int gj, int gi) {
                const double lon_d = static_cast<double>(lon_v(gj, gi));
                Real sum_u = Real(0.0), sum_v = Real(0.0);
                for (int e = 0; e < ne; ++e) {
                    Real ue = Real(0.0), vn = Real(0.0);
                    proj.grid_to_earth_wind(u10_v(e, gj, gi), v10_v(e, gj, gi), lon_d, ue, vn);
                    sum_u += ue;
                    sum_v += vn;
                }
                const Real mu_u = sum_u * inv_ne;
                const Real mu_v = sum_v * inv_ne;
                Real var_u = Real(0.0), var_v = Real(0.0);
                if (ne > 1) {
                    for (int e = 0; e < ne; ++e) {
                        Real ue = Real(0.0), vn = Real(0.0);
                        proj.grid_to_earth_wind(u10_v(e, gj, gi), v10_v(e, gj, gi), lon_d, ue, vn);
                        const Real du = ue - mu_u;
                        const Real dv = vn - mu_v;
                        var_u += du * du;
                        var_v += dv * dv;
                    }
                    var_u *= inv_nm1;
                    var_v *= inv_nm1;
                }
                d_um(gj, gi) = mu_u;
                d_vm(gj, gi) = mu_v;
                d_us(gj, gi) = Kokkos::sqrt(Kokkos::max(Real(0.0), var_u));
                d_vs(gj, gi) = Kokkos::sqrt(Kokkos::max(Real(0.0), var_v));
            });
        stage2d(v_u10m_mean_, d_um);
        stage2d(v_u10m_spr_,  d_us);
        stage2d(v_v10m_mean_, d_vm);
        stage2d(v_v10m_spr_,  d_vs);
    } else {
        stats_and_write(state.sfc.u10m, Real(0.0), v_u10m_mean_, v_u10m_spr_, -1);
        stats_and_write(state.sfc.v10m, Real(0.0), v_v10m_mean_, v_v10m_spr_, -1);
    }
    }
    stats_and_write(tmp_wspd_,          Real(15.0),   v_wspd10m_mean_, -1, -1);
    // 500 hPa jet ensemble-mean wind (explicitly -999.0f wherever p_sfc < 500 hPa; rotated on GPU under LCC)
    if (v_u500_mean_ >= 0 && v_v500_mean_ >= 0 &&
        diag.u500_mean.extent_int(0) >= ng + ny && diag.u500_mean.extent_int(1) >= ng + nx &&
        diag.v500_mean.extent_int(0) >= ng + ny && diag.v500_mean.extent_int(1) >= ng + nx) {
        if (cfg_.enable_map_factors) {
            const int s0 = acquire_slot();
            const int s1 = acquire_slot();
            rotate_lcc_winds_to_earth_2d_f32(diag.u500_mean, diag.v500_mean, grid.lon, grid.proj,
                                             ng, ny, nx, /*check_fill_sentinel=*/true,
                                             FORECAST_FILL_VAL, stage_d2d_ring_[s0], stage_d2d_ring_[s1]);
            std::vector<float> bu5(n2), bv5(n2);
            float* dst_u = bu5.data();
            float* dst_v = bv5.data();
            job.fields2d.emplace_back(v_u500_mean_, std::move(bu5));
            job.fields2d.emplace_back(v_v500_mean_, std::move(bv5));
            submit_slot(s0, dst_u);
            submit_slot(s1, dst_v);
        } else {
            stage2d(v_u500_mean_, diag.u500_mean);
            stage2d(v_v500_mean_, diag.v500_mean);
        }
    }
    stats_and_write(state.sfc.pblh,     Real(1000.0), v_pblh_mean_, -1, -1);
    stats_and_write(state.sfc.hfx,      Real(100.0),  v_hfx_mean_, -1, -1);
    stats_and_write(state.sfc.lhfx,     Real(100.0),  v_lhfx_mean_, -1, -1);
    stats_and_write(state.sfc.sw_down,  Real(200.0),  v_sw_down_mean_, -1, -1);
    stats_and_write(state.sfc.lw_down,  Real(300.0),  v_lw_down_mean_, -1, -1);
    stats_and_write(state.sfc.t_skin,   Real(273.15), v_t_skin_mean_, -1, -1);
    stats_and_write(diag.dbz_comp,        Real(40.0),   v_dbz_mean_, -1, v_prob_dbz40_);
    if (v_bt_ir103_mean_ >= 0) {
        compute_bt_ir103_mean_2d(grid, ref, state, tmp_mean_);
        stage2d(v_bt_ir103_mean_, tmp_mean_);
    }
    if (v_olr_mean_ >= 0) {
        compute_olr_mean_2d(grid, ref, state, tmp_mean_);
        stage2d(v_olr_mean_, tmp_mean_);
    }
    if (v_p_sfc_mean_ >= 0) {
        compute_p_sfc_mean_2d(grid, ref, state, tmp_mean_);
        stage2d(v_p_sfc_mean_, tmp_mean_);
    }
    if (v_mslp_mean_ >= 0) {
        compute_mslp_mean_2d(grid, ref, state, tmp_mean_);
        stage2d(v_mslp_mean_, tmp_mean_);
    }
    if (v_snow_depth_m_mean_ >= 0) {
        compute_snow_depth_m_mean_2d(grid, state, tmp_mean_);
        stage2d(v_snow_depth_m_mean_, tmp_mean_);
    }
    stats_and_write(diag.dbz_1km,         Real(40.0),   v_dbz_1km_mean_, -1, -1);
    stats_and_write(diag.uh_2_5,          Real(75.0),   v_uh_mean_, -1, v_prob_uh75_);
    stats_and_write(diag.uh_0_3,          Real(50.0),   v_uh03_mean_, -1, -1);
    stats_and_write(diag.cape,            Real(1000.0), v_cape_mean_, -1, -1);
    stats_and_write(diag.mlcape,          Real(1000.0), v_mlcape_mean_, -1, -1);
    stats_and_write(diag.sbcin,           Real(-50.0),  v_sbcin_mean_, -1, -1);
    stats_and_write(diag.lcl_m,           Real(1000.0), v_lcl_mean_, -1, -1);
    stats_and_write(diag.pwat_mm,         Real(30.0),   v_pwat_mean_, -1, -1);
    stats_and_write(diag.srh_0_1,         Real(150.0),  v_srh01_mean_, -1, -1);
    stats_and_write(diag.srh_0_3,         Real(250.0),  v_srh03_mean_, -1, -1);
    stats_and_write(diag.shear_0_6,       Real(20.0),   v_shear06_mean_, -1, -1);
    stats_and_write(diag.stp,             Real(1.0),    v_stp_mean_, -1, v_prob_stp1_);
    stats_and_write(diag.gust_10m,        Real(25.0),   v_gust_mean_, -1, v_prob_gust25_);
    stats_and_write(diag.hail_diam_mm,    Real(25.0),   -1, -1, v_prob_hail25_);
    stats_and_write(diag.lightning_rate,  Real(1.0),    v_ltng_mean_, -1, -1);
    stats_and_write(diag.slr,             Real(10.0),   v_slr_mean_, -1, -1);
    stats_and_write(diag.fzra_accum_mm,   Real(2.0),    v_fzra_accum_mean_, -1, -1);
    stats_and_write(diag.snow_accum_cm,   Real(5.0),    v_snow_cm_mean_, -1, -1);
    stats_and_write(tmp_precip_tot_,      Real(10.0),   v_precip_mean_, v_precip_spr_, v_prob_p10_);
    stats_and_write(state.sfc.snow_swe,   Real(5.0),    v_snow_mean_, -1, -1);

    // Helper: write ensemble-max 2D envelope (paintball / severe swath maximum)
    auto max_and_write = [&](const View3D<Real>& f3, Real init_lo, int vid) {
        if (vid < 0) return;
        compute_ens_max_2d(f3, init_lo, ne, ng, ny, nx, tmp_mean_);
        stage2d(vid, tmp_mean_);
    };
    max_and_write(diag.dbz_comp,        Real(-30.0), v_dbz_max_);
    max_and_write(diag.swath_uh_2_5,    Real(0.0),   v_swath_uh25_max_);
    max_and_write(diag.swath_uh_0_3,    Real(0.0),   v_swath_uh03_max_);
    max_and_write(diag.swath_w_up,      Real(0.0),   v_swath_wup_max_);
    max_and_write(diag.swath_w_dn,      Real(0.0),   v_swath_wdn_max_);
    max_and_write(diag.swath_gust_10m,  Real(0.0),   v_swath_gust_max_);
    max_and_write(diag.hail_diam_mm,    Real(0.0),   v_hail_max_);
    max_and_write(diag.swath_hail_mm,   Real(0.0),   v_swath_hail_max_);
    max_and_write(diag.hail_ke,         Real(0.0),   v_hail_ke_max_);
    max_and_write(diag.swath_lightning, Real(0.0),   v_swath_ltng_max_);

    // Dominant Bourgouin P-Type mode & ensemble probability of Freezing Rain (code == 2)
    if (v_ptype_mode_ >= 0 || v_prob_fzra_ >= 0) {
        auto pt_v = diag.ptype;
        auto pt_mode = tmp_mean_;
        auto p_fzra  = tmp_prob_;
        Kokkos::parallel_for(
            "fw.ptype_mode",
            Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
                {ng, ng}, {ng + ny, ng + nx}),
            KOKKOS_LAMBDA(int j, int i) {
                int cnt[5] = {0, 0, 0, 0, 0};
                for (int e = 0; e < ne; ++e) {
                    int c = Kokkos::max(0, Kokkos::min(4, static_cast<int>(pt_v(e, j, i) + Real(0.5))));
                    cnt[c] += 1;
                }
                int best_c = 0, best_n = cnt[0];
                for (int c = 1; c <= 4; ++c) {
                    if (cnt[c] > best_n) { best_n = cnt[c]; best_c = c; }
                }
                pt_mode(j, i) = static_cast<Real>(best_c);
                p_fzra(j, i)  = static_cast<Real>(cnt[2]) / static_cast<Real>(ne);
            });
        stage2d(v_ptype_mode_, pt_mode);
        stage2d(v_prob_fzra_, p_fzra);
    }

    auto copy_3d_interior = [&](const View3D<Real>& f3, float nonfinite_val, std::vector<float>& dst_vec) {
        dst_vec.resize(static_cast<size_t>(ne) * n2);
        for (int e = 0; e < ne; ++e) {
            const int s = acquire_slot();
            pack_interior_3d_slice_f32(f3, e, ng, ny, nx, nonfinite_val, stage_d2d_ring_[s]);
            submit_slot(s, dst_vec.data() + static_cast<size_t>(e) * n2);
        }
    };

    const bool need_dbz_ens  = (ne >= 2) && (v_dbz_pmm_ >= 0 || v_dbz_med_ >= 0 || v_nmep_dbz40_ >= 0 || v_nmep_dbz35_ >= 0);
    const bool need_prp_ens  = (ne >= 2) && (v_precip_pmm_ >= 0 || v_nmep_p10_ >= 0);
    const bool need_uh_ens   = (ne >= 2) && (v_nmep_uh75_ >= 0);
    const bool want_mem_dbz  = (v_mem_dbz_ >= 0);
    const bool want_mem_prp  = (v_mem_precip_ >= 0);
    if (need_dbz_ens || want_mem_dbz) {
        copy_3d_interior(diag.dbz_comp, -30.0f, job.mem_dbz);
        job.write_mem_dbz = want_mem_dbz;
    }
    if (need_prp_ens || want_mem_prp) {
        copy_3d_interior(tmp_precip_tot_, 0.0f, job.mem_precip);
        job.write_mem_precip = want_mem_prp;
    }
    if (need_uh_ens) {
        copy_3d_interior(diag.uh_2_5, 0.0f, job.mem_uh25);
    }
    if (members_mode_ == MembersExportMode::All) {
        job.fields3d.reserve(2);
        if (v_mem_t2m_ >= 0) {
            job.fields3d.emplace_back(v_mem_t2m_, std::vector<float>{});
            copy_3d_interior(state.sfc.t2m, FORECAST_FILL_VAL, job.fields3d.back().second);
        }
        if (v_mem_wspd10m_ >= 0) {
            job.fields3d.emplace_back(v_mem_wspd10m_, std::vector<float>{});
            copy_3d_interior(tmp_wspd_, FORECAST_FILL_VAL, job.fields3d.back().second);
        }
    }

    // Complete all in-flight async D2H ring transfers before handing job to the writer thread
    drain_all_slots();

    // Enqueue into persistent background worker (bounded queue depth absorbs Lustre jitter
    // with zero GPU stall while capping peak host staging RAM)
    {
        std::unique_lock<std::mutex> lk(queue_mtx_);
        cv_not_full_.wait(lk, [&]() { return job_queue_.size() < max_queue_depth_ || writer_stop_; });
        job_queue_.push_back(std::move(job));
    }
    cv_not_empty_.notify_one();

    ++time_step_;
    return async_write_ok_.load();
#else
    (void)sim_time_s; (void)grid; (void)ref; (void)state; (void)diag;
    return false;
#endif
}

void ForecastWriter::execute_write_job_(PendingWriteJob&& j) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    // Compute PMM, Median & 40 km NMEP off-GPU & outside NetCDF lock
    const size_t n2 = static_cast<size_t>(j.ny) * static_cast<size_t>(j.nx);
    if (j.ne >= 2 && n2 > 0) {
        if ((v_dbz_pmm_ >= 0 || v_dbz_med_ >= 0) && j.mem_dbz.size() == static_cast<size_t>(j.ne) * n2) {
            std::vector<float> b_pmm(n2), b_med(n2);
            ens_prod::compute_dbz_pmm_and_median(
                j.mem_dbz.data(), j.ne, j.ny, j.nx,
                (v_dbz_pmm_ >= 0) ? b_pmm.data() : nullptr,
                (v_dbz_med_ >= 0) ? b_med.data() : nullptr);
            if (v_dbz_pmm_ >= 0) j.fields2d.emplace_back(v_dbz_pmm_, std::move(b_pmm));
            if (v_dbz_med_ >= 0) j.fields2d.emplace_back(v_dbz_med_, std::move(b_med));
        }
        if (v_precip_pmm_ >= 0 && j.mem_precip.size() == static_cast<size_t>(j.ne) * n2) {
            std::vector<float> b_prp(n2);
            ens_prod::compute_precip_pmm(j.mem_precip.data(), j.ne, j.ny, j.nx, b_prp.data());
            j.fields2d.emplace_back(v_precip_pmm_, std::move(b_prp));
        }
        if (v_nmep_dbz40_ >= 0 && j.mem_dbz.size() == static_cast<size_t>(j.ne) * n2) {
            std::vector<float> b_n40(n2);
            ens_prod::compute_nmep_40km(j.mem_dbz.data(), j.ne, j.ny, j.nx, 40.0f,
                                        j.dx_m, j.dy_m, b_n40.data(), 40.0f, 40.0f);
            j.fields2d.emplace_back(v_nmep_dbz40_, std::move(b_n40));
        }
        if (v_nmep_dbz35_ >= 0 && j.mem_dbz.size() == static_cast<size_t>(j.ne) * n2) {
            std::vector<float> b_n35(n2);
            ens_prod::compute_nmep_40km(j.mem_dbz.data(), j.ne, j.ny, j.nx, 35.0f,
                                        j.dx_m, j.dy_m, b_n35.data(), 40.0f, 40.0f);
            j.fields2d.emplace_back(v_nmep_dbz35_, std::move(b_n35));
        }
        if (v_nmep_uh75_ >= 0 && j.mem_uh25.size() == static_cast<size_t>(j.ne) * n2) {
            std::vector<float> b_nuh(n2);
            ens_prod::compute_nmep_40km(j.mem_uh25.data(), j.ne, j.ny, j.nx, 75.0f,
                                        j.dx_m, j.dy_m, b_nuh.data(), 40.0f, 40.0f);
            j.fields2d.emplace_back(v_nmep_uh75_, std::move(b_nuh));
        }
        if (v_nmep_p10_ >= 0 && j.mem_precip.size() == static_cast<size_t>(j.ne) * n2) {
            std::vector<float> b_np10(n2);
            ens_prod::compute_nmep_40km(j.mem_precip.data(), j.ne, j.ny, j.nx, 10.0f,
                                        j.dx_m, j.dy_m, b_np10.data(), 40.0f, 40.0f);
            j.fields2d.emplace_back(v_nmep_p10_, std::move(b_np10));
        }
    }

    bool ok = true;
    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        ok = (nc_put_var1_double(ncid_, v_time_, &j.t_idx, &j.sim_time_s) == NC_NOERR);
        const size_t s3[3] = {j.t_idx, 0, 0};
        const size_t c3[3] = {1, static_cast<size_t>(j.ny), static_cast<size_t>(j.nx)};
        for (const auto& f : j.fields2d) {
            if (nc_put_vara_float(ncid_, f.first, s3, c3, f.second.data()) != NC_NOERR) ok = false;
        }
        const size_t s4[4] = {j.t_idx, 0, 0, 0};
        const size_t c4[4] = {1, static_cast<size_t>(j.ne), static_cast<size_t>(j.ny), static_cast<size_t>(j.nx)};
        for (const auto& f : j.fields3d) {
            if (nc_put_vara_float(ncid_, f.first, s4, c4, f.second.data()) != NC_NOERR) ok = false;
        }
        if (j.write_mem_dbz && v_mem_dbz_ >= 0 && !j.mem_dbz.empty()) {
            if (nc_put_vara_float(ncid_, v_mem_dbz_, s4, c4, j.mem_dbz.data()) != NC_NOERR) ok = false;
        }
        if (j.write_mem_precip && v_mem_precip_ >= 0 && !j.mem_precip.empty()) {
            if (nc_put_vara_float(ncid_, v_mem_precip_, s4, c4, j.mem_precip.data()) != NC_NOERR) ok = false;
        }
        // Flush immediately on f000 (j.t_idx == 0) so post-Boost DA preview scripts can read
        // f000 right away, then every sync_interval_ frames thereafter.
        if (sync_interval_ > 0 && (j.t_idx == 0 || ((j.t_idx + 1) % static_cast<size_t>(sync_interval_) == 0))) {
            if (nc_sync(ncid_) != NC_NOERR) ok = false;
        }
    }

    // Optional zero-HDF5-lock live binary frame stream ($ECHO_STREAM_DIR/f{HHH}.bin or f{HHH}m{MM}.bin)
    if (!stream_dir_.empty() && stream_stride_ > 0) {
        const int st   = stream_stride_;
        const int ny_s = j.ny / st;
        const int nx_s = j.nx / st;
        if (ny_s > 0 && nx_s > 0) {
            const size_t n_s = static_cast<size_t>(ny_s) * nx_s;
            auto find_buf = [&](int vid) -> const std::vector<float>* {
                if (vid < 0) return nullptr;
                for (const auto& f : j.fields2d) {
                    if (f.first == vid) return &f.second;
                }
                return nullptr;
            };
            const std::vector<float>* src[7] = {
                find_buf(v_dbz_mean_),    find_buf(v_precip_mean_), find_buf(v_t2m_mean_),
                find_buf(v_q2m_mean_),    find_buf(v_wspd10m_mean_), find_buf(v_u500_mean_),
                find_buf(v_v500_mean_)
            };
            std::vector<float> slab(n_s);
            const int total_min = std::max(0, static_cast<int>(std::lround(j.sim_time_s / 60.0)));
            const int hour_idx  = total_min / 60;
            const int min_rem   = total_min % 60;
            char fname[32];
            if (min_rem == 0) {
                std::snprintf(fname, sizeof(fname), "f%03d.bin", hour_idx);
            } else {
                std::snprintf(fname, sizeof(fname), "f%03dm%02d.bin", hour_idx, min_rem);
            }
            const std::string final_path = stream_dir_ + "/" + fname;
            const std::string tmp_path   = final_path + ".tmp";
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (ofs.is_open()) {
                const int32_t hdr[6] = {0x45434853, 1, ny_s, nx_s, 8, hour_idx};
                const float lead_sec = static_cast<float>(j.sim_time_s);
                ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
                ofs.write(reinterpret_cast<const char*>(&lead_sec), sizeof(lead_sec));
                for (int f = 0; f < 7; ++f) {
                    if (src[f] == nullptr || src[f]->size() < static_cast<size_t>(j.ny) * j.nx) {
                        std::fill(slab.begin(), slab.end(), -999.0f);
                    } else if (f == 0 || f == 1) {
                        // Max-pool dbz_comp & precip_total so sharp bands survive downsampling
                        const auto& b = *src[f];
                        for (int js = 0; js < ny_s; ++js) {
                            for (int is = 0; is < nx_s; ++is) {
                                float best = -999.0f;
                                bool any_valid = false;
                                for (int dj = 0; dj < st; ++dj) {
                                    const size_t row = static_cast<size_t>(js * st + dj) * j.nx + is * st;
                                    for (int di = 0; di < st; ++di) {
                                        float v = b[row + di];
                                        if (std::isfinite(v) && v > -900.0f) {
                                            if (!any_valid || v > best) { best = v; any_valid = true; }
                                        }
                                    }
                                }
                                slab[static_cast<size_t>(js) * nx_s + is] = any_valid ? best : -999.0f;
                            }
                        }
                    } else {
                        const auto& b = *src[f];
                        for (int js = 0; js < ny_s; ++js) {
                            const size_t row = static_cast<size_t>(js * st) * j.nx;
                            for (int is = 0; is < nx_s; ++is) {
                                float v = b[row + is * st];
                                slab[static_cast<size_t>(js) * nx_s + is] = std::isfinite(v) ? v : -999.0f;
                            }
                        }
                    }
                    ofs.write(reinterpret_cast<const char*>(slab.data()), static_cast<std::streamsize>(n_s * sizeof(float)));
                }
                if (stream_htopo_.size() == n_s) {
                    ofs.write(reinterpret_cast<const char*>(stream_htopo_.data()), static_cast<std::streamsize>(n_s * sizeof(float)));
                } else {
                    std::fill(slab.begin(), slab.end(), -999.0f);
                    ofs.write(reinterpret_cast<const char*>(slab.data()), static_cast<std::streamsize>(n_s * sizeof(float)));
                }
                ofs.flush();
                ofs.close();
                if (ofs.good()) {
                    std::rename(tmp_path.c_str(), final_path.c_str());
                }
            }
        }
    }
    if (!ok) async_write_ok_.store(false);
#else
    (void)j;
#endif
}

// ============================================================================
// Warm-Cycling Ensemble Restart Save / Load (for 6-min / hourly cycling)
// ============================================================================
bool save_restart_netcdf(const std::string& path, const Grid& grid, const State& state,
                         const ReferenceState* ref) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
    int ncid = -1;
    if (nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid) != NC_NOERR) return false;

    const int ne = state.n_ens;
    const int nz = state.nz;
    const int ny = state.ny_tot;
    const int nx = state.nx_tot;

    bool ok = true;
    auto chk = [&](int rc) { if (rc != NC_NOERR) ok = false; };

    int de = -1, dz = -1, dz1 = -1, dy = -1, dy1 = -1, dx = -1, dx1 = -1, dsoil = -1;
    chk(nc_def_dim(ncid, "ens", ne, &de));
    chk(nc_def_dim(ncid, "z", nz, &dz));
    chk(nc_def_dim(ncid, "z1", nz + 1, &dz1));
    chk(nc_def_dim(ncid, "y", ny, &dy));
    chk(nc_def_dim(ncid, "y1", ny + 1, &dy1));
    chk(nc_def_dim(ncid, "x", nx, &dx));
    chk(nc_def_dim(ncid, "x1", nx + 1, &dx1));
    chk(nc_def_dim(ncid, "soil", SurfaceState::N_SOIL, &dsoil));

    int du[4] = {de, dz, dy, dx1};
    int dv[4] = {de, dz, dy1, dx};
    int dw[4] = {de, dz1, dy, dx};
    int ds[4] = {de, dz, dy, dx};
    int d4soil[4] = {de, dsoil, dy, dx};
    int d3[3] = {de, dy, dx};

    int vu = -1, vv = -1, vw = -1, vth = -1, vpi = -1, vqv = -1, vqc = -1, vnc = -1;
    int vqr = -1, vnr = -1, vqi = -1, vqir = -1, vbir = -1, vni = -1, vtke = -1, vpr = -1, vpic = -1;
    int vqi2 = -1, vqir2 = -1, vbir2 = -1, vni2 = -1;
    int vzi1 = -1, vzi2 = -1, vqsmk = -1, vsmkw = -1, vsmkd = -1;
    const bool save_2cat     = state.has_p3_2cat();
    const bool save_3mom     = state.has_p3_3mom();
    const bool save_3mom_c2  = state.has_p3_3mom_cat2();
    const bool save_smoke    = state.has_smoke();
    const bool save_smk_dep  = state.has_smoke_dep();
    int vtsoil = -1, vqsoil = -1, vswe = -1, vtice = -1, vtskin = -1, vustar = -1;
    int vtsn0 = -1, vtsn1 = -1, vrsn = -1, vsnliq = -1, vsnage = -1, vtveg = -1;
    int vlktml = -1, vlkhml = -1, vlktbot = -1, vlkhice = -1;
    int vswd = -1, vswn = -1, vlwd = -1, vlwn = -1;
    int vt2m = -1, vq2m = -1, vu10m = -1, vv10m = -1, vpblh = -1;
    int dref = -1, vref_th = -1, vref_pi = -1;
    const bool save_ref = (ref != nullptr &&
                           ref->h_theta_tab_.extent(0) >= 2 &&
                           ref->h_pi_tab_.extent(0) == ref->h_theta_tab_.extent(0) &&
                           static_cast<double>(ref->inv_dz_tab_) > 0.0);
    chk(nc_def_var(ncid, "u", NC_FLOAT, 4, du, &vu));
    chk(nc_def_var(ncid, "v", NC_FLOAT, 4, dv, &vv));
    chk(nc_def_var(ncid, "w", NC_FLOAT, 4, dw, &vw));
    chk(nc_def_var(ncid, "theta_p", NC_FLOAT, 4, ds, &vth));
    chk(nc_def_var(ncid, "pi_p", NC_FLOAT, 4, ds, &vpi));
    chk(nc_def_var(ncid, "qv", NC_FLOAT, 4, ds, &vqv));
    chk(nc_def_var(ncid, "qc", NC_FLOAT, 4, ds, &vqc));
    chk(nc_def_var(ncid, "nc", NC_FLOAT, 4, ds, &vnc));
    chk(nc_def_var(ncid, "qr", NC_FLOAT, 4, ds, &vqr));
    chk(nc_def_var(ncid, "nr", NC_FLOAT, 4, ds, &vnr));
    chk(nc_def_var(ncid, "qi", NC_FLOAT, 4, ds, &vqi));
    chk(nc_def_var(ncid, "qir", NC_FLOAT, 4, ds, &vqir));
    chk(nc_def_var(ncid, "bir", NC_FLOAT, 4, ds, &vbir));
    chk(nc_def_var(ncid, "ni", NC_FLOAT, 4, ds, &vni));
    if (save_2cat) {
        chk(nc_def_var(ncid, "qi2", NC_FLOAT, 4, ds, &vqi2));
        chk(nc_def_var(ncid, "qir2", NC_FLOAT, 4, ds, &vqir2));
        chk(nc_def_var(ncid, "bir2", NC_FLOAT, 4, ds, &vbir2));
        chk(nc_def_var(ncid, "ni2", NC_FLOAT, 4, ds, &vni2));
    }
    if (save_3mom) {
        chk(nc_def_var(ncid, "zi1", NC_FLOAT, 4, ds, &vzi1));
    }
    if (save_3mom_c2) {
        chk(nc_def_var(ncid, "zi2", NC_FLOAT, 4, ds, &vzi2));
    }
    if (save_smoke) {
        chk(nc_def_var(ncid, "q_smoke", NC_FLOAT, 4, ds, &vqsmk));
    }
    if (save_smk_dep) {
        chk(nc_def_var(ncid, "smoke_wet_dep", NC_DOUBLE, 3, d3, &vsmkw));
        chk(nc_def_var(ncid, "smoke_dry_dep", NC_DOUBLE, 3, d3, &vsmkd));
    }
    chk(nc_def_var(ncid, "tke", NC_FLOAT, 4, ds, &vtke));
    chk(nc_def_var(ncid, "precip_rain", NC_FLOAT, 3, d3, &vpr));
    chk(nc_def_var(ncid, "precip_ice", NC_FLOAT, 3, d3, &vpic));
    chk(nc_def_var(ncid, "t_soil", NC_FLOAT, 4, d4soil, &vtsoil));
    chk(nc_def_var(ncid, "q_soil", NC_FLOAT, 4, d4soil, &vqsoil));
    chk(nc_def_var(ncid, "snow_swe", NC_FLOAT, 3, d3, &vswe));
    chk(nc_def_var(ncid, "t_snow0", NC_FLOAT, 3, d3, &vtsn0));
    chk(nc_def_var(ncid, "t_snow1", NC_FLOAT, 3, d3, &vtsn1));
    chk(nc_def_var(ncid, "rho_snow", NC_FLOAT, 3, d3, &vrsn));
    chk(nc_def_var(ncid, "snow_liq", NC_FLOAT, 3, d3, &vsnliq));
    chk(nc_def_var(ncid, "snow_age_days", NC_FLOAT, 3, d3, &vsnage));
    chk(nc_def_var(ncid, "t_veg", NC_FLOAT, 3, d3, &vtveg));
    chk(nc_def_var(ncid, "lake_t_ml", NC_FLOAT, 3, d3, &vlktml));
    chk(nc_def_var(ncid, "lake_h_ml", NC_FLOAT, 3, d3, &vlkhml));
    chk(nc_def_var(ncid, "lake_t_bot", NC_FLOAT, 3, d3, &vlktbot));
    chk(nc_def_var(ncid, "lake_h_ice", NC_FLOAT, 3, d3, &vlkhice));
    chk(nc_def_var(ncid, "t_ice", NC_FLOAT, 3, d3, &vtice));
    chk(nc_def_var(ncid, "t_skin", NC_FLOAT, 3, d3, &vtskin));
    chk(nc_def_var(ncid, "ustar", NC_FLOAT, 3, d3, &vustar));
    chk(nc_def_var(ncid, "sw_down", NC_FLOAT, 3, d3, &vswd));
    chk(nc_def_var(ncid, "sw_net", NC_FLOAT, 3, d3, &vswn));
    chk(nc_def_var(ncid, "lw_down", NC_FLOAT, 3, d3, &vlwd));
    chk(nc_def_var(ncid, "lw_net", NC_FLOAT, 3, d3, &vlwn));
    chk(nc_def_var(ncid, "t2m", NC_FLOAT, 3, d3, &vt2m));
    chk(nc_def_var(ncid, "q2m", NC_FLOAT, 3, d3, &vq2m));
    chk(nc_def_var(ncid, "u10m", NC_FLOAT, 3, d3, &vu10m));
    chk(nc_def_var(ncid, "v10m", NC_FLOAT, 3, d3, &vv10m));
    chk(nc_def_var(ncid, "pblh", NC_FLOAT, 3, d3, &vpblh));
    if (save_ref) {
        const size_t n_ref = ref->h_theta_tab_.extent(0);
        chk(nc_def_dim(ncid, "ref_tab", n_ref, &dref));
        chk(nc_def_var(ncid, "ref_theta_tab", NC_FLOAT, 1, &dref, &vref_th));
        chk(nc_def_var(ncid, "ref_pi_tab", NC_FLOAT, 1, &dref, &vref_pi));
        const double inv_dz_d = static_cast<double>(ref->inv_dz_tab_);
        chk(nc_put_att_double(ncid, NC_GLOBAL, "ref_inv_dz_tab", NC_DOUBLE, 1, &inv_dz_d));
    }
    chk(nc_put_att_double(ncid, NC_GLOBAL, "sim_time_s", NC_DOUBLE, 1, &state.sim_time_s));
    chk(nc_enddef(ncid));

#if defined(KOKKOS_ENABLE_CUDA)
    using RestartHostSpace = Kokkos::CudaHostPinnedSpace;
#else
    using RestartHostSpace = HostMemSpace;
#endif
    using RestartSlice3H = Kokkos::View<Real***, Kokkos::LayoutRight, RestartHostSpace>;
    using RestartStorSlice3H = Kokkos::View<StorageReal***, Kokkos::LayoutRight, RestartHostSpace>;
    RestartSlice3H h_slice4;
    RestartStorSlice3H h_slice4_stor;
    RestartSlice3H h_slice3;
    std::vector<float> f32_buf;

    auto put_v4_stor = [&](int vid, const View4D<StorageReal>& v) {
        if (!ok) return;
        const int d0 = v.extent_int(0);
        const int d1 = v.extent_int(1);
        const int d2 = v.extent_int(2);
        const int d3 = v.extent_int(3);
        const size_t slice_n = static_cast<size_t>(d1) * static_cast<size_t>(d2) * static_cast<size_t>(d3);
        if (h_slice4_stor.extent_int(0) != d1 || h_slice4_stor.extent_int(1) != d2 ||
            h_slice4_stor.extent_int(2) != d3) {
            h_slice4_stor = RestartStorSlice3H(Kokkos::view_alloc(Kokkos::WithoutInitializing, "restart.h_slice4s"),
                                               d1, d2, d3);
        }
        for (int e = 0; e < d0 && ok; ++e) {
            auto d_sub = Kokkos::subview(v, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            Kokkos::deep_copy(h_slice4_stor, d_sub);
            if (f32_buf.size() < slice_n) f32_buf.resize(slice_n);
            size_t idx = 0;
            for (int b = 0; b < d1; ++b)
                for (int c = 0; c < d2; ++c)
                    for (int d = 0; d < d3; ++d)
                        f32_buf[idx++] = static_cast<float>(h_slice4_stor(b, c, d));
            size_t start[4] = {static_cast<size_t>(e), 0, 0, 0};
            size_t count[4] = {1, static_cast<size_t>(d1), static_cast<size_t>(d2), static_cast<size_t>(d3)};
            chk(nc_put_vara_float(ncid, vid, start, count, f32_buf.data()));
        }
    };

    // Stream 4D views member-by-member (1/ne peak host RAM) with pinned DMA + direct float32 fast path
    auto put_v4 = [&](int vid, const View4D<Real>& v) {
        if (!ok) return;
        const int d0 = v.extent_int(0);
        const int d1 = v.extent_int(1);
        const int d2 = v.extent_int(2);
        const int d3 = v.extent_int(3);
        const size_t slice_n = static_cast<size_t>(d1) * static_cast<size_t>(d2) * static_cast<size_t>(d3);
        if (h_slice4.extent_int(0) != d1 || h_slice4.extent_int(1) != d2 || h_slice4.extent_int(2) != d3) {
            h_slice4 = RestartSlice3H(Kokkos::view_alloc(Kokkos::WithoutInitializing, "restart.h_slice4"),
                                      d1, d2, d3);
        }
        for (int e = 0; e < d0 && ok; ++e) {
            auto d_sub = Kokkos::subview(v, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            Kokkos::deep_copy(h_slice4, d_sub);
            const float* src_ptr = nullptr;
            if constexpr (std::is_same_v<Real, float>) {
                if (h_slice4.span_is_contiguous()) {
                    src_ptr = h_slice4.data();
                }
            }
            if (src_ptr == nullptr) {
                if (f32_buf.size() < slice_n) f32_buf.resize(slice_n);
                if (h_slice4.span_is_contiguous()) {
                    const Real* raw = h_slice4.data();
                    for (size_t idx = 0; idx < slice_n; ++idx) {
                        f32_buf[idx] = static_cast<float>(raw[idx]);
                    }
                } else {
                    size_t idx = 0;
                    for (int b = 0; b < d1; ++b)
                        for (int c = 0; c < d2; ++c)
                            for (int d = 0; d < d3; ++d)
                                f32_buf[idx++] = static_cast<float>(h_slice4(b, c, d));
                }
                src_ptr = f32_buf.data();
            }
            size_t start[4] = {static_cast<size_t>(e), 0, 0, 0};
            size_t count[4] = {1, static_cast<size_t>(d1), static_cast<size_t>(d2), static_cast<size_t>(d3)};
            chk(nc_put_vara_float(ncid, vid, start, count, src_ptr));
        }
    };
    auto put_v3 = [&](int vid, const View3D<Real>& v) {
        if (!ok) return;
        const int d0 = v.extent_int(0);
        const int d1 = v.extent_int(1);
        const int d2 = v.extent_int(2);
        const size_t total_n = static_cast<size_t>(d0) * static_cast<size_t>(d1) * static_cast<size_t>(d2);
        if (h_slice3.extent_int(0) != d0 || h_slice3.extent_int(1) != d1 || h_slice3.extent_int(2) != d2) {
            h_slice3 = RestartSlice3H(Kokkos::view_alloc(Kokkos::WithoutInitializing, "restart.h_slice3"),
                                      d0, d1, d2);
        }
        Kokkos::deep_copy(h_slice3, v);
        const float* src_ptr = nullptr;
        if constexpr (std::is_same_v<Real, float>) {
            if (h_slice3.span_is_contiguous()) {
                src_ptr = h_slice3.data();
            }
        }
        if (src_ptr == nullptr) {
            if (f32_buf.size() < total_n) f32_buf.resize(total_n);
            if (h_slice3.span_is_contiguous()) {
                const Real* raw = h_slice3.data();
                for (size_t idx = 0; idx < total_n; ++idx) {
                    f32_buf[idx] = static_cast<float>(raw[idx]);
                }
            } else {
                size_t idx = 0;
                for (int a = 0; a < d0; ++a)
                    for (int b = 0; b < d1; ++b)
                        for (int c = 0; c < d2; ++c)
                            f32_buf[idx++] = static_cast<float>(h_slice3(a, b, c));
            }
            src_ptr = f32_buf.data();
        }
        chk(nc_put_var_float(ncid, vid, src_ptr));
    };

    put_v4(vu, state.u);     put_v4(vv, state.v);     put_v4(vw, state.w);
    put_v4(vth, state.theta_p); put_v4(vpi, state.pi_p);
    put_v4(vqv, state.qv);   put_v4_stor(vqc, state.qc);   put_v4_stor(vnc, state.nc);   put_v4_stor(vqr, state.qr);
    put_v4_stor(vnr, state.nr);   put_v4_stor(vqi, state.qi);   put_v4_stor(vqir, state.qir);
    put_v4_stor(vbir, state.bir); put_v4_stor(vni, state.ni);   put_v4(vtke, state.tke);
    if (save_2cat) {
        put_v4_stor(vqi2, state.qi2);
        put_v4_stor(vqir2, state.qir2);
        put_v4_stor(vbir2, state.bir2);
        put_v4_stor(vni2, state.ni2);
    }
    if (save_3mom)    put_v4_stor(vzi1, state.zi1);
    if (save_3mom_c2) put_v4_stor(vzi2, state.zi2);
    if (save_smoke)   put_v4_stor(vqsmk, state.q_smoke);
    if (save_smk_dep && ok) {
        auto put_v3_d = [&](int vid, const View3D<SolverReal>& v) {
            if (!ok) return;
            auto hm = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, v);
            const int d0 = hm.extent_int(0), d1 = hm.extent_int(1), d2 = hm.extent_int(2);
            std::vector<double> d_buf(static_cast<size_t>(d0) * d1 * d2);
            size_t idx = 0;
            for (int a = 0; a < d0; ++a)
                for (int b = 0; b < d1; ++b)
                    for (int c = 0; c < d2; ++c)
                        d_buf[idx++] = static_cast<double>(hm(a, b, c));
            chk(nc_put_var_double(ncid, vid, d_buf.data()));
        };
        put_v3_d(vsmkw, state.smoke_wet_dep);
        put_v3_d(vsmkd, state.smoke_dry_dep);
    }
    put_v3(vpr, state.precip_rain); put_v3(vpic, state.precip_ice);
    put_v4(vtsoil, state.sfc.t_soil); put_v4(vqsoil, state.sfc.q_soil);
    put_v3(vswe, state.sfc.snow_swe);
    put_v3(vtsn0, state.sfc.t_snow0); put_v3(vtsn1, state.sfc.t_snow1);
    put_v3(vrsn, state.sfc.rho_snow); put_v3(vsnliq, state.sfc.snow_liq);
    put_v3(vsnage, state.sfc.snow_age_days); put_v3(vtveg, state.sfc.t_veg);
    put_v3(vlktml, state.sfc.lake_t_ml); put_v3(vlkhml, state.sfc.lake_h_ml);
    put_v3(vlktbot, state.sfc.lake_t_bot); put_v3(vlkhice, state.sfc.lake_h_ice);
    put_v3(vtice, state.sfc.t_ice);
    put_v3(vtskin, state.sfc.t_skin);
    put_v3(vustar, state.sfc.ustar);
    put_v3(vswd, state.sfc.sw_down); put_v3(vswn, state.sfc.sw_net);
    put_v3(vlwd, state.sfc.lw_down); put_v3(vlwn, state.sfc.lw_net);
    put_v3(vt2m, state.sfc.t2m);     put_v3(vq2m, state.sfc.q2m);
    put_v3(vu10m, state.sfc.u10m);   put_v3(vv10m, state.sfc.v10m);
    put_v3(vpblh, state.sfc.pblh);
    if (save_ref && ok) {
        const size_t n_ref = ref->h_theta_tab_.extent(0);
        std::vector<float> b_th(n_ref), b_pi(n_ref);
        for (size_t k = 0; k < n_ref; ++k) {
            b_th[k] = static_cast<float>(ref->h_theta_tab_(k));
            b_pi[k] = static_cast<float>(ref->h_pi_tab_(k));
        }
        chk(nc_put_var_float(ncid, vref_th, b_th.data()));
        chk(nc_put_var_float(ncid, vref_pi, b_pi.data()));
    }

    chk(nc_close(ncid));
    (void)grid;
    return ok;
#else
    (void)path; (void)grid; (void)state; (void)ref;
    return false;
#endif
}

bool load_restart_netcdf(const std::string& path, const Grid& grid, State& state,
                         const ReferenceState* ref, bool* loaded_sfc_diag) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    bool ok = false;
    bool got_sfc_diag = false;
    std::vector<float> old_ref_th, old_ref_pi;
    double old_inv_dz = 0.0;
    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) return false;

#if defined(KOKKOS_ENABLE_CUDA)
        using RestartHostSpace = Kokkos::CudaHostPinnedSpace;
#else
        using RestartHostSpace = HostMemSpace;
#endif
        using RestartSlice3H = Kokkos::View<Real***, Kokkos::LayoutRight, RestartHostSpace>;
        RestartSlice3H h_slice4;
        RestartSlice3H h_slice3;
        std::vector<float> f32_buf;

        auto get_v4 = [&](const char* name, View4D<Real>& v) -> bool {
            int varid = -1;
            if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
            int ndims = 0;
            if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR || ndims != 4) return false;
            int dimids[4] = {-1, -1, -1, -1};
            if (nc_inq_vardimid(ncid, varid, dimids) != NC_NOERR) return false;
            const int d0 = v.extent_int(0);
            const int d1 = v.extent_int(1);
            const int d2 = v.extent_int(2);
            const int d3 = v.extent_int(3);
            const size_t exp_dims[4] = {
                static_cast<size_t>(d0), static_cast<size_t>(d1),
                static_cast<size_t>(d2), static_cast<size_t>(d3)
            };
            for (int ax = 0; ax < 4; ++ax) {
                size_t len = 0;
                if (nc_inq_dimlen(ncid, dimids[ax], &len) != NC_NOERR || len != exp_dims[ax]) {
                    return false;
                }
            }
            const size_t slice_n = exp_dims[1] * exp_dims[2] * exp_dims[3];
            if (h_slice4.extent_int(0) != d1 || h_slice4.extent_int(1) != d2 || h_slice4.extent_int(2) != d3) {
                h_slice4 = RestartSlice3H(Kokkos::view_alloc(Kokkos::WithoutInitializing, "restart.load_h4"),
                                          d1, d2, d3);
            }
            for (int e = 0; e < d0; ++e) {
                size_t start[4] = {static_cast<size_t>(e), 0, 0, 0};
                size_t count[4] = {1, exp_dims[1], exp_dims[2], exp_dims[3]};
                bool direct_loaded = false;
                if constexpr (std::is_same_v<Real, float>) {
                    if (h_slice4.span_is_contiguous()) {
                        if (nc_get_vara_float(ncid, varid, start, count, h_slice4.data()) != NC_NOERR) {
                            return false;
                        }
                        direct_loaded = true;
                    }
                }
                if (!direct_loaded) {
                    if (f32_buf.size() < slice_n) f32_buf.resize(slice_n);
                    if (nc_get_vara_float(ncid, varid, start, count, f32_buf.data()) != NC_NOERR) {
                        return false;
                    }
                    if (h_slice4.span_is_contiguous()) {
                        Real* raw = h_slice4.data();
                        for (size_t idx = 0; idx < slice_n; ++idx) {
                            raw[idx] = static_cast<Real>(f32_buf[idx]);
                        }
                    } else {
                        size_t idx = 0;
                        for (int b = 0; b < d1; ++b)
                            for (int c = 0; c < d2; ++c)
                                for (int d = 0; d < d3; ++d)
                                    h_slice4(b, c, d) = static_cast<Real>(f32_buf[idx++]);
                    }
                }
                auto d_sub = Kokkos::subview(v, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
                Kokkos::deep_copy(d_sub, h_slice4);
            }
            return true;
        };
        auto get_v3 = [&](const char* name, View3D<Real>& v) -> bool {
            int varid = -1;
            if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
            int ndims = 0;
            if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR || ndims != 3) return false;
            int dimids[3] = {-1, -1, -1};
            if (nc_inq_vardimid(ncid, varid, dimids) != NC_NOERR) return false;
            const int d0 = v.extent_int(0);
            const int d1 = v.extent_int(1);
            const int d2 = v.extent_int(2);
            const size_t exp_dims[3] = {
                static_cast<size_t>(d0), static_cast<size_t>(d1), static_cast<size_t>(d2)
            };
            for (int ax = 0; ax < 3; ++ax) {
                size_t len = 0;
                if (nc_inq_dimlen(ncid, dimids[ax], &len) != NC_NOERR || len != exp_dims[ax]) {
                    return false;
                }
            }
            const size_t total_n = exp_dims[0] * exp_dims[1] * exp_dims[2];
            if (h_slice3.extent_int(0) != d0 || h_slice3.extent_int(1) != d1 || h_slice3.extent_int(2) != d2) {
                h_slice3 = RestartSlice3H(Kokkos::view_alloc(Kokkos::WithoutInitializing, "restart.load_h3"),
                                          d0, d1, d2);
            }
            bool direct_loaded = false;
            if constexpr (std::is_same_v<Real, float>) {
                if (h_slice3.span_is_contiguous()) {
                    if (nc_get_var_float(ncid, varid, h_slice3.data()) != NC_NOERR) return false;
                    direct_loaded = true;
                }
            }
            if (!direct_loaded) {
                if (f32_buf.size() < total_n) f32_buf.resize(total_n);
                if (nc_get_var_float(ncid, varid, f32_buf.data()) != NC_NOERR) return false;
                if (h_slice3.span_is_contiguous()) {
                    Real* raw = h_slice3.data();
                    for (size_t idx = 0; idx < total_n; ++idx) {
                        raw[idx] = static_cast<Real>(f32_buf[idx]);
                    }
                } else {
                    size_t idx = 0;
                    for (int a = 0; a < d0; ++a)
                        for (int b = 0; b < d1; ++b)
                            for (int c = 0; c < d2; ++c)
                                h_slice3(a, b, c) = static_cast<Real>(f32_buf[idx++]);
                }
            }
            Kokkos::deep_copy(v, h_slice3);
            return true;
        };

        using RestartStorSlice3H = Kokkos::View<StorageReal***, Kokkos::LayoutRight, RestartHostSpace>;
        RestartStorSlice3H h_slice4_stor;
        auto get_v4_stor = [&](const char* name, View4D<StorageReal>& v) -> bool {
            int varid = -1;
            if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
            int ndims = 0;
            if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR || ndims != 4) return false;
            int dimids[4] = {-1, -1, -1, -1};
            if (nc_inq_vardimid(ncid, varid, dimids) != NC_NOERR) return false;
            const int d0 = v.extent_int(0);
            const int d1 = v.extent_int(1);
            const int d2 = v.extent_int(2);
            const int d3 = v.extent_int(3);
            const size_t exp_dims[4] = {
                static_cast<size_t>(d0), static_cast<size_t>(d1),
                static_cast<size_t>(d2), static_cast<size_t>(d3)
            };
            for (int ax = 0; ax < 4; ++ax) {
                size_t len = 0;
                if (nc_inq_dimlen(ncid, dimids[ax], &len) != NC_NOERR || len != exp_dims[ax]) return false;
            }
            const size_t slice_n = exp_dims[1] * exp_dims[2] * exp_dims[3];
            if (h_slice4_stor.extent_int(0) != d1 || h_slice4_stor.extent_int(1) != d2 ||
                h_slice4_stor.extent_int(2) != d3) {
                h_slice4_stor = RestartStorSlice3H(Kokkos::view_alloc(Kokkos::WithoutInitializing, "restart.load_h4s"),
                                                   d1, d2, d3);
            }
            if (f32_buf.size() < slice_n) f32_buf.resize(slice_n);
            for (int e = 0; e < d0; ++e) {
                size_t start[4] = {static_cast<size_t>(e), 0, 0, 0};
                size_t count[4] = {1, exp_dims[1], exp_dims[2], exp_dims[3]};
                if (nc_get_vara_float(ncid, varid, start, count, f32_buf.data()) != NC_NOERR) return false;
                size_t idx = 0;
                for (int b = 0; b < d1; ++b)
                    for (int c = 0; c < d2; ++c)
                        for (int d = 0; d < d3; ++d)
                            h_slice4_stor(b, c, d) = StorageReal(f32_buf[idx++]);
                auto d_sub = Kokkos::subview(v, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
                Kokkos::deep_copy(d_sub, h_slice4_stor);
            }
            return true;
        };

        ok = get_v4("u", state.u) && get_v4("v", state.v) && get_v4("w", state.w) &&
             get_v4("theta_p", state.theta_p) && get_v4("pi_p", state.pi_p) &&
             get_v4("qv", state.qv) && get_v4_stor("qc", state.qc) && get_v4_stor("qr", state.qr) &&
             get_v4_stor("nr", state.nr) && get_v4_stor("qi", state.qi) && get_v4_stor("qir", state.qir) &&
             get_v4_stor("bir", state.bir) && get_v4_stor("ni", state.ni) && get_v4("tke", state.tke) &&
             get_v3("precip_rain", state.precip_rain) && get_v3("precip_ice", state.precip_ice);
        // Optional 2-moment cloud droplet number & prognostic surface/soil/snow state (backward compatible)
        if (!get_v4_stor("nc", state.nc)) {
            Kokkos::deep_copy(state.nc, StorageReal(0.0f));
        }
        if (state.has_p3_2cat()) {
            if (!get_v4_stor("qi2", state.qi2))   Kokkos::deep_copy(state.qi2,  StorageReal(0.0f));
            if (!get_v4_stor("qir2", state.qir2)) Kokkos::deep_copy(state.qir2, StorageReal(0.0f));
            if (!get_v4_stor("bir2", state.bir2)) Kokkos::deep_copy(state.bir2, StorageReal(0.0f));
            if (!get_v4_stor("ni2", state.ni2))   Kokkos::deep_copy(state.ni2,  StorageReal(0.0f));
        }
        if (state.has_p3_3mom()) {
            if (!get_v4_stor("zi1", state.zi1)) Kokkos::deep_copy(state.zi1, StorageReal(0.0f));
        }
        if (state.has_p3_3mom_cat2()) {
            if (!get_v4_stor("zi2", state.zi2)) Kokkos::deep_copy(state.zi2, StorageReal(0.0f));
        }
        if (state.has_smoke()) {
            if (!get_v4_stor("q_smoke", state.q_smoke)) Kokkos::deep_copy(state.q_smoke, StorageReal(0.0f));
        }
        if (state.has_smoke_dep()) {
            auto get_v3_d = [&](const char* name, View3D<SolverReal>& v) -> bool {
                int varid = -1;
                if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
                int ndims = 0;
                if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR || ndims != 3) return false;
                int dimids[3] = {-1, -1, -1};
                if (nc_inq_vardimid(ncid, varid, dimids) != NC_NOERR) return false;
                const int d0 = v.extent_int(0), d1 = v.extent_int(1), d2 = v.extent_int(2);
                const size_t exp_d[3] = {static_cast<size_t>(d0), static_cast<size_t>(d1), static_cast<size_t>(d2)};
                for (int ax = 0; ax < 3; ++ax) {
                    size_t len = 0;
                    if (nc_inq_dimlen(ncid, dimids[ax], &len) != NC_NOERR || len != exp_d[ax]) return false;
                }
                std::vector<double> d_buf(exp_d[0] * exp_d[1] * exp_d[2]);
                if (nc_get_var_double(ncid, varid, d_buf.data()) != NC_NOERR) return false;
                auto hm = Kokkos::create_mirror_view(v);
                size_t idx = 0;
                for (int a = 0; a < d0; ++a)
                    for (int b = 0; b < d1; ++b)
                        for (int c = 0; c < d2; ++c)
                            hm(a, b, c) = static_cast<SolverReal>(d_buf[idx++]);
                Kokkos::deep_copy(v, hm);
                return true;
            };
            if (!get_v3_d("smoke_wet_dep", state.smoke_wet_dep)) Kokkos::deep_copy(state.smoke_wet_dep, SolverReal(0.0));
            if (!get_v3_d("smoke_dry_dep", state.smoke_dry_dep)) Kokkos::deep_copy(state.smoke_dry_dep, SolverReal(0.0));
        }
        (void)get_v4("t_soil", state.sfc.t_soil);
        (void)get_v4("q_soil", state.sfc.q_soil);
        (void)get_v3("snow_swe", state.sfc.snow_swe);
        (void)get_v3("t_snow0", state.sfc.t_snow0);
        (void)get_v3("t_snow1", state.sfc.t_snow1);
        (void)get_v3("rho_snow", state.sfc.rho_snow);
        (void)get_v3("snow_liq", state.sfc.snow_liq);
        (void)get_v3("snow_age_days", state.sfc.snow_age_days);
        (void)get_v3("t_veg", state.sfc.t_veg);
        (void)get_v3("lake_t_ml", state.sfc.lake_t_ml);
        (void)get_v3("lake_h_ml", state.sfc.lake_h_ml);
        (void)get_v3("lake_t_bot", state.sfc.lake_t_bot);
        (void)get_v3("lake_h_ice", state.sfc.lake_h_ice);
        (void)get_v3("t_ice", state.sfc.t_ice);
        (void)get_v3("t_skin", state.sfc.t_skin);
        (void)get_v3("ustar", state.sfc.ustar);
        (void)get_v3("sw_down", state.sfc.sw_down);
        (void)get_v3("sw_net", state.sfc.sw_net);
        (void)get_v3("lw_down", state.sfc.lw_down);
        (void)get_v3("lw_net", state.sfc.lw_net);
        const bool got_t2m  = get_v3("t2m", state.sfc.t2m);
        const bool got_q2m  = get_v3("q2m", state.sfc.q2m);
        const bool got_u10m = get_v3("u10m", state.sfc.u10m);
        const bool got_v10m = get_v3("v10m", state.sfc.v10m);
        (void)get_v3("pblh", state.sfc.pblh);
        got_sfc_diag = (got_t2m && got_q2m && got_u10m && got_v10m);

        if (ok && ref != nullptr) {
            if (read_var_float_opt(ncid, "ref_theta_tab", old_ref_th) &&
                read_var_float_opt(ncid, "ref_pi_tab", old_ref_pi)) {
                get_att_double_opt(ncid, "ref_inv_dz_tab", old_inv_dz);
            }
        }
        get_att_double_opt(ncid, "sim_time_s", state.sim_time_s);
        nc_close(ncid);
    }
    if (loaded_sfc_diag != nullptr) {
        *loaded_sfc_diag = got_sfc_diag;
    }

    // Re-reference (theta_p, pi_p) when loading a restart onto a shifted ReferenceState (e.g. L1 hourly cycling)
    if (ok && ref != nullptr && old_inv_dz > 0.0 &&
        old_ref_th.size() >= 2 && old_ref_pi.size() == old_ref_th.size()) {
        const size_t n_old = old_ref_th.size();
        bool ref_differs = (n_old != ref->h_theta_tab_.extent(0) ||
                            std::abs(old_inv_dz - static_cast<double>(ref->inv_dz_tab_)) > 1.0e-12);
        if (!ref_differs) {
            for (size_t idx = 0; idx < n_old; ++idx) {
                if (std::abs(static_cast<double>(old_ref_th[idx]) - static_cast<double>(ref->h_theta_tab_(idx))) > 1.0e-6 ||
                    std::abs(static_cast<double>(old_ref_pi[idx]) - static_cast<double>(ref->h_pi_tab_(idx))) > 1.0e-7) {
                    ref_differs = true;
                    break;
                }
            }
        }
        if (ref_differs) {
            const int n_tab_old = static_cast<int>(n_old) - 1;
            const double inv_dz_old = old_inv_dz;
            auto eval_old = [&](const std::vector<float>& tab, double z) -> double {
                const double f = z * inv_dz_old;
                if (f <= 0.0) return static_cast<double>(tab[0]);
                const int idx = static_cast<int>(f);
                if (idx >= n_tab_old) return static_cast<double>(tab[static_cast<size_t>(n_tab_old)]);
                const double frac = f - static_cast<double>(idx);
                const double v0 = static_cast<double>(tab[static_cast<size_t>(idx)]);
                const double v1 = static_cast<double>(tab[static_cast<size_t>(idx + 1)]);
                return v0 + frac * (v1 - v0);
            };

            auto h_zs    = grid.host_z_s();
            auto h_thbar = ref->host_theta_bar();
            auto h_pibar = ref->host_pi_bar();
            auto h_thp   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
            auto h_pip   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.pi_p);

            const int ne = state.n_ens;
            const int nz = state.nz;
            const int ny = state.ny_tot;
            const int nx = state.nx_tot;
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    for (int i = 0; i < nx; ++i) {
                        const double z = static_cast<double>(h_zs(k, j, i));
                        const double dth = eval_old(old_ref_th, z) - static_cast<double>(h_thbar(k, j, i));
                        const double dpi = eval_old(old_ref_pi, z) - static_cast<double>(h_pibar(k, j, i));
                        for (int e = 0; e < ne; ++e) {
                            h_thp(e, k, j, i) = static_cast<Real>(static_cast<double>(h_thp(e, k, j, i)) + dth);
                            h_pip(e, k, j, i) = static_cast<Real>(static_cast<double>(h_pip(e, k, j, i)) + dpi);
                        }
                    }
                }
            }
            Kokkos::deep_copy(state.theta_p, h_thp);
            Kokkos::deep_copy(state.pi_p, h_pip);
        }
    }

    if (ok) {
        bc::fill_dynamics_halos(state, grid.cfg);
        bc::fill_moisture_halos(state, grid.cfg);
    }
    return ok;
#else
    (void)path; (void)grid; (void)state; (void)ref; (void)loaded_sfc_diag;
    return false;
#endif
}

bool load_boost_manifest(const std::string& path,
                         std::vector<BoostLegConfig>& legs_out,
                         BoostManifestMeta* meta_out) {
    legs_out.clear();
    if (meta_out != nullptr) *meta_out = BoostManifestMeta{};
    if (path.empty()) return false;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::cerr << "[ECHO IO] Failed to open boost manifest: " << path << "\n";
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();
    if (text.empty()) return false;

    auto skip_ws = [&](size_t& p) {
        while (p < text.size() && std::isspace(static_cast<unsigned char>(text[p]))) ++p;
    };
    auto parse_json_string = [&](size_t& p, std::string& out) -> bool {
        skip_ws(p);
        if (p >= text.size() || text[p] != '"') return false;
        ++p;
        out.clear();
        while (p < text.size()) {
            char c = text[p++];
            if (c == '"') return true;
            if (c == '\\' && p < text.size()) {
                char e = text[p++];
                if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else if (e == 'r') out.push_back('\r');
                else out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        return false;
    };
    auto skip_json_value = [&](size_t& p) -> void {
        skip_ws(p);
        if (p >= text.size()) return;
        if (text[p] == '"') {
            std::string dummy;
            (void)parse_json_string(p, dummy);
        } else if (text[p] == '{') {
            int depth = 0;
            bool in_str = false;
            while (p < text.size()) {
                char c = text[p++];
                if (c == '"' && (p < 2 || text[p - 2] != '\\')) in_str = !in_str;
                else if (!in_str) {
                    if (c == '{') ++depth;
                    else if (c == '}' && --depth == 0) break;
                }
            }
        } else if (text[p] == '[') {
            int depth = 0;
            bool in_str = false;
            while (p < text.size()) {
                char c = text[p++];
                if (c == '"' && (p < 2 || text[p - 2] != '\\')) in_str = !in_str;
                else if (!in_str) {
                    if (c == '[') ++depth;
                    else if (c == ']' && --depth == 0) break;
                }
            }
        } else {
            while (p < text.size() && text[p] != ',' && text[p] != '}' && text[p] != ']' &&
                   !std::isspace(static_cast<unsigned char>(text[p]))) {
                ++p;
            }
        }
    };
    auto parse_opt_str = [&](size_t& p, std::string& dst) -> bool {
        skip_ws(p);
        if (p < text.size() && text.compare(p, 4, "null") == 0) {
            p += 4;
            dst.clear();
            return true;
        }
        return parse_json_string(p, dst);
    };
    auto parse_number = [&](size_t& p, double& dst) -> bool {
        skip_ws(p);
        if (p < text.size() && text.compare(p, 4, "null") == 0) {
            p += 4;
            return true;
        }
        char* endp = nullptr;
        const double val = std::strtod(text.c_str() + p, &endp);
        if (endp == text.c_str() + p || !std::isfinite(val)) return false;
        p = static_cast<size_t>(endp - text.c_str());
        dst = val;
        return true;
    };
    auto parse_bool = [&](size_t& p, bool& dst) -> bool {
        skip_ws(p);
        if (p < text.size() && text.compare(p, 4, "true") == 0) {
            dst = true;
            p += 4;
            return true;
        }
        if (p < text.size() && text.compare(p, 5, "false") == 0) {
            dst = false;
            p += 5;
            return true;
        }
        if (p < text.size() && text.compare(p, 4, "null") == 0) {
            p += 4;
            return true;
        }
        return false;
    };

    size_t p = 0;
    skip_ws(p);
    if (p >= text.size() || text[p] != '{') {
        std::cerr << "[ECHO IO] Boost manifest must be a JSON object: " << path << "\n";
        return false;
    }
    ++p;
    bool found_legs = false;
    BoostManifestMeta local_meta{};

    while (p < text.size()) {
        skip_ws(p);
        if (p >= text.size() || text[p] == '}') {
            if (p < text.size()) ++p;
            break;
        }
        if (text[p] == ',') { ++p; continue; }

        std::string top_key;
        if (!parse_json_string(p, top_key)) return false;
        skip_ws(p);
        if (p >= text.size() || text[p] != ':') return false;
        ++p;
        skip_ws(p);

        if (top_key == "rapid_refresh_final_hour") {
            if (!parse_bool(p, local_meta.rapid_refresh_final_hour)) return false;
        } else if (top_key == "ecmwf_ens_nc" || top_key == "ecmwf_ens_path") {
            std::string ens_p;
            if (!parse_opt_str(p, ens_p)) return false;
            if (!ens_p.empty() || local_meta.ecmwf_ens_path.empty()) {
                local_meta.ecmwf_ens_path = std::move(ens_p);
            }
        } else if (top_key == "ecmwf_ens_members") {
            double v = 0.0;
            if (!parse_number(p, v)) return false;
            local_meta.ecmwf_ens_members = static_cast<int>(std::llround(v));
        } else if (top_key == "ecmwf_ens_stride") {
            double v = 0.0;
            if (!parse_number(p, v)) return false;
            local_meta.ecmwf_ens_stride = static_cast<int>(std::llround(v));
        } else if (top_key == "legs") {
            found_legs = true;
            if (p >= text.size() || text[p] != '[') return false;
            ++p;
            while (p < text.size()) {
                skip_ws(p);
                if (p >= text.size() || text[p] == ']') {
                    if (p < text.size()) ++p;
                    break;
                }
                if (text[p] == ',') { ++p; continue; }
                if (text[p] != '{') return false;
                ++p;

                BoostLegConfig leg;
                while (p < text.size()) {
                    skip_ws(p);
                    if (p >= text.size() || text[p] == '}') {
                        if (p < text.size()) ++p;
                        break;
                    }
                    if (text[p] == ',') { ++p; continue; }

                    std::string key;
                    if (!parse_json_string(p, key)) return false;
                    skip_ws(p);
                    if (p >= text.size() || text[p] != ':') return false;
                    ++p;
                    skip_ws(p);

                    if (key == "duration_min") {
                        if (!parse_number(p, leg.duration_min)) return false;
                    } else if (key == "lh_iau_minutes") {
                        if (!parse_number(p, leg.lh_iau_minutes)) return false;
                    } else if (key == "obs_csv") {
                        if (!parse_opt_str(p, leg.obs_csv)) return false;
                    } else if (key == "mrms_goes") {
                        if (!parse_opt_str(p, leg.mrms_goes)) return false;
                    } else if (key == "fused_radar") {
                        if (!parse_opt_str(p, leg.fused_radar)) return false;
                    } else if (key == "lh_iau_radar") {
                        if (!parse_opt_str(p, leg.lh_iau_radar)) return false;
                    } else if (key == "lh_iau_radar_end") {
                        if (!parse_opt_str(p, leg.lh_iau_radar_end)) return false;
                    } else if (key == "ecmwf_ens_nc" || key == "ecmwf_ens_path") {
                        if (!parse_opt_str(p, leg.ecmwf_ens_path)) return false;
                    } else if (key == "rapid_refresh") {
                        if (!parse_bool(p, leg.rapid_refresh)) return false;
                    } else if (key == "lh_iau_radar_waypoints") {
                        leg.lh_iau_radar_waypoints.clear();
                        if (p < text.size() && text.compare(p, 4, "null") == 0) {
                            p += 4;
                        } else if (p < text.size() && text[p] == '[') {
                            ++p;
                            while (p < text.size()) {
                                skip_ws(p);
                                if (p >= text.size() || text[p] == ']') {
                                    if (p < text.size()) ++p;
                                    break;
                                }
                                if (text[p] == ',') { ++p; continue; }
                                if (text[p] == '"') {
                                    BoostLegConfig::RadarWaypoint wp;
                                    wp.time_min = -1.0;
                                    if (!parse_json_string(p, wp.path)) return false;
                                    if (!wp.path.empty()) leg.lh_iau_radar_waypoints.push_back(std::move(wp));
                                } else if (text[p] == '{') {
                                    ++p;
                                    BoostLegConfig::RadarWaypoint wp;
                                    while (p < text.size()) {
                                        skip_ws(p);
                                        if (p >= text.size() || text[p] == '}') {
                                            if (p < text.size()) ++p;
                                            break;
                                        }
                                        if (text[p] == ',') { ++p; continue; }
                                        std::string wkey;
                                        if (!parse_json_string(p, wkey)) return false;
                                        skip_ws(p);
                                        if (p >= text.size() || text[p] != ':') return false;
                                        ++p;
                                        skip_ws(p);
                                        if (wkey == "time_min") {
                                            if (!parse_number(p, wp.time_min)) return false;
                                        } else if (wkey == "path") {
                                            if (!parse_opt_str(p, wp.path)) return false;
                                        } else {
                                            skip_json_value(p);
                                        }
                                    }
                                    if (!wp.path.empty()) leg.lh_iau_radar_waypoints.push_back(std::move(wp));
                                } else {
                                    return false;
                                }
                            }
                        } else {
                            return false;
                        }
                    } else if (key == "use_fgat") {
                        if (!parse_bool(p, leg.use_fgat)) return false;
                    } else {
                        skip_json_value(p);
                    }
                }
                if (leg.duration_min < 0.0) leg.duration_min = 0.0;
                legs_out.push_back(std::move(leg));
            }
        } else {
            skip_json_value(p);
        }
    }

    if (!found_legs) {
        std::cerr << "[ECHO IO] Boost manifest missing \"legs\" array: " << path << "\n";
        return false;
    }
    if (meta_out != nullptr) *meta_out = std::move(local_meta);
    return !legs_out.empty();
}

void advance_case_metadata_time(CaseMetadata& meta, double delta_s) {
    if (!std::isfinite(delta_s) || std::abs(delta_s) < 1.0e-9) return;
    double total_hr = meta.utc_hour + delta_s / 3600.0;
    const double day_shift = std::floor(total_hr / 24.0);
    meta.utc_hour = total_hr - 24.0 * day_shift;
    meta.day_of_year += day_shift;
    while (meta.day_of_year > 365.0) meta.day_of_year -= 365.0;
    while (meta.day_of_year < 1.0) meta.day_of_year += 365.0;

    // Best-effort update of ISO-8601 valid_time_utc (YYYY-MM-DDTHH:MM:SSZ)
    int yr = 0, mo = 0, dy = 0, hh = 0, mm = 0, ss = 0;
    if (std::sscanf(meta.valid_time_utc.c_str(), "%d-%d-%dT%d:%d:%d",
                    &yr, &mo, &dy, &hh, &mm, &ss) == 6) {
        auto is_leap = [](int y) { return (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)); };
        auto dim = [&](int y, int m) -> int {
            static constexpr int kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
            if (m < 1 || m > 12) return 30;
            return (m == 2 && is_leap(y)) ? 29 : kDays[m - 1];
        };
        int64_t sec_day = static_cast<int64_t>(hh) * 3600 + static_cast<int64_t>(mm) * 60 + ss +
                          static_cast<int64_t>(std::llround(delta_s));
        while (sec_day >= 86400) {
            sec_day -= 86400;
            ++dy;
            if (dy > dim(yr, mo)) {
                dy = 1;
                if (++mo > 12) { mo = 1; ++yr; }
            }
        }
        while (sec_day < 0) {
            sec_day += 86400;
            if (--dy < 1) {
                if (--mo < 1) { mo = 12; --yr; }
                dy = dim(yr, mo);
            }
        }
        hh = static_cast<int>(sec_day / 3600);
        mm = static_cast<int>((sec_day % 3600) / 60);
        ss = static_cast<int>(sec_day % 60);
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ", yr, mo, dy, hh, mm, ss);
        meta.valid_time_utc = buf;
    }
}

void compute_bt_ir103_mean_2d(const Grid& grid, const ReferenceState& ref,
                              const State& state, View2D<Real>& out_bt) {
    compute_bt_ir103_mean_2d_impl(grid, ref, state, out_bt);
}

void compute_olr_mean_2d(const Grid& grid, const ReferenceState& ref,
                         const State& state, View2D<Real>& out_olr) {
    compute_olr_mean_2d_impl(grid, ref, state, out_olr);
}

void compute_p_sfc_mean_2d(const Grid& grid, const ReferenceState& ref,
                           const State& state, View2D<Real>& out_psfc) {
    compute_p_sfc_mean_2d_impl(grid, ref, state, out_psfc);
}

void compute_mslp_mean_2d(const Grid& grid, const ReferenceState& ref,
                          const State& state, View2D<Real>& out_mslp) {
    compute_mslp_mean_2d_impl(grid, ref, state, out_mslp);
}

void compute_snow_depth_m_mean_2d(const Grid& grid, const State& state,
                                  View2D<Real>& out_snod) {
    compute_snow_depth_m_mean_2d_impl(grid, state, out_snod);
}

}  // namespace echo::io
