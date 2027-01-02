#include "io/real_case_io.hpp"
#include "io/real_case_io_internal.hpp"
#include "io/abi_radiance_op.hpp"
#include "io/ensemble_products.hpp"
#include "physics/microphysics/p3_column.hpp"
#include "physics/radiation/radiation_column.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <type_traits>
#include <vector>

namespace echo::io {

using namespace detail;

namespace {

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

// On-GPU P3-moment-aware simulated GOES ABI Band 13 (10.35 um) all-sky brightness temperature [K]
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

// On-demand 0-B permanent-VRAM 5-band x 2-g correlated-k TOA outgoing longwave radiation [W m^-2]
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
            // Match bounded elevated low-stratus retention & dawn-fog taper with radiation_column.hpp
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
            // Sync Band-0 downward stream diffusivity & weights with radiation_column.hpp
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

// Exact hydrostatic surface air pressure [Pa] reduced from k=0 scalar center to z_w(0).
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

// WMO / NCEP HRRR Shuell (1952) / Benjamin-Miller (1990) MSLP [Pa] anchored at 150 m AGL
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

// Physical snowpack thickness [m] = snow_swe / clamp(rho_snow, 80, 450) over land.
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

}  // namespace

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
        // Rotate each ensemble member (u10m, v10m) from LCC grid-relative to CF-1.10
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
