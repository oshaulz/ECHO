#pragma once

#include "io/real_case_io.hpp"

#include <mutex>
#include <string>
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

namespace echo::io::detail {

std::recursive_mutex& netcdf_io_mutex();
std::string trim_copy(const std::string& s);
std::string lower_copy(std::string s);
bool parse_obs_type(const std::string& tok, int& out_type);

// Blended liquid/ice saturation mixing ratio (host + device)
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

inline double calc_qsat_eff(double T_k, double p_pa) {
    return calc_qsat_eff_dev(T_k, p_pa);
}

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

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
bool get_att_double_opt(int ncid, const char* name, double& val);
bool get_att_string_opt(int ncid, const char* name, std::string& val);
bool read_var_float_opt(int ncid, const char* name, std::vector<float>& out);
bool read_var_3d_or_4d_last(int ncid, const char* name, std::vector<float>& out,
                            int& nz_out, int& ny_out, int& nx_out);
bool read_var_2d_or_3d_last(int ncid, const char* name, std::vector<float>& out,
                            int& ny_out, int& nx_out);
bool is_valid_radar_val(float v);
bool is_valid_wind_val(float v);
bool is_valid_meters_val(float v);

struct RadarHorizCellMap {
    int jr = -1;
    int ir = -1;
    double tx = 0.0;
    double ty = 0.0;
    double err_m = 1.0e9;
    bool valid = false;
};

void build_radar_horiz_map(const Grid& grid,
                           int ny_r, int nx_r,
                           const std::vector<float>& lat_vec,
                           const std::vector<float>& lon_vec,
                           std::vector<RadarHorizCellMap>& out_map);
void compute_support_edge_taper_2d(const uint8_t* sup_2d, int ny, int nx, int radius,
                                   double* taper_out);
void put_text_att(int ncid, int varid, const char* name, const std::string& val);
void copy_2d_with_halos(const std::vector<float>& src, int ny, int nx, int ng,
                        HostView2D<Real>& dst);
#endif

}  // namespace echo::io::detail
