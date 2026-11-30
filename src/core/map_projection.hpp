#pragma once

#include "core/types.hpp"
#include <algorithm>
#include <cmath>

namespace echo {

// Lambert Conformal Conic (LCC) projection for mid-latitude regional domains
// (e.g., Greater Great Lakes: Chicago to Quebec City)
struct LambertConformalProjection {
    double lat0_rad = 0.0;
    double lon0_rad = 0.0;
    double phi1_rad = 0.0;
    double phi2_rad = 0.0;
    double cone_n   = 0.0;
    double F        = 0.0;
    double rho0     = 0.0;

    LambertConformalProjection() = default;

    LambertConformalProjection(double ref_lat_deg, double ref_lon_deg,
                               double truelat1_deg, double truelat2_deg) {
        constexpr double deg2rad = phys::pi_num / 180.0;
        lat0_rad = ref_lat_deg * deg2rad;
        lon0_rad = ref_lon_deg * deg2rad;
        phi1_rad = truelat1_deg * deg2rad;
        phi2_rad = truelat2_deg * deg2rad;

        if (std::abs(phi1_rad - phi2_rad) < 1e-6) {
            cone_n = std::sin(phi1_rad);
        } else {
            double num = std::log(std::cos(phi1_rad) / std::cos(phi2_rad));
            double den = std::log(std::tan(0.25 * phys::pi_num + 0.5 * phi2_rad) /
                                  std::tan(0.25 * phys::pi_num + 0.5 * phi1_rad));
            cone_n = (std::abs(den) > 1e-12) ? (num / den) : std::sin(0.5 * (phi1_rad + phi2_rad));
        }
        if (std::abs(cone_n) < 1e-6) {
            cone_n = (cone_n < 0.0) ? -1e-6 : 1e-6;
        }

        F = (std::cos(phi1_rad) *
             std::pow(std::tan(0.25 * phys::pi_num + 0.5 * phi1_rad), cone_n)) /
            cone_n;
        rho0 = phys::R_earth * F /
               std::pow(std::tan(0.25 * phys::pi_num + 0.5 * lat0_rad), cone_n);
    }

    // Forward projection: (lat_deg, lon_deg) -> projected (x, y) in meters relative to domain center
    void latlon_to_xy(double lat_deg, double lon_deg, double& x, double& y) const {
        constexpr double deg2rad = phys::pi_num / 180.0;
        double lat = std::max(-89.999, std::min(89.999, lat_deg)) * deg2rad;
        double lon = lon_deg * deg2rad;
        double t_lat = std::max(1e-12, std::tan(0.25 * phys::pi_num + 0.5 * lat));
        double rho = phys::R_earth * F / std::pow(t_lat, cone_n);
        double theta = cone_n * (lon - lon0_rad);
        x = rho * std::sin(theta);
        y = rho0 - rho * std::cos(theta);
    }

    // Inverse projection: projected (x, y) in meters -> (lat_deg, lon_deg), map factor m, Coriolis f
    void xy_to_latlon(double x, double y, double& lat_deg, double& lon_deg,
                      double& map_factor, double& coriolis_f) const {
        constexpr double rad2deg = 180.0 / phys::pi_num;
        if (std::abs(cone_n) < 1e-12) {
            lat_deg = lat0_rad * rad2deg;
            lon_deg = lon0_rad * rad2deg;
            map_factor = 1.0;
            coriolis_f = 2.0 * phys::omega_e * std::sin(lat0_rad);
            return;
        }
        double dy_c = rho0 - y;
        double sign_n = (cone_n >= 0.0) ? 1.0 : -1.0;
        double rho_mag = std::max(1.0, std::sqrt(x * x + dy_c * dy_c));
        double rho = sign_n * rho_mag;
        double theta = std::atan2(sign_n * x, sign_n * dy_c);

        double base = std::max(1e-12, (phys::R_earth * F) / rho);
        double lat = 2.0 * std::atan(std::pow(base, 1.0 / cone_n)) -
                     0.5 * phys::pi_num;
        constexpr double max_lat_rad = 89.999 * phys::pi_num / 180.0;
        lat = std::max(-max_lat_rad, std::min(max_lat_rad, lat));
        double lon = lon0_rad + theta / cone_n;

        lat_deg = lat * rad2deg;
        lon_deg = lon * rad2deg;

        // Exact LCC map scale factor m = (cos(phi1) / cos(phi)) * (tan(pi/4+phi1/2)/tan(pi/4+phi/2))^n
        double t_lat = std::max(1e-12, std::tan(0.25 * phys::pi_num + 0.5 * lat));
        double ratio = std::tan(0.25 * phys::pi_num + 0.5 * phi1_rad) / t_lat;
        map_factor = (std::cos(phi1_rad) / std::max(1e-6, std::cos(lat))) * std::pow(ratio, cone_n);
        coriolis_f = 2.0 * phys::omega_e * std::sin(lat);
    }

    // Exact LCC cone rotation angle alpha = n * (lambda - lambda_0) [rad].
    // Matching forward projection x = rho*sin(alpha), y = rho0 - rho*cos(alpha):
    //   e_east  = ( cos(alpha), sin(alpha))
    //   e_north = (-sin(alpha), cos(alpha))
    // Therefore:
    //   u_grid =  u_earth * cos(alpha) - v_north * sin(alpha)
    //   v_grid =  u_earth * sin(alpha) + v_north * cos(alpha)
    template <typename T>
    ECHO_INLINE void earth_to_grid_wind(T u_e, T v_n, double lon_deg, T& u_g, T& v_g) const {
        constexpr double deg2rad = phys::pi_num / 180.0;
        double dlon = lon_deg * deg2rad - lon0_rad;
        if (dlon > phys::pi_num)  dlon -= 2.0 * phys::pi_num;
        if (dlon < -phys::pi_num) dlon += 2.0 * phys::pi_num;
        const double alpha = cone_n * dlon;
        const double ca = Kokkos::cos(alpha);
        const double sa = Kokkos::sin(alpha);
        const double ue = static_cast<double>(u_e);
        const double vn = static_cast<double>(v_n);
        u_g = static_cast<T>(ue * ca - vn * sa);
        v_g = static_cast<T>(ue * sa + vn * ca);
    }

    // Exact inverse LCC wind rotation (grid-relative -> Earth-relative East/North)
    template <typename T>
    ECHO_INLINE void grid_to_earth_wind(T u_g, T v_g, double lon_deg, T& u_e, T& v_n) const {
        constexpr double deg2rad = phys::pi_num / 180.0;
        double dlon = lon_deg * deg2rad - lon0_rad;
        if (dlon > phys::pi_num)  dlon -= 2.0 * phys::pi_num;
        if (dlon < -phys::pi_num) dlon += 2.0 * phys::pi_num;
        const double alpha = cone_n * dlon;
        const double ca = Kokkos::cos(alpha);
        const double sa = Kokkos::sin(alpha);
        const double ug = static_cast<double>(u_g);
        const double vg = static_cast<double>(v_g);
        u_e = static_cast<T>(ug * ca + vg * sa);
        v_n = static_cast<T>(-ug * sa + vg * ca);
    }
};

}  // namespace echo
