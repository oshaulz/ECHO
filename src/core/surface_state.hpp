#pragma once

#include "core/grid.hpp"
#include "core/types.hpp"

namespace echo {

// Static geography, dynamic Great Lakes / ocean SST & ice cover, prognostic 4-layer soil +
// 2-layer prognostic snowpack + 2-source vegetation canopy + FLake-lite 1D lake column +
// single-layer urban canopy, surface fluxes, and 2m/10m MOST diagnostics (SWOB variables).
struct SurfaceState {
    static constexpr int N_SOIL = 4;

    int n_ens = 1;
    int ny_tot = 0;
    int nx_tot = 0;

    // Static geography (ny_tot, nx_tot)
    View2D<Real> land_mask;      // Fraction land in [0, 1] (0 = open water/lake, 1 = land)
    View2D<Real> z0_land;        // Snow-free land aerodynamic roughness length [m]
    View2D<Real> albedo_land;    // Snow-free land broadband albedo
    View2D<Real> emiss_land;     // Land LW emissivity
    View2D<Real> soil_avail;     // Land surface moisture availability beta in [0, 1]
    View2D<Real> slope_x;        // Earth-relative terrain slope dh/dEast in [-0.8, 0.8]
    View2D<Real> slope_y;        // Earth-relative terrain slope dh/dNorth in [-0.8, 0.8]
    View2D<Real> sky_view;       // Horizon sky-view factor in [0.55, 1.0] (1.0 flat/ocean)
    View2D<Real> gvf;            // Green vegetation fraction in [0, 1] (-1.0 sentinel = legacy default)
    View2D<int>  soil_type;      // USDA 12-class soil texture 1..12 (0 sentinel = legacy silt loam)
    View2D<Real> forest_frac;    // Boreal/tall-canopy forest fraction in [0, 1] (0 = open, drives snow-masking)
    View2D<Real> urban_frac;     // Urban built-up fraction in [0, 1] (0 = non-urban; activates SLUCM-lite)
    View2D<Real> lake_depth;     // Inland/Great Lakes depth [m] (>0 activates FLake-lite; 0 = fixed-SST ocean)

    // Dynamic water/lake/ice fields from WCPS / GLERL / RIOPS (ny_tot, nx_tot)
    View2D<Real> sst;            // Lake / sea surface temperature [K]
    View2D<Real> ice_frac;       // Fractional lake / sea ice cover in [0, 1]

    // Prognostic land/ice/snow/canopy/lake states per ensemble member
    View4D<Real> t_soil;         // (n_ens, 4, ny_tot, nx_tot) soil layer temperatures [K]
    View4D<Real> q_soil;         // (n_ens, 4, ny_tot, nx_tot) volumetric soil moisture [m^3/m^3]
    View3D<Real> snow_swe;       // (n_ens, ny_tot, nx_tot) solid snow water equivalent [mm]
    View3D<Real> t_snow0;        // (n_ens, ny_tot, nx_tot) thin top snow crust temperature [K] (-1 = lazy init)
    View3D<Real> t_snow1;        // (n_ens, ny_tot, nx_tot) bulk snowpack layer temperature [K] (-1 = lazy init)
    View3D<Real> rho_snow;       // (n_ens, ny_tot, nx_tot) bulk snow density [kg m^-3] (80..450)
    View3D<Real> snow_liq;       // (n_ens, ny_tot, nx_tot) snowpack liquid water content [mm]
    View3D<Real> snow_age_days;  // (n_ens, ny_tot, nx_tot) snowpack age [days] (drives albedo 0.82 -> 0.55)
    View3D<Real> t_veg;          // (n_ens, ny_tot, nx_tot) 2-source vegetation canopy temperature [K] (-1 = lazy init)
    View3D<Real> lake_t_ml;      // (n_ens, ny_tot, nx_tot) FLake-lite mixed-layer temperature [K] (-1 = lazy init)
    View3D<Real> lake_h_ml;      // (n_ens, ny_tot, nx_tot) FLake-lite mixed-layer depth [m] (-1 = lazy init)
    View3D<Real> lake_t_bot;     // (n_ens, ny_tot, nx_tot) FLake-lite bottom temperature [K] (-1 = lazy init)
    View3D<Real> lake_h_ice;     // (n_ens, ny_tot, nx_tot) FLake-lite lake ice thickness [m]
    View3D<Real> t_ice;          // (n_ens, ny_tot, nx_tot) lake/sea ice skin temperature [K]
    View3D<Real> t_skin;         // (n_ens, ny_tot, nx_tot) tiled effective skin temperature [K]
    View3D<Real> w_dew;          // (n_ens, ny_tot, nx_tot) prognostic surface/canopy dew & puddle wetness [mm]

    // Surface fluxes & PBL diagnostics (n_ens, ny_tot, nx_tot)
    View3D<Real> hfx;            // Upward sensible heat flux [W m^-2]
    View3D<Real> lhfx;           // Upward latent heat flux [W m^-2]
    View3D<Real> ustar;          // Friction velocity [m s^-1]
    View3D<Real> taux;           // Surface zonal momentum stress -rho * u_*^2 * u/|U| [N m^-2]
    View3D<Real> tauy;           // Surface meridional momentum stress [N m^-2]
    View3D<Real> pblh;           // Diagnosed planetary boundary layer height [m]

    // Surface radiative fluxes (n_ens, ny_tot, nx_tot) [W m^-2]
    View3D<Real> sw_down;
    View3D<Real> sw_net;
    View3D<Real> lw_down;
    View3D<Real> lw_net;

    // 2m / 10m MOST diagnostic fields for SWOB-ML & buoy LETKF assimilation (n_ens, ny_tot, nx_tot)
    View3D<Real> t2m;            // 2-meter temperature [K]
    View3D<Real> q2m;            // 2-meter specific humidity / mixing ratio [kg kg^-1]
    View3D<Real> u10m;           // 10-meter zonal wind [m s^-1]
    View3D<Real> v10m;           // 10-meter meridional wind [m s^-1]

    // Per-step surface precipitation accumulators [mm] from microphysics -> land surface (n_ens, ny_tot, nx_tot)
    View3D<Real> step_precip_ice;
    View3D<Real> step_precip_rain;

    SurfaceState() = default;

    explicit SurfaceState(const GridConfig& cfg)
        : n_ens(cfg.n_ens), ny_tot(cfg.ny_tot()), nx_tot(cfg.nx_tot()) {
        land_mask   = View2D<Real>("sfc.land_mask", ny_tot, nx_tot);
        z0_land     = View2D<Real>("sfc.z0_land", ny_tot, nx_tot);
        albedo_land = View2D<Real>("sfc.albedo_land", ny_tot, nx_tot);
        emiss_land  = View2D<Real>("sfc.emiss_land", ny_tot, nx_tot);
        soil_avail  = View2D<Real>("sfc.soil_avail", ny_tot, nx_tot);
        slope_x     = View2D<Real>("sfc.slope_x", ny_tot, nx_tot);
        slope_y     = View2D<Real>("sfc.slope_y", ny_tot, nx_tot);
        sky_view    = View2D<Real>("sfc.sky_view", ny_tot, nx_tot);
        gvf         = View2D<Real>("sfc.gvf", ny_tot, nx_tot);
        soil_type   = View2D<int>("sfc.soil_type", ny_tot, nx_tot);
        forest_frac = View2D<Real>("sfc.forest_frac", ny_tot, nx_tot);
        urban_frac  = View2D<Real>("sfc.urban_frac", ny_tot, nx_tot);
        lake_depth  = View2D<Real>("sfc.lake_depth", ny_tot, nx_tot);

        sst      = View2D<Real>("sfc.sst", ny_tot, nx_tot);
        ice_frac = View2D<Real>("sfc.ice_frac", ny_tot, nx_tot);

        t_soil        = View4D<Real>("sfc.t_soil", n_ens, N_SOIL, ny_tot, nx_tot);
        q_soil        = View4D<Real>("sfc.q_soil", n_ens, N_SOIL, ny_tot, nx_tot);
        snow_swe      = View3D<Real>("sfc.snow_swe", n_ens, ny_tot, nx_tot);
        t_snow0       = View3D<Real>("sfc.t_snow0", n_ens, ny_tot, nx_tot);
        t_snow1       = View3D<Real>("sfc.t_snow1", n_ens, ny_tot, nx_tot);
        rho_snow      = View3D<Real>("sfc.rho_snow", n_ens, ny_tot, nx_tot);
        snow_liq      = View3D<Real>("sfc.snow_liq", n_ens, ny_tot, nx_tot);
        snow_age_days = View3D<Real>("sfc.snow_age_days", n_ens, ny_tot, nx_tot);
        t_veg         = View3D<Real>("sfc.t_veg", n_ens, ny_tot, nx_tot);
        lake_t_ml     = View3D<Real>("sfc.lake_t_ml", n_ens, ny_tot, nx_tot);
        lake_h_ml     = View3D<Real>("sfc.lake_h_ml", n_ens, ny_tot, nx_tot);
        lake_t_bot    = View3D<Real>("sfc.lake_t_bot", n_ens, ny_tot, nx_tot);
        lake_h_ice    = View3D<Real>("sfc.lake_h_ice", n_ens, ny_tot, nx_tot);
        t_ice         = View3D<Real>("sfc.t_ice", n_ens, ny_tot, nx_tot);
        t_skin        = View3D<Real>("sfc.t_skin", n_ens, ny_tot, nx_tot);
        w_dew         = View3D<Real>("sfc.w_dew", n_ens, ny_tot, nx_tot);

        hfx   = View3D<Real>("sfc.hfx", n_ens, ny_tot, nx_tot);
        lhfx  = View3D<Real>("sfc.lhfx", n_ens, ny_tot, nx_tot);
        ustar = View3D<Real>("sfc.ustar", n_ens, ny_tot, nx_tot);
        taux  = View3D<Real>("sfc.taux", n_ens, ny_tot, nx_tot);
        tauy  = View3D<Real>("sfc.tauy", n_ens, ny_tot, nx_tot);
        pblh  = View3D<Real>("sfc.pblh", n_ens, ny_tot, nx_tot);

        sw_down = View3D<Real>("sfc.sw_down", n_ens, ny_tot, nx_tot);
        sw_net  = View3D<Real>("sfc.sw_net", n_ens, ny_tot, nx_tot);
        lw_down = View3D<Real>("sfc.lw_down", n_ens, ny_tot, nx_tot);
        lw_net  = View3D<Real>("sfc.lw_net", n_ens, ny_tot, nx_tot);

        t2m  = View3D<Real>("sfc.t2m", n_ens, ny_tot, nx_tot);
        q2m  = View3D<Real>("sfc.q2m", n_ens, ny_tot, nx_tot);
        u10m = View3D<Real>("sfc.u10m", n_ens, ny_tot, nx_tot);
        v10m = View3D<Real>("sfc.v10m", n_ens, ny_tot, nx_tot);

        step_precip_ice  = View3D<Real>("sfc.step_precip_ice", n_ens, ny_tot, nx_tot);
        step_precip_rain = View3D<Real>("sfc.step_precip_rain", n_ens, ny_tot, nx_tot);

        init_defaults();
    }

    void init_defaults(Real t_land_k = Real(280.0), Real t_water_k = Real(280.0)) {
        Kokkos::deep_copy(land_mask, Real(1.0));
        Kokkos::deep_copy(z0_land, Real(0.15));
        Kokkos::deep_copy(albedo_land, Real(0.18));
        Kokkos::deep_copy(emiss_land, Real(0.96));
        Kokkos::deep_copy(soil_avail, Real(0.45));
        Kokkos::deep_copy(slope_x, Real(0.0));
        Kokkos::deep_copy(slope_y, Real(0.0));
        Kokkos::deep_copy(sky_view, Real(1.0));
        Kokkos::deep_copy(gvf, Real(-1.0));
        Kokkos::deep_copy(soil_type, 0);
        Kokkos::deep_copy(forest_frac, Real(0.0));
        Kokkos::deep_copy(urban_frac, Real(0.0));
        Kokkos::deep_copy(lake_depth, Real(0.0));
        Kokkos::deep_copy(sst, t_water_k);
        Kokkos::deep_copy(ice_frac, Real(0.0));
        Kokkos::deep_copy(t_soil, t_land_k);
        Kokkos::deep_copy(q_soil, Real(0.28));
        Kokkos::deep_copy(snow_swe, Real(0.0));
        Kokkos::deep_copy(t_snow0, Real(-1.0));
        Kokkos::deep_copy(t_snow1, Real(-1.0));
        Kokkos::deep_copy(rho_snow, Real(240.0));
        Kokkos::deep_copy(snow_liq, Real(0.0));
        Kokkos::deep_copy(snow_age_days, Real(3.5));
        Kokkos::deep_copy(t_veg, Real(-1.0));
        Kokkos::deep_copy(lake_t_ml, Real(-1.0));
        Kokkos::deep_copy(lake_h_ml, Real(-1.0));
        Kokkos::deep_copy(lake_t_bot, Real(-1.0));
        Kokkos::deep_copy(lake_h_ice, Real(0.0));
        Kokkos::deep_copy(t_ice, Real(268.0));
        Kokkos::deep_copy(t_skin, t_land_k);
        Kokkos::deep_copy(w_dew, Real(0.0));
        Kokkos::deep_copy(hfx, Real(0.0));
        Kokkos::deep_copy(lhfx, Real(0.0));
        Kokkos::deep_copy(ustar, Real(0.1));
        Kokkos::deep_copy(taux, Real(0.0));
        Kokkos::deep_copy(tauy, Real(0.0));
        Kokkos::deep_copy(pblh, Real(500.0));
        Kokkos::deep_copy(sw_down, Real(0.0));
        Kokkos::deep_copy(sw_net, Real(0.0));
        Kokkos::deep_copy(lw_down, Real(300.0));
        Kokkos::deep_copy(lw_net, Real(0.0));
        Kokkos::deep_copy(t2m, t_land_k);
        Kokkos::deep_copy(q2m, Real(0.005));
        Kokkos::deep_copy(u10m, Real(0.0));
        Kokkos::deep_copy(v10m, Real(0.0));
        Kokkos::deep_copy(step_precip_ice, Real(0.0));
        Kokkos::deep_copy(step_precip_rain, Real(0.0));
    }
};

// Lean rim + coarse synoptic lateral boundary field (saves ~97% VRAM vs full 3D View3D<Real>).
// - Constant LBCs (or inactive LBCs) allocate 0 bytes on GPU.
// - Active LBCs store 4 full-resolution Davies rim strips + a coarse synoptic interior grid
//   with bilinear interpolation (exact in Davies sponge & spectral nudging low wavenumbers).
struct CompactLBCField {
    int nz = 0;
    int ny = 0;
    int nx = 0;
    int n_rim_x = 0;
    int n_rim_y = 0;
    int ny_syn = 0;
    int nx_syn = 0;
    Real y0_syn = Real(0.0);
    Real sy_syn = Real(0.0);
    Real x0_syn = Real(0.0);
    Real sx_syn = Real(0.0);
    Real const_val = Real(0.0);
    bool use_const = true;

    View3D<Real> west;   // (nz, ny, n_rim_x)
    View3D<Real> east;   // (nz, ny, n_rim_x)
    View3D<Real> south;  // (nz, n_rim_y, nx)
    View3D<Real> north;  // (nz, n_rim_y, nx)
    View3D<Real> syn;    // (nz, ny_syn, nx_syn)

    CompactLBCField() = default;

    void set_dims(int nz_in, int ny_in, int nx_in) {
        nz = nz_in;
        ny = ny_in;
        nx = nx_in;
        const_val = Real(0.0);
        use_const = true;
    }

    void set_constant(Real v) {
        const_val = v;
        use_const = true;
    }

    void allocate(const std::string& label, int nz_in, int ny_in, int nx_in,
                  int rim_w, int nys, int nxs,
                  Real y0 = Real(0.0), Real sy = Real(-1.0),
                  Real x0 = Real(0.0), Real sx = Real(-1.0)) {
        nz = nz_in;
        ny = ny_in;
        nx = nx_in;
        const int nrx = (nx > 0 && rim_w > 0) ? std::min(rim_w, (nx + 1) / 2) : 0;
        const int nry = (ny > 0 && rim_w > 0) ? std::min(rim_w, (ny + 1) / 2) : 0;
        const int ns_y = (nys > 0) ? nys : std::max(2, (ny + 15) / 16);
        const int ns_x = (nxs > 0) ? nxs : std::max(2, (nx + 15) / 16);
        const bool need_realloc =
            use_const || n_rim_x != nrx || n_rim_y != nry || ny_syn != ns_y || nx_syn != ns_x ||
            static_cast<int>(syn.extent(0)) != nz ||
            (nrx > 0 && static_cast<int>(west.extent(1)) != ny) ||
            (nry > 0 && static_cast<int>(south.extent(2)) != nx);
        n_rim_x = nrx;
        n_rim_y = nry;
        ny_syn = ns_y;
        nx_syn = ns_x;
        y0_syn = y0;
        x0_syn = x0;
        sy_syn = (sy >= Real(0.0)) ? sy
                                   : ((ny > 1 && ny_syn > 1)
                                          ? static_cast<Real>(ny_syn - 1) / static_cast<Real>(ny - 1)
                                          : Real(0.0));
        sx_syn = (sx >= Real(0.0)) ? sx
                                   : ((nx > 1 && nx_syn > 1)
                                          ? static_cast<Real>(nx_syn - 1) / static_cast<Real>(nx - 1)
                                          : Real(0.0));
        if (need_realloc) {
            if (n_rim_x > 0) {
                west = View3D<Real>(label + ".w", nz, ny, n_rim_x);
                east = View3D<Real>(label + ".e", nz, ny, n_rim_x);
            }
            if (n_rim_y > 0) {
                south = View3D<Real>(label + ".s", nz, n_rim_y, nx);
                north = View3D<Real>(label + ".n", nz, n_rim_y, nx);
            }
            syn = View3D<Real>(label + ".syn", nz, ny_syn, nx_syn);
        }
        use_const = false;
    }

    template <typename Field3D>
    void copy_from(const std::string& label, const Field3D& src, int rim_w = 18) {
        allocate(label, nz, ny, nx, rim_w, 0, 0);
        auto vw = west, ve = east, vs = south, vn = north, vsyn = syn;
        const int nx_l = nx, ny_l = ny, nrx = n_rim_x, nry = n_rim_y;
        const int nys = ny_syn, nxs = nx_syn;
        if (nrx > 0) {
            Kokkos::parallel_for(
                label + ".cp_we", make_policy_3d({0, 0, 0}, {nz, ny_l, nrx}),
                KOKKOS_LAMBDA(int k, int j, int r) {
                    vw(k, j, r) = src(k, j, r);
                    ve(k, j, r) = src(k, j, nx_l - nrx + r);
                });
        }
        if (nry > 0) {
            Kokkos::parallel_for(
                label + ".cp_sn", make_policy_3d({0, 0, 0}, {nz, nry, nx_l}),
                KOKKOS_LAMBDA(int k, int r, int i) {
                    vs(k, r, i) = src(k, r, i);
                    vn(k, r, i) = src(k, ny_l - nry + r, i);
                });
        }
        Kokkos::parallel_for(
            label + ".cp_syn", make_policy_3d({0, 0, 0}, {nz, nys, nxs}),
            KOKKOS_LAMBDA(int k, int js, int is) {
                const int j = (nys > 1) ? static_cast<int>((static_cast<int64_t>(js) * (ny_l - 1) + (nys - 1) / 2) / (nys - 1)) : 0;
                const int i = (nxs > 1) ? static_cast<int>((static_cast<int64_t>(is) * (nx_l - 1) + (nxs - 1) / 2) / (nxs - 1)) : 0;
                vsyn(k, js, is) = src(k, j, i);
            });
    }

    void copy_from_host(const std::string& label, const HostView3D<Real>& h_src, int rim_w = 18) {
        allocate(label, static_cast<int>(h_src.extent(0)),
                 static_cast<int>(h_src.extent(1)), static_cast<int>(h_src.extent(2)), rim_w, 0, 0);
        if (n_rim_x > 0) {
            auto hw = Kokkos::create_mirror_view(west);
            auto he = Kokkos::create_mirror_view(east);
            for (int k = 0; k < nz; ++k)
                for (int j = 0; j < ny; ++j)
                    for (int r = 0; r < n_rim_x; ++r) {
                        hw(k, j, r) = h_src(k, j, r);
                        he(k, j, r) = h_src(k, j, nx - n_rim_x + r);
                    }
            Kokkos::deep_copy(west, hw);
            Kokkos::deep_copy(east, he);
        }
        if (n_rim_y > 0) {
            auto hs = Kokkos::create_mirror_view(south);
            auto hn = Kokkos::create_mirror_view(north);
            for (int k = 0; k < nz; ++k)
                for (int r = 0; r < n_rim_y; ++r)
                    for (int i = 0; i < nx; ++i) {
                        hs(k, r, i) = h_src(k, r, i);
                        hn(k, r, i) = h_src(k, ny - n_rim_y + r, i);
                    }
            Kokkos::deep_copy(south, hs);
            Kokkos::deep_copy(north, hn);
        }
        auto hsyn = Kokkos::create_mirror_view(syn);
        for (int k = 0; k < nz; ++k)
            for (int js = 0; js < ny_syn; ++js) {
                const int j = (ny_syn > 1) ? static_cast<int>((static_cast<int64_t>(js) * (ny - 1) + (ny_syn - 1) / 2) / (ny_syn - 1)) : 0;
                for (int is = 0; is < nx_syn; ++is) {
                    const int i = (nx_syn > 1) ? static_cast<int>((static_cast<int64_t>(is) * (nx - 1) + (nx_syn - 1) / 2) / (nx_syn - 1)) : 0;
                    hsyn(k, js, is) = h_src(k, j, i);
                }
            }
        Kokkos::deep_copy(syn, hsyn);
    }

    void linear_combine(const std::string& label,
                        const CompactLBCField& a, const CompactLBCField& b,
                        Real wa, Real wb) {
        if (a.use_const && b.use_const) {
            set_constant(wa * a.const_val + wb * b.const_val);
            return;
        }
        allocate(label, a.nz, a.ny, a.nx, std::max(a.n_rim_x, a.n_rim_y),
                 a.ny_syn, a.nx_syn, a.y0_syn, a.sy_syn, a.x0_syn, a.sx_syn);
        auto aw = a.west, ae = a.east, as = a.south, an = a.north, asyn = a.syn;
        auto bw = b.west, be = b.east, bs = b.south, bn = b.north, bsyn = b.syn;
        auto dw = west, de = east, ds = south, dn = north, dsyn = syn;
        if (n_rim_x > 0) {
            Kokkos::parallel_for(
                label + ".lin_we", make_policy_3d({0, 0, 0}, {nz, ny, n_rim_x}),
                KOKKOS_LAMBDA(int k, int j, int r) {
                    dw(k, j, r) = wa * aw(k, j, r) + wb * bw(k, j, r);
                    de(k, j, r) = wa * ae(k, j, r) + wb * be(k, j, r);
                });
        }
        if (n_rim_y > 0) {
            Kokkos::parallel_for(
                label + ".lin_sn", make_policy_3d({0, 0, 0}, {nz, n_rim_y, nx}),
                KOKKOS_LAMBDA(int k, int r, int i) {
                    ds(k, r, i) = wa * as(k, r, i) + wb * bs(k, r, i);
                    dn(k, r, i) = wa * an(k, r, i) + wb * bn(k, r, i);
                });
        }
        Kokkos::parallel_for(
            label + ".lin_syn", make_policy_3d({0, 0, 0}, {nz, ny_syn, nx_syn}),
            KOKKOS_LAMBDA(int k, int js, int is) {
                dsyn(k, js, is) = wa * asyn(k, js, is) + wb * bsyn(k, js, is);
            });
    }

    ECHO_INLINE Real operator()(int k, int j, int i) const {
        if (use_const) return const_val;
        if (i < n_rim_x) return west(k, j, i);
        if (i >= nx - n_rim_x) return east(k, j, i - (nx - n_rim_x));
        if (j < n_rim_y) return south(k, j, i);
        if (j >= ny - n_rim_y) return north(k, j - (ny - n_rim_y), i);
        if (ny_syn <= 0 || nx_syn <= 0) return const_val;
        const Real fy = Kokkos::max(Real(0.0), Kokkos::min(static_cast<Real>(ny_syn - 1),
                            (static_cast<Real>(j) - y0_syn) * sy_syn));
        const Real fx = Kokkos::max(Real(0.0), Kokkos::min(static_cast<Real>(nx_syn - 1),
                            (static_cast<Real>(i) - x0_syn) * sx_syn));
        int j0 = static_cast<int>(fy);
        int i0 = static_cast<int>(fx);
        if (j0 >= ny_syn - 1) j0 = (ny_syn > 1) ? (ny_syn - 2) : 0;
        if (i0 >= nx_syn - 1) i0 = (nx_syn > 1) ? (nx_syn - 2) : 0;
        const int j1 = (ny_syn > 1) ? (j0 + 1) : 0;
        const int i1 = (nx_syn > 1) ? (i0 + 1) : 0;
        const Real wy = fy - static_cast<Real>(j0);
        const Real wx = fx - static_cast<Real>(i0);
        const Real v00 = syn(k, j0, i0);
        const Real v01 = syn(k, j0, i1);
        const Real v10 = syn(k, j1, i0);
        const Real v11 = syn(k, j1, i1);
        return (Real(1.0) - wy) * ((Real(1.0) - wx) * v00 + wx * v01) +
               wy * ((Real(1.0) - wx) * v10 + wx * v11);
    }

    Real host_eval(int k, int j, int i) const {
        if (use_const) return const_val;
        View1D<Real> d_out("lbc.eval", 1);
        auto self = *this;
        Kokkos::parallel_for("lbc.host_eval", 1, KOKKOS_LAMBDA(int) { d_out(0) = self(k, j, i); });
        auto h_out = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_out);
        return h_out(0);
    }

    size_t device_bytes() const {
        if (use_const) return 0;
        return (west.size() + east.size() + south.size() + north.size() + syn.size()) * sizeof(Real);
    }
};

// External Lateral Boundary Condition (LBC) target state (interpolated from RDPS / RAP / RRFS)
struct LBCState {
    bool active = false;
    CompactLBCField u_tgt;        // (nz, ny_tot, nx_tot + 1)
    CompactLBCField v_tgt;        // (nz, ny_tot + 1, nx_tot)
    CompactLBCField w_tgt;        // (nz + 1, ny_tot, nx_tot)
    CompactLBCField theta_p_tgt;  // (nz, ny_tot, nx_tot)
    CompactLBCField pi_p_tgt;     // (nz, ny_tot, nx_tot)
    CompactLBCField qv_tgt;       // (nz, ny_tot, nx_tot)

    LBCState() = default;

    explicit LBCState(const GridConfig& cfg) {
        const int nz = cfg.nz;
        const int ny = cfg.ny_tot();
        const int nx = cfg.nx_tot();
        u_tgt.set_dims(nz, ny, nx + 1);
        v_tgt.set_dims(nz, ny + 1, nx);
        w_tgt.set_dims(nz + 1, ny, nx);
        theta_p_tgt.set_dims(nz, ny, nx);
        pi_p_tgt.set_dims(nz, ny, nx);
        qv_tgt.set_dims(nz, ny, nx);
    }

    size_t device_bytes() const {
        return u_tgt.device_bytes() + v_tgt.device_bytes() + w_tgt.device_bytes() +
               theta_p_tgt.device_bytes() + pi_p_tgt.device_bytes() + qv_tgt.device_bytes();
    }
};

}  // namespace echo
