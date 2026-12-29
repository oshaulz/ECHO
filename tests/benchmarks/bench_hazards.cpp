#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/boundary.hpp"
#include "ensemble/diagnostics.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

int g_fails = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        std::cout << "[PASS] " << msg << "\n";
    } else {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_fails;
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        std::cout << "=== Phase 4D Severe & Winter Hazard Swath Verification Gate ===\n";

        // =====================================================================
        // Part 1: Tornadic Supercell Environment (MLCAPE, Bunkers SRH, STP,
        //         0-3 & 2-5 km UH, P3 Hail Size/KE, Lightning, Gust & Swaths)
        // =====================================================================
        echo::GridConfig cfg;
        cfg.nx = 24; cfg.ny = 24; cfg.nz = 36; cfg.n_ens = 1;
        cfg.dx = 2000.0; cfg.dy = 2000.0; cfg.z_top = 16000.0;
        cfg.bc_x = echo::BoundaryType::Periodic;
        cfg.bc_y = echo::BoundaryType::Periodic;

        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        // Classic Weisman-Klemp supercell sounding (high MLCAPE, low LCL)
        ref.init_from_profile(
            grid,
            [](double z) {
                if (z <= 12000.0) return 300.0 + 43.0 * std::pow(z / 12000.0, 1.25);
                return 343.0 * std::exp(9.80665 / (1004.5 * 213.0) * (z - 12000.0));
            },
            [](double z) {
                double rh = (z <= 12000.0) ? (1.0 - 0.75 * std::pow(z / 12000.0, 1.25)) : 0.25;
                double qv = (z <= 1500.0) ? 0.015 : 0.015 * rh * std::exp(-(z - 1500.0) / 2800.0);
                return std::max(1.0e-5, qv);
            });

        echo::State state(cfg);
        state.init_moisture_from_ref(ref);
        state.sfc.init_defaults(300.0f, 300.0f);

        auto h_zs  = grid.host_z_s();
        auto h_u   = Kokkos::create_mirror_view(state.u);
        auto h_v   = Kokkos::create_mirror_view(state.v);
        auto h_w   = Kokkos::create_mirror_view(state.w);
        auto h_qi  = Kokkos::create_mirror_view(state.qi);
        auto h_qir = Kokkos::create_mirror_view(state.qir);
        auto h_bir = Kokkos::create_mirror_view(state.bir);
        auto h_ni  = Kokkos::create_mirror_view(state.ni);
        auto h_u10 = Kokkos::create_mirror_view(state.sfc.u10m);
        auto h_v10 = Kokkos::create_mirror_view(state.sfc.v10m);

        // Classic curved tornadic supercell hodograph (SE sfc -> strong SSW 1 km LLJ -> WSW 6 km)
        for (int k = 0; k < cfg.nz; ++k) {
            double z = h_zs(k, cfg.ng, cfg.ng);
            double u_bg = (z < 1000.0) ? (-6.0 + 12.0 * (z / 1000.0))
                                       : (6.0 + 24.0 * std::min(1.0, (z - 1000.0) / 5000.0));
            double v_bg = (z < 1000.0) ? (5.0 + 14.0 * (z / 1000.0))
                                       : (19.0 - 11.0 * std::min(1.0, (z - 1000.0) / 5000.0));
            for (int j = 0; j < cfg.ny_tot(); ++j) {
                for (int i = 0; i <= cfg.nx_tot(); ++i) h_u(0, k, j, i) = static_cast<echo::Real>(u_bg);
            }
            for (int j = 0; j <= cfg.ny_tot(); ++j) {
                for (int i = 0; i < cfg.nx_tot(); ++i) h_v(0, k, j, i) = static_cast<echo::Real>(v_bg);
            }
        }
        Kokkos::deep_copy(state.u, h_u);
        Kokkos::deep_copy(state.v, h_v);
        for (int j = 0; j < cfg.ny_tot(); ++j)
            for (int i = 0; i < cfg.nx_tot(); ++i) { h_u10(0, j, i) = -6.0f; h_v10(0, j, i) = 5.0f; }
        Kokkos::deep_copy(state.sfc.u10m, h_u10);
        Kokkos::deep_copy(state.sfc.v10m, h_v10);

        echo::ensemble::EnsembleDiagnostics diag(cfg);
        echo::ensemble::compute_convective_diagnostics(grid, ref, state, diag);

        auto h_mlc  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.mlcape);
        auto h_lcl  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.lcl_m);
        auto h_pwat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.pwat_mm);
        auto h_srh1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.srh_0_1);
        auto h_srh3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.srh_0_3);
        auto h_shr6 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.shear_0_6);
        auto h_stp  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.stp);

        int jc = cfg.ng + 12, ic = cfg.ng + 10;
        std::cout << std::fixed << std::setprecision(1)
                  << "  Supercell Env : MLCAPE=" << h_mlc(0, jc, ic)
                  << " J/kg, LCL=" << h_lcl(0, jc, ic)
                  << " m, PWAT=" << h_pwat(0, jc, ic)
                  << " mm, SRH0-1=" << h_srh1(0, jc, ic)
                  << ", SRH0-3=" << h_srh3(0, jc, ic)
                  << " m^2/s^2, Shear0-6=" << h_shr6(0, jc, ic)
                  << " m/s, STP=" << std::setprecision(2) << h_stp(0, jc, ic) << "\n";

        check(h_mlc(0, jc, ic) > 1500.0f && h_lcl(0, jc, ic) < 1200.0f && h_pwat(0, jc, ic) > 30.0f,
              "High-CAPE low-LCL supercell thermodynamic diagnostics verified");
        check(h_srh1(0, jc, ic) > 120.0f && h_srh3(0, jc, ic) > 220.0f && h_shr6(0, jc, ic) > 25.0f,
              "Bunkers right-mover SRH (0-1 & 0-3 km) and 0-6 km bulk shear verified");
        check(h_stp(0, jc, ic) > 1.5f, "Significant Tornado Parameter (STP > 1.5) verified");

        // Inject rotating supercell updraft + dense P3 hail core + microburst downdraft at ic=10, then move to ic=12
        auto inject_storm = [&](int i_center) {
            Kokkos::deep_copy(state.w, 0.0f);
            Kokkos::deep_copy(state.qi, echo::StorageReal(0.0f));
            Kokkos::deep_copy(state.qir, echo::StorageReal(0.0f));
            Kokkos::deep_copy(state.bir, echo::StorageReal(0.0f));
            Kokkos::deep_copy(state.ni, echo::StorageReal(0.0f));
            auto hu = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.u);
            auto hv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.v);
            auto hw = Kokkos::create_mirror_view(state.w);
            auto hq = Kokkos::create_mirror_view(state.qi);
            auto hr = Kokkos::create_mirror_view(state.qir);
            auto hb = Kokkos::create_mirror_view(state.bir);
            auto hn = Kokkos::create_mirror_view(state.ni);
            Kokkos::deep_copy(hw, 0.0f);
            Kokkos::deep_copy(hq, echo::StorageReal(0.0f));
            Kokkos::deep_copy(hr, echo::StorageReal(0.0f));
            Kokkos::deep_copy(hb, echo::StorageReal(0.0f));
            Kokkos::deep_copy(hn, echo::StorageReal(0.0f));

            int gic = cfg.ng + i_center;
            for (int k = 1; k < cfg.nz - 2; ++k) {
                double z = h_zs(k, jc, gic);
                // Cyclonic Rankine vortex + 22 m/s updraft core
                if (z < 8000.0) {
                    hv(0, k, jc, gic + 1) += 12.0f;
                    hv(0, k, jc, gic - 1) -= 12.0f;
                    hu(0, k, jc + 1, gic) -= 12.0f;
                    hu(0, k, jc - 1, gic) += 12.0f;
                    hw(0, k, jc, gic) = 22.0f;
                    hw(0, k + 1, jc, gic) = 22.0f;
                }
                // Adjacent downdraft microburst (-16 m/s)
                if (z < 2200.0) {
                    hw(0, k, jc, gic + 2) = -16.0f;
                }
                // Dense P3 rimed hail core in -15C charging zone (z ~ 5-8 km, rho_r = 850 kg/m^3)
                if (z >= 4500.0 && z <= 8500.0) {
                    hq(0, k, jc, gic) = 0.006f;
                    hr(0, k, jc, gic) = 0.0055f;
                    hb(0, k, jc, gic) = 0.0055f / 850.0f;
                    hn(0, k, jc, gic) = 120.0f;
                }
            }
            Kokkos::deep_copy(state.u, hu);
            Kokkos::deep_copy(state.v, hv);
            Kokkos::deep_copy(state.w, hw);
            Kokkos::deep_copy(state.qi, hq);
            Kokkos::deep_copy(state.qir, hr);
            Kokkos::deep_copy(state.bir, hb);
            Kokkos::deep_copy(state.ni, hn);
        };

        inject_storm(10);
        echo::ensemble::update_hazard_swaths(grid, ref, state, diag);
        inject_storm(12);
        echo::ensemble::update_hazard_swaths(grid, ref, state, diag);

        auto h_uh25 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.swath_uh_2_5);
        auto h_uh03 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.swath_uh_0_3);
        auto h_hail = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.swath_hail_mm);
        auto h_hke  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.hail_ke);
        auto h_ltng = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.swath_lightning);
        auto h_gust = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.swath_gust_10m);
        auto h_wdn  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.swath_w_dn);

        int g10 = cfg.ng + 10, g12 = cfg.ng + 12;
        std::cout << std::fixed << std::setprecision(1)
                  << "  Storm Core    : UH0-3=" << h_uh03(0, jc, g12)
                  << ", UH2-5=" << h_uh25(0, jc, g12)
                  << " m^2/s^2, Hail=" << h_hail(0, jc, g12)
                  << " mm (KE=" << h_hke(0, jc, g12)
                  << " J/m^2), Lightning=" << h_ltng(0, jc, g12)
                  << " fl/km^2/5m, Gust=" << h_gust(0, jc, g12 + 2)
                  << " m/s (w_dn=" << h_wdn(0, jc, g12 + 2) << " m/s)\n";

        check(h_uh03(0, jc, g12) > 80.0f && h_uh25(0, jc, g12) > 100.0f,
              "Two-layer Updraft Helicity (0-3 km & 2-5 km) resolved rotating core");
        check(h_hail(0, jc, g12) > 25.0f && h_hke(0, jc, g12) > 100.0f,
              "P3 prognostic severe hail diameter (>25 mm) & oblique KE flux verified");
        check(h_ltng(0, jc, g12) > 1.0f, "McCaul (2009) P3 graupel-flux lightning flash rate active");
        check(h_gust(0, jc, g12 + 2) > 25.0f && h_wdn(0, jc, g12 + 2) > 15.0f,
              "Convective downdraft microburst 10m gust envelope (>25 m/s) verified");
        check(h_uh25(0, jc, g10) > 100.0f && h_hail(0, jc, g10) > 25.0f,
              "Swept-maximum swath preserved earlier storm track at i=10 after storm moved to i=12");

        // =====================================================================
        // Part 2: Bourgouin (2000) 4-Regime Winter P-Type + FZRA & P3 Snow Depth
        // =====================================================================
        echo::GridConfig wcfg;
        wcfg.nx = 8; wcfg.ny = 1; wcfg.nz = 40; wcfg.n_ens = 1;
        wcfg.dx = 2000.0; wcfg.dy = 2000.0; wcfg.z_top = 8000.0;
        echo::Grid wgrid(wcfg);
        echo::ReferenceState wref(wgrid);
        wref.init_constant_N(wgrid, 270.0, 0.01);
        echo::State ws(wcfg);

        auto h_wzs  = wgrid.host_z_s();
        auto h_wthb = wref.host_theta_bar();
        auto h_wpib = wref.host_pi_bar();
        auto h_wthp = Kokkos::create_mirror_view(ws.theta_p);
        auto h_wqr  = Kokkos::create_mirror_view(ws.qr);
        auto h_wqi  = Kokkos::create_mirror_view(ws.qi);
        auto h_wt2m = Kokkos::create_mirror_view(ws.sfc.t2m);
        auto h_wpr  = Kokkos::create_mirror_view(ws.precip_rain);
        auto h_wpi  = Kokkos::create_mirror_view(ws.precip_ice);

        int wj = wcfg.ng;
        int col_rain = wcfg.ng + 1, col_fzra = wcfg.ng + 2, col_pl = wcfg.ng + 3, col_snow = wcfg.ng + 4;
        auto set_T_profile = [&](int i_col, auto T_fn, float t2_k) {
            for (int k = 0; k < wcfg.nz; ++k) {
                double z = h_wzs(k, wj, i_col);
                double T_tgt = T_fn(z);
                double th_tgt = T_tgt / std::max(0.2, static_cast<double>(h_wpib(k, wj, i_col)));
                h_wthp(0, k, wj, i_col) = static_cast<echo::Real>(th_tgt - h_wthb(k, wj, i_col));
                if (z < 3000.0) {
                    h_wqr(0, k, wj, i_col) = 0.0005f;
                    h_wqi(0, k, wj, i_col) = 0.0005f;
                }
            }
            h_wt2m(0, wj, i_col) = t2_k;
        };

        // Col 1: Rain (T > +5C below 2 km)
        set_T_profile(col_rain, [](double z) { return 281.0 - 0.005 * z; }, 281.0f);
        // Col 2: Freezing Rain (warm nose +4C from 0.8-2.2 km over shallow -3C sfc layer 0-0.6 km)
        set_T_profile(col_fzra, [](double z) {
            if (z < 600.0) return 270.0;
            if (z < 2200.0) return 277.5;
            return 273.15 - 0.006 * (z - 2200.0);
        }, 270.0f);
        // Col 3: Ice Pellets / Sleet (warm nose +2.5C from 2.0-2.8 km over deep -9C cold wedge 0-1.8 km)
        set_T_profile(col_pl, [](double z) {
            if (z < 1800.0) return 264.0;
            if (z < 2800.0) return 275.6;
            return 273.15 - 0.006 * (z - 2800.0);
        }, 264.0f);
        // Col 4: Snow (all sub-freezing <= -6C, unrimed lake-effect dendrites)
        set_T_profile(col_snow, [](double z) { return 267.0 - 0.005 * z; }, 267.0f);

        Kokkos::deep_copy(ws.theta_p, h_wthp);
        Kokkos::deep_copy(ws.qr, h_wqr);
        Kokkos::deep_copy(ws.qi, h_wqi);
        Kokkos::deep_copy(ws.sfc.t2m, h_wt2m);

        echo::ensemble::EnsembleDiagnostics wdiag(wcfg);
        // Add 5 mm rain in Rain/FZRA cols and 4 mm ice in Snow col
        Kokkos::deep_copy(h_wpr, 0.0f);
        Kokkos::deep_copy(h_wpi, 0.0f);
        h_wpr(0, wj, col_rain) = 5.0f;
        h_wpr(0, wj, col_fzra) = 5.0f;
        h_wpi(0, wj, col_snow) = 4.0f;
        Kokkos::deep_copy(ws.precip_rain, h_wpr);
        Kokkos::deep_copy(ws.precip_ice, h_wpi);

        echo::ensemble::update_hazard_swaths(wgrid, wref, ws, wdiag);

        auto h_pt   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, wdiag.ptype);
        auto h_fzra = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, wdiag.fzra_accum_mm);
        auto h_sncm = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, wdiag.snow_accum_cm);
        auto h_slr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, wdiag.slr);

        int pt_r  = static_cast<int>(h_pt(0, wj, col_rain) + 0.5f);
        int pt_fz = static_cast<int>(h_pt(0, wj, col_fzra) + 0.5f);
        int pt_pl = static_cast<int>(h_pt(0, wj, col_pl)   + 0.5f);
        int pt_sn = static_cast<int>(h_pt(0, wj, col_snow) + 0.5f);

        std::cout << "  Winter P-Type : Rain=" << pt_r << " (exp 1), FZRA=" << pt_fz
                  << " (exp 2, ice=" << h_fzra(0, wj, col_fzra) << " mm), Sleet=" << pt_pl
                  << " (exp 3), Snow=" << pt_sn << " (exp 4, depth=" << h_sncm(0, wj, col_snow)
                  << " cm, SLR=" << h_slr(0, wj, col_snow) << ":1)\n";

        check(pt_r == 1 && pt_fz == 2 && pt_pl == 3 && pt_sn == 4,
              "Bourgouin (2000) classifier separated Rain / FZRA / Sleet / Snow cleanly");
        check(std::abs(h_fzra(0, wj, col_fzra) - 5.0f) < 1e-4f && h_fzra(0, wj, col_rain) == 0.0f,
              "Freezing rain ice accretion accumulated 5.0 mm strictly in FZRA column");
        check(h_sncm(0, wj, col_snow) > 6.0f && h_slr(0, wj, col_snow) > 15.0f,
              "P3 physical snowfall depth (>6 cm from 4 mm SWE at SLR>15:1) verified");

        // =====================================================================
        // Part 3: Deep 32 km Stratospheric Sponge Exclusion for Convective w Swaths
        // =====================================================================
        echo::GridConfig dcfg;
        dcfg.nx = 6; dcfg.ny = 1; dcfg.nz = 60; dcfg.n_ens = 1;
        dcfg.dx = 2000.0; dcfg.dy = 2000.0; dcfg.z_top = 32000.0; dcfg.dz_stretch = 2.2;
        dcfg.bc_x = echo::BoundaryType::Periodic;
        dcfg.bc_y = echo::BoundaryType::Periodic;

        echo::Grid dgrid(dcfg);
        echo::ReferenceState dref(dgrid);
        dref.init_constant_N(dgrid, 300.0, 0.01);
        echo::State ds(dcfg);
        ds.init_moisture_from_ref(dref);
        ds.sfc.init_defaults(270.0f, 270.0f);

        auto h_dzw = dgrid.host_z_w();
        auto h_dw  = Kokkos::create_mirror_view(ds.w);
        Kokkos::deep_copy(h_dw, 0.0f);
        const int dj = dcfg.ng;
        const int di = dcfg.ng + 2;
        for (int k = 1; k < dcfg.nz; ++k) {
            const double zw = static_cast<double>(h_dzw(k, dj, di));
            if (zw > 5500.0 && zw < 6500.0) h_dw(0, k, dj, di) = 18.0f;
            if (zw > 2500.0 && zw < 3500.0) h_dw(0, k, dj, di) = -12.0f;
            if (zw > 26000.0)               h_dw(0, k, dj, di) = (k % 2 == 0) ? 95.0f : -85.0f;
        }
        Kokkos::deep_copy(ds.w, h_dw);

        echo::ensemble::EnsembleDiagnostics ddiag(dcfg);
        echo::ensemble::update_hazard_swaths(dgrid, dref, ds, ddiag);
        auto h_dwup = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ddiag.swath_w_up);
        auto h_dwdn = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ddiag.swath_w_dn);
        std::cout << "  Deep 32km Cap : swath_w_up=" << h_dwup(0, dj, di)
                  << " m/s (exp 18.0), swath_w_dn=" << h_dwdn(0, dj, di) << " m/s (exp 12.0)\n";
        check(std::abs(h_dwup(0, dj, di) - 18.0f) < 1e-3f && std::abs(h_dwdn(0, dj, di) - 12.0f) < 1e-3f,
              "Convective w swaths cap at 18 km MSL, excluding 26-32 km stratospheric sponge spikes");
    }
    Kokkos::finalize();
    return (g_fails == 0) ? 0 : 1;
}
