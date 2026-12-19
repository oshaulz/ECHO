# ECHO Architecture, Data Assimilation & Verification Reference

**Active Branch:** `perf-improvements` · **Verified Commit:** `30d8817` · **Date:** 2026-12-19  
**Operational CAM Benchmarks:** NOAA HRRR (3 km WRF-ARW) & ECCC HRDPS (2.5 km GEM5-P3), using a single synoptic parent (**ECCC GDPS 15 km**).

---

## 1. Dynamical Core (`ECHO-GALE`)

`ECHO-GALE` is a GPU-native, non-hydrostatic semi-implicit finite-volume dynamical core (`dt = 60 s`, no acoustic substeps) built in C++20/Kokkos:

- **Transport:** 4th-order extremum-preserving Colella–Sekora PPM FFSL (`CS08-PPM`) in horizontal and vertical with mass-consistent dry-air coupling (`dry_drift ~ 1e-15`).
- **Semi-Implicit Solver:** Exact-adjoint 3D SLEVE Helmholtz operator (`src/dynamics/gale/gale_helmholtz_3d.hpp`) using mixed-precision Chebyshev preconditioning (`BF16/FP32` inner sweeps + exact `FP64` final sweep) with CUDA Graph capture and tropopause-shift preconditioner equilibration over steep Rockies terrain.
- **Gravity-Wave Phase Accuracy:** AB2 semi-implicit time weighting reduces acoustic/gravity-wave phase slowing at `dt = 60 s` for sharper convective outflow boundaries and cold-pool propagation.
- **Steep-Terrain Stability (`B6-Gated-BE`):** Excess-stratification implicit splitting centered around kinematic terrain-following velocity $\omega = w - w_{\text{kin}}$, verified stable to Step 100 on 5 km Rockies (`slope = 0.96`, `45–100 K/km` inversion, `60 m/s` jet).
- **Open Boundaries & Nesting:** 10-cell Davies lateral boundary relaxation (`echo_lbc.nc`) plus optional 2D DCT-II large-scale blending (`600–1200 km`) during warm-start cycling.

---

## 2. Column Physics Suite

All column physics share identical device-inline headers between `ECHO-GALE` and `RK3-HEVI`, verified by **73/73** automated invariants in `tests/unit/test_physics_invariants.cpp`:

1. **Microphysics (`src/physics/microphysics/p3_column.hpp`):**
   - 2-moment Predicted Particle Properties (P3) supporting both 1-category and optional **2-category free-ice (`--p3-2cat-ice`)** (unrimed snow/crystals + dense rimed graupel/hail), Macklin rime density, wet-growth surface temperature `dT_s`, and bimodal `ni` nucleation guard.
2. **PBL & Subgrid Orography (`src/physics/turbulence/pbl_column.hpp`):**
   - MYNN-calibrated 1.5-order prognostic TKE (`l_inf = 0.08 * h_pbl`) coupled with **EDMF-M mass-flux updraft transport**, deep-cloud `Km` cap, Beljaars (2004) Turbulent Orographic Form Drag (TOFD), and subgrid Orographic Gravity-Wave Drag (OGWD).
3. **Surface & 4-Layer Soil/Snow (`src/physics/surface/surface_column.hpp`, `src/io/real_case_io.cpp`):**
   - Fractional water / sea-ice / land tiling with COARE 3.5 marine roughness caps, Zilitinkevich thermal roughness (`z0h`), and a 5×5 fully implicit coupled `[T_skin, T_soil(0..3)]` + 1-layer snowpack solver with USDA 12-class soil properties.
   - ECMWF IFS operational long-tail stable-BL MOST limits (`zeta_max = 1.3`, mesoscale subgrid gustiness floor `1.2 m/s`) prevent calm-wind turbulent collapse and screen-level `T2m` over-coupling while preserving full nocturnal surface inversions.
   - Cold-start single-level frozen `t_soil` detection in `real_case_io.cpp` equilibrates lagged coarse topsoil with `t_skin` and applies physical deep zero-curtain damping (`0.25–1.5 m`) without touching warm-start restarts or warm-season profiles.
4. **Broadband Correlated-$k$ Radiation (`src/physics/radiation/radiation_column.hpp`):**
   - 4×2-term SW Delta-Eddington + 5×2-term LW two-stream solver calibrated to McClatchey `SAW/MLW/MLS` clear-sky `LW_dn` within `±0.3 W/m²` and `OLR` within `±2.5 W/m²`, including exact seasonal axial tilt (`23.44°`) and subgrid terrain slope/sky-view modulation.
   - `C^0`-continuous Chaboureau–Bechtold subgrid cloud PDF with strict near-surface anti-fog protection (`pf >= 0.965`, `z_agl < ~280 m`: `Cold SAW RH 50%→88% dLW = +2.1 W/m²`) and an aloft (`pf < 0.965`) low-TKE winter stratocumulus mixed-phase & mesoscale variance ramp that leaves active convective clouds (`TKE >= 0.25`) untouched.

---

## 3. Data Assimilation & Cycling Pipeline

All observation ingestion and 3D-Var / IAU operators run natively on GPU (`src/io/real_case_io.cpp`, `src/io/cloud_soil_da.hpp`, `src/dynamics/gale/gale_da.cpp`):

- **Monotone GPU RPCG Balanced 3D-Var (`--det-3dvar`):**
  - Gratton–Tshimanga Restricted Preconditioned Conjugate Gradients guarantees strict monotonic primal cost reduction (`J` drops `60–80%` in `4.8 s` on H100 across 1,200–2,100 obs; `11,403` obs on continental grids).
  - Exact adjoint verification: `<B^{1/2} x, y>` and `<K_bal B^{1/2} x, y>` match to `3.66e-17`.
  - Daley (1991) / WRFDA mesoscale-synoptic covariance balance (`syn_horiz_loc_m = 200 km`, `geo_balance_w = 0.25`, `bg_sigma_theta_k = 1.5 K`, `bg_sigma_uv_unb = 4.5 m/s`, `bg_sigma_ps_pi = 4e-4`) partitions upper-air wind innovations cleanly (`47%` unbalanced wind, `45%` thermal wind, `8%` barotropic `Psfc`), eliminating warm-restart upper-air pressure/temperature dome amplification.
  - **Buddy + Huber QC**, **exact coastal land/water mask isolation** (`max_water_leak = 0.0`), **open-BC Sturm–Liouville continuity projection** (true open-boundary face velocities, zero fake divergence on a `60 m/s` jet), and **Bloom–Hann IAU** guarded against GPU VRAM limits via `cudaMemGetInfo`.
- **Observations Ingested (`prep/fetch_obs.py`):**
  - Live **SWOB-ML**, **US-METAR/ASOS**, **NDBC buoys**, **radiosondes**, **AMDAR aircraft**, and **NWS Level-III Velocity Azimuth Display Wind Profiles (`NVW` / VWP)** strictly converted to **MSL** (`alt_m = alt_kft * 304.8`, skipping AGL-ambiguous rows).
- **Land, Cloud & Storm-Scale Initialization:**
  - **CaLDAS Screen-Level Soil DA (`--caldas-soil-da`):** Daytime/snow-free `(dT2m, dQ2m) -> (t_soil, q_soil)` feedback.
  - **HRRR-Style Cloud Analysis (`--cloud-analysis`):** METAR ceiling + GOES IR / MRMS cloud clearing & stratus building.
  - **Innovation-Gated Dual-Phase LH-IAU (`--lh-iau-radar`):** Latent-heating + wet-bulb cold-pool assimilation obeying exact First-Law enthalpy conservation (`dh_rel ~ 2e-7`) with single-sign lock and ICON-D2 clear-air drying.
  - **2D DCT-II Large-Scale Blend (`--ls-blend-alpha`):** Refreshes synoptic waves (`600–1200 km`) aloft from the single GDPS parent during warm cycles while preserving storm-scale structures and ensemble spread.

---

## 4. Automated Verification Gates

Every commit must pass zero-warning builds and full local verification prior to GPU runs:

- **`test_physics_invariants` (`73 PASSED, 0 FAILED`):** Exact mass/energy conservation, McClatchey `SAW/MLW/MLS` LW calibration, nocturnal clear/cloudy snow & bare-soil 12 h / 24 h columns, `C^0` continuity across cloud/albedo/CB2002 transitions (`|dSW_dn(q1=-2.2)| = 0.117 W/m²`), EDMF-M, OGWD, COARE 3.5 high-wind drag saturation, and P3 bimodal microphysics.
- **`test_real_case_io` (`100% PASS`):** `[13A-1..5]` 3D-Var adjoint (`3.66e-17`), 50 km cold-front RMSE (`Psfc -86.7%`, `850–500 hPa th' -63.3%`, `v -84.9%`), coastal zero-leakage, dense-cluster RPCG monotonicity; `[13B]` Dual-Phase LH-IAU; `[13C-1..4]` Open-BC `60 m/s` jet continuity projection (`div = 0.0`, `max|du| = 0.0`), Bloom–Hann IAU EOS drift (`2.6e-16`), snowy-coast soil coupling; `[13D-1..6]` 2D DCT-II blend, Buddy+Huber QC, CaLDAS, Cloud Analysis, innovation-gated LH-IAU, and box-averaged radar superobs.

---

## 5. Live NVIDIA H100 (SM90) Verification Scorecards (`30d8817`)

### 5.1 Great Lakes 2 km LES (`720 × 480 × 60`, `2026-12-18 18Z → 00Z`, `55 s / 6 h`)

| Lead | Variable (`n`) | HRRR 3 km (RMSE / Bias) | HRDPS 2.5 km (RMSE / Bias) | **ECHO 2 km (RMSE / Bias)** |
| :--- | :--- | :---: | :---: | :---: |
| **`f003` (21Z)** | `T2m` (`448`) | `1.070 / -0.149 K` | `0.821 / +0.117 K` | **`1.085 / -0.130 K`** |
| **`f003` (21Z)** | `Q2m` (`379`) | `0.331 / +0.108` | `0.316 / -0.024` | **`0.333 / +0.001`** |
| **`f003` (21Z)** | `U10m` (`405`) | `2.213 / +0.581` | `2.241 / +0.307` | **`2.108 / -0.191`** |
| **`f003` (21Z)** | `V10m` (`405`) | `1.645 / +0.059` | `2.266 / +1.306` | **`1.836 / -0.633`** |
| **`f003` (21Z)** | MRMS `FSS10(15)` / `FSS20(15)` / `FSS20(25)` / Shift | `0.304` / `0.371` / `0.079` / `(-52,+2) km` | — | **`0.336` / `0.393` / `0.208` / `(0,0) km`** |
| **`f006` (00Z)** | `T2m` (`445` full / `396` interior) | `1.501 / -0.198 K` (`1.49`) | `1.378 / -0.251 K` (`1.37`) | **`1.691 / -0.694 K`** (**`1.55`**) |
| **`f006` (00Z)** | `T2m` Water (`64`) / Bare Land (`146`) / Windy Land (`34`) | `1.33` / `1.66` / `1.28 K` | `1.29` / `1.25` / `1.11 K` | **`1.13` / `1.52` / `1.22 K`** |
| **`f006` (00Z)** | `Q2m` (`379`) | `0.349 / +0.118` | `0.297 / -0.057` | **`0.355 / -0.041`** |
| **`f006` (00Z)** | `U10m` / `V10m` (`406`) | `2.092` / `1.606` | `2.029` / `2.095` | **`2.101` / `1.694`** |
| **`f006` (00Z)** | MRMS `FSS20(15)` / Shift | `0.382` / `(0,-4) km` | — | **`0.390` / `(0,-2) km`** |

### 5.2 Southern Plains 2 km Severe Outbreak (`640 × 512 × 60`, `2026-12-05 21Z → 03Z`, `45 s / 6 h`)

- **3-Cycle Warm-Restart Stability:** `cyc1 (2030Z)` `max|u| = 59.75 m/s`, `cyc2 (2045Z)` `max|u| = 60.46 m/s`, `21Z–03Z` `max|u| = 62–66 m/s`, `helm = 8.0e-8`, `111–124 ms/step`.
- **Radar (Cycled 2-Cat P3 vs. HRRR 3 km):**
  - `f001`: `FSS20(15) = 0.523`, `FSS20(35) = 0.299`, `FSS40(35) = 0.509`, `FBI35 = 1.29` (HRRR `1.48`).
  - `f002`: `FSS20(15) = 0.591`, `FSS20(35) = 0.303`, `FSS40(35) = 0.556`, `FBI35 = 1.37` (HRRR `1.53`).
  - `f003`: **`FSS20(35) = 0.427` (beats HRRR `0.406`)**, `FSS40(35) = 0.561` (HRRR `0.566`), storm shift **`(+8, -6) km` (beats HRRR `(-14, 0) km`)**.
- **Surface METAR (`f003`, `n = 131–135`):** `T2m` **`1.207 K / +0.053 K`** (Cycled 2-Cat P3, `+36.0%` vs. GDPS `1.886 K`), `Q2m` **`0.866 g/kg`** (`+13.9%`), `U10m` **`1.616 m/s`** (`+19.2%`).

### 5.3 Continental North America 2 km (`3200 × 2560 × 60`, `491.5M` Cells)

- **Throughput on 1× H100 (80 GB):** `2.56 s/step` avg (`~48 min` for 18 h forecast) with full GPU RPCG 3D-Var on `11,403` observations and VRAM-guarded IAU allocation.
