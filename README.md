<p align="center">
  <img src="assets/echo-logo.svg" alt="ECHO — Explicit Convection & Hydrodynamics Optimizer" width="480">
</p>

GPU-native, convection-allowing numerical weather prediction (NWP) model and data assimilation system written from scratch in C++20 on [Kokkos](https://github.com/kokkos/kokkos) — zero external physics, linear-algebra, or ML dependencies in the prognostic core.

## Highlights

- **Dual Dynamical Cores (`dycore = "gale" | "rk3_hevi"`):**
  - **ECHO-GALE (default):** Semi-implicit non-hydrostatic finite-volume core (`dt = 60 s` at `2 km`, `dt = 30 s` at `1 km`, zero acoustic substeps) with AB2 semi-implicit gravity-wave phase accuracy, exact-adjoint 3D SLEVE Helmholtz (mixed-precision `BF16/FP32` Chebyshev + exact `FP64` defect correction, 22-step Lanczos bounds, 5/6-iter warm-start, `ext_r32` zero-copy aliasing), Colella–Sekora 4th-order extremum-preserving PPM FFSL (`CS08-PPM`) with `16×17` SRAM rings, 3M `(zi1, zi2)` `qcond_mask` tile-skipping (`1e-10` BF16 dust closure, warp-coalesced 17th-face guard, `k_min..k_max`-bounded vertical pass & register-fused P3 phase bits), `B6-Gated-BE` steep-terrain splitting, CUDA Graph capture, Davies LBCs, and ensemble-safe / global-MPI 2D DCT-II spectral nudging (`tau = 10800 s`).
  - **RK3-HEVI (baseline):** Fully compressible Wicker–Skamarock RK3 + WENO5-Z + HEVI with CUDA Graphs and optional `BFloat16` storage.
- **Column Physics (Shared Single-Source Device Headers):**
  - **Microphysics:** 1- or 2-category 2-moment and optional **3-moment P3 ice (`--p3-3mom-ice`)** with prognostic 6th-moment reflectivity (`zi1`/`zi2`) & riming-protected dynamic shape $\mu_i \in [0, 12]$ wired into convective/swath dBZ & hail diagnostics, Macklin rime density, smooth Blahak/Thompson wet-growth & melting-layer hail dielectric (synced with radar inverse), Cat-1 rimed-core `ni` protection & dense-graupel promotion (`d_mean >= 1.2 mm`), calibrated land/ocean Twomey CCN (`2.2e8` vs `1.0e8`), unified zero-stack buffer-free sedimentation sweep (`P3-1`), register-fused `out_phase_bits`, rain breakup (`d_th = 1.10 mm`) / melting shed-drop (`1.45 mm`), and opt-in **wildfire smoke (`--smoke-aod`, `--smoke-rad`, `--smoke-ccn`)** with wet scavenging, dry deposition, and bounded Twomey CCN activation (`<= 1.5e9 kg^-1`).
  - **PBL & Radiation:** MYNN-calibrated 1.5-order prognostic TKE + EDMF-M mass-flux PBL with tightened stable momentum tail (`fm_s = 1/(1 + 5.5 Ri)`), deep-cloud `Km` cap, compact mountain-only Beljaars (2004) TOFD + OGWD, **unified MYNN-EDMF/SHOC-lite subgrid scalar variance (`pbl_subgrid_sigma_s`)** feeding the $C^0$ Chaboureau–Bechtold cloud PDF (fog, marine stratocumulus, Arctic stratus, shallow cumulus with zero altitude/TKE cliff hacks), and RRTMG-calibrated 2-stream correlated-$k$ SW/LW radiation (McClatchey `SAW/MLW/MLS` `max|LW_dn err| = 0.30 W/m²`, clear-sky SW transmittance within `±1.6%` of RRTMG across `μ_0 = 0.20..0.80`, snow-age albedo parity) with calibrated wildfire smoke Delta-Eddington dimming & elevated-plume absorption.
  - **Surface (`--surface-v5`):** Revised MOST with decoupled stable-BL momentum (`zeta_m <= 2.8`) vs. short-tail heat (`zeta_h <= 1.3`) caps and consistent drag/`u*`, COARE 3.5 marine roughness, 4-layer implicit soil (cold/dry `k_soil` decoupling & bounded arid canopy ET), **2-layer prognostic snowpack** (`T_snow0/1`, aged winter cold-start defaults, `f_snow`-blended partial cover, liquid refreezing, snow-age albedo) coupled in an unconditionally stable `5×5–7×7` tridiagonal solve, **2-source vegetation/boreal canopy**, **FLake-lite 1D interactive lake model** (`T_ml`, `h_ml >= min(D, 4 m)`, `T_bot`, `h_ice = 0.10*ice_frac`, ocean `lake_depth = 0`), and **single-layer urban canopy** (`< 0.3 K` 96 h drift).
- **Data Assimilation & Ensembles:**
  - **Variational, Hybrid DA & Pre-Forecast Boost Period:** Monotone GPU Gratton–Tshimanga RPCG **Balanced 3D-Var** (`--det-3dvar`), **Hybrid 3D/4D-EnVar (`--hybrid-envar <beta>`)**, and optional **In-Process Causal Sub-Hourly FGAT Boost Period (`--boost-manifest`)** (zero restart I/O, zero extra VRAM, automatic post-boost QPF & `reset_hazard_swaths` handoff) with Daley/WRFDA covariance partitioning, PBL-isolated wind increments (`syn_vert_loc_wind_m = 1500 m`, increment-only Helmholtz projection), exact adjoints (`< 1e-12`), coastal mask isolation (`0.0` leakage), Buddy/Huber QC, and radar-safe Bloom–Hann IAU.
  - **Observations & Satellite Radiances:** Default-on **NOAA public MADIS NetCDF** (`metar`, `hfmetar`, `maritime`, `mesonet` with HRRR/GSI `T2m`/`Psfc`-only sensor QC, `acars` 3D aircraft, `raob` soundings), paginated **ECCC SWOB-ML** (`1,313+` CA stns), US-METAR/ASOS (`Psfc` included), NDBC buoys, **147 US WSR-88D NEXRAD VAD** sites, **GPS/GNSS-IPW**, **GOES-19 East + GOES-18 West Full-Disk AMVs** & **All-Sky GOES Full-Disk ABI radiances (6.2/6.9/7.3/10.3 µm)** (direct AWS S3 `ABI-L2-CMIPF`/`DMWF` East+West fusion, 12-col CSV preserving `quality` & `sat_zenith_deg`, cloudy-ABI `c_tskin` guard + Geer–Bauer symmetric error inflation), native GPU streaming RT/AD, and immediate atomic JSON-persisted **Online VarBC (`--varbc`, `--varbc-file/--varbc-in/--varbc-out`)**.
  - **Storm-Scale & Ensemble Cycling:** CaLDAS screen-level soil DA (with analytical clear-sky daytime `sw_dn` cold-start fallback & `t_veg` coupling), radar-mask-protected HRRR-style cloud analysis (gap-filled + 2-cell dilated MRMS & fused-radar union mask), 2-cat/3M two-sided gap-filled & vertically-interpolated radar nudging (`Ze`-conserving melting split) & CAPE-tapered Dual-Phase LH-IAU, **CMRA V3.1 4D multi-radar gridded DA** (`z_agl >= 400 m` wind floor, optional `--cmra-sup1-blend`), 2D DCT-II large-scale blending, GPU 3D/4D-LETKF & **Horizontal-$SO(2)$ Morphing LETKF (`--morphing-letkf`)** paired with Hybrid EnVar mean updates, SPPT/SKEB + **GPU SPP (`--enable-spp`)**, Ebert PMM QPF, 40 km NMEP swaths, Fair CRPS / Fortin Spread-Skill / BSS diagnostics, and optional strictly offline EMOS/quantile-mapping post-processing.
- **Real-Data Pipeline, I/O & Portability:** Single-parent ECCC GDPS/GEPS/RDPS (including multi-member GEPS LBCs and ECCC FireWork / GOES AOD+VIIRS FRP smoke) or NOAA RAP/HRRR drivers, cached multi-threaded KD-tree interpolation, ETOPO DEM + Natural Earth + EarthEnv 1 km land cover + lake depth + GLSEA/OSTIA SST, async Zstd/Deflate CF-1.10 NetCDF-4 with `--out-profile full|core` (`59` vs `21` vars), HRRR/UPP-compatible GRIB2 + `.idx` R2/S3 export, and portable OpenMP, CUDA, ROCm/HIP, SYCL, and GPU-aware MPI (`cuda-mpi`) backends.

## Speed

Measured on a **single 80 GB NVIDIA H100 (SM90)** with full physics (`dt = 60 s`, 4th-order `CS08-PPM` FFSL, Zstd NetCDF-4):

| Domain | Grid (Cells) | Speed | Real-Time Factor | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Southern Plains 2 km** (`n_ens = 1`) | `640 × 512 × 60` (19.7M) | **`7.4 s/fh`** (`111–124 ms/step`) | **`486×` RT** | **`45 s`** for 6 h (`4.8 s` GPU RPCG 3D-Var on 2,074 obs) |
| **Great Lakes 2 km** (`n_ens = 1`) | `720 × 480 × 60` (20.7M) | **`9.1 s/fh`** (`145 ms/step`) | **`396×` RT** | **`55 s`** for 6 h (`4.8 s` GPU RPCG 3D-Var + CaLDAS + Cloud DA) |
| **Continental NA 2 km — v4 Baseline** | `3200 × 2560 × 60` (491.5M) | **`2.56 s/step`** (`192 MCUPS`) | **`23.4×` RT** | `48 min` / 18 h with full GPU RPCG 3D-Var on 11,403 obs |
| **Continental NA 2 km — v5.2.3 Production 3M P3 + Surface v5 + 3h FGAT Boost (`31130211`)** | `3200 × 2560 × 60` (491.5M) | **`2.55 s/step`** (`192.5 MCUPS`) | **`23.5×` RT** | **`57m 35s` total** for **21 h NWP** (4-leg 3h FGAT Boost w/ `398,168` obs in `57.2 s` GPU DA + `45m 57s` 18 h forecast), `73.76 GiB` VRAM (`cuda-lean` BF16), **0 NaNs, 0 spikes > 4.5 s** (`1.95×` faster than v5.1 `4.99 s/step`; synthetic dry microbenchmark `1.70 s/step` FP32 / `1.82 s/step` BF16 on `bb58cde`) |

## 72 h Continental 2 m Temperature (2 km North America)

https://github.com/user-attachments/assets/344ff4c4-4ebd-42d2-a7ff-cb8ace45b020

## Benchmarks & Validation

![ECHO 2 km Validation](assets/benchmarks/echo_validation.png)

### Regime 1 · Great Lakes 2 km Lake-Effect Snow (`2026-12-18 18Z → 00Z`, ECHO 2 km vs. NOAA HRRR 3 km & ECCC HRDPS 2.5 km)

Blind verification against **379–448 live SWOB-ML, US-METAR, and NDBC buoy stations** and **Observed MRMS** on `720 × 480 × 60` (initialized solely from GDPS 15 km + live obs/MRMS):

| Metric (`+03 h / 21Z`) | NOAA HRRR 3 km | ECCC HRDPS 2.5 km | **ECHO 2 km** |
| :--- | :---: | :---: | :---: |
| **2 m Temp RMSE / Bias (K) ↓** (`n = 448`) | `1.070 / -0.149` | `0.821 / +0.117` | **`1.085 / -0.130`** *(beats HRRR bias)* |
| **2 m Moisture RMSE / Bias (g/kg) ↓** (`n = 379`) | `0.331 / +0.108` | `0.316 / -0.024` | **`0.333 / +0.001`** *(best bias)* |
| **10 m Zonal Wind `U10m` RMSE / Bias (m/s) ↓** (`n = 405`) | `2.213 / +0.581` | `2.241 / +0.307` | **`2.108 / -0.191`** *(beats both)* |
| **10 m Meridional Wind `V10m` RMSE (m/s) ↓** (`n = 405`) | `1.645` | `2.266` | **`1.836`** *(beats HRDPS)* |
| **MRMS `FSS 20 km` (`≥15` / `≥25 dBZ`) ↑** | `0.371 / 0.079` | — | **`0.393 / 0.208`** *(2.6× HRRR at `≥25 dBZ`)* |
| **MRMS Band Phase Shift `(dx, dy)` ↓** | `(-52, +2) km` | — | **`(0, 0) km`** |

| Metric (`+06 h / 00Z Night`) | NOAA HRRR 3 km | ECCC HRDPS 2.5 km | **ECHO 2 km** |
| :--- | :---: | :---: | :---: |
| **2 m Temp RMSE (K) ↓ — All / Water / Bare Land / Windy Land** | `1.49 / 1.33 / 1.66 / 1.28` | `1.37 / 1.29 / 1.25 / 1.11` | **`1.55 / 1.13 / 1.52 / 1.22`** *(beats both on Water, beats HRRR on Bare & Windy Land)* |
| **2 m Moisture RMSE / Bias (g/kg) ↓** (`n = 379`) | `0.349 / +0.118` | `0.297 / -0.057` | **`0.355 / -0.041`** *(best bias)* |
| **10 m Wind `U10m` / `V10m` RMSE (m/s) ↓** (`n = 406`) | `2.092 / 1.606` | `2.029 / 2.095` | **`2.101 / 1.694`** *(beats HRDPS `V10m` by `0.40 m/s`)* |
| **MRMS `FSS 20 km (≥15 dBZ)` / Phase Shift** | `0.382 / (0, -4) km` | — | **`0.390 / (0, -2) km`** *(beats HRRR)* |

### Regime 2 · Southern Plains 2 km Severe Outbreak (`2026-12-05 21Z → 03Z`, Cycled 2-Cat P3 vs. NOAA HRRR 3 km)

Verified against **131–135 live METAR/ASOS stations (`+03 h / 00Z`)** and **Observed MRMS** on `640 × 512 × 60` (3-cycle 15-min warm-restart RPCG 3D-Var + Dual-Phase LH-IAU + 2D DCT-II blend):

| Metric (`+03 h / 00Z`) | GDPS 15 km (LBC) | NOAA HRRR 3 km | **ECHO 2 km** |
| :--- | :---: | :---: | :---: |
| **MRMS `FSS 20 km` / `40 km` (`≥35 dBZ`) ↑** | — | `0.406 / 0.566` | **`0.427 / 0.561`** *(beats HRRR `FSS20`)* |
| **MRMS Storm Phase Shift `(dx, dy)` ↓** | — | `(-14, 0) km` | **`(+8, -6) km`** *(10 km error, beats HRRR)* |
| **2 m Temp RMSE / Bias (K) ↓** (`n = 135`) | `1.886 / -0.08` | — | **`1.207 / +0.053`** *(`+36.0%` vs. GDPS)* |
| **2 m Moisture RMSE (g/kg) ↓** (`n = 135`) | `1.006` | — | **`0.866`** *(`+13.9%` vs. GDPS)* |
| **10 m Zonal Wind `U10m` RMSE (m/s) ↓** (`n = 131`) | `2.000` | — | **`1.616`** *(`+19.2%` vs. GDPS)* |
| **Peak Updraft `max w` / `UH 2–5 km` / Hail** | — | — | **`26.4 m/s` / `895 m²/s²` / `33.2 mm`** |

### Regime 3 · Continental North America 2 km (`3200 × 2560 × 60`, `2026-12-05`, Pure ECCC GDPS 15 km + 3h FGAT Boost vs. Operational NOAA HRRR `t03z`)

Blind CONUS verification across **`4,240,430` common 2 km radar/QPE cells** and **`1,630–3,348` METAR/SWOB/buoy stations** (Run 2 `31130211`/`31130212`: 4-leg hourly sub-hourly-FGAT Boost `00Z → 03Z` with `398,168` assimilated obs + 18 h free forecast `03Z → 21Z`, `57m 35s` total on 1× H100):

| Metric (Valid UTC) | NOAA HRRR `t03z` (3 km) | **ECHO v5.2.3 3h-Boost (2 km)** | Outcome |
| :--- | :---: | :---: | :--- |
| **CONUS Radar `≥35 dBZ` `FSS40` (`f003 / f009 / f012 / f015 / f018`) ↑** | `0.180 / 0.120 / 0.069 / 0.208 / 0.094` | **`0.225 / 0.257 / 0.115 / 0.211 / 0.127`** | **ECHO wins 5 of 6 leads (`2.14×` HRRR at `f009`)** |
| **CONUS Radar `≥15 dBZ` `FSS20` (`f009 / f012 / f015 / f018`) ↑** | `0.559 / 0.530 / 0.513 / 0.403` | **`0.591 / 0.559 / 0.547 / 0.438`** | **ECHO wins all 4 leads `f009–f018`** |
| **CONUS Radar `≥35 dBZ` `FBI35` (`f003–f018` range, 1.0 ideal)** | `2.36–8.12` | **`1.18–4.92`** | **ECHO less biased on all 6 leads** |
| **CONUS `12–18 h` (`15–21Z`) QPF `FSS20` (`1 / 5 / 10 mm`) ↑** | `0.622 / 0.551 / 0.357` | **`0.645 / 0.566 / 0.359`** | **ECHO sweeps afternoon severe QPF** |
| **CONUS `T2m` RMSE (`f003 / f006 / f009`, `06Z–12Z` morning) ↓** | `1.292 / 1.477 / 1.594 K` | **`1.374 / 1.572 / 1.608 K`** | **Within `0.014 K` of HRRR at `f009` (`-0.28 K` vs cold-start)** |
| **CONUS `U10m` / `V10m` RMSE (`f012`, `n = 1,653`) ↓** | `1.551 / 1.590 m/s` | **`1.464 / 1.560 m/s`** | **ECHO sweeps `U10m/V10m/WSPD10m` at `f012` & wins `U10m/V10m` at `f018`** |

## Quick Start

### Build & Test

CMake presets in `CMakePresets.json`: `apple-openmp`, `cuda-release`, `cuda-lean` (BF16 hydrometeor/aux storage for `1g.10gb` MIG & single-GPU continental), `cuda-mpi` (GPU-aware MPI + BF16), `rocm-release`, `apple-metal-sycl`, `serial-debug`.

```bash
# Build & run full 20-target CTest suite (FP32 storage)
cmake --preset apple-openmp
cmake --build --preset apple-openmp -j
ctest --preset apple-openmp --output-on-failure

# Optional OpenMP BF16 shift-left build (mirrors cuda-lean storage precision)
cmake -B build/apple-openmp-bf16 -DCMAKE_BUILD_TYPE=Release -DECHO_BACKEND=OPENMP -DECHO_USE_BF16_STORAGE=ON
cmake --build build/apple-openmp-bf16 -j
ctest --test-dir build/apple-openmp-bf16 --output-on-failure

# Offline Python pipeline unit tests (37/37 tests, zero network required)
python3 -m unittest discover -s tests -p "test_*.py" -v

# Smoke test & domain config validation
./build/apple-openmp/echo smoke
./build/apple-openmp/echo config-check --config configs/hrrr_hrdps_2km.toml
./build/apple-openmp/echo config-check --config configs/regional_1km.toml
./build/apple-openmp/echo config-check --config configs/southern_ontario_2km_mig.toml
```

### Automated Verification Suite (v5.2 Continental Skill, Boost Period & H100-Perf Overhaul — Local Quad-Gate Verified)

All suites pass with **zero compiler warnings** under both `ECHO_USE_BF16_STORAGE=OFF` and `ON` (including **32/32** strict `-DECHO_FORCE_GPU_LAYOUT=1 -Wall -Wextra -Wpedantic -Werror` checks across all 16 modified/affected C++ TUs; live H100 re-evaluation of the v5.2 overhaul is the next step once authorized while pre-overhaul live H100 `bb58cde`/`a09bda9` baselines remain above):

- **CTest (`ECHO_CHECK_NAN=1`):** **20/20 PASS** on both `BF16=OFF` and `BF16=ON` (`unit_core`, `unit_config`, `unit_physics_invariants`, `unit_surface_v5`, `unit_v5_integration`, plus 15 dynamics, DA, hazard, parity, and E2E benchmarks).
- **`test_physics_invariants`:** **86/86 PASS** (exact conservation, McClatchey `SAW/MLW/MLS` LW calibration, v5.2 RRTMG-calibrated 4-band SW transmittance within `±1.6%` across `μ_0 = 0.20..0.80`, snow-age albedo parity, W3.2 unified subgrid variance across 4 cloud regimes, W3.3B smoke Delta-Eddington optics, decoupled stable-BL `psi_m/psi_h`, drag consistency & nocturnal LLJ Ekman backing, EDMF-M, OGWD, COARE 3.5, P3 microphysics).
- **`test_surface_v5`:** **16/16 PASS** (aged cold-start 2-layer snowpack & zero partial-cover cliff `max|dT|=0.07 K`, melt/refreeze conservation, cold/dry `k_soil` decoupling & bounded arid canopy ET, 2-source boreal canopy, FLake-lite `h_ice/h_ml` init & ocean preservation, urban canopy UHI, `< 0.3 K` 96 h drift, decoupled stable-BL multi-tile drag consistency).
- **`test_v5_integration`:** **30/30 PASS** (3M P3 + wildfire smoke + W3.1/W3.2/W3.4 + SPP + W2.4 spectral nudging + Hybrid EnVar/IPW/ABI+VarBC + cross-module 2-cat 2M/3M wet-hail dielectric round-trip `<= 0.5 dBZ` + atomic VarBC JSON persistence + register-fused `step_p3_column` `out_phase_bits -> gale_3d` `col_flags/qcond_tile_mask_` mapping + `reset_hazard_swaths` + exact restart round-trip + IO-3 `core`/`full` + 0-ULP default-off bit-identity & 0 extra VRAM).
- **`test_real_case_io` (`[16A–16E]`):** **ALL PASS** on both `BF16=OFF` & `ON` (cloudy-ABI guard `|dT2m|=0.12 K, |dPWAT|=0.00 mm`, 0 radar Swiss-cheese holes & continuous vertical seeding, CaLDAS `18Z` daytime fallback / `00Z` night gate, 12-col CSV `quality/sat_zenith_deg`, FGAT + `--boost-manifest` clock handoff).
- **`bench_gale_3d` (`ECHO_CHECK_NAN=1`):** **20/20 Parts ALL PASS** across `BF16=OFF`, `BF16=ON`, and `GPU_LAYOUT=1 + BF16=ON` (incl. 5 km Rockies `kappa = 2.91`, S6-1..S6-4 / P3-1..P3-2 / RAD-1 zero-skill-loss H100 optimizations, Part 15e `1e-10` BF16 dust regression `m11=0, wat_drift=5.5e-9`, 130-step open-rim Continental torture test past Step 121, W2.4 ensemble-safe & global-MPI DCT-II nudging, W4.3 `1.0 km` `dt = 30 s` steep+moist gate).
- **`bench_gale_parity`, `bench_advanced` & `bench_supercell`:** **3/3 PASS** across all 3 builds, **34/34 PASS** (v5.2 Twomey `2.20×` Nc & `44.0 W/m²` equal-albedo SW dimming), and **`19.17 / 19.09 mm` 3M hail** (`>= 18 mm` gate).
- **Python Offline Suite:** **37/37 PASS** (`test_python_v5.py`, `test_gridded_da_ingest.py`, `test_obs_and_cycling.py`, `test_verify_suite.py`, incl. v5.2 historical mesonet gate, OKM °F→°C, 12-col obs CSV + `Psfc`, ocean `lake_depth=0`, `urban_frac` stamp, cold `q_soil` desert preservation, and `--boost-manifest` CLI).

### Real-Case Prep, v5 CLI & Forecast

```bash
pip install -r prep/requirements.txt
python3 prep/echo_prep.py --domain hrrr_hrdps_mini --synthetic --hours 6 --out-dir /tmp/echo_case

# Deterministic or ensemble run with ECHO v5 physics, DA & I/O options
./build/apple-openmp/echo run \
  --init /tmp/echo_case/echo_init.nc \
  --lbc /tmp/echo_case/echo_lbc.nc \
  --hours 6 --surface-v5 --p3-3mom-ice \
  --smoke-aod --smoke-rad --smoke-ccn \
  --spec-nudge-tau 10800 --out-profile core
```

Key ECHO v5 `echo run` CLI flags (all optional toggles default to zero-cost / 0-ULP bit-exact off):

| Category | Flags |
| :--- | :--- |
| **Microphysics & Smoke** | `--p3-2cat-ice`, `--p3-3mom-ice`, `--smoke-aod` (alias `--smoke-tracer`), `--smoke-rad`, `--smoke-ccn` |
| **Surface & Ensembles** | `--surface-v5`, `--enable-spp` / `--no-spp`, `--spec-nudge-tau <S>`, `--spec-nudge-per-member` |
| **Data Assimilation** | `--det-3dvar`, `--hybrid-envar <beta>`, `--boost-manifest <json>`, `--varbc` / `--no-varbc`, `--varbc-file/--varbc-in/--varbc-out <path>`, `--morphing-letkf` / `--no-morphing-letkf`, `--cmra-sup1-blend`, `--caldas-soil-da`, `--cloud-analysis`, `--lh-iau-radar`, `--gridded-da` |
| **I/O & Compression** | `--out-profile full\|core`, `--members-mode all\|radar\|none`, `--compress deflate\|zstd\|none`, `--io-sync-interval <N>` |

For CUDA workstations or Colab:

```bash
bash scripts/build_and_bench_cuda.sh cuda-release   # FP32 storage
bash scripts/build_and_bench_cuda.sh cuda-lean      # BF16 storage (MIG / lean continental)
```

## Layout

| Path | Description |
| :--- | :--- |
| `src/core/` | Grid, LCC projection, SLEVE metrics, hydrostatic reference, state (`StorageReal` BF16/FP32), surface state, TOML config, MPI halos |
| `src/dynamics/` | ECHO-GALE (`gale/`: 3D FFSL, Helmholtz, Morphing LETKF/Gridded DA, hazards, MPI) and RK3-HEVI (`dycore.*`, `weno.hpp`) |
| `src/physics/` | Shared column P3 microphysics (1/2-cat, 2/3-moment, smoke scavenging/CCN), EDMF-M + SHOC-lite PBL + compact OGWD, v5 surface/snow/canopy/FLake/urban, and correlated-$k$ SW/LW + smoke radiation |
| `src/ensemble/` | GPU 3D/4D-LETKF, stochastic physics (SPPT/SKEB/SPP), and forecast/swath diagnostics |
| `src/io/` | CF-1.10 NetCDF-4 (`full`/`core` profiles), GPU RPCG 3D-Var & Hybrid 3D/4D-EnVar, streaming GOES ABI RT/AD + VarBC (`abi_radiance_op.hpp`), CaLDAS/Cloud DA, LH-IAU, Ebert PMM / NMEP / CRPS (`ensemble_products.hpp`), LBC streaming, warm restarts |
| `configs/` | 7 domain `.toml` presets (`hrrr_hrdps_2km`, `great_lakes_2km`, `southern_plains_2km`, `regional_1km`, `southern_ontario_2km_mig`, `north_america_6km`, `north_america_pulse`) |
| `prep/` | Drivers & GEPS/FireWork smoke (`fetch_drivers.py`), obs/IPW/AMV/Mesonets/ABI (`fetch_obs.py`), static geo/urban/forest/lake depth (`static_geo.py`), CMRA radar ingest, cycling, offline EMOS (`calibrate_emos.py`), GRIB2+`.idx` R2/S3 export (`export_grib2.py`), verification, and plotting |
| `tests/` | 20 CTest targets (5 unit suites incl. 86 physics invariants, 16 surface v5, 30 v5 E2E integration; 15 dynamics/DA/parity benchmarks incl. 20-part `bench_gale_3d`) + 37 offline Python tests |
| `scripts/` | CUDA build/benchmark script and Colab notebook |

## License

[MIT](LICENSE)
