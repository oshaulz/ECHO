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
  - **PBL & Radiation:** MYNN-calibrated 1.5-order prognostic TKE + EDMF-M mass-flux PBL with tightened stable momentum tail (`fm_s = 1/(1 + 5.5 Ri)`), quadratic convective-$Ri$ capping-inversion damping & Patankar harmonic unstable $K_h$ (`pbl_column.hpp`, preserving 0-ULP nocturnal SBL), deep-cloud `Km` cap, compact mountain-only Beljaars (2004) TOFD + OGWD, **unified MYNN-EDMF/SHOC-lite subgrid scalar variance (`pbl_subgrid_sigma_s`)** feeding the $C^0$ Chaboureau–Bechtold cloud PDF (fog, marine stratocumulus, Arctic stratus, shallow cumulus with zero altitude/TKE cliff hacks), and RRTMG-calibrated 2-stream correlated-$k$ SW/LW radiation (McClatchey `SAW/MLW/MLS` `max|LW_dn err| = 0.30 W/m²`, clear-sky SW transmittance within `±1.6%` of RRTMG across `μ_0 = 0.20..0.80`, Spencer/WMO solar ephemeris & Earth–Sun eccentricity, live `snow_age_days()` albedo parity across CGrid & GALE RAD-2) with calibrated wildfire smoke Delta-Eddington dimming & elevated-plume absorption.
  - **Surface (`--surface-v5`):** Revised MOST with decoupled stable-BL momentum (`zeta_m <= 2.8`) vs. short-tail heat (`zeta_h <= 1.3`) caps, 2nd-order $C^\infty$ daytime flux limiter & downward-only daytime crust resistance `r_skin_day` (0-ULP nocturnal/fog parity), consistent drag/`u*`, COARE 3.5 marine roughness, 4-layer implicit soil (cold/dry `k_soil` decoupling & bounded arid canopy ET), **2-layer prognostic snowpack** (`T_snow0/1`, aged winter cold-start defaults, `f_snow`-blended partial cover, liquid refreezing, snow-age albedo) coupled in an unconditionally stable `5×5–7×7` tridiagonal solve, **2-source vegetation/boreal canopy**, **FLake-lite 1D interactive lake model** (`T_ml`, `h_ml >= min(D, 4 m)`, `T_bot`, `h_ice = 0.10*ice_frac`, ocean `lake_depth = 0`), and **single-layer urban canopy** (`< 0.3 K` 96 h drift), plus optional **W5.3 direct 1 km IMS/SNODAS snow, SMAP soil & GLSEA/OSTIA lake surface analysis** in `echo_prep.py` & `echo_init.nc`.
- **Data Assimilation & Ensembles:**
  - **Variational, Dual-Res Hybrid DA & Pre-Forecast Boost Period (Wave 5 `W5.1–W5.5`):** Monotone GPU Gratton–Tshimanga RPCG **Balanced 3D-Var** (`--det-3dvar`), **Hybrid 3D/4D-EnVar (`--hybrid-envar <beta>`)**, **W5.2 Dual-Resolution `10–12 km → 2 km` Hybrid EnVar (`--dual-res-envar`, `2.57 GiB` @ 12 km / `3.69 GiB` @ 10 km BF16 for 24-mem NA on a single GPU, `0 B` when off)**, and optional **In-Process Causal Sub-Hourly FGAT Boost Period (`--boost-manifest`)** (zero restart I/O, zero extra VRAM, automatic post-boost QPF & `reset_hazard_swaths` handoff) with Daley/WRFDA covariance partitioning, **W5.4 terrain-difference (`--var-topo-scale`) & coastline-blocked 3D-Var `B` (`0.0` coastal leak, `99.99%` 1 km cliff suppression)**, **W5.5 2-outer-loop nonlinear re-linearization (`--var-outer-loops`) & smooth ECMWF-style Huber VarQC (`--varqc-huber-c`)**, PBL-isolated wind increments (`syn_vert_loc_wind_m = 1500 m`, increment-only Helmholtz projection), exact adjoints (`< 1e-12`), and radar-safe Bloom–Hann IAU.
  - **Observations & Satellite Radiances:** Default-on **NOAA public MADIS NetCDF** (`metar`, `hfmetar`, `maritime`, `mesonet` with HRRR/GSI `T2m`/`Psfc`-only sensor QC, `acars` 3D aircraft, `raob` soundings), paginated **ECCC SWOB-ML** (`1,313+` CA stns), US-METAR/ASOS (`Psfc` included), NDBC buoys, **147 US WSR-88D NEXRAD VAD** sites, **GPS/GNSS-IPW**, **W5.1 GPU-native GNSS Radio Occultation (`GPSRO`, COSMIC-2/NESDIS Healy–Thépaut Abel operator)**, **W5.1 6-ch All-Sky Microwave Sounder/Imager (`MW_TB`, ATMS/MHS/GMI FASTEM-lite + Geer–Bauer obs error)**, **GOES-19 East + GOES-18 West Full-Disk AMVs** & **All-Sky Cloudy GOES Full-Disk ABI radiances (6.2/6.9/7.3/10.3 µm)** (direct AWS S3 `ABI-L2-CMIPF`/`DMWF` East+West fusion, 12-col CSV, cloudy-ABI `c_tskin` guard + Geer–Bauer symmetric error inflation + rain/cloud-top scattering), native GPU streaming RT/AD (`0 B` per-level stack arrays), and immediate atomic JSON-persisted **Online VarBC (`--varbc`, `--varbc-file/--varbc-in/--varbc-out`)**.
  - **Storm-Scale & Ensemble Cycling:** CaLDAS screen-level soil DA (with analytical clear-sky daytime `sw_dn` cold-start fallback & `t_veg` coupling), radar-mask-protected **GSD Cloud Analysis** (based on NOAA/GSD's HRRR cloud analysis; gap-filled + 2-cell dilated MRMS & fused-radar union mask, `0 B` extra 3D VRAM), 2-cat/3M two-sided gap-filled & vertically-interpolated radar nudging (`Ze`-conserving melting split) & CAPE-tapered Dual-Phase LH-IAU, **CMRA V3.1 4D multi-radar gridded DA** (`z_agl >= 400 m` wind floor, optional `--cmra-sup1-blend`), 2D DCT-II large-scale blending, GPU 3D/4D-LETKF & **Horizontal-$SO(2)$ Morphing LETKF (`--morphing-letkf`)** paired with Hybrid EnVar mean updates, SPPT/SKEB + **GPU SPP (`--enable-spp`)**, Ebert PMM QPF, 40 km NMEP swaths, Fair CRPS / Fortin Spread-Skill / BSS diagnostics, and optional strictly offline EMOS/quantile-mapping post-processing.
- **Real-Data Pipeline, I/O & Portability:** Single-parent ECCC GDPS/GEPS/RDPS (including multi-member GEPS LBCs and ECCC FireWork / GOES AOD+VIIRS FRP smoke) or NOAA RAP/HRRR drivers, cached multi-threaded KD-tree interpolation, ETOPO DEM + Natural Earth + EarthEnv 1 km land cover + lake depth + GLSEA/OSTIA SST, async Zstd/Deflate CF-1.10 NetCDF-4 with `--out-profile full|core` (`59` vs `21` vars), HRRR/UPP-compatible GRIB2 + `.idx` R2/S3 export, and portable OpenMP, CUDA, ROCm/HIP, SYCL, and GPU-aware MPI (`cuda-mpi`) backends.

## Speed

Single-GPU production benchmarks with full physics (`dt = 60 s`, 4th-order `CS08-PPM` FFSL, compressed NetCDF-4):

| Domain | Grid (Cells) | Speed | Real-Time Factor | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Southern Plains 2 km** (`n_ens = 1`) | `640 × 512 × 60` (19.7M) | **`7.4 s/fh`** (`111–124 ms/step`) | **`486×` RT** | **`45 s`** for 6 h (`4.8 s` GPU RPCG 3D-Var on 2,074 obs) |
| **Great Lakes 2 km** (`n_ens = 1`) | `720 × 480 × 60` (20.7M) | **`9.1 s/fh`** (`145 ms/step`) | **`396×` RT** | **`55 s`** for 6 h (`4.8 s` GPU RPCG 3D-Var + CaLDAS + GSD Cloud Analysis) |
| **Continental NA 2 km — ECHO v5.3 Full Wave 5 + 3M P3 + Surface v5 + 3h FGAT Boost** *(NVIDIA RTX Pro A6000)* | `3200 × 2560 × 60` (491.5M) | **`3.13 s/step`** (`157.1 MCUPS`) | **`19.2×` RT** | **`77.0 min` total** for **21 h NWP** on a single **RTX Pro A6000** (4-leg 3h FGAT Boost w/ `800,165` raw / `211,289` assimilated obs, 24-mem Dual-Res Hybrid EnVar `2.57 GiB`, 2 nonlinear outer loops, Huber VarQC + `56m 19s` 18 h forecast), **`76.49 GiB`** peak VRAM (`cuda-lean` BF16), **0 NaNs**, `helm = 1.2e-4` |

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

### Regime 3 · Continental North America 2 km (`3200 × 2560 × 60`, `2026-12-05`, Pure ECCC GDPS 15 km + ECHO v5.3 Wave 5 3h FGAT Boost vs. Operational NOAA HRRR `t03z`)

Blind CONUS verification across **`4,251,747` common 2 km radar/QPE cells** and **`3,216–3,875` live METAR/SWOB/buoy stations** (4-leg hourly sub-hourly-FGAT Boost `00Z → 03Z` with `800,165` raw / `211,289` assimilated obs incl. COSMIC-2 GPS-RO, all-sky GOES E+W ABI, 24-mem Dual-Res Hybrid EnVar, W5.3 1 km IMS/SNODAS & 1.3 km GLSEA/OSTIA surface analysis, W5.4 terrain/coast `B`, W5.5 2 outer loops + Huber VarQC, and 18 h free forecast `03Z → 21Z` in **`77.0 min` total / `76.49 GiB` peak VRAM on a single NVIDIA RTX Pro A6000**):

| Metric (Valid UTC) | NOAA HRRR `t03z` (3 km) | **ECHO v5.3 Wave 5 Boost (2 km)** | Outcome |
| :--- | :---: | :---: | :--- |
| **CONUS Radar `≥35 dBZ` `FSS40` (`f003 / f009 / f012 / f015 / f018`) ↑** | `0.177 / 0.166 / 0.169 / 0.233 / 0.092` | **`0.203 / 0.204 / 0.236 / 0.371 / 0.172`** | **ECHO wins 5 of 6 leads (`+59%` at `f015`, `1.87×` HRRR at `f018`)** |
| **CONUS Radar `≥15 dBZ` `FSS20` (`f009 / f012 / f015 / f018`) ↑** | `0.699 / 0.694 / 0.631 / 0.500` | **`0.725 / 0.744 / 0.718 / 0.540`** | **ECHO sweeps all 4 leads `f009–f018` (`+0.087` at `f015`)** |
| **CONUS Radar `≥35 dBZ` `FBI35` (`f003–f018` range, 1.0 ideal)** | `1.28–2.67` | **`0.49–1.81`** | **ECHO less over-forecast biased on all 6 leads** |
| **CONUS QPF `1 mm` `FSS20` (`06–12 h / 12–18 h / 00–18 h`) ↑** | `0.719 / 0.581 / 0.757` | **`0.725 / 0.614 / 0.759`** | **ECHO wins 3 of 4 windows + `12–18 h 5 mm` (`0.504 vs 0.499`), `00–18 h 5 mm` FBI `1.03`** |
| **Blind `U10m` RMSE (`f003 / f006 / f009 / f012 / f015 / f018`, `n ≈ 3,770`) ↓** | `1.614 / 1.578 / 1.609 / 1.641 / 1.848 / 1.847 m/s` | **`1.599 / 1.516 / 1.570 / 1.555 / 1.763 / 1.766 m/s`** | **ECHO sweeps all 6 of 6 leads (`-0.014` to `-0.085 m/s`)** |
| **Blind `V10m` RMSE (`f003 / f006 / f009 / f012 / f015`, `n ≈ 3,770`) ↓** | `1.741 / 1.764 / 1.757 / 1.838 / 1.965 m/s` | **`1.706 / 1.629 / 1.602 / 1.651 / 1.870 m/s`** | **ECHO wins 5 of 6 leads (`11/12` wind components, up to `-0.187 m/s`)** |
| **Blind `Q2m` RMSE (`f006 / f009 / f018`, `n ≈ 3,280`) ↓** | `0.767 / 0.808 / 1.047 g/kg` | **`0.756 / 0.748 / 1.046 g/kg`** | **ECHO wins 3 of 6 leads (`-0.060 g/kg` at `f009`)** |
| **Blind `T2m` RMSE (`f009 / 12Z`, `n = 3,789`: all / bare land / water) ↓** | `1.688 / 1.69 / 1.37 K` | **`1.745 / 1.69 / 1.33 K`** | **Ties HRRR on bare land & beats HRRR over water (`f003`/`f009`)** |

## Quick Start

### Build & Test

CMake presets in `CMakePresets.json`: `apple-openmp`, `cuda-release`, `cuda-lean` (BF16 hydrometeor/aux storage for `1g.10gb` MIG & single-GPU continental), `cuda-mpi` (GPU-aware MPI + BF16), `rocm-release`, `apple-metal-sycl`, `serial-debug`.

```bash
# Build & run full 22-target CTest suite (FP32 storage)
cmake --preset apple-openmp
cmake --build --preset apple-openmp -j
ctest --preset apple-openmp --output-on-failure

# Optional OpenMP BF16 shift-left build (mirrors cuda-lean storage precision)
cmake -B build/apple-openmp-bf16 -DCMAKE_BUILD_TYPE=Release -DECHO_BACKEND=OPENMP -DECHO_USE_BF16_STORAGE=ON
cmake --build build/apple-openmp-bf16 -j
ctest --test-dir build/apple-openmp-bf16 --output-on-failure

# Offline Python pipeline unit tests (43/43 tests, zero network required)
python3 -m unittest discover -s tests -p "test_*.py" -v

# Smoke test & domain config validation
./build/apple-openmp/echo smoke
./build/apple-openmp/echo config-check --config configs/hrrr_hrdps_2km.toml
./build/apple-openmp/echo config-check --config configs/regional_1km.toml
./build/apple-openmp/echo config-check --config configs/southern_ontario_2km_mig.toml
```

### Automated Verification Suite (ECHO v5.3 Wave 5 Native GPU DA `W5.1–W5.5` — Live GPU Verified on RTX Pro A6000)

All suites pass with **zero compiler warnings** under both `ECHO_USE_BF16_STORAGE=OFF` and `ON` (including **100/100 live GPU CUDA `cuda-lean` sanity tests** on NVIDIA RTX Pro A6000 — `echo smoke`, `23/23` `test_satellite_ops`, `42/42` `test_dual_res_envar`, `35/35` `test_v5_integration` — plus **26/26** strict `-DECHO_FORCE_GPU_LAYOUT=1 -Wall -Wextra -Wpedantic -Werror` checks):

- **CTest (`ECHO_CHECK_NAN=1`):** **22/22 PASS** on both `BF16=OFF` and `BF16=ON` (`unit_core`, `unit_config`, `unit_physics_invariants`, `unit_surface_v5`, `unit_v5_integration`, `unit_satellite_ops`, `unit_dual_res_envar`, plus 15 dynamics, DA, hazard, parity, and E2E benchmarks).
- **`test_physics_invariants`:** **88/88 PASS** (incl. v5.3 Spencer/WMO solar ephemeris & eccentricity, convective-$Ri$ capping-inversion damping & Patankar harmonic $K_h$ sealing warm-ocean caps with 0-ULP nocturnal parity, McClatchey `SAW/MLW/MLS` LW, RRTMG 4-band SW transmittance, W3.2 subgrid variance, W3.3B smoke optics, decoupled stable-BL `psi_m/psi_h`, EDMF-M, OGWD, COARE 3.5, P3 microphysics).
- **`test_surface_v5`:** **19/19 PASS** (incl. v5.3 2nd-order $C^\infty$ daytime flux limiter, downward-only daytime crust resistance `r_skin_day` with 0-ULP night/fog parity, aged cold-start 2-layer snowpack, 2-source canopy, FLake-lite, urban UHI, `< 0.3 K` 96 h drift).
- **`test_satellite_ops` (W5.1):** **23/23 PASS** on live CUDA `cuda-lean` GPU & CPU (`BF16=OFF/ON`) (GPS-RO Healy–Thépaut Abel FD-TLM `1.98e-9`, adj `1.29e-15`; 6-ch FASTEM-lite/Geer–Bauer MW FD-TLM `2.68e-8`, adj `2.42e-15`; All-Sky Cloudy ABI w/ `qr` & ice cloud-top scattering FD-TLM `3.49e-10`, adj `2.33e-16`; 0 B stack arrays).
- **`test_dual_res_envar` (W5.2):** **42/42 PASS** on live CUDA `cuda-lean` GPU & CPU (`BF16=OFF/ON`) (`3.69–3.75 GiB` 10 km / `2.57–2.61 GiB` 12 km 24-mem BF16 budget, strict `0.0` coastal leak incl. isolated fine lake/island, `P`/`P^T`/`U_e_dual`/`packed5` adjoints `< 1.2e-14`, displaced cold-front 5-field RMSE wins `+32.3%..+73.5%`).
- **`test_v5_integration`:** **35/35 PASS** on both `BF16=OFF` and `BF16=ON` (incl. Part 8 cross-track E2E: W5.1 `GPSRO`+`MW_TB` CSV -> GPU 3D-Var 2-outer-loop convergence & `< 1e-12` adjoint, W5.2 `DualResEnVarOp::apply_B_ens_dual_packed5` inside `Balanced3DVar` `-52%` unobserved front wind RMSE win, W5.3 optional `echo_init.nc` snow/lake loading + fallback, and `snow_age_days()` CGrid/Gale3D RAD-2 parity).
- **`test_real_case_io` (`[16A–16E]` & `[17A–17D]`):** **ALL PASS** on both `BF16=OFF` & `ON` (W5.4 terrain/coastline 3D-Var `err_U_s=3.39e-17`, `0.0` coastal leak, `99.99%` 1 km cliff suppression; W5.5 2-outer-loop nonlinear ABI cost `52.79 → 3.09 → 0.77` & monotone smooth Huber VarQC; cloudy-ABI guard, radar seeding, CaLDAS, 12-col CSV, FGAT + boost manifest).
- **`bench_gale_3d`, `bench_gale_parity`, `bench_advanced` & `bench_supercell`:** **20/20 Parts PASS**, **3/3 PASS**, **34/34 PASS**, and **PASS** across `BF16=OFF` & `BF16=ON`.
- **Python Offline Suite:** **43/43 PASS** (`test_python_v5.py`, `test_gridded_da_ingest.py`, `test_obs_and_cycling.py`, `test_verify_suite.py`, incl. W5.3 `fetch_surface_analysis.py` IMS/SNODAS/SMAP/GLSEA/OSTIA regridding + W5.1 GPS-RO & ATMS/GMI fetchers).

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
| **Data Assimilation** | `--det-3dvar`, `--hybrid-envar <beta>`, `--dual-res-envar`, `--dual-res-beta <B>`, `--dual-res-stride <5\|6>`, `--dual-res-members <N>`, `--dual-res-geps <f>`, `--var-topo-scale <m>`, `--no-var-coast-block`, `--var-outer-loops <N>`, `--no-varqc-huber`, `--varqc-huber-c <c>`, `--boost-manifest <json>`, `--varbc` / `--no-varbc`, `--varbc-file/--varbc-in/--varbc-out <path>`, `--morphing-letkf` / `--no-morphing-letkf`, `--cmra-sup1-blend`, `--caldas-soil-da`, `--cloud-analysis`, `--lh-iau-radar`, `--gridded-da` |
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
| `src/io/` | CF-1.10 NetCDF-4 (`full`/`core` profiles), GPU RPCG 3D-Var (W5.4 terrain/coast `B`, W5.5 2-outer-loop + Huber VarQC) & Hybrid 3D/4D-EnVar, W5.2 Dual-Res EnVar (`dual_res_envar.hpp`), W5.1 streaming GPS-RO & 6-ch all-sky MW (`satellite_ops.hpp`) + all-sky cloudy GOES ABI RT/AD + VarBC (`abi_radiance_op.hpp`), CaLDAS/Cloud DA, LH-IAU, Ebert PMM / NMEP / CRPS (`ensemble_products.hpp`), LBC streaming, warm restarts |
| `configs/` | 7 domain `.toml` presets (`hrrr_hrdps_2km`, `great_lakes_2km`, `southern_plains_2km`, `regional_1km`, `southern_ontario_2km_mig`, `north_america_6km`, `north_america_pulse`) |
| `prep/` | Drivers & GEPS/FireWork smoke (`fetch_drivers.py`), W5.3 1 km IMS/SNODAS/SMAP/GLSEA/OSTIA surface analysis (`fetch_surface_analysis.py`), obs/IPW/AMV/Mesonets/ABI/GPS-RO/MW (`fetch_obs.py`), static geo/urban/forest/lake depth (`static_geo.py`), CMRA radar ingest, cycling, offline EMOS (`calibrate_emos.py`), GRIB2+`.idx` R2/S3 export (`export_grib2.py`), verification, and plotting |
| `tests/` | 22 CTest targets (7 unit suites incl. 88 physics invariants, 19 surface v5, 23 satellite ops, 42 dual-res EnVar, 35 v5 E2E integration; 15 dynamics/DA/parity benchmarks incl. 20-part `bench_gale_3d`) + 43 offline Python tests |
| `scripts/` | CUDA build/benchmark script and Colab notebook |

## License

[MIT](LICENSE)
