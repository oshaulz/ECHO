<p align="center">
  <img src="assets/echo-logo.svg" alt="ECHO — Explicit Convection & Hydrodynamics Optimizer" width="480">
</p>

GPU-native, convection-allowing numerical weather prediction (NWP) model and data assimilation system written from scratch in C++20 on [Kokkos](https://github.com/kokkos/kokkos) — zero external physics, linear-algebra, or ML dependencies.

## Highlights

- **Dual Dynamical Cores (`dycore = "gale" | "rk3_hevi"`):**
  - **ECHO-GALE (default):** Semi-implicit non-hydrostatic finite-volume core (`dt = 60 s`, no acoustic substeps) with AB2 semi-implicit gravity-wave phase accuracy, exact-adjoint 3D SLEVE Helmholtz (BF16/FP32/FP64), Colella–Sekora 4th-order extremum-preserving PPM FFSL transport, `B6-Gated-BE` steep-terrain splitting, Davies LBCs, and spectral nudging.
  - **RK3-HEVI (baseline):** Fully compressible Wicker–Skamarock RK3 + WENO5-Z + HEVI with CUDA Graphs and optional BF16 storage.
- **Column Physics:** 1- or 2-category 2-moment P3 microphysics (Macklin rime density, wet-growth `dT_s`, bimodal `ni` guard), MYNN-calibrated 1.5-order TKE + EDMF-M mass-flux PBL with deep-cloud cap, Beljaars (2004) TOFD + subgrid orographic gravity-wave drag (OGWD), Revised MOST surface layer with ECMWF IFS long-tail stability & 4-layer implicit soil/snow coupling, and 2-stream correlated-$k$ SW/LW radiation with aloft low-TKE winter stratocumulus and surface anti-fog protection.
- **Data Assimilation & Ensembles:** GPU Gratton–Tshimanga RPCG balanced 3D-Var (Daley/WRFDA mesoscale-synoptic covariance partitioning, Buddy/Huber QC, exact coastal land/water mask isolation, open-BC continuity projection, and IAU), CaLDAS screen-level soil DA, HRRR-style cloud analysis, innovation-gated dual-phase LH-IAU, coverage-masked 4D multi-radar gridded DA, 2D DCT-II large-scale warm-cycle blending, GPU 3D/4D-LETKF, and SPPT/SKEB stochastic physics.
- **Real-Data Pipeline & I/O:** Single-parent ECCC GDPS/GEPS/RDPS (or NOAA RAP/HRRR) drivers, live SWOB-ML / US-METAR / NDBC buoy / radiosonde / AMDAR / NWS Level-III VWP (MSL) & MRMS/GOES ingest, ETOPO DEM + Natural Earth + EarthEnv land cover + GLSEA/OSTIA lake & ocean SST, Zstd CF-1.10 NetCDF-4 output, and live binary streaming.
- **Portable:** OpenMP, CUDA, ROCm/HIP, SYCL, and optional GPU-aware MPI.

## Speed

Measured on a **single 80 GB NVIDIA H100 (SM90)** with full physics (`dt = 60 s`, 4th-order `CS08-PPM` FFSL, 2-Cat P3, Zstd NetCDF-4):

| Domain | Grid (Cells) | Speed | Real-Time Factor | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Southern Plains 2 km** (`n_ens = 1`) | `640 × 512 × 60` (19.7M) | **`7.4 s/fh`** (`111–124 ms/step`) | **`486×` RT** | **`45 s`** for 6 h (`4.8 s` GPU RPCG 3D-Var on 2,074 obs) |
| **Great Lakes 2 km** (`n_ens = 1`) | `720 × 480 × 60` (20.7M) | **`9.1 s/fh`** (`145 ms/step`) | **`396×` RT** | **`55 s`** for 6 h (`4.8 s` GPU RPCG 3D-Var + CaLDAS + Cloud DA) |
| **Continental North America 2 km** (`n_ens = 1`) | `3200 × 2560 × 60` (491.5M) | **`2.56 s/step`** (`192 MCUPS`) | **`23.4×` RT** | **`48 min`** for 18 h with full GPU RPCG 3D-Var on 11,403 obs |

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

## Quick Start

```bash
# Build & test (presets: apple-openmp, cuda-release, cuda-lean, cuda-mpi, rocm-release, serial-debug)
cmake --preset apple-openmp
cmake --build --preset apple-openmp -j
ctest --preset apple-openmp --output-on-failure

# Run smoke test or inspect a domain config
./build/apple-openmp/echo smoke
./build/apple-openmp/echo config-check --config configs/hrrr_hrdps_2km.toml
```

### Real-Case Prep & Forecast

```bash
pip install -r prep/requirements.txt
python3 prep/echo_prep.py --domain hrrr_hrdps_mini --synthetic --hours 6 --out-dir /tmp/echo_case
./build/apple-openmp/echo run --init /tmp/echo_case/echo_init.nc --lbc /tmp/echo_case/echo_lbc.nc --hours 6
```

For CUDA workstations or Colab:

```bash
bash scripts/build_and_bench_cuda.sh cuda-release
```

## Documentation & Layout

See [docs/ECHO_ARCHITECTURE_AND_VALIDATION.md](docs/ECHO_ARCHITECTURE_AND_VALIDATION.md) for the complete dynamical core, column physics, data assimilation, invariant test suite (`73/73`), and H100 verification reference.

| Path | Description |
| :--- | :--- |
| `src/core/` | Grid, LCC projection, SLEVE metrics, hydrostatic reference, state, config, MPI halos |
| `src/dynamics/` | ECHO-GALE (`gale/`) and RK3-HEVI (`dycore.*`, `weno.hpp`) dynamical cores |
| `src/physics/` | Shared column microphysics (1/2-cat P3), EDMF-M PBL + OGWD, surface layer, and radiation |
| `src/ensemble/` | GPU LETKF, stochastic physics (SPPT/SKEB), and forecast diagnostics |
| `src/io/` | CF-1.10 NetCDF-4 I/O, GPU RPCG 3D-Var, CaLDAS/Cloud DA, LH-IAU, LBC streaming, warm restarts |
| `configs/` | Domain `.toml` presets (`hrrr_hrdps_2km`, `great_lakes_2km`, `southern_plains_2km`, `north_america_6km`) |
| `prep/` | Driver, observation, static geography, verification, and plotting scripts |
| `tests/` | Unit tests, 73 physics invariants, idealized atmospheric benchmarks, and E2E DA gates |
| `docs/` | Technical architecture, verification methodology, and audit reports |
| `scripts/` | CUDA build/benchmark script and Colab notebook |

## License

[MIT](LICENSE)
