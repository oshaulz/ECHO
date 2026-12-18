<p align="center">
  <img src="assets/echo-logo.svg" alt="ECHO — Explicit Convection & Hydrodynamics Optimizer" width="480">
</p>

GPU-native, convection-allowing numerical weather prediction (NWP) model and ensemble data assimilation system written from scratch in C++20 on [Kokkos](https://github.com/kokkos/kokkos) — zero external physics, linear-algebra, or ML dependencies.

## Highlights

- **Dual Dynamical Cores (`dycore = "gale" | "rk3_hevi"`):**
  - **ECHO-GALE (default):** Semi-implicit non-hydrostatic finite-volume core (`dt = 60 s`, no acoustic substeps) with exact-adjoint 3D SLEVE Helmholtz (BF16/FP32/FP64), Colella–Sekora 4th-order extremum-preserving PPM FFSL transport, `B6-Gated-BE` steep-terrain splitting, Davies LBCs, and spectral nudging.
  - **RK3-HEVI (baseline):** Fully compressible Wicker–Skamarock RK3 + WENO5-Z + HEVI with CUDA Graphs and optional BF16 storage.
- **Column Physics:** 2-moment P3 microphysics (Macklin rime density, wet-growth `dT_s`, bimodal `ni` guard), MYNN-calibrated 1.5-order TKE + EDMF PBL with deep-cloud cap, Revised MOST surface layer with silt-loam/snow skin inertia, Beljaars (2004) orographic form drag, and 2-stream correlated-$k$ SW/LW radiation.
- **Data Assimilation & Ensembles:** GPU mask-aware Surface OI, GPU 3D/4D-LETKF + IAU, MRMS + GOES storm init, coverage-masked 4D multi-radar gridded DA + Helmholtz balance, guarded pre-forecast radar LH-IAU, and SPPT/SKEB stochastic physics.
- **Real-Data Pipeline & I/O:** ECCC GDPS/GEPS/RDPS and NOAA RAP/HRRR/RRFS drivers, ETOPO DEM + Natural Earth + EarthEnv land cover + GLSEA lake SST, Zstd CF-1.10 NetCDF-4 output, and live binary streaming.
- **Portable:** OpenMP, CUDA, ROCm/HIP, SYCL, and optional GPU-aware MPI.

## Speed

Measured on a **single 80 GB NVIDIA H100 (SM90)** with full physics (`dt = 60 s`, 4th-order `CS08-PPM` FFSL, Zstd/Deflate NetCDF-4):

| Domain | Grid (Cells) | Speed | Real-Time Factor | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Southern Plains 2 km** (`n_ens = 1`) | `640 × 512 × 60` (19.7M) | **`7.9 s/fh`** (`121 ms/step`) | **`456×` RT** | **`47 s`** for 6 h (`0.01 s` GPU Surface OI, `1.4 s` 15-min LH-IAU cycle) |
| **Continental North America 2 km** (`n_ens = 1`) | `3200 × 2560 × 60` (491.5M) | **`1.53–1.63 s/step`** (`302–321 MCUPS`) | **`37–39×` RT** | `0.12 s` GPU Surface OI on 11,373 obs (`Step3_RHS` `134 ms`, `Step4_Helm` `375 ms`) |

## 72 h Continental 2 m Temperature (2 km North America)

https://github.com/user-attachments/assets/344ff4c4-641f-4e52-ad2e-ce99500e866e

## Benchmarks & Validation

![ECHO 2 km v4 Validation](assets/benchmarks/echo_v4_validation.png)

### Southern Plains 2 km Outbreak (`2026-12-05 21Z → 03Z`, ECHO v4 vs. v3, GDPS 15 km & NOAA HRRR 3 km)

Verified against **133 live METAR/ASOS stations (`+03 h / 00Z`)** and **Observed MRMS (`+01..+06 h`)** on `640 × 512 × 60`:

| Surface Metric (`+03 h`, n = 129–133) | GDPS 15 km (LBC) | ECHO 2 km v3 | **ECHO 2 km v4** | Skill vs. GDPS |
| :--- | :---: | :---: | :---: | :---: |
| **2 m Temp RMSE / Bias (K) ↓** | 1.886 / `-0.08` | 1.772 / `-1.28` | **1.266** / **`-0.50`** | **`+32.9%`** |
| **2 m Moisture RMSE / Bias (g/kg) ↓** | 1.006 / `-0.37` | 0.905 / `-0.22` | **0.891** / **`-0.05`** | **`+11.4%`** |
| **10 m Meridional Wind `V10m` RMSE (m/s) ↓** | 2.778 | 2.001 | **1.925** | **`+30.7%`** |
| **10 m Wind Speed RMSE (m/s) ↓** | 2.427 | 1.923 | **1.854** | **`+23.6%`** |
| **10 m Wind Vector RMSE / Dir MAE ↓** | 3.423 / `33.0°` | 2.632 / `26.3°` | **2.613** / **`25.1°`** | **`+23.7%`** |

| Radar & Storm Structure (vs. MRMS) | HRRR 3 km | ECHO 2 km v3 | **ECHO 2 km v4** |
| :--- | :---: | :---: | :---: |
| **`+03 h` MRMS FSS 20 km (`≥35 dBZ`) ↑** | 0.281 | 0.309 | **0.296** *(beats HRRR)* |
| **`+06 h` MRMS FSS 20 / 40 km (`≥15 dBZ`) ↑** | 0.681 / 0.733 | 0.733 / 0.788 | **0.734 / 0.788** (`FBI = 0.94`) |
| **Peak Updraft `max w` / `UH 2–5 km`** | — | `20.4 m/s` / `452 m²/s²` | **`25.7 m/s` (`+26%`) / `624 m²/s²` (`+38%`)** |
| **Peak Hail / SW TX Core `dBZ p99`** | — / `49.1 dBZ` | `31.9 mm` / `49.9 dBZ` | **`35.2 mm` / `52.3 dBZ`** |

### Continental North America 2 km (`3200 × 2560 × 60`, `2026-12-15 12Z`)

| Metric | +3 h (ECHO / HRRR) | +6 h (ECHO / HRRR) | +12 h (ECHO / HRRR) | +18 h (ECHO / HRRR) | +24 h (ECHO / HRRR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **10 m Wind RMSE (m/s) ↓** | **2.97** / 3.44 | **3.00** / 3.78 | **2.81** / 4.68 | **3.35** / 3.95 | **3.24** / 3.43 |
| **500 hPa Jet VecRMSE (m/s) ↓** | 3.23 / **2.37** | **3.56** / 3.70 | **4.08** / 4.33 | **4.31** / 4.74 | **4.15** / 4.88 |
| **MRMS FSS 20 km (≥15 dBZ) ↑** | **0.653** / 0.648 | 0.598 / **0.606** | **0.631** / 0.624 | 0.489 / **0.523** | 0.364 / **0.394** |
| **2 m Temp RMSE (K) ↓** | **4.22** / 4.55 | 4.70 / **4.43** | 6.18 / **5.83** | 8.54 / **7.21** | 6.91 / **5.21** |

*See [docs/ECHO_V4_AUDIT_AND_VALIDATION.md](docs/ECHO_V4_AUDIT_AND_VALIDATION.md) for the full physics, numerical stability, and H100 verification audit.*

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

## Layout

| Path | Description |
| :--- | :--- |
| `src/core/` | Grid, LCC projection, SLEVE metrics, hydrostatic reference, state, config, MPI halos |
| `src/dynamics/` | ECHO-GALE (`gale/`) and RK3-HEVI (`dycore.*`, `weno.hpp`) dynamical cores |
| `src/physics/` | Shared column microphysics (P3), PBL/turbulence, surface layer, and radiation |
| `src/ensemble/` | GPU LETKF, stochastic physics (SPPT/SKEB), and forecast diagnostics |
| `src/io/` | CF-1.10 NetCDF-4 I/O, LBC streaming, warm restarts, obs & radar ingest |
| `configs/` | Domain `.toml` presets (`hrrr_hrdps_2km`, `great_lakes_2km`, `north_america_6km`) |
| `prep/` | Driver, observation, static geography, verification, and plotting scripts |
| `tests/` | Unit tests, idealized atmospheric benchmarks, and E2E gates |
| `scripts/` | CUDA build/benchmark script and Colab notebook |

## License

[MIT](LICENSE)
