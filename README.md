<p align="center">
  <img src="assets/echo-logo.svg" alt="ECHO — Explicit Convection & Hydrodynamics Optimizer" width="480">
</p>

GPU-native, convection-allowing numerical weather prediction (NWP) model and ensemble data assimilation system written from scratch in C++20 on [Kokkos](https://github.com/kokkos/kokkos) — zero external physics, linear-algebra, or ML dependencies.

## Highlights

- **Dual Dynamical Cores (`dycore = "gale" | "rk3_hevi"`):**
  - **ECHO-GALE (default):** Semi-implicit non-hydrostatic finite-volume core (`dt = 60 s`, no acoustic substeps) with exact-adjoint 3D SLEVE Helmholtz, conservative FFSL transport, Davies LBCs, and spectral nudging.
  - **RK3-HEVI (baseline):** Fully compressible Wicker–Skamarock RK3 + WENO5-Z + HEVI with CUDA Graphs and optional BF16 storage.
- **Column Physics:** 2-moment P3 microphysics, scale-aware 1.5-order TKE + EDMF PBL, Revised MOST surface layer with implicit snow/soil skin, Beljaars (2004) orographic form drag, and 2-stream correlated-$k$ SW/LW radiation.
- **Data Assimilation & Ensembles:** GPU 3D/4D-LETKF + IAU, host-CPU surface OI, MRMS + GOES radar assimilation, and SPPT/SKEB stochastic physics.
- **Real-Data Pipeline & I/O:** ECCC GDPS/GEPS/RDPS and NOAA RAP/RRFS drivers, ETOPO DEM + Natural Earth + EarthEnv land cover + GLSEA lake SST, CF-1.10 NetCDF-4 output, and live binary streaming.
- **Portable:** OpenMP, CUDA, ROCm/HIP, SYCL, and optional GPU-aware MPI.

## Benchmarks (ECHO 2 km vs. NOAA HRRR 3 km)

Continental North America 2 km run (`3200 × 2560 × 60`, `dt = 60 s`, initialized `2026-12-15 12Z`), verified over `+0..+24 h` on a single 80 GB NVIDIA H100 (`66.7 GiB` peak VRAM, `~3.0 s/step`, `72 h` in `4h 08m`).

| Metric | +3 h (ECHO / HRRR) | +6 h (ECHO / HRRR) | +12 h (ECHO / HRRR) | +18 h (ECHO / HRRR) | +24 h (ECHO / HRRR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **10 m Wind RMSE (m/s) ↓** | **2.97** / 3.44 | **3.00** / 3.78 | **2.81** / 4.68 | **3.35** / 3.95 | **3.24** / 3.43 |
| **500 hPa Jet VecRMSE (m/s) ↓** | 3.23 / **2.37** | **3.56** / 3.70 | **4.08** / 4.33 | **4.31** / 4.74 | **4.15** / 4.88 |
| **MRMS FSS 20 km (≥15 dBZ) ↑** | **0.653** / 0.648 | 0.598 / **0.606** | **0.631** / 0.624 | 0.489 / **0.523** | 0.364 / **0.394** |
| **2 m Temp RMSE (K) ↓** | **4.22** / 4.55 | 4.70 / **4.43** | 6.18 / **5.83** | 8.54 / **7.21** | 6.91 / **5.21** |

> **Note:** ECHO currently exhibits a noticeable overnight `2 m` temperature warm bias over land (`+12..+24 h`), which is an active work in progress.

![Verification Skill Dashboard](assets/benchmarks/skill_dashboard.png)

### ECHO 2 km vs. HRRR 3 km

![10 m Wind Speed +12h](assets/benchmarks/compare_hrrr_wind10m_f012.png)
![0-6 km Bulk Shear +12h](assets/benchmarks/compare_hrrr_shear06_f012.png)
![2 m Temperature +6h](assets/benchmarks/compare_hrrr_t2m_f006.png)
![2 m Dewpoint +12h](assets/benchmarks/compare_hrrr_dpt_f012.png)

### HRRR Analysis / Observed MRMS vs. ECHO 2 km vs. HRRR 3 km

![500 hPa Jet +9h](assets/benchmarks/compare_hrrr_500mb_f009.png)
![500 hPa Jet +21h](assets/benchmarks/compare_hrrr_500mb_f021.png)
![500 hPa Jet +24h](assets/benchmarks/compare_hrrr_500mb_f024.png)
![Composite Reflectivity +12h](assets/benchmarks/compare_mrms_hrrr_f012.png)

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
