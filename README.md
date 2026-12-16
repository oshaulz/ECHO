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
