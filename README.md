<p align="center">
  <img src="assets/echo-logo.svg" alt="ECHO — Explicit Convection & Hydrodynamics Optimizer" width="480">
</p>

**ECHO v5.4.4** (*Explicit Convection & Hydrodynamics Optimizer*) is a GPU-native, convection-allowing numerical weather prediction (NWP) and hybrid ensemble-variational data assimilation (DA) system written in C++20 on [Kokkos](https://github.com/kokkos/kokkos). Every dynamical, physical, radiative, and variational/ensemble solver runs end-to-end on device with zero external physics, linear-algebra, or machine-learning library dependencies.

### Highlights in v5.4.4

- **Band-0 Ultra-Dry Rotational H2O Longwave Rebalance:** Restores Band-0 downward Elsasser diffusivity (`d_dn = 1.66`) with rebalanced two-point Gaussian weights (`wg_dn = {0.42, 0.58}`) while preserving Kirchhoff surface reflection and clear-sky OLR, eliminating winter/high-elevation clear-sky downward LW cold deficits under very low precipitable water (`PW < 4 mm`).
- **4-Layer Clapp-Hornberger Soil Drainage & Saturation-Excess Runoff:** Adds USDA-textured Cosby/Noah-MP gravitational percolation across all four soil layers paired with retention-gated (`0.82 * theta_fc`) saturation-excess runoff and exact machine water-mass conservation, clearing multi-day post-rain surface latent-heat trapping without altering drier-soil regimes.
- **Moisture- & Daytime-Gated Morning Skin Capacitor:** Couples daytime bare-soil and herbaceous canopy skin heat capacity (`48/30 -> 18 kJ/m^2/K`) to root-zone moisture availability and daytime solar forcing, sharpening morning surface heating transitions while remaining bit-exact overnight and over arid deserts.
- **Dynamic Cycle-Hour & Version Tooling:** Adds dynamic post-boost cycle-hour derivation (`03Z`, `06Z`, etc.) to `colab_da_report.py` and configurable `--version-label` banners across the MP4 exporter, DA dashboard, HRRR scorer, and [`scripts/echo_v544_colab.ipynb`](scripts/echo_v544_colab.ipynb).

## Architecture

- **Dynamical Core (`ECHO-GALE` & `RK3-HEVI`):** Semi-implicit non-hydrostatic finite-volume core (`dt = 60 s` at `2 km`, zero acoustic substeps) with 4th-order `CS08-PPM` flux-form semi-Lagrangian transport, mixed-precision `BF16/FP32/FP64` 3D SLEVE Helmholtz solver, CUDA Graphs, and 2D GPU-aware MPI, alongside a baseline compressible `RK3-HEVI` WENO5-Z core.
- **Column Physics:** 2-category, 3-moment P3 microphysics (`qi`, `ni`, `zi`, `qir`, `bir` plus opt-in interactive wildfire smoke), MYNN-EDMF 1.5-order prognostic-TKE planetary boundary layer with subgrid cloud PDF and Beljaars TOFD/orographic gravity-wave drag, two-stream correlated-k shortwave/longwave radiation, and a coupled multi-tile surface, 4-layer soil, 2-layer snowpack, 2-source canopy, interactive 1D lake (`FLake`), and urban canopy scheme.
- **Data Assimilation & Ensembles:** GPU RPCG Balanced 3D-Var, Dual-Resolution (`10–12 km → 2 km`) Hybrid 3D/4D-EnVar with in-process causal sub-hourly FGAT Boost cycling, all-sky GOES-19/18 ABI infrared radiances with Online VarBC, all-sky microwave and COSMIC-2 GPS-RO operators, CaLDAS screen-level soil DA, HRRR-based GSD Cloud Analysis, 3-moment radar spin-up, and horizontal SO(2) Morphing 3D/4D-LETKF with stochastic physics (`SPPT`, `SKEB`, `SPP`).
- **Portability & I/O:** Single-source C++20/Kokkos execution across NVIDIA CUDA (`cuda-release`, `cuda-lean` BF16, `cuda-mpi`), AMD ROCm/HIP, SYCL, and multi-core OpenMP; compressed CF-1.10 NetCDF-4 (`full` and `core` profiles) and HRRR/UPP-compatible GRIB2 export.

## Continental 2 km Benchmark

https://github.com/user-attachments/assets/4daa8692-2ba6-4fde-8cd4-12f89a0d3438

*Continental 2 km 10 m wind forecast animation.*

Single-GPU Continental North America `2 km` benchmark (`3200 × 2560 × 60`, `491.5M` cells) running at **`19.2×` real-time** (`3.13 s/step` in `cuda-lean` BF16). Initialized on `2026-12-05` from `15 km` ECCC GDPS + a `3 h` sub-hourly FGAT Boost (`00–03 UTC`) with no HRRR initial or lateral boundary data, ECHO `2 km` is verified blindly against operational `3 km` NOAA HRRR `t03z` across `f003–f018` (`06–21 UTC`) over `~3,300–3,875` live surface/marine stations and `4.25M` common `2 km` MRMS CONUS radar cells:

| Metric (`f003–f018` unless noted) | ECHO `2 km` | NOAA HRRR `3 km` (`t03z`) | Summary |
| :--- | :---: | :---: | :--- |
| **10 m Zonal Wind `U10m` RMSE** (`m/s`) ↓ | **`1.51–1.76`** | `1.58–1.85` | `6/6` lead sweep |
| **10 m Meridional Wind `V10m` RMSE** (`m/s`) ↓ | **`1.64–1.97`** | `1.74–2.00` | `6/6` lead sweep |
| **Open-Water `T2m` RMSE** (`K`) ↓ | **`0.84–1.44`** | `1.13–1.70` | `6/6` lead sweep |
| **Blind 2 m Specific Humidity `Q2m` RMSE** (`g/kg`) ↓ | **`0.69–0.99`** | `0.69–1.05` | `4/6` lead wins |
| **CONUS Radar `FSS20` (`≥ 15 dBZ`, `f009–f018`)** ↑ | **`0.568–0.727`** | `0.500–0.699` | `4/4` lead sweep |
| **Heavy Convective `FSS40` (`≥ 35 dBZ`, `f018`)** ↑ | **`0.241`** | `0.092` | `2.6×` HRRR |

## Quick Start

### Build & Test

```bash
# Multi-core CPU (OpenMP)
cmake --preset apple-openmp
cmake --build --preset apple-openmp -j
ctest --test-dir build/apple-openmp --output-on-failure    # 26 CTest targets

# NVIDIA CUDA GPU (BF16 hydrometeor/auxiliary storage)
cmake --preset cuda-lean
cmake --build --preset cuda-lean -j
ctest --test-dir build/cuda-lean --output-on-failure

# Offline Python pipeline, DA & verification tests (123 tests)
python3 -m pytest
```

### Run a Forecast

```bash
pip install -r prep/requirements.txt
python3 prep/echo_prep.py --domain hrrr_hrdps_mini --synthetic --hours 6 --out-dir /tmp/echo_case

./build/apple-openmp/echo run \
  --init /tmp/echo_case/echo_init.nc \
  --lbc /tmp/echo_case/echo_lbc.nc \
  --hours 6 --surface-v5 --p3-3mom-ice \
  --spec-nudge-tau 10800 --out-profile core
```

To reproduce the end-to-end Continental North America `2 km` GDPS + `3 h` FGAT Boost forecast, blind HRRR/MRMS scoring, and diagnostic MP4/GRIB2 export on a single 80–96 GB CUDA GPU (or auto-scaled `great_lakes_2km` / `southern_plains_2km` on smaller GPUs), see [`scripts/echo_v544_colab.ipynb`](scripts/echo_v544_colab.ipynb).

## Repository Layout

| Path | Description |
| :--- | :--- |
| `src/core/`, `src/dynamics/` | Grid, LCC/SLEVE geometry, `BF16/FP32` prognostic state, `ECHO-GALE` semi-implicit FFSL/Helmholtz & `RK3-HEVI` dynamical cores, 2D GPU-aware MPI |
| `src/physics/` | Single-source device 3-moment P3 microphysics + wildfire smoke, MYNN-EDMF PBL + OGWD, correlated-k SW/LW radiation, and multi-tile land/snow/canopy/FLake/urban surface |
| `src/io/`, `src/ensemble/` | GPU RPCG 3D-Var, Dual-Res Hybrid 3D/4D-EnVar, all-sky GOES ABI/MW/GPS-RO operators + Online VarBC, CaLDAS, GSD Cloud Analysis, Morphing LETKF, stochastic physics, CF-1.10 NetCDF-4 |
| `configs/` | Domain `.toml` presets (`2 km` continental & regional, `1 km` cloud-resolving, `6 km` synoptic) |
| `prep/` | Real-data ingestion (ECCC GDPS/GEPS, NOAA HRRR/MRMS, MADIS/SWOB-ML, GOES ABI, COSMIC-2, IMS/SNODAS/GLSEA), static geography, GRIB2 export, and verification |
| `scripts/` | CUDA build/benchmark helpers, MP4/diagnostic exporters, and [`echo_v544_colab.ipynb`](scripts/echo_v544_colab.ipynb) |
| `tests/` | 26 C++ CTest targets (physics invariants, TLM/adjoint checks, dynamical & DA integration) and 123 offline `pytest` unit tests |

## Citation & License

If you use ECHO in research, please cite the software via [`CITATION.cff`](CITATION.cff) (Zenodo deposit metadata in [`.zenodo.json`](.zenodo.json)):

```bibtex
@software{shaule2026echo,
  author  = {Shaule, Owen},
  title   = {{ECHO: Explicit Convection \& Hydrodynamics Optimizer}},
  version = {5.4.4},
  year    = {2026},
  url     = {https://github.com/oshaulz/ECHO},
  license = {MIT}
}
```

Released under the [MIT License](LICENSE) © 2026 Owen Shaule.
