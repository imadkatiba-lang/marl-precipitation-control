# Multi-agent reinforcement learning for counterfactual precipitation control

Python pipeline applied to ERA5 hourly data over the Moroccan Atlantic domain (January 2010, 2022, 2024, 2026).

## Method
1. K-means clustering of 3,540 grid cells into 12 climatic clusters, grouped into regimes.
2. Rainfall surrogate (histogram gradient boosting), trained on 2010 and 2022, validated on 2024, then frozen.
3. One PPO agent per cluster, acting on water vapour (TCWV), cloud cover (TCC), boundary layer height (BLH) and mean sea level pressure (MSLP).
4. Evaluation on January 2026: baselines, reward and variable ablations, equal-budget test, day-block bootstrap, GATv2 with Integrated Gradients.

| Variant | Training | Action budget |
|---|---|---|
| `IPPO` | independent PPO | low |
| `MAPPO_LITE` | independent PPO, no centralised critic | medium |
| `HAPPO_LITE` | independent PPO, no sequential update | high |

The rainfall changes are responses of the surrogate model, not observed effects.

## Data
| Source | Use | Link |
|---|---|---|
| ERA5 hourly data on single levels, Copernicus Climate Data Store | model input | https://doi.org/10.24381/cds.adbb2d47 |
| Natural Earth, 1:50m coastline and countries | maps (downloaded automatically) | https://www.naturalearthdata.com |

ERA5 files are not included. Download them from the Climate Data Store with these settings:

- Product type: reanalysis. Format: NetCDF. All days and hours of January 2010, 2022, 2024 and 2026.
- Area: 35.75 N, 17.75 W, 21.25 N, 3 W (0.25 degree grid).
- Variables: 10 m u and v wind components, 2 m temperature, 2 m dewpoint temperature, mean sea level pressure, total cloud cover, boundary layer height, total column water vapour, total precipitation.

Make one request per year and extract each archive as follows:

    data/<year>/data_stream-oper_stepType-instant.nc
    data/<year>/data_stream-oper_stepType-accum.nc

## Usage
Ubuntu or WSL, Python 3.10 or later, CPU only, 4 GB of free memory, 5 GB of disk.

    bash run.sh

The script creates a Python environment in `~/marl_env`, runs a short functional test (`results_quick/`), then the full pipeline (`results/`). Use `MARL_BASE_DIR=/path/to/ERA5 bash run.sh` for another data folder. An interrupted run resumes with the same command.

Redraw Figures 2 to 4 from saved tables:

    python marl_precipitation_pipeline.py --out reference_results --figures-only

## Contents
| Path | Description |
|---|---|
| `marl_precipitation_pipeline.py` | complete pipeline |
| `run.sh`, `requirements.txt` | installation and execution |
| `reference_results/` | figures (PDF), tables and summary of the full run (5 seeds, 360 agents) |
| `fonts/` | Lato fonts used in the figures |

## Licence
Code: MIT. Lato fonts: SIL Open Font License 1.1 (`fonts/OFL.txt`). ERA5 and Natural Earth data: terms of their providers.
