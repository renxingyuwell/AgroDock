# AgroBench v1.0 & PB-Unseen-160 Reproducibility Suite

This directory provides the sanitized manifests, processed figure source datasets, evaluation scripts, and publication figure plotting scripts accompanying the AgroDock manuscript.

## Directory Layout

- `manifests/`: Zero-leakage benchmark manifests covering all 574 evaluation cases (`pb_unseen160_manifest.json`, `agrobench_pose_manifest.json`, `agrobench_mut_manifest.json`, `agrobench_mech_manifest.json`) and core module checksums (`release_freeze_manifest.json`). All manifest file paths are relative to the Figshare frozen data archive root (`AGROBENCH_DATA_DIR`, DOI: [`10.6084/m9.figshare.35155708`](https://doi.org/10.6084/m9.figshare.35155708)).
- `source_data/`: Processed numerical CSV/JSON tables underlying Main Figs. 1–6 and Supplementary Figs. 1–6.
- `scripts/`:
  - `eval_helpers.py`: Self-contained ligand/receptor preparation and baseline utilities.
  - `build_agrobench_*.py`: Manifest and input construction scripts.
  - `eval_*.py`, `run_full_final_evaluation.py`, `consolidate_unified_batch_results.py`: End-to-end evaluation scripts across docking tiers (`Fast`, `Standard`, `Pro`) and baselines.
  - `build_fig*_data.py`: Source-data extraction scripts.
  - `publication_theme.R` & `plot_fig*.R` / `plot_figs*.R`: Publication-grade R (`ggplot2`) figure generation scripts.
  - `render_*_chimerax.py`: UCSF ChimeraX 3D structural panel rendering scripts.

## 1. Reproducing Figures from Source Data (No GPU Required)

All quantitative figure panels can be regenerated directly from `source_data/` using R (>= 4.2) with `ggplot2`, `patchwork`, `cowplot`, `svglite`, and `ragg`:

```bash
export AGROBENCH_SOURCE_DATA_DIR="$(pwd)/source_data"
export AGROBENCH_FIG_OUT_DIR="$(pwd)/figures_out"
# Optional: point AGROBENCH_ASSETS_DIR to the unpacked Figshare `figure_assets/` folder
# for panels embedding 3D structural renders.
Rscript scripts/plot_fig6_ablation_tiers.R
Rscript scripts/plot_figs2_agrobench_details.R
```

## 2. Running Benchmark Evaluations Against the Figshare Archive

Download and unpack `AgroBench_v1.0_frozen_archive.tar.gz` (SHA-256: `17b4e855912e645d4372b262ff65ea4e077d545e73ced562382d708353ff89b4`) from Figshare ([https://doi.org/10.6084/m9.figshare.35155708](https://doi.org/10.6084/m9.figshare.35155708)), then export `AGROBENCH_DATA_DIR`:

```bash
export AGRODOCK_REPO_ROOT="/path/to/AgroDock"
export AGROBENCH_DATA_DIR="/path/to/AgroBench_v1.0_frozen_archive"
python3 scripts/run_full_final_evaluation.py --help
```

All scripts use relative paths resolved from `AGROBENCH_DATA_DIR` and `AGRODOCK_REPO_ROOT` with zero host-specific dependencies.
