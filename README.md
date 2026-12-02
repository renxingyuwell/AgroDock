# AgroDock

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![AgroBench v1.0](https://img.shields.io/badge/AgroBench%20v1.0-10.6084%2Fm9.figshare.35155708-orange.svg)](https://doi.org/10.6084/m9.figshare.35155708)
[![Docker CPU/GPU](https://img.shields.io/badge/Docker-Fast%20%7C%20Standard%20%7C%20Pro-2496ED.svg)](deploy/docker-compose.yml)

English | [简体中文](README_zh.md) · [User Guide (EN)](docs/user_guide_en.md) | [用户指南 (中文)](docs/user_guide_zh.md) · [Benchmark Suite](benchmarks/agrobench_v1/README.md)

**AgroDock** is a standalone, physics-governed cross-model molecular docking and agricultural target interaction platform designed for challenges pervasive in crop-protection, pest, and weed targets—including hydrophobic narrow channels, catalytic metal centers, apo or predicted pocket closure, large dimeric resistance mutations, and specialized agrochemical mechanisms. Using a **Two-Layer Decoupled Architecture**, Layer 1 unifies physics-based, diffusion, and all-atom cofolding engines via parameter-free 3D consensus arbitration and explicit channel routing with zero general-domain regression while saving **74.0%** of heavy secondary cofolding compute, and Layer 2 attaches decoupled modules for apo local-sphere induced fit, full-coverage resistance mutation scanning, and four interpretable agrochemical mechanism assays alongside a hardware-tiered CLI and interactive web workbench.

---

## 1. Key Innovations & Architecture

```text
+---------------------------------------------------------------------------------------------------+
| LAYER 1: UNIVERSAL GEOMETRIC & STEREOCHEMICAL ARBITRATION CORE (SHA-256 Frozen)                   |
|                                                                                                   |
|  Receptor + Ligand ---> [Multi-Box Physics: P2Rank / Vina-Glue60 / GNINA 3D-CNN]                  |
|                    ---> [Diffusion Search: DiffDock-L (Pro)]                                      |
|                    ---> [All-Atom Cofolding: Boltz-2 + On-Demand Protenix (Pocket Cα Aligned)]    |
|                                       |                                                           |
|                                       v                                                           |
|              Parameter-Free 3D Consensus (Ch0–Ch7) + <=0.75 Å Refinement + PoseBusters Gate       |
|                                       |                                                           |
|             +-------------------------+-------------------------+                                 |
|             | (Routine complexes: Universal Bypass)             | (Agricultural tasks)            |
|             v                                                   v                                 |
|   Validated 3D Pose Output                             LAYER 2: DECOUPLED SPECIALIST MODULES      |
|                                                        ├─ 18.0 Å Local-Sphere OpenMM IFD (Apo)    |
|                                                        ├─ Dual-Axis Mutation Scan (Bind + ESM-2)  |
|                                                        └─ 4 Agrochemical Mechanism Pillars        |
+---------------------------------------------------------------------------------------------------+
```

1. **Cross-Model Pose Prediction with Zero Core Regression**
   - Combines multi-box physics anchors, diffusion docking, and pocket-Cα-aligned cofolding through parameter-free 3D spatial arbitration (`Ch0–Ch7`) and `<= 0.75 Å` crystal-safe refinement before PoseBusters validation (`AgroTrustGate`).
   - Explicit rule-based channel routing retains physics-derived poses in **61.2%** of complexes after Boltz-2 verification and gates heavy secondary Protenix execution to **26.0%** of targets, saving **74.0%** of Protenix compute without sacrificing accuracy.

2. **Local-Sphere Induced Fit for Apo & Predicted Pockets**
   - Downstream 18.0 Å OpenMM 8 (`ff14SB` / `OpenFF 2.0.0 Sage` / `GBn2`) pocket-sphere annealing pairs cofactor exclusion walls with up to two explicit TIP3P bridging waters across `3.85–5.60 Å` polar gaps, reopening 1–2 Å side-chain closures common in plant and insect apo or AlphaFold structures.

3. **Full-Coverage Pesticide Resistance Mutation Scanning**
   - Uses three-layer mutant pocket spheres (5.0 Å flexible core, 5.0–16.0 Å harmonic shell, >16.0 Å fixed backbone) combining local physics/Boltz-2 binding deltas with PLIP polar-shift and bounded ESM-2 evolutionary regularization.
   - Prevents the OOM failures seen in standalone cofolding on large dimeric enzymes (>700 residues such as COMT, ALS, and ACCase), achieving **100.0% target coverage**, resolving **67.7%** of same-mutant cross-resistance ligand inversions, and correlating with experimental resistance folds (Spearman *ρ* = **0.557**).

4. **Four Interpretable Agrochemical Mechanism Pillars**
   - **Pillar 1 · Cross-Species Selectivity**: Differential affinity and pocket interaction profiling across insect/target orthologs versus mammalian homologs (dielectric-aware MM/GBSA).
   - **Pillar 2 · Physiological pH 7.4 Protonation & Chelation Microstates**: Automated `Dimorphite-DL` microstate enumeration and metal/enolate bidentate coordination scoring.
   - **Pillar 3 · Covalent Near-Attack Conformation (NAC)**: Automatic detection of catalytic Ser/Cys triads (`<= 4.2 Å` to His NE2/ND1) with reactive distance (`<= 4.2 Å`) and trajectory-angle gating for organophosphates and carbamates.
   - **Pillar 4 · CYP450 & Plant GST Metabolic Detoxification**: Heme distal axial focusing (`r_Fe + 3.2 Å · n̂`) separating Type-II iron-coordinating inhibitors from oxidation soft-spot substrates, plus plant GST substrate confidence scoring.

All workflows are backed by automated receptor/ligand preparation (missing heavy-atom/residue repair, catalytic metal/cofactor retention, site-specific pH 7.4 `PROPKA3` protonation, and `P2Rank` + `fpocket` pocket detection), the hardware-tiered `agrodock` CLI, and an interactive `3Dmol.js` web workbench with structured HTML/PDF report export.

---

## 2. Benchmark Summary (574 Unseen Cases · Zero Entity Overlap)

Evaluated across `PB-Unseen-160` (*n* = 160) and `AgroBench v1.0` (*n* = 414; `AgroBench-Pose` *n* = 82, `AgroBench-Mut` *n* = 264, `AgroBench-Mech` *n* = 68), audited with all-against-all MMseqs2 sequence checks (`72.5%` / `78.0%` below `30%` sequence identity). The complete frozen archive is deposited on Figshare ([https://doi.org/10.6084/m9.figshare.35155708](https://doi.org/10.6084/m9.figshare.35155708)).

| Task / Dataset | Metric | AgroDock Result | Key Comparison / Baseline |
| :--- | :--- | :---: | :--- |
| **PB-Unseen-160** (*n* = 160) | Top-1 Success (RMSD ≤ 2.0 Å + PB-Valid) | **84.4%** (**100.0%** valid) | Boltz-2 `72.5%` (*P* = 0.0013); DiffDock-L `15.0%`; GNINA `54.4%` |
| **PB-Unseen Low Homology** (SeqID < 30%, *n* = 116) | Top-1 Success | **80.2%** | Boltz-2 `69.8%` (*P* = 0.017) |
| **AgroBench-Pose** (*n* = 82 / Holo *n* = 70) | Top-1 Success | **65.9%** / **70.0%** holo | Boltz-2 `56.1%` / `57.1%` holo (*P* = 0.022); Rigid baselines `8.5%–28.0%` |
| **Merged Blind Poses** (*n* = 242) | Combined Top-1 / Validity | **78.1%** / **100.0%** | Boltz-2 `66.9%` (*P* = 9.85 × 10⁻⁵); skips `74.0%` Protenix runs |
| **AgroBench-Mut Blind** (*n* = 164 / Unseen *n* = 116) | ROC-AUC (100% Coverage) | **0.692** (Std: **0.706**) | External baselines `0.531–0.611`; recovers 25 Boltz-2 OOM dimer cases |
| **Mut Cross-Resistance / Fold Ranking** (*n* = 99 / 178) | Inversion Accuracy / Spearman *ρ* | **67.7%** / **0.557** | ESM-2 `0.0%` (97 ties); Boltz-2 *ρ* = `0.175` (*P* = 0.068) |
| **AgroBench-Mech** (*n* = 68 across 4 pillars) | Overall Classification Accuracy | **86.8%** (59/68) | `100.0%` on pH 7.4 microstates, covalent NAC & CYP450/GST; `83.3%` selectivity |

> **Scope & Physical Boundaries**: AgroDock is built for agricultural, forestry, and pest/weed target research rather than clinical drug screening. Static single-frame approximations cannot resolve subtle chiral enantiomer free-energy differences (`40.0%` on 10 CIP pairs, matching all tested rigid engines) or global apo backbone shifts exceeding `2.5 Å`; such candidates should be passed from AgroDock's initial pose assembly to explicit-solvent molecular dynamics or absolute binding free-energy perturbation (FEP).

---

## 3. Hardware Tiers

All three tiers execute from the same SHA-256 frozen core without dataset-specific tuning:

| Tier | Minimum Hardware | Core Pipeline | Net Disk | Median Throughput & Accuracy |
| :--- | :--- | :--- | :---: | :--- |
| **AgroDock-Fast** | CPU-only (0 GB VRAM, ≥16 GB RAM) | P2Rank + multi-box Vina-Glue60 + 2-stage 3D-CNN + PoseBusters repair + fast mutation & mechanism triage | ~`4.0 GB` | Combined blind `56.2%` (`99.2%` valid); Docking `13.9 s/case`, Mutation `3.8 s/pair` |
| **AgroDock-Standard** | Single GPU (≥12 GB VRAM, ≥32 GB RAM) | Physical anchors + Boltz-2 cofolding consensus + ESM-2 catalytic/evolutionary dual-axis resistance scoring | ~`15.5 GB` | Combined blind `74.4%` (`65.9%` Agro); Docking `145.6 s/case`, Mutation `8.4 s/pair` |
| **AgroDock-Pro** | High-VRAM GPU (≥20 GB VRAM, ≥64 GB RAM) | 4-paradigm Ch0–Ch7 consensus (Boltz-2 + DiffDock-L + on-demand Protenix) + 18.0 Å OpenMM IFD + full 4-pillar assays | ~`21.0 GB` | General **`84.4%`** / Agro **`65.9%`** / Combined **`78.1%`**; Mech **`86.8%`** |

---

## 4. Installation & Quick Start

Clone the repository first:

```bash
git clone https://github.com/renxingyuwell/AgroDock.git
cd AgroDock
```

| Platform / Scenario | Recommended Method | Command | Notes |
| :--- | :--- | :--- | :--- |
| **Linux / macOS (Laptop & GPU Workstation)** | **Docker-first** (`install.sh` falls back to rootless native setup if Docker is absent) | `bash scripts/install.sh --tier fast` | Use `--tier standard` (≥12 GB VRAM) or `--tier pro` (≥20 GB VRAM) for GPU acceleration |
| **Windows 10 / 11** | PowerShell bootstrapper (Docker Desktop or WSL2) | `powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -Tier fast` | Opens the web workbench at `http://127.0.0.1:3034/` once ready |
| **Rootless HPC Cluster (Slurm / Apptainer)** | **Apptainer / Singularity** container reuse or rootless native install | `apptainer pull agrodock-fast.sif docker://ghcr.io/renxingyuwell/agrodock:fast`<br>or `bash scripts/install.sh --native --tier fast` | Native mode installs rootless `micromamba` and isolated venvs under `~/.agrodock/venvs/` |
| **Mirror Acceleration** | Pass a GitHub mirror prefix | `AGRODOCK_MIRROR_PREFIX=https://<mirror-host>/ bash scripts/install.sh --tier fast` | Applies to restricted networks for both container bootstrap and native install |

### Option A: Docker Compose (Zero Host Python Dependencies)

The `Fast` image pre-bundles verified GNINA v1.3.2 and P2Rank v2.5.1 binaries under `/opt/agrodock/tools` (unaffected by `/data` volume mounts). For `Standard` and `Pro`, [`docker-entrypoint.sh`](deploy/docker-entrypoint.sh) automatically fetches missing model weights into `~/.agrodock` (or `$AGRODOCK_HOME`) on first boot:

```bash
# Laptop / macOS / Windows (Fast tier, CPU-only):
DOCKER_BUILDKIT=1 docker compose -f deploy/docker-compose.yml --profile fast up -d --build

# Single-GPU workstation (>= 12 GB VRAM, Standard tier):
DOCKER_BUILDKIT=1 docker compose -f deploy/docker-compose.yml --profile standard up -d --build

# High-VRAM GPU workstation (>= 20 GB VRAM, Pro tier):
DOCKER_BUILDKIT=1 docker compose -f deploy/docker-compose.yml --profile pro up -d --build
```

Open `http://127.0.0.1:3034/` to access the web workbench (built-in reference at `/agrodock/manual`; FastAPI docs at `http://127.0.0.1:8196/docs`).

### Option B: Rootless HPC (Apptainer) & Native Installation

Prebuilt GHCR images (`ghcr.io/renxingyuwell/agrodock:fast`, `:standard`, `:pro`) are published upon the `v1.0.0` release:

```bash
# B1 (HPC): Pull and run pre-built container via Apptainer
apptainer pull agrodock-fast.sif docker://ghcr.io/renxingyuwell/agrodock:fast
apptainer exec --bind ./agrodock_data:/data agrodock-fast.sif python -m agrodock.cli doctor

# B2 (Native): Rootless micromamba + isolated per-tier environments
bash scripts/install.sh --native --tier fast
bash scripts/start.sh --open
```

### Option C: `agrodock` CLI (Workflows & Scripting)

Run from the native environment installed by `install.sh` or after `pip install -e .` (or invoke `python -m agrodock.cli`). Available subcommands: `doctor`, `profiles`, `fetch-models`, `dock`, `mutate`, `audit`, `serve`.

```bash
# 1. Inspect hardware, engine availability, and frozen-core SHA-256 integrity:
agrodock doctor

# 2. Run single-ligand docking on the built-in HPPD (5YWG) demo (~14 s CPU sub-angstrom pose):
#    Writes Top-1 SDF + summary JSON; --report generates canonical HTML & PDF reports
agrodock dock \
  -r assets/demos/docking_5ywg/receptor.pdb \
  -l assets/demos/docking_5ywg/start.sdf \
  -o ./out_5ywg --tier fast --cpu --report

# 3. Run pesticide resistance mutation scan on Cytb Qo (G143A vs F129L) with HTML/Markdown report export (`--lang en|zh`):
agrodock mutate \
  -r assets/demos/mut_cytb_azo/cytb_matched_wt.pdb \
  -p assets/demos/mut_cytb_azo/wt_fixed_pose.sdf \
  -m A:G143A,A:F129L --tier fast \
  --lang en --report-html ./mut_report_en.html --report-md ./mut_report_en.md

# 4. Run covalent NAC audit on DmAChE + paraoxon with HTML/Markdown report export (`--lang en|zh`):
agrodock audit --pillar covalent \
  -r assets/demos/mech_3_covalent/dmache_6xyu.pdb \
  -l assets/demos/mech_3_covalent/paraoxon.sdf \
  --lang en --report-html ./audit_cov_en.html
```

---

## 5. Built-In Agricultural Demo Suite

Seven curated agricultural structural demo sets are shipped under [`assets/demos/`](assets/demos) and can be loaded directly from the CLI or web workbench:

1. **Fast General Demo (CPU-first)**: *Arabidopsis thaliana* `HPPD (5YWG)` + mesotrione (`0.70 Å` RMSD in ~14 s CPU)
2. **Hard Two-Subunit Narrow Channel (Standard/Pro)**: *Arabidopsis thaliana* `ALS (1YBH)` + `FAD/Mg²⁺` + chlorimuron-ethyl
3. **Field Resistance Mutation Scan**: Cytochrome `bc1 (Cytb Qo)` + azoxystrobin (`G143A` high resistance vs `F129L` moderate)
4. **Pillar 1 · Cross-Species Selectivity**: Imidacloprid on insect `AChBP (2ZJU)` vs human `α4β2 nAChR (5KXI)`
5. **Pillar 2 · Physiological pH Microstate**: `HPPD (5YWG)` + mesotrione enolate anion vs neutral diketone control
6. **Pillar 3 · Covalent Near-Attack Conformation**: *Drosophila* `DmAChE (6XYU)` + organophosphate paraoxon NAC audit
7. **Pillar 4 · CYP450 Soft-Spot & Detoxification**: `CYP3A4 (1TQN)` + deltamethrin metabolic SOM vs inhibition classification

---

## 6. Repository Layout & Verification

- [`agrodock/`](agrodock): Standalone CLI (`cli.py`), FastAPI server (`server.py`), hardware profiler (`profiles.py`), runtime & freeze verifier (`runtime.py`)
- [`core/`](core) & [`FREEZE_MANIFEST.json`](FREEZE_MANIFEST.json): 4 SHA-256 frozen physical and consensus modules
- [`backend/`](backend): FastAPI backend for single-ligand docking, structure preparation, subprocess PLIP XML parsing, resistance scanning, 4-pillar audits, and HTML/PDF reporting
- [`frontend/`](frontend): Standalone Next.js + React + `3Dmol.js` workbench and built-in `/agrodock/manual`
- [`docs/`](docs): Detailed user guides ([`docs/user_guide_en.md`](docs/user_guide_en.md), [`docs/user_guide_zh.md`](docs/user_guide_zh.md))
- [`assets/demos/`](assets/demos): 7 curated agricultural structural demo sets
- [`benchmarks/agrobench_v1/`](benchmarks/agrobench_v1): Zero-leakage manifests, evaluation scripts, and R/ChimeraX plotting scripts (frozen 574-case dataset archive hosted on Figshare: [`10.6084/m9.figshare.35155708`](https://doi.org/10.6084/m9.figshare.35155708))
- [`deploy/`](deploy) & [`scripts/`](scripts): Dockerfiles, Docker Compose, weight bootstrap entrypoint, Pixi manifest, and installers
- [`LICENSE`](LICENSE) & [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md): MIT License and third-party license / subprocess isolation notice
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) & [`.github/workflows/docker-publish.yml`](.github/workflows/docker-publish.yml): Automated static audit, freeze integrity check, frontend build, and multi-tier GHCR image publishing

Run the standalone verification suite inside a configured AgroDock Python environment (verifies 4/4 frozen-core SHA-256 checksums, GPL subprocess isolation, API/CLI contracts, and the 7 built-in demo assets):

```bash
CUDA_VISIBLE_DEVICES="" python3 scripts/verify_agrodock_standalone.py
```

---

## 7. Citation & License

- **Software License**: Distributed under the [MIT License](LICENSE). Third-party external binaries and libraries execute across isolated environments or subprocess boundaries under their respective upstream licenses (see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)).
- **Benchmark Dataset**: Released under CC BY 4.0 at Figshare ([https://doi.org/10.6084/m9.figshare.35155708](https://doi.org/10.6084/m9.figshare.35155708)).
- **Citing AgroDock**: See [`CITATION.cff`](CITATION.cff) or use:

```bibtex
@software{agrodock_2026,
  title   = {AgroDock: a cross-model docking platform uniting universal physical arbitration with agricultural target interaction prediction},
  author  = {Ren, Xingyu},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/renxingyuwell/AgroDock}
}

@dataset{agrobench_v1_2026,
  title     = {AgroBench v1.0: A Zero-Leakage Multidimensional Structural Benchmark and Frozen Source Data Archive for Agricultural Molecular Docking},
  author    = {Ren, Xingyu},
  version   = {1.0.0},
  year      = {2026},
  publisher = {Figshare},
  doi       = {10.6084/m9.figshare.35155708},
  url       = {https://doi.org/10.6084/m9.figshare.35155708}
}
```
