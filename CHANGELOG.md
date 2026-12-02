# Changelog

All notable changes to AgroDock are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-11-29

### Added
- **Unified Standalone CLI & Web Workbench (`agrodock`, `backend/`, `frontend/`)**:
  - Three modular deployment tiers: `AgroDock-Fast` (CPU-only physical retrieval), `AgroDock-Standard` (dual-paradigm consensus + local side-chain IFD, default GPU), and `AgroDock-Pro` (full four-paradigm consensus + 18.0 Å OpenMM local IFD).
  - Full bilingual (`EN` / `中文`) web interface, live 3Dmol.js structural inspection, interactive 2D interaction diagrams, built-in User Guide (`/agrodock/guide`), and offline HTML / Markdown / PDF candidate decision reports (`--report`).
- **Four Agricultural Mechanism Audits**:
  - Cross-species selectivity (`--pillar selectivity`), physiological pH microstate & metal-chelation parity (`--pillar microstate`), covalent Near-Attack Conformation geometry (`--pillar covalent`), and CYP450 / plant GST metabolism vs inhibition discrimination (`--pillar metabolism`).
- **Resistance Mutation Analysis (`agrodock mut`)**:
  - Dual-axis decomposition separating binding perturbation (`ΔΔG`) from catalytic/evolutionary pocket conservation, with explicit gate classifications and guidance on when wet-lab validation is required.
- **Built-In Demo Suite (`assets/demos/`)**:
  - Seven ready-to-run agricultural receptor-ligand systems including `HPPD (5YWG)` + mesotrione and `ALS (1YBH)` + chlorimuron-ethyl.
- **Reproducibility & Benchmark Suite (`benchmarks/agrobench_v1/`)**:
  - Zero-leakage benchmark manifests, evaluation scripts, source datasets, and publication figure plotting scripts.
- **Deployment & Compliance**:
  - Dockerfiles (`Fast`, `Standard`, `Pro`), Docker Compose stack, GitHub Actions CI, subprocess-isolated PLIP execution, and SHA-256 frozen core verification (`FREEZE_MANIFEST.json`).
