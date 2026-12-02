# AgroDock User Guide (English)

[简体中文用户指南](user_guide_zh.md) · [English README](../README.md) | [中文 README](../README_zh.md)

This guide is designed for both **plant protection / agrochemical experimentalists** and **computational biology / bioinformatics users**. It explains how to choose the right compute tier, prepare agricultural protein-ligand inputs without false-negative pitfalls, run the four core workflows, and **interpret outputs strictly within their scientific applicability domain**.

---

## Chapter 1: 5-Minute Quick Start & Hardware Selection

### 1.1 Choosing Between Fast, Standard, and Pro

All three tiers share the same SHA-256 frozen physical validation core ([FREEZE_MANIFEST.json](../FREEZE_MANIFEST.json)), differing in whether GPU co-folding models and local side-chain induced-fit refinement (IFD) are enabled:

| Hardware & Use Case | Recommended Tier | Best For | Key Limitations to Keep in Mind |
| :--- | :--- | :--- | :--- |
| Standard laptop / CPU-only server / macOS | **AgroDock-Fast** | Rapid CPU screening, teaching demos, known holo pockets (`HPPD 5YWG`), obvious steric-clash point mutations | **No receptor backbone co-folding**; for closed Apo pockets or ultra-narrow multi-subunit channels (`ALS 1YBH`), treat results as exploratory triage and re-verify before wet-lab synthesis |
| Single NVIDIA GPU (≥ 12 GB VRAM) | **AgroDock-Standard** | **Recommended daily research workhorse**: Apo/predicted structures, physics + Boltz-2 two-paradigm arbitration, ESM-2 dual-axis resistance scoring | Default production tier; `74.4%` combined blind top-1 rate (~`145.6 s/case`) |
| High-VRAM GPU (≥ 20 GB VRAM, e.g. 3090/4090/A100) | **AgroDock-Pro** | Manuscript-grade validation, highly flexible ligands (`rotatable_bonds ≥ 7`), 18.0 Å OpenMM local-sphere IFD, full 4-pillar audits | Highest coverage: `84.4%` general / `65.9%` agro / `78.1%` combined; `86.8%` on 4-pillar mechanisms |

### 1.2 First-Run Diagnostics

After startup, verify engines and frozen-core integrity anytime with:

```bash
agrodock doctor
```

For restricted networks or mirror acceleration during initial model downloads:

```bash
AGRODOCK_MIRROR_PREFIX=https://ghfast.top bash scripts/install.sh --tier standard
```

---

## Chapter 2: Input Preparation & Avoiding Common False Negatives

> Roughly **80% of docking failures on agrochemical targets** stem from stripped cofactors, wrong physiological protonation states, or PDB residue numbering offsets. Check these rules before submitting jobs:

### 2.1 Receptor PDB Checklist

1. **Preserve Catalytic Metals, Heme, and Organic Cofactors (`HETATM`)**
   - Key agricultural targets depend directly on cofactors inside the pocket: **HPPD** (`Fe²⁺`), **ALS** (`FAD + Mg²⁺`), and **CYP450 / CYP51** (`HEM`).
   - **Pitfall**: Blindly stripping all `HETATM` records leaves a hollow cavity and produces physically meaningless poses.
   - **Rule**: Remove crystallographic waters (unless conserved bridge waters are intended) and co-crystallized inhibitors, **while preserving `FE`, `MG`, `ZN`, `HEM`, `FAD`, and `NAD/NADP`**.
2. **Holo vs. Apo / Predicted Receptors**
   - `Fast` assumes a predominantly rigid pocket. If your input is an Apo structure or AlphaFold model with a collapsed loop, switch to **Standard** or **Pro** for co-folding arbitration.
3. **Verify PDB Residue Numbering Against Literature Numbering**
   - Mutation format is `<Chain>:<WT><Pos><Mut>` (e.g., `A:G143A`).
   - Crystal or truncated domain PDBs frequently offset numbering relative to canonical UniProt/literature indices. Always check the actual amino acid at that chain/residue number in your PDB before launching scans.
4. **Multi-Subunit Interfaces**
   - For oligomeric targets (ALS, ACCase, SDH), confirm which chain hosts each pocket residue (e.g., `B:W574L` vs `A:`).

### 2.2 Ligand (SDF / SMILES) Checklist

1. **Use Physiological pH (~7.4) Bioactive Microstates & Tautomers**
   - Triketones (e.g., mesotrione), sulfonylureas, glyphosate, and many phytohormones act as **deprotonated anions capable of bidentate metal chelation**. Docking a neutral diketone can completely miss metal coordination. Compare states directly in **4-Pillar Audits → Pillar 2 (Microstate)**.
2. **Specify Explicit Stereochemistry & 3D Bond Orders**
   - Enantiomers often differ by orders of magnitude in field efficacy (e.g., aryloxyphenoxypropionates, pyrethroids). Missing chiral flags or malformed 2D coordinates trigger PoseBusters geometry rejections.
3. **Dock the Active Metabolite of Pro-Pesticides**
   - Ester pro-herbicides/pro-fungicides (e.g., fenoxaprop-P-ethyl) must be input as their hydrolyzed active acid when probing direct enzyme engagement.

---

## Chapter 3: Four Core Workflows

### 3.1 Single-Ligand Blind Docking & Publication Export

1. Click **Demo: HPPD 5YWG** (`~14 s` CPU) or upload your receptor PDB and ligand SDF/SMILES.
2. AgroDock automatically runs **P2Rank** pocket detection (or accept manual binding-site coordinates).
3. Inspect the **Full Result Report**:
   - Verify **PoseBusters** (`✓` pass), **Agro-CIQ**, zero **hard blockers**, and **`evidence_tier`**.
   - In the 3D workbench, switch among 3 publication palettes, auto-center on pockets or specific interacting residue pairs, and export **600 dpi transparent PNGs**, **PyMOL `.pml` scripts**, canonical **HTML reports**, or **bilingual Candidate PDFs** (`EN / 中文` switch in the header updates report downloads).

### 3.2 Dual-Axis Resistance Mutation Scanning (TSR vs. NTSR Triage)

1. Upload a **wild-type receptor PDB** and a **validated WT binding pose SDF** (ideally a PoseBusters-passing Top-1 pose from Standard/Pro, or load the built-in `Cytb Qo` demo).
2. Enter comma-separated mutations (e.g., `A:G143A,A:F129L,A:A301S`). If the ligand is highly flexible (**`rotatable_bonds ≥ 7`**), enable **Force Local Side-Chain IFD**.
3. **Interpreting Priority Tiers & the 15 Å Applicability Redline**:
   - **Tier 1 (Immediate Experimental Priority)**: Direct pocket (`≤ 5.5 Å`) perturbations with substantial binding $\Delta\Delta G$ or integrated disruption → prioritize target $\mathrm{IC}_{50}$, SPR/MST $K_d$, and site-directed mutagenesis.
   - **Tier 2 (Second-Shell Allosteric / Catalytic Risk)**: `5.5–15 Å` or high evolutionary conservation (ESM-2 `-LLR`) → include expression and thermal-stability controls (NanoDSF/CD) to separate true binding loss from protein misfolding.
   - **Tier 3 (Retained / Rotation Reserve)**: Minor local perturbation → retain as rotation candidates while checking field cross-resistance.
   - **Out of Binding Domain (`> 15 Å`)**: Flagged with an explicit applicability-domain warning rather than extrapolated claims. If field resistance is confirmed for a distal mutation, follow the direct link to **Pillar 4 (CYP450 SOM / NTSR)** or investigate GST/ABC transporters and protein turnover.
4. Export offline HTML/Markdown decision reports from the UI or via CLI:
   `agrodock mutate -r wt.pdb -p pose.sdf -m A:G143A --lang en --report-html mut_en.html`

### 3.3 Four-Pillar Physical Mechanism Audits

1. **Pillar 1 · Cross-Species Selectivity**: Compare target vs. non-target homologs (e.g., insect AChBP `2ZJU` vs. human nAChR `5KXI`) using calibrated selectivity $\Delta\Delta G$ with dielectric context awareness.
2. **Pillar 2 · Protonation Microstate & Metal Chelation**: Quantify bidentate metal coordination recovery and Agro-CIQ delta across candidate microstates.
3. **Pillar 3 · Covalent Near-Attack Conformation (NAC)**: Detect electrophilic warheads and measure attack distance and trajectory angles to catalytic nucleophiles (Ser/Cys/Lys/Tyr), guiding $k_{\mathrm{inact}}/K_I$ and LC-MS/MS adduct validation.
4. **Pillar 4 · CYP450 Soft-Spot (SOM / NTSR)**: Distinguish **direct Heme-Fe axial inhibitors** (azoles / PBO-like synergists) from **metabolically labile substrates** with per-atom `d_Fe` rankings to guide fluorine/cyclopropyl blocking and PBO synergism bioassays.

### 3.4 CLI Pipeline Usage

- **Lightweight Fast CPU run (Top-1 SDF + JSON only)**: `agrodock dock -r rec.pdb -l lig.sdf -o ./out --tier fast --cpu`
- **Canonical HTML & PDF report via CLI**: append `--report`
- **Bilingual CLI reports (`en` / `zh`)**: pass `--lang en` or `--lang zh` to `agrodock mutate` and `agrodock audit`.

---

## Chapter 4: Scientific Guardrails & Limitations

1. **Relative Ranking Scores Are Not Absolute $\Delta G^\circ$ or $K_d$**
   - Vinardo scores, 3D-CNN affinities, and single-point $\Delta\Delta G$ values are valid only for **within-protocol relative ranking** under identical target and protonation state assumptions. Never convert raw docking scores directly into predicted $\mathrm{IC}_{50}$ concentrations.
2. **Where AgroDock Saves Wet-Lab Cost**
   - Well-resolved holo or converged co-folded complexes passing PoseBusters with clear first/second-shell pocket hypotheses reliably deprioritize sterically incompatible analogs and distal non-binding guesses before synthesis/mutagenesis.
3. **Where Computational Docking Cannot Replace Wet Labs**
   - Long-range allosteric mutations (`> 15 Å`), cuticle/cell-membrane permeability, metabolic NTSR clearance kinetics, and folding/expression defects require biochemical, biophysical (SPR/ITC/NanoDSF), and whole-organism bioassays with proper negative controls.

---

## Chapter 5: Troubleshooting FAQ

| Symptom / Error | Likely Cause | Resolution |
| :--- | :--- | :--- |
| **`agrodock doctor` falls back to Fast or misses GPU** | Missing `nvidia-container-toolkit`, VRAM below threshold (`12 GB` Standard / `20 GB` Pro), or un-fetched weights | Verify host `nvidia-smi` and Docker NVIDIA runtime; run `agrodock fetch-models --tier standard` |
| **UI shows SMILES validation unreachable or HTTP 502** | Backend still initializing/downloading weights, or port `8196` conflict | Check container logs via `docker compose -f deploy/docker-compose.yml logs -f` |
| **Mutation scan reports Wild-Type Residue Mismatch** | PDB numbering offset relative to literature or wrong chain ID | Inspect PDB `ATOM` chain IDs and residue numbers and align mutation string (e.g., `B:G143A`) |
| **Docking completes with `evidence_tier = insufficient` or `hard_blockers`** | PoseBusters geometry violation, off-pocket pose, or excessive ligand strain | **Do not use the pose directly.** Check SDF bond orders/pH 7.4 microstate, and retry closed targets under `--tier standard` or `--tier pro` |
| **Missing CJK glyphs in local fallback PDF** | Minimal container without CJK fonts / headless Playwright | Switch the header to `EN` to export standard Helvetica English PDFs cleanly, or use the interactive HTML report |
