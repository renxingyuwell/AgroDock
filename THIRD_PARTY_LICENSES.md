# Third-Party Software and Pretrained Model Licenses

AgroDock source code, web workbench, and evaluation orchestration scripts are released under the **MIT License** (see [LICENSE](LICENSE)). This repository **does not bundle or redistribute third-party binaries or pretrained neural weights**. All external engines and models are installed directly from their upstream sources via `scripts/fetch_models.py`, `scripts/install.sh`, Pixi, or container build definitions under their respective upstream licenses.

## 1. Third-Party Components, Versions, and Isolation Boundaries

| Component / Model | Version | Upstream License | Execution Boundary | Upstream Citation |
| :--- | :--- | :--- | :--- | :--- |
| AutoDock Vina | v1.2.5 | Apache-2.0 | Isolated external CLI binary subprocess | Trott & Olson, *J. Comput. Chem.* (2010) |
| GNINA | v1.3.2 | Apache-2.0 | Isolated external CLI binary subprocess | McNutt et al., *J. Cheminform.* (2025) |
| DiffDock-L | v1.1-L | MIT | Isolated environment subprocess | Corso et al., *ICLR* (2023) |
| InterFormer | v0.2 | Apache-2.0 | Isolated environment subprocess (optional baseline) | Lai et al., *Nat. Commun.* (2024) |
| Boltz-2 | v2.2.1 | MIT | Isolated environment subprocess + upstream weights | Passaro et al., *bioRxiv* (2025) |
| Protenix | v2.0.0 | Apache-2.0 | Isolated environment subprocess + upstream weights | Chen et al., *bioRxiv* (2025) |
| P2Rank | v2.5.1 | MIT | Isolated Java CLI subprocess | Krivák & Hoksza, *J. Cheminform.* (2018) |
| fpocket | v4.x | MIT | Optional isolated external CLI subprocess | Le Guilloux et al., *BMC Bioinformatics* (2009) |
| OpenMM | v8.4.0 | MIT (Core) / LGPL (CUDA/OpenCL) | Standard Python dynamic library call | Eastman et al., *J. Phys. Chem. B* (2024) |
| OpenFF Toolkit | v0.18.0 | MIT | Standard Python dynamic library call | Boothroyd et al., *J. Chem. Theory Comput.* (2023) |
| PDBFixer | v1.12.0 | MIT | Standard Python dynamic library call | OpenMM / SimTK |
| RDKit | v2023.9.6 | BSD-3-Clause | Standard Python dynamic library call | RDKit Community |
| PoseBusters | v0.3.1 / v0.6.5 | BSD | Isolated validation virtualenv subprocess | Buttenschoen et al., *Chem. Sci.* (2024) |
| PROPKA | v3.5.1 | LGPL-2.1 | CLI / Python dynamic import | Søndergaard / Jensen Group |
| Dimorphite-DL | v2.0.2 | Apache-2.0 | Standard Python dynamic library call | Ropp et al., *J. Cheminform.* (2019) |
| Meeko | v0.7.1 | LGPL-2.1 | Standard Python dynamic library call | Forli Lab |
| xTB (GFN2-xTB) | conda-forge | LGPL-3.0 | Isolated external CLI subprocess (`Pro` optional QM) | Bannwarth et al., *WIREs Comput. Mol. Sci.* (2021) |
| ESM-2 650M (`fair-esm`) | v2.0.0 | MIT | Upstream weights loaded under MIT license | Lin et al., *Science* (2023) |
| **PLIP** | **v3.0.0** | **GPL-2.0-only** | **External CLI subprocess (`plip -x -O`) + XML I/O only; zero in-process import** | Adasme et al., *Nucleic Acids Res.* (2021) |
| **Open Babel** | **v3.1.1** | **GPL-2.0** | **External `obabel` CLI subprocess only; zero static or dynamic linking** | O'Boyle et al., *J. Cheminform.* (2011) |
| MMseqs2 | v13.45111 | GPL-3.0 (v16+ MIT) | External binary subprocess (benchmark sequence audit only) | Steinegger & Söding, *Nat. Biotechnol.* (2017) |

## 2. GPL Process-Isolation Policy

To prevent license compatibility conflicts between AgroDock's **MIT** license and **GPL-2.0-only / GPL-2.0** tools (`PLIP` and `Open Babel`), the AgroDock codebase contains **zero in-process Python imports or C-level linking** to `plip`, `openbabel`, or `pybel`. All invocations run in isolated external OS subprocesses via standard file / XML / stdout exchange, and this isolation boundary is continuously verified in GitHub Actions CI.

## 3. Container Image Distribution Notice

Prebuilt Docker images defined under `deploy/Dockerfile.fast` and `deploy/Dockerfile.gpu` install unmodified upstream packages directly from Debian APT and `conda-forge` repositories (including GPL-licensed `openbabel` and `plip` installed into an isolated CLI environment). Corresponding upstream source packages are available directly from Debian and `conda-forge` channels under their respective open-source licenses.
