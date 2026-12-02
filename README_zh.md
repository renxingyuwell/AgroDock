# AgroDock

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![AgroBench v1.0](https://img.shields.io/badge/AgroBench%20v1.0-10.6084%2Fm9.figshare.35155708-orange.svg)](https://doi.org/10.6084/m9.figshare.35155708)
[![Docker CPU/GPU](https://img.shields.io/badge/Docker-Fast%20%7C%20Standard%20%7C%20Pro-2496ED.svg)](deploy/docker-compose.yml)

[English](README.md) | 简体中文 · [User Guide (EN)](docs/user_guide_en.md) | [用户指南 (中文)](docs/user_guide_zh.md) · [基准复现套件](benchmarks/agrobench_v1/README.md)

**AgroDock** 是一个物理仲裁驱动的跨模型分子对接与农林靶标互作预测平台，专为作物保护、病虫草害靶标中普遍存在的疏水狭窄通道、催化金属中心、Apo/预测结构口袋闭合、大型二聚体抗药性突变及特殊农药作用机制等难题而设计。系统采用**双层解耦架构**：第一层以无参三维空间共识与显式通道路由统一物理搜索、扩散对接及全原子共折叠引擎（通用底座零退化，并节省 **74.0%** 的二次重型共折叠算力）；第二层以下游独立适配器方式提供 Apo 口袋局部微球诱导契合、田间抗药性突变双轴扫描以及四大农林作用机制物理审计，同时配套硬件分级命令行工具（CLI）与交互式 Web 工作台。

---

## 一、核心创新与双层解耦架构

```text
+---------------------------------------------------------------------------------------------------+
| LAYER 1：通用几何与立体化学仲裁核心（SHA-256 指纹冻结校验）                                        |
|                                                                                                   |
|  受体 + 配体  ---> [多盒物理搜索：P2Rank / Vina-Glue60 / GNINA 3D-CNN]                              |
|               ---> [扩散生成对接：DiffDock-L（Pro 档启用）]                                        |
|               ---> [全原子共折叠：Boltz-2 + 按需门控 Protenix（结合口袋 Cα 局部刚体对齐）]         |
|                                       |                                                           |
|                                       v                                                           |
|                   无参三维空间共识仲裁（Ch0–Ch7）+ ≤0.75 Å 保真微调 + PoseBusters 门控             |
|                                       |                                                           |
|             +-------------------------+-------------------------+                                 |
|             |（常规单蛋白/通用靶标：零退化直通出口）            |（农林专项下游分析链路）          |
|             v                                                   v                                 |
|      合法 3D 构象输出                                 LAYER 2：解耦农林专项适配器                  |
|                                                        ├─ 18.0 Å 局部微球 OpenMM 诱导契合（Apo 救援）|
|                                                        ├─ 抗药性点突变双轴评估（结合微扰 + ESM-2）  |
|                                                        └─ 四大农林机制物理审计                    |
+---------------------------------------------------------------------------------------------------+
```

1. **跨模型通用盲测对接与显式通道路由（通用底座零退化）**
   - 将多盒物理锚点、扩散对接与口袋 Cα 局部对齐后的共折叠结果汇入无参三维共识仲裁（`Ch0–Ch7`），并经 `≤ 0.75 Å` 晶体保真收敛及 PoseBusters 物理合规检查（`AgroTrustGate`）。
   - 在 Boltz-2 交叉验证后，显式规则路由在 **61.2%** 的常规复合物中直接保留物理引擎构象，并将高耗时 Protenix 二次共折叠收敛至 **26.0%** 的冲突难例上，节省 **74.0%** 的 Protenix 算力开销。

2. **局部微球诱导契合（Apo 与预测结构口袋闭合救援）**
   - 针对植物与昆虫靶标晶体稀缺导致的 1–2 Å 侧链内收闭合问题，在验证构象下游挂载 18.0 Å OpenMM 8（`ff14SB` / `OpenFF 2.0.0 Sage` / `GBn2`）局部微球退火模块，结合辅因子硬排斥墙与最多 2 分子跨 `3.85–5.60 Å` 极性间隙的显式 TIP3P 水桥，重新打开闭合结合腔。

3. **全覆盖田间抗药性突变双轴扫描**
   - 采用三层突变微球（5.0 Å 自由弛豫核心、5.0–16.0 Å 谐振约束缓冲壳、>16.0 Å 刚性锁定骨架），融合局部物理/Boltz-2 结合能微扰与 PLIP 极性偏移及有界 ESM-2 进化保守惩罚。
   - 彻底消除共折叠模型在 >700 残基大型二聚体靶标（如 COMT、ALS、ACCase）上的显存溢出盲区，实现 **100.0% 样本全覆盖**，解决 **67.7%** 的同突变跨抗性配体反转判别，并与实验耐药倍数呈现显著单调排序相关性（Spearman *ρ* = **0.557**）。

4. **四大可解释农林作用机制物理审计**
   - **机制 1 · 跨物种选择性**：对比靶标同源物与非靶标哺乳动物/益虫蛋白的互作图谱与介电感知 MM/GBSA 结合窗。
   - **机制 2 · 生理 pH 7.4 微态与螯合识别**：自动执行 `Dimorphite-DL` 质子化/烯醇异构微态枚举，识别二酮/三酮阴离子双齿金属配位（如 HPPD `Fe²⁺`）。
   - **机制 3 · 共价近攻构象（NAC）**：自动定位催化 `Ser/Cys` 三联体（距 `His NE2/ND1 <= 4.2 Å`），按攻击距离（`<= 4.2 Å`）与攻击角门控判别有机磷/氨基甲酸酯共价弹头。
   - **机制 4 · CYP450 代谢软点与植物 GST 解毒**：基于血红素远端轴线聚焦（`r_Fe + 3.2 Å · n̂`）区分 II 型铁配位抑制剂与氧化代谢底物，并支持植物谷胱甘肽转移酶（GST）连续置信评分。

上述计算链路均配套全自动结构前处理（缺失原子/残基修补、催化金属与辅因子保留、基于 `PROPKA3` 的 pH 7.4 位点质子化校正及 `P2Rank` + `fpocket` 双引擎口袋识别）、硬件分级的 `agrodock` CLI 工具以及内置 `3Dmol.js` 交互式 Web 工作台与结构化 HTML/PDF 报告输出。

---

## 二、基准测试核心实测结果（574 例零泄漏测试集）

全部测试在 `PB-Unseen-160`（*n* = 160）与 `AgroBench v1.0`（*n* = 414；包含 `AgroBench-Pose` 82 例、`AgroBench-Mut` 264 例与 `AgroBench-Mech` 68 例）上完成，经全库 MMseqs2 序列去重审计确认零 PDB 实体泄漏（`72.5%` 与 `78.0%` 用例序列一致性 < 30%）。完整冻结数据集归档于 Figshare（[https://doi.org/10.6084/m9.figshare.35155708](https://doi.org/10.6084/m9.figshare.35155708)）。

| 评测维度 / 数据集 | 核心指标 | AgroDock 实测表现 | 外部主流基线对比 |
| :--- | :--- | :---: | :--- |
| **PB-Unseen-160**（*n* = 160） | Top-1 命中率（RMSD ≤ 2.0 Å 且全物理合规） | **84.4%**（**100.0%** 合规） | Boltz-2 `72.5%`（*P* = 0.0013）；DiffDock-L `15.0%`；GNINA `54.4%` |
| **PB-Unseen 低同源子集**（SeqID < 30%, *n* = 116） | Top-1 命中率 | **80.2%** | Boltz-2 `69.8%`（*P* = 0.017） |
| **AgroBench-Pose**（*n* = 82 / 全息 Holo 70） | Top-1 命中率 | **65.9%** / **70.0%** holo | Boltz-2 `56.1%` / `57.1%` holo（*P* = 0.022）；刚性基线 `8.5%–28.0%` |
| **合并盲测构象集**（*n* = 242） | 合并命中率 / 物理合规率 | **78.1%** / **100.0%** | Boltz-2 `66.9%`（*P* = 9.85 × 10⁻⁵）；节省 `74.0%` Protenix 算力 |
| **AgroBench-Mut 盲测**（*n* = 164 / 未见家族 116） | ROC-AUC（100% 覆盖） | **0.692**（Std 档 **0.706**） | 外部基线 `0.531–0.611`；物理兜底挽回 25 例 Boltz-2 爆显存大型二聚体 |
| **跨抗性反转 / 耐药倍数排序**（*n* = 99 / 178） | 反转准确率 / Spearman *ρ* | **67.7%** / **0.557** | 纯序列 ESM-2 `0.0%`（97 例平局）；Boltz-2 *ρ* = `0.175`（*P* = 0.068） |
| **AgroBench-Mech**（*n* = 68，四大机制） | 总体机制判别准确率 | **86.8%**（59/68） | pH 7.4 微态、共价 NAC 与 CYP450/GST 均 **100.0%**；跨物种选择性 `83.3%` |

> **适用域与物理边界透明说明**：AgroDock 面向农林、植物、杂草及病虫害靶标体系设计，不用于替代人类临床药物筛选流程。静态单帧近似无法稳定分辨手性对映体之间极其微小的自由能差（10 对 CIP 对映体命中率 `40.0%`，与全部已测刚性引擎处于同一随机水平），也无法跨越超过 `2.5 Å` 的全局骨架重排；此类难例建议先由 AgroDock 完成高合规初筛与初始复合物组装，再转交显式溶剂分子动力学或 FEP 精确计算。

---

## 三、三档硬件分级与实测性能

所有运行档位共用同一份 SHA-256 冻结物理核心算法：

| 运行档位 | 适用硬件门槛 | 核心算法能力 | 实测净磁盘占用 | 盲测基准精度与典型耗时 |
| :--- | :--- | :--- | :---: | :--- |
| **AgroDock-Fast** | 普通个人电脑 / 纯 CPU（0 GB 显存，16 GB+ 内存） | 零 PyTorch / 零共折叠硬依赖；P2Rank + 多盒保守物理搜索 + 3D-CNN 精选 + PoseBusters 物理修复 + 抗药性快评 + 四大机制基础审计 | 约 `4.0 GB` | 合并盲测 `56.2%`（`99.2%` 合规）；对接 `13.9 s/例`，突变 `3.8 s/对` |
| **AgroDock-Standard** | 单卡科研工作站（≥ 12 GB 显存，32 GB+ 内存） | 物理底座 + Boltz-2 共折叠共识仲裁 + ESM-2 催化进化与双轴抗药性评分 | 约 `15.5 GB` | 合并盲测 `74.4%`（农林集 `65.9%`）；对接 `145.6 s/例`，突变 `8.4 s/对` |
| **AgroDock-Pro** | 高性能 GPU 工作站（≥ 20 GB 显存，64 GB+ 内存） | 完整物理底座 + DiffDock-L + Boltz-2 + 按需 Protenix 四路线 Ch0–Ch7 共识 + 18.0 Å OpenMM 局部微球诱导契合 + 完整四大机制审计 | 约 `21.0 GB` | 通用集 **`84.4%`** / 农林集 **`65.9%`** / 合并 **`78.1%`**；四大机制 **`86.8%`** |

---

## 四、安装与快速开始

首先克隆代码仓库并进入项目根目录：

```bash
git clone https://github.com/renxingyuwell/AgroDock.git
cd AgroDock
```

| 操作系统 / 场景 | 推荐方式 | 命令 | 备注 |
| :--- | :--- | :--- | :--- |
| **Linux / macOS（个人机 & GPU 工作站）** | **Docker 默认优先**（无 Docker 时自动转免 Root 原生模式） | `bash scripts/install.sh --tier fast` | 有 ≥12 GB / ≥20 GB NVIDIA GPU 可换 `--tier standard` 或 `--tier pro` |
| **Windows 10 / 11** | PowerShell 一键引导（Docker Desktop 或 WSL2） | `powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -Tier fast` | 就绪后自动打开 `http://127.0.0.1:3034/` |
| **高校无 Root 超算集群（HPC / Slurm）** | **Apptainer / Singularity** 复用镜像，或免 Root 原生直装 | `apptainer pull agrodock-fast.sif docker://ghcr.io/renxingyuwell/agrodock:fast`<br>或 `bash scripts/install.sh --native --tier fast` | 原生模式自动引导免 Root `micromamba` 并将引擎隔离至 `~/.agrodock/venvs/` |
| **镜像网络加速** | 传入 GitHub 镜像前缀 | `AGRODOCK_MIRROR_PREFIX=https://<mirror-host>/ bash scripts/install.sh --tier fast` | 适用于受限网络下的容器首次拉取权重与原生直装 |

### 方案 A：Docker Compose 一键启动（宿主机零 Python 依赖）

`Fast` 档镜像已在 `/opt/agrodock/tools` 内置 GNINA v1.3.2 与 P2Rank v2.5.1（不会被 `/data` 持久化卷挂载遮蔽）；`Standard` / `Pro` 档容器首次启动时由 [`docker-entrypoint.sh`](deploy/docker-entrypoint.sh) 自动按需下载模型权重至 `~/.agrodock`（或 `$AGRODOCK_HOME`）：

```bash
# 1. 普通电脑 / macOS / Windows（Fast 档，纯 CPU）：
DOCKER_BUILDKIT=1 docker compose -f deploy/docker-compose.yml --profile fast up -d --build

# 2. 单卡 GPU 工作站（>= 12 GB 显存，Standard 档）：
DOCKER_BUILDKIT=1 docker compose -f deploy/docker-compose.yml --profile standard up -d --build

# 3. 高显存旗舰服务器（>= 20 GB 显存，Pro 档）：
DOCKER_BUILDKIT=1 docker compose -f deploy/docker-compose.yml --profile pro up -d --build
```

启动后访问 `http://127.0.0.1:3034/` 即可进入 Web 工作台（内置参考手册位于 `/agrodock/manual`，FastAPI 接口文档位于 `http://127.0.0.1:8196/docs`）。

### 方案 B：无 Root 超算 Apptainer / 免 Docker 本地直装

`ghcr.io/renxingyuwell/agrodock:fast` / `:standard` / `:pro` 预构建容器镜像在首个正式 Release（`v1.0.0`）发布后即可直接拉取：

```bash
# 方式 B1（超算推荐）：用 Apptainer 拉取并运行预构建镜像（免 Root）
apptainer pull agrodock-fast.sif docker://ghcr.io/renxingyuwell/agrodock:fast
apptainer exec --bind ./agrodock_data:/data agrodock-fast.sif python -m agrodock.cli doctor

# 方式 B2（免 Docker 本地直装）：原生模式自动引导 micromamba 与隔离 venv
bash scripts/install.sh --native --tier fast
bash scripts/start.sh --open
```

### 方案 C：命令行 `agrodock` CLI（生信流程与批量脚本）

请在原生安装环境或执行 `pip install -e .` 后的环境中运行（亦可通过 `python -m agrodock.cli` 调用），支持 7 个子命令：`doctor`、`profiles`、`fetch-models`、`dock`、`mutate`、`audit`、`serve`。

```bash
# 1. 检测本地硬件、引擎状态与冻结模块 SHA-256 完整性：
agrodock doctor

# 2. 使用内置 HPPD (5YWG) 示范案例试跑单分子对接（纯 CPU ~14 s 即达亚埃级命中）：
#    默认输出 Top-1 SDF 与汇总 JSON；加 --report 同步生成规范 HTML 与 PDF 报告
agrodock dock \
  -r assets/demos/docking_5ywg/receptor.pdb \
  -l assets/demos/docking_5ywg/start.sdf \
  -o ./out_5ywg --tier fast --cpu --report

# 3. 使用内置 Cytb Qo 案例执行抗药性突变扫描（支持 HTML/Markdown 报告导出，`--lang zh|en`）：
agrodock mutate \
  -r assets/demos/mut_cytb_azo/cytb_matched_wt.pdb \
  -p assets/demos/mut_cytb_azo/wt_fixed_pose.sdf \
  -m A:G143A,A:F129L --tier fast \
  --lang zh --report-html ./mut_report.html --report-md ./mut_report.md

# 4. 使用内置 DmAChE + 对氧磷执行共价近攻物理审计（支持 HTML/Markdown 报告导出，`--lang en|zh`）：
agrodock audit --pillar covalent \
  -r assets/demos/mech_3_covalent/dmache_6xyu.pdb \
  -l assets/demos/mech_3_covalent/paraoxon.sdf \
  --lang en --report-html ./audit_cov_en.html
```

---

## 五、内置 7 类农林示范案例

源码仓库已内置 7 套完整示范结构（位于 [`assets/demos/`](assets/demos)），可通过 CLI 或 Web 工作台直接加载运行：

1. **快速通用示范（纯 CPU 首选）**：拟南芥 `HPPD (5YWG)` + 硝磺草酮（Mesotrione，Fast 档 ~14 s 达 `0.70 Å` 亚埃级命中）
2. **高难双亚基示范（推荐 Standard/Pro）**：拟南芥 `ALS (1YBH)` + `FAD/Mg²⁺` + 氯嘧磺隆
3. **田间抗药性突变扫描**：细胞色素 `bc1 (Cytb Qo)` + 嘧菌酯（`G143A` 强抗 vs `F129L` 中抗）
4. **机制 1 · 跨物种选择性**：吡虫啉对昆虫同源受体 `AChBP (2ZJU)` vs 人源 `α4β2 nAChR (5KXI)`
5. **机制 2 · 生理 pH 微态辨识**：`HPPD (5YWG)` + 硝磺草酮去质子化烯醇阴离子 vs 中性二酮对照
6. **机制 3 · 共价反应近攻**：果蝇 `DmAChE (6XYU)` + 有机磷对氧磷共价近攻几何审计
7. **机制 4 · 代谢软点与抑制**：`CYP3A4 (1TQN)` + 溴氰菊酯代谢软点（SOM）判别

---

## 六、目录结构与自检

- [`agrodock/`](agrodock)：独立 CLI（`cli.py`）、FastAPI 服务（`server.py`）与运行时/冻结校验（`runtime.py`, `profiles.py`）
- [`core/`](core) & [`FREEZE_MANIFEST.json`](FREEZE_MANIFEST.json)：4 个核心物理与共识模块冻结镜像及 SHA-256 指纹清单
- [`backend/`](backend)：单分子对接、结构前处理、PLIP 子进程 XML 解析、四大机制审计与 HTML/PDF 报告生成后端
- [`frontend/`](frontend)：独立 Next.js + React + `3Dmol.js` 工作台源码与内置 `/agrodock/manual`
- [`docs/`](docs)：中英文用户指南（[`docs/user_guide_zh.md`](docs/user_guide_zh.md)、[`docs/user_guide_en.md`](docs/user_guide_en.md)）
- [`assets/demos/`](assets/demos)：7 类农林靶标示范结构资产
- [`benchmarks/agrobench_v1/`](benchmarks/agrobench_v1)：AgroBench v1.0 复现套件、无泄漏划分清单、评测与绘图脚本及源数据（574 例完整冻结数据集已归档于 Figshare：[`10.6084/m9.figshare.35155708`](https://doi.org/10.6084/m9.figshare.35155708)）
- [`deploy/`](deploy) & [`scripts/`](scripts)：Docker Compose、Dockerfile、入口脚本（`docker-entrypoint.sh`）、Pixi 与安装/启动脚本
- [`LICENSE`](LICENSE) & [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)：MIT 开源协议、第三方软件与权重许可清单及 GPL 子进程隔离声明
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) & [`.github/workflows/docker-publish.yml`](.github/workflows/docker-publish.yml)：自动化静态红线审计、冻结校验、前端编译与三档 GHCR 镜像发布工作流

在已配置的 AgroDock Python 环境中运行全链路自检（核验 4/4 核心冻结模块 SHA-256、GPL 子进程隔离、API/CLI 契约与 7 例内置示范数据）：

```bash
CUDA_VISIBLE_DEVICES="" python3 scripts/verify_agrodock_standalone.py
```

---

## 七、引用与开源协议

- **软件协议**：本项目代码基于 [MIT License](LICENSE) 开源；所有第三方引擎与库均在隔离环境或子进程边界下按各自上游协议合规调用（详见 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)）。
- **基准数据集**：基于 CC BY 4.0 协议归档于 Figshare（[https://doi.org/10.6084/m9.figshare.35155708](https://doi.org/10.6084/m9.figshare.35155708)）。
- **引用格式**（完整元数据见 [`CITATION.cff`](CITATION.cff)）：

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
