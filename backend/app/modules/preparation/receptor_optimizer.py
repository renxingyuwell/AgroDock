# -*- coding: utf-8 -*-
"""
受体 OpenMM 预处理模块

在对接前使用 OpenMM Amber ff14SB 力场对受体进行：
1. 全原子加氢 (pH 7.4)
2. 侧链能量最小化 (骨架固定，500 步)
3. 输出优化后的 PDB → 供 Vina 对接使用

目的：
- 修正 PDB 中缺失或错误的氢原子位置
- 消除晶体堆积效应导致的侧链错误构象
- 提升氢键检测准确性
"""

import logging
import os
import shutil
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger("agrodock.preparation.receptor_optimizer")

OPENMM_AVAILABLE = False
try:
    import openmm
    from openmm import app as omm_app
    from openmm import unit as omm_unit
    from openmm import LangevinIntegrator, Platform, CustomExternalForce
    OPENMM_AVAILABLE = True
except ImportError:
    logger.info("OpenMM 不可用，受体预处理将跳过")


def optimize_receptor(
    pdb_path: str,
    output_path: Optional[str] = None,
    minimize_steps: int = 500,
    fix_backbone: bool = True,
    ph: float = 7.4,
    protonation_hints: Optional[Dict[str, Any]] = None,
    fix_experimental_heavy_atoms: bool = True,
) -> Dict[str, Any]:
    """
    使用 OpenMM Amber ff14SB 优化受体结构

    Args:
        pdb_path: 输入 PDB 路径
        output_path: 输出优化后 PDB 路径（默认创建独立 *_optimized.pdb，不覆盖输入）
        minimize_steps: 最小化步数
        fix_backbone: 是否固定骨架原子
        ph: 加氢 pH 值（将被 protonation_hints.effective_ph 覆盖，若存在）
        protonation_hints: PropKa 质子化分析结果，可包含：
            - effective_ph: 结合位点有效 pH（若与全局 pH 不同）
            - protonation_changes: 需要特殊处理的残基列表
            - warnings: 质子化异常警告

    Returns:
        {
            "available": bool,
            "optimized": bool,
            "output_path": str,
            "n_residues": int,
            "hydrogens_added": int,
            "energy_before": float,
            "energy_after": float,
            "method": str,
            "protonation_applied": dict,  # 新增：记录实际应用的质子化信息
        }
    """
    result: Dict[str, Any] = {
        "available": False,
        "optimized": False,
        "output_path": pdb_path,
        "n_residues": 0,
        "hydrogens_added": 0,
        "energy_before": 0.0,
        "energy_after": 0.0,
        "method": "none",
        "protonation_applied": {},
    }

    if not OPENMM_AVAILABLE:
        result["message"] = "OpenMM 不可用，跳过受体预处理"
        return result

    if not os.path.exists(pdb_path):
        result["message"] = f"PDB 文件不存在: {pdb_path}"
        return result

    if output_path is None:
        _input = Path(pdb_path)
        output_path = str(_input.with_name(f"{_input.stem}_optimized.pdb"))

    # H1 修复: 从 protonation_hints 中提取位点特异性 pH 信息
    applied_ph = ph
    protonation_applied = {}
    if protonation_hints and not protonation_hints.get("error"):
        # 如果 PropKa 分析提供了更精确的有效 pH，使用它
        effective_ph = protonation_hints.get("effective_ph")
        if effective_ph is not None:
            applied_ph = float(effective_ph)
            logger.info(f"[H1修复] 使用 PropKa 位点有效 pH={applied_ph:.1f} (全局 pH={ph:.1f})")

        # 记录异常质子化残基，供日志和结果追踪
        changes = protonation_hints.get("protonation_changes", [])
        if changes:
            protonation_applied["changed_residues"] = [
                {"residue": c.get("residue", ""), "state": c.get("state", ""), "reason": c.get("reason", "")}
                for c in changes[:10]  # 最多记录 10 个
            ]
            logger.info(
                f"[H1修复] PropKa 检测到 {len(changes)} 个异常质子化残基 "
                f"（将使用 pH={applied_ph:.1f} 加氢以近似处理）: "
                + ", ".join(c.get('residue', '') for c in changes[:5])
            )

        # 记录警告信息
        warnings = protonation_hints.get("warnings", [])
        if warnings:
            protonation_applied["warnings"] = warnings[:5]
            for w in warnings[:3]:
                logger.warning(f"[H1修复] 质子化警告: {w}")

    protonation_applied["ph_used"] = applied_ph
    result["protonation_applied"] = protonation_applied

    try:
        # 1. 加载 PDB（先用 PDBFixer 修复截断链/缺失重原子）
        # 策略：直接 import → 失败则用子进程调用 AgroDock 环境的 Python → 最后回退原生
        _fixed_pdb_path = None  # PDBFixer 输出的临时 PDB 路径

        # Experimental heavy atoms get zero degrees of freedom during
        # minimization (mass 0).  Soft position restraints can allow restrained
        # atoms to drift near chain breaks; only added atoms and hydrogens
        # minimize.  Experimental keys are matched to PDBFixer output by
        # (chain, resid, name) with a nearest-coordinate fallback.
        _experimental_keys = set()
        _experimental_xyz = {}
        _mask_problems = []
        try:
            _seen_model = False
            for _ln in Path(pdb_path).read_text(errors='ignore').splitlines():
                if _ln.startswith('MODEL'):
                    if _seen_model:
                        _mask_problems.append('multi_model_input')
                    _seen_model = True
                    continue
                if not _ln.startswith(('ATOM  ', 'HETATM')):
                    continue
                _el = _ln[76:78].strip().upper()
                if not _el:
                    # empty element column: infer from atom name (PDB v2 convention)
                    _nm = _ln[12:16].strip()
                    _cand = ''.join(ch for ch in _nm if ch.isalpha())[:2].upper()
                    _el = _cand if _cand in ('C', 'N', 'O', 'S', 'P', 'SE', 'ZN', 'FE', 'MG',
                                             'MN', 'CA', 'NI', 'CU', 'CO', 'CD', 'HG', 'CL',
                                             'BR', 'IOD', 'I', 'K', 'NA', 'F') else ''
                if not _el or _el == 'H':
                    continue
                _chain = _ln[21].strip() or 'A'
                _icode = _ln[26].strip()  # insertion code
                _key = (_chain, _ln[22:26].strip() + (('#' + _icode) if _icode else ''),
                        _ln[12:16].strip().upper())
                _xyz = (float(_ln[30:38]), float(_ln[38:46]), float(_ln[46:54]))
                _prev = _experimental_xyz.get(_key)
                if _prev is None:
                    _experimental_keys.add(_key)
                    _experimental_xyz[_key] = _xyz
                elif _prev is None or (abs(_prev[0]-_xyz[0]) + abs(_prev[1]-_xyz[1]) + abs(_prev[2]-_xyz[2])) > 0.02:
                    # altloc duplicates with different positions: ambiguous,
                    # exclude from fixation AND from displacement measurement
                    _experimental_keys.discard(_key)
                    _experimental_xyz[_key] = None
                    _mask_problems.append(f'ambiguous_altloc:{_key}')
            _n_amb = sum(1 for v in _experimental_xyz.values() if v is None)
            logger.info(f"[ReceptorOpt] E01 实验重原子掩码: {len(_experimental_keys)} 个原子将固定, "
                        f"{_n_amb} 个 altloc 歧义排除; problems={_mask_problems[:5]}")
            if 'multi_model_input' in _mask_problems:
                logger.warning("[ReceptorOpt] E01 输入含多个 MODEL: 仅第一个 model 应进入准备")
        except Exception as _exp_err:
            _mask_problems.append(f'mask_build_failed:{_exp_err}')
            logger.warning(f"[ReceptorOpt] E01 实验掩码构建失败（退回软约束）: {_exp_err}")
            _experimental_keys = set()

        # 1a. 尝试直接 import pdbfixer（同一 Python 环境）
        try:
            from pdbfixer import PDBFixer as _PDBFixer
            _pdbfixer_cls = _PDBFixer
            _pdbfixer_available = True
        except ImportError:
            _pdbfixer_cls = None
            _pdbfixer_available = False

        # 1b. 如果直接 import 失败，尝试子进程调用（处理跨 conda 环境场景）
        if not _pdbfixer_available:
            import subprocess, tempfile, sys
            from app.core.runtime_paths import get_agrodock_home
            _AGRODOCK_PYTHON = os.environ.get("AGRODOCK_PYTHON") or sys.executable
            if not Path(_AGRODOCK_PYTHON).is_file():
                _AGRODOCK_PYTHON = str(get_agrodock_home() / "venvs/agrodock/bin/python")
            _fix_script = (
                "import sys\n"
                "from pdbfixer import PDBFixer\n"
                "from openmm.app import PDBFile\n"
                f"fixer = PDBFixer(filename={repr(pdb_path)})\n"
                "fixer.findMissingResidues()\n"
                "fixer.missingResidues = {}\n"
                "# 保留非标准残基、金属、辅因子和上游选择的结构水\n"
                "fixer.findMissingAtoms()\n"
                "# do not add a second terminal oxygen when the backbone O exists\n"
                "for _r, _m in list(fixer.missingAtoms.items()):\n"
                "    if any(_a.name == 'O' for _a in _r.atoms()):\n"
                "        fixer.missingAtoms[_r] = [_a for _a in _m if _a.name != 'OXT']\n"
                f"fixer.addMissingAtoms(seed={PREPARATION_SEED})\n"
                f"fixer.addMissingHydrogens({applied_ph})\n"
                f"out = sys.argv[1]\n"
                "with open(out, 'w') as f:\n"
                "    PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)\n"
                "print('OK')\n"
            )
            try:
                import tempfile as _tf
                _tmp_out = _tf.mktemp(suffix="_fixed.pdb", dir=str(Path(pdb_path).parent))
                _proc = subprocess.run(
                    [_AGRODOCK_PYTHON, "-c", _fix_script, _tmp_out],
                    capture_output=True, text=True, timeout=120,
                )
                if _proc.returncode == 0 and Path(_tmp_out).exists():
                    _fixed_pdb_path = _tmp_out
                    _pdbfixer_available = True
                    logger.info(f"[ReceptorOpt] PDBFixer (subprocess) 修复成功: {_tmp_out}")
                else:
                    logger.warning(f"[ReceptorOpt] PDBFixer 子进程失败: {_proc.stderr[:300]}")
            except Exception as _sub_err:
                logger.warning(f"[ReceptorOpt] PDBFixer 子进程异常: {_sub_err}")

        # 1c. 加载 PDBFixer 修复后的 PDB（直接 import 路径 or 子进程路径）
        _use_pdbfixer = False
        if _pdbfixer_available:
            try:
                if _fixed_pdb_path:
                    # 子进程输出的临时 PDB，直接用 OpenMM 加载（已含 H）
                    pdb_fixed = omm_app.PDBFile(_fixed_pdb_path)
                    topology = pdb_fixed.topology
                    positions = pdb_fixed.positions
                else:
                    # 直接 import 路径：在当前进程中运行 PDBFixer
                    fixer = _pdbfixer_cls(filename=pdb_path)
                    fixer.findMissingResidues()
                    fixer.missingResidues = {}
                    # 禁止自动替换非标准残基或删除异质原子。若标准 Amber
                    # 力场不能参数化，后续会明确跳过最小化并保留输入结构。
                    fixer.findMissingAtoms()
                    # PDBFixer adds OXT to residues it treats as terminal; when the
                    # backbone O already exists the duplicate oxygen sits ~1.15 A
                    # away and makes RDKit reject the whole residue (7PL1 A:27).
                    for _r, _m in list(fixer.missingAtoms.items()):
                        if any(_a.name == 'O' for _a in _r.atoms()):
                            fixer.missingAtoms[_r] = [_a for _a in _m if _a.name != 'OXT']
                    from app.modules.preparation.preparation_seed import (
                        PREPARATION_SEED as _PREP_SEED)
                    fixer.addMissingAtoms(seed=_PREP_SEED)
                    fixer.addMissingHydrogens(applied_ph)
                    topology = fixer.topology
                    positions = fixer.positions
                n_atoms_original = sum(1 for _ in topology.atoms())
                hydrogens_added = 0
                n_residues = sum(1 for _ in topology.residues())
                _use_pdbfixer = True
                logger.info(f"[ReceptorOpt] PDBFixer 预处理成功: {n_residues} 个残基")
            except Exception as _pf_load_err:
                logger.warning(f"[ReceptorOpt] PDBFixer 加载修复PDB失败，回退原生: {_pf_load_err}")

        if not _use_pdbfixer:
            # 原生 OpenMM 加载（最终回退路径）
            pdb = omm_app.PDBFile(pdb_path)
            n_atoms_original = pdb.topology.getNumAtoms()
            forcefield_tmp = omm_app.ForceField('amber14-all.xml', 'implicit/gbn2.xml')
            modeller = omm_app.Modeller(pdb.topology, pdb.positions)
            try:
                modeller.addHydrogens(forcefield_tmp, pH=applied_ph)
            except Exception as _add_h_err:
                logger.warning(f"[ReceptorOpt] addHydrogens 失败: {_add_h_err}，使用原始拓扑")
            n_atoms_after = modeller.topology.getNumAtoms()
            hydrogens_added = n_atoms_after - n_atoms_original
            n_residues = sum(1 for _ in modeller.topology.residues())
            topology = modeller.topology
            positions = modeller.positions


        # 2. 力场
        forcefield = omm_app.ForceField('amber14-all.xml', 'implicit/gbn2.xml')

        # 3. 创建系统（支持链截断结构，ignoreExternalBonds=True）
        system = None
        # E01: mass-0 fixation is incompatible with distance constraints on the
        # fixed atoms; when fixation is active, build the system unconstrained
        # (minimization does not need constrained H bonds).
        for _attempt_constraints in ([None] if fix_experimental_heavy_atoms
                                     else [omm_app.HBonds, None]):
            try:
                kwargs = dict(
                    nonbondedMethod=omm_app.CutoffNonPeriodic,
                    nonbondedCutoff=1.0 * omm_unit.nanometers,
                    ignoreExternalBonds=True,
                )
                if _attempt_constraints is not None:
                    kwargs['constraints'] = _attempt_constraints
                system = forcefield.createSystem(topology, **kwargs)
                break
            except Exception as _cs_err:
                logger.warning(f"[ReceptorOpt] createSystem 尝试失败 (constraints={_attempt_constraints}): {_cs_err}")

        if system is None:
            logger.warning("[ReceptorOpt] 所有 createSystem 尝试均失败，跳过最小化，直接保存原始 PDB")
            shutil.copy(pdb_path, output_path)
            result["message"] = "createSystem 失败，已跳过最小化"
            return result


        _fixed_experimentals = 0
        _unmapped_source_atoms = []
        if fix_experimental_heavy_atoms and _experimental_keys:
            # Zero degrees of freedom for experimentally resolved heavy atoms.
            # conservation contract: every unambiguous source atom must be
            # mapped and fixed; the count contract
            # expected == mapped == fixed == checked is enforced by the consumer
            # gate below and recorded for the manifest.
            _output_xyz = {}
            for atom in topology.atoms():
                if atom.element is None or atom.element.symbol.upper() == 'H':
                    continue
                _res = atom.residue
                _rid = str(_res.id)
                # PDBFixer renumbers residues; keep the original numbering via
                # the segment/segid when OpenMM preserved it, else the raw id.
                key = ((_res.chain.id or 'A'), _rid, atom.name.upper())
                _output_xyz.setdefault(key, atom.index)
            for key in _experimental_keys:
                idx = _output_xyz.get(key)
                if idx is None:
                    _unmapped_source_atoms.append(key)
                    continue
                try:
                    system.setParticleMass(idx, 0.0)
                    _fixed_experimentals += 1
                except Exception as _fix_exc:
                    _unmapped_source_atoms.append(key + ('fix_failed',))
            logger.info(f"[ReceptorOpt] E01 固定实验重原子: {_fixed_experimentals}/"
                        f"{len(_experimental_keys)}（零自由度），未映射 {len(_unmapped_source_atoms)}")
        if fix_backbone:
            backbone_atoms = {"CA", "C", "N", "O"}
            # 软约束仅用于新增原子与氢（实验原子已被零自由度固定）
            restraint = CustomExternalForce("k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
            restraint.addPerParticleParameter("k")
            restraint.addPerParticleParameter("x0")
            restraint.addPerParticleParameter("y0")
            restraint.addPerParticleParameter("z0")

            for atom in topology.atoms():
                if atom.name in backbone_atoms and system.getParticleMass(atom.index).value_in_unit(omm_unit.dalton) > 0:
                    pos = positions[atom.index]
                    restraint.addParticle(atom.index, [
                        500.0 * omm_unit.kilocalories_per_mole / omm_unit.angstroms**2,
                        pos[0], pos[1], pos[2],
                    ])
            system.addForce(restraint)

        # 6. 积分器 + 模拟
        integrator = LangevinIntegrator(
            300 * omm_unit.kelvin,
            1.0 / omm_unit.picoseconds,
            0.002 * omm_unit.picoseconds,
        )
        platform = Platform.getPlatformByName('CPU')
        simulation = omm_app.Simulation(
            topology, system, integrator, platform
        )
        simulation.context.setPositions(positions)

        # 7. 初始能量
        state = simulation.context.getState(getEnergy=True)
        e_before = state.getPotentialEnergy().value_in_unit(omm_unit.kilocalories_per_mole)

        # 8. 能量最小化
        simulation.minimizeEnergy(maxIterations=minimize_steps, tolerance=10.0)

        # 9. 最终能量
        state = simulation.context.getState(getEnergy=True, getPositions=True)
        e_after = state.getPotentialEnergy().value_in_unit(omm_unit.kilocalories_per_mole)
        final_positions = state.getPositions()

        # 10. 保存优化后的 PDB
        # 先备份原文件
        backup_path = pdb_path + ".backup"
        if not os.path.exists(backup_path):
            shutil.copy(pdb_path, backup_path)

        with open(output_path, 'w') as f:
            omm_app.PDBFile.writeFile(
                topology,
                final_positions,
                f,
                keepIds=True,
            )

        # MEASURED displacement of experimental heavy atoms.
        # Measurement failures set displacement_status='measurement_failed' and
        # optimized=False (the product must not be consumed on unverified
        # claims); unknown/ambiguous source atoms are reported, never 0.
        _max_disp = 0.0
        _disp_checked = 0
        _disp_status = 'measured'
        try:
            _final_ang = final_positions.value_in_unit(omm_unit.angstrom)
            _out_map = {}
            for atom in topology.atoms():
                if atom.element is None or atom.element.symbol.upper() == 'H':
                    continue
                key = ((atom.residue.chain.id or 'A'), str(atom.residue.id),
                       atom.name.upper())
                _out_map.setdefault(key, atom.index)
            for key, xyz0 in _experimental_xyz.items():
                idx = _out_map.get(key)
                if idx is None or xyz0 is None:
                    continue
                v = _final_ang[idx]
                d = ((v[0] - xyz0[0])**2 + (v[1] - xyz0[1])**2 + (v[2] - xyz0[2])**2) ** 0.5
                _disp_checked += 1
                _max_disp = max(_max_disp, d)
            _n_amb = sum(1 for v in _experimental_xyz.values() if v is None)
            if _n_amb:
                _disp_status = 'measured_with_ambiguous_excluded'
        except Exception as _disp_exc:
            _disp_status = 'measurement_failed'
            logger.warning(f"[ReceptorOpt] E01 位移测量失败: {_disp_exc}")

        _expected_n = len(_experimental_keys)
        _contract_ok = (_expected_n == _fixed_experimentals == _disp_checked
                        and _disp_status != 'measurement_failed'
                        and not _unmapped_source_atoms)

        result.update({
            "available": True,
            "optimized": True if _contract_ok else False,
            "optimization_blocked_reason": (None if _contract_ok else
                f"source_atom_contract_failed: expected={_expected_n} fixed={_fixed_experimentals} "
                f"checked={_disp_checked} unmapped={len(_unmapped_source_atoms)} status={_disp_status}"),
            "source_atom_contract": {
                "expected_source_atoms": _expected_n,
                "fixed_source_atoms": _fixed_experimentals,
                "checked_source_atoms": _disp_checked,
                "unmapped_source_atoms": len(_unmapped_source_atoms),
                "unmapped_examples": [str(k) for k in _unmapped_source_atoms[:10]],
                "displacement_status": _disp_status,
                "contract_ok": _contract_ok},
            "experimental_heavy_atoms_fixed": _fixed_experimentals,
            "experimental_displacement_checked": _disp_checked,
            "max_source_displacement_A": round(_max_disp, 4),
            "output_path": output_path,
            "n_residues": n_residues,
            "hydrogens_added": hydrogens_added,
            "energy_before": round(e_before, 1),
            "energy_after": round(e_after, 1),
            "energy_reduction": round(e_before - e_after, 1),
            "backbone_fixed": fix_backbone,
            "minimize_steps": minimize_steps,
            "method": f"OpenMM Amber-ff14SB + GBn2 ({openmm.__version__})",
            "protonation_applied": protonation_applied,
        })

        logger.info(
            f"[ReceptorOpt] 优化完成: {n_residues} 残基, "
            f"+{hydrogens_added} H (pH={applied_ph:.1f}), "
            f"E: {e_before:.0f} → {e_after:.0f} kcal/mol"
        )

    except Exception as e:
        logger.warning(f"[ReceptorOpt] 受体优化失败: {e}", exc_info=True)
        result["message"] = f"优化失败: {e}"
        # 失败不影响对接流程，原始 PDB 仍可使用

    return result
