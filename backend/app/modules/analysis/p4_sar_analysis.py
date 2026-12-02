# -*- coding: utf-8 -*-
"""
P4 高级分析与 SAR 模块 (Advanced Analysis and SAR)

提供结合模式分类、SAR 提示生成和 ADMET 风险增强功能。

功能列表:
- P4.1 结合模式分类：基于相互作用指纹的构象聚类
- P4.2 SAR 提示生成：基于相互作用分析的结构优化建议
- P4.3 ADMET 风险预警：PAINS 和毒性基团检测
"""

import logging
from typing import Dict, Any, Optional, List, Tuple, Set
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ==================== P4.1 结合模式分类 ====================

@dataclass
class BindingMode:
    """结合模式"""
    mode_id: str  # e.g., "A", "B", "C"
    pose_indices: List[int]
    representative_pose: int
    contact_residues: Set[str]
    interaction_fingerprint: List[int]
    description: str


def generate_interaction_fingerprint(
    interaction_summary: Dict[str, Any],
    residue_list: Optional[List[str]] = None
) -> Tuple[List[int], List[str]]:
    """
    P4.1: 生成相互作用指纹 (IFP)
    
    基于 PLIP 分析结果生成二进制指纹，用于结合模式聚类。
    
    Args:
        interaction_summary: PLIP 分析结果
        residue_list: 预定义的残基列表（用于对齐多个构象）
        
    Returns:
        (fingerprint, residue_list): 二进制指纹和对应的残基列表
    """
    if not interaction_summary:
        return [], []
    
    # 提取所有接触残基
    binding_residues = interaction_summary.get('binding_residues', {})
    all_residues = set()
    
    for interaction_type, residues in binding_residues.items():
        if isinstance(residues, list):
            all_residues.update(residues)
    
    # 如果没有预定义列表，使用发现的残基
    if residue_list is None:
        residue_list = sorted(list(all_residues))
    
    # 生成指纹
    fingerprint = []
    for residue in residue_list:
        if residue in all_residues:
            fingerprint.append(1)
        else:
            fingerprint.append(0)
    
    return fingerprint, residue_list


def classify_binding_modes(
    poses: List[Dict[str, Any]],
    similarity_threshold: float = 0.7
) -> List[BindingMode]:
    """
    P4.1: 基于相互作用指纹对构象进行聚类，识别不同结合模式
    
    Args:
        poses: 构象列表，每个包含 interaction_summary
        similarity_threshold: Jaccard 相似度阈值
        
    Returns:
        结合模式列表
    """
    if not poses:
        return []
    
    # 1. 收集所有残基
    all_residues = set()
    for pose in poses:
        summary = pose.get('interaction_summary', {})
        if isinstance(summary, dict):
            binding_residues = summary.get('binding_residues', {})
            for residues in binding_residues.values():
                if isinstance(residues, list):
                    all_residues.update(residues)
    
    residue_list = sorted(list(all_residues))
    
    if not residue_list:
        # 无相互作用数据，所有构象归为一类
        return [BindingMode(
            mode_id="A",
            pose_indices=list(range(len(poses))),
            representative_pose=0,
            contact_residues=set(),
            interaction_fingerprint=[],
            description="无法分类（缺少相互作用数据）"
        )]
    
    # 2. 生成所有构象的指纹
    fingerprints = []
    for pose in poses:
        summary = pose.get('interaction_summary', {})
        if isinstance(summary, dict):
            fp, _ = generate_interaction_fingerprint(summary, residue_list)
            fingerprints.append(fp)
        else:
            fingerprints.append([0] * len(residue_list))
    
    # 3. 简单层次聚类 (基于 Jaccard 相似度)
    n = len(poses)
    clusters = [[i] for i in range(n)]
    cluster_ids = list(range(n))
    
    def jaccard_similarity(fp1: List[int], fp2: List[int]) -> float:
        if not fp1 or not fp2:
            return 0.0
        union = sum(1 for a, b in zip(fp1, fp2) if a == 1 or b == 1)
        if union == 0:
            return 1.0
        intersection = sum(1 for a, b in zip(fp1, fp2) if a == 1 and b == 1)
        return intersection / union
    
    # 合并相似度高于阈值的簇
    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if not clusters[i] or not clusters[j]:
                    continue
                
                # 计算两个簇之间的平均相似度
                total_sim = 0
                count = 0
                for idx_i in clusters[i]:
                    for idx_j in clusters[j]:
                        total_sim += jaccard_similarity(fingerprints[idx_i], fingerprints[idx_j])
                        count += 1
                
                avg_sim = total_sim / count if count > 0 else 0
                
                if avg_sim >= similarity_threshold:
                    clusters[i].extend(clusters[j])
                    clusters[j] = []
                    changed = True
                    break
            if changed:
                break
    
    # 4. 构建结合模式
    binding_modes = []
    mode_names = "ABCDEFGHIJ"
    mode_idx = 0
    
    for cluster in clusters:
        if not cluster:
            continue
        
        # 找出代表性构象（亲和力最低的）
        affinities = [poses[i].get('affinity', 0) for i in cluster]
        representative = min(cluster, key=lambda i: poses[i].get('affinity', 0))
        
        # 计算亲和力统计
        best_affinity = min(affinities) if affinities else 0
        worst_affinity = max(affinities) if affinities else 0
        avg_affinity = sum(affinities) / len(affinities) if affinities else 0
        
        # 合并所有接触残基
        contact_residues = set()
        for idx in cluster:
            summary = poses[idx].get('interaction_summary', {})
            if isinstance(summary, dict):
                binding_residues = summary.get('binding_residues', {})
                for residues in binding_residues.values():
                    if isinstance(residues, list):
                        contact_residues.update(residues)
                # 也尝试从 contact_residues 列表获取
                cr_list = summary.get('contact_residues', [])
                if isinstance(cr_list, list):
                    contact_residues.update(cr_list)
        
        mode_name = mode_names[mode_idx] if mode_idx < len(mode_names) else f"Mode{mode_idx + 1}"
        
        # 生成更详细的描述
        if contact_residues:
            description = f"结合模式 {mode_name}：{len(cluster)} 个构象，接触 {len(contact_residues)} 个残基，亲和力 {best_affinity:.1f} ~ {worst_affinity:.1f} kcal/mol"
        else:
            description = f"结合模式 {mode_name}：{len(cluster)} 个构象，亲和力范围 {best_affinity:.1f} ~ {worst_affinity:.1f} kcal/mol (平均 {avg_affinity:.1f})"
        
        binding_modes.append(BindingMode(
            mode_id=mode_name,
            pose_indices=cluster,
            representative_pose=representative,
            contact_residues=contact_residues,
            interaction_fingerprint=fingerprints[representative] if representative < len(fingerprints) else [],
            description=description
        ))
        mode_idx += 1
    
    logger.info(f"结合模式分类完成：识别到 {len(binding_modes)} 种结合模式")
    return binding_modes



# ==================== P4.2 SAR 提示生成 ====================

@dataclass
class SARHint:
    """SAR 优化建议"""
    position: str  # 配体原子/位置描述
    residue: str   # 目标残基
    distance: float  # 距离 (Å)
    current_interaction: Optional[str]  # 当前相互作用类型
    suggestion: str  # 优化建议
    priority: str  # "high", "medium", "low"
    ligand_atom_indices: List[int] = None  # 配体射0-indexed 原子编号列表


def generate_sar_hints(
    interaction_summary: Dict[str, Any],
    ligand_smiles: Optional[str] = None
) -> List[SARHint]:
    """
    P4.2: 基于相互作用分析生成 SAR 优化建议
    
    分析规则:
    - 距离 H-bond acceptor 残基 < 4 Å 但无氢键 → 建议引入供体
    - 存在疏水接触但距离较远 → 建议延长疏水链
    - 存在 π-π 作用但非最优几何 → 建议调整芳香环位置
    
    Args:
        interaction_summary: PLIP 分析结果
        ligand_smiles: 配体 SMILES（用于更精确的位置识别）
        
    Returns:
        SAR 优化建议列表
    """
    hints = []
    
    if not interaction_summary or not isinstance(interaction_summary, dict):
        logger.debug("SAR: interaction_summary 为空或非字典类型")
        return hints
    
    # 提取详细相互作用信息
    binding_residues = interaction_summary.get('binding_residues', {})
    hydrogen_bonds = interaction_summary.get('hydrogen_bonds', [])
    hydrophobic_contacts = interaction_summary.get('hydrophobic_contacts', [])
    pi_stacking = interaction_summary.get('pi_stacking', [])
    salt_bridges = interaction_summary.get('salt_bridges', [])
    
    logger.debug(f"SAR 输入数据: binding_residues={binding_residues}")
    
    # 已有氢键的残基
    hbond_residues = set(binding_residues.get('hydrogen_bond', []))
    # 疏水接触残基
    hydrophobic_residues = set(binding_residues.get('hydrophobic', []))
    # π堆积残基
    pi_residues = set(binding_residues.get('pi_stacking', []))
    # 盐桥残基
    salt_residues = set(binding_residues.get('salt_bridge', []))
    
    # 建立残基 -> 配体原子编号的映射表（使用真实接触数据）
    residue_to_hbond_atoms: dict = {}
    residue_to_hydro_atoms: dict = {}
    residue_to_pi_atoms: dict = {}
    residue_to_salt_atoms: dict = {}

    for item in hydrogen_bonds:
        res = item.get('residue', '')
        idxs = item.get('ligand_atom_indices', [])
        if res and idxs:
            residue_to_hbond_atoms.setdefault(res, set()).update(idxs)
    for item in hydrophobic_contacts:
        res = item.get('residue', '')
        idxs = item.get('ligand_atom_indices', [])
        if res and idxs:
            residue_to_hydro_atoms.setdefault(res, set()).update(idxs)
    for item in pi_stacking:
        res = item.get('residue', '')
        idxs = item.get('ligand_atom_indices', [])
        if res and idxs:
            residue_to_pi_atoms.setdefault(res, set()).update(idxs)
    for item in salt_bridges:
        res = item.get('residue', '')
        idxs = item.get('ligand_atom_indices', [])
        if res and idxs:
            residue_to_salt_atoms.setdefault(res, set()).update(idxs)
    
    # 分析潜在优化点
    
    # 1. 如果有疏水接触但无氢键的极性残基附近
    polar_residues = ['SER', 'THR', 'ASN', 'GLN', 'TYR', 'HIS', 'CYS']
    for residue in hydrophobic_residues:
        res_name = residue[:3] if len(residue) >= 3 else residue
        if res_name in polar_residues and residue not in hbond_residues:
            atom_idxs = sorted(residue_to_hydro_atoms.get(residue, set()))
            hints.append(SARHint(
                position="配体疏水区域",
                residue=residue,
                distance=3.5,
                current_interaction="疏水接触",
                suggestion=f"💡 {residue} 具有氢键能力但仅疏水接触，建议在该位置引入 -OH、-NH2 或 -CONH2 形成氢键",
                priority="high",
                ligand_atom_indices=atom_idxs
            ))
    
    # 2. 如果有带电残基但无盐桥
    charged_residues = ['ASP', 'GLU', 'LYS', 'ARG']
    for residue in hydrophobic_residues | hbond_residues:
        res_name = residue[:3] if len(residue) >= 3 else residue
        if res_name in charged_residues and residue not in salt_residues:
            atom_idxs = sorted(
                residue_to_hydro_atoms.get(residue, set()) |
                residue_to_hbond_atoms.get(residue, set())
            )
            if res_name in ['ASP', 'GLU']:
                hints.append(SARHint(
                    position="配体电正性区域附近",
                    residue=residue,
                    distance=4.0,
                    current_interaction="潜在盐桥位点",
                    suggestion=f"💡 {residue} 带负电，建议引入 -NH3+ 或胍基形成盐桥",
                    priority="high",
                    ligand_atom_indices=atom_idxs
                ))
            else:
                hints.append(SARHint(
                    position="配体电负性区域附近",
                    residue=residue,
                    distance=4.0,
                    current_interaction="潜在盐桥位点",
                    suggestion=f"💡 {residue} 带正电，建议引入 -COO- 或磷酸基形成盐桥",
                    priority="high",
                    ligand_atom_indices=atom_idxs
                ))
    
    # 3. 如果有芳香残基但无 π 堆积
    aromatic_residues = ['PHE', 'TYR', 'TRP', 'HIS']
    for residue in hydrophobic_residues:
        res_name = residue[:3] if len(residue) >= 3 else residue
        if res_name in aromatic_residues and residue not in pi_residues:
            atom_idxs = sorted(residue_to_hydro_atoms.get(residue, set()))
            hints.append(SARHint(
                position="靠近芳香残基区域",
                residue=residue,
                distance=4.5,
                current_interaction="疏水接触",
                suggestion=f"💡 {residue} 具有芳香环但未形成 π-π 堆积，建议引入芳香环或调整现有芳香环位置",
                priority="medium",
                ligand_atom_indices=atom_idxs
            ))
    
    # 4. 氢键只作为事实记录，不再生成"数量少→增加供体/受体"的单因建议。
    # 数量本身不区分供体、受体、几何与竞争水，单独计数不能支持结构改造方向；
    # 这里只保留可追溯到具体残基/原子的建议（见前面的逐残基分支）。
    _declared = interaction_summary.get('num_hbonds')
    num_hbonds = (len(hydrogen_bonds) if hydrogen_bonds else
                  int(_declared) if _declared is not None else None)
    if num_hbonds is None:
        logger.info("SAR: 当前候选没有互作记录，不生成氢键数量相关建议")
    
    # 5. 如果没有发现任何优化建议，添加正面反馈
    if not hints:
        summary_parts = []
        if hbond_residues:
            summary_parts.append(f"{len(hbond_residues)} 个氢键")
        if hydrophobic_residues:
            summary_parts.append(f"{len(hydrophobic_residues)} 个疏水接触")
        if pi_residues:
            summary_parts.append(f"{len(pi_residues)} 个 π-π 堆积")
        if salt_residues:
            summary_parts.append(f"{len(salt_residues)} 个盐桥")
        
        if summary_parts:
            interaction_summary_str = "、".join(summary_parts)
            hb_list = sorted(list(hbond_residues))[:2]
            hp_list = sorted(list(hydrophobic_residues))[:3]
            metal_list = list((interaction_summary.get("binding_residues") or {}).get("metal_complex") or [])
            if metal_list:
                core_target = f"催化金属中心（{', '.join(metal_list[:2])}）与极性锚点 {', '.join(hb_list or hp_list)}"
                tail_advice = "应在严守金属双齿螯合极性药效团的前提下，针对邻近疏水亚腔（如引入氟代芳环或微调侧链长度）提升选择性并改善植物内吸传输（LogP/TPSA 平衡）"
            elif hb_list and hp_list:
                core_target = f"极性锚点 {', '.join(hb_list)} 与疏水腔 {', '.join(hp_list)}"
                tail_advice = "衍生化建议锁定极性识别基团不失配，并采用卤素/甲基小步长扫描探索疏水口袋余量以进一步降低解离速率"
            else:
                core_target = "核心口袋互补接触群"
                tail_advice = "建议对比候选池中次优构象，微调极性供受体方向以增强残基特异性"
            hints.append(SARHint(
                position=core_target,
                residue=", ".join((hb_list + hp_list)[:3]) or "口袋核心区",
                distance=0,
                current_interaction=f"已识别有效接触网络: {interaction_summary_str}",
                suggestion=f"基于当前{core_target}的几何配对已形成稳定结合：{tail_advice}。",
                priority="medium",
                ligand_atom_indices=[]
            ))
    
    # 排序：高优先级在前
    priority_order = {"high": 0, "medium": 1, "low": 2}
    hints.sort(key=lambda h: priority_order.get(h.priority, 3))
    
    logger.info(f"SAR 分析完成：生成 {len(hints)} 条优化建议 (H-bond残基: {len(hbond_residues)}, 疏水残基: {len(hydrophobic_residues)})")
    return hints


# ==================== P4.3 ADMET 风险预警增强 ====================

# PAINS 过滤器模式 (简化版常见 PAINS 亚结构)
PAINS_PATTERNS = [
    ("quinone", "c1ccc(=O)c(=O)cc1", "醌类结构：可能产生氧化应激"),
    ("rhodanine", "S=C1NC(=O)CS1", "罗丹宁类：高频假阳性"),
    ("catechol", "c1ccc(O)c(O)c1", "邻苯二酚：易氧化形成反应性物种"),
    ("nitro_aromatic", "[N+](=O)[O-]c1ccccc1", "芳香硝基：潜在基因毒性"),
    ("aldehyde", "[CH]=O", "醛基：反应性高"),
    ("michael_acceptor", "C=CC(=O)", "Michael 受体：亲电性"),
    ("azo", "N=Nc1ccccc1", "偶氮化合物：代谢不稳定"),
    ("hydrazine", "NN", "肼类结构：潜在毒性"),
    ("hydroxylamine", "NO", "羟胺结构：潜在毒性"),
    ("nitroso", "N=O", "亚硝基：高反应性"),
]

# 已知毒性基团
TOXICITY_ALERTS = [
    ("aniline", "Nc1ccccc1", "苯胺：潜在致癌性"),
    ("polycyclic_aromatic", "c1ccc2c(c1)ccc1ccccc12", "多环芳烃：致癌风险"),
    ("epoxide", "C1OC1", "环氧化物：DNA 烷化"),
    ("acyl_halide", "C(=O)Cl", "酰卤：高反应性"),
    ("sulfonyl_chloride", "S(=O)(=O)Cl", "磺酰氯：高反应性"),
    ("isocyanate", "N=C=O", "异氰酸酯：呼吸道刺激"),
    ("azide", "[N-]=[N+]=N", "叠氮化物：爆炸风险"),
]


def check_pains_alerts(smiles: str) -> List[Dict[str, str]]:
    """
    P4.3: 检测 PAINS 亚结构
    
    Args:
        smiles: 配体 SMILES
        
    Returns:
        检测到的 PAINS 警告列表
    """
    alerts = []
    
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return alerts
        
        for name, pattern, description in PAINS_PATTERNS:
            try:
                query = Chem.MolFromSmarts(pattern)
                if query and mol.HasSubstructMatch(query):
                    alerts.append({
                        "type": "PAINS",
                        "name": name,
                        "pattern": pattern,
                        "description": description,
                        "severity": "warning"
                    })
            except:
                continue
        
        logger.info(f"PAINS 检测完成：发现 {len(alerts)} 个警告")
        return alerts
        
    except ImportError:
        logger.warning("RDKit 未安装，无法进行 PAINS 检测")
        return alerts
    except Exception as e:
        logger.error(f"PAINS 检测失败: {e}")
        return alerts


def check_toxicity_alerts(smiles: str) -> List[Dict[str, str]]:
    """
    P4.3: 检测已知毒性基团
    
    Args:
        smiles: 配体 SMILES
        
    Returns:
        检测到的毒性警告列表
    """
    alerts = []
    
    try:
        from rdkit import Chem
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return alerts
        
        for name, pattern, description in TOXICITY_ALERTS:
            try:
                query = Chem.MolFromSmarts(pattern)
                if query and mol.HasSubstructMatch(query):
                    alerts.append({
                        "type": "toxicity",
                        "name": name,
                        "pattern": pattern,
                        "description": description,
                        "severity": "danger"
                    })
            except:
                continue
        
        logger.info(f"毒性基团检测完成：发现 {len(alerts)} 个警告")
        return alerts
        
    except ImportError:
        logger.warning("RDKit 未安装，无法进行毒性检测")
        return alerts
    except Exception as e:
        logger.error(f"毒性检测失败: {e}")
        return alerts


def enhanced_admet_risk_assessment(
    smiles: str,
    affinity: Optional[float] = None,
    existing_admet: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    P4.3: 增强 ADMET 风险评估
    
    整合 PAINS、毒性、已有 ADMET 信息，生成综合风险报告。
    
    Args:
        smiles: 配体 SMILES
        affinity: 对接亲和力（用于高亲和力高风险警告）
        existing_admet: 已有 ADMET profile
        
    Returns:
        增强的风险评估报告
    """
    report = {
        "pains_alerts": [],
        "toxicity_alerts": [],
        "overall_risk": "low",
        "warnings": [],
        "recommendations": []
    }
    
    # 检测 PAINS
    pains = check_pains_alerts(smiles)
    report["pains_alerts"] = pains
    
    # 检测毒性基团
    toxicity = check_toxicity_alerts(smiles)
    report["toxicity_alerts"] = toxicity
    
    # 计算总体风险
    total_alerts = len(pains) + len(toxicity)
    
    if toxicity:
        report["overall_risk"] = "high"
        report["warnings"].append("⚠️ 检测到潜在毒性结构，需谨慎评估")
    elif pains:
        report["overall_risk"] = "medium"
        report["warnings"].append("⚠️ 检测到 PAINS 亚结构，建议进一步验证活性真实性")
    
    # 高亲和力高风险特殊警告
    if affinity is not None and affinity < -9.0 and total_alerts > 0:
        report["warnings"].append(
            f"🔴 高亲和力 ({affinity:.1f} kcal/mol) + 风险结构：可能为假阳性，强烈建议实验验证"
        )
    
    # 生成建议
    if pains:
        report["recommendations"].append("建议使用正交检测方法（如 SPR、ITC）验证结合")
    if toxicity:
        report["recommendations"].append("建议进行体外毒性评估（如 Ames test、hERG）")
    if total_alerts == 0:
        report["recommendations"].append("未检测到明显风险结构，可继续推进")
    
    logger.info(f"增强 ADMET 评估完成：风险等级 {report['overall_risk']}")
    return report


# ==================== 综合 P4 分析入口 ====================

def run_p4_analysis(
    poses: List[Dict[str, Any]],
    ligand_smiles: Optional[str] = None,
    existing_admet: Optional[Dict[str, Any]] = None,
    ligand_sdf: Optional[str] = None
) -> Dict[str, Any]:
    """
    运行完整 P4 分析流程
    
    Args:
        poses: 构象列表
        ligand_smiles: 配体 SMILES
        existing_admet: 已有 ADMET profile
        
    Returns:
        P4 分析结果
    """
    result = {
        "binding_modes": [],
        "sar_hints": [],
        "sar_svg": None,
        "admet_risk": None
    }
    
    # P4.1 结合模式分类
    try:
        binding_modes = classify_binding_modes(poses)
        result["binding_modes"] = [
            {
                "mode_id": bm.mode_id,
                "pose_count": len(bm.pose_indices),
                "pose_indices": bm.pose_indices,
                "representative_pose": bm.representative_pose,
                "contact_residues": list(bm.contact_residues),
                "description": bm.description
            }
            for bm in binding_modes
        ]
    except Exception as e:
        logger.warning(f"结合模式分类失败: {e}")
    
    # P4.2 SAR 提示 (使用第一个构象的相互作用)
    if poses:
        try:
            best_pose = poses[0]
            summary = best_pose.get('interaction_summary', {})
            if isinstance(summary, dict):
                sar_hints = generate_sar_hints(summary, ligand_smiles)
                
                # Assign distinct web-friendly colors for SVG highlighting
                # Palette: Amber, Emerald, Sky, Purple, Rose
                color_palette = [
                    ((245, 158, 11), '#f59e0b'),  # amber-500
                    ((16, 185, 129), '#10b981'),  # emerald-500
                    ((14, 165, 233), '#0ea5e9'),  # sky-500
                    ((168, 85, 247), '#a855f7'),  # purple-500
                    ((244, 63, 94), '#f43f5e'),   # rose-500
                ]
                
                highlight_atoms = {}
                hint_colors = []
                
                for i, h in enumerate(sar_hints):
                    if h.ligand_atom_indices:
                        rgb_tuple, hex_col = color_palette[i % len(color_palette)]
                        # RDKit expects RGB in [0, 1] range
                        rdkit_color = (rgb_tuple[0]/255.0, rgb_tuple[1]/255.0, rgb_tuple[2]/255.0)
                        hint_colors.append(hex_col)
                        for idx in h.ligand_atom_indices:
                            highlight_atoms[idx] = rdkit_color
                    else:
                        hint_colors.append(None)
                
                result["sar_hints"] = [
                    {
                        "position": h.position,
                        "residue": h.residue,
                        "suggestion": h.suggestion,
                        "priority": h.priority,
                        "ligand_atom_indices": h.ligand_atom_indices or [],
                        "color": hint_colors[i]
                    }
                    for i, h in enumerate(sar_hints)
                ]
                
                # Generate SVG
                if ligand_smiles or ligand_sdf:
                    try:
                        from rdkit import Chem
                        from rdkit.Chem.Draw import rdMolDraw2D
                        mol = None
                        if ligand_sdf:
                            mol = Chem.MolFromMolBlock(ligand_sdf, removeHs=False)
                            if mol is None:
                                mol = Chem.MolFromMolBlock(ligand_sdf, removeHs=True)
                        if mol is None and ligand_smiles:
                            mol = Chem.MolFromSmiles(ligand_smiles)
                            
                        if mol:
                            from rdkit.Chem import AllChem
                            # 建立脱氢映射表，以保证在不显示氢原子的同时高亮索引依然准确
                            heavy_mapping = {}
                            new_idx = 0
                            for i, atom in enumerate(mol.GetAtoms()):
                                if atom.GetSymbol() != 'H':
                                    heavy_mapping[i] = new_idx
                                    new_idx += 1
                                    
                            # 脱去氢原子使图纸干净
                            mol_no_h = Chem.RemoveHs(mol)
                            # 2D coordinates computation
                            AllChem.Compute2DCoords(mol_no_h)
                            
                            drawer = rdMolDraw2D.MolDraw2DSVG(400, 300)
                            opts = drawer.drawOptions()
                            opts.clearBackground = False
                            opts.bondLineWidth = 2
                            opts.highlightBondWidthMultiplier = 3
                            
                            valid_highlight_atoms = []
                            valid_highlight_colors = {}
                            
                            if highlight_atoms:
                                mapped_highlight_atoms = {}
                                for old_idx, color in highlight_atoms.items():
                                    if old_idx in heavy_mapping:
                                        mapped_highlight_atoms[heavy_mapping[old_idx]] = color
                                        
                                valid_highlight_atoms = [i for i in mapped_highlight_atoms.keys() if i < mol_no_h.GetNumAtoms()]
                                valid_highlight_colors = {i: mapped_highlight_atoms[i] for i in valid_highlight_atoms}
                            
                            kwargs = {}
                            if valid_highlight_atoms:
                                kwargs['highlightAtoms'] = valid_highlight_atoms
                                kwargs['highlightAtomColors'] = valid_highlight_colors
                                
                            rdMolDraw2D.PrepareAndDrawMolecule(
                                drawer, 
                                mol_no_h, 
                                **kwargs
                            )
                            drawer.FinishDrawing()
                            result["sar_svg"] = drawer.GetDrawingText()
                    except Exception as svg_e:
                        import traceback
                        logger.error(f"SAR SVG 生成失败: {svg_e}")
                        logger.error(traceback.format_exc())
                        result["sar_svg"] = ""
                        
        except Exception as e:
            logger.warning(f"SAR 分析失败: {e}")
    
    # P4.3 ADMET 风险增强
    if ligand_smiles:
        try:
            affinity = poses[0].get('affinity') if poses else None
            result["admet_risk"] = enhanced_admet_risk_assessment(
                ligand_smiles, affinity, existing_admet
            )
        except Exception as e:
            logger.warning(f"ADMET 风险评估失败: {e}")
    
    return result

