import os
import math
import logging
from typing import List, Dict, Tuple, Any, Optional

logger = logging.getLogger(__name__)

# 需要柔性处理的残基类型及其优先级 (越大越高)
FLEXIBLE_RESIDUE_PRIORITY = {
    'ARG': 5,   # 最长侧链，4个旋转键，带正电
    'LYS': 4,   # 长侧链，4个旋转键，带正电
    'MET': 3,   # 含硫，3个旋转键
    'GLU': 3,   # 带负电，3个旋转键
    'GLN': 3,   # 3个旋转键
    'ASP': 2,   # 带负电，2个旋转键
    'ASN': 2,   # 2个旋转键
    'PHE': 2,   # 芳香环，可旋转
    'TYR': 2,   # 芳香环 + 羟基
    'TRP': 2,   # 最大芳香环侧链
    'HIS': 2,   # 咪唑环
    'LEU': 1,   # 异丁基
    'ILE': 1,   # 仲丁基
}

class FlexibilityReport:
    def __init__(self, score: float, recommendation: str, reason: str, indicators: Dict[str, Any], flexible_residues: List[Dict[str, Any]]):
        self.score = score
        self.recommendation = recommendation
        self.reason = reason
        self.indicators = indicators
        self.flexible_residues = flexible_residues
        
    def to_dict(self):
        return {
            "score": round(self.score, 1),
            "recommendation": self.recommendation,
            "reason": self.reason,
            "indicators": self.indicators,
            "flexible_residues": self.flexible_residues
        }

class FlexibilityAnalyzer:
    """智能分析蛋白口袋是否需要柔性对接，以及推荐的柔性残基"""
    
    @classmethod
    def analyze(cls, pdb_path: str, box_center: Tuple[float, float, float], box_size: Tuple[float, float, float], cutoff: float = 12.0) -> FlexibilityReport:
        """
        全量分析入口
        """
        try:
            with open(pdb_path, 'r', encoding='utf-8') as f:
                pdb_lines = f.readlines()
        except Exception as e:
            logger.error(f"读取 PDB 文件失败: {str(e)}")
            return FlexibilityReport(0, 'rigid', "PDB 解析失败", {}, [])
            
        indicators = {}
        
        # 0. Apo/Holo 判定 (20%)
        # Holo(有配体)通常暗示口袋已经适应，得低分(30)，Apo得分(80)
        is_holo = cls.detect_apo_holo(pdb_lines)
        indicators['apo_holo'] = {
            'is_holo': is_holo,
            'score': 30 if is_holo else 80
        }
        
        # 1. 提取口袋残基及中心信息
        pocket_res = cls.extract_pocket_residues(pdb_lines, box_center, cutoff)
        if not pocket_res:
            return FlexibilityReport(0, 'rigid', "口袋内无氨基酸记录", indicators, [])
            
        # 2. 长臂残基检测 (25%)
        # 统计高优先级的长臂残基 (>2 priority)
        long_arm_score, long_arm_count = cls.detect_flexible_candidates(pocket_res)
        indicators['long_sidechain'] = {
            'count': long_arm_count,
            'score': long_arm_score
        }
        
        # 3. B 因子分析 (30%)
        # 区分是否是 AlphaFold 的 pLDDT 分数
        b_score, b_info = cls.analyze_b_factors(pdb_lines, pocket_res)
        indicators['b_factor'] = {
            'info': b_info,
            'score': b_score
        }
        
        # 4. 门卫残基检测 (10%)
        # 查探是否有芳香环或长侧链正指向口袋（距离中心距离较近的位置）
        gk_score, gk_count = cls.detect_gatekeeper(pocket_res, box_center)
        indicators['gatekeeper'] = {
            'count': gk_count,
            'score': gk_score
        }
        
        # 5. 计算总体柔性综合得分 (最大理论得分为 85, 但设计上归一化为 100)
        # Weights: B_factor(30%), long_arm(30%), apo_holo(20%), gatekeeper(20%) (稍微调整简化为四项核心指标)
        score = (indicators['b_factor']['score'] * 0.30 + 
                 indicators['long_sidechain']['score'] * 0.30 +
                 indicators['apo_holo']['score'] * 0.20 + 
                 indicators['gatekeeper']['score'] * 0.20)
                 
        recommendation = 'flexible' if score >= 55.0 else 'rigid' # 阈值调整为55以稍倾向于在有明确长臂的地方也推荐
        
        # 6. 选择具体柔性残基
        if recommendation == 'flexible':
            flex_residues = cls.select_flexible_residues(pocket_res, box_center, max_flex=6)
            reason = f"侦测到较多的大扭转键氨基酸({long_arm_count}个)，综合评分超过阈值。"
            if not is_holo and score >= 60:
                reason = f"由于是Apo结构且具有潜在的长臂残基，强烈推荐诱导契合计算。"
        else:
            flex_residues = []
            reason = "口袋刚性形态良好，建议普通刚性对接即可保障准确度。"

        return FlexibilityReport(score, recommendation, reason, indicators, flex_residues)

    @staticmethod
    def extract_pocket_residues(pdb_lines: List[str], center: Tuple[float, float, float], cutoff: float,
                               metadata_side_table: Dict[str, Any] | None = None) -> Dict[str, Any]:
        """提取处于 Box 口袋内部的有效氨基酸残基，按残基链号/序号分组管理。

        declared fields shared with smart_flexibility:
        ``min_heavy_atom_distance_A`` (nearest heavy atom to the box center),
        ``b_factors`` (PDB column values as written, may be zeroed by writers),
        ``exp_b_factors`` (experimental values from the metadata side table when
        provided; modelled atoms excluded), ``coords`` (heavy-atom centroid so
        distance evidence never silently nulls).  Hydrogen atoms are excluded
        from distances and B averages."""
        residues = {}
        cx, cy, cz = center

        for line in pdb_lines:
            if line.startswith("ATOM  "):
                resname = line[17:20].strip()
                chain = line[21]
                resid_str = line[22:26].strip()
                try:
                    resid = int(resid_str)
                    x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                    b_factor = float(line[60:66])
                    atom_name = line[12:16].strip()
                except ValueError:
                    continue
                element = line[76:78].strip().upper() if len(line) >= 78 else ''
                if not element:
                    element = atom_name[:1].upper()
                if element in ('H', 'D'):
                    continue

                dist = math.sqrt((x - cx)**2 + (y - cy)**2 + (z - cz)**2)
                if dist <= cutoff:
                    icode = line[26:27].strip()
                    key = f"{chain.strip()}:{resid}{icode}"
                    exp_b = b_factor
                    if metadata_side_table is not None:
                        entry = metadata_side_table.get(f"{chain.strip()}:{resid}:{atom_name}")
                        if entry is not None and entry.get('source') == 'experimental' \
                                and entry.get('b_factor') is not None:
                            exp_b = float(entry['b_factor'])
                    if key not in residues:
                        residues[key] = {
                            "chain": chain,
                            "resid": resid,
                            "icode": icode,
                            "resname": resname,
                            "min_dist": dist,
                            "min_heavy_atom_distance_A": dist,
                            "b_factors": [b_factor],
                            "exp_b_factors": [exp_b],
                            "atoms": [atom_name],
                            "coords_sum": [x, y, z],
                            "coords_n": 1,
                            "priority": FLEXIBLE_RESIDUE_PRIORITY.get(resname, 0)
                        }
                    else:
                        residues[key]["min_dist"] = min(residues[key]["min_dist"], dist)
                        residues[key]["min_heavy_atom_distance_A"] = min(
                            residues[key]["min_heavy_atom_distance_A"], dist)
                        residues[key]["b_factors"].append(b_factor)
                        residues[key]["exp_b_factors"].append(exp_b)
                        residues[key]["atoms"].append(atom_name)
                        for i, v in enumerate((x, y, z)):
                            residues[key]["coords_sum"][i] += v
                        residues[key]["coords_n"] += 1

        for info in residues.values():
            n = max(1, info.pop("coords_n", 1))
            s = info.pop("coords_sum", [0.0, 0.0, 0.0])
            info["coords"] = [round(s[i] / n, 3) for i in range(3)]
        return residues

    @staticmethod
    def detect_apo_holo(pdb_lines: List[str]) -> bool:
        """检查是否存在体积稍大的异质分子以确认 Apo 状态"""
        # HETATM 通常用来标注结合的配体。排除常见溶剂/离子。
        exclusion_list = ['HOH', 'SO4', 'PO4', 'GOL', 'EDO', 'ACT', 'DMS', 'BME', 'PEG', 'CIT', 'TRS', 'NA', 'MG', 'CA', 'CL']
        hetatm_count = 0
        
        for line in pdb_lines:
            if line.startswith("HETATM"):
                resname = line[17:20].strip()
                if resname not in exclusion_list:
                    hetatm_count += 1
                    
        # 通常一个有意义的配体至少会有 5 个以上的原子的坐标记录
        return hetatm_count > 5

    @staticmethod
    def detect_flexible_candidates(pocket_res: Dict[str, Any]) -> Tuple[float, int]:
        count = 0
        for _, info in pocket_res.items():
            if info['priority'] >= 3:
                count += 1
                
        if count >= 3:
            return 90.0, count
        elif count == 2:
            return 60.0, count
        elif count == 1:
            return 30.0, count
        else:
            return 10.0, count

    @staticmethod
    def analyze_b_factors(pdb_lines: List[str], pocket_res: Dict[str, Any]) -> Tuple[float, str]:
        # 首先检查是否 Alphafold
        is_alphafold_plddt = False
        for line in pdb_lines[:50]:
            if 'ALPHAFOLD' in line.upper():
                is_alphafold_plddt = True
                break
                
        global_b = []
        for line in pdb_lines:
            if line.startswith("ATOM  "):
                try:
                    global_b.append(float(line[60:66]))
                except:
                    continue
                    
        if not global_b or sum(global_b) == 0.0:
            return 50.0, "未检测到有效的 B 因子"
            
        avg_global_b = sum(global_b) / len(global_b)
        
        if is_alphafold_plddt:
            # AlphaFold模型，数字越高置信度越好，但如果是柔性区往往pLDDT更低 (低于70)
            pocket_b = [sum(info['b_factors'])/len(info['b_factors']) for _, info in pocket_res.items()]
            avg_pocket_b = sum(pocket_b) / len(pocket_b) if pocket_b else 100.0
            
            if avg_pocket_b < 50.0:
                return 80.0, f"AF pLDDT={avg_pocket_b:.1f} (低置信/高柔性)"
            elif avg_pocket_b < 70.0:
                return 60.0, f"AF pLDDT={avg_pocket_b:.1f} (中等柔性)"
            else:
                return 30.0, f"AF pLDDT={avg_pocket_b:.1f} (稳定强支撑)"
        else:
            # 传统 B-factor
            pocket_b = [sum(info['b_factors'])/len(info['b_factors']) for _, info in pocket_res.items()]
            avg_pocket_b = sum(pocket_b) / len(pocket_b) if pocket_b else 0.0
            
            if avg_pocket_b > avg_global_b * 1.5:
                return 90.0, f"B={avg_pocket_b:.1f} (显著高于全局 {avg_global_b:.1f})"
            elif avg_pocket_b > avg_global_b * 1.2:
                return 60.0, f"B={avg_pocket_b:.1f} (略高于全局 {avg_global_b:.1f})"
            else:
                return 20.0, f"B={avg_pocket_b:.1f} (口袋内稳定)"

    @staticmethod
    def detect_gatekeeper(pocket_res: Dict[str, Any], center: Tuple[float, float, float]) -> Tuple[float, int]:
        count = 0
        gatekeeper_residues = {'PHE', 'TRP', 'TYR', 'ARG', 'LYS'}
        
        for _, info in pocket_res.items():
            if info['resname'] in gatekeeper_residues:
                if 4.0 <= info['min_dist'] <= 8.0:
                    count += 1
                    
        if count >= 2:
            return 85.0, count
        elif count == 1:
            return 50.0, count
        else:
            return 20.0, count

    @staticmethod
    def select_flexible_residues(pocket_res: Dict[str, Any], center: Tuple[float, float, float], max_flex: int = 6) -> List[Dict[str, Any]]:
        # 挑选含有明确旋转键氨基酸列表，仅限于我们系统即将支持的。
        supported_flex = {'ARG', 'LYS', 'PHE', 'TYR', 'TRP', 'MET', 'GLU', 'ASP', 'GLN', 'ASN', 'HIS', 'ILE', 'LEU'}
        
        candidates = []
        for key, info in pocket_res.items():
            if info['resname'] in supported_flex and info['priority'] > 0:
                # 排除 Pro, Gly, 不在这里，因为 priority <=0
                # 取平均 B factor
                avg_b = sum(info['b_factors']) / len(info['b_factors']) if info['b_factors'] else 0.0
                cand = {
                    "id": key,
                    "chain": info["chain"],
                    "resid": info["resid"],
                    "icode": info.get("icode", ""),
                    "resname": info["resname"],
                    "b_factor": round(avg_b, 1),
                    "dist": round(info["min_dist"], 2),
                    "priority": info["priority"]
                }
                candidates.append(cand)
                
        # 按照优先级(降序) -> B 因子(降序) -> 距离(升序) 重排序
        # 注意因为部分情况是pLDDT，如果大部分avg_b属于20~100可能导致排反。这里为了简便直接认定传统的B-factor，pLDDT因为柔性区低，所以可以乘以-1
        # 但在通用挑选代码内，统一以优先级做大前提
        candidates.sort(key=lambda x: (x["priority"], x["b_factor"] if x["b_factor"] < 100 else -x["b_factor"], -x["dist"]), reverse=True)
        
        return candidates[:max_flex]
