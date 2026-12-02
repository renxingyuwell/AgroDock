"""
增强版虚拟筛选评估模块：提供更专业、更可靠的评分和评估机制
优化以最大化发现高活性化合物的能力
"""
import logging
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
import math

logger = logging.getLogger(__name__)


@dataclass
class ScreeningScore:
    """虚拟筛选评分结果"""
    affinity_score: float  # 亲和力得分 (0-1)
    drug_likeness_score: float  # 类药性得分 (0-1)
    confidence_score: float  # 置信度得分 (0-1)
    overall_score: float  # 综合得分 (0-1)
    ranking_tier: str  # 排名等级: 'excellent', 'good', 'moderate', 'poor'
    assessment: str  # 评估描述
    risk_factors: List[str]  # 风险因素列表（如违反类药性规则）


class EnhancedScreeningEvaluator:
    """增强版虚拟筛选评估器 - 最大化发现高活性化合物"""
    
    @staticmethod
    def calculate_molecular_properties(mol) -> Dict[str, Any]:
        """
        计算分子的关键物理化学性质（增强版）
        
        Returns:
            包含分子性质的字典
        """
        from rdkit import Chem
        from rdkit.Chem import Descriptors, Crippen, Lipinski, QED, rdMolDescriptors
        
        properties = {}
        try:
            # 基础性质
            properties['molecular_weight'] = Descriptors.MolWt(mol)
            properties['logp'] = Descriptors.MolLogP(mol)
            properties['num_hbd'] = Descriptors.NumHDonors(mol)
            properties['num_hba'] = Descriptors.NumHAcceptors(mol)
            properties['num_rotatable_bonds'] = Descriptors.NumRotatableBonds(mol)
            properties['tpsa'] = Descriptors.TPSA(mol)
            properties['num_aromatic_rings'] = Descriptors.NumAromaticRings(mol)
            properties['num_rings'] = Descriptors.RingCount(mol)
            
            # 扩展性质
            properties['num_heteroatoms'] = Descriptors.NumHeteroatoms(mol)
            # 使用 rdMolDescriptors 获取 FractionCSP3 (注意大小写)
            try:
                properties['fraction_csp3'] = rdMolDescriptors.CalcFractionCSP3(mol)  # sp3碳比例
            except:
                properties['fraction_csp3'] = 0.0  # 默认值
            properties['num_saturated_rings'] = Descriptors.NumSaturatedRings(mol)
            properties['num_aliphatic_rings'] = Descriptors.NumAliphaticRings(mol)
            
            # QED (Quantitative Estimate of Drug-likeness)
            try:
                properties['qed'] = QED.qed(mol)
            except:
                properties['qed'] = 0.5  # 默认值
            
            # 计算违反规则数
            violations = 0
            violation_details = []
            
            # Lipinski规则 (规则5)
            if properties['molecular_weight'] > 500:
                violations += 1
                violation_details.append(f"MW={properties['molecular_weight']:.1f}>500")
            if properties['logp'] > 5:
                violations += 1
                violation_details.append(f"LogP={properties['logp']:.2f}>5")
            if properties['num_hbd'] > 5:
                violations += 1
                violation_details.append(f"HBD={properties['num_hbd']}>5")
            if properties['num_hba'] > 10:
                violations += 1
                violation_details.append(f"HBA={properties['num_hba']}>10")
            
            properties['lipinski_violations'] = violations
            properties['lipinski_violation_details'] = violation_details
            
        except Exception as e:
            logger.warning(f"计算分子性质失败: {e}")
            properties = {}
        
        return properties
    
    @staticmethod
    def assess_drug_likeness(properties: Dict[str, Any]) -> Tuple[float, List[str]]:
        """
        评估类药性得分 (0-1) - 增强版，使用渐进式惩罚
        
        Returns:
            (得分, 风险因素列表)
        """
        score = 1.0
        risk_factors = []
        
        mw = properties.get('molecular_weight', 0)
        logp = properties.get('logp', 0)
        num_hbd = properties.get('num_hbd', 0)
        num_hba = properties.get('num_hba', 0)
        num_rot = properties.get('num_rotatable_bonds', 0)
        tpsa = properties.get('tpsa', 0)
        qed = properties.get('qed', 0.5)
        
        # 使用QED作为基准（如果可用）
        if qed > 0:
            score = qed
        
        # Lipinski规则 - 渐进式惩罚
        if mw > 600:
            penalty = 0.25
            score -= penalty
            risk_factors.append(f"分子量过大({mw:.1f} Da)")
        elif mw > 500:
            penalty = 0.12
            score -= penalty
        
        if logp > 6:
            penalty = 0.25
            score -= penalty
            risk_factors.append(f"LogP过高({logp:.2f})")
        elif logp > 5:
            penalty = 0.12
            score -= penalty
        elif logp < -1:
            penalty = 0.15
            score -= penalty
            risk_factors.append(f"LogP过低({logp:.2f})")
        
        if num_hbd > 6:
            penalty = 0.15
            score -= penalty
        elif num_hbd > 5:
            penalty = 0.08
            score -= penalty
        
        if num_hba > 12:
            penalty = 0.15
            score -= penalty
        elif num_hba > 10:
            penalty = 0.08
            score -= penalty
        
        # Veber规则
        if num_rot > 15:
            penalty = 0.12
            score -= penalty
            risk_factors.append(f"可旋转键过多({num_rot})")
        elif num_rot > 10:
            penalty = 0.06
            score -= penalty
        
        if tpsa > 160:
            penalty = 0.12
            score -= penalty
        elif tpsa > 140:
            penalty = 0.06
            score -= penalty
        
        # 分子量过小（可能是片段）
        if mw < 150:
            penalty = 0.08
            score -= penalty
        
        # 确保得分在合理范围内
        score = max(0.0, min(1.0, score))
        
        return score, risk_factors
    
    @staticmethod
    def assess_affinity_score(best_affinity: float, num_poses: int = 1) -> float:
        """
        基于结合能评估亲和力得分 (0-1) - 增强版
        
        使用更平滑的sigmoid-like函数，更好地反映结合能差异
        """
        if best_affinity is None:
            return 0.0
        
        # 使用改进的映射函数
        # 对于典型的虚拟筛选结果，结合能通常在-2到-10 kcal/mol之间
        # 使用分段函数：更负的值获得更高的得分，但不会过度惩罚中等结合力
        
        # 极强结合 (< -9 kcal/mol)
        if best_affinity <= -9.0:
            # -12 到 -9: 0.9 到 1.0
            if best_affinity <= -12.0:
                return 1.0
            return 0.9 + 0.1 * ((-9.0 - best_affinity) / 3.0)
        
        # 强结合 (-9 到 -7)
        elif best_affinity <= -7.0:
            # -9 到 -7: 0.75 到 0.9
            return 0.75 + 0.15 * ((-7.0 - best_affinity) / 2.0)
        
        # 良好结合 (-7 到 -6)
        elif best_affinity <= -6.0:
            # -7 到 -6: 0.60 到 0.75
            return 0.60 + 0.15 * ((-6.0 - best_affinity) / 1.0)
        
        # 中等结合 (-6 到 -5)
        elif best_affinity <= -5.0:
            # -6 到 -5: 0.45 到 0.60
            return 0.45 + 0.15 * ((-5.0 - best_affinity) / 1.0)
        
        # 较弱结合 (-5 到 -4)
        elif best_affinity <= -4.0:
            # -5 到 -4: 0.30 到 0.45
            return 0.30 + 0.15 * ((-4.0 - best_affinity) / 1.0)
        
        # 弱结合 (-4 到 -3)
        elif best_affinity <= -3.0:
            # -4 到 -3: 0.15 到 0.30
            return 0.15 + 0.15 * ((-3.0 - best_affinity) / 1.0)
        
        # 很弱结合 (-3 到 -2)
        elif best_affinity <= -2.0:
            # -3 到 -2: 0.05 到 0.15
            return 0.05 + 0.10 * ((-2.0 - best_affinity) / 1.0)
        
        # 几乎无结合 (> -2)
        else:
            # -2 到 0: 0.0 到 0.05
            return max(0.0, 0.05 * ((-best_affinity) / 2.0))
    
    @staticmethod
    def assess_confidence_score(
        best_affinity: Optional[float],
        num_poses: int,
        reliability_score: Optional[float],
        affinities: Optional[List[float]] = None
    ) -> float:
        """
        评估置信度得分 (0-1) - 增强版
        
        综合考虑亲和力、构象数量、一致性等因素
        """
        score = 0.5
        
        # 亲和力贡献（更强的结合通常更可靠）
        if best_affinity is not None:
            if best_affinity <= -8.0:
                score += 0.25  # 极强结合，高度可信
            elif best_affinity <= -7.0:
                score += 0.20  # 强结合
            elif best_affinity <= -6.0:
                score += 0.15  # 良好结合
            elif best_affinity <= -5.0:
                score += 0.10  # 中等结合
            elif best_affinity <= -4.0:
                score += 0.05  # 较弱结合
            elif best_affinity > -2.0:
                score -= 0.20  # 几乎无结合，可信度低
        
        # 构象数量贡献（多个构象且一致性好，说明结果更可靠）
        if num_poses >= 3:
            score += 0.15
            # 如果有多构象，检查一致性
            if affinities and len(affinities) >= 3:
                sorted_affs = sorted(affinities)
                # 检查前三个构象的分散度
                spread = sorted_affs[2] - sorted_affs[0]  # 第三好 - 最好
                if spread < 1.5:
                    score += 0.10  # 一致性很好
                elif spread < 2.5:
                    score += 0.05  # 一致性较好
        elif num_poses >= 2:
            score += 0.10
            if affinities and len(affinities) >= 2:
                spread = max(affinities) - min(affinities)
                if spread < 1.5:
                    score += 0.05
        elif num_poses == 0:
            score -= 0.30  # 无构象，不可信
        
        # 可靠性评分贡献
        if reliability_score is not None:
            score += (reliability_score - 0.5) * 0.20  # 将可靠性评分映射到-0.1到+0.1
        
        return max(0.0, min(1.0, score))
    
    @staticmethod
    def evaluate_compound(
        mol,
        best_affinity: Optional[float],
        num_poses: int,
        reliability_score: Optional[float] = None,
        affinities: Optional[List[float]] = None
    ) -> ScreeningScore:
        """
        综合评价一个化合物的虚拟筛选结果 - 增强版
        
        Args:
            mol: RDKit分子对象
            best_affinity: 最佳结合能 (kcal/mol)
            num_poses: 构象数量
            reliability_score: 可靠性评分 (0-1)
            affinities: 所有构象的结合能列表（用于一致性评估）
            
        Returns:
            ScreeningScore对象
        """
        # 计算分子性质
        properties = EnhancedScreeningEvaluator.calculate_molecular_properties(mol)
        
        # 计算各项得分
        affinity_score = EnhancedScreeningEvaluator.assess_affinity_score(best_affinity, num_poses)
        drug_likeness_score, risk_factors = EnhancedScreeningEvaluator.assess_drug_likeness(properties)
        confidence_score = EnhancedScreeningEvaluator.assess_confidence_score(
            best_affinity, num_poses, reliability_score, affinities
        )
        
        # 综合得分：亲和力80%，类药性15%，置信度5%
        # 虚拟筛选的首要目标是找到高亲和力化合物
        # 类药性作为次要筛选标准，置信度作为辅助验证
        overall_score = (
            affinity_score * 0.80 +
            drug_likeness_score * 0.15 +
            confidence_score * 0.05
        )
        
        # 对于极高亲和力化合物，给予额外奖励（避免被类药性拉低）
        if best_affinity is not None and best_affinity <= -8.0:
            # 极高亲和力（≤-8 kcal/mol）时，如果综合得分被类药性拉低，给予补偿
            if overall_score < affinity_score * 0.85:
                overall_score = affinity_score * 0.85 + drug_likeness_score * 0.10 + confidence_score * 0.05
                risk_factors.insert(0, "极高亲和力化合物，类药性要求已放宽")
        
        # 确定排名等级
        if overall_score >= 0.75:
            ranking_tier = 'excellent'
            assessment = '优秀候选化合物，具有强结合力，强烈建议进行实验验证'
        elif overall_score >= 0.60:
            ranking_tier = 'good'
            assessment = '良好候选化合物，结合力较强，值得进一步研究'
        elif overall_score >= 0.45:
            ranking_tier = 'moderate'
            assessment = '中等候选化合物，结合力中等，可能需要结构优化'
        else:
            ranking_tier = 'poor'
            assessment = '较差候选化合物，结合力较弱，不建议优先考虑'
        
        return ScreeningScore(
            affinity_score=affinity_score,
            drug_likeness_score=drug_likeness_score,
            confidence_score=confidence_score,
            overall_score=overall_score,
            ranking_tier=ranking_tier,
            assessment=assessment,
            risk_factors=risk_factors
        )





















