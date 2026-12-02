# -*- coding: utf-8 -*-
"""
蛋白成靶性评估模块

该模块负责：
1. 评估蛋白是否适合作为药物靶点
2. 分析结合位点特征
3. 评估成药性
4. 提供风险评估和改进建议
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict
from pathlib import Path
import logging

from md_analysis import MDTrajectoryAnalysis, RMSFAnalysis
from app.modules.reports.inhibitor_guide import InhibitorAnalysis, BindingSiteInfo

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TargetabilityAssessment:
    """成靶性评估结果"""
    targetability_score: float  # 0-1，成靶性评分
    druggability_level: str  # high, moderate, low
    binding_site_accessibility: float  # 0-1，结合位点可及性
    binding_site_depth: Optional[float] = None  # 结合位点深度（Å）
    key_residue_conservation: Optional[float] = None  # 关键残基保守性（0-1）
    flexibility_assessment: str = "unknown"  # stable, moderate, flexible
    risks: List[str] = field(default_factory=list)  # 风险列表
    recommendations: List[str] = field(default_factory=list)  # 改进建议
    assessment_summary: str = ""
    # 新增：详细分析信息
    scoring_factors: Dict[str, Dict] = field(default_factory=dict)  # 评分因子详情
    detailed_analysis: Dict[str, any] = field(default_factory=dict)  # 详细分析数据
    binding_site_characteristics: Dict[str, any] = field(default_factory=dict)  # 结合位点特征
    structural_stability_metrics: Dict[str, any] = field(default_factory=dict)  # 结构稳定性指标


class TargetabilityAssessor:
    """蛋白成靶性评估器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def assess_targetability(
        self,
        md_analysis: Optional[MDTrajectoryAnalysis] = None,
        inhibitor_analyses: Optional[List[InhibitorAnalysis]] = None,
        receptor_pdb_path: Optional[Path] = None
    ) -> TargetabilityAssessment:
        """
        评估蛋白成靶性
        
        Args:
            md_analysis: MD轨迹分析结果（可选）
            inhibitor_analyses: 抑制剂分析结果（可选）
            receptor_pdb_path: 受体PDB文件路径（可选）
            
        Returns:
            TargetabilityAssessment对象
        """
        scores = []
        factors = []
        scoring_factors = {}  # 存储每个因子的详细评分信息
        detailed_analysis = {}  # 详细分析数据
        binding_site_characteristics = {}  # 结合位点特征
        structural_stability_metrics = {}  # 结构稳定性指标
        
        # 1. 结合位点可及性评估（基于抑制剂分析）
        if inhibitor_analyses:
            binding_sites = [inh.binding_site_info for inh in inhibitor_analyses if inh.binding_site_info]
            if binding_sites:
                accessibility_result = self._assess_binding_site_accessibility_detailed(binding_sites)
                accessibility_score = accessibility_result['score']
                scores.append(accessibility_score)
                factors.append("结合位点可及性")
                scoring_factors['binding_site_accessibility'] = {
                    'score': accessibility_score,
                    'weight': 0.25,
                    'description': '评估结合位点是否容易被小分子配体接近和结合',
                    'criteria': accessibility_result['criteria'],
                    'details': accessibility_result['details']
                }
                binding_site_characteristics.update(accessibility_result['characteristics'])
            else:
                accessibility_score = 0.5
                scoring_factors['binding_site_accessibility'] = {
                    'score': 0.5,
                    'weight': 0.25,
                    'description': '结合位点可及性（数据不足，使用默认值）',
                    'criteria': '未检测到明确的结合位点信息',
                    'details': '建议进行抑制剂分析以获取更准确的评估'
                }
        else:
            accessibility_score = 0.5
            scoring_factors['binding_site_accessibility'] = {
                'score': 0.5,
                'weight': 0.25,
                'description': '结合位点可及性（数据不足，使用默认值）',
                'criteria': '未提供抑制剂分析数据',
                'details': '建议上传已知抑制剂进行结合位点分析'
            }
        
        # 2. 结构稳定性评估（基于MD RMSD）
        if md_analysis and md_analysis.rmsd_analysis:
            stability_result = self._assess_structural_stability_detailed(md_analysis.rmsd_analysis)
            stability_score = stability_result['score']
            scores.append(stability_score)
            factors.append("结构稳定性")
            flexibility = md_analysis.rmsd_analysis.stability_level
            scoring_factors['structural_stability'] = {
                'score': stability_score,
                'weight': 0.30,
                'description': '评估蛋白在MD模拟中的结构稳定性，稳定的结构有利于配体结合',
                'criteria': stability_result['criteria'],
                'details': stability_result['details']
            }
            structural_stability_metrics.update(stability_result['metrics'])
        else:
            stability_score = 0.5
            flexibility = "unknown"
            scoring_factors['structural_stability'] = {
                'score': 0.5,
                'weight': 0.30,
                'description': '结构稳定性（数据不足，使用默认值）',
                'criteria': '未提供MD轨迹分析数据',
                'details': '建议完成MD模拟以获得结构稳定性评估'
            }
        
        # 3. 结合位点柔性评估（基于RMSF）
        if md_analysis and md_analysis.rmsf_analysis:
            flexibility_result = self._assess_binding_site_flexibility_detailed(md_analysis.rmsf_analysis)
            flexibility_score = flexibility_result['score']
            scores.append(flexibility_score)
            factors.append("结合位点柔性")
            scoring_factors['binding_site_flexibility'] = {
                'score': flexibility_score,
                'weight': 0.25,
                'description': '评估结合位点区域的柔性，适度的柔性有利于诱导契合，但过度柔性可能影响特异性',
                'criteria': flexibility_result['criteria'],
                'details': flexibility_result['details']
            }
            structural_stability_metrics.update(flexibility_result['metrics'])
        else:
            flexibility_score = 0.5
            scoring_factors['binding_site_flexibility'] = {
                'score': 0.5,
                'weight': 0.25,
                'description': '结合位点柔性（数据不足，使用默认值）',
                'criteria': '未提供RMSF分析数据',
                'details': '建议完成MD模拟以获得残基柔性分析'
            }
        
        # 4. 基于已知抑制剂的评估
        if inhibitor_analyses:
            inhibitor_result = self._assess_from_inhibitors_detailed(inhibitor_analyses)
            inhibitor_score = inhibitor_result['score']
            scores.append(inhibitor_score)
            factors.append("已知抑制剂评估")
            scoring_factors['inhibitor_evidence'] = {
                'score': inhibitor_score,
                'weight': 0.20,
                'description': '基于已知抑制剂的评估，反映靶点的成药性历史证据',
                'criteria': inhibitor_result['criteria'],
                'details': inhibitor_result['details']
            }
            detailed_analysis['inhibitor_analysis'] = inhibitor_result['analysis']
        else:
            inhibitor_score = 0.3
            scoring_factors['inhibitor_evidence'] = {
                'score': 0.3,
                'weight': 0.20,
                'description': '已知抑制剂评估（数据不足）',
                'criteria': '未提供已知抑制剂数据',
                'details': '建议分析已知抑制剂以提高评估准确性'
            }
        
        # 计算综合评分（加权平均）
        if scores and scoring_factors:
            # 使用加权平均，权重来自scoring_factors
            total_weight = sum(f['weight'] for f in scoring_factors.values())
            if total_weight > 0:
                targetability_score = sum(
                    scoring_factors[factor]['score'] * scoring_factors[factor]['weight']
                    for factor in scoring_factors
                ) / total_weight
            else:
                targetability_score = sum(scores) / len(scores) if scores else 0.5
        else:
            targetability_score = sum(scores) / len(scores) if scores else 0.5
        
        # 确定成药性等级
        if targetability_score >= 0.7:
            druggability_level = "high"
        elif targetability_score >= 0.5:
            druggability_level = "moderate"
        else:
            druggability_level = "low"
        
        # 识别风险和提供建议
        risks = self._identify_risks(md_analysis, inhibitor_analyses, targetability_score)
        recommendations = self._generate_recommendations(
            md_analysis, inhibitor_analyses, targetability_score, risks
        )
        
        # 生成评估总结
        summary = self._generate_summary(
            targetability_score, druggability_level, factors, risks, recommendations
        )
        
        return TargetabilityAssessment(
            targetability_score=targetability_score,
            druggability_level=druggability_level,
            binding_site_accessibility=accessibility_score,
            flexibility_assessment=flexibility,
            risks=risks,
            recommendations=recommendations,
            assessment_summary=summary,
            scoring_factors=scoring_factors,
            detailed_analysis=detailed_analysis,
            binding_site_characteristics=binding_site_characteristics,
            structural_stability_metrics=structural_stability_metrics
        )
    
    def _assess_binding_site_accessibility(self, binding_sites: List[BindingSiteInfo]) -> float:
        """评估结合位点可及性（简化版，保持向后兼容）"""
        result = self._assess_binding_site_accessibility_detailed(binding_sites)
        return result['score']
    
    def _assess_binding_site_accessibility_detailed(self, binding_sites: List[BindingSiteInfo]) -> Dict:
        """评估结合位点可及性（详细版）"""
        if not binding_sites:
            return {
                'score': 0.5,
                'criteria': '未检测到结合位点',
                'details': '无法评估结合位点可及性',
                'characteristics': {}
            }
        
        # 计算结合位点特征
        sizes = [sum(bs.size) for bs in binding_sites]
        avg_size = sum(sizes) / len(sizes)
        min_size = min(sizes)
        max_size = max(sizes)
        
        # 计算结合位点中心位置（用于评估深度）
        centers = [bs.center for bs in binding_sites if bs.center]
        avg_center = [sum(c[i] for c in centers) / len(centers) for i in range(3)] if centers else None
        
        # 评估可及性评分
        if avg_size < 20:
            score = 0.3
            criteria = f"结合位点体积较小（{avg_size:.1f} Å³），可能限制配体结合"
            interpretation = "结合位点过小可能导致配体结合困难，需要设计较小的配体分子"
        elif avg_size < 40:
            score = 0.8
            criteria = f"结合位点体积理想（{avg_size:.1f} Å³），适合中等大小配体结合"
            interpretation = "结合位点大小在理想范围内，有利于配体结合和药物设计"
        elif avg_size < 60:
            score = 0.6
            criteria = f"结合位点体积较大（{avg_size:.1f} Å³），可能影响结合特异性"
            interpretation = "结合位点较大，需要设计较大的配体或考虑多配体结合策略"
        else:
            score = 0.4
            criteria = f"结合位点体积过大（{avg_size:.1f} Å³），可能缺乏结合特异性"
            interpretation = "结合位点过大可能导致非特异性结合，需要仔细设计配体"
        
        return {
            'score': score,
            'criteria': criteria,
            'details': f"检测到 {len(binding_sites)} 个结合位点，平均体积 {avg_size:.1f} Å³（范围：{min_size:.1f}-{max_size:.1f} Å³）。{interpretation}",
            'characteristics': {
                'num_binding_sites': len(binding_sites),
                'avg_volume_angstrom3': round(avg_size, 2),
                'min_volume_angstrom3': round(min_size, 2),
                'max_volume_angstrom3': round(max_size, 2),
                'volume_range': f"{min_size:.1f}-{max_size:.1f} Å³",
                'center_position': avg_center
            }
        }
        
    def _assess_binding_site_flexibility(self, rmsf_analysis: RMSFAnalysis) -> float:
        """评估结合位点柔性（简化版，保持向后兼容）"""
        result = self._assess_binding_site_flexibility_detailed(rmsf_analysis)
        return result['score']
    
    def _assess_binding_site_flexibility_detailed(self, rmsf_analysis: RMSFAnalysis) -> Dict:
        """评估结合位点柔性（详细版）"""
        stable_regions = len(rmsf_analysis.low_flexibility_regions)
        flexible_regions = len(rmsf_analysis.high_flexibility_regions)
        mean_rmsf = rmsf_analysis.mean_rmsf if hasattr(rmsf_analysis, 'mean_rmsf') else 0.0
        max_rmsf = max(rmsf_analysis.rmsf_values) if rmsf_analysis.rmsf_values else 0.0
        
        # 评估柔性评分
        if stable_regions == 0:
            score = 0.3
            criteria = "未检测到稳定区域，结构整体柔性较高"
            interpretation = "高柔性可能影响配体结合的特异性和稳定性"
        elif flexible_regions == 0:
            score = 0.9
            criteria = "未检测到高柔性区域，结构整体稳定"
            interpretation = "稳定的结构有利于配体结合，但可能限制诱导契合机制"
        elif stable_regions > flexible_regions * 2:
            score = 0.8
            criteria = f"稳定区域（{stable_regions}个）显著多于高柔性区域（{flexible_regions}个）"
            interpretation = "结构整体稳定，有利于配体结合"
        elif stable_regions > flexible_regions:
            score = 0.7
            criteria = f"稳定区域（{stable_regions}个）多于高柔性区域（{flexible_regions}个）"
            interpretation = "结构相对稳定，适合配体结合"
        elif stable_regions == flexible_regions:
            score = 0.5
            criteria = f"稳定区域（{stable_regions}个）与高柔性区域（{flexible_regions}个）数量相当"
            interpretation = "结构柔性适中，可能支持诱导契合结合"
        else:
            score = 0.4
            criteria = f"高柔性区域（{flexible_regions}个）多于稳定区域（{stable_regions}个）"
            interpretation = "结构柔性较高，可能影响结合特异性"
        
        return {
            'score': score,
            'criteria': criteria,
            'details': f"平均RMSF: {mean_rmsf:.2f} Å，最大RMSF: {max_rmsf:.2f} Å。{interpretation}",
            'metrics': {
                'mean_rmsf_angstrom': round(mean_rmsf, 2),
                'max_rmsf_angstrom': round(max_rmsf, 2),
                'stable_regions_count': stable_regions,
                'flexible_regions_count': flexible_regions,
                'stability_ratio': round(stable_regions / max(flexible_regions, 1), 2)
            }
        }
    
    def _assess_from_inhibitors(self, inhibitor_analyses: List[InhibitorAnalysis]) -> float:
        """基于已知抑制剂评估（简化版，保持向后兼容）"""
        result = self._assess_from_inhibitors_detailed(inhibitor_analyses)
        return result['score']
    
    def _assess_from_inhibitors_detailed(self, inhibitor_analyses: List[InhibitorAnalysis]) -> Dict:
        """基于已知抑制剂评估（详细版）"""
        num_inhibitors = len(inhibitor_analyses)
        
        # 分析抑制剂特征
        pains_count = sum(1 for inh in inhibitor_analyses if inh.pains_flag)
        valid_inhibitors = num_inhibitors - pains_count
        
        # 分析结合位点一致性
        binding_sites = [inh.binding_site_info for inh in inhibitor_analyses if inh.binding_site_info]
        consistent_sites = len(set(str(bs.center) for bs in binding_sites if bs.center)) if binding_sites else 0
        
        # 评估评分
        if num_inhibitors >= 3:
            score = 0.9
            criteria = f"检测到 {num_inhibitors} 个已知抑制剂，表明靶点具有良好的成药性历史"
            interpretation = "多个已知抑制剂的存在是靶点成药性的强有力证据"
        elif num_inhibitors >= 2:
            score = 0.7
            criteria = f"检测到 {num_inhibitors} 个已知抑制剂，表明靶点具有一定的成药性"
            interpretation = "已知抑制剂的存在表明靶点具有成药潜力"
        elif num_inhibitors >= 1:
            score = 0.6
            criteria = f"检测到 {num_inhibitors} 个已知抑制剂，但数据有限"
            interpretation = "建议分析更多已知抑制剂以提高评估准确性"
        else:
            score = 0.3
            criteria = "未检测到已知抑制剂"
            interpretation = "缺乏已知抑制剂数据，无法基于历史证据评估"
        
        if pains_count > 0:
            criteria += f"（注意：{pains_count} 个抑制剂具有PAINS特征）"
            interpretation += "。部分抑制剂可能具有假阳性风险，需要谨慎评估。"
        
        return {
            'score': score,
            'criteria': criteria,
            'details': f"有效抑制剂数量: {valid_inhibitors}，PAINS抑制剂: {pains_count}。{interpretation}",
            'analysis': {
                'total_inhibitors': num_inhibitors,
                'valid_inhibitors': valid_inhibitors,
                'pains_inhibitors': pains_count,
                'binding_site_consistency': consistent_sites,
                'has_binding_site_data': len(binding_sites) > 0
            }
        }
    
    def _identify_risks(
        self,
        md_analysis: Optional[MDTrajectoryAnalysis],
        inhibitor_analyses: Optional[List[InhibitorAnalysis]],
        targetability_score: float
    ) -> List[str]:
        """识别风险"""
        risks = []
        
        if targetability_score < 0.5:
            risks.append("成靶性评分较低，可能需要进一步优化结构或寻找其他靶点")
        
        if md_analysis and md_analysis.rmsd_analysis:
            if md_analysis.rmsd_analysis.stability_level == "unstable":
                risks.append("蛋白结构不稳定，可能影响配体结合")
        
        if md_analysis and md_analysis.rmsf_analysis:
            if len(md_analysis.rmsf_analysis.high_flexibility_regions) > 5:
                risks.append("存在多个高柔性区域，可能影响结合特异性")
        
        if inhibitor_analyses:
            pains_count = sum(1 for inh in inhibitor_analyses if inh.pains_flag)
            if pains_count > 0:
                risks.append(f"检测到 {pains_count} 个抑制剂具有PAINS特征，可能存在假阳性风险")
        
        return risks
    
    def _generate_recommendations(
        self,
        md_analysis: Optional[MDTrajectoryAnalysis],
        inhibitor_analyses: Optional[List[InhibitorAnalysis]],
        targetability_score: float,
        risks: List[str]
    ) -> List[str]:
        """生成改进建议"""
        recommendations = []
        
        if targetability_score < 0.7:
            recommendations.append("建议进行更长时间的MD模拟以获得更稳定的结构")
            recommendations.append("建议分析更多已知抑制剂以更好地理解结合模式")
        
        if md_analysis and md_analysis.rmsd_analysis:
            if md_analysis.rmsd_analysis.stability_level == "unstable":
                recommendations.append("建议使用Ensemble Docking考虑受体柔性")
        
        if md_analysis and md_analysis.rmsf_analysis:
            if len(md_analysis.rmsf_analysis.low_flexibility_regions) > 0:
                recommendations.append("已识别稳定结合位点，建议针对这些区域设计配体")
        
        if not inhibitor_analyses or len(inhibitor_analyses) < 2:
            recommendations.append("建议分析更多已知抑制剂以提高评估准确性")
        
        return recommendations
    
    def _assess_structural_stability_detailed(self, rmsd_analysis) -> Dict:
        """评估结构稳定性（详细版）"""
        mean_rmsd = rmsd_analysis.mean_rmsd if hasattr(rmsd_analysis, 'mean_rmsd') else 0.0
        std_rmsd = rmsd_analysis.std_rmsd if hasattr(rmsd_analysis, 'std_rmsd') else 0.0
        stability_score = rmsd_analysis.stability_score if hasattr(rmsd_analysis, 'stability_score') else 0.5
        stability_level = rmsd_analysis.stability_level if hasattr(rmsd_analysis, 'stability_level') else 'unknown'
        
        # 评估稳定性
        if stability_level == 'stable':
            criteria = f"结构稳定（平均RMSD: {mean_rmsd:.2f} Å，标准差: {std_rmsd:.2f} Å）"
            interpretation = "结构在MD模拟中保持稳定，有利于配体结合"
        elif stability_level == 'moderate':
            criteria = f"结构中等稳定（平均RMSD: {mean_rmsd:.2f} Å，标准差: {std_rmsd:.2f} Å）"
            interpretation = "结构存在一定波动，建议考虑使用Ensemble Docking"
        else:
            criteria = f"结构不稳定（平均RMSD: {mean_rmsd:.2f} Å，标准差: {std_rmsd:.2f} Å）"
            interpretation = "结构在MD模拟中波动较大，可能影响配体结合预测"
        
        return {
            'score': stability_score,
            'criteria': criteria,
            'details': f"稳定性等级: {stability_level}。{interpretation}",
            'metrics': {
                'mean_rmsd_angstrom': round(mean_rmsd, 2),
                'std_rmsd_angstrom': round(std_rmsd, 2),
                'stability_level': stability_level,
                'stability_score': round(stability_score, 3)
            }
        }
    
    def _generate_summary(
        self,
        targetability_score: float,
        druggability_level: str,
        factors: List[str],
        risks: List[str],
        recommendations: List[str]
    ) -> str:
        """生成评估总结（专业版）"""
        # 根据评分生成专业描述
        if targetability_score >= 0.7:
            level_desc = "该蛋白靶点具有较高的成药潜力"
            confidence = "高"
        elif targetability_score >= 0.5:
            level_desc = "该蛋白靶点具有中等的成药潜力"
            confidence = "中等"
        else:
            level_desc = "该蛋白靶点的成药潜力较低"
            confidence = "低"
        
        summary_parts = [
            f"【总体评估】{level_desc}，综合成靶性评分为 {targetability_score:.2f}（{druggability_level}等级），评估置信度：{confidence}。",
            f"【评估维度】本次评估基于以下 {len(factors)} 个关键维度：{', '.join(factors)}。",
        ]
        
        if risks:
            summary_parts.append(f"【风险提示】识别到 {len(risks)} 个潜在风险因素，需要重点关注。")
        
        if recommendations:
            summary_parts.append(f"【优化建议】提供 {len(recommendations)} 条针对性改进建议，可进一步提升成靶性评估的准确性。")
        
        summary_parts.append("【结论】建议结合具体研究目标和实验验证，综合判断该靶点的成药可行性。")
        
        return " ".join(summary_parts)





