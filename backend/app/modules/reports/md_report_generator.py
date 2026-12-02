# -*- coding: utf-8 -*-
"""
MD分析报告生成器

该模块负责：
1. 生成MD模拟的HTML分析报告
2. 整合RMSD、RMSF、能量分析结果
3. 提供专业的可视化展示
"""

import os
import json
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use('Agg')  # 使用非GUI后端
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    logger.warning("matplotlib未安装，图表生成功能将受限")

def _render_md_line_svg(series_list, title: str, y_label: str, x_label: str) -> str:
    """生成离线内联 SVG 折线图，确保无外部 CDN 依赖也可正常渲染。"""
    valid = [(name, color, [float(v) for v in vals]) for name, color, vals in series_list if vals]
    if not valid:
        return '<p style="color:#6b7280;text-align:center;">暂无时序数据</p>'
    all_vals = [v for _, _, vals in valid for v in vals]
    min_y, max_y = min(all_vals), max(all_vals)
    span_y = max_y - min_y if max_y != min_y else 1.0
    w, h = 640, 210
    pad_l, pad_r, pad_t, pad_b = 54, 20, 30, 38
    cw, ch = w - pad_l - pad_r, h - pad_t - pad_b
    polylines = []
    legend = []
    for idx, (name, color, vals) in enumerate(valid):
        n = max(1, len(vals) - 1)
        pts = []
        for i, v in enumerate(vals):
            x = pad_l + (i / n) * cw
            y = pad_t + ch - ((v - min_y) / span_y) * ch
            pts.append(f"{x:.1f},{y:.1f}")
        polylines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(pts)}"/>')
        lx = pad_l + idx * 120
        legend.append(f'<rect x="{lx}" y="12" width="10" height="4" fill="{color}"/><text x="{lx + 14}" y="17" font-size="11" fill="#334155">{name}</text>')
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;height:auto;background:#fff;border:1px solid #e5e7eb;border-radius:6px;">'
        f'<text x="{w - pad_r}" y="17" text-anchor="end" font-size="12" font-weight="600" fill="#1e293b">{title}</text>'
        f'{"".join(legend)}{"".join(polylines)}'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ch}" stroke="#cbd5e1"/>'
        f'<line x1="{pad_l}" y1="{pad_t + ch}" x2="{pad_l + cw}" y2="{pad_t + ch}" stroke="#cbd5e1"/>'
        f'<text x="{pad_l - 4}" y="{pad_t + 8}" text-anchor="end" font-size="10" fill="#64748b">{max_y:.2f}</text>'
        f'<text x="{pad_l - 4}" y="{pad_t + ch}" text-anchor="end" font-size="10" fill="#64748b">{min_y:.2f}</text>'
        f'<text x="{w / 2:.1f}" y="{h - 10}" text-anchor="middle" font-size="10" fill="#64748b">{x_label} ({y_label})</text>'
        f'</svg>'
    )


class MDReportGenerator:
    """MD分析报告生成器"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def generate_report(
        self,
        md_analysis: Any,
        inhibitor_analyses: Optional[list] = None,
        receptor_name: str = "Unknown",
        output_path: Path = None,
        simulation_type: str = "apo"
    ) -> Path:
        """
        生成MD分析报告

        Args:
            md_analysis: MD分析结果
            inhibitor_analyses: 抑制剂分析结果
            receptor_name: 受体名称
            output_path: 输出路径
            simulation_type: 模拟类型 ("apo" 或 "complex")

        Returns:
            报告文件路径
        """
        if output_path is None:
            output_path = Path("md_report.html")

        # 生成HTML内容
        html_content = self._generate_html_report(
            md_analysis, inhibitor_analyses, receptor_name, simulation_type
        )

        # 写入文件
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        self.logger.info(f"MD分析报告已生成: {output_path}")
        return output_path

    def _generate_html_report(
        self,
        md_analysis: Any,
        inhibitor_analyses: Optional[list],
        receptor_name: str,
        simulation_type: str
    ) -> str:
        """生成HTML报告内容"""

        # 获取分析数据
        rmsd_data = getattr(md_analysis, 'rmsd_analysis', None)
        rmsf_data = getattr(md_analysis, 'rmsf_analysis', None)
        energy_data = getattr(md_analysis, 'energy_analysis', None)

        html = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MD模拟分析报告 - {receptor_name}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        .header {{
            text-align: center;
            margin-bottom: 40px;
            border-bottom: 2px solid #3b82f6;
            padding-bottom: 20px;
        }}
        .section {{
            margin-bottom: 40px;
        }}
        .section h2 {{
            color: #1f2937;
            border-left: 4px solid #3b82f6;
            padding-left: 15px;
            margin-bottom: 20px;
        }}
        .metric-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }}
        .metric-card {{
            background: #f8fafc;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
            border: 1px solid #e2e8f0;
        }}
        .metric-value {{
            font-size: 2em;
            font-weight: bold;
            color: #3b82f6;
        }}
        .metric-label {{
            color: #64748b;
            margin-top: 5px;
        }}
        .chart-container {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            border: 1px solid #e2e8f0;
            margin-bottom: 20px;
        }}
        .simulation-type {{
            display: inline-block;
            padding: 5px 15px;
            background: {'#dbeafe' if simulation_type == 'apo' else '#fef3c7'};
            color: {'#1e40af' if simulation_type == 'apo' else '#92400e'};
            border-radius: 20px;
            font-size: 0.9em;
            font-weight: bold;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>分子动力学模拟分析报告</h1>
            <p><strong>受体:</strong> {receptor_name}</p>
            <p><strong>模拟类型:</strong> <span class="simulation-type">
                {'单蛋白MD (Apo Protein MD)' if simulation_type == 'apo' else '复合物MD (Protein-Ligand Complex MD)'}
            </span></p>
            <p><strong>生成时间:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>

        {self._generate_rmsd_section(rmsd_data)}
        {self._generate_rmsf_section(rmsf_data)}
        {self._generate_energy_section(energy_data)}
        {self._generate_complex_section(md_analysis, simulation_type)}
        {self._generate_targetability_section(md_analysis)}
        {self._generate_guidance_section(md_analysis, simulation_type)}

    </div>

    <script>
        // 页面加载完成后初始化图表
        document.addEventListener('DOMContentLoaded', function() {{
            {self._generate_chart_scripts(rmsd_data, rmsf_data, energy_data, simulation_type)}
        }});
    </script>
</body>
</html>
        """

        return html

    def _generate_rmsd_section(self, rmsd_data) -> str:
        """生成RMSD分析部分"""
        if not rmsd_data:
            return ""

        rmsd_values = getattr(rmsd_data, 'rmsd_values', [])
        average_rmsd = getattr(rmsd_data, 'mean_rmsd', 0)
        stability_level = getattr(rmsd_data, 'stability_level', 'unknown')

        return f"""
        <div class="section">
            <h2>蛋白骨架RMSD分析</h2>
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value">{average_rmsd:.2f} Å</div>
                    <div class="metric-label">平均RMSD</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{max(rmsd_values) if rmsd_values else 0:.2f} Å</div>
                    <div class="metric-label">最大RMSD</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{stability_level.title()}</div>
                    <div class="metric-label">稳定性等级</div>
                </div>
            </div>
            <div class="chart-container">
                {_render_md_line_svg([("RMSD (A)", "#3b82f6", getattr(rmsd_data, "rmsd_values", []))], "RMSD 轨迹", "Å", "时间点")}
            </div>
        </div>
        """

    def _generate_rmsf_section(self, rmsf_data) -> str:
        """生成RMSF分析部分"""
        if not rmsf_data:
            return ""

        rmsf_values = getattr(rmsf_data, 'rmsf_values', [])
        average_rmsf = getattr(rmsf_data, 'mean_rmsf', 0)

        return f"""
        <div class="section">
            <h2>残基RMSF分析</h2>
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value">{average_rmsf:.2f} Å</div>
                    <div class="metric-label">平均RMSF</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{len([x for x in rmsf_values if x > 2.0])}</div>
                    <div class="metric-label">高柔性残基数</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{len([x for x in rmsf_values if x < 1.0])}</div>
                    <div class="metric-label">低柔性残基数</div>
                </div>
            </div>
            <div class="chart-container">
                {_render_md_line_svg([("RMSF (A)", "#10b981", rmsf_values)], "残基 RMSF 分布", "Å", "残基编号")}
            </div>
        </div>
        """

    def _generate_energy_section(self, energy_data) -> str:
        """生成能量分析部分"""
        if not energy_data:
            return ""

        avg_potential = getattr(energy_data, 'average_potential', 0)
        avg_kinetic = getattr(energy_data, 'average_kinetic', 0)
        avg_total = getattr(energy_data, 'average_total', 0)

        return f"""
        <div class="section">
            <h2>系统能量分析</h2>
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value">{avg_potential:.1f}</div>
                    <div class="metric-label">平均势能 (kJ/mol)</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{avg_kinetic:.1f}</div>
                    <div class="metric-label">平均动能 (kJ/mol)</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{avg_total:.1f}</div>
                    <div class="metric-label">平均总能量 (kJ/mol)</div>
                </div>
            </div>
            <div class="chart-container">
                {_render_md_line_svg([("势能", "#ef4444", getattr(energy_data, "potential_energy", [])), ("动能", "#3b82f6", getattr(energy_data, "kinetic_energy", [])), ("总能量", "#10b981", getattr(energy_data, "total_energy", []))], "系统能量变化", "kJ/mol", "时间帧")}
            </div>
        </div>
        """

    def _generate_complex_section(self, md_analysis, simulation_type) -> str:
        """生成复合物特定分析部分"""
        if simulation_type != "complex":
            return ""

        ligand_rmsd = getattr(md_analysis, 'ligand_rmsd_analysis', None)
        hbond_analysis = getattr(md_analysis, 'hbond_analysis', None)

        html = '<div class="section"><h2>复合物分析</h2>'

        if ligand_rmsd:
            html += f"""
            <h3>配体RMSD分析</h3>
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value">{getattr(ligand_rmsd, 'average_rmsd', 0):.2f} Å</div>
                    <div class="metric-label">平均配体RMSD</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{getattr(ligand_rmsd, 'binding_stability', 'unknown').title()}</div>
                    <div class="metric-label">结合稳定性</div>
                </div>
            </div>
            """

        if hbond_analysis:
            html += f"""
            <h3>氢键分析</h3>
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value">{getattr(hbond_analysis, 'average_hbonds', 0)}</div>
                    <div class="metric-label">平均氢键数</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{getattr(hbond_analysis, 'hbond_occupancy', 0)*100:.1f}%</div>
                    <div class="metric-label">氢键占有率</div>
                </div>
            </div>
            """

        html += '</div>'
        return html

    def _generate_targetability_section(self, md_analysis) -> str:
        """生成成靶性评估部分"""
        assessment = getattr(md_analysis, 'targetability_assessment', None)
        if not assessment:
            return ""

        stability_score = getattr(assessment, 'stability_score', 0)
        binding_score = getattr(assessment, 'binding_site_score', 0)
        drugability_score = getattr(assessment, 'drugability_score', 0)
        overall_score = getattr(assessment, 'overall_score', 0)
        recommendation = getattr(assessment, 'recommendation', '')

        return f"""
        <div class="section">
            <h2>成靶性评估</h2>
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value">{stability_score*100:.0f}%</div>
                    <div class="metric-label">结构稳定性</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{binding_score*100:.0f}%</div>
                    <div class="metric-label">结合位点质量</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{drugability_score*100:.0f}%</div>
                    <div class="metric-label">药物可及性</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{overall_score*100:.0f}%</div>
                    <div class="metric-label">综合评分</div>
                </div>
            </div>
            <div style="background: #f8fafc; padding: 20px; border-radius: 8px; margin-top: 20px;">
                <h3 style="margin-top: 0; color: #1f2937;">评估结论</h3>
                <p style="margin-bottom: 0; color: #64748b;">{recommendation}</p>
            </div>
        </div>
        """

    def _generate_guidance_section(self, md_analysis, simulation_type) -> str:
        """生成动力学结果判读与适用域红线指导。"""
        rmsd_data = getattr(md_analysis, 'rmsd_analysis', None)
        rmsf_data = getattr(md_analysis, 'rmsf_analysis', None)
        ligand_rmsd = getattr(md_analysis, 'ligand_rmsd_analysis', None)
        hbond_analysis = getattr(md_analysis, 'hbond_analysis', None)

        mean_prot_rmsd = float(getattr(rmsd_data, 'mean_rmsd', 0) or 0) if rmsd_data else None
        rmsf_vals = getattr(rmsf_data, 'rmsf_values', []) if rmsf_data else []
        high_flex_cnt = len([x for x in rmsf_vals if float(x) > 2.0])
        lig_rmsd_val = float(getattr(ligand_rmsd, 'average_rmsd', 0) or 0) if ligand_rmsd else None
        hbond_occ = float(getattr(hbond_analysis, 'hbond_occupancy', 0) or 0) if hbond_analysis else None

        findings = []
        if simulation_type == "complex" and lig_rmsd_val is not None:
            if lig_rmsd_val <= 2.0 and (hbond_occ is None or hbond_occ >= 0.35):
                findings.append(
                    f"复合物结合姿态动力学自洽：配体平均 RMSD 为 {lig_rmsd_val:.2f} Å（≤ 2.0 Å），"
                    "可作为高置信构象进入 AgroDock 抗药性突变扫描、定点诱变设计或直接结合测定（SPR/ITC/MST）。"
                )
            else:
                findings.append(
                    f"结合姿态存在构象波动或漂移风险（配体平均 RMSD {lig_rmsd_val:.2f} Å）："
                    "建议结合氢键占有率检查备选口袋构象，或启用 AgroDock-Pro 共折叠与局部诱导契合重采样。"
                )
        elif mean_prot_rmsd is not None:
            if mean_prot_rmsd <= 2.5:
                findings.append(
                    f"受体整体骨架稳定（平均 RMSD {mean_prot_rmsd:.2f} Å），适合作为结构基础开展下游口袋识别与配体对接。"
                )
            else:
                findings.append(
                    f"受体骨架波动较显著（平均 RMSD {mean_prot_rmsd:.2f} Å），静态刚性对接易受构象偏移影响，建议使用 MD 系综多帧结构或 AgroDock-Pro 共折叠。"
                )

        if high_flex_cnt > 10:
            findings.append(
                f"检出 {high_flex_cnt} 个高柔性残基（RMSF > 2.0 Å）：若这些残基位于结合口袋门控环（Loop）区，"
                "评估抗药性突变或柔性长尾先导分子时务必启用局部诱导契合（IFD），避免刚性假设导致假阴性或假阳性。"
            )
        if not findings:
            findings.append("建议结合轨迹收敛性与氢键网络延续性综合评估构象稳定性。")

        items_html = "".join(f"<li style='margin-bottom:6px;'>{item}</li>" for item in findings)
        return f"""
        <div class="section">
            <h2>动力学结果解读、适用域边界与下一步指导</h2>
            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:18px; color:#334155; font-size:14px; line-height:1.65;">
                <h3 style="margin-top:0; color:#0f172a;">1. 轨迹结论与建模行动</h3>
                <ul style="padding-left:20px; margin-top:6px;">{items_html}</ul>
                <h3 style="margin-top:14px; color:#92400e;">2. 适用域红线声明</h3>
                <ul style="padding-left:20px; margin-top:6px; margin-bottom:0; color:#78350f;">
                    <li style="margin-bottom:6px;">短时单一轨迹未观察到漂移仅能排除明显的结合假阳性姿态，不能单独证明绝对结合自由能（ΔG）或替代独立多重复轨迹验证。</li>
                    <li>如需用于耐药突变因果解析，请结合独立结合测定（SPR/MST/ITC）以及突变体表达折叠质控（NanoDSF/CD/SEC）。</li>
                </ul>
            </div>
        </div>
        """

    def _generate_chart_scripts(self, rmsd_data, rmsf_data, energy_data, simulation_type) -> str:
        """离线内联 SVG 已直接内嵌于图表容器，无需额外外部图表脚本。"""
        return ""


def generate_md_report(
    md_analysis: Any,
    inhibitor_analyses: Optional[list] = None,
    receptor_name: str = "Unknown",
    output_path: Path = None,
    simulation_type: str = "apo"
) -> Path:
    """
    生成MD分析报告的便捷函数

    Args:
        md_analysis: MD分析结果
        inhibitor_analyses: 抑制剂分析结果
        receptor_name: 受体名称
        output_path: 输出路径
        simulation_type: 模拟类型

    Returns:
        报告文件路径
    """
    generator = MDReportGenerator()
    return generator.generate_report(
        md_analysis, inhibitor_analyses, receptor_name, output_path, simulation_type
    )