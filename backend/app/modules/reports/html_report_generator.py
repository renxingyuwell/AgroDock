# -*- coding: utf-8 -*-
"""
HTML 交互式报告生成器

生成交互式 HTML 报告，支持图表交互、构象切换等功能。
"""

import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime
import json

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

try:
    from jinja2 import Template
    JINJA2_AVAILABLE = True
except ImportError:
    JINJA2_AVAILABLE = False

logger = logging.getLogger(__name__)

if not JINJA2_AVAILABLE:
    # 这里只是日志提示，真正的开关由 main.py 中的 HTML_REPORT_AVAILABLE 控制
    logger.warning("jinja2 未安装，无法生成 HTML 报告，请在后端环境中执行: pip install jinja2")

from app.services.docking_service import DockingResult, DockingPose, DockingConfig

try:
    from app.modules.analysis.conformation_clustering import ConformationClustering, ClusteringResult
    CLUSTERING_AVAILABLE = True
except ImportError:
    CLUSTERING_AVAILABLE = False


def _sanitize_en_report_text(text: Any) -> str:
    """Translate known Chinese report phrases or strip residual CJK characters for EN HTML reports."""
    s = str(text or "")
    replacements = [
        ("氢键", "Hydrogen Bond"),
        ("疏水作用", "Hydrophobic"),
        ("疏水", "Hydrophobic"),
        ("盐桥", "Salt Bridge"),
        ("卤键", "Halogen Bond"),
        ("水桥", "Water Bridge"),
        ("金属配位", "Metal Coordination"),
        ("不可由对接分数推导", "Not derivable from docking score"),
        ("需实验测定", "Requires wet-lab Kd/Ki assay"),
        ("单范式或 Fast 模式未满足双模型一致共识", "Single-engine or Fast mode without dual-model consensus"),
        ("未开启双次独立验证", "Native two-call verification disabled"),
        ("姿态未通过物理门控", "Pose failed physical gate"),
        ("构象位于口袋外", "Out-of-pocket placement"),
    ]
    for src, dst in replacements:
        s = s.replace(src, dst)
    if any("\u4e00" <= ch <= "\u9fff" for ch in s):
        cleaned = "".join(ch if ord(ch) < 128 else ("-" if ch in "—–" else "") for ch in s).strip()
        return cleaned or "See structural metrics and audit flags above."
    return s


def _render_energy_chart_svg(affinities: List[float], lang: str = "zh") -> str:
    """生成离线内联 SVG 协议内排序分分布图（零外部 CDN 依赖）。"""
    is_en = str(lang or "").strip().lower().startswith("en")
    if not affinities:
        msg = "No docking energy data available" if is_en else "无能量数据可供分析"
        return f'<p style="color: #6b7280; text-align: center; padding: 32px;">{msg}</p>'
    sorted_vals = sorted(float(v) for v in affinities)
    n = len(sorted_vals)
    min_v = min(sorted_vals)
    max_v = max(sorted_vals)
    span = max_v - min_v if max_v != min_v else 1.0
    w, h = 680, 220
    pad_l, pad_r, pad_t, pad_b = 56, 24, 34, 44
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    step = cw / max(1, n)
    bar_w = max(6.0, min(42.0, step * 0.68))
    bars = []
    for idx, val in enumerate(sorted_vals):
        norm = (max_v - val) / span if max_v != min_v else 1.0
        bar_h = max(8.0, norm * ch)
        x = pad_l + idx * step + (step - bar_w) / 2.0
        y = pad_t + (ch - bar_h)
        color = "#1e40af" if idx == 0 else "#60a5fa"
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
            f'fill="{color}" rx="3"><title>Pose #{idx + 1}: {val:.2f} kcal/mol</title></rect>'
        )
    title_txt = (
        f"In-Protocol Ranking Score Distribution ({n} poses, Best {min_v:.2f} kcal/mol)"
        if is_en else
        f"协议内排序分分布（共 {n} 个构象，最优 {min_v:.2f} kcal/mol）"
    )
    lbl_best = f"Best {min_v:.2f}" if is_en else f"最优 {min_v:.2f}"
    lbl_axis = "Pose Rank Index / kcal/mol" if is_en else "排序序号 / kcal/mol"
    lbl_worst = f"Last {max_v:.2f}" if is_en else f"末位 {max_v:.2f}"
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;height:auto;'
        f'background:#ffffff;border:1px solid #e5e7eb;border-radius:8px;display:block;margin:0 auto;" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<text x="{w / 2:.1f}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#1e40af">'
        f'{title_txt}</text>'
        f'{"".join(bars)}'
        f'<line x1="{pad_l}" y1="{pad_t + ch}" x2="{pad_l + cw}" y2="{pad_t + ch}" stroke="#cbd5e1" stroke-width="1"/>'
        f'<text x="{pad_l}" y="{h - 14}" font-size="11" fill="#64748b">{lbl_best}</text>'
        f'<text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="11" fill="#64748b">{lbl_axis}</text>'
        f'<text x="{pad_l + cw}" y="{h - 14}" text-anchor="end" font-size="11" fill="#64748b">{lbl_worst}</text>'
        f'</svg>'
    )


def _render_cluster_chart_svg(clusters: List[Any], lang: str = "zh") -> str:
    """生成离线内联 SVG 构象聚类柱状图（零外部 CDN 依赖）。"""
    if not clusters:
        return ""
    is_en = str(lang or "").strip().lower().startswith("en")
    n = len(clusters)
    max_size = max((int(getattr(c, "num_poses", 0) or 0) for c in clusters), default=1) or 1
    w, h = 680, 210
    pad_l, pad_r, pad_t, pad_b = 56, 24, 34, 42
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    step = cw / max(1, n)
    bar_w = max(14.0, min(56.0, step * 0.56))
    bars = []
    for idx, c in enumerate(clusters):
        cid = getattr(c, "cluster_id", idx + 1)
        sz = int(getattr(c, "num_poses", 0) or 0)
        avg = float(getattr(c, "avg_affinity", 0.0) or 0.0)
        bar_h = max(8.0, (sz / max_size) * ch)
        x = pad_l + idx * step + (step - bar_w) / 2.0
        y = pad_t + (ch - bar_h)
        color = "#10b981" if idx == 0 else "#3b82f6"
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{color}" rx="3">'
            f'<title>Cluster {cid}: {sz} poses, avg {avg:.2f} kcal/mol</title></rect>'
            f'<text x="{x + bar_w / 2.0:.1f}" y="{max(pad_t + 10, y - 5):.1f}" text-anchor="middle" font-size="11" fill="#334155">{sz}</text>'
            f'<text x="{x + bar_w / 2.0:.1f}" y="{h - 14}" text-anchor="middle" font-size="11" fill="#64748b">C{cid} ({avg:.1f})</text>'
        )
    ctitle = "Conformational Cluster Size & Mean Score" if is_en else "构象聚类规模与均值分布"
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;height:auto;'
        f'background:#ffffff;border:1px solid #e5e7eb;border-radius:8px;display:block;margin:0 auto;" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<text x="{w / 2:.1f}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#1e40af">'
        f'{ctitle}</text>'
        f'{"".join(bars)}'
        f'<line x1="{pad_l}" y1="{pad_t + ch}" x2="{pad_l + cw}" y2="{pad_t + ch}" stroke="#cbd5e1" stroke-width="1"/>'
        f'</svg>'
    )


class HTMLReportGenerator:
    """HTML 交互式报告生成器"""
    
    HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>分子对接分析报告 - {{ task_id }}</title>
    <style>
        :root {
            --primary-color: #1e40af;
            --primary-light: #eff6ff;
            --secondary-color: #3b82f6;
            --text-main: #1f2937;
            --text-muted: #6b7280;
            --bg-body: #f8fafc;
            --card-bg: #ffffff;
            --border-color: #e5e7eb;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
        }
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: 'Inter', 'Microsoft YaHei', 'Arial', sans-serif;
            line-height: 1.6;
            color: var(--text-main);
            background-color: var(--bg-body);
            padding: 40px 20px;
        }
        .container {
            max-width: 1000px;
            margin: 0 auto;
            background: var(--card-bg);
            padding: 50px;
            border-radius: 20px;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.1), 0 8px 10px -6px rgba(0, 0, 0, 0.1);
        }
        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 40px;
            padding-bottom: 20px;
            border-bottom: 2px solid var(--primary-light);
        }
        h1 {
            color: var(--primary-color);
            font-size: 32px;
            font-weight: 800;
        }
        h2 {
            color: var(--primary-color);
            margin-top: 50px;
            margin-bottom: 20px;
            font-size: 24px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        h2::before {
            content: '';
            display: inline-block;
            width: 4px;
            height: 24px;
            background: var(--primary-color);
            border-radius: 2px;
        }
        h3 {
            color: var(--text-main);
            margin-top: 30px;
            margin-bottom: 15px;
            font-size: 18px;
            font-weight: 700;
        }
        .task-meta {
            color: var(--text-muted);
            font-size: 14px;
            background: var(--bg-body);
            padding: 15px 25px;
            border-radius: 12px;
            margin-bottom: 30px;
        }
        .summary-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin: 30px 0;
        }
        .metric-card {
            background: var(--primary-light);
            padding: 25px;
            border-radius: 16px;
            border: 1px solid rgba(30, 64, 175, 0.1);
            transition: transform 0.2s;
        }
        .metric-card:hover {
            transform: translateY(-2px);
        }
        .metric-label {
            font-size: 14px;
            color: var(--primary-color);
            font-weight: 600;
            margin-bottom: 8px;
            display: block;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .metric-value {
            font-size: 28px;
            font-weight: 800;
            color: var(--primary-color);
        }
        .status-badge {
            display: inline-flex;
            align-items: center;
            padding: 4px 12px;
            border-radius: 9999px;
            font-size: 14px;
            font-weight: 600;
        }
        .status-high { background: #d1fae5; color: #065f46; }
        .status-medium { background: #fef3c7; color: #92400e; }
        .status-low { background: #fee2e2; color: #b91c1c; }

        table {
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
            margin: 25px 0;
            border: 1px solid var(--border-color);
            border-radius: 12px;
            overflow: hidden;
        }
        th {
            background: var(--bg-body);
            color: var(--text-main);
            font-weight: 700;
            text-align: left;
            padding: 15px 20px;
            border-bottom: 1px solid var(--border-color);
        }
        td {
            padding: 15px 20px;
            border-bottom: 1px solid var(--border-color);
            background: #fff;
        }
        tr:last-child td { border-bottom: none; }
        
        .knowledge-box {
            background: #fdf2f8;
            border: 1px solid #fbcfe8;
            border-radius: 16px;
            padding: 25px;
            margin: 30px 0;
        }
        .knowledge-title {
            color: #be185d;
            font-weight: 800;
            margin-bottom: 15px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .chart-container {
            margin: 40px 0;
            padding: 30px;
            background: #fff;
            border-radius: 16px;
            border: 1px solid var(--border-color);
        }
        .footer {
            margin-top: 60px;
            padding-top: 30px;
            border-top: 2px solid var(--primary-light);
            text-align: center;
            color: var(--text-muted);
            font-size: 14px;
        }
        /* Affinity Scale */
        .affinity-scale {
            margin: 20px 0;
            height: 12px;
            background: linear-gradient(to right, #10b981, #f59e0b, #ef4444);
            border-radius: 6px;
            position: relative;
        }
        .affinity-marker {
            position: absolute;
            top: -5px;
            width: 4px;
            height: 22px;
            background: #1e3a8a;
            border-radius: 2px;
            transform: translateX(-50%);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>分子对接分析报告</h1>
            <div style="text-align: right;">
                <div style="color: var(--primary-color); font-weight: 700; font-size: 18px;">AgroDock Platform</div>
                <div style="color: var(--text-muted); font-size: 12px;">Agricultural & Structural Docking Unit</div>
            </div>
        </div>
        
        <div class="task-meta">
            <div><strong>任务 ID:</strong> {{ task_id }}</div>
            <div><strong>生成时间:</strong> {{ generated_at }}</div>
        </div>

        {% if r60_evidence and not r60_evidence.error %}
        <!-- 受体与候选身份可追溯证据 -->
        <div class="section">
            <h2>🧬 受体与候选身份证据（准备修订）</h2>
            <p style="font-size: 13px; color: #475569;">
                本区块给出与接口 JSON / 下载 ZIP 逐一可交叉核对的同一受体与候选身份，
                以及真实的原子新增/重命名、局部修复警示和逐态第二评分覆盖。
            </p>
            <div style="font-size: 13px;">
                <div><strong>受体输入 sha256：</strong><code>{{ r60_evidence.input_sha256 }}</code></div>
                <div><strong>候选数：</strong>{{ r60_evidence.candidate_count }}</div>
            </div>
            <h3 style="font-size: 15px; margin: 14px 0 6px;">原子身份恢复（重命名）</h3>
            {% set air = r60_evidence.atom_identity_restore or {} %}
            <div style="font-size: 13px;">
                正名 <strong>{{ air.n_renamed or 0 }}</strong> 个原子
                （通用名 {{ air.n_generic_before }}→{{ air.n_generic_after }}；
                映射行 sha256 <code>{{ air.rows_sha256 }}</code>）
            </div>
            {% if air.renamed_rows %}
            <table style="width:100%; font-size:12px; border-collapse:collapse;">
                <tr><th>原原子</th><th>正名</th><th>方法</th></tr>
                {% for r in air.renamed_rows[:40] %}
                <tr><td>{{ r.source_atom_id }}</td><td>{{ r.canonical_name }}</td><td>{{ r.method }}</td></tr>
                {% endfor %}
            </table>
            {% else %}
            <div style="font-size: 13px; color: #475569;">无需改名（输入已为标准命名或全部逐原子映射确认）。</div>
            {% endif %}
            <h3 style="font-size: 15px; margin: 14px 0 6px;">局部修复（真实新增原子）</h3>
            {% if r60_evidence.repaired_atoms %}
            <table style="width:100%; font-size:12px; border-collapse:collapse;">
                <tr><th>残基</th><th>补入原子</th></tr>
                {% for r in r60_evidence.repaired_atoms %}
                <tr><td>{{ r.chain }}:{{ r.resname }}{{ r.residue_id }}</td><td>{{ r.atom_names | join(', ') }}</td></tr>
                {% endfor %}
            </table>
            {% else %}
            <div style="font-size: 13px; color: #475569;">无补入原子。</div>
            {% endif %}
            {% if r60_evidence.scientific_warnings %}
            <h3 style="font-size: 15px; margin: 14px 0 6px;">局部修复与准备警示</h3>
            <ul style="font-size: 13px; color: #92400e;">
                {% for w in r60_evidence.scientific_warnings %}<li>{{ w }}</li>{% endfor %}
            </ul>
            {% endif %}
            <h3 style="font-size: 15px; margin: 14px 0 6px;">逐态第二评分覆盖</h3>
            {% if r60_evidence.states %}
            <table style="width:100%; font-size:12px; border-collapse:collapse;">
                <tr><th>化学态电荷</th><th>protomer（截断）</th><th>首选候选</th><th>RTM 覆盖</th></tr>
                {% for s in r60_evidence.states %}
                <tr><td>{{ s.charge }}</td><td><code>{{ s.protomer }}</code></td><td><code>{{ s.primary }}</code></td><td>{{ s.coverage }}</td></tr>
                {% endfor %}
            </table>
            {% endif %}
            {% if r60_evidence.hypotheses %}
            <h3 style="font-size: 15px; margin: 14px 0 6px;">化学态研究假说（每态 K≤3）</h3>
            <p style="font-size: 12px;">{{ r60_evidence.hypotheses_statement }}</p>
            <p style="font-size: 11px; color: #64748b;">{{ r60_evidence.hypotheses_note }}</p>
            <table style="width:100%; font-size:11px; border-collapse:collapse;">
                <tr style="text-align:left; color:#64748b;"><th>电荷</th><th>结构（截断）</th><th>状态内首选</th><th>备选</th><th>物理</th><th>位点来源</th><th>未决因素</th></tr>
                {% for h in r60_evidence.hypotheses %}
                <tr style="border-top:1px solid #ddd;">
                    <td>{{ h.formal_charge }}</td>
                    <td style="font-family:monospace;">{% if h.structure %}{{ h.structure[:42] }}{% endif %}</td>
                    <td style="font-family:monospace;">{% if h.primary_candidate_id %}{{ h.primary_candidate_id[:12] }}{% else %}无合法首选{% endif %}</td>
                    <td style="font-family:monospace;">{% for a in h.alternate_ids or [] %}{{ a[:8] }} {% endfor %}</td>
                    <td>{{ h.physical_status }}</td>
                    <td>{{ h.site_source }}</td>
                    <td>{% for u in (h.unresolved_factors or [])[:2] %}{{ u }}; {% endfor %}</td>
                </tr>
                {% endfor %}
            </table>
            <p style="font-size: 11px; color: #64748b;">{{ r60_evidence.hypotheses_hard_reject }}</p>
            {% endif %}
            <h3 style="font-size: 15px; margin: 14px 0 6px;">候选身份清单</h3>
            <details>
                <summary style="cursor:pointer; font-size:13px;">展开全部 {{ r60_evidence.candidate_count }} 个候选 ID（与接口/ZIP 同一集合）</summary>
                <pre style="font-size:11px; white-space:pre-wrap; word-break:break-all;">{% for cid in r60_evidence.candidate_ids %}{{ cid }}
{% endfor %}</pre>
            </details>
        </div>
        {% endif %}

        <!-- 受体与配体信息 (Receptor & Ligand) -->
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 20px; margin: 20px 0;">
            <!-- 受体信息 -->
            <div style="background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); padding: 20px; border-radius: 16px; border: 1px solid #fbbf24;">
                <h4 style="margin: 0 0 12px 0; color: #92400e; display: flex; align-items: center; gap: 8px;">
                    🎯 受体信息 (Receptor)
                </h4>
                <div style="font-size: 13px; color: #78350f;">
                    {% if knowledge %}
                        {% if knowledge.uniprot_id %}
                        <div style="margin-bottom: 6px;"><strong>UniProt ID:</strong> {{ knowledge.uniprot_id }}</div>
                        {% endif %}
                        {% if knowledge.pref_name %}
                        <div style="margin-bottom: 6px;"><strong>蛋白名称:</strong> {{ knowledge.pref_name }}</div>
                        {% endif %}
                        {% if knowledge.target_type %}
                        <div style="margin-bottom: 6px;"><strong>靶点类型:</strong> {{ knowledge.target_type }}</div>
                        {% endif %}
                        {% if not knowledge.uniprot_id and not knowledge.pref_name %}
                        <div style="margin-bottom: 6px; color: #b45309;">蛋白信息未从知识库获取</div>
                        {% endif %}
                    {% else %}
                    <div style="margin-bottom: 6px; color: #b45309;">未进行知识库验证</div>
                    {% endif %}
                    {% if knowledge.organism %}
                    <div style="margin-bottom: 6px;"><strong>物种:</strong> {{ knowledge.organism }}</div>
                    {% endif %}
                </div>
            </div>
            
            <!-- 配体信息 -->
            <div style="background: linear-gradient(135deg, #ddd6fe 0%, #c4b5fd 100%); padding: 20px; border-radius: 16px; border: 1px solid #a78bfa;">
                <h4 style="margin: 0 0 12px 0; color: #5b21b6; display: flex; align-items: center; gap: 8px;">
                    💊 配体信息 (Ligand)
                </h4>
                <div style="font-size: 13px; color: #4c1d95;">
                    {% if admet and admet.admet3 %}
                        {% set phys = admet.admet3.physicochemical %}
                        {% if phys %}
                        <div style="margin-bottom: 6px;"><strong>分子量:</strong> {{ phys.MW.value }} Da</div>
                        <div style="margin-bottom: 6px;"><strong>LogP:</strong> {{ phys.LogP.value }}</div>
                        <div style="margin-bottom: 6px;"><strong>可旋转键:</strong> {{ phys.nRot.value }}</div>
                        <div style="margin-bottom: 6px;"><strong>TPSA:</strong> {{ phys.TPSA.value }} Å²</div>
                        {% else %}
                        <div style="margin-bottom: 6px; color: #6d28d9;">ADMET数据存在但理化性质缺失</div>
                        {% endif %}
                    {% else %}
                    <div style="margin-bottom: 6px; color: #6d28d9;">未进行ADMET分析</div>
                    {% endif %}
                </div>
            </div>
            
            <!-- ==================== 体系画像与适用域声明 ==================== -->
        {% if system_characterization %}
        <div class="section">
            <h2>🔬 体系画像与适用域声明</h2>
            <p style="font-size: 13px; color: #475569; margin-bottom: 12px;">
                本区块回答一个前提问题：<b>这次算的是什么体系、在什么信息等级下</b>。
                成功率不得跨信息等级合并——晶体导出的结合位点与盲预测的成功率不具可比性。
            </p>
            {% if system_characterization.error %}
            <div style="background:#fee2e2; padding: 12px; border-radius: 8px; font-size: 13px;">
                ⚠ 体系画像不可用（{{ system_characterization.error }}）：本报告的适用域无法自动判定，请人工复核体系类别。
            </div>
            {% else %}
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px;">
                <div style="background: #f8fafc; padding: 12px; border-radius: 8px; border: 1px solid var(--border-color);">
                    <div style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em;">体系类别</div>
                    <div style="font-size: 15px; font-weight: 600; margin-top: 4px;">
                        {{ system_characterization.route.system_class if system_characterization.route else '未分类' }}
                    </div>
                </div>
                <div style="background: #f8fafc; padding: 12px; border-radius: 8px; border: 1px solid var(--border-color);">
                    <div style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em;">结合位点信息等级</div>
                    <div style="font-size: 15px; font-weight: 600; margin-top: 4px;">
                        {{ system_characterization.site_information_level or 'unknown' }}
                    </div>
                    <div style="font-size: 11px; color: var(--text-muted); margin-top: 4px;">
                        {% if system_characterization.site_information_level == 'reference_derived' %}
                        位点由实验参考导出：结果不反映"未知位点"场景的预测能力。
                        {% elif system_characterization.site_information_level == 'predicted' %}
                        位点由预测给出：定位误差未计入本报告的成功率。
                        {% elif system_characterization.site_information_level == 'blind' %}
                        无位点信息：盲对接条件，最接近真实未知靶点。
                        {% else %}
                        位点由用户给定：来源可信度未登记。
                        {% endif %}
                    </div>
                </div>
                <div style="background: #f8fafc; padding: 12px; border-radius: 8px; border: 1px solid var(--border-color);">
                    <div style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em;">配体规模</div>
                    <div style="font-size: 15px; font-weight: 600; margin-top: 4px;">
                        {{ system_characterization.ligand_heavy_atoms or '?' }} 重原子 ·
                        {{ system_characterization.ligand_rotatable_bonds or 0 }} 可旋转键
                    </div>
                </div>
            </div>

            <h3 style="font-size: 14px; margin: 16px 0 8px;">受体与配体的化学特征</h3>
            <div style="display: flex; flex-wrap: wrap; gap: 8px;">
                {% if system_characterization.metal_present %}
                <span style="background:#ede9fe; color:#6d28d9; padding:4px 10px; border-radius:12px; font-size:12px;">
                    含金属离子：{{ system_characterization.metal_elements | join(', ') }}
                </span>
                {% endif %}
                {% if system_characterization.modified_residue_present %}
                <span style="background:#fef3c7; color:#92400e; padding:4px 10px; border-radius:12px; font-size:12px;">
                    修饰残基：{{ system_characterization.modified_residues | join(', ') }}
                </span>
                {% endif %}
                {% if system_characterization.cofactor_present %}
                <span style="background:#e0f2fe; color:#075985; padding:4px 10px; border-radius:12px; font-size:12px;">
                    含辅因子：{{ system_characterization.cofactor_heterogens | join(', ') }}
                </span>
                {% endif %}
                {% if system_characterization.ligand_is_macrocycle %}
                <span style="background:#fce7f3; color:#9d174d; padding:4px 10px; border-radius:12px; font-size:12px;">
                    宏环配体（最大环 {{ system_characterization.ligand_largest_ring }}）
                </span>
                {% endif %}
                {% if system_characterization.ligand_is_covalent_binder %}
                <span style="background:#fee2e2; color:#b91c1c; padding:4px 10px; border-radius:12px; font-size:12px;">
                    ⚠ 共价弹头：非共价端点不适用
                </span>
                {% endif %}
                {% if system_characterization.ligand_can_coordinate_metal %}
                <span style="background:#ede9fe; color:#6d28d9; padding:4px 10px; border-radius:12px; font-size:12px;">
                    可配位金属的基团
                </span>
                {% endif %}
                {% if system_characterization.water_dense_site %}
                <span style="background:#e0f2fe; color:#075985; padding:4px 10px; border-radius:12px; font-size:12px;">
                    位点水分子密集（{{ system_characterization.water_count_near_site }}）
                </span>
                {% endif %}
            </div>

            {% if system_characterization.route and system_characterization.route.expected_difficulties %}
            <h3 style="font-size: 14px; margin: 16px 0 8px;">本体系的已知难点</h3>
            <ul style="font-size: 13px; color: #475569; margin-left: 20px;">
                {% for item in system_characterization.route.expected_difficulties %}
                <li>{{ item }}</li>
                {% endfor %}
            </ul>
            {% endif %}

            {% if system_characterization.route and system_characterization.route.blockers %}
            <div style="background:#fee2e2; padding: 12px; border-radius: 8px; font-size: 13px; margin-top: 12px;">
                <b>⛔ 超出适用域</b>（{{ system_characterization.route.blockers | join(', ') }}）：
                本次未给出对接推荐。一个非共价端点对共价体系给出的数字会是"对错误问题的自信答案"。
            </div>
            {% endif %}

            <div style="background:#f8fafc; padding: 12px; border-radius: 8px; font-size: 12px; color: var(--text-muted); margin-top: 12px;">
                适用域边界：本报告的结论适用于
                <b>{{ system_characterization.route.system_class if system_characterization.route else '未分类' }}</b>
                体系，在 <b>{{ system_characterization.site_information_level or 'unknown' }}</b>
                位点信息等级下取得。跨体系类别或跨信息等级的成功率<b>不可合并报告</b>。
            </div>
            {% endif %}
        </div>
        {% endif %}

        <!-- 靶点知识库信息 (Knowledge Benchmarking) -->
            {% if knowledge %}
            <div style="background: linear-gradient(135deg, #ccfbf1 0%, #99f6e4 100%); padding: 20px; border-radius: 16px; border: 1px solid #5eead4; overflow: hidden; grid-column: 1 / -1;">
                <h4 style="margin: 0 0 12px 0; color: #0f766e; display: flex; align-items: center; gap: 8px; word-break: break-word;">
                    🔍 靶点高活性配体参考 (Target Benchmarking)
                </h4>
                <div style="font-size: 13px; color: #115e59; word-break: break-word; overflow-wrap: break-word;">
                    {% if knowledge.top_ligands %}
                    <div style="margin-top: 5px;">
                        <strong>ChEMBL 顶尖高活性配体 (Top-3):</strong>
                        <div style="margin-top: 8px; display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px;">
                            {% for lig in knowledge.top_ligands[:3] %}
                            <div style="background: rgba(255,255,255,0.4); padding: 8px; border-radius: 8px; font-size: 11px;">
                                <div style="font-weight: bold;">[ {{ lig.chembl_id }} ]</div>
                                <div>Activity (pChEMBL) = <span style="font-size: 13px; font-weight:bold; color:#0f766e">{{ lig.standard_value }}</span></div>
                            </div>
                            {% endfor %}
                        </div>
                    </div>
                    {% else %}
                    <div style="margin-top: 5px; font-style: italic;">该靶点在 ChEMBL 当前暂无极高活性的小分子配体收录</div>
                    {% endif %}
                </div>
            </div>
            {% endif %}
        </div>
        
        <div class="summary-grid">
            <div class="metric-card">
                <span class="metric-label">最佳协议内排序分</span>
                <div class="metric-value" id="best-affinity-val">{{ best_affinity }} <span style="font-size: 14px;">kcal/mol</span></div>
                <div style="font-size: 11px; color: var(--text-muted); margin-top: 8px;">仅用于同一引擎、同一电荷状态和同一协议内排序；不是实验 ΔG</div>
            </div>
            <div class="metric-card">
                <span class="metric-label">对接执行模式</span>
                <div class="metric-value" style="font-size: 20px;">{{ docking_mode }}</div>
                <div style="font-size: 12px; color: var(--text-muted); margin-top: 8px;">{{ docking_mode_detail }}</div>
            </div>
            <div class="metric-card">
                <span class="metric-label">构象总数</span>
                <div class="metric-value">{{ num_poses }}</div>
                <div style="font-size: 12px; color: var(--text-muted); margin-top: 8px;">对接生成的结合构象</div>
            </div>
            <div class="metric-card">
                <span class="metric-label">证据层级</span>
                <div class="metric-value" style="font-size: 20px;">{{ evidence_tier_display }}</div>
                <div style="margin-top: 8px;">
                   <span style="font-size: 12px; color: var(--text-muted);">采样收敛描述量：{{ reliability_score }}（非概率）</span>
                </div>
            </div>
        </div>
        
        <!-- 实验验证路线图 (Validation Pipeline) -->
        {% if experimental_guidance %}
        <div style="background: white; border: 1px solid #e5e7eb; border-radius: 16px; padding: 25px; margin: 20px 0; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);">
            <h3 style="margin-top: 0; color: #1e40af; border-bottom: 2px solid #eff6ff; padding-bottom: 10px;">🧪 实验验证路线图 (Validation Pipeline)</h3>
            
            <div style="display: flex; justify-content: space-between; align-items: stretch; margin: 20px 0; background: #f8fafc; border-radius: 12px; padding: 15px; position: relative; overflow-x: auto;">
                <!-- 背景横线 -->
                <div style="position: absolute; top: 35px; left: 10%; right: 10%; height: 2px; background: #e2e8f0; z-index: 1;"></div>
                
                {% set steps = [
                    {'idx': 1, 'name': 'Phase 1', 'method': '溶解度/聚集排查', 'rec': True},
                    {'idx': 2, 'name': 'Phase 2', 'method': 'SPR/BLI/MST', 'rec': True},
                    {'idx': 3, 'name': 'Phase 3', 'method': 'ITC/功能实验', 'rec': True},
                    {'idx': 4, 'name': 'Phase 4', 'method': '定点突变+折叠对照', 'rec': mutation_ready}
                ] %}
                
                {% for step in steps %}
                <div style="flex: 1; min-width: 90px; text-align: center; position: relative; z-index: 2; padding: 0 5px;">
                    <div style="width: 40px; height: 40px; border-radius: 50%; margin: 0 auto; display: flex; align-items: center; justify-content: center; font-weight: bold; font-size: 16px; border: 3px solid {{ '#bfdbfe' if step.rec else '#e2e8f0' }}; background: {{ '#3b82f6' if step.rec else '#ffffff' }}; color: {{ '#ffffff' if step.rec else '#94a3b8' }}; box-shadow: {{ '0 0 10px rgba(59,130,246,0.3)' if step.rec else 'none' }};">
                        {{ step.idx }}
                    </div>
                    <div style="font-size: 11px; font-weight: bold; color: {{ '#2563eb' if step.rec else '#64748b' }}; margin-top: 10px; word-break: break-all;">{{ step.name }}</div>
                    <div style="font-size: 13px; font-weight: bold; color: #1e293b; overflow-wrap: break-word;">{{ step.method }}</div>
                </div>
                {% endfor %}
            </div>
            
            {% if experimental_guidance.methods %}
            <div style="margin-top: 15px;">
                <div style="font-size: 13px; font-weight: bold; color: #64748b; margin-bottom: 10px;">推荐验证方法明细</div>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 15px;">
                    {% for method in experimental_guidance.methods %}
                    <div style="background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; overflow-wrap: break-word;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; flex-wrap: wrap; gap: 5px;">
                            <strong style="color: #334155; font-size: 14px;">{{ method.method }}</strong>
                            <span style="font-size: 11px; padding: 4px 8px; border-radius: 12px; background: {{ '#d1fae5; color: #065f46;' if method.suitability == 'High' else '#fef3c7; color: #92400e;' if method.suitability == 'Medium' else '#fee2e2; color: #991b1b;' }}; white-space: nowrap;">
                                {{ method.suitability }}
                            </span>
                        </div>
                        <div style="font-size: 12px; color: #475569; margin-bottom: 6px;">{{ method.reason }}</div>
                        {% if method.notes %}<div style="font-size: 11px; color: #64748b; font-style: italic;">💡 {{ method.notes }}</div>{% endif %}
                    </div>
                    {% endfor %}
                </div>
            </div>
            {% endif %}
        </div>
        {% endif %}
        
        <!-- 蛋白结晶条件预测 (Crystallization Advice) -->
        {% if crystallization_advice %}
        <div style="background: white; border: 1px solid #e5e7eb; border-radius: 16px; padding: 25px; margin: 20px 0; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05); overflow: hidden;">
            <h3 style="margin-top: 0; color: #0891b2; border-bottom: 2px solid #cffafe; padding-bottom: 10px; word-break: break-word;">💎 蛋白共结晶智能规划 (Crystallization Advisor)</h3>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 20px;">
                <div style="background: #f8fafc; padding: 15px; border-radius: 12px;">
                    <div style="font-size: 11px; color: #64748b; font-weight: bold; margin-bottom: 15px;">靶标物理化学性质</div>
                    <div style="margin-bottom: 10px;">
                        <span style="font-size: 11px; color: #94a3b8;">等电点 (pI)</span>
                        <div style="font-size: 18px; font-weight: bold; color: #334155;">{{ "%.2f"|format(crystallization_advice.properties.isoelectric_point|default(0)) }}</div>
                    </div>
                    <div style="margin-bottom: 10px;">
                        <span style="font-size: 11px; color: #94a3b8;">分子量 (kDa)</span>
                        <div style="font-size: 18px; font-weight: bold; color: #334155;">{{ "%.1f"|format(crystallization_advice.properties.molecular_weight_kda|default(0)) }}</div>
                    </div>
                    <div>
                        <span style="font-size: 11px; color: #94a3b8;">GRAVY 疏水指数</span>
                        <div style="font-size: 18px; font-weight: bold; color: {{ '#d97706' if crystallization_advice.properties.gravy|default(0) > 0 else '#334155' }}">{{ "%.2f"|format(crystallization_advice.properties.gravy|default(0)) }}</div>
                    </div>
                </div>
                <div>
                    {% set recs = crystallization_advice.recommendations %}
                    {% if recs %}
                    <div style="margin-bottom: 12px;">
                        <div style="font-size: 12px; font-weight: bold; color: #0d9488;">缓冲液系统</div>
                        <div style="font-size: 14px; font-weight: bold; color: #1e293b; margin-top: 4px;">{{ recs.buffer.suggestion if recs.buffer else '标准缓冲体系' }}</div>
                        <div style="font-size: 12px; color: #64748b;">{{ recs.buffer.reason if recs.buffer else '' }}</div>
                    </div>
                    <div style="margin-bottom: 12px;">
                        <div style="font-size: 12px; font-weight: bold; color: #0d9488;">沉淀剂策略</div>
                        <div style="font-size: 14px; font-weight: bold; color: #1e293b; margin-top: 4px;">{{ recs.precipitant.suggestion if recs.precipitant else 'PEG类筛选' }}</div>
                        <div style="font-size: 12px; color: #64748b;">{{ recs.precipitant.reason if recs.precipitant else '' }}</div>
                    </div>
                    <div>
                        <div style="font-size: 12px; font-weight: bold; color: #0d9488;">配体共孵育</div>
                        <div style="font-size: 14px; font-weight: bold; color: #1e293b; margin-top: 4px;">{{ recs.co_crystallization.suggestion if recs.co_crystallization else '推荐 2-5x 摩尔比' }}</div>
                    </div>
                    {% endif %}
                </div>
            </div>
        </div>
        {% endif %}

        <!-- ==================== 执行摘要与关键发现 ==================== -->
        <div style="background: linear-gradient(135deg, #1e40af 0%, #3b82f6 100%); padding: 30px; border-radius: 20px; color: white; margin: 30px 0;">
            <h2 style="color: white; margin-top: 0; border: none; display: flex; align-items: center; gap: 12px;">
                <span style="background: rgba(255,255,255,0.2); padding: 8px 12px; border-radius: 10px;">📋</span>
                执行摘要 (Executive Summary)
            </h2>
            
            <!-- 证据边界 -->
            <div style="background: rgba(255,255,255,0.1); padding: 20px; border-radius: 16px; margin: 20px 0;">
                <div style="display: flex; align-items: center; gap: 15px; flex-wrap: wrap;">
                    <div style="flex: 1; min-width: 200px;">
                        <div style="font-size: 12px; opacity: 0.8; margin-bottom: 8px;">计算证据边界</div>
                        <div style="font-size: 28px; font-weight: bold;">
                            {{ binding_potential.level }}
                            <span style="font-size: 14px; opacity: 0.7; margin-left: 10px;">
                                {{ evidence_tier_display }}
                            </span>
                        </div>
                    </div>
                    <div style="flex: 2; min-width: 300px;">
                        <div style="font-size: 14px; line-height: 1.6; opacity: 0.9;">
                            {{ binding_potential.description }}
                        </div>
                    </div>
                </div>
            </div>
            
            <!-- Top-1 同引擎、同形式电荷组内的排序分描述 -->
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 15px; margin-top: 20px;">
                <div style="background: rgba(255,255,255,0.15); padding: 15px; border-radius: 12px; text-align: center;">
                    <div style="font-size: 11px; opacity: 0.7; margin-bottom: 5px;">组内最低排序分</div>
                    <div style="font-size: 22px; font-weight: bold;">{{ stats.best }} <small style="font-size: 10px;">kcal/mol</small></div>
                </div>
                <div style="background: rgba(255,255,255,0.15); padding: 15px; border-radius: 12px; text-align: center;">
                    <div style="font-size: 11px; opacity: 0.7; margin-bottom: 5px;">组内平均排序分</div>
                    <div style="font-size: 22px; font-weight: bold;">{{ stats.avg }} <small style="font-size: 10px;">kcal/mol</small></div>
                </div>
                <div style="background: rgba(255,255,255,0.15); padding: 15px; border-radius: 12px; text-align: center;">
                    <div style="font-size: 11px; opacity: 0.7; margin-bottom: 5px;">组内最高排序分</div>
                    <div style="font-size: 22px; font-weight: bold;">{{ stats.worst }} <small style="font-size: 10px;">kcal/mol</small></div>
                </div>
                <div style="background: rgba(255,255,255,0.15); padding: 15px; border-radius: 12px; text-align: center;">
                    <div style="font-size: 11px; opacity: 0.7; margin-bottom: 5px;">组内分数跨度</div>
                    <div style="font-size: 22px; font-weight: bold;">{{ stats.range }} <small style="font-size: 10px;">kcal/mol</small></div>
                </div>
            </div>
            
            <!-- 关键发现 -->
            {% if key_findings %}
            <div style="margin-top: 25px; padding-top: 20px; border-top: 1px solid rgba(255,255,255,0.2);">
                <div style="font-size: 12px; opacity: 0.8; margin-bottom: 12px; font-weight: bold;">🔍 关键发现</div>
                <ul style="margin: 0; padding-left: 20px; font-size: 14px; line-height: 1.8;">
                    {% for finding in key_findings %}
                    <li style="opacity: 0.95;">{{ finding }}</li>
                    {% endfor %}
                </ul>
            </div>
            {% endif %}
        </div>

        {% if knowledge and (knowledge.uniprot_id or knowledge.pref_name) %}
        <div class="knowledge-box">
            <div class="knowledge-title">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"></path>
                </svg>
                外部知识库验证 (ChEMBL)
            </div>
            <div style="font-size: 14px; color: #831843;">
                {% if knowledge.uniprot_id %}<p><strong>UniProt ID:</strong> {{ knowledge.uniprot_id }}</p>{% endif %}
                {% if knowledge.pref_name %}<p><strong>靶点名称:</strong> {{ knowledge.pref_name }}</p>{% endif %}
                {% if knowledge.top_ligands %}
                <p style="margin-top: 10px;"><strong>已知活性配体 (Top Activities):</strong></p>
                <ul style="margin-left: 20px;">
                    {% for ligand in knowledge.top_ligands %}
                    <li>{{ ligand.chembl_id }}: {{ ligand.standard_type }} = {{ ligand.standard_value }} {{ ligand.standard_units }}</li>
                    {% endfor %}
                </ul>
                {% endif %}
            </div>
        </div>
        {% endif %}
        
        {% if pose_deep_analysis %}
        <div class="section">
            <h2>📐 最佳构象的深度分析维度</h2>
            <p style="font-size: 13px; color: #475569; margin-bottom: 12px;">
                以下每一项都自带适用域声明。它们是<b>诊断量</b>，不是结论的替代——
                例如配体应变能描述真空局部松弛的能量下降，不是溶液态构象布居。
            </p>

            {% if pose_deep_analysis.ligand_strain %}
            <h3 style="font-size: 14px; margin: 14px 0 6px;">配体应变（局部松弛）</h3>
            <div style="background:#f8fafc; padding: 12px; border-radius: 8px; border: 1px solid var(--border-color);">
                {% if pose_deep_analysis.ligand_strain.status == 'observed' %}
                <div style="font-size: 15px; font-weight: 600;">
                    能量下降 {{ '%.2f' % pose_deep_analysis.ligand_strain.energy_drop }}
                    <span style="font-size: 12px; color: var(--text-muted);">kcal/mol</span>
                </div>
                {% else %}
                <div style="font-size: 13px; color: var(--text-muted);">
                    不可计算（{{ pose_deep_analysis.ligand_strain.reason or 'unknown' }}）
                </div>
                {% endif %}
                <div style="font-size: 11px; color: var(--text-muted); margin-top: 6px;">
                    适用域：{{ pose_deep_analysis.ligand_strain.scope or '未声明' }}
                    {% if pose_deep_analysis.ligand_strain.method %}
                    （{{ pose_deep_analysis.ligand_strain.method }}）
                    {% endif %}
                </div>
            </div>
            {% endif %}

            {% if pose_deep_analysis.energy_decomposition %}
            <h3 style="font-size: 14px; margin: 14px 0 6px;">逐残基能量分解</h3>
            {% if pose_deep_analysis.energy_decomposition.error %}
            <div style="font-size: 13px; color: var(--text-muted);">
                不可计算（{{ pose_deep_analysis.energy_decomposition.error }}）
            </div>
            {% else %}
            <table>
                <thead>
                    <tr><th>残基</th><th>贡献</th></tr>
                </thead>
                <tbody>
                    {% for residue in pose_deep_analysis.energy_decomposition.top_contributors %}
                    <tr>
                        <td>{{ residue.residue if residue.residue else residue.name }}</td>
                        <td>{{ residue.energy if residue.energy is not none else 'n/a' }}</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
            <div style="font-size: 11px; color: var(--text-muted);">
                适用域：{{ pose_deep_analysis.energy_decomposition.scope }}
            </div>
            {% endif %}
            {% endif %}

            {% if pose_deep_analysis.druggability %}
            <h3 style="font-size: 14px; margin: 14px 0 6px;">口袋可成药性</h3>
            <div style="background:#f8fafc; padding: 12px; border-radius: 8px; border: 1px solid var(--border-color); font-size: 13px;">
                {% if pose_deep_analysis.druggability.error %}
                不可计算（{{ pose_deep_analysis.druggability.error }}）
                {% else %}
                {% for key, value in pose_deep_analysis.druggability.items() %}
                <div style="display:flex; gap:8px; padding:2px 0;">
                    <span style="color: var(--text-muted); min-width: 160px;">{{ key }}</span>
                    <span>{{ value }}</span>
                </div>
                {% endfor %}
                {% endif %}
            </div>
            {% endif %}
        </div>
        {% endif %}
        {% if metal_applicability or water_evidence %}
        <div class="section">
            <h2>⚗️ 专项适用性判定</h2>
            <p style="font-size: 13px; color: #475569; margin-bottom: 12px;">
                这些判定与物理合规<b>并列</b>而非混入：物理规则回答"构象是否合理"，
                专项适用性回答"该构象在本体系里是否成立"（例如是否真的配位了金属离子）。
            </p>

            {% if metal_applicability %}
            <h3 style="font-size: 14px; margin: 14px 0 6px;">金属配位适用性（三态）</h3>
            {% if metal_applicability.error %}
            <div style="font-size: 13px; color: var(--text-muted);">
                不可判定（{{ metal_applicability.error }}）
            </div>
            {% else %}
            <table>
                <thead>
                    <tr><th>候选</th><th>离子</th><th>适用性</th><th>接触数</th><th>违规</th></tr>
                </thead>
                <tbody>
                    {% for item in metal_applicability.verdicts %}
                    <tr>
                        <td>{{ item.candidate_id[:16] }}</td>
                        <td>{{ item.metal }}</td>
                        <td>{{ item.applicability }}</td>
                        <td>{{ item.contacts }}</td>
                        <td>{{ item.violations | join(', ') if item.violations else '—' }}</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
            <div style="font-size: 11px; color: var(--text-muted);">
                判定语义：<b>pass_with_coordination</b> = 姿势以供体原子接触金属；
                <b>pass_no_coordination_claim</b> = 不接触金属、且不主张配位；
                <b>fail</b> = 违反配位几何假设。假设来源为通用配位化学距离窗口，非参考配体。
            </div>
            {% endif %}
            {% endif %}

            {% if water_evidence %}
            <h3 style="font-size: 14px; margin: 14px 0 6px;">水证据条件</h3>
            {% if water_evidence.error %}
            <div style="font-size: 13px; color: var(--text-muted);">
                不可判定（{{ water_evidence.error }}）
            </div>
            {% else %}
            <div style="background:#f8fafc; padding: 12px; border-radius: 8px; border: 1px solid var(--border-color); font-size: 13px;">
                <div>
                    可用删水重跑条件：
                    <b>{{ '是' if water_evidence.water_removal_condition_available else '否' }}</b>
                </div>
                <div style="font-size: 11px; color: var(--text-muted); margin-top: 6px;">
                    删水条件是<b>显式注册的新条件</b>，不修改本次判定；其结果必须单独分账报告。
                </div>
                {% for item in water_evidence.verdicts %}
                <div style="display:flex; gap:8px; padding:2px 0; font-size: 12px;">
                    <span style="min-width: 140px; color: var(--text-muted);">{{ item.candidate_id[:16] }}</span>
                    <span>{{ item.verdict }}</span>
                </div>
                {% endfor %}
            </div>
            {% endif %}
            {% endif %}
        </div>
        {% endif %}
        <!-- ==================== 最佳构象深度分析 ==================== -->
        {% if best_pose_analysis %}
        <h2>Top-1 构象几何分析 (Top-1 Pose Geometry)</h2>
        
        <!-- AI 智能分析结论 -->
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 25px; border-radius: 16px; color: white; margin: 20px 0;">
            <h3 style="color: white; margin-top: 0;">🔎 静态相互作用几何摘要</h3>
            
            {% if best_pose_analysis.description %}
            <div style="background: rgba(255,255,255,0.15); padding: 15px; border-radius: 12px; margin: 15px 0; backdrop-filter: blur(10px);">
                <p style="font-style: italic; margin: 0; font-size: 15px;">"{{ best_pose_analysis.description }}"</p>
            </div>
            {% endif %}
            
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 15px; margin-top: 15px;">
                <div style="background: rgba(255,255,255,0.2); padding: 12px; border-radius: 10px; text-align: center;">
                    <div style="font-size: 11px; opacity: 0.8; margin-bottom: 5px;">几何接触概况</div>
                    <div style="font-size: 20px; font-weight: bold;">{{ best_pose_analysis.binding_quality }}</div>
                </div>
                <div style="background: rgba(255,255,255,0.2); padding: 12px; border-radius: 10px; text-align: center;">
                    <div style="font-size: 11px; opacity: 0.8; margin-bottom: 5px;">极性接触占比</div>
                    <div style="font-size: 20px; font-weight: bold;">{{ best_pose_analysis.polar_ratio }}%</div>
                </div>
                <div style="background: rgba(255,255,255,0.2); padding: 12px; border-radius: 10px; text-align: center;">
                    <div style="font-size: 11px; opacity: 0.8; margin-bottom: 5px;">疏水接触占比</div>
                    <div style="font-size: 20px; font-weight: bold;">{{ best_pose_analysis.hydrophobic_ratio }}%</div>
                </div>
            </div>
            
            {% if best_pose_analysis.key_residues %}
            <div style="margin-top: 15px;">
                <div style="font-size: 12px; opacity: 0.9; margin-bottom: 8px;">候选接触残基 (Top 5；不是自动突变位点)</div>
                <div style="display: flex; flex-wrap: wrap; gap: 8px;">
                    {% for residue, count in best_pose_analysis.key_residues %}
                    <span style="background: rgba(255,255,255,0.3); padding: 6px 12px; border-radius: 8px; font-size: 13px; font-weight: 600;">
                        {{ residue }} <span style="opacity: 0.7;">×{{ count }}</span>
                    </span>
                    {% endfor %}
                </div>
            </div>
            {% endif %}
        </div>
        
        <!-- 对接分数不是标准自由能；不在报告中换算 pKi/Kd -->
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 15px; margin: 20px 0;">
            <div style="background: white; border: 2px solid #c7d2fe; border-radius: 14px; padding: 18px; text-align: center;">
                <div style="font-size: 11px; color: #6366f1; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;">pKi</div>
                <div style="font-size: 28px; font-weight: 800; color: #4f46e5;">{{ best_pki }}</div>
                <div style="font-size: 11px; color: #9ca3af; margin-top: 5px;">对接分数不可换算</div>
            </div>
            <div style="background: white; border: 2px solid #bfdbfe; border-radius: 14px; padding: 18px; text-align: center;">
                <div style="font-size: 11px; color: #2563eb; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;">Kd</div>
                <div style="font-size: 22px; font-weight: 800; color: #1d4ed8;">{{ best_kd }}</div>
                <div style="font-size: 11px; color: #9ca3af; margin-top: 5px;">需直接结合实验测定</div>
            </div>
            <div style="background: white; border: 2px solid #a7f3c3; border-radius: 14px; padding: 18px; text-align: center;">
                <div style="font-size: 11px; color: #059669; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;">突变准入</div>
                <div style="font-size: 22px; font-weight: 800; color: #047857;">{{ '通过计算门控' if mutation_ready else '阻断' }}</div>
                <div style="font-size: 11px; color: #9ca3af; margin-top: 5px;">仍需 WT 结合与突变体折叠质控</div>
            </div>
            <div style="background: white; border: 2px solid #fde68a; border-radius: 14px; padding: 18px; text-align: center;">
                <div style="font-size: 11px; color: #d97706; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;">协议内排序分</div>
                <div style="font-size: 28px; font-weight: 800; color: #b45309;">{{ best_affinity }}</div>
                <div style="font-size: 11px; color: #9ca3af; margin-top: 5px;">kcal/mol（非实验自由能）</div>
            </div>
        </div>
        <h3>📊 相互作用统计 (Quantitative Metrics)</h3>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 15px; margin: 20px 0;">
            <div style="background: #eff6ff; border: 2px solid #3b82f6; padding: 15px; border-radius: 12px; text-align: center;">
                <div style="font-size: 32px; font-weight: bold; color: #1e40af;">{{ best_pose_analysis.num_hbonds }}</div>
                <div style="font-size: 12px; color: #3b82f6; font-weight: 600; margin-top: 5px;">氢键 (H-Bond)</div>
            </div>
            <div style="background: #fef3c7; border: 2px solid #f59e0b; padding: 15px; border-radius: 12px; text-align: center;">
                <div style="font-size: 32px; font-weight: bold; color: #d97706;">{{ best_pose_analysis.num_hydrophobic }}</div>
                <div style="font-size: 12px; color: #f59e0b; font-weight: 600; margin-top: 5px;">疏水 (Hydroph)</div>
            </div>
            <div style="background: #f3e8ff; border: 2px solid #a855f7; padding: 15px; border-radius: 12px; text-align: center;">
                <div style="font-size: 32px; font-weight: bold; color: #7c3aed;">{{ best_pose_analysis.num_pi_pi }}</div>
                <div style="font-size: 12px; color: #a855f7; font-weight: 600; margin-top: 5px;">π-π 堆积</div>
            </div>
            <div style="background: #ffe4e6; border: 2px solid #f43f5e; padding: 15px; border-radius: 12px; text-align: center;">
                <div style="font-size: 32px; font-weight: bold; color: #be123c;">{{ best_pose_analysis.num_salt_bridges }}</div>
                <div style="font-size: 12px; color: #f43f5e; font-weight: 600; margin-top: 5px;">盐桥 (Salt)</div>
            </div>
            <div style="background: #cffafe; border: 2px solid #06b6d4; padding: 15px; border-radius: 12px; text-align: center;">
                <div style="font-size: 32px; font-weight: bold; color: #0891b2;">{{ best_pose_analysis.num_water_bridges }}</div>
                <div style="font-size: 12px; color: #06b6d4; font-weight: 600; margin-top: 5px;">水桥 (Water)</div>
            </div>
            <div style="background: #d1fae5; border: 2px solid #10b981; padding: 15px; border-radius: 12px; text-align: center;">
                <div style="font-size: 32px; font-weight: bold; color: #059669;">{{ best_pose_analysis.num_metal }}</div>
                <div style="font-size: 12px; color: #10b981; font-weight: 600; margin-top: 5px;">金属 (Metal)</div>
            </div>
        </div>
        
        <!-- 相互作用详细清单 -->
        <h3>📋 相互作用详细清单 (Detailed Inventory)</h3>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 20px; margin: 20px 0;">
            
            {% if best_pose_analysis.hbonds %}
            <div style="background: #f0f9ff; border: 1px solid #bae6fd; border-radius: 12px; padding: 20px;">
                <div style="color: #0369a1; font-weight: bold; margin-bottom: 15px; display: flex; align-items: center; gap: 8px;">
                    <span style="background: #7dd3fc; padding: 6px; border-radius: 6px; display: inline-block; line-height: 1;">🔗</span>
                    氢键 (H-Bonds) • {{ best_pose_analysis.hbonds|length }}
                </div>
                <table style="width: 100%; border: none; margin: 0;">
                    <thead>
                        <tr style="background: #e0f2fe;">
                            <th style="padding: 8px; font-size: 11px;">残基</th>
                            <th style="padding: 8px; font-size: 11px;">距离 (Å)</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for hb in best_pose_analysis.hbonds %}
                        <tr>
                            <td style="padding: 8px; font-weight: 600;">{{ hb.residue }}</td>
                            <td style="padding: 8px; font-family: monospace;">{{ hb.distance }}</td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
            {% endif %}
            
            {% if best_pose_analysis.hydrophobic %}
            <div style="background: #fffbeb; border: 1px solid #fde68a; border-radius: 12px; padding: 20px;">
                <div style="color: #d97706; font-weight: bold; margin-bottom: 15px; display: flex; align-items: center; gap: 8px;">
                    <span style="background: #fbbf24; padding: 6px; border-radius: 6px; display: inline-block; line-height: 1;">💧</span>
                    疏水接触 (Hydrophobic) • {{ best_pose_analysis.hydrophobic|length }}
                </div>
                <table style="width: 100%; border: none; margin: 0;">
                    <thead>
                        <tr style="background: #fef3c7;">
                            <th style="padding: 8px; font-size: 11px;">残基</th>
                            <th style="padding: 8px; font-size: 11px;">距离 (Å)</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for hc in best_pose_analysis.hydrophobic %}
                        <tr>
                            <td style="padding: 8px; font-weight: 600;">{{ hc.residue }}</td>
                            <td style="padding: 8px; font-family: monospace;">{{ hc.distance }}</td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
            {% endif %}
            
            {% if best_pose_analysis.pi_stacking %}
            <div style="background: #faf5ff; border: 1px solid #e9d5ff; border-radius: 12px; padding: 20px;">
                <div style="color: #7c3aed; font-weight: bold; margin-bottom: 15px; display: flex; align-items: center; gap: 8px;">
                    <span style="background: #c084fc; padding: 6px; border-radius: 6px; display: inline-block; line-height: 1;">🔮</span>
                    π-π 堆积 (Pi-Stacking) • {{ best_pose_analysis.pi_stacking|length }}
                </div>
                <table style="width: 100%; border: none; margin: 0;">
                    <thead>
                        <tr style="background: #f3e8ff;">
                            <th style="padding: 8px; font-size: 11px;">残基</th>
                            <th style="padding: 8px; font-size: 11px;">类型</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for ps in best_pose_analysis.pi_stacking %}
                        <tr>
                            <td style="padding: 8px; font-weight: 600;">{{ ps.residue }}</td>
                            <td style="padding: 8px; font-size: 11px; text-transform: uppercase;">{{ ps.type }}</td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
            {% endif %}
            
            {% if best_pose_analysis.salt_bridges %}
            <div style="background: #fef2f2; border: 1px solid #fecaca; border-radius: 12px; padding: 20px;">
                <div style="color: #be123c; font-weight: bold; margin-bottom: 15px; display: flex; align-items: center; gap: 8px;">
                    <span style="background: #fb7185; padding: 6px; border-radius: 6px; display: inline-block; line-height: 1;">⚡</span>
                    盐桥 (Salt Bridges) • {{ best_pose_analysis.salt_bridges|length }}
                </div>
                <table style="width: 100%; border: none; margin: 0;">
                    <thead>
                        <tr style="background: #ffe4e6;">
                            <th style="padding: 8px; font-size: 11px;">残基</th>
                            <th style="padding: 8px; font-size: 11px;">状态</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for sb in best_pose_analysis.salt_bridges %}
                        <tr>
                            <td style="padding: 8px; font-weight: 600;">{{ sb.residue }}</td>
                            <td style="padding: 8px;"><span style="background: #fecdd3; padding: 3px 8px; border-radius: 4px; font-size: 10px; font-weight: 600;">ACTIVE</span></td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
            {% endif %}
            
        </div>
        {% endif %}
        


        <!-- ==================== ADMET 与类药性评估 ==================== -->
        {% if admet and admet.admet3 %}
        {% set phys = admet.admet3.physicochemical %}
        {% set medchem = admet.admet3.medicinal_chemistry %}
        {% set absorp = admet.admet3.absorption %}
        {% set distri = admet.admet3.distribution %}
        {% set metab = admet.admet3.metabolism %}
        {% set excre = admet.admet3.excretion %}
        {% set toxic = admet.admet3.toxicity %}
        <h2>ADMET 评估系统 3.0 (ADMET Profiling 3.0)</h2>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin: 20px 0;">
            <!-- 理化性质与类药性 -->
            <div style="background: white; border: 1px solid #e5e7eb; border-radius: 12px; padding: 20px;">
                <h3 style="margin-top: 0; color: #1e40af; border-bottom: 2px solid #eff6ff; padding-bottom: 10px;">🧪 理化与药化属性 (MedChem)</h3>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px;">
                    <div><span style="color: #6b7280; font-size: 12px;">分子量 (MW)</span><div style="font-weight: bold;">{{ phys.MW.value }}</div></div>
                    <div><span style="color: #6b7280; font-size: 12px;">LogP</span><div style="font-weight: bold;">{{ phys.LogP.value }}</div></div>
                    <div><span style="color: #6b7280; font-size: 12px;">TPSA</span><div style="font-weight: bold;">{{ phys.TPSA.value }}</div></div>
                    <div><span style="color: #6b7280; font-size: 12px;">Lipinski 规则</span>
                        <div style="font-weight: bold; padding: 2px 8px; border-radius: 9999px; font-size: 11px; display: inline-block; {{ 'background: #d1fae5; color: #065f46;' if medchem.Lipinski.result == 'Accepted' else 'background: #fee2e2; color: #b91c1c;' }}">
                            {{ medchem.Lipinski.result }}
                        </div>
                    </div>
                </div>
            </div>

            <!-- 药代动力学 -->
            <div style="background: white; border: 1px solid #e5e7eb; border-radius: 12px; padding: 20px;">
                <h3 style="margin-top: 0; color: #059669; border-bottom: 2px solid #ecfdf5; padding-bottom: 10px;">💊 药代动力学 (PK)</h3>
                <div style="margin-top: 15px; font-size: 13px;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                        <span>Caco-2 肠渗透:</span> <strong>{{ absorp['Caco-2'].result }}</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                        <span>BBB 血脑屏障:</span> <strong>{{ distri.BBB.result }}</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                        <span>T1/2 半衰期:</span> <strong>{{ excre['T1/2'].result }}</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                        <span>CYP3A4 代谢抑制:</span> <strong>{{ metab.CYP3A4.result }}</strong>
                    </div>
                </div>
            </div>

            <!-- 毒理预警 -->
            <div style="background: white; border: 1px solid #e5e7eb; border-radius: 12px; padding: 20px;">
                <h3 style="margin-top: 0; color: #b91c1c; border-bottom: 2px solid #fef2f2; padding-bottom: 10px;">⚠️ 毒理预警 (Toxicity)</h3>
                <div style="margin-top: 15px; font-size: 13px;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                        <span>hERG 心脏毒性:</span> <strong style="color: {{ '#ef4444' if toxic.hERG.result == 'Toxic' else '#10b981' }}">{{ toxic.hERG.result }}</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                        <span>AMES 致突变:</span> <strong style="color: {{ '#ef4444' if toxic.AMES.result == 'Positive' else '#10b981' }}">{{ toxic.AMES.result }}</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                        <span>DILI 肝毒性:</span> <strong style="color: {{ '#ef4444' if toxic.DILI.result == 'High Risk' else '#10b981' }}">{{ toxic.DILI.result }}</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                        <span>PAINS 干扰预警:</span> <strong>{{ medchem.PAINS.result }}</strong>
                    </div>
                </div>
            </div>
        </div>
        {% endif %}

        <!-- ==================== 后续研究建议 ==================== -->
        {% if experimental_guidance %}
        <h2>后续研究建议 (Research Recommendations)</h2>
        
        <div style="background: white; border: 1px solid #e5e7eb; border-radius: 12px; padding: 20px; margin-bottom: 20px;">
            <h3 style="margin-top: 0; color: #7c3aed; border-bottom: 2px solid #f3e8ff; padding-bottom: 10px;">
                🔬 实验验证指导 (Experimental Guidance)
                <span style="float: right; font-size: 14px; font-weight: normal; color: #6b7280;">Kd: <b>需直接结合实验测定</b></span>
            </h3>
            
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin-top: 15px;">
                {% for method in experimental_guidance.methods %}
                <div style="background: #f9fafb; border-radius: 8px; padding: 15px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                        <span style="font-weight: bold; color: #374151;">{{ method.method }}</span>
                        <span style="background: {{ '#d1fae5' if method.suitability == 'High' else '#fef3c7' if method.suitability == 'Medium' else '#fee2e2' }}; 
                                     color: {{ '#065f46' if method.suitability == 'High' else '#92400e' if method.suitability == 'Medium' else '#b91c1c' }}; 
                                     padding: 2px 8px; border-radius: 9999px; font-size: 12px; font-weight: bold;">
                            {{ method.suitability }} Suitability
                        </span>
                    </div>
                    
                    <div style="font-size: 13px; color: #4b5563; margin-bottom: 10px; font-style: italic;">
                        {{ method.notes }}
                    </div>
                    
                    <table style="width: 100%; font-size: 12px; border-collapse: collapse;">
                        {% for key, value in method.parameters.items() %}
                        <tr style="border-bottom: 1px solid #e5e7eb;">
                            <td style="padding: 4px 0; color: #6b7280;">{{ key }}</td>
                            <td style="padding: 4px 0; font-weight: bold; text-align: right;">{{ value }}</td>
                        </tr>
                        {% endfor %}
                    </table>
                </div>
                {% endfor %}
            </div>
            
            <div style="margin-top: 15px; font-size: 12px; color: #6b7280; text-align: center;">
                * 方法与参数仅作为实验设计起点；浓度范围应由溶解度、聚集和预实验确定，不能由 docking score 推导。
            </div>
        </div>
        
        <!-- 不从单个静态 pose 自动提出化学改造 -->
        <div style="background: linear-gradient(135deg, #475569 0%, #64748b 100%); padding: 25px; border-radius: 16px; color: white; margin-bottom: 20px;">
            <h3 style="color: white; margin-top: 0;">结构优化边界</h3>
            <div style="font-size: 14px; line-height: 1.7;">
                本报告不根据单个静态构象中的氢键或疏水接触数量自动建议增加官能团、芳环或烷基链。
                此类改造必须同时评估合成可行性、溶解度、选择性、构象应变、去溶剂化和目标相关 SAR，并重新运行完整协议与实验验证。
            </div>
        </div>
        
        <!-- 靶点-配体共结晶预测 -->
        <div style="background: white; border: 2px solid #6366f1; border-radius: 16px; padding: 25px; margin-bottom: 20px;">
            <h3 style="margin-top: 0; color: #4f46e5; display: flex; align-items: center; gap: 10px;">
                🔮 靶点-配体共结晶预测 (Co-crystallization Prediction)
            </h3>
            <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 20px; margin-top: 15px;">
                <div>
                    <div style="font-size: 12px; color: #6b7280; margin-bottom: 5px;">结晶可行性评估</div>
                    <div style="font-size: 24px; font-weight: bold; color: #6b7280;">
                        未定
                    </div>
                    <div style="font-size: 12px; color: #6b7280; margin-top: 5px;">
                        对接分数不能预测结晶可行性
                    </div>
                </div>
                <div>
                    <div style="font-size: 12px; color: #6b7280; margin-bottom: 5px;">推荐配体浓度</div>
                    <div style="font-size: 18px; font-weight: bold; color: #374151;">
                        由溶解度与化学计量预实验确定
                    </div>
                    <div style="font-size: 12px; color: #6b7280; margin-top: 5px;">
                        不由对接分数或“预测 Kd”设定
                    </div>
                </div>
                <div>
                    <div style="font-size: 12px; color: #6b7280; margin-bottom: 5px;">分辨率目标</div>
                    <div style="font-size: 18px; font-weight: bold; color: #374151;">
                        依晶体与数据质量确定
                    </div>
                    <div style="font-size: 12px; color: #6b7280; margin-top: 5px;">
                        X 射线衍射建议
                    </div>
                </div>
            </div>
            
            <div style="margin-top: 20px; padding-top: 15px; border-top: 1px solid #e5e7eb;">
                <div style="font-size: 12px; color: #6b7280; margin-bottom: 10px;">📋 详细结晶条件建议</div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; font-size: 13px; color: #374151;">
                    <div>
                        <strong>蛋白纯化：</strong>纯度 ≥95%，浓度 5-15 mg/mL<br>
                        <strong>配体摩尔比：</strong>蛋白:配体 = 1:2 至 1:5<br>
                        <strong>孵育条件：</strong>通过小规模梯度预实验优化，不根据 docking score 分组
                    </div>
                    <div>
                        <strong>结晶方法：</strong>悬滴蒸汽扩散法<br>
                        <strong>初始筛选：</strong>商业化条件筛选包（如 Hampton Index）<br>
                        <strong>温度：</strong>4°C 或 20°C 平行筛选
                    </div>
                </div>
            </div>
        </div>
        {% endif %}
        
        <h2>1. 对接参数与方法学</h2>
        <h3>对接软件</h3>
        <p>AutoDock Vina 1.2.3</p>

        <style>
            .workflow-container {
                display: flex;
                justify-content: space-between;
                align-items: flex-start;
                background: linear-gradient(to right, #f8fafc, #f1f5f9);
                padding: 30px 20px;
                border-radius: 16px;
                margin: 20px 0 30px 0;
                border: 1px solid #e2e8f0;
                position: relative;
                overflow: hidden;
            }
            .workflow-step {
                text-align: center;
                position: relative;
                flex: 1;
                z-index: 2;
            }
            .workflow-icon {
                width: 50px;
                height: 50px;
                background: white;
                border-radius: 50%;
                border: 2px solid #3b82f6;
                display: flex;
                align-items: center;
                justify-content: center;
                margin: 0 auto 12px;
                color: #3b82f6;
                font-size: 22px;
                box-shadow: 0 4px 6px -1px rgba(59, 130, 246, 0.15);
                transition: transform 0.2s;
            }
            .workflow-step:hover .workflow-icon {
                transform: scale(1.1);
                border-color: #2563eb;
                color: #2563eb;
            }
            .workflow-title {
                font-weight: 700;
                color: #1e3a8a;
                font-size: 14px;
                margin-bottom: 4px;
            }
            .workflow-desc {
                font-size: 11px;
                color: #64748b;
                line-height: 1.4;
                padding: 0 5px;
            }
            .workflow-arrow {
                position: absolute;
                top: 25px;
                left: 50%;
                width: 100%;
                height: 2px;
                background: #cbd5e1;
                z-index: -1;
            }
            .workflow-step:last-child .workflow-arrow {
                display: none;
            }
            /* Connect steps with line */
            .workflow-line {
                position: absolute;
                top: 55px; /* Adjust based on padding + icon center */
                left: 10%;
                right: 10%;
                height: 2px;
                background: #cbd5e1;
                z-index: 1;
                display: none; /* Using per-step arrows instead for responsiveness */
            }
        </style>

        <h3>对接工作流程</h3>
        <div class="workflow-container">
            <div class="workflow-step">
                <div class="workflow-icon">🧪</div>
                <div class="workflow-title">预处理</div>
                <div class="workflow-desc">Meeko & PDBFixer<br>受体质子化</div>
                <div class="workflow-arrow"></div>
            </div>
            <div class="workflow-step">
                <div class="workflow-icon">🎯</div>
                <div class="workflow-title">空间定义</div>
                <div class="workflow-desc">Grid Box<br>生成与优化</div>
                <div class="workflow-arrow"></div>
            </div>
            <div class="workflow-step">
                <div class="workflow-icon">⚙️</div>
                <div class="workflow-title">构象搜索</div>
                <div class="workflow-desc">AutoDock Vina<br>全局优化</div>
                <div class="workflow-arrow"></div>
            </div>
            <div class="workflow-step">
                <div class="workflow-icon">⚖️</div>
                <div class="workflow-title">综合打分</div>
                <div class="workflow-desc">Vina + RF-Score<br>双重评估</div>
                <div class="workflow-arrow"></div>
            </div>
            <div class="workflow-step">
                <div class="workflow-icon">📊</div>
                <div class="workflow-title">智能分析</div>
                <div class="workflow-desc">PLIP 静态几何<br>规则化证据门控</div>
            </div>
        </div>
        
        <h3>对接参数</h3>
        <table>
            <thead>
                <tr>
                    <th>参数</th>
                    <th>数值</th>
                    <th>说明</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>Grid Box 中心</td>
                    <td>({{ config.center_x|round(2) }}, {{ config.center_y|round(2) }}, {{ config.center_z|round(2) }}) Å</td>
                    <td>搜索空间中心坐标</td>
                </tr>
                <tr>
                    <td>Grid Box 尺寸</td>
                    <td>({{ config.size_x|round(1) }}, {{ config.size_y|round(1) }}, {{ config.size_z|round(1) }}) Å</td>
                    <td>搜索空间大小</td>
                </tr>
                <tr>
                    <td>搜索详尽度</td>
                    <td>{{ config.exhaustiveness }}</td>
                    <td>1-32，数值越大搜索越充分</td>
                </tr>
                <tr>
                    <td>构象数量</td>
                    <td>{{ config.num_modes }}</td>
                    <td>生成的最佳构象数量</td>
                </tr>
                <tr>
                    <td>能量范围</td>
                    <td>{{ config.energy_range if config.energy_range else 3 }} kcal/mol</td>
                    <td>与最佳构象的能量差阈值</td>
                </tr>
                <tr>
                    <td>评分函数</td>
                    <td>{{ config.scoring if config.scoring else 'vina' }}</td>
                    <td>AutoDock Vina 评分函数类型</td>
                </tr>
                {% if config.consensus_mode %}
                <tr>
                    <td>共识模式</td>
                    <td>启用</td>
                    <td>多引擎对接取共识结果</td>
                </tr>
                {% endif %}
                {% if not config.consensus_mode and config.num_replicates and config.num_replicates > 1 %}
                <tr>
                    <td>重复采样</td>
                    <td>{{ config.num_replicates }} 轮</td>
                    <td>多次独立运行以评估采样重现性</td>
                </tr>
                {% endif %}
                {% if config.seed %}
                <tr>
                    <td>随机种子</td>
                    <td>{{ config.seed }}</td>
                    <td>用于结果复现</td>
                </tr>
                {% endif %}
            </tbody>
        </table>
        
        <h2>2. 结果分析</h2>
        <h3>对接构象列表 (共 {{ num_poses }} 个)</h3>
        <p style="color: var(--text-muted); font-size: 14px; margin-bottom: 15px;">以下表格列出候选构象。第一行是协议排序后的 Top-1 构象假设，并非已证明的天然最佳构象。</p>
        
        <table id="poses-table">
            <thead>
                <tr>
                    <th style="width:60px">编号</th>
                    <th>协议内排序分</th>
                    <th>采样标签</th>
                    <th>重复覆盖</th>
                    <th>模型支持量</th>
                    <th>氢键数</th>
                    <th>RMSD (lb)</th>
                    <th>RMSD (ub)</th>
                </tr>
            </thead>
            <tbody>
                {% for pose in poses %}
                <tr style="{% if loop.first %}background: #d1fae5;{% elif loop.index % 2 == 0 %}background: #f9fafb;{% endif %}">
                    <td style="text-align:center; font-weight:600;">{{ pose.mode }}</td>
                    <td style="font-weight: bold; color: var(--primary-color); font-family: monospace;">{{ pose.affinity }} <small>kcal/mol</small></td>
                    <td style="text-align:center;">
                        <span style="display:inline-block; padding:3px 9px; border-radius:9999px; font-size:12px; font-weight:700; background:{{ pose.badge.bg }}; color:{{ pose.badge.color }};">
                            {{ pose.badge.label }}
                        </span>
                    </td>
                    <td style="font-family:monospace;">{{ pose.reliability }}</td>
                    <td style="font-family:monospace;">{{ pose.ai_score }}</td>
                    <td style="text-align:center;">
                        {% if pose.hbond_count > 0 %}
                        <span style="display:inline-flex;align-items:center;gap:4px;">
                            <span style="color:#3b82f6;font-weight:700;">{{ pose.hbond_count }}</span>
                            <span style="font-size:10px;color:#93c5fd;">🔗</span>
                        </span>
                        {% else %}
                        <span style="color:#d1d5db;">—</span>
                        {% endif %}
                    </td>
                    <td style="font-family:monospace;">{{ pose.rmsd_lb }} Å</td>
                    <td style="font-family:monospace;">{{ pose.rmsd_ub }} Å</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        
        <div style="background:#f0f9ff; border:1px solid #bae6fd; border-radius:8px; padding:12px 16px; margin-top:-10px; margin-bottom:20px; font-size:12px; color:#0369a1;">
            对接排序分及其派生量不是实验结合自由能；本报告不由其推导 Kd、Ki、结合强弱或配体效率等级。
        </div>

        
        <h2>3. 协议内排序分分布</h2>
        <div class="chart-container" id="energy-chart">{{ energy_chart_svg | safe }}</div>
        
        {% if clustering_result %}
        <h2>4. 构象聚类分析</h2>
        <p>使用受体坐标系重原子 RMSD 与 Butina 聚类识别了 {{ clustering_result.num_clusters }} 个候选结合模式。</p>
        <div class="chart-container" id="clustering-chart">{{ clustering_chart_svg | safe }}</div>
        
        <h3>聚类详细信息</h3>
        <table>
            <thead>
                <tr>
                    <th>聚类ID</th>
                    <th>构象数</th>
                    <th>代表构象</th>
                    <th>平均协议内排序分 (kcal/mol)</th>
                    <th>平均RMSD (Å)</th>
                </tr>
            </thead>
            <tbody>
                {% for cluster in clustering_result.clusters %}
                <tr>
                    <td>{{ cluster.cluster_id }}</td>
                    <td>{{ cluster.num_poses }}</td>
                    <td>构象 {{ cluster.representative_pose_idx + 1 }}</td>
                    <td>{{ cluster.avg_affinity }}</td>
                    <td>{{ cluster.avg_rmsd }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        {% else %}
        <h2>4. 构象聚类分析</h2>
        <div style="background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 12px; padding: 30px; text-align: center; color: #6b7280;">
            {% if config and config.consensus_mode %}
            <p style="margin: 0;">该任务采用<strong>共识对接模式</strong>，但当前没有可报告的构象聚类。</p>
            <p style="margin: 10px 0 0 0; font-size: 12px;">多评分函数的一致性可支持采样重现性，但不等同于实验验证。</p>
            {% else %}
            <p style="margin: 0;">该任务采用<strong>{{ docking_mode }}</strong>模式，当前无法进行聚类分析。</p>
            <p style="margin: 10px 0 0 0; font-size: 12px;">可能原因：构象数量不足（需要至少 2 个构象）或聚类模块不可用。</p>
            {% endif %}
        </div>
        {% endif %}
        
        <h2>5. 证据准入与质量控制</h2>
        <div style="display: grid; grid-template-columns: 1fr 2fr; gap: 20px; margin: 20px 0;">
            <div style="background: linear-gradient(135deg, #1e40af 0%, #3b82f6 100%); padding: 30px; border-radius: 16px; color: white; text-align: center;">
                <div style="font-size: 24px; font-weight: bold;">{{ evidence_tier_display }}</div>
                <div style="font-size: 14px; opacity: 0.8; margin-top: 5px;">规则化证据层级</div>
                <div style="margin-top: 15px;">
                    <span style="background: rgba(255,255,255,0.2); padding: 6px 16px; border-radius: 20px; font-weight: 600;">突变准入：{{ '通过计算门控' if mutation_ready else '阻断' }}</span>
                </div>
            </div>

            <div style="background: #f9fafb; border-radius: 16px; padding: 20px;">
                <h3 style="margin-top: 0; margin-bottom: 15px; color: #1e40af;">门控依据</h3>
                <p style="font-size: 13px; color: #475569;">采样收敛描述量：{{ reliability_score }}。它描述本协议内部的重复覆盖，不是正确构象概率。</p>
                {% if evidence_supports %}
                <div style="margin-top: 12px; font-size: 13px; color: #166534;"><strong>支持项：</strong>{{ evidence_supports|join('；') }}</div>
                {% endif %}
                {% if evidence_blockers %}
                <div style="margin-top: 12px; font-size: 13px; color: #991b1b;"><strong>阻断项：</strong>{{ evidence_blockers|join('；') }}</div>
                {% endif %}
                <div style="margin-top: 12px; font-size: 12px; color: #64748b;">只有 crossval 模式最终 Top-1 本身满足微状态一致、独立构象支持、短时稳定性筛查、受体/水处理完整性和链分辨接触复现，才可形成突变候选。</div>
            </div>
        </div>
        
        {% if issues %}
        <h3>质量控制检查与建议</h3>
        <div style="background: #fef2f2; border: 1px solid #fecaca; border-radius: 12px; padding: 15px; margin: 15px 0;">
            <ul style="margin: 0; padding-left: 20px;">
                {% for issue in issues %}
                <li style="color: #b91c1c; margin-bottom: 5px;">{{ issue }}</li>
                {% endfor %}
            </ul>
        </div>
        {% else %}
        <div style="background:#f0fdf4; border:1px solid #bbf7d0; border-radius:10px; padding:14px 18px; margin:15px 0; color:#166534; font-size:13px;">
            未记录额外执行异常；这不代表构象已被实验验证，也不替代证据门控。
        </div>
        {% endif %}
        
        <!-- 模式能力边界 -->
        <div style="background:white; border:1px solid #e5e7eb; border-radius:14px; padding:22px; margin:20px 0;">
            <div style="font-size:14px; font-weight:700; color:#1e40af; margin-bottom:16px;">模式能力边界</div>
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:12px;">
                <div style="padding:14px;border-radius:10px;background:#eff6ff;border-left:4px solid #2563eb;">
                    <div style="font-weight:700;color:#1d4ed8;margin-bottom:6px;">标准模式</div>
                    <div style="font-size:12px;color:#1e3a8a;">探索性构象假设与协议内排序；不可用于突变准入。</div>
                </div>
                <div style="padding:14px;border-radius:10px;background:#d1fae5;border-left:4px solid #059669;">
                    <div style="font-weight:700;color:#059669;margin-bottom:6px;">精确模式</div>
                    <div style="font-size:12px;color:#065f46;">重复、微状态与相关评分函数的一致性；形成稳健假设但不直接推荐突变。</div>
                </div>
                <div style="padding:14px;border-radius:10px;background:#f3e8ff;border-left:4px solid #7c3aed;">
                    <div style="font-weight:700;color:#7c3aed;margin-bottom:6px;">AI 交叉验证模式</div>
                    <div style="font-size:12px;color:#5b21b6;">独立构象生成范式加严格 pose-specific 门控；通过后也只是优先实验候选。</div>
                </div>
            </div>
        </div>


        <h2>6. 参考文献</h2>
        <div class="references">
            <ol>
                <li>Eberhardt, J., Santos-Martins, D., Tillack, A. F., & Forli, S. (2021). AutoDock Vina 1.2.0: New Docking Methods, Expanded Force Field, and Python Bindings. <i>Journal of Chemical Information and Modeling</i>, 61(8), 3891-3898.</li>
                <li>Trott, O., & Olson, A. J. (2010). AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading. <i>Journal of computational chemistry</i>, 31(2), 455-461.</li>
                <li>Salentin, S., Schreiber, S., Haupt, V. J., Adasme, M. F., & Schroeder, M. (2015). PLIP: fully automated protein–ligand interaction profiler. <i>Nucleic Acids Research</i>, 43(W1), W443-W447.</li>
                <li>Adasme, M. F., Linnemann, K. L., Bolz, S. N., Kaiser, F., Salentin, S., Haupt, V. J., & Schroeder, M. (2021). PLIP 2021: expanding the scope of the protein–ligand interaction profiler. <i>Nucleic Acids Research</i>, 49(W1), W530-W534.</li>
                <li>Forli Lab. Meeko: Preparation of small molecules and macromolecules for AutoDock Vina. <i>https://github.com/forlilab/meeko</i>.</li>
                <li>Landrum, G. (2023). RDKit: Open-source cheminformatics. <i>https://www.rdkit.org</i>.</li>
                <li>The UniProt Consortium (2023). UniProt: the universal protein knowledgebase in 2023. <i>Nucleic Acids Research</i>, 51(D1), D523–D531.</li>
                <li>Mendez, D., Gaulton, A., Bento, A. P., Chambers, J., De Veij, M., Félix, E., ... & Leach, A. R. (2019). ChEMBL: towards direct deposition of bioassay data. <i>Nucleic Acids Research</i>, 47(D1), D930-D940.</li>
            </ol>
        </div>
        
        <div class="footer">
            <p>本报告由 AgroDock 跨模型分子对接与农林靶标互作平台自动生成</p>
            <p>生成时间: {{ generated_at }}</p>
        </div>
    </div>
</body>
</html>
    """

    HTML_TEMPLATE_EN = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AgroDock Molecular Docking Analysis Report - {{ task_id }}</title>
    <style>
        :root {
            --primary-color: #065f46;
            --primary-light: #ecfdf5;
            --secondary-color: #10b981;
            --text-main: #0f172a;
            --text-muted: #64748b;
            --bg-body: #f8fafc;
            --card-bg: #ffffff;
            --border-color: #e2e8f0;
            --success: #059669;
            --warning: #d97706;
            --danger: #dc2626;
        }
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Inter', 'Arial', sans-serif;
            line-height: 1.6;
            color: var(--text-main);
            background-color: var(--bg-body);
            padding: 36px 20px;
        }
        .container {
            max-width: 1020px;
            margin: 0 auto;
            background: var(--card-bg);
            padding: 44px;
            border-radius: 16px;
            border: 1px solid var(--border-color);
            box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.08);
        }
        .header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 16px;
            padding-bottom: 20px;
            margin-bottom: 28px;
            border-bottom: 2px solid var(--primary-color);
        }
        h1 { font-size: 24px; color: var(--primary-color); margin-bottom: 6px; }
        h2 { font-size: 17px; color: #0f172a; margin: 26px 0 12px 0; padding-bottom: 6px; border-bottom: 1px solid var(--border-color); }
        h3 { font-size: 14px; color: #1e293b; margin: 16px 0 8px 0; }
        .meta { text-align: right; font-size: 12px; color: var(--text-muted); }
        .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin: 18px 0; }
        .card { background: #f8fafc; border: 1px solid var(--border-color); border-radius: 10px; padding: 14px 16px; }
        .card-title { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text-muted); margin-bottom: 4px; }
        .metric-val { font-size: 22px; font-weight: 700; color: var(--primary-color); }
        .sub-note { font-size: 12px; color: var(--text-muted); margin-top: 4px; }
        .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
        table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 12.5px; }
        th, td { padding: 8px 10px; border: 1px solid var(--border-color); text-align: left; vertical-align: top; }
        th { background: #f1f5f9; font-weight: 600; color: #1e293b; }
        .alert { border-radius: 8px; padding: 12px 14px; margin: 12px 0; font-size: 12.5px; border-left: 4px solid; }
        .alert-info { background: #eff6ff; border-color: #2563eb; color: #1e3a8a; }
        .alert-warn { background: #fffbeb; border-color: #d97706; color: #92400e; }
        .alert-danger { background: #fef2f2; border-color: #dc2626; color: #991b1b; }
        .alert-ok { background: #ecfdf5; border-color: #059669; color: #065f46; }
        code { background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 11.5px; }
        ul, ol { padding-left: 20px; margin: 8px 0; }
        li { margin: 4px 0; font-size: 13px; }
        .footer { margin-top: 32px; padding-top: 16px; border-top: 1px solid var(--border-color); font-size: 12px; color: var(--text-muted); text-align: center; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div>
                <h1>AgroDock Docking &amp; Target Interaction Report</h1>
                <div style="font-size: 13px; color: var(--text-muted);">
                    Cross-Model Molecular Docking &amp; Agricultural Target Provenance Summary
                </div>
            </div>
            <div class="meta">
                <div><strong>Task ID:</strong> {{ task_id }}</div>
                <div><strong>Generated:</strong> {{ generated_at }}</div>
            </div>
        </div>

        {% if r60_evidence and not r60_evidence.error %}
        <div class="card" style="background: #f0fdf4; border-color: #bbf7d0; margin-bottom: 18px;">
            <h2 style="margin-top: 0; border-bottom-color: #bbf7d0;">1. Receptor &amp; Candidate Identity Provenance</h2>
            <div style="display: flex; flex-wrap: wrap; gap: 18px; font-size: 12px; margin-bottom: 10px;">
                <div><strong>Receptor Input SHA-256:</strong> <code>{{ r60_evidence.input_sha256 or 'N/A' }}</code></div>
                <div><strong>Representative Candidates:</strong> {{ r60_evidence.candidate_count }}</div>
            </div>
            {% set air = r60_evidence.atom_identity_restore or {} %}
            {% if air %}
            <p style="font-size: 12px; color: #334155;">
                Atom identity canonicalization: <strong>{{ air.n_renamed or 0 }}</strong> atoms mapped
                (generic count {{ air.n_generic_before }} -&gt; {{ air.n_generic_after }};
                table SHA-256 <code>{{ air.rows_sha256 }}</code>).
            </p>
            {% endif %}
            {% if r60_evidence.hypotheses %}
            <table>
                <thead>
                    <tr>
                        <th>Charge</th>
                        <th>Protomer SMILES</th>
                        <th>Primary Candidate</th>
                        <th>Alternates</th>
                        <th>Physical Status</th>
                        <th>Site Source</th>
                    </tr>
                </thead>
                <tbody>
                {% for h in r60_evidence.hypotheses %}
                    <tr>
                        <td>{{ h.formal_charge }}</td>
                        <td><code>{% if h.structure %}{{ h.structure[:42] }}{% endif %}</code></td>
                        <td><code>{% if h.primary_candidate_id %}{{ h.primary_candidate_id[:12] }}{% else %}None eligible{% endif %}</code></td>
                        <td><code>{% for a in h.alternate_ids or [] %}{{ a[:8] }} {% endfor %}</code></td>
                        <td>{{ h.physical_status }}</td>
                        <td>{{ h.site_source }}</td>
                    </tr>
                {% endfor %}
                </tbody>
            </table>
            {% endif %}
            <details style="margin-top: 8px;">
                <summary style="cursor: pointer; font-size: 12px; font-weight: 600; color: #065f46;">
                    Show all {{ r60_evidence.candidate_count }} Candidate IDs (identical to API / ZIP bundle)
                </summary>
                <pre style="font-size: 11px; white-space: pre-wrap; word-break: break-all; margin-top: 6px;">{% for cid in r60_evidence.candidate_ids %}{{ cid }}
{% endfor %}</pre>
            </details>
        </div>
        {% endif %}

        {% if system_characterization and not system_characterization.error %}
        <h2>2. System Characterization &amp; Applicability Domain</h2>
        <div class="grid-4">
            <div class="card">
                <div class="card-title">System Class</div>
                <div style="font-size: 14px; font-weight: 700;">{{ system_characterization.route.system_class if system_characterization.route else 'Unclassified' }}</div>
                <div class="sub-note">Method routing is constrained to this class.</div>
            </div>
            <div class="card">
                <div class="card-title">Site Information Level</div>
                <div style="font-size: 14px; font-weight: 700;">{{ system_characterization.site_information_level or 'unknown' }}</div>
                <div class="sub-note">Defines upper bound on structural certainty.</div>
            </div>
            <div class="card">
                <div class="card-title">Ligand Complexity</div>
                <div style="font-size: 14px; font-weight: 700;">
                    {{ system_characterization.ligand_heavy_atoms or '?' }} heavy atoms · {{ system_characterization.ligand_rotatable_bonds or 0 }} rotatable bonds
                </div>
                <div class="sub-note">Higher flexibility widens search ambiguity.</div>
            </div>
        </div>
        {% if system_characterization.route and not system_characterization.route.supported %}
        <div class="alert alert-danger">
            <strong>Out of Applicability Domain</strong> ({{ system_characterization.route.blockers | join(', ') }}): do not treat ranking scores as reliable binding evidence without specialized refinement.
        </div>
        {% endif %}
        {% endif %}

        <h2>3. Executive Summary &amp; Quantitative Metrics</h2>
        <div class="grid-4">
            <div class="card">
                <div class="card-title">Top In-Protocol Score</div>
                <div class="metric-val">{{ best_affinity }} <span style="font-size: 13px;">kcal/mol</span></div>
                <div class="sub-note">Relative rank score only; NOT dG0 or Kd.</div>
            </div>
            <div class="card">
                <div class="card-title">Docking Protocol</div>
                <div style="font-size: 16px; font-weight: 700; color: #0f172a;">{{ docking_mode }}</div>
                <div class="sub-note">{{ docking_mode_detail }}</div>
            </div>
            <div class="card">
                <div class="card-title">Sampling Coverage</div>
                <div class="metric-val" style="color: {{ reliability_level_info.color }};">{{ reliability_level }}</div>
                <div class="sub-note">{{ reliability_level_info.desc }}</div>
            </div>
            <div class="card">
                <div class="card-title">Evidence Gate Tier</div>
                <div style="font-size: 15px; font-weight: 700; color: #065f46;">{{ evidence_tier_display }}</div>
                <div class="sub-note">Mutation candidate ready: {{ 'Yes (experimental validation still required)' if mutation_ready else 'No' }}</div>
            </div>
        </div>

        <div class="alert alert-info">
            <strong>Key Findings:</strong>
            <ul>
                {% for finding in key_findings %}
                <li>{{ finding }}</li>
                {% endfor %}
            </ul>
        </div>

        {% if best_pose_analysis %}
        <h2>4. Top-1 Pose Geometry &amp; Interaction Inventory</h2>
        <div class="grid-4">
            <div class="card"><div class="card-title">H-Bonds</div><div class="metric-val">{{ best_pose_analysis.num_hbonds }}</div></div>
            <div class="card"><div class="card-title">Hydrophobic</div><div class="metric-val">{{ best_pose_analysis.num_hydrophobic }}</div></div>
            <div class="card"><div class="card-title">Pi-Pi Stacking</div><div class="metric-val">{{ best_pose_analysis.num_pi_pi }}</div></div>
            <div class="card"><div class="card-title">Salt Bridges / Metal</div><div class="metric-val">{{ best_pose_analysis.num_salt_bridges }} / {{ best_pose_analysis.num_metal }}</div></div>
        </div>
        {% if best_pose_analysis.key_residues %}
        <p style="font-size: 13px; margin: 8px 0;">
            <strong>Top Contacted Residues:</strong>
            {% for res, cnt in best_pose_analysis.key_residues %}
            <code>{{ res }} ({{ cnt }})</code>{% if not loop.last %}, {% endif %}
            {% endfor %}
        </p>
        {% endif %}
        {% endif %}

        {% if pose_deep_analysis and not pose_deep_analysis.error %}
        <h2>5. Deep Energetic &amp; Pocket Context</h2>
        {% if pose_deep_analysis.ligand_strain and pose_deep_analysis.ligand_strain.available %}
        <div class="card" style="margin-bottom: 10px;">
            <div class="card-title">Internal Ligand Strain</div>
            <div style="font-size: 13px;">
                Bound vs. local minimum delta E = <strong>{{ pose_deep_analysis.ligand_strain.strain_kcal }} kcal/mol</strong>
                (status: {{ pose_deep_analysis.ligand_strain.status }}; computed under MMFF94s in vacuum, excluding desolvation).
            </div>
        </div>
        {% endif %}
        {% if pose_deep_analysis.energy_decomposition and pose_deep_analysis.energy_decomposition.top_contributors %}
        <table>
            <thead><tr><th>Residue</th><th>Vina-Like Component</th></tr></thead>
            <tbody>
            {% for r in pose_deep_analysis.energy_decomposition.top_contributors %}
                <tr><td>{{ r.residue or r.residue_id }}</td><td>{{ r.total or r.energy or r.score }}</td></tr>
            {% endfor %}
            </tbody>
        </table>
        {% endif %}
        {% endif %}

        {% if admet and admet.admet3 %}
        <h2>6. Ligand Physicochemical &amp; ADMET Profile</h2>
        {% set phys = admet.admet3.physicochemical %}
        <table>
            <thead><tr><th>Property</th><th>Value</th></tr></thead>
            <tbody>
                <tr><td>Molecular Weight (MW)</td><td>{{ phys.MW.value if phys.MW else 'N/A' }} Da</td></tr>
                <tr><td>cLogP</td><td>{{ phys.LogP.value if phys.LogP else 'N/A' }}</td></tr>
                <tr><td>Rotatable Bonds</td><td>{{ phys.nRot.value if phys.nRot else 'N/A' }}</td></tr>
                <tr><td>Topological Polar Surface Area (TPSA)</td><td>{{ phys.TPSA.value if phys.TPSA else 'N/A' }} A^2</td></tr>
            </tbody>
        </table>
        {% endif %}

        <h2>7. Pose Ranking Table ({{ num_poses }} poses)</h2>
        <table>
            <thead>
                <tr>
                    <th>Mode</th>
                    <th>Score (kcal/mol)</th>
                    <th>Coverage</th>
                    <th>Heuristic Rank</th>
                    <th>CNN Score</th>
                    <th>H-Bonds</th>
                    <th>RMSD l.b./u.b.</th>
                </tr>
            </thead>
            <tbody>
            {% for p in poses %}
                <tr>
                    <td><strong>#{{ p.mode }}</strong></td>
                    <td>{{ p.affinity }}</td>
                    <td><span class="badge" style="background: {{ p.badge.bg }}; color: {{ p.badge.color }};">{{ p.badge.label }}</span></td>
                    <td>{{ p.reliability }}</td>
                    <td>{{ p.ai_score }}</td>
                    <td>{{ p.hbond_count }}</td>
                    <td>{{ p.rmsd_lb }} / {{ p.rmsd_ub }}</td>
                </tr>
            {% endfor %}
            </tbody>
        </table>

        <h2>8. Score Distribution &amp; Conformational Clustering</h2>
        <div style="margin: 12px 0;">{{ energy_chart_svg | safe }}</div>
        {% if clustering_chart_svg %}
        <div style="margin: 16px 0;">{{ clustering_chart_svg | safe }}</div>
        {% endif %}

        <h2>9. Evidence Readiness &amp; Quality Control</h2>
        {% if evidence_blockers %}
        <div class="alert alert-warn">
            <strong>Evidence Blockers:</strong>
            <ul>
                {% for blk in evidence_blockers %}
                <li>{{ blk }}</li>
                {% endfor %}
            </ul>
        </div>
        {% else %}
        <div class="alert alert-ok">No hard evidence blockers flagged for this candidate gate.</div>
        {% endif %}
        {% if issues %}
        <div class="alert alert-warn">
            <strong>Protocol Alerts &amp; Caveats:</strong>
            <ul>
                {% for iss in issues %}
                <li>{{ iss }}</li>
                {% endfor %}
            </ul>
        </div>
        {% endif %}

        <h2>10. Key References</h2>
        <ol>
            <li>Trott, O., &amp; Olson, A. J. (2010). AutoDock Vina: improving the speed and accuracy of docking. <i>J. Comput. Chem.</i>, 31(2), 455-461.</li>
            <li>Salentin, S., et al. (2015). PLIP: fully automated protein-ligand interaction profiler. <i>Nucleic Acids Res.</i>, 43(W1), W443-W447.</li>
            <li>Buttenschoen, M., Morris, G. M., &amp; Deane, C. M. (2024). PoseBusters: AI-based docking methods fail to generate physically valid poses or generalise to novel sequences. <i>Chem. Sci.</i>, 15, 3130-3139.</li>
            <li>Landrum, G. RDKit: Open-source cheminformatics. https://www.rdkit.org</li>
        </ol>

        <div class="footer">
            <p>Generated automatically by AgroDock Cross-Model Docking &amp; Agricultural Target Platform</p>
            <p>Timestamp: {{ generated_at }}</p>
        </div>
    </div>
</body>
</html>
    """
    
    def generate_html_report(
        self,
        output_path: str,
        task_id: str,
        docking_result: DockingResult,
        config: Optional[DockingConfig],
        reliability_score: Optional[float] = None,
        reliability_level: Optional[str] = None,
        issues: Optional[List[str]] = None,
        knowledge: Optional[Dict[str, Any]] = None,
        for_pdf: bool = False,
        active_candidate: Optional[Dict[str, Any]] = None,
        lang: str = "zh",
    ) -> bool:
        """
        生成 HTML 交互式报告
        """
        if not JINJA2_AVAILABLE:
            logger.error("jinja2 未安装,无法生成 HTML 报告")
            return False
        
        try:
            is_en = str(lang or "").strip().lower().startswith("en")
            # 准备数据。候选级报告（active_candidate 给出 candidate_id/mode）时，
            # 正文的事实字段必须取该候选自己：分数、物理验证、互作与排序位置。
            active_candidate = active_candidate or {}
            active_id = active_candidate.get('candidate_id')
            active_pose = None
            if active_id:
                for candidate_pose in docking_result.poses:
                    summary = getattr(candidate_pose, 'interaction_summary', None) or {}
                    if summary.get('research_candidate_id') == active_id:
                        active_pose = candidate_pose
                        break
            focus_pose = active_pose if active_pose is not None else (
                docking_result.poses[0] if docking_result.poses else None)
            best_pose = focus_pose
            best_affinity = focus_pose.affinity if focus_pose else 0.0
            num_poses = len(docking_result.poses)

            # Evidence readiness is injected into the final selected pose after
            # all protocol gates have run.  Report it directly instead of
            # inventing a calibrated confidence grade from a heuristic score.
            best_summary: Dict[str, Any] = {}
            if best_pose is not None:
                raw_summary = getattr(best_pose, 'interaction_summary', {}) or {}
                if isinstance(raw_summary, str):
                    try:
                        raw_summary = json.loads(raw_summary)
                    except (TypeError, ValueError):
                        raw_summary = {}
                if isinstance(raw_summary, dict):
                    best_summary = raw_summary
            evidence_readiness = best_summary.get('evidence_readiness') or {}
            if not isinstance(evidence_readiness, dict):
                evidence_readiness = {}
            evidence_tier = str(evidence_readiness.get('evidence_tier') or 'insufficient')
            evidence_tier_labels = (
                {
                    'exploratory': 'Exploratory Pose Hypothesis',
                    'robust_hypothesis': 'Robust Pose Hypothesis',
                    'mutation_candidate': 'Mutation Candidate (Verify Experimentally)',
                    'insufficient': 'Insufficient Evidence',
                }
                if is_en else
                {
                    'exploratory': '探索性构象假设',
                    'robust_hypothesis': '稳健构象假设',
                    'mutation_candidate': '突变候选（仍需实验）',
                    'insufficient': '证据不足',
                }
            )
            evidence_tier_display = evidence_tier_labels.get(evidence_tier, evidence_tier)
            mutation_ready = bool(evidence_readiness.get('mutation_candidate_ready', False))
            evidence_blockers = list(evidence_readiness.get('blockers') or [])
            evidence_supports = list(evidence_readiness.get('supports') or [])
            if is_en:
                evidence_blockers = [_sanitize_en_report_text(b) for b in evidence_blockers]
                evidence_supports = [_sanitize_en_report_text(s) for s in evidence_supports]
            
            # 准备构象数据 (包含详细评分)
            poses_data = []
            # The user's provided snippet had 'if result and result.poses:', which is incorrect.
            # The variable is 'docking_result'.
            # The following block is from the user's instruction, corrected to use 'docking_result'.
            if focus_pose is not None:
                best_pose_for_affinity_check = focus_pose
                if best_pose_for_affinity_check.affinity is not None:
                    best_affinity = float(best_pose_for_affinity_check.affinity)
            
            # 5. Calculate Experimental Guidance
            experimental_guidance = None
            if best_affinity is not None:
                try:
                    from app.modules.knowledge.experimental_guidance import generate_experimental_guidance
                    experimental_guidance = generate_experimental_guidance(best_affinity)
                except Exception as e:
                    logger.warning(f"Failed to generate experimental guidance: {e}")

            # Helper function to safely format score as percentage (capped at 100%)
            from app.modules.reports.numeric_presentation import (
                render_score_field, percent as _strict_percent,
            )

            def safe_score_pct(val):
                if val is None or val == 0:
                    return "N/A"
                # If value > 1, assume it's already a percentage-like value or needs capping
                if val > 1:
                    return f"{min(val, 100):.1f}%"
                return f"{val * 100:.1f}%"

            # 辅助：从 interaction_summary 提取氢键数
            def _get_hbond_count(pose) -> int:
                try:
                    summary = getattr(pose, 'interaction_summary', None) or {}
                    if isinstance(summary, str):
                        import json as _j
                        summary = _j.loads(summary)
                    if isinstance(summary, dict):
                        hb = summary.get('hydrogen_bonds', summary.get('num_hydrogen_bonds', None))
                        if isinstance(hb, list):
                            return len(hb)
                        if isinstance(hb, (int, float)):
                            return int(hb)
                        # plip nested path
                        plip = summary.get('plip', {}).get('interactions', {})
                        hb2 = plip.get('hydrogen_bonds', [])
                        return len(hb2) if isinstance(hb2, list) else 0
                except Exception:
                    pass
                return 0

            # 辅助：从 interaction_summary 提取重原子数用于 LE 计算
            def _get_heavy_atom_count(pose) -> float:
                try:
                    summary = getattr(pose, 'interaction_summary', None) or {}
                    if isinstance(summary, str):
                        import json as _j
                        summary = _j.loads(summary)
                    if isinstance(summary, dict):
                        ha = summary.get('num_heavy_atoms', 0)
                        if ha and float(ha) > 0:
                            return float(ha)
                except Exception:
                    pass
                # 回退：从 admet 的 MW 粗估（MW / 14.5）
                return 0.0

            # The value is a within-protocol convergence descriptor, not the
            # probability that a pose is correct.
            def _reliability_badge(pose) -> dict:
                rs = float(getattr(pose, 'reliability_score', 0) or 0)
                if is_en:
                    if rs >= 0.8:
                        return {'label': 'High Coverage', 'color': '#059669', 'bg': '#d1fae5'}
                    elif rs >= 0.6:
                        return {'label': 'Moderate Coverage', 'color': '#2563eb', 'bg': '#dbeafe'}
                    elif rs >= 0.4:
                        return {'label': 'Low Coverage', 'color': '#d97706', 'bg': '#fef3c7'}
                    else:
                        return {'label': 'Insufficient', 'color': '#dc2626', 'bg': '#fee2e2'}
                if rs >= 0.8:
                    return {'label': '高覆盖', 'color': '#059669', 'bg': '#d1fae5'}
                elif rs >= 0.6:
                    return {'label': '中覆盖', 'color': '#2563eb', 'bg': '#dbeafe'}
                elif rs >= 0.4:
                    return {'label': '低覆盖', 'color': '#d97706', 'bg': '#fef3c7'}
                else:
                    return {'label': '覆盖不足', 'color': '#dc2626', 'bg': '#fee2e2'}

            for pose in docking_result.poses:
                hbond_cnt = _get_hbond_count(pose)
                ha_count = _get_heavy_atom_count(pose)

                # Docking score is not a standard binding free energy, so a
                # thermodynamic ligand-efficiency claim is not emitted.
                le_val = "N/A"

                badge = _reliability_badge(pose)

                _pose_summary = getattr(pose, 'interaction_summary', None) or {}
                if isinstance(_pose_summary, str):
                    try:
                        import json as _json
                        _pose_summary = _json.loads(_pose_summary)
                    except ValueError:
                        _pose_summary = {}
                poses_data.append({
                    "mode": pose.mode,
                    "candidate_id": _pose_summary.get('research_candidate_id'),
                    "affinity": f"{pose.affinity:.2f}",
                    "rmsd_lb": (f"{pose.rmsd_lb:.2f}" if getattr(pose, "rmsd_lb", None) is not None else "N/A"),
                    "rmsd_ub": (f"{pose.rmsd_ub:.2f}" if getattr(pose, "rmsd_ub", None) is not None else "N/A"),
                    # These four are heuristics or uncalibrated model outputs.
                    # Percentage formatting would present them as probabilities
                    # of being correct; see reports/numeric_presentation.py.
                    "reliability": render_score_field(getattr(pose, 'reliability_score', None), "reliability", lang=lang),
                    "ai_score": render_score_field(getattr(pose, 'ai_score', None), "ai_score", lang=lang),
                    "overall_score": render_score_field(getattr(pose, 'composite_score', None), "overall_score", lang=lang),
                    "inter_score": render_score_field(getattr(pose, 'interaction_score', None), "inter_score", lang=lang),
                    "hbond_count": hbond_cnt,
                    "le": le_val,
                    "badge": badge,
                })
            
            # Raw scores are only comparable within one engine and formal-charge
            # group.  If provenance is absent, report the selected pose alone.
            def _score_group_key(pose):
                summary = getattr(pose, 'interaction_summary', {}) or {}
                if not isinstance(summary, dict):
                    return None
                state = summary.get('ligand_microstate') or {}
                engine = (
                    summary.get('scoring_function')
                    or summary.get('engine_origin')
                    or summary.get('engine')
                )
                charge = state.get('formal_charge')
                if engine is None or charge is None:
                    return None
                return str(engine), int(charge)

            top_score_group = _score_group_key(best_pose) if best_pose else None
            if top_score_group is None:
                affinities = [best_affinity] if best_pose else []
            else:
                affinities = [
                    p.affinity for p in docking_result.poses
                    if _score_group_key(p) == top_score_group
                ]
            
            # Docking score is not calibrated to absolute affinity.  The report
            # therefore refuses strong/weak binding labels from score thresholds.
            def get_binding_potential(affinity):
                if is_en:
                    return {
                        'level': 'Undetermined (Assay Needed)',
                        'description': 'Docking score provides in-protocol ranking only; it cannot establish Kd/Ki or absolute affinity.'
                    }
                return {
                    'level': '未定（需实验）',
                    'description': '对接分数只用于本协议内构象排序，不能单独判定结合强弱或 Kd/Ki。'
                }
            
            binding_potential = get_binding_potential(best_affinity)
            
            # === 新增：计算能量统计 ===
            stats = {
                'best': f"{min(affinities):.2f}" if affinities else "N/A",
                'worst': f"{max(affinities):.2f}" if affinities else "N/A",
                'avg': f"{sum(affinities)/len(affinities):.2f}" if affinities else "N/A",
                'range': f"{abs(max(affinities) - min(affinities)):.2f}" if affinities else "N/A",
            }
            
            # === 新增：生成关键发现 ===
            if is_en:
                key_findings = [
                    f"Top-1 in-protocol ranking score is {best_affinity:.2f} kcal/mol; this value cannot be converted to Kd/Ki."
                ]
                if len(affinities) > 1 and abs(affinities[0] - affinities[1]) < 0.5:
                    key_findings.append(
                        "Score gap between top two poses is < 0.5 kcal/mol; check conformational clustering and replicate coverage."
                    )
                key_findings.append(f"Rule-based evidence tier: {evidence_tier_display}.")
                if not mutation_ready:
                    key_findings.append("Current result did not clear site-directed mutagenesis gating; avoid automated residue prioritization.")
                if num_poses >= 10:
                    key_findings.append(f"Retained {num_poses} candidate poses; pose count alone does not guarantee sampling convergence.")
            else:
                key_findings = [
                    f"Top-1 协议内排序分为 {best_affinity:.2f} kcal/mol；该数值不能换算 Kd/Ki 或判定结合强弱。"
                ]
                
                if len(affinities) > 1 and abs(affinities[0] - affinities[1]) < 0.5:
                    key_findings.append(
                        "前两位构象的协议内排序分差小于 0.5 kcal/mol；该评分不能可靠区分二者，需查看结构簇与重复覆盖。"
                    )
                
                key_findings.append(f"规则化证据层级：{evidence_tier_display}。")
                if not mutation_ready:
                    key_findings.append("当前结果未通过定点突变计算证据准入，不应自动选择突变位点。")
                
                if num_poses >= 10:
                    key_findings.append(f"成功保留 {num_poses} 个候选构象；构象数量本身不证明采样充分。")

            
            # === 新增:准备最佳构象深度分析数据 ===
            best_pose_analysis = None
            if best_pose and hasattr(best_pose, 'interaction_summary') and best_pose.interaction_summary:
                try:
                    # 尝试解析 interaction_summary (可能是字符串或字典)
                    summary = best_pose.interaction_summary
                    if isinstance(summary, str):
                        import json as json_lib
                        summary = json_lib.loads(summary)
                    
                    # 提取各类相互作用
                    hbonds = summary.get('hydrogen_bonds', summary.get('plip', {}).get('interactions', {}).get('hydrogen_bonds', []))
                    hydrophobic = summary.get('hydrophobic_contacts', summary.get('plip', {}).get('interactions', {}).get('hydrophobic_contacts', []))
                    pi_stacking = summary.get('pi_stacking', summary.get('plip', {}).get('interactions', {}).get('pi_stacking', []))
                    salt_bridges = summary.get('salt_bridges', summary.get('plip', {}).get('interactions', {}).get('salt_bridges', []))
                    water_bridges = summary.get('water_bridges', summary.get('plip', {}).get('interactions', {}).get('water_bridges', []))
                    metal_complexes = summary.get('metal_complexes', [])
                    num_metal = summary.get('num_metal_complexes', len(metal_complexes))
                    
                    # 计算总相互作用数
                    total_interactions = len(hbonds) + len(hydrophobic) + len(pi_stacking) + len(salt_bridges) + len(water_bridges) + num_metal
                    
                    # 计算极性和疏水贡献比例
                    if total_interactions > 0:
                        polar_count = len(hbonds) + len(salt_bridges) + len(water_bridges)
                        hydrophobic_count = len(hydrophobic)
                        polar_ratio = int((polar_count / total_interactions) * 100)
                        hydrophobic_ratio = int((hydrophobic_count / total_interactions) * 100)
                    else:
                        polar_ratio = 0
                        hydrophobic_ratio = 0
                    
                    # Counts describe static geometry only; they are not a
                    # calibrated measure of binding quality.
                    if is_en:
                        binding_quality = "Static geometry resolved" if total_interactions else "No classified contacts"
                    else:
                        binding_quality = "静态几何已解析" if total_interactions else "未检出已分类接触"
                    
                    # 统计关键残基 (Top 5)
                    residue_counts = {}
                    for item in hbonds + hydrophobic + pi_stacking + salt_bridges + water_bridges:
                        if isinstance(item, dict) and 'residue' in item:
                            res = item['residue']
                            residue_counts[res] = residue_counts.get(res, 0) + 1
                    key_residues = sorted(residue_counts.items(), key=lambda x: x[1], reverse=True)[:5]
                    
                    # 格式化相互作用列表
                    def format_interactions(interactions, include_distance=True):
                        formatted = []
                        for inter in interactions:
                            if isinstance(inter, dict):
                                entry = {'residue': inter.get('residue', 'Unknown')}
                                if include_distance and 'distance' in inter:
                                    entry['distance'] = f"{inter['distance']:.2f}"
                                elif 'type' in inter:
                                    entry['type'] = inter['type']
                                formatted.append(entry)
                        return formatted
                    
                    best_pose_analysis = {
                        'description': summary.get('description', ''),
                        'binding_quality': binding_quality,
                        'polar_ratio': polar_ratio,
                        'hydrophobic_ratio': hydrophobic_ratio,
                        'key_residues': key_residues,
                        'num_hbonds': len(hbonds),
                        'num_hydrophobic': len(hydrophobic),
                        'num_pi_pi': len(pi_stacking),
                        'num_salt_bridges': len(salt_bridges),
                        'num_water_bridges': len(water_bridges),
                        'num_metal': num_metal,
                        'hbonds': format_interactions(hbonds, include_distance=True),
                        'hydrophobic': format_interactions(hydrophobic, include_distance=True),
                        'pi_stacking': format_interactions(pi_stacking, include_distance=False),
                        'salt_bridges': format_interactions(salt_bridges, include_distance=False),
                        'water_bridges': format_interactions(water_bridges, include_distance=True),
                    }
                    
                    # Report observations without inferring energetic strength.
                    if is_en:
                        if len(hbonds) >= 3:
                            key_findings.append(f"Top-1 static geometry classifies {len(hbonds)} hydrogen-bond contact(s).")
                        if len(hydrophobic) >= 5:
                            key_findings.append(f"Top-1 static geometry classifies {len(hydrophobic)} hydrophobic contact(s).")
                        if len(pi_stacking) > 0:
                            key_findings.append(f"Detected {len(pi_stacking)} pi-pi stacking contact(s) involving aromatic rings.")
                        if len(salt_bridges) > 0:
                            key_findings.append(f"Detected {len(salt_bridges)} salt bridge(s) indicating ionic contacts.")
                    else:
                        if len(hbonds) >= 3:
                            key_findings.append(f"Top-1 静态几何中分类到 {len(hbonds)} 个氢键候选。")
                        if len(hydrophobic) >= 5:
                            key_findings.append(f"Top-1 静态几何中分类到 {len(hydrophobic)} 个疏水接触候选。")
                        if len(pi_stacking) > 0:
                            key_findings.append(f"发现 {len(pi_stacking)} 个 π-π 堆积相互作用，提示芳香环参与了结合。")
                        if len(salt_bridges) > 0:
                            key_findings.append(f"检测到 {len(salt_bridges)} 个盐桥，表明存在离子相互作用。")
                    
                except Exception as e:
                    logger.warning(f"解析 best_pose interaction_summary 失败: {e}")
                    best_pose_analysis = None
            
            # 进行聚类分析
            clustering_result = None
            cluster_ids_json = "[]"
            cluster_sizes_json = "[]"
            cluster_affinities_json = "[]"
            
            if CLUSTERING_AVAILABLE and len(docking_result.poses) >= 2:
                try:
                    clustering_result = ConformationClustering.cluster_kmeans(
                        docking_result.poses,
                        n_clusters=None,
                    )
                    if clustering_result:
                        cluster_ids = [c.cluster_id for c in clustering_result.clusters]
                        cluster_sizes = [c.num_poses for c in clustering_result.clusters]
                        cluster_affinities = [c.avg_affinity for c in clustering_result.clusters]
                        cluster_ids_json = json.dumps(cluster_ids)
                        cluster_sizes_json = json.dumps(cluster_sizes)
                        cluster_affinities_json = json.dumps(cluster_affinities)
                except Exception as ce:
                    logger.warning(f"聚类分析失败: {ce}")
            
            # 确定对接执行模式
            docking_mode = "Standard Docking" if is_en else "标准对接"
            docking_mode_detail = "Exploratory conformer generation and in-protocol ranking" if is_en else "探索性构象生成与协议内排序"
            if config:
                explicit_mode = str(getattr(config, 'docking_mode', '') or '').lower()
                if is_en:
                    if explicit_mode == 'crossval':
                        docking_mode = "AI Cross-Validation"
                        docking_mode_detail = "Replicate physics search + co-folding/DiffDock consensus + pose gating"
                    elif explicit_mode in ('precise', 'research'):
                        docking_mode = "Research Precision"
                        docking_mode_detail = "Replicate sampling, microstate coverage, and multi-scorer pose consistency"
                    elif getattr(config, 'num_replicates', 1) > 1:
                        docking_mode = f"Replicate Docking ({config.num_replicates}x)"
                        docking_mode_detail = "Statistical replicate sampling reproducibility"
                    elif getattr(config, 'num_conformers', 1) > 1:
                        docking_mode = "Standard (Multi-Conformer)"
                        docking_mode_detail = f"{config.num_conformers} ligand conformers"
                else:
                    if explicit_mode == 'crossval':
                        docking_mode = "AI 交叉验证"
                        docking_mode_detail = "重复物理搜索 + 独立 DiffDock 构象支持 + pose-specific 门控"
                    elif explicit_mode == 'precise':
                        docking_mode = "精确对接"
                        docking_mode_detail = "重复采样、微状态覆盖与相关评分函数构象一致性"
                    elif getattr(config, 'num_replicates', 1) > 1:
                        docking_mode = f"精确对接 ({config.num_replicates}轮统计)"
                        docking_mode_detail = "统计重复采样重现性评估"
                    elif getattr(config, 'num_conformers', 1) > 1:
                        docking_mode = "标准对接 (多构象)"
                        docking_mode_detail = f"{config.num_conformers}个配体构象"

            # 渲染模板
            reliability_level_map = (
                {
                    "high": "High Sampling Coverage",
                    "medium": "Moderate Sampling Coverage",
                    "low": "Low Sampling Coverage",
                }
                if is_en else
                {
                    "high": "高采样覆盖",
                    "medium": "中等采样覆盖",
                    "low": "低采样覆盖",
                }
            )
            # 计算评分维度细分
            score_breakdown = None
            if best_pose:
                try:
                    # 优先使用 pose.score_breakdown 字典（如果存在）
                    pose_breakdown = getattr(best_pose, 'score_breakdown', None)
                    if pose_breakdown and isinstance(pose_breakdown, dict):
                        # 直接使用 pose 的评分细分数据
                        score_breakdown = {
                            'affinity': round(min(pose_breakdown.get('affinity', 0), 1) * 100, 1),
                            'rmsd': round(min(pose_breakdown.get('rmsd', 0), 1) * 100, 1),
                            'stability': round(min(pose_breakdown.get('stability', 0), 1) * 100, 1),
                            'ai': round(min(pose_breakdown.get('ai', 0), 1) * 100, 1),
                            'rf': round(min(pose_breakdown.get('rf', 0), 1) * 100, 1),
                            'interaction': round(min(pose_breakdown.get('interaction', 0), 1) * 100, 1),
                        }
                    else:
                        # 回退：从独立属性构建（确保值在0-1范围内）
                        ai_score = getattr(best_pose, 'ai_score', None)
                        rf_score = getattr(best_pose, 'rf_score', None)
                        interaction_score = getattr(best_pose, 'interaction_score', None)
                        reliability_score_pose = getattr(best_pose, 'reliability_score', None)
                        
                        # 仅当有有效数据时才构建
                        if any([ai_score, rf_score, interaction_score]):
                            # 确保值在0-100%范围内
                            def safe_percent(val):
                                if val is None:
                                    return 0
                                # 如果值已经大于1，假设它是百分比形式
                                if val > 1:
                                    return round(min(val, 100), 1)
                                return round(val * 100, 1)
                            
                            # Truthful Calculation Reverse-Engineered from Backend Logic
                            # Formula: Total = Base + AI + RF + Interaction
                            
                            # Safely access attributes (support dict or object)
                            def get_val(obj, key, default=None):
                                if isinstance(obj, dict): return obj.get(key, default)
                                return getattr(obj, key, default)

                            rel_score = float(get_val(best_pose, 'reliability_score', 0) or 0)
                            ai_score = float(get_val(best_pose, 'ai_score', 0) or 0)
                            inter_score = float(get_val(best_pose, 'interaction_score', 0) or 0)
                            
                            inter_summary = get_val(best_pose, 'interaction_summary', {}) or {}
                            rf_score_avg = inter_summary.get('rf_score_avg') if isinstance(inter_summary, dict) else getattr(inter_summary, 'rf_score_avg', None)
                            
                            # Normalize components
                            norm_rf = max(0.0, min(1.0, (float(rf_score_avg) - 2.0) / 10.0)) if rf_score_avg is not None else 0.0
                            norm_inter = min(1.0, float(inter_score) / 20.0) if inter_score else 0.0
                            
                            # Determine weights
                            has_rf = norm_rf > 0
                            has_ai = ai_score > 0
                            
                            # Backend Weights
                            rf_part = norm_rf * 0.3 # RF value is scaled by 0.3 in formula (effectively 30% weight)
                            inter_part = norm_inter * 0.1 # Interaction is scaled by 0.1
                            
                            ai_wt = 0.0
                            if has_ai:
                                ai_wt = 0.1 if has_rf else 0.2
                            ai_part = float(ai_score) * ai_wt
                            
                            # Deduce Base part
                            base_part = max(0.0, rel_score - ai_part - rf_part - inter_part)
                            
                            if rel_score > 0:
                                score_breakdown = {
                                    'affinity': safe_percent((base_part * 0.5) / rel_score), # Heuristic split of Base (Affinity 50%)
                                    'rmsd': safe_percent((base_part * 0.3) / rel_score),    # Heuristic split of Base (RMSD 30%)
                                    'stability': safe_percent((base_part * 0.2) / rel_score), # Heuristic split of Base (Stability 20%)
                                    'ai': safe_percent(ai_part / rel_score),
                                    'rf': safe_percent(rf_part / rel_score),
                                    'interaction': safe_percent(inter_part / rel_score),
                                }
                            else:
                                score_breakdown = {k: 0 for k in ['affinity', 'rmsd', 'stability', 'ai', 'rf', 'interaction']}
                except Exception as e:
                    logger.warning(f"计算评分维度细分失败: {e}")

                except Exception as e:
                    logger.warning(f"计算评分维度细分失败: {e}")

            # === 新增：适配知识库及 ADMET 数据格式 ===
            # 1. 适配知识库数据 (Flatten structure for template)
            if knowledge:
                # 适配受体信息
                if 'match_info' in knowledge:
                    match_info = knowledge['match_info']
                    if isinstance(match_info, dict):
                        # 映射字段
                        if 'uniprot_id' in match_info and 'uniprot_id' not in knowledge:
                            knowledge['uniprot_id'] = match_info['uniprot_id']
                        if 'protein_name' in match_info and 'pref_name' not in knowledge:
                            knowledge['pref_name'] = match_info['protein_name']
                        if 'organism' in match_info and 'organism' not in knowledge:
                            knowledge['organism'] = match_info['organism']
                
                # 适配配体列表
                if 'ligand_activity' in knowledge:
                     lig_act = knowledge['ligand_activity']
                     if isinstance(lig_act, dict) and 'ligands' in lig_act:
                         # Backend has {chembl_id, max_value, mw, logp}
                         # Template expects {chembl_id, standard_type, standard_value, standard_units}
                         # Only transform if keys are missing
                         adapted_ligands = []
                         for lig in lig_act['ligands']:
                             if isinstance(lig, dict):
                                 # Check if it needs adaptation
                                 if 'standard_value' not in lig:
                                     adapted_ligands.append({
                                         'chembl_id': lig.get('chembl_id'),
                                         'standard_type': 'pChEMBL',  # Assumed type
                                         'standard_value': lig.get('max_value'),
                                         'standard_units': '',
                                     })
                                 else:
                                     adapted_ligands.append(lig)
                         
                         if adapted_ligands:
                             knowledge['top_ligands'] = adapted_ligands

            # 2. 适配 ADMET 数据 (Fallback check)
            admet_data = None
            if isinstance(docking_result, dict):
                admet_data = docking_result.get('admet') or docking_result.get('admet_profile')
            else:
                admet_data = getattr(docking_result, 'admet', None) or getattr(docking_result, 'admet_profile', None)

            # 3. JIT 计算 fallback (如果数据仍缺失)
            if not admet_data and RDKIT_AVAILABLE and docking_result.poses:
                try:
                    best_pose = focus_pose or docking_result.poses[0]
                    jit_mol = None
                    # Try SDF first (more reliable)
                    if hasattr(best_pose, 'sdf_content') and best_pose.sdf_content:
                        jit_mol = Chem.MolFromMolBlock(best_pose.sdf_content)
                    # Fallback to PDBQT
                    elif hasattr(best_pose, 'pdbqt_content') and best_pose.pdbqt_content:
                         jit_mol = Chem.MolFromPDBBlock(best_pose.pdbqt_content)
                    
                    if jit_mol:
                         # Calculate descriptors
                         mw = Descriptors.MolWt(jit_mol)
                         logp = Descriptors.MolLogP(jit_mol)
                         tpsa = Descriptors.TPSA(jit_mol)
                         rb = Descriptors.NumRotatableBonds(jit_mol)
                         hbd = Descriptors.NumHDonors(jit_mol)
                         hba = Descriptors.NumHAcceptors(jit_mol)
                         try:
                             qed_score = round(Descriptors.qed(jit_mol), 2)
                         except:
                             qed_score = 0.5
                         
                         violations = []
                         if mw > 500: violations.append("MW>500")
                         if logp > 5: violations.append("LogP>5")
                         if hbd > 5: violations.append("HBD>5")
                         if hba > 10: violations.append("HBA>10")
                         
                         # 扁平结构兼容包装：转为模板所需的嵌套带.value/.result格式
                         admet_data = {
                             'admet3': {
                                 'physicochemical': {
                                     'MW': {'value': round(mw, 2)},
                                     'LogP': {'value': round(logp, 2)},
                                     'nRot': {'value': rb},
                                     'TPSA': {'value': round(tpsa, 2)},
                                 },
                                 'medicinal_chemistry': {
                                     'Lipinski': {
                                         'result': 'Accepted' if len(violations) <= 1 else 'Rejected',
                                         'violations': violations
                                     },
                                     'QED': {'value': qed_score},
                                     'PAINS': {'result': 'Unknown'}
                                 },
                                 'absorption': {
                                     'Caco-2': {'result': 'Unknown'}
                                 },
                                 'distribution': {
                                     'BBB': {'result': 'Unknown'}
                                 },
                                 'metabolism': {
                                     'CYP3A4': {'result': 'Unknown'}
                                 },
                                 'excretion': {
                                     'T1/2': {'result': 'Unknown'}
                                 },
                                 'toxicity': {
                                     'hERG': {'result': 'Unknown'},
                                     'AMES': {'result': 'Unknown'},
                                     'DILI': {'result': 'Unknown'}
                                 }
                             }
                         }
                         logger.info(f"Report: JIT ADMET calculation successful for task {task_id}")
                except Exception as jit_e:
                    logger.warning(f"Report: JIT ADMET calculation failed: {jit_e}")

            # 如果传入的 level 是 S/A/B/C（新标准），直接使用新标准
            original_level = reliability_level or "B"
            if original_level.upper() in ["S", "A", "B", "C"]:
                reliability_level_display = f"Level {original_level.upper()}"
                reliability_level_raw = original_level.lower()
            else:
                reliability_level_display = reliability_level_map.get(original_level.lower(), "Unknown Coverage" if is_en else "未知可信度")
                reliability_level_raw = original_level.lower().replace("level ", "")

            best_pki = "Not derivable from docking score" if is_en else "不可由对接分数推导"
            best_kd = "Requires experimental assay" if is_en else "需实验测定"

            # Backward-compatible display metadata.  These labels describe
            # within-protocol sampling coverage, not calibrated credibility.
            reliability_level_desc = (
                {
                    "s": {"label": "High Coverage", "color": "#7c3aed", "bg": "#ede9fe",
                          "desc": "High within-protocol sampling convergence; not a calibrated correctness probability."},
                    "a": {"label": "Good Coverage", "color": "#059669", "bg": "#d1fae5",
                          "desc": "Moderate-to-high within-protocol convergence; still governed by evidence gates."},
                    "b": {"label": "Moderate Coverage", "color": "#d97706", "bg": "#fef3c7",
                          "desc": "Moderate within-protocol convergence; requires corroboration before experiments."},
                    "c": {"label": "Insufficient Coverage", "color": "#dc2626", "bg": "#fee2e2",
                          "desc": "Low within-protocol convergence; inspect alternatives or upgrade tier."},
                }
                if is_en else
                {
                    "s": {"label": "高采样覆盖", "color": "#7c3aed", "bg": "#ede9fe",
                          "desc": "协议内部重复覆盖较高；不表示正确构象概率。"},
                    "a": {"label": "中高采样覆盖", "color": "#059669", "bg": "#d1fae5",
                          "desc": "协议内部重复覆盖中高；仍需证据门控。"},
                    "b": {"label": "中等采样覆盖", "color": "#d97706", "bg": "#fef3c7",
                          "desc": "协议内部重复覆盖中等；不支持实验结论。"},
                    "c": {"label": "采样覆盖不足", "color": "#dc2626", "bg": "#fee2e2",
                          "desc": "协议内部重复覆盖不足。"},
                }
            )
            current_level_info = reliability_level_desc.get(reliability_level_raw, reliability_level_desc["b"])

            # System characterisation and its applicability boundary.  The
            # profile says what this instance IS; the route says which methods
            # it justified; the site information level bounds what any accuracy
            # claim from this run can mean.  Computed here rather than trusted
            # from the run so the report is never wrong because the run was.
            system_characterization = None
            try:
                from app.modules.preparation.system_profiling import profile_system as _profile
                _cfg = config if isinstance(config, dict) else {}
                _box = {k: getattr(config, k, None) for k in
                        ("center_x", "center_y", "center_z", "size_x", "size_y", "size_z")}
                _box = {k: v for k, v in _box.items() if v is not None} or None
                _receptor_path = (docking_result.get("receptor_path")
                                  if isinstance(docking_result, dict)
                                  else getattr(docking_result, "receptor_path", None))
                _receptor_path = _receptor_path or (docking_result.get("prepared_receptor_path")
                                                    if isinstance(docking_result, dict) else None)
                _smiles = (docking_result.get("ligand_smiles") if isinstance(docking_result, dict)
                           else getattr(docking_result, "ligand_smiles", None))
                if _receptor_path:
                    _prof = _profile(_receptor_path, ligand_smiles=_smiles, box=_box,
                                     box_source=(_cfg.get("box_source") if isinstance(_cfg, dict)
                                                 else getattr(config, "box_source", None)))
                    system_characterization = _prof
            except Exception as _prof_err:
                system_characterization = {"error": f"{type(_prof_err).__name__}: {_prof_err}"[:200]}

            # Deep analysis dimensions.  These were computed by the analysis
            # layer and previously never reached the report, so the reader saw
            # a thin surface over a deep pipeline.  Each keeps its own scope
            # statement: a vacuum energy drop is not a solution-state strain.
            pose_deep_analysis = None
            try:
                _active_index = next((i for i, pd_row in enumerate(poses_data)
                                      if pd_row and pd_row.get('candidate_id') == active_id), None)
                _best = (poses_data[_active_index] if _active_index is not None
                         else (poses_data[0] if poses_data else None))
                _all_poses = (docking_result.poses if not isinstance(docking_result, dict)
                              and getattr(docking_result, "poses", None)
                              else (docking_result or {}).get("poses", []))
                _best_pose = focus_pose or (_all_poses[0] if _all_poses else None)
                _sdf = getattr(_best_pose, "sdf_content", None) if _best_pose is not None else None
                _receptor_for_deep = (
                    docking_result.get("receptor_path") if isinstance(docking_result, dict)
                    else getattr(docking_result, "receptor_path", None))
                deep: dict = {}
                if _sdf:
                    from app.modules.analysis.ligand_strain import local_strain
                    deep["ligand_strain"] = local_strain(_sdf)
                if _sdf and _receptor_for_deep:
                    try:
                        from app.modules.analysis.energy_decomposition import decompose_energy_by_residue
                        _aff = (docking_result.get("best_affinity") if isinstance(docking_result, dict)
                                else getattr(docking_result, "best_affinity", None)) or 0.0
                        _decomp = decompose_energy_by_residue(
                            str(_receptor_for_deep), _sdf, float(_aff))
                        if _decomp and _decomp.get("residues"):
                            _res = _decomp["residues"]
                            deep["energy_decomposition"] = {
                                "top_contributors": _res[:8],
                                "residue_count": len(_res),
                                "scope": ("per-residue decomposition of the Vina-like score; "
                                          "not a free-energy contribution"),
                            }
                    except Exception as _de_err:  # noqa: BLE001
                        deep["energy_decomposition"] = {"error": f"{type(_de_err).__name__}"[:80]}
                try:
                    from app.modules.analysis.druggability_scorer import assess_druggability
                    _cfgd = config if isinstance(config, dict) else {}
                    _box_tuple = (_cfgd.get("size_x"), _cfgd.get("size_y"), _cfgd.get("size_z"))
                    deep["druggability"] = assess_druggability(
                        box_size=_box_tuple if all(v is not None for v in _box_tuple) else None,
                        interaction_summary=getattr(_best_pose, "interaction_summary", None)
                        if _best_pose is not None else None)
                except Exception as _dr_err:  # noqa: BLE001
                    deep["druggability"] = {"error": f"{type(_dr_err).__name__}"[:80]}
                if deep:
                    pose_deep_analysis = deep
            except Exception as _deep_err:  # noqa: BLE001
                pose_deep_analysis = {"error": f"{type(_deep_err).__name__}: {_deep_err}"[:200]}

            # 构建同一受体与候选身份的原子级可追溯证据
            try:
                _g = (lambda k, d=None: (docking_result.get(k, d) if isinstance(docking_result, dict)
                                         else getattr(docking_result, k, d)))
                _rpm = _g('receptor_preparation_manifest') or {}
                _rd = _g('research_decision') or {}
                _air = _rpm.get('atom_identity_restore') or {}
                _cand_ids = []
                _poses_iter = docking_result.poses if not isinstance(docking_result, dict) else (docking_result.get('poses') or [])
                for _p in _poses_iter:
                    _sm = getattr(_p, 'interaction_summary', None)
                    if isinstance(_sm, str):
                        try:
                            _sm = json.loads(_sm)
                        except Exception:
                            _sm = {}
                    _cid = (_sm or {}).get('research_candidate_id') if isinstance(_sm, dict) else None
                    _cid = _cid or getattr(_p, 'research_candidate_id', None)
                    if _cid:
                        _cand_ids.append(str(_cid))
                _states = []
                for _a in (_rd.get('alternates_by_state') or []):
                    try:
                        _sk = json.loads(_a.get('state_key') or '{}')
                    except Exception:
                        _sk = {}
                    _states.append({
                        'charge': _sk.get('formal_charge'),
                        'protomer': str(_sk.get('protomer_smiles') or '')[:48],
                        'primary': _a.get('primary_candidate_id'),
                        'coverage': ((_a.get('second_score_coverage') or {}).get('status') or 'unrecorded'),
                    })
                _hyp = _rd.get('research_hypotheses_by_state') or {}
                r60_evidence = {
                    'input_sha256': (_rpm.get('receptor_state_selection') or {}).get('input_sha256'),
                    'prepared_pdb': _rpm.get('prepared_pdb'),
                    'atom_identity_restore': _air,
                    'repaired_atoms': _rpm.get('pdbfixer_missing_atom_residues_repaired') or [],
                    'scientific_warnings': _rpm.get('scientific_warnings') or [],
                    'states': _states,
                    'candidate_ids': sorted(set(_cand_ids)),
                    'candidate_count': len(_cand_ids),
                    'hypotheses': _hyp.get('hypotheses') or [],
                    'hypotheses_statement': _hyp.get('cross_state_statement'),
                    'hypotheses_note': _hyp.get('display_note'),
                    'hypotheses_hard_reject': _hyp.get('hard_reject_rule'),
                }
            except Exception as _ev_err:  # noqa: BLE001
                r60_evidence = {'error': f'{type(_ev_err).__name__}: {_ev_err}'[:200]}

            safe_issues = [_sanitize_en_report_text(iss) for iss in (issues or [])] if is_en else (issues or [])
            template_str = self.HTML_TEMPLATE_EN if is_en else self.HTML_TEMPLATE
            template = Template(template_str)
            html_content = template.render(
                r60_evidence=r60_evidence,
                task_id=task_id,
                generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S" if is_en else "%Y年%m月%d日 %H:%M:%S"),
                best_affinity=f"{best_affinity:.2f}",
                best_pki=best_pki,
                best_kd=best_kd,
                num_poses=num_poses,
                docking_mode=docking_mode,
                docking_mode_detail=docking_mode_detail,
                reliability_score=f"{reliability_score:.2f}" if reliability_score else "N/A",
                reliability_level=reliability_level_display,
                reliability_level_raw=reliability_level_raw,
                reliability_level_info=current_level_info,
                evidence_tier_display=evidence_tier_display,
                mutation_ready=mutation_ready,
                evidence_blockers=evidence_blockers,
                evidence_supports=evidence_supports,
                issues=safe_issues,
                config=config,
                poses=poses_data,
                affinities_json=json.dumps(affinities),
                energy_chart_svg=_render_energy_chart_svg(affinities, lang="en" if is_en else "zh"),
                clustering_chart_svg=_render_cluster_chart_svg(clustering_result.clusters, lang="en" if is_en else "zh") if clustering_result else "",
                knowledge=knowledge,
                best_pose_analysis=best_pose_analysis,
                clustering_result=clustering_result,
                cluster_ids_json=json.dumps([c.cluster_id for c in clustering_result.clusters]) if clustering_result else "[]",
                cluster_sizes_json=json.dumps([c.num_poses for c in clustering_result.clusters]) if clustering_result else "[]",
                cluster_affinities_json=json.dumps([c.avg_affinity for c in clustering_result.clusters]) if clustering_result else "[]",
                admet=admet_data,
                experimental_guidance=experimental_guidance,
                crystallization_advice=getattr(docking_result, 'crystallization_advice', None) if not isinstance(docking_result, dict) else docking_result.get('crystallization_advice'),
                score_breakdown=score_breakdown,
                binding_potential=binding_potential,
                stats=stats,
                key_findings=key_findings,
                system_characterization=system_characterization,
                pose_deep_analysis=pose_deep_analysis,
                metal_applicability=(docking_result.get('metal_applicability')
                                     if isinstance(docking_result, dict) else None),
                water_evidence=(docking_result.get('water_evidence')
                                if isinstance(docking_result, dict) else None),
            )
            
            # 如果是为了生成 PDF，进行 CSS 兼容性处理
            if for_pdf:
                # 1. 替换 CSS 变量 (xhtml2pdf 不支持 CSS 变量)
                replacements = {
                    "var(--primary-color)": "#1e40af",
                    "var(--primary-light)": "#eff6ff",
                    "var(--text-main)": "#1f2937",
                    "var(--text-muted)": "#6b7280",
                    "var(--border-color)": "#e5e7eb",
                    "var(--bg-body)": "#ffffff", # PDF 背景设为纯白
                    "var(--success-color)": "#10b981",
                    "var(--warning-color)": "#f59e0b",
                    "var(--danger-color)": "#ef4444",
                }
                for var, color in replacements.items():
                    html_content = html_content.replace(var, color)
                
                # 2. 注入 PDF 专用样式 (去除网页外壳，实现文档化)
                pdf_style_override = """
                <style>
                    body {
                        background-color: #ffffff !important;
                        padding: 0 !important;
                        margin: 0 !important;
                    }
                    .container {
                        max-width: 100% !important;
                        width: 100% !important;
                        margin: 0 !important;
                        padding: 0 !important; /* 彻底移除内边距 */
                        box-shadow: none !important;
                        border-radius: 0 !important;
                        background: none !important;
                    }
                    /* 让卡片更像文档区块 */
                    .metric-card, .knowledge-box {
                        box-shadow: none !important;
                        border: 1px solid #eee !important;
                        background-color: #fcfcfc !important; /* 极淡的灰白，区分内容 */
                    }
                    /* 优化标题显得更正式 */
                    h1 { font-size: 28px !important; margin-bottom: 20px !important; }
                    .header { border-bottom: 3px solid #1e40af !important; margin-bottom: 30px !important; }
                    
                    /* 确保分页正常 */
                    h2, h3 { break-after: avoid; }
                    img, table, .metric-card { break-inside: avoid; }
                </style>
                """
                html_content = html_content.replace("</head>", f"{pdf_style_override}</head>")
                
            # 保存HTML文件
            output_path_obj = Path(output_path)
            output_path_obj.parent.mkdir(parents=True, exist_ok=True)
            with output_path_obj.open("w", encoding="utf-8") as f:
                f.write(html_content)
            
            logger.info(f"HTML 报告已生成: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"生成 HTML 报告失败: {e}", exc_info=True)
















