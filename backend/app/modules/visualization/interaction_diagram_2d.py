# -*- coding: utf-8 -*-
"""
2D 配体-蛋白相互作用图生成模块 (专业 LigPlot 风格)

生成专业的 2D 相互作用图，显示：
- 配体的完整 2D 分子骨架结构
- 周围残基的圆圈（不同颜色表示不同相互作用类型）
- 平滑的曲线连接（贝塞尔曲线）
- 美观的布局和配色

依赖：
- RDKit 用于生成配体 2D 结构
- matplotlib 用于绘制图形
- PIL 用于图像处理
"""

import logging
import io
import base64
import math
from typing import Dict, List, Optional, Any, Tuple

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Draw
    from rdkit.Chem.Draw import rdMolDraw2D
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
    from matplotlib.path import Path
    from matplotlib.lines import Line2D
    import matplotlib.colors as mcolors
    import numpy as np
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    np = None

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

logger = logging.getLogger(__name__)


# 专业配色方案（更柔和的颜色）
INTERACTION_COLORS = {
    'hydrogen_bond': '#4A90D9',      # 蓝色 - 氢键
    'hydrophobic': '#7BC96F',         # 绿色 - 疏水接触
    'pi_pi': '#B87BD9',               # 紫色 - π-π 堆积
    'pi_cation': '#5DADE2',           # 天蓝色 - 阳离子-π
    'salt_bridge': '#E57373',         # 红色 - 盐桥
    'halogen_bond': '#FFB74D',        # 橙色 - 卤素键
    'default': '#BDBDBD',             # 灰色 - 默认
}

# 浅色版本（用于填充）
INTERACTION_COLORS_LIGHT = {
    'hydrogen_bond': '#A8D4FF',
    'hydrophobic': '#C8E6C9',
    'pi_pi': '#E1BEE7',
    'pi_cation': '#B3E5FC',
    'salt_bridge': '#FFCDD2',
    'halogen_bond': '#FFE0B2',
    'default': '#E0E0E0',
}


def generate_2d_interaction_diagram(
    ligand_pdbqt: str,
    interaction_data: Dict[str, Any],
    width: int = 800,
    height: int = 600,
) -> Optional[str]:
    """
    生成 2D 配体-蛋白相互作用图 (专业 LigPlot 风格)
    """
    if not RDKIT_AVAILABLE:
        logger.warning("RDKit 不可用，无法生成 2D 相互作用图")
        return None
    
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("matplotlib 不可用，无法生成 2D 相互作用图")
        return None
    
    try:
        # 1. 从 PDBQT 创建分子对象
        mol = _pdbqt_to_mol(ligand_pdbqt)
        if mol is None:
            logger.error("无法从 PDBQT 创建分子对象")
            return None
        
        num_atoms = mol.GetNumAtoms()
        logger.info(f"成功创建分子对象，原子数: {num_atoms}")
        
        if num_atoms < 3:
            logger.error(f"分子原子数太少: {num_atoms}")
            return None
        
        # 2. 生成 2D 坐标
        AllChem.Compute2DCoords(mol)
        
        # 3. 提取相互作用信息
        residue_interactions = _extract_residue_interactions(interaction_data)
        logger.info(f"提取到 {len(residue_interactions)} 个相互作用残基")
        
        # 4. 绘制专业风格的图
        diagram_img = _draw_professional_diagram(mol, residue_interactions, width, height)
        
        if diagram_img is None:
            return None
        
        # 5. 转换为 Base64
        buf = io.BytesIO()
        diagram_img.save(buf, format='PNG')
        buf.seek(0)
        
        img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        return f"data:image/png;base64,{img_base64}"
        
    except Exception as e:
        logger.error(f"生成 2D 相互作用图失败: {e}", exc_info=True)
        return None


def _draw_professional_diagram(mol, residue_interactions: Dict[str, Dict], 
                                width: int, height: int) -> Optional[Any]:
    """
    绘制专业的 LigPlot 风格 2D 相互作用图
    """
    if not PIL_AVAILABLE:
        return None
    
    try:
        # 1. 准备分子图像
        mol_width = int(width * 0.5)
        mol_height = int(height * 0.5)
        
        try:
            drawer = rdMolDraw2D.MolDraw2DCairo(mol_width, mol_height)
            opts = drawer.drawOptions()
            opts.addStereoAnnotation = True
            opts.addAtomIndices = False
            opts.bondLineWidth = 2.5
            opts.padding = 0.15
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            
            mol_img = Image.open(io.BytesIO(drawer.GetDrawingText()))
        except Exception as e:
            logger.warning(f"MolDraw2DCairo 失败: {e}")
            mol_img = Draw.MolToImage(mol, size=(mol_width, mol_height))
        
        if mol_img is None:
            return None
        
        # 2. 获取分子 2D 坐标
        conf = mol.GetConformer()
        atom_coords = {}
        for i in range(mol.GetNumAtoms()):
            pos = conf.GetAtomPosition(i)
            atom_coords[i] = (pos.x, pos.y)
        
        if not atom_coords:
            return mol_img.convert('RGBA')
        
        # 计算分子坐标边界
        xs, ys = zip(*atom_coords.values())
        mol_min_x, mol_max_x = min(xs), max(xs)
        mol_min_y, mol_max_y = min(ys), max(ys)
        mol_range_x = mol_max_x - mol_min_x or 1
        mol_range_y = mol_max_y - mol_min_y or 1
        
        # 3. 创建画布
        fig, ax = plt.subplots(figsize=(width/100, height/100), dpi=100)
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.axis('off')
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')
        
        # 4. 画布坐标
        mol_left = (width - mol_width) // 2
        mol_bottom = (height - mol_height) // 2
        center_x = width / 2
        center_y = height / 2
        
        # 坐标转换函数
        def mol_to_canvas(mx, my):
            norm_x = (mx - mol_min_x) / mol_range_x
            norm_y = (my - mol_min_y) / mol_range_y
            cx = mol_left + mol_width * 0.1 + norm_x * mol_width * 0.8
            cy = mol_bottom + mol_height * 0.1 + norm_y * mol_height * 0.8
            return cx, cy
        
        # 计算配体原子画布坐标
        atom_canvas_coords = {}
        for idx, (mx, my) in atom_coords.items():
            atom_canvas_coords[idx] = mol_to_canvas(mx, my)
        
        # 5. 计算残基圆圈的均匀分布位置
        num_residues = len(residue_interactions)
        if num_residues == 0:
            # 无残基，只显示分子
            mol_img_rgba = mol_img.convert('RGBA')
            ax.imshow(mol_img_rgba, extent=[mol_left, mol_left + mol_width, 
                      mol_bottom, mol_bottom + mol_height], zorder=1)
            
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight',
                        facecolor='white', dpi=100, pad_inches=0.1)
            plt.close(fig)
            buf.seek(0)
            return Image.open(buf).convert('RGB')
        
        # 计算残基圆圈位置（均匀分布在椭圆上）
        circle_radius = 18
        ellipse_rx = width * 0.42  # 椭圆半长轴
        ellipse_ry = height * 0.42  # 椭圆半短轴
        
        residue_positions = {}
        residue_list = list(residue_interactions.items())
        
        for idx, (res_name, res_info) in enumerate(residue_list):
            # 均匀分布在椭圆上
            angle = 2 * math.pi * idx / num_residues - math.pi / 2
            
            # 基础位置（椭圆上的点）
            base_x = center_x + ellipse_rx * math.cos(angle)
            base_y = center_y + ellipse_ry * math.sin(angle)
            
            residue_positions[res_name] = {
                'x': base_x,
                'y': base_y,
                'angle': angle,
                'info': res_info
            }
        
        # 6. 绘制连接线（贝塞尔曲线）
        for res_name, pos_info in residue_positions.items():
            res_info = pos_info['info']
            interaction_type = res_info.get('type', 'default')
            color = INTERACTION_COLORS.get(interaction_type, INTERACTION_COLORS['default'])
            ligand_atom_idx = res_info.get('ligand_atom_idx')
            
            res_x, res_y = pos_info['x'], pos_info['y']
            
            # 确定连接线终点（配体原子位置）
            if ligand_atom_idx is not None and ligand_atom_idx in atom_canvas_coords:
                target_x, target_y = atom_canvas_coords[ligand_atom_idx]
            else:
                target_x, target_y = center_x, center_y
            
            # 绘制贝塞尔曲线
            _draw_bezier_connection(ax, res_x, res_y, target_x, target_y, 
                                   color, interaction_type, circle_radius)
        
        # 7. 绘制残基圆圈
        for res_name, pos_info in residue_positions.items():
            res_info = pos_info['info']
            interaction_type = res_info.get('type', 'default')
            
            # 使用浅色填充、深色边框
            fill_color = INTERACTION_COLORS_LIGHT.get(interaction_type, INTERACTION_COLORS_LIGHT['default'])
            edge_color = INTERACTION_COLORS.get(interaction_type, INTERACTION_COLORS['default'])
            
            res_x, res_y = pos_info['x'], pos_info['y']
            
            # 绘制圆圈
            circle = Circle(
                (res_x, res_y), circle_radius,
                facecolor=fill_color, edgecolor=edge_color,
                linewidth=2, zorder=5, alpha=0.95
            )
            ax.add_patch(circle)
            
            # 残基标签
            label = _format_residue_label(res_name)
            ax.text(res_x, res_y, label, ha='center', va='center',
                    fontsize=6, fontweight='bold', color='#333333', zorder=6)
        
        # 8. 放置分子图像（最底层）
        mol_img_rgba = mol_img.convert('RGBA')
        ax.imshow(mol_img_rgba, extent=[mol_left, mol_left + mol_width,
                  mol_bottom, mol_bottom + mol_height], zorder=1)
        
        # 9. 添加图例
        _add_legend(ax, residue_interactions, width, height)
        
        # 10. 保存
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight',
                    facecolor='white', dpi=100, pad_inches=0.05)
        plt.close(fig)
        buf.seek(0)
        
        return Image.open(buf).convert('RGB')
        
    except Exception as e:
        logger.error(f"绘制专业图失败: {e}", exc_info=True)
        return None


def _draw_bezier_connection(ax, start_x, start_y, end_x, end_y, 
                            color, interaction_type, circle_radius):
    """
    绘制贝塞尔曲线连接
    """
    # 计算方向
    dx = end_x - start_x
    dy = end_y - start_y
    dist = math.sqrt(dx*dx + dy*dy)
    if dist < 1:
        return
    
    # 从圆圈边缘开始
    start_offset = circle_radius + 2
    actual_start_x = start_x + (dx / dist) * start_offset
    actual_start_y = start_y + (dy / dist) * start_offset
    
    # 计算控制点（使曲线弯曲）
    mid_x = (actual_start_x + end_x) / 2
    mid_y = (actual_start_y + end_y) / 2
    
    # 垂直于连线方向的偏移
    perp_x = -dy / dist
    perp_y = dx / dist
    
    # 曲线弯曲程度
    curve_offset = dist * 0.15
    
    ctrl_x = mid_x + perp_x * curve_offset
    ctrl_y = mid_y + perp_y * curve_offset
    
    # 创建贝塞尔曲线路径
    verts = [
        (actual_start_x, actual_start_y),  # 起点
        (ctrl_x, ctrl_y),                   # 控制点
        (end_x, end_y),                     # 终点
    ]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3]
    path = Path(verts, codes)
    
    # 线型
    if interaction_type == 'hydrogen_bond':
        linestyle = '-'
        linewidth = 2.5
    else:
        linestyle = '--'
        linewidth = 2.0
    
    # 使用 PathPatch 绘制
    from matplotlib.patches import PathPatch
    patch = PathPatch(path, facecolor='none', edgecolor=color,
                      linewidth=linewidth, linestyle=linestyle,
                      zorder=3, alpha=0.8)
    ax.add_patch(patch)


def _format_residue_label(res_name: str) -> str:
    """格式化残基标签"""
    import re
    # 移除链标识符 "A:"
    clean = res_name.replace(':', '').strip()
    if clean.startswith('A'):
        clean = clean[1:]
    
    # 分离残基名和编号
    match = re.match(r'([A-Za-z]+)(\d+)', clean)
    if match:
        return f"{match.group(1)}\n{match.group(2)}"
    return clean


def _add_legend(ax, residue_interactions: Dict, width: int, height: int):
    """添加图例"""
    types_present = set()
    for res_info in residue_interactions.values():
        types_present.add(res_info.get('type', 'default'))
    
    if not types_present:
        return
    
    legend_elements = []
    type_labels = {
        'hydrogen_bond': 'H-bond',
        'hydrophobic': 'Hydrophobic',
        'pi_pi': 'π-π',
        'pi_cation': 'π-Cation',
        'salt_bridge': 'Salt Bridge',
        'halogen_bond': 'Halogen',
    }
    
    for int_type in ['hydrogen_bond', 'hydrophobic', 'pi_pi', 'salt_bridge']:
        if int_type in types_present:
            color = INTERACTION_COLORS.get(int_type)
            fill_color = INTERACTION_COLORS_LIGHT.get(int_type)
            label = type_labels.get(int_type, int_type)
            legend_elements.append(
                plt.Line2D([0], [0], marker='o', color='w',
                           markerfacecolor=fill_color, markeredgecolor=color,
                           markersize=10, label=label, markeredgewidth=2)
            )
    
    if legend_elements:
        ax.legend(handles=legend_elements, loc='upper right', fontsize=8,
                  framealpha=0.95, edgecolor='#CCCCCC', fancybox=True,
                  borderpad=0.8)


def _pdbqt_to_mol(pdbqt_content: str) -> Optional[Any]:
    """从 PDBQT 内容创建 RDKit 分子对象"""
    if not RDKIT_AVAILABLE:
        return None
    
    try:
        pdb_lines = []
        atom_count = 0
        
        for line in pdbqt_content.strip().split('\n'):
            if line.startswith(('ATOM', 'HETATM')):
                atom_count += 1
                
                try:
                    atom_name = line[12:16].strip()
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip())
                    z = float(line[46:54].strip())
                except (ValueError, IndexError):
                    continue
                
                elem = _extract_element(atom_name, line)
                pdb_line = f"HETATM{atom_count:5d} {atom_name:4s} LIG A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}"
                pdb_lines.append(pdb_line)
            
            elif line.strip() == 'ENDMDL':
                break
        
        if not pdb_lines:
            return None
        
        pdb_lines.append('END')
        pdb_content = '\n'.join(pdb_lines)
        
        logger.info(f"解析 PDBQT: 找到 {atom_count} 个原子")
        
        mol = Chem.MolFromPDBBlock(pdb_content, removeHs=False, sanitize=False)
        
        if mol is not None:
            try:
                Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_FINDRADICALS |
                                                  Chem.SanitizeFlags.SANITIZE_KEKULIZE |
                                                  Chem.SanitizeFlags.SANITIZE_SETAROMATICITY)
            except:
                pass
            logger.info(f"成功创建分子对象，原子数: {mol.GetNumAtoms()}")
        
        return mol
        
    except Exception as e:
        logger.warning(f"PDBQT 转换失败: {e}")
        return None


def _extract_element(atom_name: str, line: str) -> str:
    """提取元素符号"""
    atom_name = atom_name.strip()
    
    if len(line) > 77:
        pdbqt_type = line[77:79].strip()
        if pdbqt_type and pdbqt_type[0] in 'CNOSPFHIBK':
            return pdbqt_type[0]
    
    atom_upper = atom_name.upper()
    if atom_upper.startswith('CL'): return 'Cl'
    if atom_upper.startswith('BR'): return 'Br'
    if atom_upper.startswith('FE'): return 'Fe'
    if atom_upper.startswith('ZN'): return 'Zn'
    
    if atom_name and atom_name[0].upper() in 'CNOSPFHIBK':
        return atom_name[0].upper()
    
    return 'C'


def _extract_residue_interactions(interaction_data: Dict[str, Any]) -> Dict[str, Dict]:
    """从相互作用数据中提取残基信息"""
    residue_info = {}
    
    if not interaction_data:
        return residue_info
    
    def parse_atom_idx(atom_str: str) -> Optional[int]:
        if not atom_str:
            return None
        import re
        match = re.search(r'\d+', atom_str)
        return int(match.group()) if match else None
    
    # 氢键
    for hb in interaction_data.get('hydrogen_bonds', []):
        res = hb.get('residue', hb.get('receptor_residue', ''))
        if res and res not in residue_info:
            residue_info[res] = {
                'type': 'hydrogen_bond',
                'ligand_atom_idx': parse_atom_idx(hb.get('ligand_atom', '')),
                'distance': hb.get('distance', 0)
            }
    
    # 疏水接触
    for hp in interaction_data.get('hydrophobic_contacts', []):
        res = hp.get('residue', hp.get('receptor_residue', ''))
        if res and res not in residue_info:
            residue_info[res] = {
                'type': 'hydrophobic',
                'ligand_atom_idx': parse_atom_idx(hp.get('ligand_atom', '')),
                'distance': hp.get('distance', 0)
            }
    
    # π-π 堆积
    for pp in interaction_data.get('pi_pi_stacking', []):
        res = pp.get('residue', pp.get('receptor_residue', ''))
        if res and res not in residue_info:
            residue_info[res] = {
                'type': 'pi_pi',
                'ligand_atom_idx': parse_atom_idx(pp.get('ligand_atom', '')),
                'distance': pp.get('distance', 0)
            }
    
    # 盐桥
    for sb in interaction_data.get('salt_bridges', []):
        res = sb.get('residue', sb.get('receptor_residue', ''))
        if res and res not in residue_info:
            residue_info[res] = {
                'type': 'salt_bridge',
                'ligand_atom_idx': parse_atom_idx(sb.get('ligand_atom', '')),
                'distance': sb.get('distance', 0)
            }
    
    return residue_info
