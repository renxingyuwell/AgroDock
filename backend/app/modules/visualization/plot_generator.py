import logging
import io
import base64
from typing import Dict, Any, List
import numpy as np

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use('Agg') # Ensure headless mode
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    logger.warning("Matplotlib/Seaborn not found. Plotting disabled.")
    PLOTTING_AVAILABLE = False

class PlotGenerator:
    """
    Generates static visualizations for molecular docking analysis.
    """
    
    @staticmethod
    def _apply_premium_style():
        """Apply global aesthetic settings for plots."""
        sns.set_theme(style="white", font_scale=0.9)
        plt.rcParams.update({
            'font.family': ['sans-serif'],
            'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans', 'Arial'],
            'font.weight': 'medium',
            'axes.labelweight': 'bold',
            'axes.titleweight': 'heavy',
            'axes.titlesize': 14,
            'axes.titlepad': 20,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.grid': False,
            'figure.dpi': 200,
            'savefig.facecolor': 'white',
            'savefig.transparent': True,
            'axes.unicode_minus': False # Fix for negative signs
        })

    @staticmethod
    def generate_interaction_heatmap(interaction_data: Dict[str, Any]) -> bytes:
        """
        Generates a heatmap of interactions per residue with a premium look.
        """
        if not PLOTTING_AVAILABLE:
            return b""
            
        try:
            PlotGenerator._apply_premium_style()
            
            # 1. Parse Data
            types = ['hydrogen_bonds', 'hydrophobic_contacts', 'salt_bridges', 'pi_stacking', 'halogen_bonds', 'water_bridges', 'metal_complexes']
            type_labels = ['H-Bond', 'Hydrophobic', 'Salt Bridge', 'Pi-Stacking', 'Halogen', 'Water Bridge', 'Metal']
            
            residue_scores: Dict[str, Dict[str, int]] = {}
            all_residues = set()
            
            for t_idx, t_key in enumerate(types):
                interactions = interaction_data.get(t_key, [])
                for inter in interactions:
                    res = inter.get('receptor_residue') or inter.get('residue')
                    if not res: continue
                    
                    all_residues.add(res)
                    if res not in residue_scores:
                        residue_scores[res] = {k: 0 for k in type_labels}
                    
                    if type_labels[t_idx] in residue_scores[res]:
                        residue_scores[res][type_labels[t_idx]] += 1

            if not all_residues:
                 return PlotGenerator._create_empty_plot("No interactions detected")

            def parse_res_num(r):
                try:
                    return int(''.join(filter(str.isdigit, r)))
                except:
                    return 0 # Default for non-numbered
            
            sorted_residues = sorted(list(all_residues), key=parse_res_num)
            
            matrix_data = []
            for t_label in type_labels:
                row = [residue_scores[res][t_label] for res in sorted_residues]
                matrix_data.append(row)
            
            matrix_np = np.array(matrix_data)
            
            # Filter out empty rows to keep it compact
            row_sums = matrix_np.sum(axis=1)
            active_indices = [i for i, val in enumerate(row_sums) if val > 0]
            if active_indices:
                matrix_np = matrix_np[active_indices]
                display_labels = [type_labels[i] for i in active_indices]
            else:
                display_labels = type_labels

            # 2. Plotting
            fig, ax = plt.subplots(figsize=(max(7, len(sorted_residues)*0.4), 4))
            
            sns.heatmap(matrix_np, 
                        xticklabels=sorted_residues, 
                        yticklabels=display_labels,
                        cmap=sns.color_palette("mako", as_cmap=True), # Professional deep palette
                        annot=True, 
                        fmt='g',
                        linewidths=1.5,
                        linecolor='white',
                        cbar_kws={'label': 'Interaction Count', 'shrink': 0.8},
                        square=True,
                        ax=ax)

            plt.title('相互作用热图 (Residue Heatmap)', fontfamily='sans-serif')
            plt.xlabel('氨基酸残基 (Receptor Residues)', fontsize=10, fontweight='bold', labelpad=10)
            plt.ylabel('交互类型 (Inter Type)', fontsize=10, fontweight='bold')
            plt.xticks(rotation=45, ha='right', fontsize=9)
            plt.yticks(rotation=0, fontsize=9)
            
            # 3. Output
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=200, bbox_inches='tight', transparent=True)
            plt.close()
            return buf.getvalue()
            
        except Exception as e:
            logger.error(f"Heatmap generation failed: {e}", exc_info=True)
            return PlotGenerator._create_empty_plot(f"Error: {str(e)}")

    @staticmethod
    def generate_interaction_counts(interaction_data: Dict[str, Any]) -> bytes:
        """
        Generates a summary bar chart with refined aesthetics.
        """
        if not PLOTTING_AVAILABLE:
            return b""

        try:
            PlotGenerator._apply_premium_style()
            
            # Data Mapping
            mapping = {
                '氢键 (H-Bonds)': interaction_data.get('num_hbonds', 0),
                '疏水 (Hydroph)': interaction_data.get('num_hydrophobic', 0),
                '盐桥 (Salt)': interaction_data.get('num_salt_bridges', 0),
                'π-π 堆积 (Pi)': interaction_data.get('num_pi_pi', 0),
                '卤键 (Halogen)': interaction_data.get('num_halogen_bonds', 0),
                '水桥 (Water)': interaction_data.get('num_water_bridges', 0)
            }
            
            labels = list(mapping.keys())
            values = list(mapping.values())
            
            # Modern UI matched colors
            colors = ['#3b82f6', '#f59e0b', '#f43f5e', '#a855f7', '#06b6d4', '#4f46e5']

            fig, ax = plt.subplots(figsize=(8, 4.5))
            bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor='none', zorder=3)
            
            # Add subtle grid lines behind bars
            ax.grid(axis='y', color='#f1f5f9', linestyle='-', linewidth=1, zorder=0)
            
            plt.title('统计分布 (Interaction Distribution)')
            plt.ylabel('发生次数 (Count)', fontsize=10, fontweight='bold')
            
            # Remove spines for clean look
            for spine in ax.spines.values():
                spine.set_visible(False)
            
            # Value labels on top
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                            f'{int(height)}',
                            ha='center', va='bottom', fontsize=11, fontweight='black', color=bar.get_facecolor())

            plt.tight_layout()
            
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=200, bbox_inches='tight', transparent=True)
            plt.close()
            return buf.getvalue()

        except Exception as e:
             logger.error(f"Bar chart generation failed: {e}")
             return PlotGenerator._create_empty_plot(f"Error: {e}")

    @staticmethod
    def _create_empty_plot(msg: str) -> bytes:
        """Helper to create an image with error message"""
        if not PLOTTING_AVAILABLE:
            return b""
        plt.figure(figsize=(6, 2))
        plt.text(0.5, 0.5, msg, ha='center', va='center', color='#94a3b8', fontweight='bold')
        plt.axis('off')
        buf = io.BytesIO()
        plt.savefig(buf, format='png', transparent=True)
        plt.close()
        return buf.getvalue()
