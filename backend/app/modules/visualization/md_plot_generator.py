# -*- coding: utf-8 -*-
"""
MD 模拟专用可视化生成器
"""
import logging
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
    sns.set_theme(style="whitegrid")
except ImportError:
    SEABORN_AVAILABLE = False

logger = logging.getLogger(__name__)

class MDPlotGenerator:
    """MD 分析图表生成器"""
    
    FIGURE_DPI = 100
    
    def generate_pocket_evolution_plot(self, time_data: list, value_data: list, metric_name: str) -> bytes:
        """生成口袋动态变化曲线"""
        fig, ax = plt.subplots(figsize=(8, 5), dpi=self.FIGURE_DPI)
        
        ax.plot(time_data, value_data, label=metric_name, color="#4f46e5", linewidth=1.5)
        
        # 移动平均 (Rolling Mean)
        if len(value_data) > 20:
            try:
                window = int(len(value_data) * 0.1)
                if window > 1:
                    moving_avg = np.convolve(value_data, np.ones(window)/window, mode='valid')
                    # Adjust time axis for valid part
                    offset = (window - 1) // 2
                    ax.plot(time_data[offset:len(moving_avg)+offset], moving_avg, 
                            color="#fbbf24", linewidth=2, linestyle='--', label="Running Avg")
            except:
                pass
                
        ax.set_title(f"Dynamic Pocket Evolution ({metric_name})", fontsize=14)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel(metric_name)
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)
        
        return self._fig_to_png(fig)
        
    def generate_dccm_heatmap(self, dccm_matrix: list, res_names: list = None) -> bytes:
        """生成互相关矩阵 (DCCM) 热力图"""
        matrix = np.array(dccm_matrix)
        
        fig, ax = plt.subplots(figsize=(8, 7), dpi=self.FIGURE_DPI)
        
        cmap = "coolwarm" # Blue (-1) to Red (+1), White (0)
        
        if SEABORN_AVAILABLE:
            sns.heatmap(
                matrix, 
                cmap=cmap, 
                center=0, 
                vmin=-1, 
                vmax=1,
                square=True,
                xticklabels=False, # Too many residues usually
                yticklabels=False,
                cbar_kws={"label": "Correlation Coefficient"},
                ax=ax
            )
        else:
            im = ax.imshow(matrix, cmap=cmap, vmin=-1, vmax=1, origin='lower')
            plt.colorbar(im, ax=ax, label="Correlation Coefficient")
            
        ax.set_title("Residue Dynamic Cross-Correlation (DCCM)", fontsize=14)
        ax.set_xlabel("Residue Index")
        ax.set_ylabel("Residue Index")
        
        return self._fig_to_png(fig)

    def _fig_to_png(self, fig) -> bytes:
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight')
        plt.close(fig)
        return buf.getvalue()
