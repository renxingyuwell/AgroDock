# -*- coding: utf-8 -*-
"""
构象聚类分析模块

实现对接构象的聚类分析，识别主要结合模式。
"""

import logging
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import numpy as np

try:
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.metrics import pairwise_distances
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

logger = logging.getLogger(__name__)

if not SKLEARN_AVAILABLE:
    logger.warning("scikit-learn 未安装，构象聚类功能将不可用")

logger = logging.getLogger(__name__)


@dataclass
class ClusterInfo:
    """聚类信息"""
    cluster_id: int
    num_poses: int  # 该聚类中的构象数量
    representative_pose_idx: int  # 代表性构象索引（通常是能量最低的）
    avg_affinity: float  # 平均结合亲和力
    min_affinity: float  # 最低结合亲和力
    max_affinity: float  # 最高结合亲和力
    avg_rmsd: float  # 平均RMSD（相对于代表性构象）
    poses_indices: List[int]  # 属于该聚类的构象索引列表


@dataclass
class ClusteringResult:
    """聚类分析结果"""
    clusters: List[ClusterInfo]
    num_clusters: int
    method: str  # 使用的聚类方法
    total_poses: int
    unclustered_poses: List[int]  # 未聚类的构象索引（DBSCAN可能产生噪声点）


class ConformationClustering:
    """构象聚类分析器"""
    
    @staticmethod
    def _extract_coordinates(poses: List[Any]) -> Optional[np.ndarray]:
        """
        从对接构象中提取原子坐标
        
        Args:
            poses: 对接构象列表（需要包含pdbqt_content或sdf_content）
            
        Returns:
            坐标数组 (n_poses, n_atoms, 3) 或 None
        """
        if not poses:
            return None
        
        try:
            from rdkit import Chem
            from rdkit.Geometry import Point3D
            
            all_coords = []
            
            for pose in poses:
                # 尝试从SDF内容解析
                mol = None
                if hasattr(pose, 'sdf_content') and pose.sdf_content:
                    try:
                        from io import StringIO
                        suppl = Chem.SDMolSupplier()
                        suppl.SetData(pose.sdf_content)
                        mol = next(suppl, None)
                    except:
                        pass
                
                # 如果SDF失败，尝试从PDBQT解析
                if mol is None and hasattr(pose, 'pdbqt_content') and pose.pdbqt_content:
                    try:
                        # 简单的PDBQT解析（提取坐标）
                        lines = pose.pdbqt_content.split('\n')
                        coords = []
                        for line in lines:
                            if line.startswith('ATOM') or line.startswith('HETATM'):
                                try:
                                    x = float(line[30:38].strip())
                                    y = float(line[38:46].strip())
                                    z = float(line[46:54].strip())
                                    coords.append([x, y, z])
                                except:
                                    continue
                        
                        if coords:
                            all_coords.append(np.array(coords))
                            continue
                    except:
                        pass
                
                # 如果从PDBQT提取成功，继续下一个
                if len(all_coords) > 0 and len(all_coords[-1]) > 0:
                    continue
                
                # 如果都失败，尝试从RDKit分子对象提取
                if mol is None:
                    continue
                
                if mol.GetNumConformers() == 0:
                    continue
                
                conf = mol.GetConformer(0)
                coords = []
                for i in range(mol.GetNumAtoms()):
                    pos = conf.GetAtomPosition(i)
                    coords.append([pos.x, pos.y, pos.z])
                
                if coords:
                    all_coords.append(np.array(coords))
            
            if not all_coords:
                return None
            
            # 对齐所有构象的原子数量（取最小数量，或使用插值）
            min_atoms = min(len(c) for c in all_coords)
            if min_atoms == 0:
                return None
            
            # 统一原子数量（取前min_atoms个原子）
            aligned_coords = np.array([c[:min_atoms] for c in all_coords])
            
            return aligned_coords
            
        except Exception as e:
            logger.warning(f"提取构象坐标失败: {e}")
            return None
    
    @staticmethod
    def _calculate_rmsd_matrix(coords: np.ndarray) -> np.ndarray:
        """
        计算构象之间的RMSD矩阵
        
        Args:
            coords: 坐标数组 (n_poses, n_atoms, 3)
            
        Returns:
            RMSD矩阵 (n_poses, n_poses)
        """
        n_poses = coords.shape[0]
        rmsd_matrix = np.zeros((n_poses, n_poses))
        
        for i in range(n_poses):
            for j in range(i + 1, n_poses):
                # 计算RMSD（不考虑旋转和平移对齐，简化版）
                diff = coords[i] - coords[j]
                rmsd = np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))
                rmsd_matrix[i, j] = rmsd
                rmsd_matrix[j, i] = rmsd
        
        return rmsd_matrix
    
    @staticmethod
    def cluster_kmeans(
        poses: List[Any],
        n_clusters: Optional[int] = None,
        max_clusters: int = 10,
    ) -> Optional[ClusteringResult]:
        """
        使用K-means进行构象聚类
        
        Args:
            poses: 对接构象列表
            n_clusters: 聚类数量（如果为None，自动选择）
            max_clusters: 最大聚类数量
            
        Returns:
            ClusteringResult 或 None
        """
        if not SKLEARN_AVAILABLE:
            logger.warning("scikit-learn 未安装，无法进行K-means聚类")
            return None
        
        if len(poses) < 2:
            return None
        
        # 提取坐标
        coords = ConformationClustering._extract_coordinates(poses)
        if coords is None:
            logger.warning("无法提取构象坐标，跳过聚类")
            return None
        
        # 将坐标展平为特征向量
        n_poses, n_atoms, n_dims = coords.shape
        
        # 确保有足够的样本进行聚类
        if n_poses < 2:
            logger.debug(f"构象数量 ({n_poses}) 不足以进行 K-means 聚类（需要至少 2 个）")
            return None
        
        features = coords.reshape(n_poses, -1)
        
        # 自动选择聚类数量（使用肘部法则的简化版）
        if n_clusters is None:
            n_clusters = min(max(2, n_poses // 3), max_clusters)
        
        # 确保聚类数量不超过样本数量（使用实际提取的坐标数量）
        n_clusters = min(n_clusters, n_poses)
        
        # 如果聚类数量小于2，无法进行聚类
        if n_clusters < 2:
            logger.debug(f"构象数量 ({n_poses}) 不足以进行 K-means 聚类（需要至少 2 个）")
            return None
        
        try:
            # 执行K-means聚类
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(features)
            
            # 构建聚类信息
            clusters = []
            for cluster_id in range(n_clusters):
                cluster_indices = [i for i, label in enumerate(labels) if label == cluster_id]
                
                if not cluster_indices:
                    continue
                
                # 找到代表性构象（能量最低的）
                cluster_affinities = [poses[i].affinity for i in cluster_indices]
                best_idx_in_cluster = cluster_indices[np.argmin(cluster_affinities)]
                representative_idx = best_idx_in_cluster
                
                # 计算统计信息
                avg_affinity = np.mean(cluster_affinities)
                min_affinity = np.min(cluster_affinities)
                max_affinity = np.max(cluster_affinities)
                
                # 计算平均RMSD（相对于代表性构象）
                if len(cluster_indices) > 1:
                    rmsd_matrix = ConformationClustering._calculate_rmsd_matrix(
                        coords[cluster_indices]
                    )
                    # 找到代表性构象在cluster_indices中的位置
                    rep_idx_in_cluster = cluster_indices.index(representative_idx)
                    avg_rmsd = np.mean(rmsd_matrix[rep_idx_in_cluster])
                else:
                    avg_rmsd = 0.0
                
                clusters.append(
                    ClusterInfo(
                        cluster_id=cluster_id,
                        num_poses=len(cluster_indices),
                        representative_pose_idx=representative_idx,
                        avg_affinity=avg_affinity,
                        min_affinity=min_affinity,
                        max_affinity=max_affinity,
                        avg_rmsd=avg_rmsd,
                        poses_indices=cluster_indices,
                    )
                )
            
            return ClusteringResult(
                clusters=clusters,
                num_clusters=len(clusters),
                method="K-means",
                total_poses=len(poses),
                unclustered_poses=[],
            )
            
        except Exception as e:
            logger.error(f"K-means聚类失败: {e}", exc_info=True)
            return None
    
    @staticmethod
    def cluster_dbscan(
        poses: List[Any],
        eps: float = 2.0,  # RMSD阈值（Å）
        min_samples: int = 2,
    ) -> Optional[ClusteringResult]:
        """
        使用DBSCAN进行构象聚类
        
        Args:
            poses: 对接构象列表
            eps: 邻域半径（RMSD阈值，单位：Å）
            min_samples: 形成聚类所需的最小样本数
            
        Returns:
            ClusteringResult 或 None
        """
        if not SKLEARN_AVAILABLE:
            logger.warning("scikit-learn 未安装，无法进行DBSCAN聚类")
            return None
        
        if len(poses) < 2:
            return None
        
        # 提取坐标
        coords = ConformationClustering._extract_coordinates(poses)
        if coords is None:
            logger.warning("无法提取构象坐标，跳过聚类")
            return None
        
        # 计算RMSD矩阵
        rmsd_matrix = ConformationClustering._calculate_rmsd_matrix(coords)
        
        try:
            # 执行DBSCAN聚类
            dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
            labels = dbscan.fit_predict(rmsd_matrix)
            
            # 分离聚类和噪声点
            unique_labels = set(labels)
            if -1 in unique_labels:
                unique_labels.remove(-1)  # 噪声点标签
            
            clusters = []
            unclustered = []
            
            for cluster_id in unique_labels:
                cluster_indices = [i for i, label in enumerate(labels) if label == cluster_id]
                
                if not cluster_indices:
                    continue
                
                # 找到代表性构象（能量最低的）
                cluster_affinities = [poses[i].affinity for i in cluster_indices]
                best_idx_in_cluster = cluster_indices[np.argmin(cluster_affinities)]
                representative_idx = best_idx_in_cluster
                
                # 计算统计信息
                avg_affinity = np.mean(cluster_affinities)
                min_affinity = np.min(cluster_affinities)
                max_affinity = np.max(cluster_affinities)
                
                # 计算平均RMSD
                if len(cluster_indices) > 1:
                    cluster_rmsd_matrix = rmsd_matrix[np.ix_(cluster_indices, cluster_indices)]
                    rep_idx_in_cluster = cluster_indices.index(representative_idx)
                    avg_rmsd = np.mean(cluster_rmsd_matrix[rep_idx_in_cluster])
                else:
                    avg_rmsd = 0.0
                
                clusters.append(
                    ClusterInfo(
                        cluster_id=cluster_id,
                        num_poses=len(cluster_indices),
                        representative_pose_idx=representative_idx,
                        avg_affinity=avg_affinity,
                        min_affinity=min_affinity,
                        max_affinity=max_affinity,
                        avg_rmsd=avg_rmsd,
                        poses_indices=cluster_indices,
                    )
                )
            
            # 收集噪声点
            unclustered = [i for i, label in enumerate(labels) if label == -1]
            
            return ClusteringResult(
                clusters=clusters,
                num_clusters=len(clusters),
                method="DBSCAN",
                total_poses=len(poses),
                unclustered_poses=unclustered,
            )
            
        except Exception as e:
            logger.error(f"DBSCAN聚类失败: {e}", exc_info=True)
            return None





















