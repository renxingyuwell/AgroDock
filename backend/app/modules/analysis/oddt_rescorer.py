# -*- coding: utf-8 -*-
"""
ODDT RF-Score 重打分模块

使用 ODDT (Open Drug Discovery Toolkit) 的 RF-Score 机器学习模型
对蛋白质-配体对接构象进行重打分，提供更准确的结合亲和力预测。

RF-Score 版本说明:
- RF-Score v1: 使用原子类型对计数作为描述符
- RF-Score v2: 增加原子距离信息
- RF-Score v3: 综合多种描述符
- RF-Score-VS: 针对虚拟筛选优化的版本

输出说明:
- 预测值为 pKd/pKi 单位，值越高表示结合越强
- 典型范围: 2-12 (对应 Kd = 10mM - 1pM)
"""

import gzip
import hashlib
import logging
import pickle
import tempfile
import threading
import os
from typing import List, Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

# 检测 ODDT 是否可用
try:
    import oddt
    from oddt import toolkit
    from oddt.scoring import functions as scoring_functions
    ODDT_AVAILABLE = True
    logger.info("ODDT 库加载成功")
except ImportError as e:
    ODDT_AVAILABLE = False
    logger.warning(f"ODDT 库不可用: {e}")



_RFSCORE_MODEL_CACHE: Dict[tuple, Any] = {}
_RFSCORE_MODEL_LOCK = threading.Lock()


def _rfscore_model_path(version: int) -> str:
    oddt_path = os.path.dirname(oddt.__file__)
    return os.path.join(oddt_path, 'scoring', 'functions', 'RFScore',
                        f'RFScore_v{version}_pdbbind2016.pickle')


def _load_rfscore_model(version: int):
    """Load once per (OODT build, weight file hash); return fitted model.

    The caller still creates a fresh RFScore wrapper and binds its receptor,
    but no longer unpickles the forest for every pose/batch.
    """
    path = _rfscore_model_path(version)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path, 'rb') as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    key = (getattr(oddt, '__version__', 'unknown'), version, digest)
    with _RFSCORE_MODEL_LOCK:
        cached = _RFSCORE_MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        with gzip.open(path, 'rb') as fh:
            loaded = pickle.load(fh)
        model = loaded.model if hasattr(loaded, 'model') else (
            loaded.get('model') if isinstance(loaded, dict) else loaded)
        from sklearn.utils.validation import check_is_fitted
        check_is_fitted(model)
        _RFSCORE_MODEL_CACHE[key] = model
        logger.info("[ODDT] RF-Score v%s 模型加载一次 (sha256=%s)", version, digest[:12])
        return model

class ODDTRescorer:
    """
    ODDT RF-Score 重打分器
    
    使用多种 RF-Score 模型对对接构象进行机器学习重打分，
    提供比传统打分函数更准确的结合亲和力预测。
    """
    
    # RF-Score 模型版本
    AVAILABLE_MODELS = ['rfscore_v1', 'rfscore_v2', 'rfscore_v3']
    
    @staticmethod
    def is_available() -> bool:
        """检查 ODDT 是否可用"""
        return ODDT_AVAILABLE
    
    @staticmethod
    def rescore_single_pose(
        receptor_pdb_path: str,
        pose_sdf_content: str,
        models: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        对单个对接构象进行 RF-Score 重打分
        
        Args:
            receptor_pdb_path: 受体 PDB 文件路径
            pose_sdf_content: 构象的 SDF 格式内容
            models: 要使用的 RF-Score 模型列表，默认使用所有版本
            
        Returns:
            包含各模型打分结果的字典:
            {
                "success": True/False,
                "rf_score_v1": 7.5,
                "rf_score_v2": 7.2,
                "rf_score_v3": 7.8,
                "rf_score_avg": 7.5,  # 平均分
                "error": None  # 错误信息（如有）
            }
        """
        if not ODDT_AVAILABLE:
            return {
                "success": False,
                "error": "ODDT 库不可用",
                "rf_score_v1": None,
                "rf_score_v2": None,
                "rf_score_v3": None,
                "rf_score_avg": None
            }
        
        if models is None:
            models = ODDTRescorer.AVAILABLE_MODELS
        
        result = {
            "success": False,
            "rf_score_v1": None,
            "rf_score_v2": None,
            "rf_score_v3": None,
            "rf_score_avg": None,
            "error": None
        }
        
        temp_sdf_path = None
        
        try:
            # 1. 加载受体
            logger.debug(f"加载受体: {receptor_pdb_path}")
            receptor = next(oddt.toolkit.readfile('pdb', receptor_pdb_path))
            receptor.protein = True
            
            # 2. 将 SDF 内容写入临时文件
            temp_sdf = tempfile.NamedTemporaryFile(
                mode='w', suffix='.sdf', delete=False, encoding='utf-8'
            )
            temp_sdf_path = temp_sdf.name
            temp_sdf.write(pose_sdf_content)
            temp_sdf.close()
            
            # 3. 加载配体
            ligand = next(oddt.toolkit.readfile('sdf', temp_sdf_path))
            
            # 4. 对每个模型进行打分
            scores = []
            for model_name in models:
                try:
                    # 获取打分函数
                    sf = None
                    if model_name.startswith('rfscore_v'):
                        try:
                            version = int(model_name.split('_v')[1])
                            from oddt.scoring.functions import RFScore
                            sf = RFScore.rfscore(version=version)
                            sf.model = _load_rfscore_model(version)
                        except Exception as e:
                            logger.warning(f"加载 RF-Score {model_name} 失败: {e}")
                            continue
                            
                    if sf is None:
                        logger.warning(f"无法加载模型: {model_name}")
                        continue
                    
                    # 设置受体
                    sf.set_protein(receptor)
                    
                    # 计算分数
                    score = sf.predict([ligand])[0]
                    
                    # 存储结果
                    key = model_name.replace('rfscore_', 'rf_score_')
                    result[key] = round(float(score), 3)
                    scores.append(score)
                    
                    logger.debug(f"{model_name}: {score:.3f}")
                    
                except Exception as e:
                    logger.warning(f"模型 {model_name} 打分失败: {e}")
                    continue
            
            # 5. 计算平均分
            if scores:
                result["rf_score_avg"] = round(sum(scores) / len(scores), 3)
                result["success"] = True
            else:
                result["error"] = "所有模型打分均失败"
            
        except StopIteration:
            result["error"] = "无法解析分子文件"
            logger.error("ODDT 无法解析受体或配体文件")
        except Exception as e:
            result["error"] = str(e)
            logger.error(f"ODDT 重打分失败: {e}", exc_info=True)
        finally:
            # 清理临时文件
            if temp_sdf_path and os.path.exists(temp_sdf_path):
                try:
                    os.remove(temp_sdf_path)
                except Exception:
                    pass
        
        return result
    
    @staticmethod
    def rescore_poses(
        receptor_pdb_path: str,
        poses_sdf_contents: List[str],
        models: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        对多个对接构象进行批量 RF-Score 重打分
        
        Args:
            receptor_pdb_path: 受体 PDB 文件路径
            poses_sdf_contents: 多个构象的 SDF 格式内容列表
            models: 要使用的 RF-Score 模型列表
            
        Returns:
            每个构象的打分结果列表
        """
        if not ODDT_AVAILABLE:
            return [{
                "success": False,
                "error": "ODDT 库不可用",
                "rf_score_v1": None,
                "rf_score_v2": None,
                "rf_score_v3": None,
                "rf_score_avg": None
            } for _ in poses_sdf_contents]
        
        results = []
        
        # 预加载受体（只加载一次）
        try:
            receptor_format = 'pdb'
            if receptor_pdb_path.endswith('.pdbqt'):
                receptor_format = 'pdbqt'
            
            receptor = next(oddt.toolkit.readfile(receptor_format, receptor_pdb_path))
            receptor.protein = True
            
            # 预加载所有打分函数
            if models is None:
                models = ODDTRescorer.AVAILABLE_MODELS
            
            scoring_funcs = {}
            for model_name in models:
                try:
                    sf = None
                    if model_name.startswith('rfscore_v'):
                        try:
                            version = int(model_name.split('_v')[1])
                            from oddt.scoring.functions import RFScore
                            import pickle
                            
                            sf = RFScore.rfscore(version=version)
                            sf.model = _load_rfscore_model(version)
                            logger.info(f"[ODDT] RF-Score v{version} 就绪 (n_estimators={getattr(sf.model, 'n_estimators', 'N/A')})")
                            
                        except Exception as e:
                            logger.error(f"[ODDT] 加载 RF-Score {model_name} 失败: {e}", exc_info=True)
                            continue

                    if sf is not None:
                        sf.set_protein(receptor)
                        scoring_funcs[model_name] = sf
                except Exception as e:
                    logger.warning(f"预加载模型 {model_name} 失败: {e}")
            
            if not scoring_funcs:
                logger.error("没有可用的 RF-Score 模型")
                return [{
                    "success": False,
                    "error": "没有可用的 RF-Score 模型",
                    "rf_score_v1": None,
                    "rf_score_v2": None,
                    "rf_score_v3": None,
                    "rf_score_avg": None
                } for _ in poses_sdf_contents]
            
            # 对每个构象进行打分
            for idx, sdf_content in enumerate(poses_sdf_contents):
                result = {
                    "success": False,
                    "rf_score_v1": None,
                    "rf_score_v2": None,
                    "rf_score_v3": None,
                    "rf_score_avg": None,
                    "error": None
                }
                
                temp_sdf_path = None
                try:
                    # 写入临时文件
                    temp_sdf = tempfile.NamedTemporaryFile(
                        mode='w', suffix='.sdf', delete=False, encoding='utf-8'
                    )
                    temp_sdf_path = temp_sdf.name
                    temp_sdf.write(sdf_content)
                    temp_sdf.close()
                    
                    # 加载配体
                    ligand = next(oddt.toolkit.readfile('sdf', temp_sdf_path))
                    
                    # 打分
                    scores = []
                    logger.debug(f"[DEBUG] 构象 {idx+1}: 开始打分，模型数量={len(scoring_funcs)}")
                    for model_name, sf in scoring_funcs.items():
                        try:
                            score = sf.predict([ligand])[0]
                            key = model_name.replace('rfscore_', 'rf_score_')
                            result[key] = round(float(score), 3)
                            scores.append(score)
                            logger.debug(f"[DEBUG] 构象 {idx+1} 模型 {model_name} 打分成功: {score:.3f}")
                        except Exception as e:
                            logger.warning(f"构象 {idx+1} 模型 {model_name} 打分失败: {e}")
                    
                    if scores:
                        result["rf_score_avg"] = round(sum(scores) / len(scores), 3)
                        result["success"] = True
                        logger.debug(f"[DEBUG] 构象 {idx+1} 打分完成: avg={result['rf_score_avg']}")
                    else:
                        result["error"] = "所有模型打分均失败"
                        logger.warning(f"[DEBUG] 构象 {idx+1} 所有模型打分均失败")
                        
                except StopIteration:
                    result["error"] = "无法解析配体 SDF"
                except Exception as e:
                    result["error"] = str(e)
                finally:
                    if temp_sdf_path and os.path.exists(temp_sdf_path):
                        try:
                            os.remove(temp_sdf_path)
                        except Exception:
                            pass
                
                results.append(result)
                
        except StopIteration:
            logger.error("无法加载受体 PDB 文件")
            return [{
                "success": False,
                "error": "无法加载受体 PDB 文件",
                "rf_score_v1": None,
                "rf_score_v2": None,
                "rf_score_v3": None,
                "rf_score_avg": None
            } for _ in poses_sdf_contents]
        except Exception as e:
            logger.error(f"批量重打分初始化失败: {e}", exc_info=True)
            return [{
                "success": False,
                "error": str(e),
                "rf_score_v1": None,
                "rf_score_v2": None,
                "rf_score_v3": None,
                "rf_score_avg": None
            } for _ in poses_sdf_contents]
        
        logger.info(f"ODDT RF-Score 批量重打分完成: {len(results)} 个构象")
        return results
    
    @staticmethod
    def normalize_rf_score(score: float, min_val: float = 2.0, max_val: float = 12.0) -> float:
        """
        将 RF-Score 归一化到 0-1 范围
        
        Args:
            score: 原始 RF-Score (pKd/pKi)
            min_val: 最小预期值（默认 2.0，对应弱结合）
            max_val: 最大预期值（默认 12.0，对应极强结合）
            
        Returns:
            归一化后的分数 (0-1)
        """
        if score is None:
            return 0.0
        
        # 限制在范围内
        score = max(min_val, min(max_val, score))
        
        # 线性归一化
        normalized = (score - min_val) / (max_val - min_val)
        
        return round(normalized, 3)
    
    @staticmethod
    def get_rf_score_label(score: float) -> str:
        """
        根据 RF-Score 返回结合强度标签
        
        Args:
            score: RF-Score (pKd/pKi)
            
        Returns:
            结合强度标签
        """
        if score is None:
            return "未知"
        
        if score >= 9.0:
            return "极强结合"
        elif score >= 7.0:
            return "强结合"
        elif score >= 5.0:
            return "中等结合"
        elif score >= 3.0:
            return "弱结合"
        else:
            return "极弱结合"
