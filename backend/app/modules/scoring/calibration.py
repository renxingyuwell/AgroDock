# -*- coding: utf-8 -*-
"""
评分校准模块 (Scoring Calibration)

提供启发式分数变换与校准器拟合工具。没有版本化校准工件时，所有
输出都只是协议内质量描述量，绝不是构象正确率或实验结合概率。

核心思想：
1. **亲和力 → 0-100**：用广义逻辑斯蒂（Sigmoid）替代线性映射。
   - 线性映射把 -12→100、-4→0 等权处理，但 Vina 打分与真实 ΔG 非线性相关，
     强结合区间（-10~-12）的 1 kcal 差异远比弱结合区间（-5~-6）重要。
   - Sigmoid 在结合强度分水岭（默认 center=-8 kcal/mol）附近区分度最大，
     强/弱两端饱和，符合物理直觉。
2. **可靠性 → 0-1**：多变量逻辑斯蒂（ΔE + RMSD + Rank + 共识匹配），
   标准模式与共识模式共用同一套系数（消除模式间口径不一致），
   共识匹配作为独立证据项加分。
3. **回算拟合工具**：可拟合逻辑斯蒂参数；只有携带模型ID、标签定义、
   冻结数据清单和独立评估记录的v2工件才可声明为已校准。

用法：
    from app.modules.scoring.calibration import (
        affinity_to_score, reliability_logit, load_calibration,
        calibrate_affinity_from_reference, calibrate_reliability_from_reference,
    )

    # 默认经验参数
    affinity_to_score(-8.5)        # ≈ 58
    reliability_logit(0.5, 1.2, 0, False)   # ≈ 0.80

    # 有已知复合物数据后校准（自动拟合并缓存）
    calibrate_affinity_from_reference([(-9.0, True), (-5.5, False), ...])
"""

import json
import hashlib
import logging
import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)

# 校准缓存文件位置（模块目录，随代码库持久化）
_CACHE_PATH = Path(__file__).resolve().parent / "calibration_cache.json"

# ==================== 默认（经验）参数 ====================
# 基于 Vina/Vinardo/GNINA 典型打分范围与结构生物学经验设定。
# 一旦运行回算校准并生成 calibration_cache.json，以下值会被覆盖。

DEFAULT_AFFINITY_PARAMS = {
    "center": -8.0,        # 结合强度分水岭 (kcal/mol)：Sigmoid 中点
    "steepness": 0.7,      # 陡度：越大越"锐利"，对分水岭附近越敏感
}

# 多变量逻辑斯蒂系数：z = b0 + b1*ΔE + b2*RMSD + b3*Rank + b4*consensus_match
DEFAULT_RELIABILITY_PARAMS = {
    "b0": 2.5,     # 截距：最优 pose（ΔE=0, RMSD=0, rank=0）→ 0.924
    "b1": -0.9,    # 能量劣势惩罚 (kcal/mol^-1)：ΔE=3 → -2.7
    "b2": -0.35,   # RMSD 偏离惩罚 (Å^-1)
    "b3": -0.06,   # 排名衰减（弱：搜索顺位影响有限）
    "b4": 1.0,     # 共识匹配加成（双引擎一致是强证据）
}


def _load_raw_cache() -> Dict[str, Any]:
    """读取校准缓存（不存在或损坏时返回空）。"""
    try:
        if _CACHE_PATH.exists():
            with open(_CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
    except Exception as e:
        logger.warning(f"加载校准缓存失败（使用默认参数）: {e}")
    return {}


def load_calibration() -> Dict[str, Any]:
    """
    加载校准参数（合并默认值，缓存优先）。

    Returns:
        {
            "affinity": {"center": ..., "steepness": ...},
            "reliability": {"b0": ..., "b1": ..., "b2": ..., "b3": ..., "b4": ...},
            "calibrated": bool,   # 是否为回算校准后的参数
            "n_reference": int,   # 校准用数据量
        }
    """
    cache = _load_raw_cache()
    affinity = dict(DEFAULT_AFFINITY_PARAMS)
    reliability = dict(DEFAULT_RELIABILITY_PARAMS)
    calibrated = False
    n_ref = 0
    component_status={"affinity":False,"reliability":False}
    model_ids={"affinity":None,"reliability":None}

    components=cache.get('components') or {} if cache.get('schema_version')=='2.0' else {}
    _aff = (components.get('affinity') or {}).get('parameters') or cache.get("affinity")
    if isinstance(_aff, dict):
        for k in ("center", "steepness"):
            if k in _aff and isinstance(_aff[k], (int, float)):
                affinity[k] = float(_aff[k])
    _rel = (components.get('reliability') or {}).get('parameters') or cache.get("reliability")
    if isinstance(_rel, dict):
        for k in ("b0", "b1", "b2", "b3", "b4"):
            if k in _rel and isinstance(_rel[k], (int, float)):
                reliability[k] = float(_rel[k])
    # Legacy caches only stored one global boolean and could mark untouched
    # default coefficients as calibrated.  They are deliberately treated as
    # uncalibrated.  A v2 component needs its own immutable identity fields.
    if cache.get('schema_version')=='2.0':
        for name in component_status:
            meta=(cache.get('components') or {}).get(name) or {}
            counts=meta.get('class_counts') or {}
            valid=(meta.get('status')=='calibrated' and meta.get('fit_role')=='calibration'
                   and int(meta.get('n_reference',0) or 0)>=50
                   and int(counts.get('positive',0) or 0)>=20 and int(counts.get('negative',0) or 0)>=20
                   and bool(meta.get('algorithm')) and bool(meta.get('applicability_domain'))
                   and isinstance(meta.get('model_id'),str)
                   and len(meta['model_id'])>=16 and isinstance(meta.get('split_manifest_sha256'),str)
                   and len(meta['split_manifest_sha256'])==64 and bool(meta.get('label_definition')))
            component_status[name]=bool(valid)
            model_ids[name]=meta.get('model_id') if valid else None
        calibrated=all(component_status.values())
        n_ref=sum(int(((cache.get('components') or {}).get(name) or {}).get('n_reference',0) or 0)
                  for name in component_status)

    return {
        "affinity": affinity,
        "reliability": reliability,
        "calibrated": calibrated,
        "n_reference": n_ref,
        "affinity_calibrated": component_status['affinity'],
        "reliability_calibrated": component_status['reliability'],
        "model_ids": model_ids,
        "probability_semantics": "component-specific only when a validated v2 calibration artifact is present",
    }


def save_calibration(
    affinity_params: Optional[Dict[str, float]] = None,
    reliability_params: Optional[Dict[str, float]] = None,
    n_reference: int = 0,
    metadata: Optional[Dict[str,Any]] = None,
) -> bool:
    """Persist component calibration only with a frozen split/domain manifest."""
    if not metadata:
        raise ValueError('calibration_metadata_required')
    counts=metadata.get('class_counts') or {}
    required=('split_manifest_sha256','label_definition','applicability_domain','algorithm','fit_role')
    if (any(not metadata.get(key) for key in required) or metadata.get('fit_role')!='calibration'
            or len(str(metadata.get('split_manifest_sha256')))!=64 or int(n_reference)<50
            or int(counts.get('positive',0) or 0)<20 or int(counts.get('negative',0) or 0)<20):
        raise ValueError('registered_calibration_cohort_metadata_incomplete')
    cache=_load_raw_cache() if _load_raw_cache().get('schema_version')=='2.0' else {'schema_version':'2.0','components':{}}
    cache.setdefault('components',{})
    for name,params,keys in (
        ('affinity',affinity_params,('center','steepness')),
        ('reliability',reliability_params,('b0','b1','b2','b3','b4')),
    ):
        if params is None:continue
        clean={key:float(params[key]) for key in keys if key in params}
        identity={'component':name,'parameters':clean,'n_reference':int(n_reference),'metadata':metadata}
        model_id=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        cache['components'][name]={**metadata,'status':'calibrated','parameters':clean,
            'n_reference':int(n_reference),'model_id':model_id,
            'calibrated_at':__import__('datetime').datetime.now().isoformat()}
    try:
        _tmp = _CACHE_PATH.with_suffix(".json.tmp")
        with open(_tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
        os.replace(_tmp, _CACHE_PATH)
        logger.info(f"[Calibration] 校准参数已保存: {_CACHE_PATH}")
        return True
    except Exception as e:
        logger.warning(f"[Calibration] 保存校准缓存失败: {e}")
        return False


# ==================== 亲和力映射（可校准 Sigmoid） ====================

def affinity_to_score(
    affinity: Optional[float],
    params: Optional[Dict[str, float]] = None,
) -> float:
    """
    亲和力 → 0-100（广义逻辑斯蒂）。

    默认参数下：
        -12 kcal/mol → ≈94
        -10         → ≈80
        -8          → 50（分水岭）
        -6          → ≈20
        -4          → ≈6

    Args:
        affinity: Vina/Vinardo 亲和力 (kcal/mol)，负值表示结合
        params: 可选校准参数 {"center", "steepness"}
    """
    if affinity is None:
        return 0.0
    if params is None:
        params = load_calibration()["affinity"]
    center = params.get("center", -8.0)
    k = params.get("steepness", 0.7)
    try:
        # 递减逻辑斯蒂：affinity 越负（结合越强）分数越高。
        # x = k*(center - affinity)：affinity=-12 → x=+2.8 → p≈0.94
        x = k * (center - float(affinity))
        # 数值稳定 exp
        if x >= 0:
            p = 1.0 / (1.0 + __import__("math").exp(-x))
        else:
            e = __import__("math").exp(x)
            p = e / (1.0 + e)
        return round(max(0.0, min(100.0, p * 100.0)), 1)
    except Exception:
        return 0.0


def calibrate_affinity_from_reference(
    reference: List[Tuple[float, bool]],
    *, persist: bool=False, metadata: Optional[Dict[str,Any]]=None,
) -> Dict[str, float]:
    """
    从已知复合物数据拟合亲和力映射参数。

    Args:
        reference: [(affinity, is_active), ...]
            affinity: 本引擎（Vina/Vinardo）打分 (kcal/mol)
            is_active: 该复合物是否为已知活性结合（True=阳性，False=阴性）

    Returns:
        拟合后的 {"center", "steepness"}，并已保存到缓存。
    """
    import math
    from scipy import optimize  # noqa: F401  # 仅在显式校准时才需要

    positives = [a for a, act in reference if act and a is not None]
    negatives = [a for a, act in reference if not act and a is not None]
    if len(reference)<50 or len(positives) < 20 or len(negatives) < 20:
        raise ValueError(
            f"校准数据不足：需要总数≥50且阳性/阴性各≥20，当前 {len(reference)} ({len(positives)}/{len(negatives)})"
        )

    # 初始中心 = 阳性/阴性亲和力分布的分界中点
    p_mean = sum(positives) / len(positives)
    n_mean = sum(negatives) / len(negatives)
    center0 = (p_mean + n_mean) / 2.0
    steep0 = 0.7

    xs = [a for a, _ in reference if a is not None]
    ys = [1.0 if act else 0.0 for a, act in reference if a is not None]

    def _neg_log_likelihood(theta):
        c, k = theta
        if k <= 0:
            return 1e9
        loss = 0.0
        for x, y in zip(xs, ys):
            # 与 affinity_to_score 一致：z = k*(center - affinity)，
            # k>0 时 affinity 越负（越强）阳性概率越高
            z = k * (c - x)
            if z >= 0:
                p = 1.0 / (1.0 + math.exp(-z))
            else:
                e = math.exp(z)
                p = e / (1.0 + e)
            p = max(1e-9, min(1.0 - 1e-9, p))
            loss -= y * math.log(p) + (1 - y) * math.log(1 - p)
        return loss / len(xs)

    try:
        result = optimize.minimize(
            _neg_log_likelihood,
            x0=[center0, steep0],
            method="Nelder-Mead",
            options={"maxiter": 2000, "xatol": 1e-3, "fatol": 1e-4},
        )
        center, k = result.x
        center = max(-14.0, min(-2.0, float(center)))
        k = max(0.15, min(2.0, float(k)))
    except Exception as e:
        logger.warning(f"[Calibration] 亲和力参数拟合失败，使用经验默认: {e}")
        center, k = center0, steep0

    params = {"center": round(center, 3), "steepness": round(k, 3)}
    if persist:save_calibration(affinity_params=params,n_reference=len(xs),metadata=metadata)
    logger.info(
        f"[Calibration] 亲和力映射校准完成: center={params['center']}, "
        f"steepness={params['steepness']} (n={len(xs)})"
    )
    return params


# ==================== 可靠性映射（统一多变量逻辑斯蒂） ====================

def reliability_logit(
    delta_e: float,
    rmsd: float,
    rank: int,
    consensus_match: bool = False,
    params: Optional[Dict[str, float]] = None,
) -> float:
    """
    统一启发式质量逻辑斯蒂：标准/共识模式共用同一系数。

    z = b0 + b1*ΔE + b2*RMSD + b3*Rank + b4*consensus_match
    reliability = sigmoid(z)

    Args:
        delta_e: 相对最优构象的能量劣势 (kcal/mol)
        rmsd: 相对最优构象的 RMSD (Å)
        rank: 搜索顺位（0 起）
        consensus_match: 是否双引擎共识匹配（共识模式证据）
    """
    if params is None:
        params = load_calibration()["reliability"]
    b0 = params.get("b0", 2.5)
    b1 = params.get("b1", -0.9)
    b2 = params.get("b2", -0.35)
    b3 = params.get("b3", -0.06)
    b4 = params.get("b4", 1.0)
    z = b0 + b1 * float(delta_e) + b2 * float(rmsd) + b3 * float(rank)
    if consensus_match:
        z += b4
    import math
    try:
        if z >= 0:
            p = 1.0 / (1.0 + math.exp(-z))
        else:
            e = math.exp(z)
            p = e / (1.0 + e)
    except OverflowError:
        p = 1.0 if z > 0 else 0.0
    return round(max(0.0, min(1.0, p)), 4)


def calibrate_reliability_from_reference(
    reference: List[Tuple[float, float, int, bool, bool]],
    *, persist: bool=False, metadata: Optional[Dict[str,Any]]=None,
) -> Dict[str, float]:
    """
    从已知复合物数据拟合可靠性系数。

    Args:
        reference: [(delta_e, rmsd, rank, consensus_match, is_reliable), ...]
            is_reliable: 该 pose 是否已知可靠（如与晶体结构 RMSD<2Å）

    Returns:
        拟合后的 {"b0".."b4"}，并已保存到缓存。
    """
    import math
    from scipy import optimize  # noqa: F401

    positive=sum(bool(row[-1]) for row in reference);negative=len(reference)-positive
    if len(reference)<50 or positive<20 or negative<20:
        raise ValueError(f"校准数据不足：需要总数≥50且阳性/阴性各≥20，当前 {len(reference)} ({positive}/{negative})")

    X = [(de, r, rk, 1.0 if cm else 0.0) for de, r, rk, cm, _ in reference]
    Y = [1.0 if rel else 0.0 for *_, rel in reference]
    base = list(DEFAULT_RELIABILITY_PARAMS.values())  # [b0,b1,b2,b3,b4]

    def _nll(theta):
        loss = 0.0
        for (de, r, rk, cm), y in zip(X, Y):
            z = theta[0] + theta[1] * de + theta[2] * r + theta[3] * rk + theta[4] * cm
            if z >= 0:
                p = 1.0 / (1.0 + math.exp(-z))
            else:
                e = math.exp(z)
                p = e / (1.0 + e)
            p = max(1e-9, min(1.0 - 1e-9, p))
            loss -= y * math.log(p) + (1 - y) * math.log(1 - p)
        return loss / len(X)

    try:
        result = optimize.minimize(
            _nll, x0=base, method="Nelder-Mead",
            options={"maxiter": 5000, "xatol": 1e-4, "fatol": 1e-5},
        )
        coeffs = [float(v) for v in result.x]
        # 约束：惩罚项必须为负（能量劣势/RMSD/排名越大越不可靠）
        coeffs[1] = min(coeffs[1], -0.1)
        coeffs[2] = min(coeffs[2], -0.05)
        coeffs[3] = min(coeffs[3], -0.01)
    except Exception as e:
        logger.warning(f"[Calibration] 可靠性系数拟合失败，使用经验默认: {e}")
        coeffs = list(base)

    params = {
        "b0": round(coeffs[0], 4), "b1": round(coeffs[1], 4),
        "b2": round(coeffs[2], 4), "b3": round(coeffs[3], 4),
        "b4": round(coeffs[4], 4),
    }
    if persist:save_calibration(reliability_params=params,n_reference=len(reference),metadata=metadata)
    logger.info(f"[Calibration] 可靠性系数校准完成: {params} (n={len(reference)})")
    return params
