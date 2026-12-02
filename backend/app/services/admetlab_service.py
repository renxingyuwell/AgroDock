# -*- coding: utf-8 -*-
"""
ADMETlab 3.0 预测服务

调用 ADMETlab 3.0 公开 REST API（https://admetlab3.scbdd.com）
对配体 SMILES 进行 ADMET 性质的机器学习预测。

接口文档: https://admetlab3.scbdd.com/API_tutorial/index/
速率限制: ≤ 5 requests/second（官方建议）
"""

import logging
import asyncio
from typing import Optional, Dict, Any

logger = logging.getLogger("agrodock.services.admetlab")

# ADMETlab 3.0 API 常量
_API_URL = "https://admetlab3.scbdd.com/api/admet"
_TIMEOUT_SECONDS = 15

# 前端展示的 5 个核心指标映射
# key: 前端字段名, value: ADMETlab 响应字段名
_FIELD_MAP = {
    "logS":     "logS",        # 水溶性 (LogS, mol/L)
    "caco2":    "Caco2",       # 细胞渗透性 (log Papp, cm/s)
    "hERG":     "hERG",        # hERG 阻断概率 (0-1)
    "cyp3a4":   "CYP3A4-inh", # CYP3A4 抑制概率 (0-1)
    "f30":      "F30",         # 口服生物利用度 F>30% 概率 (0-1)
}


def _interpret(field: str, value: float) -> Dict[str, str]:
    """
    将数值转为风险等级和说明文字。
    返回: {"risk": "high|medium|low", "label": "...", "detail": "..."}
    """
    if field == "logS":
        if value < -4:
            return {"risk": "high",   "label": f"LogS {value:.2f}", "detail": "预测水溶性极差（< 0.1 mg/mL），体外实验需 DMSO 助溶"}
        if value < -2:
            return {"risk": "medium", "label": f"LogS {value:.2f}", "detail": "水溶性中等，建议预溶解并过滤沉淀后使用"}
        return {"risk":   "low",    "label": f"LogS {value:.2f}", "detail": "水溶性良好（> 10 mg/mL），体外实验配制无障碍"}

    if field == "caco2":
        if value < -6:
            return {"risk": "high",   "label": f"Caco-2 {value:.2f}", "detail": "细胞渗透性差（< 1×10⁻⁶ cm/s），口服吸收将受限"}
        if value < -5:
            return {"risk": "medium", "label": f"Caco-2 {value:.2f}", "detail": "渗透性中等，细胞实验 IC₅₀ 可能因渗透性不足而高估"}
        return {"risk":   "low",    "label": f"Caco-2 {value:.2f}", "detail": "渗透性良好（> 10⁻⁵ cm/s），适合细胞水平验证"}

    if field == "hERG":
        if value > 0.5:
            return {"risk": "high",   "label": f"hERG {value:.2f}", "detail": f"hERG 阻断概率 {value:.0%}，心脏毒性风险高，建议优先安排 patch-clamp 测定"}
        if value > 0.3:
            return {"risk": "medium", "label": f"hERG {value:.2f}", "detail": f"hERG 阻断概率 {value:.0%}，中等风险，中期候选优化阶段检测"}
        return {"risk":   "low",    "label": f"hERG {value:.2f}", "detail": f"hERG 阻断概率 {value:.0%}，心脏毒性风险低"}

    if field == "cyp3a4":
        if value > 0.5:
            return {"risk": "high",   "label": f"CYP3A4-inh {value:.2f}", "detail": f"CYP3A4 抑制概率 {value:.0%}，药物-药物相互作用（DDI）风险高"}
        if value > 0.3:
            return {"risk": "medium", "label": f"CYP3A4-inh {value:.2f}", "detail": f"CYP3A4 抑制概率 {value:.0%}，需在候选优化阶段评估 DDI"}
        return {"risk":   "low",    "label": f"CYP3A4-inh {value:.2f}", "detail": f"CYP3A4 抑制概率低（{value:.0%}），代谢互作风险小"}

    if field == "f30":
        if value < 0.3:
            return {"risk": "high",   "label": f"F30 {value:.2f}", "detail": f"口服生物利用度低（F>30% 概率仅 {value:.0%}），需评估给药途径"}
        if value < 0.7:
            return {"risk": "medium", "label": f"F30 {value:.2f}", "detail": f"口服生物利用度中等（F>30% 概率 {value:.0%}），建议优化溶解度或渗透性"}
        return {"risk":   "low",    "label": f"F30 {value:.2f}", "detail": f"口服生物利用度预测良好（F>30% 概率 {value:.0%}）"}

    return {"risk": "unknown", "label": str(value), "detail": ""}


async def predict_admet(smiles: str) -> Optional[Dict[str, Any]]:
    """
    异步调用 ADMETlab 3.0 API，返回 5 个核心指标的预测结果。

    Args:
        smiles: 配体 SMILES 字符串

    Returns:
        成功时返回 admet_prediction 字典，失败返回 None（由前端退回规则推断）

    Example return:
        {
            "source": "ADMETlab 3.0",
            "source_url": "https://admetlab3.scbdd.com",
            "logS":   {"value": -3.2, "risk": "medium", "label": "LogS -3.20", "detail": "..."},
            "caco2":  {"value": -5.1, "risk": "medium", ...},
            "hERG":   {"value": 0.25, "risk": "low", ...},
            "cyp3a4": {"value": 0.18, "risk": "low", ...},
            "f30":    {"value": 0.65, "risk": "medium", ...},
        }
    """
    if not smiles or not smiles.strip():
        logger.warning("ADMETlab: 无效 SMILES，跳过预测")
        return None

    try:
        import httpx
    except ImportError:
        logger.warning("ADMETlab: httpx 未安装（pip install httpx），跳过预测")
        return None

    try:
        payload = {"SMILES": [smiles.strip()]}
        logger.info(f"ADMETlab 3.0: 开始预测 SMILES={smiles[:30]}...")

        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            resp = await client.post(_API_URL, json=payload)
            resp.raise_for_status()
            data = resp.json()

        # 解析响应：data["data"]["data"][0] 或 data["data"][0]
        raw = None
        if isinstance(data, dict):
            inner = data.get("data", data)
            if isinstance(inner, dict):
                inner = inner.get("data", inner)
            if isinstance(inner, list) and len(inner) > 0:
                raw = inner[0]
            elif isinstance(inner, dict):
                raw = inner

        if not raw:
            logger.warning(f"ADMETlab 3.0: 响应格式异常: {str(data)[:200]}")
            return None

        # 提取并解释 5 个核心字段
        result: Dict[str, Any] = {
            "source": "ADMETlab 3.0",
            "source_url": "https://admetlab3.scbdd.com",
        }
        found_any = False
        for local_key, api_key in _FIELD_MAP.items():
            val = raw.get(api_key)
            if val is not None:
                try:
                    fval = float(val)
                    result[local_key] = {"value": round(fval, 3), **_interpret(local_key, fval)}
                    found_any = True
                except (ValueError, TypeError):
                    pass

        if not found_any:
            logger.warning(f"ADMETlab 3.0: 响应中无法提取有效字段，原始键: {list(raw.keys())[:10]}")
            return None

        logger.info(f"ADMETlab 3.0: 预测成功，获得 {len(result) - 2} 个指标")
        return result

    except httpx.TimeoutException:
        logger.warning(f"ADMETlab 3.0: 请求超时（>{_TIMEOUT_SECONDS}s），降级到规则推断")
        return None
    except httpx.HTTPStatusError as e:
        logger.warning(f"ADMETlab 3.0: HTTP 错误 {e.response.status_code}，降级到规则推断")
        return None
    except Exception as e:
        logger.warning(f"ADMETlab 3.0: 预测失败（{e}），降级到规则推断")
        return None
