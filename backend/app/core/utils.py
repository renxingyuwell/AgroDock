# -*- coding: utf-8 -*-
"""
通用工具函数模块
"""
import math
import logging
from typing import Dict, Any, List, Union

logger = logging.getLogger(__name__)

def _sanitize_float(value):
    """清理浮点数，确保 JSON 兼容（处理 inf, nan 等无效值）"""
    if isinstance(value, float):
        if math.isinf(value) or math.isnan(value):
            return None
    return value

def clean_dict(d: Union[Dict, List, Any]) -> Union[Dict, List, Any]:
    """
    递归清理字典中的无效浮点数和不可序列化对象
    """
    if isinstance(d, dict):
        cleaned = {}
        for k, v in d.items():
            # 过滤不可序列化的对象（如线程锁、复杂的类实例等）
            if not isinstance(k, (str, int, float, bool, type(None))):
                continue
                
            cleaned_v = clean_dict(v)
            if cleaned_v is not None:  # 过滤 None 值（可选，根据需求）
                cleaned[k] = cleaned_v
        return cleaned
    elif isinstance(d, list):
        cleaned_list = [clean_dict(item) for item in d]
        # 过滤列表中的 None（可选）
        return [i for i in cleaned_list if i is not None]
    elif isinstance(d, float):
        # 处理 float 类型的特殊值
        cleaned = _sanitize_float(d)
        return cleaned if cleaned is not None else None
    elif isinstance(d, int):
        return int(d) # 强制转换为原生 int
    else:
        # 其他基本类型（str, bool, None）直接返回
        return d

def get_cpu_info() -> str:
    """
    获取当前系统的 CPU 型号信息
    """
    import platform
    import subprocess
    
    system = platform.system()
    try:
        if system == "Windows":
            # Windows 下使用 wmic
            result = subprocess.check_output("wmic cpu get name", shell=True).decode("utf-8")
            lines = [line.strip() for line in result.split("\n") if line.strip() and "Name" not in line]
            return lines[0] if lines else "Unknown CPU"
        elif system == "Darwin":
            # macOS 下使用 sysctl
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode("utf-8").strip()
        elif system == "Linux":
            # Linux 下读取 /proc/cpuinfo
            try:
                with open("/proc/cpuinfo", "r") as f:
                    for line in f:
                        if "model name" in line:
                            return line.split(":")[1].strip()
            except:
                pass
            return platform.processor() or "Unknown CPU"
    except Exception as e:
        logger.warning(f"Failed to get CPU info: {e}")
        return platform.processor() or "Unknown CPU"
    
    return platform.processor() or "Unknown CPU"
