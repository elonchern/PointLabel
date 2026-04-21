# -*- coding: utf-8 -*-
"""
轻量适配器：统一从 vendored 的 segment_anything 暴露 API。
将来如果改为 pip 安装，只需把这里的导入换成：
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
上层业务无需改动。
"""
from .segment_anything import (
    sam_model_registry,
    SamAutomaticMaskGenerator,
    SamPredictor,
)

__all__ = [
    "sam_model_registry",
    "SamAutomaticMaskGenerator",
    "SamPredictor",
]
