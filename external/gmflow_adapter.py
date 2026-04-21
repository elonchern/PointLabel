# -*- coding: utf-8 -*-
"""
轻量适配器：统一从 vendored 的 gmflow 包暴露 API。
将来如果改为 pip 安装，只需把这里的导入改成对应包名。
"""
from .gmflow.gmflow import GMFlow
from .gmflow.geometry import forward_backward_consistency_check
from .gm_utils import frame_utils
from .gm_utils.flow_viz import save_vis_flow_tofile
from .gm_utils.utils import InputPadder

__all__ = [
    "GMFlow",
    "forward_backward_consistency_check",
    "frame_utils",
    "save_vis_flow_tofile",
    "InputPadder",
]