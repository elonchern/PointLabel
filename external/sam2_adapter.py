# -*- coding: utf-8 -*-
"""Thin adapter for SAM 2 video predictor — mirrors sam_adapter.py style."""
try:
    from sam2.build_sam import build_sam2_video_predictor
except ImportError as _e:
    raise ImportError(
        "SAM 2 is not installed. Run:\n"
        "  pip install git+https://github.com/facebookresearch/sam2.git\n"
        "Then download sam2_hiera_base_plus.pt into checkpoint/."
    ) from _e

__all__ = ["build_sam2_video_predictor"]
