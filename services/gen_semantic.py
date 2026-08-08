"""生成式 2D 分割服务 —— 包装 MaskGenerator。"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image

from .mask_generator import (
    Palette, get_backend, get_presence_filter, MaskGenerator,
)


def _split_seq_cam_stem(image_path: str) -> Tuple[str, str, str]:
    p = Path(image_path).resolve()
    parts = list(p.parts)
    for i, name in enumerate(parts):
        if re.fullmatch(r"image_\d+", name):
            if i == 0:
                raise ValueError(f"image_k 之前没有 seq 目录：{image_path}")
            return parts[i - 1], name, p.stem
    raise ValueError(f"路径中未找到 image_k 目录：{image_path}")


def visible_subdir(visible_root: str, image_path: str) -> Path:
    seq, cam, stem = _split_seq_cam_stem(image_path)
    return Path(visible_root).resolve() / seq / cam / stem


def _merge_priority_cid(list_masks, H: int, W: int) -> np.ndarray:
    """按 cid 升序写入 → 大 cid 覆盖小 cid。返回 [1,H,W] uint8。"""
    merged = np.zeros((1, H, W), dtype=np.uint8)
    if not list_masks:
        return merged
    items = []
    for m in list_masks:
        if m is None or m.size == 0:
            continue
        if m.ndim == 2:
            m = m[None, ...]
        nz = m[m > 0]
        if nz.size == 0:
            continue
        cid = int(nz.max())
        items.append((cid, m))
    items.sort(key=lambda x: x[0])
    for cid, m in items:
        mask_bool = (m[0] > 0)
        merged[0][mask_bool] = np.uint8(cid)
    return merged


def _merge_dwvf(list_masks, H, W, depth_map):
    import numpy as _np
    eps = 1e-6
    N = len(list_masks)
    if N == 0:
        return _np.zeros((1, H, W), dtype=_np.uint8)
    weighted = _np.zeros((N, H, W), dtype=_np.float32)
    for i, m in enumerate(list_masks):
        if m is None or m.size == 0:
            continue
        if m.ndim == 2:
            m = m[None, ...]
        binary = (m[0] > 0).astype(_np.float32)
        weighted[i] = binary * (1.0 / (depth_map + eps))
    winner = _np.argmax(weighted, axis=0)
    merged = _np.zeros((H, W), dtype=_np.uint8)
    for i, m in enumerate(list_masks):
        if m is None or m.size == 0:
            continue
        if m.ndim == 2:
            m = m[None, ...]
        vals = _np.unique(m[0])
        vals = vals[vals > 0]
        if len(vals) != 1:
            continue
        cid = int(vals[0])
        merged[(winner == i) & (m[0] > 0)] = cid
    return merged[None, ...].astype(_np.uint8)

def _build_palette(label_yaml_path: str, use_proxy: bool = True) -> Palette:
    full = Palette.from_yaml(Path(label_yaml_path), use_proxy=use_proxy)
    keep = [n for n in full.names if n != "unlabeled"]
    return full.subset(keep, use_proxy=use_proxy)


def build_generator(config) -> "MaskGenerator":
    """创建 MaskGenerator（含 OpenAI httpx client）。供调用方缓存，避免多帧重建 client。"""
    label_yaml = getattr(config, "label_config", "")
    if not label_yaml:
        raise ValueError("config.label_config 未配置。")
    gen_cfg      = config.get("generative", {}) if hasattr(config, "get") else {}
    backend_cfg  = dict(gen_cfg.get("backend",  {}) or {})
    presence_cfg = dict(gen_cfg.get("presence", {}) or {})
    group_size   = int(gen_cfg.get("group_size",  3))
    max_overlap  = int(gen_cfg.get("max_overlap", 1))
    max_workers  = int(gen_cfg.get("max_workers", 4))
    use_proxy    = bool(gen_cfg.get("use_proxy",  True))
    backend_name  = backend_cfg.pop("name",  "openai")
    presence_name = presence_cfg.pop("name", "openai_vision")
    palette  = _build_palette(label_yaml, use_proxy=use_proxy)
    backend  = get_backend(backend_name,  **backend_cfg)
    presence = get_presence_filter(presence_name, **presence_cfg)
    return MaskGenerator(
        backend=backend, palette=palette, presence_filter=presence,
        group_size=group_size, max_overlap=max_overlap, max_workers=max_workers,
    )


def run_generative_2d(image_path: str, config, depth_map=None,
                      _gen: "MaskGenerator | None" = None) -> Tuple[np.ndarray, str]:
    """运行生成式 2D 分割。返回 (merged[1,H,W] uint8, gen_dir str)。
    传入 _gen 可复用已有实例（避免每帧重建 httpx client 导致 Broken pipe）。
    """
    visible_root = getattr(config, "visible", "")
    if not visible_root:
        raise ValueError("config.visible 未配置。请到 Settings → Storage 设置 Visible 目录。")
    label_yaml = getattr(config, "label_config", "")
    if not label_yaml:
        raise ValueError("config.label_config 未配置。")

    gen_cfg  = config.get("generative", {}) if hasattr(config, "get") else {}
    save_raw = bool(gen_cfg.get("save_raw", False))

    gen = _gen if _gen is not None else build_generator(config)

    out_dir = visible_subdir(visible_root, image_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    _paths, list_masks = gen.run(
        image_path=Path(image_path),
        output_dir=out_dir,
        save_raw=save_raw,
    )

    with Image.open(image_path) as im:
        W, H = im.size

    use_dwvf = getattr(config, "use_dwvf", True) and depth_map is not None
    if use_dwvf:
        merged = _merge_dwvf(list_masks, H, W, depth_map)
    else:
        merged = _merge_priority_cid(list_masks, H, W)
    return merged, str(out_dir)
