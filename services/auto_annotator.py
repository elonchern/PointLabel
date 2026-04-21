# services/auto_annotator.py
# -*- coding: utf-8 -*-
"""
基于 Grounding DINO 的自动散点标注器。
读取 scatter_label.yaml 中的类别名称作为文本 prompt，
对图像进行开放词汇目标检测，为每个检测实例自动生成 1-3 个散点标注。
"""
import cv2
import numpy as np

# Grounding DINO 延迟导入，仅在实际调用时加载
_gdino_model = None


# ----- 实例类 vs stuff 类 -----
# stuff 类难以通过检测框来表达，排除在自动标注之外
STUFF_CLASSES = frozenset({
    "unlabeled", "road", "parking", "sidewalk", "other-ground",
    "building", "fence", "vegetation", "trunk", "terrain",
    "sky", "tree",
})


def _is_instance_class(name: str) -> bool:
    return name.lower() not in STUFF_CLASSES


def _build_caption(label_names):
    """将实例类名拼成 Grounding DINO 需要的 caption 字符串（`. ` 分隔）。"""
    names = [n for n in label_names if _is_instance_class(n)]
    return " . ".join(names) + " ." if names else ""


def _bbox_to_points(x1, y1, x2, y2, max_points=3):
    """
    从检测框生成 1-3 个代表散点（原图像素坐标）。
    - 始终包含中心点
    - 大框 / 细长框额外补充上下三分点
    """
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    w = x2 - x1
    h = y2 - y1
    area = w * h

    points = [(cx, cy)]

    if max_points >= 2 and (area > 8000 or max(w, h) / (min(w, h) + 1e-6) > 2.5):
        # 上 1/3
        points.append((cx, int(y1 + h / 3)))

    if max_points >= 3 and area > 20000:
        # 下 1/3
        points.append((cx, int(y1 + 2 * h / 3)))

    return points[:max_points]


def _load_model(config):
    """延迟加载 Grounding DINO 模型（仅首次调用时执行）。"""
    global _gdino_model
    if _gdino_model is not None:
        return _gdino_model

    try:
        from groundingdino.util.inference import load_model
    except ImportError:
        raise ImportError(
            "请先安装 groundingdino：\n"
            "  pip install groundingdino-py\n"
            "或从源码安装：\n"
            "  git clone https://github.com/IDEA-Research/GroundingDINO.git\n"
            "  cd GroundingDINO && pip install -e ."
        )

    gdino_config = getattr(config, "gdino_config", None)
    gdino_checkpoint = getattr(config, "gdino_checkpoint", None)

    if not gdino_config or not gdino_checkpoint:
        raise FileNotFoundError(
            "请在 config/path_config.yaml 中配置：\n"
            "  gdino_config: <GroundingDINO 配置文件路径>\n"
            "  gdino_checkpoint: <GroundingDINO 权重文件路径>"
        )

    _gdino_model = load_model(gdino_config, gdino_checkpoint)
    return _gdino_model


def detect(image_path: str, label_names, config,
           box_threshold=None, text_threshold=None, max_points=None):
    """
    对单张图像执行 Grounding DINO 检测，返回与 click_data 兼容的散点列表。

    Parameters
    ----------
    image_path : str
        图像文件绝对路径。
    label_names : list[str]
        scatter_label.yaml 中所有类别名称。
    config : ParameterConfig
        运行参数配置（含 gdino_checkpoint 等路径）。
    box_threshold : float, optional
        检测框置信度阈值，默认 0.35。
    text_threshold : float, optional
        文本匹配阈值，默认 0.25。
    max_points : int, optional
        每个实例最多散点数，默认 3。

    Returns
    -------
    list[dict]
        [{"pos": (x, y), "label": str}, ...]
    """
    from groundingdino.util.inference import load_image, predict

    box_threshold = box_threshold or getattr(config, "auto_anno_box_thresh", 0.35)
    text_threshold = text_threshold or getattr(config, "auto_anno_text_thresh", 0.25)
    max_points = max_points or getattr(config, "auto_anno_max_points", 3)

    model = _load_model(config)
    caption = _build_caption(label_names)
    if not caption:
        return []

    # load_image 返回 (raw_image_numpy, transformed_image_tensor)
    image_raw, image_transformed = load_image(image_path)
    H, W = image_raw.shape[:2]

    boxes, logits, phrases = predict(
        model=model,
        image=image_transformed,
        caption=caption,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
    )

    # boxes: Tensor [N, 4] in cx,cy,w,h normalized format
    scatter_points = []
    for i in range(len(boxes)):
        box = boxes[i].cpu().numpy()       # [cx, cy, w, h] normalized
        cx_n, cy_n, w_n, h_n = box
        x1 = int((cx_n - w_n / 2) * W)
        y1 = int((cy_n - h_n / 2) * H)
        x2 = int((cx_n + w_n / 2) * W)
        y2 = int((cy_n + h_n / 2) * H)

        # 匹配检测到的 phrase 到最接近的 label name
        phrase = phrases[i].strip().lower()
        matched_label = _match_label(phrase, label_names)
        if matched_label is None:
            continue

        points = _bbox_to_points(x1, y1, x2, y2, max_points=max_points)
        for px, py in points:
            # 确保坐标在图像范围内
            px = max(0, min(px, W - 1))
            py = max(0, min(py, H - 1))
            scatter_points.append({"pos": (px, py), "label": matched_label})

    return scatter_points


def _match_label(phrase: str, label_names):
    """
    将 Grounding DINO 返回的 phrase 匹配到 scatter_label.yaml 中最接近的类名。
    优先精确匹配，其次子串包含匹配。
    """
    phrase_lower = phrase.lower().strip()
    # 1) 精确匹配
    for name in label_names:
        if name.lower() == phrase_lower:
            return name
    # 2) phrase 包含 name 或 name 包含 phrase
    for name in label_names:
        nl = name.lower()
        if nl in phrase_lower or phrase_lower in nl:
            return name
    # 3) 无法匹配
    return None
