"""可扩展的语义分割 mask 生成器。

把 multi_mask.py 的过程式代码封装成三层 + 一层可选的预筛：

* Palette          —— 调色板（id / name / RGB / 代理色）
* MaskBackend      —— 抽象基类，定义「图 → 彩色 mask」接口
* PresenceFilter   —— 抽象基类，定义「图 + 候选类 → 在场子集」接口（可选）
* MaskGenerator    —— 编排器：(可选 presence_filter) → backend → snap → 写盘

默认实现:
  - OpenAIImageEditBackend     （gpt-image-1 / 1.5）
  - OpenAIVisionPresence       （gpt-4o，JSON Mode）

未来接豆包 API / 本地模型 / GroundingDINO 只需新增对应子类并注册到
BACKENDS / PRESENCE_FILTERS 字典即可。

典型用法::

    from pathlib import Path
    from mask_try.mask_generator import (
        Palette, get_backend, get_presence_filter, MaskGenerator,
    )

    palette = Palette.from_yaml(Path("config/scatter_label.yaml"),
                                keep=["car", "road", "motorcyclist"])
    backend = get_backend("openai", api_key="sk-...", model="gpt-image-1.5")
    presence = get_presence_filter("openai_vision", api_key="sk-...", model="gpt-4o")
    gen = MaskGenerator(backend, palette, presence_filter=presence)
    gen.run(Path(".../000000.png"), Path("./out"))
"""

from __future__ import annotations

import base64
import json
import os
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Type

import numpy as np
import yaml
from PIL import Image


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

CANVAS_SIZES: list[tuple[int, int]] = [(1024, 1024), (1024, 1536), (1536, 1024)]

# 高区分度代理调色板：避免模型把同色相不同亮度的类画混
PROXY_POOL: list[tuple[int, int, int]] = [
    (255,   0,   0),
    (  0, 255,   0),
    (  0,   0, 255),
    (255, 255,   0),
    (  0, 255, 255),
    (255,   0, 255),
    (255, 128,   0),
    (128,   0, 255),
    (  0, 128, 255),
    (128, 255,   0),
    (255,   0, 128),
    (  0, 255, 128),
    (128, 128, 128),
    (128,   0,   0),
    (  0, 128,   0),
    (  0,   0, 128),
]

PAD_INSTRUCTION = (
    "\n\n[Important] The right/bottom white (RGB=255,255,255) area is just padding. "
    "Keep it pure white in the output. Do not draw, extend, or hallucinate anything there. "
    "Only render the segmentation mask within the upper-left valid image region."
)

PROMPT_HEAD = """\
Using the provided street-scene image as the reference, convert the entire image into a semantic segmentation mask.

Keep the original image composition, camera perspective, object positions, object shapes, and aspect ratio as consistent as possible. Do not generate a new scene. Do not add new objects. Replace every visible region with a flat, solid color corresponding to its semantic class.

The output should look like a standard pixel-level segmentation label map: clean boundaries, pure color blocks, no photographic texture, no shadows, no lighting effects, no gradients, no reflections, no realistic details, no blur, no artistic style.

Use ONLY the following classes and exact RGB colors:
"""

# NOTE: 末尾这段是「反幻觉」双保险——即使 PresenceFilter 已经预筛过，
# 仍提醒模型「列出 ≠ 必须出现」。
PROMPT_TAIL = """\

Specific labeling rules:
- Only the classes listed above are allowed. Do NOT invent or use any other class or color.
- Every pixel that does NOT clearly belong to one of the listed (non-unlabeled) classes MUST be filled with unlabeled = RGB(0, 0, 0).
- Ambiguous regions also go to unlabeled = RGB(0, 0, 0).
- Classes that are not visible in the image do not need to appear.

CRITICAL — DO NOT HALLUCINATE:
- The class list above is the ALLOWED vocabulary, NOT a checklist.
- If a listed class is NOT actually visible in the input photo, it MUST NOT appear in the output mask. Do not invent, add, relocate, or "complete" any object that is absent from the input.
- The set of classes appearing in the output must be a SUBSET of the classes visible in the input image.
- Better to leave a region as unlabeled (0,0,0) than to fabricate a class.

Output only the final segmentation mask image. Do not include the original photo, captions, legends, text labels, outlines, or explanations.\
"""


# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

@dataclass
class Palette:
    """调色板。

    colors 用于最终写盘，proxy_colors 用于和模型沟通
    （未启用代理时二者相同）。
    """

    ids: np.ndarray          # (K,) uint8
    colors: np.ndarray       # (K, 3) uint8
    proxy_colors: np.ndarray # (K, 3) uint8
    names: list[str]

    @property
    def proxy_active(self) -> bool:
        return bool((self.proxy_colors != self.colors).any())

    @classmethod
    def from_yaml(
        cls,
        yaml_path: Path,
        keep: list[str] | None = None,
        use_proxy: bool = True,
    ) -> "Palette":
        """从 scatter_label.yaml 加载调色板。

        Args:
            yaml_path: yaml 路径，结构为 {labels: [{id, name, color}, ...]}
                或顶层就是 list。
            keep: 类别名白名单；指定时强制把 unlabeled 放在第 0 位。
            use_proxy: 启用高区分度代理颜色（仅在非 unlabeled 类数 <=
                len(PROXY_POOL) 时生效）。
        """
        data = yaml.safe_load(Path(yaml_path).read_text())
        items = data["labels"] if isinstance(data, dict) and "labels" in data else data

        ids: list[int] = []
        colors: list[list[int]] = []
        names: list[str] = []
        for item in items:
            ids.append(int(item["id"]))
            colors.append([int(c) for c in item["color"]])
            names.append(str(item["name"]))

        if keep:
            keep_set = set(keep) | {"unlabeled"}
            unknown = keep_set - set(names) - {"unlabeled"}
            if unknown:
                raise ValueError(
                    f"未知类别: {sorted(unknown)}; 调色板里有的: {names}"
                )
            order = ["unlabeled"] + [n for n in keep if n != "unlabeled"]
            idx = [names.index(n) for n in order if n in names]
            ids = [ids[i] for i in idx]
            colors = [colors[i] for i in idx]
            names = [names[i] for i in idx]

        colors_arr = np.array(colors, dtype=np.uint8)
        ids_arr = np.array(ids, dtype=np.uint8)
        proxy_arr = _assign_proxy(names, colors_arr, use_proxy)

        return cls(ids=ids_arr, colors=colors_arr,
                   proxy_colors=proxy_arr, names=names)

    def subset(self, names: list[str], use_proxy: bool = True) -> "Palette":
        """返回一个只保留 names 子集的新 palette。

        - 强制把 unlabeled 留在第 0 位
        - 保留原 yaml 的 id（保证下游 _mask_id.png 语义不变）
        - 重新按 PROXY_POOL 顺序分配代理色（少类时颜色更分散）
        - names 中不在当前 palette 的项会被静默忽略
        """
        keep = ["unlabeled"] + [n for n in names if n != "unlabeled" and n in self.names]
        # 去重保序
        seen = set()
        keep = [n for n in keep if not (n in seen or seen.add(n))]
        idx = [self.names.index(n) for n in keep if n in self.names]
        new_names = [self.names[i] for i in idx]
        new_ids = self.ids[idx].copy()
        new_colors = self.colors[idx].copy()
        new_proxy = _assign_proxy(new_names, new_colors, use_proxy)
        return Palette(
            ids=new_ids, colors=new_colors,
            proxy_colors=new_proxy, names=new_names,
        )


def _assign_proxy(
    names: list[str], colors_arr: np.ndarray, use_proxy: bool,
) -> np.ndarray:
    """按当前类别表分配代理色（unlabeled 永远是黑色）。"""
    n_non_unlabeled = sum(1 for n in names if n != "unlabeled")
    if not use_proxy or n_non_unlabeled > len(PROXY_POOL):
        return colors_arr.copy()
    proxy: list[tuple[int, int, int]] = []
    cur = 0
    for name in names:
        if name == "unlabeled":
            proxy.append((0, 0, 0))
        else:
            proxy.append(PROXY_POOL[cur])
            cur += 1
    return np.array(proxy, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 公共小工具
# ---------------------------------------------------------------------------

def _png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _png_b64(img: Image.Image) -> str:
    return base64.b64encode(_png_bytes(img)).decode("ascii")


def _resolve_api_key(api_key: str | None, env_var: str, who: str) -> str:
    key = api_key or os.environ.get(env_var)
    if not key:
        raise RuntimeError(
            f"{who} 需要 api_key：请显式传入构造参数，或设置环境变量 {env_var}"
        )
    return key


# ---------------------------------------------------------------------------
# Backend 抽象
# ---------------------------------------------------------------------------

class MaskBackend(ABC):
    """所有图像生成后端的统一接口。

    实现类只关心「输入 RGB 原图 → 输出与原图同尺寸的彩色 mask」，
    不要写盘、不要做 snap，那些由 MaskGenerator 统一处理。
    """

    @abstractmethod
    def generate(self, image: Image.Image, palette: Palette) -> Image.Image:
        """返回与 image 同尺寸的 RGB 彩色 mask（未 snap）。"""



def _make_openai_client(api_key: str):
    """创建 OpenAI 客户端，强制跳过环境代理变量（避免 Unknown scheme 报错）。"""
    import httpx
    from openai import OpenAI
    return OpenAI(api_key=api_key, http_client=httpx.Client(trust_env=False))


# ---------- OpenAI 图编辑后端 ----------

def _pick_canvas(w: int, h: int) -> tuple[int, int]:
    best, best_ratio = CANVAS_SIZES[0], 0.0
    for cw, ch in CANVAS_SIZES:
        scale = min(cw / w, ch / h)
        used = (w * scale) * (h * scale) / (cw * ch)
        if used > best_ratio:
            best_ratio = used
            best = (cw, ch)
    return best


def _pad_to_canvas(
    src: Image.Image, canvas: tuple[int, int]
) -> tuple[Image.Image, int, int, float]:
    cw, ch = canvas
    sw, sh = src.size
    scale = min(cw / sw, ch / sh)
    new_w, new_h = int(round(sw * scale)), int(round(sh * scale))
    resized = src.resize((new_w, new_h), Image.LANCZOS)
    canvas_img = Image.new("RGB", canvas, (255, 255, 255))
    canvas_img.paste(resized, (0, 0))
    return canvas_img, new_w, new_h, scale


def _crop_back(
    edited: Image.Image, eff_w: int, eff_h: int, target: tuple[int, int]
) -> Image.Image:
    cropped = edited.crop((0, 0, eff_w, eff_h))
    if cropped.size != target:
        cropped = cropped.resize(target, Image.NEAREST)
    return cropped


def _build_prompt(palette: Palette) -> str:
    lines = [
        f"{name}: RGB({rgb[0]}, {rgb[1]}, {rgb[2]})"
        for name, rgb in zip(palette.names, palette.proxy_colors.tolist())
    ]
    return PROMPT_HEAD + "\n" + "\n".join(lines) + "\n" + PROMPT_TAIL + PAD_INSTRUCTION


class OpenAIImageEditBackend(MaskBackend):
    """OpenAI Image Edit (gpt-image-1 / 1.5) 后端。"""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-image-1.5",
        quality: str = "high",
        input_fidelity: str = "high",
        debug_dir: Path | None = None,
    ):
        key = _resolve_api_key(api_key, "OPENAI_API_KEY", "OpenAIImageEditBackend")
        from openai import OpenAI  # 延迟 import
        self._client = _make_openai_client(key)
        self.model = model
        self.quality = quality
        self.input_fidelity = input_fidelity
        self.debug_dir = Path(debug_dir) if debug_dir is not None else None

    def generate(self, image: Image.Image, palette: Palette) -> Image.Image:
        src = image.convert("RGB")
        canvas = _pick_canvas(*src.size)
        padded, eff_w, eff_h, _ = _pad_to_canvas(src, canvas)
        size_str = f"{canvas[0]}x{canvas[1]}"

        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            padded.save(self.debug_dir / "input_padded.png")

        prompt = _build_prompt(palette)
        result = self._client.images.edit(
            model=self.model,
            image=("input.png", _png_bytes(padded), "image/png"),
            prompt=prompt,
            size=size_str,
            quality=self.quality,
            input_fidelity=self.input_fidelity,
        )

        raw = base64.b64decode(result.data[0].b64_json)
        edited_full = Image.open(BytesIO(raw)).convert("RGB")
        if self.debug_dir is not None:
            edited_full.save(self.debug_dir / "raw_edited.png")

        return _crop_back(edited_full, eff_w, eff_h, src.size)


# ---------- 占位后端 ----------

class DoubaoBackend(MaskBackend):
    """豆包图像生成 API 后端（占位，未实现）。"""

    def __init__(self, api_key: str | None = None, **kwargs):
        self.api_key = api_key
        self.kwargs = kwargs

    def generate(self, image: Image.Image, palette: Palette) -> Image.Image:
        raise NotImplementedError("DoubaoBackend 尚未实现")


class LocalModelBackend(MaskBackend):
    """本地离线模型后端（占位，未实现）。"""

    def __init__(self, ckpt_path: Path | str | None = None, **kwargs):
        self.ckpt_path = Path(ckpt_path) if ckpt_path is not None else None
        self.kwargs = kwargs

    def generate(self, image: Image.Image, palette: Palette) -> Image.Image:
        raise NotImplementedError("LocalModelBackend 尚未实现")


BACKENDS: dict[str, Type[MaskBackend]] = {
    "openai": OpenAIImageEditBackend,
    "doubao": DoubaoBackend,
    "local":  LocalModelBackend,
}


def get_backend(name: str, **kwargs) -> MaskBackend:
    """根据名字构造后端。"""
    if name not in BACKENDS:
        raise ValueError(f"未知后端: {name!r}; 可选: {list(BACKENDS)}")
    return BACKENDS[name](**kwargs)


# ---------------------------------------------------------------------------
# Analyze 结果清洗（保证 present ⊆ candidates、groups ⊆ present、size/重叠预算）
# ---------------------------------------------------------------------------

def _sanitize_analyze(
    parsed: dict,
    candidates: list[str],
    group_size: int,
    max_overlap: int,
) -> dict:
    """把模型返回的 JSON 强制收敛到合法形态。

    - present ⊆ candidates，按 candidates 顺序去重
    - groups 中每个类必须在 present 里；超出预算的重复会被剔除
    - 每组最多 group_size 个；空组丢弃
    """
    cand_order = {c: i for i, c in enumerate(candidates)}

    raw_present = parsed.get("present", [])
    if not isinstance(raw_present, list):
        raw_present = []
    seen: set[str] = set()
    present: list[str] = []
    for x in raw_present:
        if isinstance(x, str) and x in cand_order and x not in seen:
            seen.add(x)
            present.append(x)
    present.sort(key=lambda c: cand_order[c])

    raw_groups = parsed.get("groups", [])
    if not isinstance(raw_groups, list):
        raw_groups = []
    present_set = set(present)
    use_count: dict[str, int] = {}
    groups: list[list[str]] = []
    for g in raw_groups:
        if not isinstance(g, list):
            continue
        cleaned: list[str] = []
        local_seen: set[str] = set()
        for x in g:
            if not isinstance(x, str) or x in local_seen or x not in present_set:
                continue
            used = use_count.get(x, 0)
            # 第一次使用免费；之后每次占 1 个 overlap 预算
            extra_used = sum(max(0, v - 1) for v in use_count.values())
            if used >= 1 and extra_used >= max_overlap:
                continue
            cleaned.append(x)
            local_seen.add(x)
            use_count[x] = used + 1
            if len(cleaned) >= group_size:
                break
        if cleaned:
            groups.append(cleaned)

    # 保证 present 中每个类至少进过一组（漏的类自成新组）
    covered = {c for g in groups for c in g}
    leftover = [c for c in present if c not in covered]
    while leftover:
        groups.append(leftover[:group_size])
        leftover = leftover[group_size:]

    return {"present": present, "groups": groups}


# ---------------------------------------------------------------------------
# PresenceFilter 抽象（与 MaskBackend 同构）
# ---------------------------------------------------------------------------

class PresenceFilter(ABC):
    """类别出席 + 分组器（C 方案：一次调用同时返回 present 与 groups）。

    输入：原图 + 候选类名（不含 unlabeled）
    输出：dict，结构::

        {
            "present": [str, ...],          # candidates 的子集，按出现顺序
            "groups":  [[str, ...], ...],   # 每组若干类，size <= group_size
        }

    约束：``groups`` 中所有类必须 ⊆ ``present``；group_size 默认 3，
    全局允许至多 ``max_overlap`` 个类跨组重复（用于补足三人组）。
    """

    @abstractmethod
    def analyze(
        self,
        image: Image.Image,
        candidates: list[str],
        group_size: int = 3,
        max_overlap: int = 1,
    ) -> dict:
        ...


# ---------- OpenAI Vision 默认实现 ----------

PRESENCE_SYSTEM_PROMPT = (
    "You are a strict visual classifier for autonomous-driving street scenes. "
    "Given an image and a list of candidate semantic classes, do TWO tasks: "
    "(1) Decide which classes are clearly visible in the image (be conservative; "
    "if uncertain, exclude the class). Do not infer occluded or off-frame objects. "
    "(2) Partition the visible classes into groups of at most GROUP_SIZE classes each, "
    "putting semantically/visually similar classes together (e.g. car/truck/bus, "
    "road/sidewalk/parking, vegetation/trunk/terrain). "
    "At most MAX_OVERLAP class total may appear in more than one group, used only "
    "when needed to fill a group up to GROUP_SIZE. Every class in the groups MUST "
    "be one of the visible classes. "
    "Reply ONLY with a single JSON object of the form: "
    "{\"present\": [\"name\", ...], \"groups\": [[\"name\", ...], ...]}."
)


class OpenAIVisionPresence(PresenceFilter):
    """用 OpenAI vision chat 模型（默认 gpt-4o）做类别出席判断。"""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-5.4",
        max_image_side: int = 1024,
    ):
        key = _resolve_api_key(api_key, "OPENAI_API_KEY", "OpenAIVisionPresence")
        from openai import OpenAI
        self._client = _make_openai_client(key)
        self.model = model
        self.max_image_side = max_image_side

    def _shrink(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        m = max(w, h)
        if m <= self.max_image_side:
            return img
        s = self.max_image_side / m
        return img.resize((int(round(w * s)), int(round(h * s))), Image.LANCZOS)

    def analyze(
        self,
        image: Image.Image,
        candidates: list[str],
        group_size: int = 3,
        max_overlap: int = 1,
    ) -> dict:
        if not candidates:
            return {"present": [], "groups": []}
        small = self._shrink(image.convert("RGB"))
        b64 = _png_b64(small)
        sys_prompt = PRESENCE_SYSTEM_PROMPT.replace(
            "GROUP_SIZE", str(group_size)
        ).replace("MAX_OVERLAP", str(max_overlap))
        example_groups = [
            candidates[i : i + group_size]
            for i in range(0, len(candidates), group_size)
        ]
        user_text = (
            "Candidate classes:\n"
            + ", ".join(candidates)
            + f"\n\nConstraints: group_size={group_size}, max_overlap={max_overlap}."
            + "\nReturn JSON exactly like: "
            + json.dumps({"present": [], "groups": example_groups})
        )
        resp = self._client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            temperature=0,
            messages=[
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{b64}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
        )
        try:
            parsed = json.loads(resp.choices[0].message.content or "{}")
        except json.JSONDecodeError:
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}
        return _sanitize_analyze(parsed, candidates, group_size, max_overlap)


# ---------- 占位 PresenceFilter ----------

class LocalVLMPresence(PresenceFilter):
    """本地视觉语言模型（VLM）做出席判断（占位，未实现）。"""

    def __init__(self, model_path: Path | str | None = None, **kwargs):
        self.model_path = Path(model_path) if model_path is not None else None
        self.kwargs = kwargs

    def analyze(
        self,
        image: Image.Image,
        candidates: list[str],
        group_size: int = 3,
        max_overlap: int = 1,
    ) -> dict:
        raise NotImplementedError("LocalVLMPresence 尚未实现")


class GroundingDINOPresence(PresenceFilter):
    """复用项目已有 GroundingDINO 做开放词检测后聚合（占位，未实现）。"""

    def __init__(
        self,
        ckpt_path: Path | str | None = None,
        config_path: Path | str | None = None,
        box_threshold: float = 0.3,
        text_threshold: float = 0.25,
        **kwargs,
    ):
        self.ckpt_path = Path(ckpt_path) if ckpt_path is not None else None
        self.config_path = Path(config_path) if config_path is not None else None
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.kwargs = kwargs

    def analyze(
        self,
        image: Image.Image,
        candidates: list[str],
        group_size: int = 3,
        max_overlap: int = 1,
    ) -> dict:
        raise NotImplementedError("GroundingDINOPresence 尚未实现")


PRESENCE_FILTERS: dict[str, Type[PresenceFilter]] = {
    "openai_vision":  OpenAIVisionPresence,
    "local_vlm":      LocalVLMPresence,
    "grounding_dino": GroundingDINOPresence,
}


def get_presence_filter(name: str, **kwargs) -> PresenceFilter:
    """根据名字构造 PresenceFilter。"""
    if name not in PRESENCE_FILTERS:
        raise ValueError(
            f"未知 PresenceFilter: {name!r}; 可选: {list(PRESENCE_FILTERS)}"
        )
    return PRESENCE_FILTERS[name](**kwargs)


# ---------------------------------------------------------------------------
# 编排器
# ---------------------------------------------------------------------------

class MaskGenerator:
    """编排 (presence_filter analyze) → 多组并发 backend → snap → 写盘。

    多组默认通过 ``ThreadPoolExecutor`` 并发调 backend；任一组抛异常则
    自动回退到串行重跑全部组（fail-fast 保留原始报错信息）。

    每组输出 ``{stem}_g{i}_mask_color.png`` / ``_mask_id.png``，
    元数据写入 ``{stem}_groups.json``。
    """

    def __init__(
        self,
        backend: MaskBackend,
        palette: Palette,
        presence_filter: PresenceFilter | None = None,
        group_size: int = 3,
        max_overlap: int = 1,
        max_workers: int = 4,
    ):
        if max_workers < 1:
            raise ValueError(f"max_workers 必须 >= 1, got {max_workers}")
        if group_size < 1:
            raise ValueError(f"group_size 必须 >= 1, got {group_size}")
        if max_overlap < 0:
            raise ValueError(f"max_overlap 必须 >= 0, got {max_overlap}")
        self.backend = backend
        self.palette = palette
        self.presence_filter = presence_filter
        self.group_size = group_size
        self.max_overlap = max_overlap
        self.max_workers = max_workers

    def run(
        self,
        image_path: Path,
        output_dir: Path | None = None,
        save_raw: bool = False,
    ) -> tuple[dict[str, list[Path]], list[np.ndarray]]:
        """运行多组流水线。

        Returns:
            paths: 各类输出路径（color/id/meta，可选 raw）。
            list_masks: 跨所有组聚合的「每类一张」二值掩码列表。
                每个元素 shape ``[1, H, W]``、dtype ``uint8``、像素值为
                ``0`` 或该类 ``cid``（跳过 unlabeled=0）。与
                ``services/def_function.py`` 中 SAM 路径的 ``list_masks``
                以及 ``ImageSegmentation.merge_by_depth_priority`` 的输入
                约定一致。若同一 cid 被多组各画一次，会出现重复条目，
                本期不去重。
        """
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        src = Image.open(image_path).convert("RGB")
        all_cands = [n for n in self.palette.names if n != "unlabeled"]

        # 1) 调一次 vision：拿 present + groups
        if self.presence_filter is not None:
            result = self.presence_filter.analyze(
                src, all_cands, self.group_size, self.max_overlap,
            )
            present = result.get("present") or []
            groups  = result.get("groups")  or []
            print(
                f"presence: keep {len(present)}/{len(all_cands)} classes -> {present}"
            )
            if not present:
                # 兜底：一类都没在场 -> 不缩 palette，整体当一组
                present = all_cands
                groups = [all_cands]
            elif not groups:
                groups = [present]
        else:
            present = all_cands
            groups = [all_cands]

        out = Path(output_dir) if output_dir is not None else image_path.parent
        out.mkdir(parents=True, exist_ok=True)
        stem = image_path.stem
        workers = max(1, min(self.max_workers, len(groups)))
        print(f"groups: {groups}")
        print(
            f"concurrency: {workers} "
            f"(max_workers={self.max_workers}, n_groups={len(groups)})"
        )

        # 2) 先写 _groups.json，崩溃也有现场
        meta_path = out / f"{stem}_groups.json"
        meta_path.write_text(json.dumps(
            {"presence": present, "groups": groups},
            ensure_ascii=False, indent=2,
        ))

        # 3) 跑每组：先并发，失败回退串行
        if workers > 1 and len(groups) > 1:
            try:
                results = self._run_groups_concurrent(
                    src, groups, stem, out, save_raw, workers,
                )
            except Exception as err:
                print(
                    f"concurrent run failed ({type(err).__name__}: {err}); "
                    f"falling back to sequential..."
                )
                results = self._run_groups_sequential(
                    src, groups, stem, out, save_raw,
                )
        else:
            results = self._run_groups_sequential(
                src, groups, stem, out, save_raw,
            )

        paths: dict[str, list[Path]] = {
            "color": [r["color"] for r in results],
            "id":    [r["id"]    for r in results],
            "meta":  [meta_path],
        }
        if save_raw:
            paths["raw"] = [r["raw"] for r in results]

        # 跨所有组聚合每类二值掩码（[1,H,W] uint8，值 0 或 cid，跳过 0）
        raw_masks: list[np.ndarray] = []
        for r in results:
            raw_masks.extend(r["masks"])

        # 冲突解决：同一 cid 被多组各画一次时，只保留所有副本都同意的像素（AND），
        # 其余冲突地方置 0；每个 cid 最终至多一张。空交集直接抛 RuntimeError。
        by_cid: dict[int, list[np.ndarray]] = {}
        order: list[int] = []  # 保持首次出现顺序
        for m in raw_masks:
            vals = np.unique(m)
            vals = vals[vals != 0]
            if vals.size != 1:
                continue  # 防御：单类掩码约定被破坏则跳过
            cid = int(vals[0])
            if cid not in by_cid:
                by_cid[cid] = []
                order.append(cid)
            by_cid[cid].append(m)

        list_masks: list[np.ndarray] = []
        for cid in order:
            ms = by_cid[cid]
            if len(ms) == 1:
                list_masks.append(ms[0])
                continue
            # 多张副本：逐像素 AND，只保留所有副本都标 cid 的像素
            agree = np.ones_like(ms[0], dtype=bool)
            for m in ms:
                agree &= (m == cid)
            inter_px = int(agree.sum())
            per_copy_px = [int((m == cid).sum()) for m in ms]
            if inter_px == 0:
                raise RuntimeError(
                    f"conflict: cid={cid} appeared in {len(ms)} groups but "
                    f"intersection is empty; per-copy pixel counts={per_copy_px}"
                )
            print(
                f"conflict: cid={cid} appeared in {len(ms)} groups "
                f"(per-copy px={per_copy_px}) -> kept intersection ({inter_px} px)"
            )
            list_masks.append(agree.astype(np.uint8) * cid)

        # ---- per-class 可视化：黑底 + 语义色，每类一张 PNG ----
        class_color_paths: list[Path] = []
        names = list(getattr(self.palette, "names", []))
        colors = getattr(self.palette, "colors", None)
        for m in list_masks:
            if m is None or m.size == 0:
                continue
            vals = np.unique(m)
            vals = vals[vals != 0]
            if vals.size != 1:
                continue
            cid = int(vals[0])
            if colors is not None and 0 <= cid < len(colors):
                rgb = tuple(int(c) for c in colors[cid])
            else:
                rgb = (128, 128, 128)
            name = names[cid] if 0 <= cid < len(names) else f"cid{cid}"
            safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)

            H, W = m.shape[-2], m.shape[-1]
            canvas = np.zeros((H, W, 3), dtype=np.uint8)
            region = (m[0] > 0)
            canvas[region] = rgb
            cls_path = out / f"{stem}_class_{cid:03d}_{safe_name}_color.png"
            Image.fromarray(canvas, mode="RGB").save(cls_path)
            class_color_paths.append(cls_path)
        paths["class_color"] = class_color_paths

        return paths, list_masks

    # --- 单组流水线（线程安全：不读写共享可变状态） ---
    def _run_one_group(
        self,
        src: Image.Image,
        group: list[str],
        gi: int,
        stem: str,
        out: Path,
        save_raw: bool,
    ) -> dict:
        eff_palette = self.palette.subset(group)
        raw_mask = self.backend.generate(src, eff_palette)
        color_mask, id_mask = self._snap(raw_mask, eff_palette)
        color_path = out / f"{stem}_g{gi}_mask_color.png"
        id_path    = out / f"{stem}_g{gi}_mask_id.png"
        color_mask.save(color_path)
        id_mask.save(id_path)
        raw_path = None
        if save_raw:
            raw_path = out / f"{stem}_g{gi}_mask_raw.png"
            raw_mask.save(raw_path)

        # 把本组 id_mask 拆成「每类一张」二值掩码（[1,H,W] uint8，0/cid）
        id_arr = np.asarray(id_mask, dtype=np.uint8)
        present_ids = np.unique(id_arr)
        present_ids = present_ids[present_ids != 0]  # 跳过 unlabeled
        masks_per_class: list[np.ndarray] = []
        for cid in present_ids:
            cid_int = int(cid)
            binary = (id_arr == cid_int).astype(np.uint8) * cid_int
            masks_per_class.append(binary[None, ...])  # [1, H, W]

        return {
            "gi": gi, "group": group,
            "color": color_path, "id": id_path, "raw": raw_path,
            "masks": masks_per_class,
        }

    def _run_groups_sequential(
        self,
        src: Image.Image,
        groups: list[list[str]],
        stem: str,
        out: Path,
        save_raw: bool,
    ) -> list[dict]:
        return [
            self._run_one_group(src, g, gi, stem, out, save_raw)
            for gi, g in enumerate(groups)
        ]

    def _run_groups_concurrent(
        self,
        src: Image.Image,
        groups: list[list[str]],
        stem: str,
        out: Path,
        save_raw: bool,
        workers: int,
    ) -> list[dict]:
        results: list[dict | None] = [None] * len(groups)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    self._run_one_group, src, g, gi, stem, out, save_raw,
                ): gi
                for gi, g in enumerate(groups)
            }
            for fut in as_completed(futs):
                gi = futs[fut]
                results[gi] = fut.result()  # 任一异常向上抛
        return [r for r in results if r is not None]

    # 颜色吸附：每个像素 → palette 里最近邻颜色对应的类
    # 注意：距离计算用 int32，避免 int16 溢出（参见 user memory）
    # white_thresh: 三通道都 >= 该阈值的像素直接标 unlabeled，
    #   修复模型把"未标注"区域画成白色而不是黑色，导致最近邻吸到亮色代理类的 bug
    @staticmethod
    def _snap(
        img: Image.Image, palette: Palette, chunk_rows: int = 64,
        white_thresh: int = 240,
    ) -> tuple[Image.Image, Image.Image]:
        arr = np.asarray(img.convert("RGB"), dtype=np.int32)  # (H, W, 3)
        h, w, _ = arr.shape
        flat = arr.reshape(-1, 3)                              # (N, 3)
        match_pal = palette.proxy_colors.astype(np.int32)      # (K, 3)

        # ★ 预处理：近白像素 -> unlabeled（palette[0] 永远是 unlabeled）
        white_mask = (flat >= white_thresh).all(axis=1)

        nearest = np.empty(flat.shape[0], dtype=np.int64)
        chunk = chunk_rows * 1024
        for start in range(0, flat.shape[0], chunk):
            end = min(start + chunk, flat.shape[0])
            d = flat[start:end, None, :] - match_pal[None, :, :]   # (n, K, 3)
            dist = (d * d).sum(axis=-1)                             # (n, K)
            nearest[start:end] = dist.argmin(axis=1)

        nearest[white_mask] = 0

        id_flat = palette.ids[nearest]
        color_flat = palette.colors[nearest]

        id_img = Image.fromarray(id_flat.reshape(h, w), mode="L")
        color_img = Image.fromarray(color_flat.reshape(h, w, 3), mode="RGB")
        return color_img, id_img


# ---------------------------------------------------------------------------
# 可视化（per-class 半透明叠加 + 冲突高亮，便于人工检查）
# ---------------------------------------------------------------------------

def visualize_per_class_masks(
    image_path: Path,
    list_masks: list[np.ndarray],
    palette: Palette,
    output_dir: Path | None = None,
    alpha: float = 0.5,
) -> dict[str, Path]:
    """把 list_masks 里每个类别的二值掩码用 palette 真色叠加到原图上。

    每个 cid 单独输出一张 ``{stem}_overlay_c{cid:02d}_{name}.png``，不产总览。
    跨类冲突可视化请用 :func:`visualize_conflict_overlay`。
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    out = Path(output_dir) if output_dir is not None else image_path.parent
    out.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem

    img = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    id2name = dict(zip(palette.ids.tolist(), palette.names))
    id2color = {
        int(cid): palette.colors[i].astype(np.float32)
        for i, cid in enumerate(palette.ids.tolist())
    }

    paths: dict[str, Path] = {}
    for m in list_masks:
        vals = np.unique(m)
        vals = vals[vals != 0]
        if vals.size != 1:
            continue
        cid = int(vals[0])
        name = id2name.get(cid, f"id{cid}")
        color = id2color.get(cid, np.array([255, 0, 0], dtype=np.float32))
        region = (m[0] > 0)
        single = img.copy()
        single[region] = (1 - alpha) * single[region] + alpha * color
        outp = out / f"{stem}_overlay_c{cid:02d}_{name}.png"
        Image.fromarray(single.clip(0, 255).astype(np.uint8), mode="RGB").save(outp)
        paths[f"c{cid}"] = outp
    return paths


def visualize_conflict_overlay(
    image_path: Path,
    list_masks: list[np.ndarray],
    output_dir: Path | None = None,
    alpha: float = 0.7,
) -> Path:
    """跨类冲突可视化：被 >=2 个不同 cid 同时覆盖的像素涂成纯红。

    同 cid 多副本应已在 ``MaskGenerator.run`` 里被 AND 折叠，
    所以 ``count >= 2`` 必然意味着不同 cid 之间在该像素重叠。
    无冲突时仍写一张原图副本，便于脚本化对比。
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    out = Path(output_dir) if output_dir is not None else image_path.parent
    out.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem

    img = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    H, W = img.shape[:2]

    count = np.zeros((H, W), dtype=np.uint16)
    for m in list_masks:
        count += (m[0] > 0).astype(np.uint16)
    conflict = count >= 2
    n_conflict = int(conflict.sum())
    print(f"conflict pixels (>=2 classes overlap): {n_conflict}")

    overlay = img.copy()
    if n_conflict > 0:
        red = np.array([255, 0, 0], dtype=np.float32)
        overlay[conflict] = (1 - alpha) * overlay[conflict] + alpha * red
    outp = out / f"{stem}_overlay_conflicts.png"
    Image.fromarray(overlay.clip(0, 255).astype(np.uint8), mode="RGB").save(outp)
    return outp


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    DEFAULT_IMAGE = Path(
        "/home/admin625/Project/PointLabel/SemanticKITTI_mini/04/image_0/000000.png"
    )
    DEFAULT_PALETTE = Path(
        "/home/admin625/Project/PointLabel/config/scatter_label.yaml"
    )

    # 跨多个语义簇，验证 vision 模型能把同类聚到一组
    palette = Palette.from_yaml(
        DEFAULT_PALETTE,
        keep=[
            "car", "road", "parking", "sidewalk", "building", 
            "vegetation", "trunk", "terrain", "pole", "traffic-sign", "sky",
            "person", "bicycle",
        ],
        use_proxy=True,
    )
    print(f"palette: {len(palette.ids)} classes -> {palette.names}, "
          f"proxy_active={palette.proxy_active}")

    backend  = get_backend("openai")                  # 读 OPENAI_API_KEY
    presence = get_presence_filter("openai_vision")   # 读 OPENAI_API_KEY
    gen = MaskGenerator(
        backend, palette,
        presence_filter=presence,
        group_size=3,
        max_overlap=1,
        max_workers=4,
    )

    paths, list_masks = gen.run(
        DEFAULT_IMAGE, output_dir=DEFAULT_IMAGE.parent, save_raw=True,
    )
    for tag, plist in paths.items():
        for p in plist:
            print(f"  {tag:5s} -> {p}")
    print(f"per-class masks: {len(list_masks)}")
    for i, m in enumerate(list_masks):
        vals = np.unique(m).tolist()
        print(f"  mask[{i}] shape={m.shape} dtype={m.dtype} values={vals}")

    overlays = visualize_per_class_masks(
        DEFAULT_IMAGE, list_masks, palette,
        output_dir=DEFAULT_IMAGE.parent, alpha=0.5,
    )
    print(f"per-class overlays: {len(overlays)} files")
    for k, pth in overlays.items():
        print(f"  overlay[{k}] -> {pth}")

    conflict_path = visualize_conflict_overlay(
        DEFAULT_IMAGE, list_masks,
        output_dir=DEFAULT_IMAGE.parent, alpha=0.7,
    )
    print(f"conflict overlay -> {conflict_path}")

