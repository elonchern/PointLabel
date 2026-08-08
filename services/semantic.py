# scatterlabel/services/semantic.py
import os
import warnings
import re
from pathlib import Path

import cv2
import numpy as np

from ..core.config import LabelConfig
from ..core.geometry import (
    map_pointcloud_to_image,
    projection_matrix_for_image,
    read_calib,
)
from ..CRF.crf_refiner import CRFRefiner
from ..CRF.projector import PointCloudProjector
from ..services.label_fuser import NAMFLabelFuser
from ..visualization.visualize import labeled_point2ply, point2cam_label
from .gen_semantic import run_generative_2d, build_generator, visible_subdir


def _resolve_pcd_path(image_path: str) -> str:
    """把 ``<seq>/image_k/<stem>.png`` 中的 ``image_k`` 替换为 ``velodyne``，并改 ``.bin``。"""
    p = Path(image_path)
    parts = list(p.parts)
    for i, name in enumerate(parts):
        if re.fullmatch(r"image_\d+", name):
            parts[i] = "velodyne"
            break
    else:
        raise ValueError(f"路径中未找到 image_k 目录：{image_path}")
    pcd = str(Path(*parts).with_suffix(".bin"))
    if not os.path.exists(pcd):
        raise FileNotFoundError(f"点云不存在：{pcd}")
    return pcd



def _export_depth_visualization(depth_map, image_path: str, visible_root: str) -> None:
    """Render the DWVF depth map as a rainbow PNG + alpha overlay to <Visible>/<seq>/<cam>/<stem>/.

    Debug-only artifact: never registered in DatasetIndex, failures are swallowed with a warning.
    """
    try:
        depth = np.asarray(depth_map)
        if depth.ndim != 2 or depth.size == 0:
            warnings.warn(f"depth-vis: unexpected depth shape {depth.shape}, skip")
            return

        out_dir = visible_subdir(visible_root, image_path)
        out_dir.mkdir(parents=True, exist_ok=True)

        valid = depth > 0
        norm = np.zeros_like(depth, dtype=np.uint8)
        if valid.any():
            d_min = float(depth[valid].min())
            d_max = float(depth[valid].max())
            span = d_max - d_min
            if span > 1e-6:
                norm[valid] = np.clip(
                    (depth[valid] - d_min) / span * 255.0, 0, 255
                ).astype(np.uint8)
            else:
                norm[valid] = 128
        rainbow = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        rainbow[~valid] = 0

        cv2.imwrite(str(out_dir / "depth_rainbow.png"), rainbow)

        base = cv2.imread(image_path)
        if base is not None:
            if base.shape[:2] != rainbow.shape[:2]:
                rainbow_r = cv2.resize(rainbow, (base.shape[1], base.shape[0]),
                                       interpolation=cv2.INTER_NEAREST)
                valid_r = cv2.resize(valid.astype(np.uint8), (base.shape[1], base.shape[0]),
                                     interpolation=cv2.INTER_NEAREST).astype(bool)
            else:
                rainbow_r, valid_r = rainbow, valid
            overlay = base.copy()
            alpha = 0.6
            blended = cv2.addWeighted(rainbow_r, alpha, base, 1.0 - alpha, 0.0)
            overlay[valid_r] = blended[valid_r]
            cv2.imwrite(str(out_dir / "depth_overlay.png"), overlay)
    except Exception as _e:
        warnings.warn(f"depth-vis export failed: {_e}")


class SemanticPipeline:
    def __init__(self, config):
        self.cfg = config
        self._generator = None  # lazily built, reused across frames to keep httpx client alive

    # ------------------------------------------------------------------
    # 2D 阶段：生成式分割 → seg2d_raw + 可视化 PNG
    # ------------------------------------------------------------------
    def run_2d(self, image_path: str, ann_index=None, save_dir_2d: str = None) -> dict:
        if ann_index is None:
            raise RuntimeError("ann_index 未初始化：请确保传入 DatasetIndex 实例。")

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图像：{image_path}")

        # 1) 若启用 DWVF，先投影 LiDAR 获取 completed 深度图
        depth_map = None
        if getattr(self.cfg, "use_dwvf", True):
            try:
                pcd_path = _resolve_pcd_path(image_path)
                projector = PointCloudProjector(self.cfg.calib)
                _, _, depth_map = projector.project(
                    img_path=image_path,
                    bin_path=pcd_path,
                    output_prefix="./_proj_tmp",
                    alpha=0.01,
                )
            except Exception as _dwvf_err:
                warnings.warn(f"DWVF: 深度投影失败，回退 priority merge。原因：{_dwvf_err}")
                depth_map = None

        # 1.5) 可选：把 DWVF 用的深度图导出为彩虹图（调试用，不入库）
        if depth_map is not None and bool(getattr(self.cfg, "export_depth_vis", True)):
            visible_root = getattr(self.cfg, "visible", "")
            if visible_root:
                _export_depth_visualization(depth_map, image_path, visible_root)

        # 2) 调用生成式 pipeline，写到 visible/<seq>/<cam>/<stem>/
        if self._generator is None:
            self._generator = build_generator(self.cfg)
        merged, gen_dir = run_generative_2d(image_path, self.cfg, depth_map=depth_map, _gen=self._generator)  # merged: [1,H,W] uint8

        save_dir = save_dir_2d or self.cfg.label_2D
        if not save_dir:
            raise ValueError("未配置 2D 标签目录，请在设置中指定。")
        os.makedirs(save_dir, exist_ok=True)

        # 2) 保存 raw class-id .npy
        raw_name = ann_index.default_seg_name(image_path, ext=".npy")
        raw_npy = os.path.join(save_dir, raw_name)
        merged_arr = np.asarray(merged)
        class_map = merged_arr[0] if merged_arr.ndim == 3 else merged_arr
        np.save(raw_npy, class_map.astype(np.uint8))

        # 3) 可视化 PNG（不做 CRF；3D 阶段才 CRF）
        seg_name = ann_index.default_seg_name(image_path, ext=".png")
        img_vis = os.path.join(save_dir, seg_name)
        label_cfg = LabelConfig(self.cfg.label_config)
        image_t = np.transpose(image, (2, 0, 1))
        merged_hwc = np.transpose(merged_arr if merged_arr.ndim == 3 else merged_arr[None, ...], (1, 2, 0))
        point2cam_label(merged_hwc, image_t, img_vis, label_cfg)

        # 4) 写库
        try:
            ann_index.upsert_seg(image_path, img_vis)
        except Exception:
            pass
        try:
            ann_index.upsert_seg2d_raw(image_path, raw_npy)
        except Exception:
            import traceback; traceback.print_exc()
        try:
            ann_index.upsert_gen_dir(image_path, gen_dir)
        except Exception:
            import traceback; traceback.print_exc()

        return {"img_vis": img_vis, "seg2d_raw": raw_npy, "gen_dir": gen_dir}

    # ------------------------------------------------------------------
    # 3D 阶段：读 seg2d_raw → 投影 + CRF → seg3d + NAMF 融合 → ply
    # ------------------------------------------------------------------
    def run_3d(self, image_path: str, ann_index=None) -> dict:
        if ann_index is None:
            raise RuntimeError("ann_index 未初始化：请确保传入 DatasetIndex 实例。")

        # 1) 读 seg2d_raw（必须先跑 2D）
        try:
            raw_npy = ann_index.resolve_seg2d_raw(image_path)
        except Exception as exc:
            raise RuntimeError(
                f"未找到 2D 分割原始结果（请先点击 2D Segment 按钮）：{exc}"
            )
        class_map = np.load(raw_npy).astype(np.uint8)
        if class_map.ndim == 3:
            class_map = class_map[0]

        # 2) 投影获取深度
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图像：{image_path}")

        pcd_path = _resolve_pcd_path(image_path)
        projector = PointCloudProjector(self.cfg.calib)
        depth_map, mask, output = projector.project(
            img_path=image_path, bin_path=pcd_path,
            output_prefix='./_proj_tmp', alpha=0.01,
        )

        # 3) CRF 仅填充未标注像素
        merged = class_map[None, ...]  # [1, H, W]
        refiner = CRFRefiner(edge_boost=5.0, iterations=4)
        merged = refiner.fill_only_unlabeled(merged, output)

        # 4) 投影到 3D：把每个落在像素内的点取 mask 上的标签
        calib = read_calib(self.cfg.calib)
        proj_matrix = projection_matrix_for_image(calib, image_path)

        point_cloud = np.fromfile(pcd_path, dtype=np.float32).reshape(-1, 4)
        xyz = point_cloud[:, :3]
        H, W = image.shape[:2]
        keep_idx, points_uv = map_pointcloud_to_image(xyz, (H, W), proj_matrix)

        rows = np.clip(np.floor(points_uv[:, 1]).astype(np.int64), 0, H - 1)
        cols = np.clip(np.floor(points_uv[:, 0]).astype(np.int64), 0, W - 1)
        point2img_index = np.arange(xyz.shape[0])[keep_idx]

        merged_t = np.transpose(merged, (1, 2, 0))  # [H, W, C]
        proj_labels = merged_t[rows, cols]
        if proj_labels.ndim == 2 and proj_labels.shape[1] == 1:
            proj_labels_1c = proj_labels[:, 0]
        else:
            proj_labels_1c = proj_labels.squeeze()

        pseudo = np.zeros(xyz.shape[0], dtype=np.int32)
        pseudo[point2img_index] = proj_labels_1c

        # 5) 保存 seg3d
        save_dir_3d = self.cfg.labels_3D
        if not save_dir_3d:
            raise ValueError("未配置 3D 标签目录，请在设置中指定。")
        os.makedirs(save_dir_3d, exist_ok=True)
        seg3d_name = ann_index.default_seg3d_name(image_path, ext=".npy")
        seg3d_path = os.path.join(save_dir_3d, seg3d_name)
        np.save(seg3d_path, pseudo.astype(np.uint8))
        ann_index.upsert_seg3d(image_path, seg3d_path)

        # 6) NAMF 融合所有相机的 seg3d
        seg3d_paths = ann_index.list_seg3d(image_path)
        fuser = NAMFLabelFuser(
            radius=0.25,
            min_neighbors=5,
            use_imbalance_weight_in_stage2=True,
            weight_mode="log_inv",
            weight_alpha=1.0,
            tie_eps=1e-6,
        )
        fused_labels, conflict_idx = fuser.fuse(xyz, seg3d_paths, num_classes=None)

        ply_path = None
        if getattr(self.cfg, 'labels_3D_vis', False):
            label_cfg = LabelConfig(self.cfg.label_config)
            ply_name = ann_index.default_seg3d_name(image_path, ext=".ply")
            ply_path = os.path.join(self.cfg.labels_3D, ply_name)
            labeled_point2ply(xyz, fused_labels, ply_path, label_cfg)
            ann_index.upsert_ply3d(image_path, ply_path)

        return {"ply_path": ply_path, "seg3d_path": seg3d_path}
