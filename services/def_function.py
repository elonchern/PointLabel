# -*- coding: utf-8 -*-
import numpy as np
from PIL import Image
import torch
import matplotlib.pyplot as plt
import datetime
import os
from ..core.config import LabelConfig
from ..external.sam_adapter import (
    sam_model_registry,
    SamAutomaticMaskGenerator,
    SamPredictor,
)


class ImageSegmentation:
    def __init__(self, checkpoint_path: str, device_id: int = 0):
        # 设备优先用 CUDA；不可用则回退 CPU
        if torch.cuda.is_available():
            self.device = torch.device(f"cuda:{device_id}")
        else:
            self.device = torch.device("cpu")

        self.sam = None
        self.mask_generator = None
        self.predictor = None
        self.load_sam_model(checkpoint_path)

    def load_sam_model(self, checkpoint_path: str):
        """加载 SAM 模型和生成器"""
        model_type = "vit_b"  # 如需与配置联动，可传参或从 config 读取
        self.sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        self.sam.to(self.device)
        self.mask_generator = SamAutomaticMaskGenerator(self.sam)
        self.predictor = SamPredictor(self.sam)

    def apply_segmentation(self, image_rgb: np.ndarray) -> Image.Image:
        """自动掩码 + 颜色叠加，可视化。返回 PIL.Image"""
        if self.sam is None or self.mask_generator is None:
            raise ValueError("SAM 模型未加载")

        masks = self.mask_generator.generate(image_rgb)
        overlay = np.zeros_like(image_rgb, dtype=np.uint8)

        # 随机色上色
        for m in masks:
            color = (np.random.rand(3) * 255).astype(np.uint8)
            for i in range(3):
                overlay[..., i] = np.where(m["segmentation"], color[i], overlay[..., i])

        pil_image = Image.fromarray(image_rgb)
        pil_overlay = Image.fromarray(overlay)
        blended = Image.blend(pil_image, pil_overlay, alpha=0.7)
        return blended

    def merge_by_depth_priority(self, list_masks, depth: np.ndarray) -> np.ndarray:
        H, W = depth.shape
        eps = 1e-6
        N = len(list_masks)
        if N == 0:
            return np.zeros((1, H, W), dtype=np.uint8)

        weighted = np.zeros((N, H, W), dtype=np.float32)
        for i, m in enumerate(list_masks):
            binary = (m[0] > 0).astype(np.float32)
            weighted[i] = binary * (1.0 / (depth + eps))

        winner = np.argmax(weighted, axis=0)

        merged = np.zeros((H, W), dtype=np.uint8)
        for i, m in enumerate(list_masks):
            # 约定：单类别掩码，值为该类别 id
            vals = np.unique(m[0])
            vals = vals[vals > 0]
            if len(vals) != 1:
                continue
            cid = int(vals[0])
            merged[(winner == i) & (m[0] > 0)] = cid

        return merged[None, ...].astype(np.uint8)  # [1,H,W]


    def visualize_mask(self, image, mask_list, label_cfg, alpha=0.5, 
                        save=True, save_dir="."):
        """
        将分割 mask 可视化并覆盖到原图上，并保存 PNG（带时间戳）。
        同时保存每个 mask 的单独覆盖结果。

        Args:
            image: np.ndarray, [H, W, 3], uint8/RGB
            mask_list: list[np.ndarray], 每个元素 [H, W]，值为 label 或 0
            label_cfg: 提供 get_color_by_index(int(label)) 方法的对象
            alpha: float, 透明度 (0~1)
            show: bool, 是否显示最终结果
            save: bool, 是否保存结果
            save_dir: str, 保存目录

        Returns:
            overlay: np.ndarray, [H, W, 3], uint8，叠加结果
        """
        # 保证浮点计算
        image = image[:, :, [2, 1, 0]]
        img_float = image.astype(np.float32)
        overlay = img_float.copy()

        if save and not os.path.exists(save_dir):
            os.makedirs(save_dir)

        for i, mask in enumerate(mask_list):
            m = np.squeeze(mask)  # [H, W]
            if m.max() == 0:
                continue

            # 当前 mask 的标签与颜色
            label = int(m.max())
            color = np.array(label_cfg.get_color_by_index(label), dtype=np.float32)  # [3]

            # 二维区域掩码（关键修正点）：对该区域的3个通道一起混合
            region = (m > 0)

            # 单独可视化（基于原图）
            single_overlay = img_float.copy()
            single_overlay[region] = (1 - alpha) * single_overlay[region] + alpha * color
            single_overlay = single_overlay.clip(0, 255).astype(np.uint8)

            if save:
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                fn = f"mask_{label}_{i}_{ts}.png"
                sp = os.path.join(save_dir, fn)
                plt.imsave(sp, single_overlay)  # 确保是 uint8，颜色即为 RGB
                print(f"单独 mask 保存成功: {sp}")

            # 叠加到总图（基于 overlay）
            overlay[region] = (1 - alpha) * overlay[region] + alpha * color

        overlay = overlay.clip(0, 255).astype(np.uint8)


        if save:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            fn = f"segmentation_result_{ts}.png"
            sp = os.path.join(save_dir, fn)
            plt.imsave(sp, overlay)
            
        return overlay
    def semantic_segmentation(
        self,
        image: np.ndarray,
        scatter_label: str,
        label_config: str,
        depth: np.ndarray,
    ) -> np.ndarray:
        """
        image: HxWx3 (BGR/RGB 皆可，只要与 set_image 一致)
        scatter_label: 点标注文件路径（yaml/json）
        label_config: 标签定义文件路径（yaml/json）
        depth: HxW 深度/可见性图（用于优先级融合）
        """
        # 注意：extract_unique_labels 的参数顺序是 (json_path(labels_def), yaml_path(scatter))
        unique_labels = LabelConfig.extract_unique_labels(label_config, scatter_label)

        self.predictor.set_image(image)  # [H, W, 3]

        list_masks = []
        for label in unique_labels:
            pos_pos, pos_lab, neg_pos, neg_lab = LabelConfig.extract_positions_by_label(
                scatter_label, label_config, int(label)
            )
            if pos_pos.size == 0:
                continue

            if neg_pos.size == 0:
                input_point = pos_pos
                input_label = pos_lab
            else:
                input_point = np.concatenate([pos_pos, neg_pos], axis=0)
                input_label = np.concatenate([pos_lab, neg_lab], axis=0)

            masks, scores, logits = self.predictor.predict(
                point_coords=input_point,
                point_labels=input_label,
                multimask_output=True,
            )

            # 细化一次
            mask_input = logits[np.argmax(scores), :, :]
            masks, _, _ = self.predictor.predict(
                point_coords=input_point,
                point_labels=input_label,
                mask_input=mask_input[None, :, :],
                multimask_output=False,
            )

            masks = masks.astype(np.uint8) * int(label)  # 单通道 * 类别 id
            list_masks.append(masks)
            del masks, scores, logits

            label_cfg = LabelConfig(label_config)
            
        # overlay = self.visualize_mask(image, list_masks, label_cfg, alpha=1.0)
        merged = self.merge_by_depth_priority(list_masks, depth)
        return merged