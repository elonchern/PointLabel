# scatterlabel/services/semantic.py
import re
from pathlib import Path
import os, numpy as np, cv2
import matplotlib.pyplot as plt

from ..CRF.projector import PointCloudProjector
from ..CRF.crf_refiner import CRFRefiner
from ..core.config import LabelConfig
from ..services.label_fuser import NAMFLabelFuser
from ..visualization.visualize import point2cam_label, labeled_point2ply
from .image_seg import SAMWrapper
from ..core.geometry import read_calib, select_points_in_frustum,projection_matrix_for_image,map_pointcloud_to_image
class SemanticPipeline:
    def __init__(self, config):
        self.cfg = config
        self.sam = SAMWrapper(config.sam_checkpoint)

    def compute_visibility(self,depth: np.ndarray,
                        eps: float = 1e-6,
                        normalize: bool = True,
                        clip_percentiles=(2.0, 98.0),
                        gamma: float = 1.0) -> np.ndarray:
        """计算可见性图 V = 1/(depth + eps)，并可选做可视化友好的归一化/裁剪/伽马"""
        V = 1.0 / (depth + eps)

        if not normalize:
            return V.astype(np.float32)

        # 为了显示更稳，做分位裁剪 + 归一化 + 可选 gamma
        vmin, vmax = np.percentile(V[np.isfinite(V)], clip_percentiles)
        Vc = np.clip(V, vmin, vmax)
        Vc = (Vc - vmin) / (vmax - vmin + 1e-12)  # -> [0,1]
        if gamma != 1.0:
            Vc = np.power(Vc, gamma)
        return Vc.astype(np.float32)    



    def run_2d3d(self, image_path: str, ann_index=None, save_dir_2d: str = None) -> dict:
        """
        纯计算方法，不调用任何 Qt UI。
        返回 dict: {"img_vis": str, "ply_path": str|None}
        """
        if ann_index is None:
            raise RuntimeError("ann_index 未初始化：请确保传入 DatasetIndex 实例。")
        
        image = cv2.imread(image_path)
        stem = os.path.splitext(os.path.basename(image_path))[0]
        
        # 获取散点标注文件的路径：
        try:
            scatter_label_path = ann_index.resolve(image_path)  # 绝对路径
        except FileNotFoundError:
            return None  # 数据库里没有映射时就用 None（按需处理）
        
        # scatter_label_path = os.path.join(self.cfg.scatter_label, f"{stem}.json")
        
        # 深度/投影 —— 自动把任意 image_0~image_5 替换为 velodyne，并改后缀为 .bin
        p = Path(image_path)
        parts = list(p.parts)
        for i, name in enumerate(parts):
            if re.fullmatch(r"image_\d+", name):
                parts[i] = "velodyne"
                break
        else:
            raise ValueError(f"路径中未找到 image_k 目录：{image_path}")
        pcd_path = str(Path(*parts).with_suffix(".bin"))
        if not os.path.exists(pcd_path):
            raise FileNotFoundError(f"点云不存在：{pcd_path}")
        projector = PointCloudProjector(self.cfg.calib)
        depth_map, mask, output = projector.project(img_path=image_path, bin_path=pcd_path, output_prefix='./000007', alpha=0.01)

        # 2D 语义
        V_vis = self.compute_visibility(output, eps=1e-6, normalize=True, clip_percentiles=(2,98), gamma=1.0)
        plt.imshow(V_vis, cmap='jet')
        plt.axis('off')
        plt.colorbar()
        plt.tight_layout()
        plt.savefig("visibility_map.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        merged = self.sam.sam.semantic_segmentation(image, scatter_label_path, self.cfg.label_config, output)
        refiner = CRFRefiner(edge_boost=5.0, iterations=4)
        # merged = refiner.refine(merged, output) # 优化的CRF效果并不理想
        merged = refiner.fill_only_unlabeled(merged, output)

        save_dir = save_dir_2d or self.cfg.label_2D
        if not save_dir:
            raise ValueError("未配置 2D 标签目录，请在设置中指定。")
        os.makedirs(save_dir, exist_ok=True)
               
        seg_name = ann_index.default_seg_name(image_path,ext=".png")
        img_vis  = os.path.join(save_dir, seg_name)
        # === 写入数据库：token = 原始图像路径(image_path)，value = 分割结果路径(img_vis) ===
        try:
            ann_index.upsert_seg(image_path, img_vis)
        except Exception:
            pass

        # 保存 raw class-id .npy（[H, W] uint8），供 Repair Mask 工具加载/编辑
        try:
            raw_name = ann_index.default_seg_name(image_path, ext=".npy")
            raw_npy = os.path.join(save_dir, raw_name)
            merged_arr = np.asarray(merged)
            class_map = merged_arr[0] if merged_arr.ndim == 3 else merged_arr
            np.save(raw_npy, class_map.astype(np.uint8))
            ann_index.upsert_seg2d_raw(image_path, raw_npy)
        except Exception:
            import traceback; traceback.print_exc()

        label_cfg = LabelConfig(self.cfg.label_config)
        image_t = np.transpose(image, (2,0,1))
        point2cam_label(np.transpose(merged, (1,2,0)), image_t, img_vis, label_cfg)
        

        # 3D 回投
        calib = read_calib(self.cfg.calib)
        proj_matrix = projection_matrix_for_image(calib, image_path)
        # calib = read_calib(self.cfg.calib)
        # proj_matrix = calib['P2'] @ calib['Tr']
        
        
        point_cloud = np.fromfile(pcd_path, dtype=np.float32).reshape(-1,4)
        xyz = point_cloud[:,:3]
        H, W = image.shape[:2]
        keep_idx, points_uv = map_pointcloud_to_image(xyz, (H, W), proj_matrix)


        # 与 [H, W, C] 的数组索引对齐：先从 (u,v) 变成 (row=v, col=u)
        # 再做 floor + clip，避免越界
        rows = np.floor(points_uv[:, 1]).astype(np.int64)  # v -> row
        cols = np.floor(points_uv[:, 0]).astype(np.int64)  # u -> col
        rows = np.clip(rows, 0, H - 1)
        cols = np.clip(cols, 0, W - 1)

        # 原始点到图像的索引（全局下标）
        point2img_index = np.arange(xyz.shape[0])[keep_idx]  # (M,)

        # 语义 mask: [C, H, W] -> [H, W, C]
        merged_t = np.transpose(merged, (1, 2, 0))  # [H, W, C]

        # 读取投影到的像素标签
        proj_labels = merged_t[rows, cols]  # (M, C)
        # 如果只有单通道，把它变成 (M,)
        if proj_labels.ndim == 2 and proj_labels.shape[1] == 1:
            proj_labels_1c = proj_labels[:, 0]
        else:
            # 如果 C>1，这里按需选择通道或做 argmax
            # 例：proj_labels_1c = np.argmax(proj_labels, axis=1)  # 若是概率/置信度
            proj_labels_1c = proj_labels.squeeze()

        # 回填到点云空间
        pseudo = np.zeros(xyz.shape[0], dtype=np.int32)
        pseudo[point2img_index] = proj_labels_1c        
                

        # 保存 3D
        save_dir_3d = self.cfg.labels_3D
        if not save_dir_3d:
            raise ValueError("未配置 3D 标签目录：请设置 ui.config_label_3D 或 cfg.labels_3D / cfg.label_3D")
        
        # 👉 如果目录不存在就创建
        os.makedirs(save_dir_3d, exist_ok=True)

        # 仅用 ann_index 生成标准文件名（无兜底解析）
        seg3d_name = ann_index.default_seg3d_name(image_path, ext=".npy")  # 例如 04_cam0_000000.npy
        seg3d_path = os.path.join(save_dir_3d, seg3d_name)

        np.save(seg3d_path, pseudo.astype(np.uint8)) # pseudo labels = [N,], uint8 array

        # 严格写库（失败直接抛出）
        ann_index.upsert_seg3d(image_path, seg3d_path)



        # 所有相机的 3D 伪标签 .npy
        seg3d_paths = ann_index.list_seg3d(image_path)

        fuser = NAMFLabelFuser(
            radius=0.25,
            min_neighbors=5,
            use_imbalance_weight_in_stage2=True,  # 若不想要阶段2的类别权重，改为 False
            weight_mode="log_inv",
            weight_alpha=1.0,
            tie_eps=1e-6
        )
        # seg3d_paths = ['/home/elon/Workshops/Scatter-annotation/ScatterLabel/SemanticKITTI_mini/label_3D/04_cam5_000000.npy']
                    # '/home/user/ScatterLabel_v2/data/kitti_2D3D/labels_3D/04_cam1_000000.npy', 
                    # '/home/user/ScatterLabel_v2/data/kitti_2D3D/labels_3D/04_cam2_000000.npy', 
                    # '/home/user/ScatterLabel_v2/data/kitti_2D3D/labels_3D/04_cam3_000000.npy', 
                    # '/home/user/ScatterLabel_v2/data/kitti_2D3D/labels_3D/04_cam4_000000.npy', 
                    # '/home/user/ScatterLabel_v2/data/kitti_2D3D/labels_3D/04_cam5_000000.npy']
        fused_labels, conflict_idx = fuser.fuse(xyz, seg3d_paths, num_classes=None)
        # new_labels = np.full_like(fused_labels, 2)  # 创建一个和 fused_labels 同形状的数组，初始值为 2
        # new_labels[conflict_idx] = 1


        ply_path = None
        if getattr(self.cfg, 'labels_3D_vis', False):
            ply_name = ann_index.default_seg3d_name(image_path, ext=".ply")
            ply_path = os.path.join(self.cfg.labels_3D, ply_name)
            labeled_point2ply(xyz, fused_labels, ply_path, label_cfg)
            ann_index.upsert_ply3d(image_path, ply_path)
                
                
        
        return {"img_vis": img_vis, "ply_path": ply_path}