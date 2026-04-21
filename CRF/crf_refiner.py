import numpy as np
import cv2
import pydensecrf.densecrf as dcrf
from pydensecrf.utils import unary_from_labels, create_pairwise_gaussian, create_pairwise_bilateral

import numpy as np
import cv2
import pydensecrf.densecrf as dcrf
from pydensecrf.utils import unary_from_labels, create_pairwise_gaussian, create_pairwise_bilateral
from scipy.ndimage import generic_filter

class CRFRefiner:
    def __init__(self, gt_prob=0.7, iterations=1,
                 gaussian_sdims=(3, 3),
                 bilateral_sdims=(10, 10),
                 compat_gaussian=3,
                 compat_bilateral=10,
                 edge_boost=5.0,
                 normalize_depth=True,
                 depth_similarity_thresh=0.1,
                 window_size=3):
        self.gt_prob = gt_prob
        self.iterations = iterations
        self.gaussian_sdims = gaussian_sdims
        self.bilateral_sdims = bilateral_sdims
        self.compat_gaussian = compat_gaussian
        self.compat_bilateral = compat_bilateral
        self.edge_boost = edge_boost
        self.normalize_depth = normalize_depth
        self.depth_similarity_thresh = depth_similarity_thresh
        self.window_size = window_size
        self.depth_thresh = depth_similarity_thresh

    def fill_unlabeled_with_depth(self, seg, depth):
        H, W = seg.shape
        filled = seg.copy()

        # 标记为 0 的像素位置
        mask_unlabeled = (seg == 0)

        # 使用一个窗口进行邻域搜索
        kernel_size = 5
        pad = kernel_size // 2

        padded_seg = np.pad(seg, pad, mode='edge')
        padded_depth = np.pad(depth, pad, mode='edge')

        for y in range(H):
            for x in range(W):
                if not mask_unlabeled[y, x]:
                    continue

                center_depth = depth[y, x]

                y0, y1 = y, y + kernel_size
                x0, x1 = x, x + kernel_size

                local_seg = padded_seg[y0:y1, x0:x1]
                local_depth = padded_depth[y0:y1, x0:x1]

                mask_valid = (local_seg != 0) & (np.abs(local_depth - center_depth) < self.depth_similarity_thresh)
                if np.any(mask_valid):
                    labels, counts = np.unique(local_seg[mask_valid], return_counts=True)
                    filled[y, x] = labels[np.argmax(counts)]  # 用出现频率最多的标签填充

        return filled

    def refine(self, segment, depth_map):
        seg = segment[0]
        H, W = seg.shape

        if self.normalize_depth:
            depth_map = (depth_map - np.min(depth_map)) / (np.max(depth_map) - np.min(depth_map) + 1e-8)

        # ---- STEP 1: 用深度图填充未定义区域 ----
        filled_seg = self.fill_unlabeled_with_depth(seg, depth_map)

        # ---- STEP 2: 仅保留出现的类别 ----
        unique_labels = np.unique(filled_seg)
        label_mapping = {label: idx for idx, label in enumerate(unique_labels)}
        reverse_mapping = {idx: label for label, idx in label_mapping.items()}
        seg_mapped = np.vectorize(label_mapping.get)(filled_seg)
        n_classes = len(unique_labels)

        # ---- STEP 3: 构建 CRF ----
        d = dcrf.DenseCRF2D(W, H, n_classes)
        unary = unary_from_labels(seg_mapped.astype(np.int32), n_classes, gt_prob=self.gt_prob)
        d.setUnaryEnergy(unary)

        # ---- STEP 4: 添加 Gaussian Pairwise ----
        gaussian = create_pairwise_gaussian(sdims=self.gaussian_sdims, shape=(H, W))
        d.addPairwiseEnergy(gaussian, compat=self.compat_gaussian)

        # ---- STEP 5: 利用深度边缘增强 bilateral feature ----
        grad_x = cv2.Sobel(depth_map, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(depth_map, cv2.CV_32F, 0, 1, ksize=3)
        edge_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        edge_magnitude = edge_magnitude / (np.max(edge_magnitude) + 1e-8)

        edge_boosted_depth = depth_map + self.edge_boost * edge_magnitude
        bilateral_feat = edge_boosted_depth[:, :, None].astype(np.float32)

        bilateral = create_pairwise_bilateral(
            sdims=self.bilateral_sdims,
            schan=(1,),
            img=bilateral_feat,
            chdim=2
        )
        d.addPairwiseEnergy(bilateral, compat=self.compat_bilateral)

        # ---- STEP 6: CRF 推理 ----
        Q = d.inference(self.iterations)
        MAP = np.argmax(Q, axis=0).reshape((H, W))
        MAP_original = np.vectorize(reverse_mapping.get)(MAP)

        # ---- STEP 7: 保留原始非0标签，仅更新原始为0的位置 ----
        refined_output = seg.copy()
        refined_output[seg == 0] = MAP_original[seg == 0]

        return refined_output[None, ...]
    

    def fill_only_unlabeled(self, segment, depth_map):
        seg = segment[0]
        H, W = seg.shape
        result = seg.copy()

        if self.normalize_depth:
            depth_map = (depth_map - np.min(depth_map)) / (np.max(depth_map) - np.min(depth_map) + 1e-8)

        for iteration in range(self.iterations):
            updated = False

            pad = self.window_size // 2
            padded_seg = np.pad(result, pad, mode='reflect')
            padded_depth = np.pad(depth_map, pad, mode='reflect')

            for y in range(H):
                for x in range(W):
                    if result[y, x] != 0:
                        continue  # 只填补原始为 0 的区域

                    center_depth = depth_map[y, x]

                    seg_patch = padded_seg[y:y+self.window_size, x:x+self.window_size]
                    depth_patch = padded_depth[y:y+self.window_size, x:x+self.window_size]

                    mask = (seg_patch != 0) & (np.abs(depth_patch - center_depth) < self.depth_thresh)
                    if np.any(mask):
                        candidates, counts = np.unique(seg_patch[mask], return_counts=True)
                        result[y, x] = candidates[np.argmax(counts)]
                        updated = True

            if not updated:
                break  # 没有新的像素被填充，可以提前退出

        return result[None, ...]

    