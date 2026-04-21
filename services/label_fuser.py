import numpy as np

try:
    from scipy.spatial import cKDTree
    _HAS_CKD = True
except Exception:
    _HAS_CKD = False


class NAMFLabelFuser:
    """
    NAMF: Neighborhood-Assisted Majority Fusion
    （邻域辅助多数投票融合）

    功能：
    1) 阶段1：仅按频数多数投票融合（0类不参与，只有全0时才置0），并记录并列第一的冲突点。
    2) 阶段2：对冲突点，基于空间邻域再判（可选类别不均衡权重）。
    """

    def __init__(
        self,
        radius: float = 0.25,
        min_neighbors: int = 3,
        use_imbalance_weight_in_stage2: bool = True,
        weight_mode: str = "log_inv",  # "log_inv" | "sqrt_inv" | "inv"
        weight_alpha: float = 1.0,
        tie_eps: float = 1e-6,
    ):
        self.radius = float(radius)
        self.min_neighbors = int(min_neighbors)
        self.use_imbalance_weight_in_stage2 = bool(use_imbalance_weight_in_stage2)
        self.weight_mode = weight_mode
        self.weight_alpha = float(weight_alpha)
        self.tie_eps = float(tie_eps)

        # 诊断信息
        self.info_ = {}

    @staticmethod
    def _compute_class_weights(all_preds, num_classes, mode="log_inv", eps=1e-6, alpha=1.0):
        """基于整帧频次的逆向权重（忽略0类），用于阶段2（可选）"""
        flat = all_preds[all_preds != 0]
        freq = np.bincount(flat, minlength=num_classes).astype(np.float64)
        w = np.ones(num_classes, dtype=np.float64)
        if mode == "log_inv":
            w = 1.0 / np.log1p(alpha + freq + eps)
        elif mode == "sqrt_inv":
            w = 1.0 / np.sqrt(1.0 + freq)
        elif mode == "inv":
            w = 1.0 / (eps + freq)
        else:
            raise ValueError(f"Unknown weight mode: {mode}")
        w[0] = 1.0  # 0类保持1即可（阶段2里我们仍忽略0的竞争）
        # 归一化均值=1，便于数值稳定（可选）
        w = w * (num_classes / (w.sum() if w.sum() > 0 else num_classes))
        return w.astype(np.float32), freq.astype(np.int64)

    def fuse(
        self,
        xyz: np.ndarray,          # [N,3]
        seg_paths: list,          # 路径列表，每个 .npy 形状 [N]
        num_classes: int = None,  # 若不传，将自动推断
    ):
        assert xyz.ndim == 2 and xyz.shape[1] == 3, "xyz 应为 [N,3]"
        N = xyz.shape[0]
        assert len(seg_paths) > 0, "seg_paths 不可为空"

        # 读取与堆叠：all_preds [M,N]
        preds = []
        for p in seg_paths:
            y = np.load(p)
            assert y.shape == (N,), f"{p} 需要形状 [N]，得到 {y.shape}"
            preds.append(y.astype(np.int32))
        all_preds = np.stack(preds, axis=0)
        M = all_preds.shape[0]
        
        
        # ---------------------------------------------------- #
        # 统计每个点（列方向）非零项的数量
        nonzero_counts = np.count_nonzero(all_preds, axis=0)
        
        # 初始化一个布尔数组，表示每个点是否满足“非零项不同”的条件
        nonzero_unique_condition = np.zeros(all_preds.shape[1], dtype=bool)

        # 遍历每个点（列），判断非零项是否有两个以上不同的值
        for i in range(all_preds.shape[1]):
            nonzero_values = all_preds[:, i][all_preds[:, i] != 0]  # 取出该点的非零预测值
            if len(np.unique(nonzero_values)) >= 2:         # 至少两个不同的非零值
                nonzero_unique_condition[i] = True
                

        # 找出非零项数大于 1 的点的索引
        indices = np.where((nonzero_counts >= 2) & nonzero_unique_condition)[0]
        
        # 计算要选择的数量（20%）
        num_to_select = int(len(indices) * 1.0)

        # 从 indices 中随机选择 20%
        selected_indices = np.random.choice(indices, size=num_to_select, replace=False)
        
        # ---------------------------------------------------- #

        # 类别数
        if num_classes is None:
            num_classes = int(all_preds.max()) + 1
            if num_classes <= 1:
                raise ValueError("未检测到有效类别（可能全为0）。请显式指定 num_classes。")

        # ---------- 阶段1：严格多数投票（同权；0类不参与；全0才置0） ----------
        fused = np.zeros(N, dtype=np.int32)
        is_conflict = np.zeros(N, dtype=bool)
        top2_margin = np.zeros(N, dtype=np.float32)

        for i in range(N):
            votes = all_preds[:, i]  # [M]
            nonzero = votes[votes != 0]
            if nonzero.size == 0:
                # 全0情况
                fused[i] = 0
                is_conflict[i] = False
                top2_margin[i] = 0.0
                continue

            cnt = np.bincount(nonzero, minlength=num_classes).astype(np.float32)  # 只统计非零类
            # 取前两名判断冲突
            if cnt.max() == 0:  # 理论不会发生（因为 nonzero.size>0），保险判断
                fused[i] = 0
                continue
            # 前两名（同权计数）
            top2 = np.argpartition(-cnt, kth=1)[:2]
            best = top2[np.argmax(cnt[top2])]
            # margin：前两名计数差
            srt = np.sort(cnt[top2])[::-1]
            margin = float(srt[0] - (srt[1] if srt.size > 1 else 0.0))
            fused[i] = int(best)
            is_conflict[i] = (margin <= self.tie_eps)
            top2_margin[i] = margin

        conflict_idx = np.flatnonzero(is_conflict)

        # ---------- 阶段2：冲突点邻域再判 ----------
        class_weights = np.ones(num_classes, dtype=np.float32)
        class_freq = np.zeros(num_classes, dtype=np.int64)

        if conflict_idx.size > 0:
            # 可选：计算类别不均衡权重（仅用于阶段2）
            if self.use_imbalance_weight_in_stage2:
                class_weights, class_freq = self._compute_class_weights(
                    all_preds, num_classes, mode=self.weight_mode, alpha=self.weight_alpha
                )

            # 建邻域
            if _HAS_CKD:
                tree = cKDTree(xyz)
                nbrs_list = tree.query_ball_point(xyz[conflict_idx], r=self.radius)
            else:
                # 退化 O(N^2) 邻域
                diffs = xyz[None, :, :] - xyz[:, None, :]
                d2 = np.sum(diffs * diffs, axis=-1)
                nbrs_list = [np.flatnonzero(d2[idx] <= self.radius * self.radius).tolist()
                             for idx in conflict_idx]

            for k, i in enumerate(conflict_idx):
                nbrs = [j for j in nbrs_list[k] if j != i]
                if len(nbrs) < self.min_neighbors:
                    # 邻居太少，保留阶段1结果
                    continue

                # 统计邻域已融合标签（忽略0）
                labels = fused[nbrs]
                labels = labels[labels != 0]
                if labels.size == 0:
                    continue

                cnt = np.bincount(labels, minlength=num_classes).astype(np.float32)
                cnt[0] = 0.0
                # 阶段2可选加权（小类更有力）
                score = cnt * (class_weights if self.use_imbalance_weight_in_stage2 else 1.0)
                if np.all(score == 0):
                    continue
                fused[i] = int(np.argmax(score))

        # 记录诊断信息
        self.info_ = {
            "num_models": M,
            "num_points": N,
            "num_classes": num_classes,
            "stage1_conflict_count": int(conflict_idx.size),
            "stage1_top2_margin": top2_margin,  # 每点的前两名计数差
            "radius": self.radius,
            "min_neighbors": self.min_neighbors,
            "use_imbalance_weight_in_stage2": self.use_imbalance_weight_in_stage2,
            "weight_mode": self.weight_mode,
            "weight_alpha": self.weight_alpha,
            "class_weights_stage2": class_weights,
            "class_freq_stage2": class_freq,
        }

        return fused, selected_indices
