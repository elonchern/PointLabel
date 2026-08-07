# -*- coding: utf-8 -*-
"""SAM 2 video-mode temporal mask propagation for ScatterLabel."""

import os
import tempfile
import numpy as np
import torch
from pathlib import Path
from PIL import Image


class TemporalPropagator:
    """
    Propagates a seg2d_raw semantic mask to N subsequent frames via SAM 2 video mode.

    One instance is kept alive in the main window (singleton per config) so the model
    stays loaded between calls (~2 GB VRAM).  Call unload() to free VRAM if needed.

    Conflict resolution: larger class_id overwrites smaller (same policy as DWVF).
    """

    def __init__(self, config):
        self.cfg = config
        self._predictor = None  # lazy singleton

    # ------------------------------------------------------------------
    # Model lifecycle
    # ------------------------------------------------------------------

    def _load_predictor(self):
        """Lazy-load SAM 2 predictor once and keep it resident."""
        if self._predictor is not None:
            return self._predictor
        checkpoint = getattr(self.cfg, "sam2_checkpoint", "")
        model_cfg  = getattr(self.cfg, "sam2_model_cfg", "sam2_hiera_b+.yaml")
        if not checkpoint or not Path(checkpoint).exists():
            raise FileNotFoundError(
                f"SAM 2 checkpoint not found: {checkpoint!r}. "
                "Please set sam2_checkpoint in path_config.yaml or Settings."
            )
        from ..external.sam2_adapter import build_sam2_video_predictor
        device = getattr(self.cfg, "device", "cuda")
        self._predictor = build_sam2_video_predictor(model_cfg, checkpoint, device=device)
        return self._predictor

    def unload(self):
        self._predictor = None
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Core propagation
    # ------------------------------------------------------------------

    def propagate(
        self,
        source_image_path: str,
        frame_paths: list,
        ann_index,
        save_dir: str,
        progress_callback=None,
    ) -> dict:
        """
        Propagate seg2d_raw from *source_image_path* to *frame_paths*.

        Returns
        -------
        dict  {frame_path: saved_npy_path}
        """
        # 1. Load source mask
        source_npy  = ann_index.resolve_seg2d_raw(source_image_path)
        source_mask = np.load(source_npy).astype(np.uint8)  # [H, W]
        H, W = source_mask.shape

        # 2. Gather valid class IDs (skip 0 = unlabeled)
        class_ids = sorted(set(source_mask.ravel().tolist()) - {0})
        if not class_ids:
            return {}

        # 3. Build ordered frame list [source, f1, f2, ..., fN]
        all_paths = [source_image_path] + list(frame_paths)

        predictor = self._load_predictor()

        # 4. SAM 2 requires a directory of JPEG frames named as integers
        results = {}
        with tempfile.TemporaryDirectory(prefix="scatterlabel_sam2_") as tmpdir:
            for i, fp in enumerate(all_paths):
                img = Image.open(fp).convert("RGB")
                img.save(os.path.join(tmpdir, f"{i:05d}.jpg"), "JPEG", quality=95)

            with torch.inference_mode():
                state = predictor.init_state(video_path=tmpdir)

                # 5. Register each class as a separate SAM 2 object at frame 0
                for obj_id in class_ids:
                    binary = (source_mask == obj_id)
                    predictor.add_new_mask(
                        state,
                        frame_idx=0,
                        obj_id=obj_id,
                        mask=binary,
                    )

                # 6. Propagate forward
                os.makedirs(save_dir, exist_ok=True)
                n_total = len(frame_paths)

                for frame_idx, obj_ids_out, mask_logits in predictor.propagate_in_video(state):
                    if frame_idx == 0:
                        continue  # skip the source frame itself

                    # Build semantic map — larger class_id wins on overlap
                    class_map = np.zeros((H, W), dtype=np.uint8)
                    obj_ids_list = (
                        obj_ids_out.tolist()
                        if hasattr(obj_ids_out, "tolist")
                        else list(obj_ids_out)
                    )
                    for obj_id in sorted(obj_ids_list):  # ascending so larger id overwrites
                        idx = obj_ids_list.index(obj_id)
                        m = (mask_logits[idx, 0].cpu().numpy() > 0.0)
                        class_map[m] = int(obj_id)

                    # Map frame_idx back to original path and save
                    target_path = all_paths[frame_idx]
                    raw_name = ann_index.default_seg_name(target_path, ext=".npy")
                    raw_npy  = os.path.join(save_dir, raw_name)
                    np.save(raw_npy, class_map)
                    ann_index.upsert_seg2d_raw(target_path, raw_npy)
                    results[target_path] = raw_npy

                    if progress_callback:
                        progress_callback(frame_idx, n_total, target_path)

                predictor.reset_state(state)

        return results
