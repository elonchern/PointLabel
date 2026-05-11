# scatterlabel/services/image_seg.py
import os
import cv2
import numpy as np
from .def_function import ImageSegmentation  # 这里改成同级导入

class SAMWrapper:
    def __init__(self, checkpoint: str):
        self.sam = ImageSegmentation(checkpoint)
        self._cached_key = None  # cache key for predictor.set_image

    def segment_to_file(self, image_path: str) -> str:
        img = cv2.imread(image_path)
        blended = self.sam.apply_segmentation(img)  # PIL.Image
        save_dir = os.path.join(os.path.dirname(image_path), "segment", "image")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, os.path.basename(image_path))
        blended.save(save_path, "png")
        return save_path

    # ------------------------------------------------------------------
    # Interactive prompt API (used by the repair toolbar)
    # ------------------------------------------------------------------
    def set_image_cached(self, image_bgr: np.ndarray, cache_key) -> None:
        """Run predictor.set_image only when ``cache_key`` differs from cache.

        The expensive image encoding (~200-400ms) is amortized across many
        clicks so per-click latency drops to ~10-30ms (mask decoder only).
        """
        if self._cached_key == cache_key:
            return
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        self.sam.predictor.set_image(rgb)
        self._cached_key = cache_key

    def predict_with_points(self, points_xy, point_labels) -> np.ndarray:
        """Predict a single mask from positive/negative point prompts.

        Requires :meth:`set_image_cached` to have been called for the current
        image. Returns a ``(H, W)`` bool ndarray.
        """
        pts = np.asarray(points_xy, dtype=np.float32)
        lbls = np.asarray(point_labels, dtype=np.int32)
        masks, _scores, _logits = self.sam.predictor.predict(
            point_coords=pts,
            point_labels=lbls,
            multimask_output=False,
        )
        return masks[0].astype(bool)
