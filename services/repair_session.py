# -*- coding: utf-8 -*-
"""Repair session: in-memory editing of seg2d_raw .npy class maps.

All edits operate on ``working_label``. The original class map and the
on-disk file are not modified until :meth:`commit` is called. ``commit``
makes a ``.npy.bak`` of the previous file before overwriting.
"""
import os
import shutil
import numpy as np
import cv2


class RepairSession:
    def __init__(self, raw_npy_path: str, image_path: str):
        self.raw_npy_path = raw_npy_path
        self.image_path = image_path

        self.image_bgr = cv2.imread(image_path)
        if self.image_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        self.H, self.W = self.image_bgr.shape[:2]

        arr = np.load(raw_npy_path)
        if arr.ndim == 3:
            arr = arr[0] if arr.shape[0] == 1 else arr[..., 0]
        if arr.shape[:2] != (self.H, self.W):
            raise ValueError(
                f"npy shape {arr.shape[:2]} != image {(self.H, self.W)}"
            )
        self.original_label = arr.astype(np.int32).copy()
        self.working_label = self.original_label.copy()

        self.selection_mask = None  # (H, W) bool, or None
        # SAM session: temporary prompt points (NOT persisted)
        self.sam_points = []        # list[(x, y)]
        self.sam_labels = []        # list[int], 1=positive, 0=negative
        self.sam_baseline = None    # snapshot of working_label before SAM session

    # ------------------------------------------------------------------
    def set_selection(self, mask):
        self.selection_mask = mask.astype(bool) if mask is not None else None
        # Switching selection invalidates current SAM session
        self.sam_points = []
        self.sam_labels = []
        self.sam_baseline = None

    def has_selection(self) -> bool:
        return self.selection_mask is not None and bool(self.selection_mask.any())

    # ------------------------------------------------------------------
    def apply_clear(self) -> bool:
        if not self.has_selection():
            return False
        self.working_label[self.selection_mask] = 0
        return True

    def apply_assign(self, label_id: int) -> bool:
        if not self.has_selection():
            return False
        self.working_label[self.selection_mask] = int(label_id)
        return True

    # ------- SAM-assisted refine -------
    def begin_sam_session(self):
        """Snapshot working_label so each SAM predict refreshes from same base."""
        self.sam_baseline = self.working_label.copy()
        self.sam_points = []
        self.sam_labels = []

    def add_sam_point(self, x: int, y: int, label: int = 1):
        """Append a prompt point. label: 1=positive (foreground), 0=negative."""
        self.sam_points.append((int(x), int(y)))
        self.sam_labels.append(1 if int(label) else 0)

    def apply_sam_mask(self, sam_mask: np.ndarray, label_id: int):
        """Restore baseline, then apply (sam_mask & selection_mask) = label_id."""
        if self.sam_baseline is None:
            self.sam_baseline = self.working_label.copy()
        self.working_label = self.sam_baseline.copy()
        sel = (
            self.selection_mask
            if self.selection_mask is not None
            else np.ones_like(sam_mask, dtype=bool)
        )
        final = sam_mask.astype(bool) & sel
        self.working_label[final] = int(label_id)

    def end_sam_session(self):
        """Commit current SAM result into baseline-less state for next op."""
        self.sam_baseline = None
        self.sam_points = []
        self.sam_labels = []

    # ------------------------------------------------------------------
    def rollback(self):
        self.working_label = self.original_label.copy()
        self.selection_mask = None
        self.sam_points = []
        self.sam_labels = []
        self.sam_baseline = None

    def commit(self) -> str:
        bak = self.raw_npy_path + ".bak"
        if os.path.exists(self.raw_npy_path):
            shutil.copy2(self.raw_npy_path, bak)
        np.save(self.raw_npy_path, self.working_label.astype(np.int32))
        # New baseline = just-saved state
        self.original_label = self.working_label.copy()
        self.selection_mask = None
        self.sam_points = []
        self.sam_labels = []
        self.sam_baseline = None
        return self.raw_npy_path
