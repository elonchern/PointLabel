# scatterlabel/services/image_seg.py
import os
import cv2
from .def_function import ImageSegmentation  # 这里改成同级导入

class SAMWrapper:
    def __init__(self, checkpoint: str):
        self.sam = ImageSegmentation(checkpoint)

    def segment_to_file(self, image_path: str) -> str:
        img = cv2.imread(image_path)
        blended = self.sam.apply_segmentation(img)  # PIL.Image
        save_dir = os.path.join(os.path.dirname(image_path), "segment", "image")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, os.path.basename(image_path))
        blended.save(save_path, "png")
        return save_path
