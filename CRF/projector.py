import numpy as np
import cv2
import sys
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import triangulate, unary_union
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from PIL import Image
import os
import png
from ..core.geometry import read_calib,projection_matrix_for_image
# sys.path.append('/home/elon/Projects/ip_basic-master')  # 根据你的路径保留
from . import depth_map_utils


class PointCloudProjector:
    def __init__(self, calib_path: str):
       
        self.calib_path = calib_path


    def _alpha_shape(self, points, alpha):
        if len(points) < 4:
            return MultiPoint(points).convex_hull
        tri = Delaunay(points)
        triangles = points[tri.simplices]

        def triangle_area(pts):
            a, b, c = pts
            return 0.5 * np.linalg.norm(np.cross(b - a, c - a))

        def edge_length(a, b):
            return np.linalg.norm(a - b)

        good_triangles = []
        for triangle in triangles:
            a, b, c = triangle
            area = triangle_area(triangle)
            circum_r = (edge_length(a, b) * edge_length(b, c) * edge_length(c, a)) / (4.0 * area + 1e-10)
            if circum_r < 1.0 / alpha:
                good_triangles.append(Polygon(triangle))

        if not good_triangles:
            return MultiPoint(points).convex_hull

        return unary_union(good_triangles)

    def complete_single_depth_image(self, depth_image,
                                    fill_type='fast',
                                    extrapolate=True,
                                    blur_type='gaussian'):
        """
        完成单张深度图补全。

        参数:
            depth_image (str): 输入深度图。
            fill_type (str): 补全算法类型，支持 'fast' 或 'multiscale'。
            extrapolate (bool): 是否外推边界。
            blur_type (str): 模糊类型，可选 'bilateral' 或 'gaussian'。

        返回:
            final_depths (np.ndarray): 补全后的深度图，float32 格式，单位为米。
        """


        projected_depths = np.float32(depth_image / 256.0)

        

        if fill_type == 'fast':
            final_depths = depth_map_utils.fill_in_fast(
                projected_depths, extrapolate=extrapolate, blur_type=blur_type
            )
        elif fill_type == 'multiscale':
            final_depths, _ = depth_map_utils.fill_in_multiscale(
                projected_depths, extrapolate=extrapolate,
                blur_type=blur_type, show_process=False
            )
        else:
            raise ValueError(f"无效的 fill_type: {fill_type}")

        

        return final_depths

    def _to_homogeneous(self, xyz):
        """把点云统一成 (4, N) 形状的齐次坐标。"""
        xyz = np.asarray(xyz)
        if xyz.ndim != 2:
            raise ValueError("velo/xyz 维度必须是 2D")
        # (3, N)
        if xyz.shape[0] == 3:
            ones = np.ones((1, xyz.shape[1]), dtype=xyz.dtype)
            return np.vstack([xyz, ones])
        # (N, 3)
        if xyz.shape[1] == 3:
            ones = np.ones((xyz.shape[0], 1), dtype=xyz.dtype)
            return np.hstack([xyz, ones]).T
        # (4, N)
        if xyz.shape[0] == 4:
            return xyz
        # (N, 4)
        if xyz.shape[1] == 4:
            return xyz.T
        raise ValueError(f"unexpected velo shape: {xyz.shape}")
      

    def project(self, img_path, bin_path, output_prefix="result", alpha=0.01):
        scan = np.fromfile(bin_path, dtype=np.float32).reshape((-1, 4))
        xyz = scan[:, :3].astype(np.float32)

        calib = read_calib(self.calib_path)
        P = np.asarray(projection_matrix_for_image(calib, img_path), dtype=np.float32)[:3, :4]

        pts_h = np.concatenate(
            [xyz, np.ones((xyz.shape[0], 1), dtype=np.float32)],
            axis=1
        )   # (N,4)

        proj = (P @ pts_h.T).T   # (N,3)
        z = proj[:, 2]

        eps = 1e-6
        valid_z = np.isfinite(z) & (z > eps)
        proj = proj[valid_z]
        z = proj[:, 2]

        uv = proj[:, :2] / z[:, None]
        u = uv[:, 0]
        v = uv[:, 1]

        image = mpimg.imread(img_path)
        IMG_H, IMG_W = image.shape[:2]

        # —— 关键修复：四舍五入到像素后再做“整数边界筛选” —— #
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        in_bounds_pix = (ui >= 0) & (ui < IMG_W) & (vi >= 0) & (vi < IMG_H)
        
        
        if not np.any(in_bounds_pix):
            # 没有落在图像内的点，直接返回空结果
            image_array = np.zeros((IMG_H, IMG_W), dtype=np.int16)
            mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
            out_put = self.complete_single_depth_image(image_array)
            return image_array, mask, out_put

        # 过滤（像素与深度用同一掩码；alpha shape 用对应的浮点 u,v）
        ui = ui[in_bounds_pix]
        vi = vi[in_bounds_pix]
        z  = z[in_bounds_pix]
        u_in = u[in_bounds_pix]   # for alpha shape
        v_in = v[in_bounds_pix]

        # 构建深度图（int16）；同一像素多点保留“更近”的（z 更小）
        image_array = np.zeros((IMG_H, IMG_W), dtype=np.int16)
        depth_vals = (z * 256.0).astype(np.int16)

        lin_idx = vi * IMG_W + ui                 # 一定不会越界
        order = np.argsort(depth_vals)            # 近 → 远（小 → 大）
        lin_sorted = lin_idx[order]
        depth_sorted = depth_vals[order]
        uniq_lin, first_pos = np.unique(lin_sorted, return_index=True)

        flat = image_array.ravel()
        flat[uniq_lin] = depth_sorted[first_pos]
        image_array = flat.reshape(IMG_H, IMG_W)

        # 2D 点用于 alpha shape（用浮点坐标更平滑）
        points_2d = np.vstack((u_in, v_in)).T
        shape_poly = self._alpha_shape(points_2d, alpha)

        mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        if not shape_poly.is_empty:
            int_coords = np.array(shape_poly.exterior.coords).round().astype(np.int32)
            cv2.fillPoly(mask, [int_coords], 255)

        out_put = self.complete_single_depth_image(image_array)

        # Image.fromarray(image_array, 'I;16').save(f"{output_prefix}_depth.png")
        # Image.fromarray(mask).save(f"{output_prefix}_mask.png")
        return image_array, mask, out_put

if __name__ == "__main__":
    # 示例用法
    projector = PointCloudProjector('./testing/calib/calib.txt')
    depth_map, mask, output= projector.project(
        img_path='/data/elon/semantic_kitti/sequences/00/image_2/000007.png',
        bin_path='/data/elon/semantic_kitti/sequences/00/velodyne/000007.bin',
        output_prefix='./000007',
        alpha=0.01,
    )
    
    
    save_path = "completed_depth.png"
    print(output.shape)
    with open(save_path, 'wb') as f:
        output_uint16 = (output * 256).astype(np.uint16)
        writer = png.Writer(width=output.shape[1],
                            height=output.shape[0],
                            bitdepth=16,
                            greyscale=True)
        writer.write(f, output_uint16)
