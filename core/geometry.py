# scatterlabel/core/geometry.py
import numpy as np
import re
from pathlib import Path
def read_calib(calib_path: str):
    """
    读取 calib.txt（含多相机 Pk/Trk），返回字典：
      - 单项：'P0','P1',... -> (3,4)，'Tr0','Tr1',... -> (4,4)
      - 聚合：'P_map' -> {idx: (3,4)}, 'Tr_map' -> {idx: (4,4)}
      - 兼容：若存在单个 'Tr:'，则额外给出 calib['Tr'] (4,4)
    """
    calib_all = {}
    with open(calib_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key, value = line.split(':', 1)
            vals = [float(x) for x in value.strip().split()]
            calib_all[key.strip()] = np.array(vals, dtype=np.float64)

    calib = {"P_map": {}, "Tr_map": {}}

    for key, arr in calib_all.items():
        mP = re.fullmatch(r"P(\d+)", key)
        mT = re.fullmatch(r"Tr(\d+)", key)

        if mP:
            idx = int(mP.group(1))
            if arr.size != 12:
                raise ValueError(f"{key} 期望 12 个数(3x4)，但得到 {arr.size}")
            P = arr.reshape(3, 4)
            calib[f"P{idx}"] = P
            calib["P_map"][idx] = P
            continue

        if mT:
            idx = int(mT.group(1))
            if arr.size == 12:
                Tr = np.eye(4); Tr[:3, :4] = arr.reshape(3, 4)
            elif arr.size == 16:
                Tr = arr.reshape(4, 4)
            else:
                raise ValueError(f"{key} 期望 12(3x4) 或 16(4x4) 个数，但得到 {arr.size}")
            calib[f"Tr{idx}"] = Tr
            calib["Tr_map"][idx] = Tr
            continue

        # 兼容：单个 Tr（无编号）
        if key == "Tr":
            if arr.size == 12:
                Tr = np.eye(4); Tr[:3, :4] = arr.reshape(3, 4)
            elif arr.size == 16:
                Tr = arr.reshape(4, 4)
            else:
                raise ValueError(f"Tr 期望 12 或 16 个数，但得到 {arr.size}")
            calib["Tr"] = Tr  # 仅作默认值兼容使用

    return calib

def select_points_in_frustum(points_2d, x1, y1, x2, y2):
    keep = (points_2d[:,0] > x1) & (points_2d[:,1] > y1) & (points_2d[:,0] < x2) & (points_2d[:,1] < y2)
    return keep


def camera_index_from_path(image_path: str) -> int:
    p = Path(image_path).resolve()
    # 目录名 image_k
    for part in p.parts:
        m = re.fullmatch(r"image_(\d+)", part)
        if m:
            return int(m.group(1))
    # 文件名中 ..._camk_...
    m = re.search(r"_cam(\d+)_", p.name)
    if m:
        return int(m.group(1))
    raise ValueError(f"无法从路径解析相机序号：{image_path}")



def projection_matrix_for_image(calib: dict, image_path: str) -> np.ndarray:
    idx = camera_index_from_path(image_path)
    P_key  = f"P{idx}"
    Tr_key = f"Tr{idx}"

    # 取 P
    if P_key in calib:
        P = calib[P_key]
    elif "P_map" in calib and idx in calib["P_map"]:
        P = calib["P_map"][idx]
    else:
        raise KeyError(f"缺少 {P_key}")

    # 取 Tr（优先 Tr{idx}，其次单个 Tr）
    if Tr_key in calib:
        Tr = calib[Tr_key]
    elif "Tr_map" in calib and idx in calib["Tr_map"]:
        Tr = calib["Tr_map"][idx]
    elif "Tr" in calib:
        Tr = calib["Tr"]
    else:
        raise KeyError(f"缺少 {Tr_key}（且无默认 Tr）")

    return P @ Tr



def map_pointcloud_to_image(xyz, im_shape, proj_matrix):
    """
    xyz: (N,3) lidar点云 (lidar坐标系)
    im_shape: (H,W)
    proj_matrix: 相机的投影矩阵 (3x4)
    """
    H, W = im_shape

    # 齐次坐标
    pts = np.concatenate([xyz, np.ones((xyz.shape[0], 1), dtype=np.float32)], axis=1)  # (N,4)

    P = np.asarray(proj_matrix, dtype=np.float32)[:3, :4]

    proj = (P @ pts.T).T   # (N,3)
    z = proj[:, 2]

    # 只保留相机前方的点
    in_front = z > 0

    uv = proj[:, :2] / z[:, None]

    in_bounds = (
        (uv[:, 0] >= 0) & (uv[:, 0] < W) &
        (uv[:, 1] >= 0) & (uv[:, 1] < H)
    )

    keep_idx = in_front & in_bounds
    points_img = uv[keep_idx].astype(np.float32)

    return keep_idx, points_img
