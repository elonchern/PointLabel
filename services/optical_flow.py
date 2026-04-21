# -*- coding: utf-8 -*-
import os
import json
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F

from ..external.gmflow_adapter import (
    GMFlow,
    InputPadder,
    frame_utils,
    save_vis_flow_tofile,
    forward_backward_consistency_check,
)


def update_coordinates_with_flow(flow: np.ndarray, positions: list, H: int, W: int):
    """根据光流更新散点标注坐标。"""
    updated = []
    for p in positions:
        x, y = map(lambda v: int(round(v)), p.get("pos", [0, 0]))
        if 0 <= x < W and 0 <= y < H:
            dx, dy = flow[y, x]
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H:
                updated.append({"pos": [int(round(nx)), int(round(ny))], "label": p.get("label")})
    return updated


@torch.no_grad()
def inference_optical_flow(
    ui,
    model,
    filenames,
    scatter_label,
    output_path,
    padding_factor=8,
    inference_size=None,
    paired_data=False,
    save_flo_flow=False,
    attn_splits_list=None,
    corr_radius_list=None,
    prop_radius_list=None,
    pred_bidir_flow=False,
    fwd_bwd_consistency_check=False,
):
    model.eval()
    os.makedirs(output_path, exist_ok=True)

    stride = 2 if paired_data else 1
    if paired_data:
        assert len(filenames) % 2 == 0

    for test_id in range(0, len(filenames) - 1, stride):
        image1 = np.array(frame_utils.read_gen(filenames[test_id]), dtype=np.uint8)
        image2 = np.array(frame_utils.read_gen(filenames[test_id + 1]), dtype=np.uint8)

        if image1.ndim == 2:  # 灰度图处理
            image1 = np.tile(image1[..., None], (1, 1, 3))
            image2 = np.tile(image2[..., None], (1, 1, 3))
        else:
            image1 = image1[..., :3]
            image2 = image2[..., :3]

        image1 = torch.from_numpy(image1).permute(2, 0, 1).float()
        image2 = torch.from_numpy(image2).permute(2, 0, 1).float()

        if inference_size in ("", None):
            inference_size = None

        if inference_size is None:
            padder = InputPadder(image1.shape, padding_factor=padding_factor)
            image1, image2 = padder.pad(image1[None].cuda(), image2[None].cuda())
        else:
            image1, image2 = image1[None].cuda(), image2[None].cuda()

        # 尺寸缩放（可选）
        if inference_size is not None:
            assert isinstance(inference_size, (list, tuple))
            ori_size = image1.shape[-2:]
            image1 = F.interpolate(image1, size=inference_size, mode="bilinear", align_corners=True)
            image2 = F.interpolate(image2, size=inference_size, mode="bilinear", align_corners=True)

        results = model(
            image1,
            image2,
            attn_splits_list=attn_splits_list,
            corr_radius_list=corr_radius_list,
            prop_radius_list=prop_radius_list,
            pred_bidir_flow=pred_bidir_flow,
        )

        flow_pr = results["flow_preds"][-1]  # [B,2,H,W]

        # 还原到原尺寸
        if inference_size is not None:
            flow_pr = F.interpolate(flow_pr, size=ori_size, mode="bilinear", align_corners=True)
            flow_pr[:, 0] = flow_pr[:, 0] * ori_size[-1] / inference_size[-1]
            flow_pr[:, 1] = flow_pr[:, 1] * ori_size[-2] / inference_size[-2]

        if inference_size is None:
            flow = padder.unpad(flow_pr[0]).permute(1, 2, 0).cpu().numpy()
        else:
            flow = flow_pr[0].permute(1, 2, 0).cpu().numpy()

        # 可视化保存
        out_file = os.path.join(output_path, os.path.basename(filenames[test_id])[:-4] + "_flow.png")
        save_vis_flow_tofile(flow, out_file)

        # 反向光流（可选）
        if pred_bidir_flow:
            assert flow_pr.size(0) == 2
            if inference_size is None:
                flow_bwd = padder.unpad(flow_pr[1]).permute(1, 2, 0).cpu().numpy()
            else:
                flow_bwd = flow_pr[1].permute(1, 2, 0).cpu().numpy()

            out_bwd = os.path.join(output_path, os.path.basename(filenames[test_id])[:-4] + "_flow_bwd.png")
            save_vis_flow_tofile(flow_bwd, out_bwd)

            if fwd_bwd_consistency_check:
                if inference_size is None:
                    fwd_flow = padder.unpad(flow_pr[0]).unsqueeze(0)
                    bwd_flow = padder.unpad(flow_pr[1]).unsqueeze(0)
                else:
                    fwd_flow = flow_pr[0].unsqueeze(0)
                    bwd_flow = flow_pr[1].unsqueeze(0)
                fwd_occ, bwd_occ = forward_backward_consistency_check(fwd_flow, bwd_flow)
                Image.fromarray((fwd_occ[0].cpu().numpy() * 255.0).astype(np.uint8)).save(
                    os.path.join(output_path, os.path.basename(filenames[test_id])[:-4] + "_occ.png")
                )
                Image.fromarray((bwd_occ[0].cpu().numpy() * 255.0).astype(np.uint8)).save(
                    os.path.join(output_path, os.path.basename(filenames[test_id])[:-4] + "_occ_bwd.png")
                )

        if save_flo_flow:
            flo_file = os.path.join(output_path, os.path.basename(filenames[test_id])[:-4] + "_pred.flo")
            frame_utils.writeFlow(flo_file, flow)

        # —— 传播散点标注 ——
        # basename = os.path.splitext(os.path.basename(filenames[test_id]))[0]
        
        # scatter_label_path = os.path.join(scatter_label, f"{basename}.json")
        
        scatter_label_path = ui.ann_index.resolve(filenames[test_id])
        
        
        if os.path.exists(scatter_label_path):
            with open(scatter_label_path, "r") as f:
                click_data = json.load(f)
        else:
            click_data = []

        with Image.open(filenames[test_id]) as img:
            W, H = img.size
        updated_positions = update_coordinates_with_flow(flow, click_data, H, W)

        try:
            save_path = ui.ann_index.update(filenames[test_id+1], updated_positions)
        except FileNotFoundError:
            # 首次没有记录就走保存
            save_path = ui.ann_index.save(filenames[test_id+1], updated_positions)

    
            
            


@torch.no_grad()
def run_optical_flow(current_file: str, config, ui):
    
    if ui is None or not hasattr(ui, "ann_index"):
            raise RuntimeError("ann_index 未初始化：请确保 UI 已创建 DatasetIndex 并通过参数 ui 传入。")
        
    """UI 触发入口：构建序列、加载权重、调用推理。"""
    base = os.path.dirname(current_file)
    stem = os.path.splitext(os.path.basename(current_file))[0]
    idx = int(stem)
    filenames = [current_file] + [os.path.join(base, f"{idx+i:06d}.png") for i in range(1, 5)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GMFlow(
        feature_channels=getattr(config, "feature_channels", 128),
        num_scales=getattr(config, "num_scales", 2),
        upsample_factor=getattr(config, "upsample_factor", 4),
        num_head=getattr(config, "num_head", 1),
        attention_type=getattr(config, "attention_type", "swin"),
        ffn_dim_expansion=getattr(config, "ffn_dim_expansion", 4),
        num_transformer_layers=getattr(config, "num_transformer_layers", 6),
    ).to(device)

    model_without_ddp = model.module if hasattr(model, "module") else model

    # 加载权重
    loc = f"cuda:{getattr(config, 'local_rank', 0)}" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(getattr(config, "gmflow_checkpoint"), map_location=loc)
    weights = ckpt.get("model", ckpt)
    model_without_ddp.load_state_dict(weights, strict=getattr(config, "strict_resume", True))

    inference_optical_flow(ui,
        model_without_ddp,
        filenames,
        scatter_label=getattr(config, "scatter_label"),
        output_path=getattr(config, "optical_path"),
        padding_factor=getattr(config, "padding_factor", 8),
        inference_size=getattr(config, "inference_size", None),
        paired_data=getattr(config, "dir_paired_data", False),
        save_flo_flow=getattr(config, "save_flo_flow", False),
        attn_splits_list=getattr(config, "attn_splits_list", None),
        corr_radius_list=getattr(config, "corr_radius_list", None),
        prop_radius_list=getattr(config, "prop_radius_list", None),
        pred_bidir_flow=getattr(config, "pred_bidir_flow", False),
        fwd_bwd_consistency_check=getattr(config, "fwd_bwd_consistency_check", False),
    )