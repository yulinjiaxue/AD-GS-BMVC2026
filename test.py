#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import os.path as osp
import sys
import torch
from tqdm import tqdm, trange
import torchvision
from time import time
import numpy as np
import concurrent.futures
import yaml
from argparse import ArgumentParser
from random import randint
import SimpleITK as sitk
from plyfile import PlyData, PlyElement
sys.path.append("./")
from r2_gaussian.arguments import (
    ModelParams,
    PipelineParams,
    get_combined_args,
)
from r2_gaussian.dataset import Scene
from r2_gaussian.gaussian import GaussianModel, render, query, initialize_gaussian
from r2_gaussian.utils.general_utils import safe_state, t2a
from r2_gaussian.utils.image_utils import metric_vol, metric_proj
from r2_gaussian.utils.gaussian_utils import build_scaling_rotation
import matplotlib.pyplot as plt
import pyiqa  # 导入 iqa 库
def testing(
    dataset: ModelParams,
    pipeline: PipelineParams,
    iteration: int,
    skip_render_train: bool,
    skip_render_test: bool,
    skip_recon: bool,
):
    # Set up dataset
    scene = Scene(
        dataset,
        shuffle=False,
    )
    # Set up Gaussians

    gaussians = GaussianModel(None)  # scale_bound will be loaded later
    loaded_iter = initialize_gaussian(gaussians, dataset, loaded_iter=iteration)
    scene.gaussians = gaussians

    scene_scale =scene.scene_scale


    save_path = osp.join(
        dataset.model_path,
        "test",
        "iter_{}".format(loaded_iter),
    )


    if not skip_render_train:
        evaluate_render(
            save_path,
            "render_train",
            scene.getTrainCameras(),
            gaussians,
            pipeline,
        )


    # Evaluate projection test
    if not skip_render_test:
        evaluate_render(
            save_path,
            "render_test",
            scene.getTestCameras(),
            gaussians,
            pipeline,
        )
    # Evaluate volume reconstruction
    if not skip_recon:
        evaluate_volume(
            save_path,
            "reconstruction",
            scene.scanner_cfg,
            gaussians,
            pipeline,
            scene.vol_gt,
            scene_scale,
        )

def evaluate_volume(
    save_path,
    name,
    scanner_cfg,
    gaussians: GaussianModel,
    pipeline: PipelineParams,
    vol_gt,
    scene_scale,
):
    """
    评估体积重建：修复维度问题，优化显存，并记录带索引的逐层指标。
    """
    volume_base_path = osp.join(save_path, name)
    os.makedirs(volume_base_path, exist_ok=True)

     # 初始化 IQA 评价器
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # # 创建指标计算器 (首次运行会自动下载模型权重)
    # metric_s3 = pyiqa.create_metric('s3', device=device)
    # metric_cpbd = pyiqa.create_metric('cpbd', device=device)

    physical_spacing = (np.array(scanner_cfg["dVoxel"]) / scene_scale).tolist()
    
    # 注意：scanner_cfg["dVoxel"] 的顺序通常是 [dx, dy, dz]
    # SimpleITK 的 Spacing 也是 [x, y, z]，直接对应
    print(f"Detected physical spacing: {physical_spacing} mm")

    with torch.no_grad():
        query_pkg = query(
            gaussians,
            scanner_cfg["offOrigin"], 
            scanner_cfg["nVoxel"],
            scanner_cfg["sVoxel"],
            pipeline,
        )
        vol_pred = query_pkg["vol"]
    
    print(f"Volume rendering complete. Shape: {vol_pred.shape}")

    psnr_3d, _ = metric_vol(vol_gt, vol_pred, "psnr")
    ssim_3d, ssim_3d_axis = metric_vol(vol_gt, vol_pred, "ssim")

    # 1. 修改初始化结构：每个轴下面直接放切片索引
    per_slice_metrics = {
        "axis_x": {},
        "axis_y": {},
        "axis_z": {}
    }

        # 锐利度指标初始化 (单独的文件)
    per_slice_sharpness = {"axis_x": {}, "axis_y": {}, "axis_z": {}}

    axes_names = ["axis_x", "axis_y", "axis_z"]
    
    for axis_idx, axis_name in enumerate(axes_names):
            axis_path = osp.join(volume_base_path, axis_name)
            os.makedirs(axis_path, exist_ok=True)
            
            num_slices = vol_gt.shape[axis_idx]
            print(f"Evaluating {axis_name}: {num_slices} slices...")

            gt_cpu_list = []
            pred_cpu_list = []

            for i in range(num_slices):
                # 提取二维切片
                if axis_idx == 0:
                    gt_s_2d = vol_gt[i, :, :]
                    pr_s_2d = vol_pred[i, :, :]
                elif axis_idx == 1:
                    gt_s_2d = vol_gt[:, i, :]
                    pr_s_2d = vol_pred[:, i, :]
                else:
                    gt_s_2d = vol_gt[:, :, i]
                    pr_s_2d = vol_pred[:, :, i]

                # 计算指标
                s_psnr, _ = metric_proj(gt_s_2d.unsqueeze(-1), pr_s_2d.unsqueeze(-1), "psnr")
                s_ssim, _ = metric_proj(gt_s_2d.unsqueeze(-1), pr_s_2d.unsqueeze(-1), "ssim")
                
                # --- 核心修改：将同一切片的指标组合在一起 ---
                slice_key = f"{axis_name}_slice_{i:04d}"
                per_slice_metrics[axis_name][slice_key] = {
                    "psnr": float(s_psnr),
                    "ssim": float(s_ssim)
                }

                # # 2. 计算锐利度指标 (CPBD/S3)
                # # 注意：pyiqa 要求输入为 [B, C, H, W] 且范围通常在 [0, 1]
                # # 我们先对预测切片进行简单的归一化处理以符合评价器要求
                # img_tensor = pr_s_2d.detach().clone().unsqueeze(0).unsqueeze(0) # [1, 1, H, W]
                # img_min, img_max = img_tensor.min(), img_tensor.max()
                # if img_max - img_min > 1e-8:
                #     img_norm = (img_tensor - img_min) / (img_max - img_min)
                # else:
                #     img_norm = img_tensor
                
                # # S3 计算
                # val_s3 = metric_s3(img_norm).item()
                # # CPBD 计算
                # val_cpbd = metric_cpbd(img_norm).item()

                # per_slice_sharpness[axis_name][slice_key] = {
                #     "s3": float(val_s3),
                #     "cpbd": float(val_cpbd)
                # }



                # 准备保存到 CPU
                gt_cpu_list.append(gt_s_2d.detach().cpu().unsqueeze(0))
                pred_cpu_list.append(pr_s_2d.detach().cpu().unsqueeze(0))

            # 多线程保存图片
            multithread_write(gt_cpu_list, axis_path, f"_{axis_name}_gt")
            multithread_write(pred_cpu_list, axis_path, f"_{axis_name}_pred")

            del gt_cpu_list, pred_cpu_list
            torch.cuda.empty_cache()

    # 保存 3D 指标
    eval_dict = {
        "psnr_3d": float(psnr_3d),
        "ssim_3d": float(ssim_3d),
        "ssim_3d_x": float(ssim_3d_axis[0]),
        "ssim_3d_y": float(ssim_3d_axis[1]),
        "ssim_3d_z": float(ssim_3d_axis[2]),
    }
    with open(osp.join(save_path, "eval3d.yml"), "w") as f:
        yaml.dump(eval_dict, f, default_flow_style=False, sort_keys=False)

    # 保存逐层详细指标：现在它会显示 slice_0000: 45.12 这种形式
    with open(osp.join(save_path, "eval_per_slice.yml"), "w") as f:
        yaml.dump(per_slice_metrics, f, default_flow_style=False, sort_keys=False)
    
    #     # 保存锐利度指标文件 (单独生成)
    # with open(osp.join(save_path, "eval_sharpness_per_slice.yml"), "w") as f:
    #     yaml.dump(per_slice_sharpness, f, default_flow_style=False, sort_keys=False)
    # 原始体积导出逻辑保持不变...
    vol_gt_np = t2a(vol_gt)
    vol_pred_np = t2a(vol_pred)


    # --- 新增：HU 转换逻辑 (如果需要) ---
    # 定义水的衰减系数 (请根据你的数据集设置校准值)
    MU_WATER = 0.192  
    MU_AIR = 0.0
    
    def process_to_sitk(array_np, spacing):
        # 1. 转换为 HU 值
        hu_array = 1000 * (array_np - MU_WATER) / (MU_WATER - MU_AIR + 1e-8)
        hu_array = np.clip(hu_array, -1000, 3000).astype(np.int16)
        print(hu_array.min(), hu_array.max())
        # 2. 维度转置 [X,Y,Z] -> [Z,Y,X]
        img = sitk.GetImageFromArray(hu_array.transpose(2, 0, 1))
        
        # 3. 设置 Spacing
        # 注意：scanner_cfg["sVoxel"] 通常是 [X, Y, Z] 顺序
        if isinstance(spacing, (int, float)):
            s = (float(spacing), float(spacing), float(spacing))
        else:
            s = [float(x) for x in spacing]
        img.SetSpacing(s)
        
        return img

    # 获取 Spacing
    # voxel_size = scanner_cfg.get("sVoxel", 1.0)


    # 保存 Pred
    img_pred = process_to_sitk(vol_pred_np, physical_spacing)
    sitk.WriteImage(img_pred, osp.join(save_path, "vol_pred_hu.nii.gz"))

    # 保存 GT
    print(vol_gt_np.min(), vol_gt_np.max())
    img_gt = process_to_sitk(vol_gt_np, physical_spacing)
    
    sitk.WriteImage(img_gt, osp.join(save_path, "vol_gt_hu.nii.gz"))



    np.save(osp.join(save_path, "vol_gt.npy"), vol_gt_np)
    np.save(osp.join(save_path, "vol_pred.npy"), vol_pred_np)
    # sitk.WriteImage(sitk.GetImageFromArray(vol_gt_np.transpose(2, 0, 1)), osp.join(save_path, "vol_gt.nii.gz"))
    # sitk.WriteImage(sitk.GetImageFromArray(vol_pred_np.transpose(2, 0, 1)), osp.join(save_path, "vol_pred.nii.gz"))




def evaluate_render(save_path, name, views, gaussians, pipeline):
    """Evaluate projection rendering."""
    proj_save_path = osp.join(save_path, name)

    # If already rendered, skip.
    if osp.exists(osp.join(save_path, "eval.yml")):
        print("{} in {} already rendered. Skip.".format(name, save_path))
        return
    os.makedirs(proj_save_path, exist_ok=True)



    render_path = os.path.join(proj_save_path, "renders")
    gts_path = os.path.join(proj_save_path, "gt")

    os.makedirs(render_path, exist_ok=True)
    os.makedirs(gts_path, exist_ok=True)

    gt_list = []
    render_list = []

    i=0
    for view in tqdm(views, desc="render {}".format(name), leave=False):


        rendering = render(view, gaussians, pipeline)["render"]
        gt = view.original_image[0:3, :, :]
        gt_list.append(gt)
        render_list.append(rendering)
        i+=1
    multithread_write(gt_list, proj_save_path, "_gt")
    multithread_write(render_list, proj_save_path, "_pred")

    images = torch.concat(render_list, 0).permute(1, 2, 0)
    gt_images = torch.concat(gt_list, 0).permute(1, 2, 0)
    psnr_2d, psnr_2d_projs = metric_proj(gt_images, images, "psnr")
    ssim_2d, ssim_2d_projs = metric_proj(gt_images, images, "ssim")
    eval_dict = {
        "psnr_2d": psnr_2d,
        "ssim_2d": ssim_2d,
        "psnr_2d_projs": psnr_2d_projs,  
        "ssim_2d_projs": ssim_2d_projs,
    }
    with open(osp.join(save_path, f"eval2d_{name}.yml"), "w") as f:
        yaml.dump(eval_dict, f, default_flow_style=False, sort_keys=False)
    print(
        f"{name} complete. psnr_2d: {eval_dict['psnr_2d']}, ssim_2d: {eval_dict['ssim_2d']}."
    )


def multithread_write(image_list, path, suffix):
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=None)

    def write_image(image, count, path):
        try:
            # 新增归一化逻辑 -------------------------------------------------
            # 创建副本避免修改原始数据
            normalized_image = image.clone()
            # 计算最小最大值（考虑全零图像的极端情况）
            min_val = normalized_image.min()
            max_val = normalized_image.max()
            eps = 1e-8  # 防止除以零
            
            if (max_val - min_val) > eps:
                normalized_image = (normalized_image - min_val) / (max_val - min_val)
            else:  # 全零或单一值的情况
                normalized_image = normalized_image - min_val
            
            # 确保数值范围在[0,1]之间
            normalized_image = torch.clamp(normalized_image, 0.0, 1.0)
            # ----------------------------------------------------------------

            # 保存归一化后的PNG（添加normalize=False参数）
            torchvision.utils.save_image(
                normalized_image,  # 使用归一化后的图像
                osp.join(path, "{0:05d}".format(count) + "{}.png".format(suffix)),
                normalize=False    # 重要！关闭自动归一化
            )
            
            # 原始数据保存到npy（保持不变）
            np.save(
                osp.join(path, "{0:05d}".format(count) + "{}.npy".format(suffix)),
                image.cpu().numpy()[0],
            )
            return count, True
        except Exception as e:
            print(f"Error saving image {count}: {str(e)}")
            return count, False

    tasks = []
    for index, image in enumerate(image_list):
        tasks.append(executor.submit(write_image, image, index, path))
    executor.shutdown()
    for index, status in enumerate(tasks):
        if status == False:
            write_image(image_list[index], index, path)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)

    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_render_train", action="store_true", default=False)
    parser.add_argument("--skip_render_test", action="store_true", default=False)
    parser.add_argument("--skip_recon", action="store_true", default=False)
    args = get_combined_args(parser)

    safe_state(args.quiet)

    with torch.no_grad():
        testing(
            model.extract(args),
            pipeline.extract(args),
            args.iteration,
            args.skip_render_train,
            args.skip_render_test,
            args.skip_recon,
        )
